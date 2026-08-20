from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import io
import json
import glob
import re
from PIL import Image
import requests
import numpy as np
from collections import defaultdict
from difflib import SequenceMatcher

from backend.app.services.ai.siglip import siglip_service
from backend.app.services.ai.qwen_embedding import qwen_embedding_service
from backend.app.db.milvus_ops import milvus_service
from backend.app.core.config import settings
from backend.app.core.path_utils import resolve_video_path

router = APIRouter()

# ---------------------------------------------------------------------------
# Video metadata cache – loaded lazily from scan_video_metadata.json
# ---------------------------------------------------------------------------
_VIDEO_METADATA_CACHE: Dict[str, Any] = {}
_METADATA_LOADED = False

_METADATA_JSON_CANDIDATES = [
    os.path.join(settings.DATA_DIR, "video_metadata.json"),
    "/mnt/data/KHTN2023/AIC2026/data_aic/video_metadata.json",
    "./data_aic/video_metadata.json",
]

def _load_metadata_cache() -> Dict[str, Any]:
    """Load video metadata from the pre-scanned JSON file (once)."""
    global _VIDEO_METADATA_CACHE, _METADATA_LOADED
    if _METADATA_LOADED:
        return _VIDEO_METADATA_CACHE
    for candidate in _METADATA_JSON_CANDIDATES:
        if os.path.exists(candidate):
            try:
                with open(candidate, "r") as f:
                    _VIDEO_METADATA_CACHE = json.load(f)
                _METADATA_LOADED = True
                print(f"[metadata-cache] Loaded {len(_VIDEO_METADATA_CACHE)} entries from {candidate}")
                return _VIDEO_METADATA_CACHE
            except Exception as e:
                print(f"[metadata-cache] Failed to load {candidate}: {e}")
    _METADATA_LOADED = True  # Don't retry on every request even if file is missing
    return _VIDEO_METADATA_CACHE



class QueryParams(BaseModel):
    text: str
    language: Optional[str] = 'vi'
    model: Optional[str] = 'siglip'
    search_method: Optional[str] = 'similarity'
    ocr_text: Optional[str] = ''
    asr_text: Optional[str] = ''
    object_text: Optional[str] = ''
    collection_name: Optional[str] = None
    
    # Dual query options (optional)
    search_type: Optional[str] = None
    weight_clip: Optional[float] = None
    weight_longclip: Optional[float] = None

class SimilarityParams(BaseModel):
    image_url: str
    top_k: Optional[int] = 50
    dataset: Optional[str] = None
    model: Optional[str] = 'siglip'

class SubmitRelevantParams(BaseModel):
    frame_id: str
    video_id: str
    query_text: str
    is_relevant: bool

class SubmitParams(BaseModel):
    text: str

def load_image_from_url_or_path(img_url: str) -> Image.Image:
    """Helper to load image from local frames dir or external URL."""
    filename = os.path.basename(img_url)
    if not filename.endswith(".jpg"):
        filename += ".jpg"
        
    # Attempt to extract subfolder (e.g., L01_V001 from L01_V001_frame_0001 or L01_V001_shot_0001)
    match = re.match(r"(L\d+_V\d+)", filename)
    video_name = match.group(1) if match else ""
    
    path = os.path.join(settings.FRAME_DIR, video_name, filename)
    if not os.path.exists(path):
        # fallback to flat directory
        path = os.path.join(settings.FRAME_DIR, filename)

    if os.path.exists(path):
        return Image.open(path).convert('RGB')
        
    # If it's a web URL:
    if img_url.startswith("http://") or img_url.startswith("https://"):
        try:
            response = requests.get(img_url, timeout=10)
            response.raise_for_status()
            return Image.open(io.BytesIO(response.content)).convert('RGB')
        except Exception as e:
            raise ValueError(f"Could not fetch image from URL: {e}")
            
    raise ValueError(f"Image not found locally at {path} and is not a valid HTTP URL: {img_url}")

def calculate_similarity(query: str, text: str) -> float:
    if not query or not text:
        return 0.0
    return SequenceMatcher(None, query.lower(), text.lower()).ratio()

def build_case_insensitive_filter(field: str, q: str) -> str:
    """Builds a case-insensitive OR filter for Milvus"""
    q = q.strip()
    variants = list(set([q.lower(), q.capitalize(), q.upper(), q.title(), q]))
    conditions = [f'{field} like "%{v}%"' for v in variants]
    return "(" + " or ".join(conditions) + ")"


def normalize_milvus_hit(hit: dict) -> dict:
    """Flatten scalar output fields returned under Milvus' entity key."""
    entity = hit.get("entity")
    if not isinstance(entity, dict):
        return hit

    normalized = dict(entity)
    normalized.update({key: value for key, value in hit.items() if key != "entity"})
    return normalized


def build_frame_result(hit: dict, score: float) -> dict:
    hit = normalize_milvus_hit(hit)
    video_path = hit.get("video_source", "")
    video_id = os.path.basename(video_path).replace(".mp4", "").replace(".avi", "")
    shot_id = hit.get("shot_id") or f"{video_id}_shot_{hit.get('id')}"
    frame_idx = hit.get("frame_idx")
    if frame_idx is None:
        match = re.search(r"(?:frame_|_shot_|_|\b)(\d+)$", shot_id)
        frame_idx = int(match.group(1)) if match else 0

    # Look up video FPS for exact timestamp calculation
    fps = 25.0
    cache = _load_metadata_cache()
    if video_id in cache and cache[video_id].get("fps"):
        fps = float(cache[video_id]["fps"])

    timestamp = round(float(frame_idx) / fps, 3) if fps > 0 else 0.0

    return {
        "frame_id": shot_id,
        "video_id": video_id,
        "frame_idx": int(frame_idx),
        "fps": fps,
        "timestamp": timestamp,
        "start_time": timestamp,
        "end_time": timestamp,
        "image_url": f"/frames/{shot_id}",
        "score": float(score),
        "ocr_text": hit.get("ocr_text", ""),
        "asr_text": hit.get("asr_text", ""),
        "object_text": hit.get("detect_object", ""),
    }

async def execute_query(params: QueryParams, limit: int = 100):
    col_name = params.collection_name or milvus_service.collection_name
    
    if milvus_service.client is None:
        milvus_service.connect()
    milvus_service.client.load_collection(col_name)
    
    modality_results = {}
    pool_size = limit * 5  # Retrieve more candidates for better rank fusion
    
    # 1. Vector Search (SigLIP text-to-image)
    if params.text and params.text.strip():
        vector_query = params.text.strip()
        
        if params.model == 'qwen':
            if not qwen_embedding_service.is_loaded:
                qwen_embedding_service.load_model()
            query_emb = qwen_embedding_service.get_text_embedding(vector_query)
            anns_field = "qwen_embedding"
        else:
            if not siglip_service.is_loaded:
                siglip_service.load_model()
            query_emb = siglip_service.get_text_embedding(vector_query)
            anns_field = "siglip_embedding"
        
        search_params = {"metric_type": "COSINE", "params": {"ef": max(128, pool_size)}}
        raw_results = milvus_service.client.search(
            collection_name=col_name,
            data=[query_emb.tolist()],
            anns_field=anns_field,
            search_params=search_params,
            limit=pool_size,
            output_fields=milvus_service.OUTPUT_FIELDS
        )
        if raw_results and len(raw_results) > 0:
            modality_results['vector'] = [
                normalize_milvus_hit(hit) for hit in raw_results[0]
            ]

    # 2. OCR Match Ranking
    if params.ocr_text and params.ocr_text.strip():
        ocr_q = params.ocr_text.strip()
        ocr_filter = build_case_insensitive_filter("ocr_text", ocr_q)
        ocr_hits = milvus_service.client.query(
            collection_name=col_name,
            filter=ocr_filter,
            limit=pool_size,
            output_fields=milvus_service.OUTPUT_FIELDS
        )
        if ocr_hits:
            # Sort by text similarity locally
            ocr_hits.sort(key=lambda x: calculate_similarity(ocr_q, x.get("ocr_text", "")), reverse=True)
            modality_results['ocr'] = ocr_hits

    # 3. ASR Match Ranking
    if params.asr_text and params.asr_text.strip():
        asr_q = params.asr_text.strip()
        asr_filter = build_case_insensitive_filter("asr_text", asr_q)
        asr_hits = milvus_service.client.query(
            collection_name=col_name,
            filter=asr_filter,
            limit=pool_size,
            output_fields=milvus_service.OUTPUT_FIELDS
        )
        if asr_hits:
            asr_hits.sort(key=lambda x: calculate_similarity(asr_q, x.get("asr_text", "")), reverse=True)
            modality_results['asr'] = asr_hits

    # 4. Object Match Ranking
    if params.object_text and params.object_text.strip():
        obj_q = params.object_text.strip()
        obj_filter = build_case_insensitive_filter("detected_objects", obj_q)
        obj_hits = milvus_service.client.query(
            collection_name=col_name,
            filter=obj_filter,
            limit=pool_size,
            output_fields=milvus_service.OUTPUT_FIELDS
        )
        if obj_hits:
            obj_hits.sort(key=lambda x: calculate_similarity(obj_q, x.get("detect_object", "")), reverse=True)
            modality_results['object'] = obj_hits

    results = []
    
    # Preserve the original cosine scores when vector search is the only modality.
    if set(modality_results) == {'vector'}:
        return [
            build_frame_result(hit, hit.get("distance", 0.0))
            for hit in modality_results['vector'][:limit]
        ]

    # 5. Apply Reciprocal Rank Fusion (RRF) only for multi-modal search.
    if modality_results:
        k = 60 # Standard constant for RRF
        rrf_scores = defaultdict(float)
        metadata = {}
        
        for mod, hits in modality_results.items():
            for rank, hit in enumerate(hits):
                hit = normalize_milvus_hit(hit)
                video_path = hit.get("video_source", "")
                video_id = os.path.basename(video_path).replace(".mp4", "").replace(".avi", "")
                shot_id = hit.get("shot_id") or f"{video_id}_shot_{hit.get('id')}"
                
                # RRF formula: 1 / (k + rank)
                rrf_scores[shot_id] += 1.0 / (k + rank + 1)
                
                if shot_id not in metadata:
                    metadata[shot_id] = {
                        "hit": hit,
                        "video_id": video_id,
                        "timestamp": float(hit.get("start_time", 0.0))
                    }
                    
        # Sort fused results by final RRF score
        sorted_shots = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        
        for shot_id, score in sorted_shots:
            meta = metadata[shot_id]
            hit = meta["hit"]
            results.append(build_frame_result(hit, score))
    else:
        # Fallback if no search modalities were triggered
        raw_results = milvus_service.client.query(
            collection_name=col_name,
            filter='shot_id != ""',
            limit=limit,
            output_fields=milvus_service.OUTPUT_FIELDS
        )
        if raw_results:
            for hit in raw_results:
                results.append(build_frame_result(hit, 0.0))
                
    return results

@router.post("/longclip_query")
async def longclip_query(params: QueryParams):
    return await execute_query(params)

@router.post("/fused_query")
async def fused_query(params: QueryParams):
    return await execute_query(params)

@router.post("/dual_query")
async def dual_query(params: QueryParams):
    return await execute_query(params)

@router.post("/similarity")
async def similarity(params: SimilarityParams):
    return await execute_similarity_search(params.image_url, params.top_k, params.dataset, params.model)

@router.post("/similarity-url")
async def similarity_url(params: SimilarityParams):
    return await execute_similarity_search(params.image_url, params.top_k, params.dataset, params.model)

async def execute_similarity_search(image_url: str, top_k: int = 50, dataset: str = None, model: str = 'siglip'):
    try:
        image = load_image_from_url_or_path(image_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load image from {image_url}: {e}")
        
    if model == 'qwen':
        if not qwen_embedding_service.is_loaded:
            qwen_embedding_service.load_model()
        query_emb = qwen_embedding_service.get_image_embedding(image)
        anns_field = "qwen_embedding"
    else:
        if not siglip_service.is_loaded:
            siglip_service.load_model()
        query_emb = siglip_service.get_image_embedding(image)
        anns_field = "siglip_embedding"
    
    col_name = milvus_service.collection_name
    if milvus_service.client is None:
        milvus_service.connect()
    milvus_service.client.load_collection(col_name)
    
    search_params = {
        "metric_type": "COSINE",
        "params": {"ef": 128},
    }
    
    raw_results = milvus_service.client.search(
        collection_name=col_name,
        data=[query_emb.tolist()],
        anns_field=anns_field,
        search_params=search_params,
        limit=top_k,
        output_fields=milvus_service.OUTPUT_FIELDS
    )
    
    results = []
    if raw_results and len(raw_results) > 0:
        for hit in raw_results[0]:
            results.append(build_frame_result(hit, hit.get("distance", 0.0)))
            
    return results

@router.post("/similarity-upload")
async def similarity_upload(
    file: UploadFile = File(...),
    top_k: int = 50,
    dataset: Optional[str] = None,
    model: Optional[str] = 'siglip'
):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process uploaded file: {e}")
        
    if model == 'qwen':
        if not qwen_embedding_service.is_loaded:
            qwen_embedding_service.load_model()
        query_emb = qwen_embedding_service.get_image_embedding(image)
        anns_field = "qwen_embedding"
    else:
        if not siglip_service.is_loaded:
            siglip_service.load_model()
        query_emb = siglip_service.get_image_embedding(image)
        anns_field = "siglip_embedding"
    
    col_name = milvus_service.collection_name
    if milvus_service.client is None:
        milvus_service.connect()
    milvus_service.client.load_collection(col_name)
    
    search_params = {
        "metric_type": "COSINE",
        "params": {"ef": 128},
    }
    
    raw_results = milvus_service.client.search(
        collection_name=col_name,
        data=[query_emb.tolist()],
        anns_field=anns_field,
        search_params=search_params,
        limit=top_k,
        output_fields=milvus_service.OUTPUT_FIELDS
    )
    
    results = []
    if raw_results and len(raw_results) > 0:
        for hit in raw_results[0]:
            results.append(build_frame_result(hit, hit.get("distance", 0.0)))
            
    return results

@router.get("/videos")
async def get_videos():
    root_dir = settings.VIDEO_DIR
    if not os.path.exists(root_dir) or len(glob.glob(os.path.join(root_dir, "*"))) == 0:
        root_dir = "./data_aic"
    
    video_files = glob.glob(os.path.join(root_dir, "**", "*.mp4"), recursive=True) + \
                  glob.glob(os.path.join(root_dir, "**", "*.avi"), recursive=True)
                  
    video_ids = sorted(list(set([os.path.basename(v).replace(".mp4", "").replace(".avi", "") for v in video_files])))
    return {"videos": video_ids}

@router.get("/video-metadata/{video_name}")
async def get_video_metadata(video_name: str):
    """
    Return video metadata (fps, duration, width, height, frame_count).
    Uses pre-scanned JSON cache for instant responses.
    Falls back to live decord scan if not cached yet.
    """
    # 1. Try in-memory cache (loaded from scan_video_metadata.json)
    cache = _load_metadata_cache()
    if video_name in cache and cache[video_name].get("success"):
        entry = cache[video_name]
        return {
            "fps": entry["fps"],
            "duration": entry["duration"],
            "width": entry["width"],
            "height": entry["height"],
            "frame_count": entry["frame_count"],
            "file_size_mb": entry.get("file_size_mb"),
            "codec": "h264",
            "success": True,
        }

    # 2. Live fallback – resolve path and scan with decord
    video_path = resolve_video_path(video_name)
    if not video_path or not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Video not found")

    try:
        import decord
        vr = decord.VideoReader(video_path, num_threads=1)
        fps = float(vr.get_avg_fps())
        frame_count = len(vr)
        duration = frame_count / fps if fps else 0.0
        if frame_count > 0:
            first_frame = vr[0].asnumpy()
            height, width = first_frame.shape[:2]
        else:
            width, height = 1920, 1080

        result = {
            "fps": round(fps, 4),
            "duration": round(duration, 4),
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "file_size_mb": round(os.path.getsize(video_path) / (1024 * 1024), 2),
            "codec": "h264",
            "success": True,
        }

        # Store back into cache so subsequent requests are instant
        cache[video_name] = {**result, "path": video_path}
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read video metadata: {e}")


@router.get("/video-metadata-reload")
async def reload_video_metadata():
    """Force reload the metadata cache from disk (call after running scan_video_metadata.py)."""
    global _METADATA_LOADED
    _METADATA_LOADED = False
    cache = _load_metadata_cache()
    return {"loaded": len(cache), "success": True}



@router.get("/video-frames/{video_id}")
async def get_video_frames(video_id: str):
    col_name = milvus_service.collection_name
    if milvus_service.client is None:
        milvus_service.connect()
    milvus_service.client.load_collection(col_name)
    
    raw_results = milvus_service.client.query(
        collection_name=col_name,
        filter=f'video_source like "%{video_id}%"',
        limit=1000,
        output_fields=milvus_service.OUTPUT_FIELDS
    )
    
    results = []
    if raw_results:
        raw_results = sorted(
            raw_results,
            key=lambda x: (x.get("frame_idx", 0), x.get("shot_id", "")),
        )
        for hit in raw_results:
            results.append(build_frame_result(hit, 1.0))
    return results

@router.post("/submit-relevant")
async def submit_relevant(params: SubmitRelevantParams):
    return {"success": True, "message": "Relevance submitted successfully"}

@router.post("/submit")
async def submit(params: SubmitParams):
    return {"success": True, "message": "Top 50 submitted successfully"}
