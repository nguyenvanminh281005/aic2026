from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional, List
import os
import io
import glob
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
    import re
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
            output_fields=["video_source", "shot_id", "ocr_text", "asr_text", "detect_object"]
        )
        if raw_results and len(raw_results) > 0:
            modality_results['vector'] = list(raw_results[0])

    # 2. OCR Match Ranking
    if params.ocr_text and params.ocr_text.strip():
        ocr_q = params.ocr_text.strip()
        ocr_filter = build_case_insensitive_filter("ocr_text", ocr_q)
        ocr_hits = milvus_service.client.query(
            collection_name=col_name,
            filter=ocr_filter,
            limit=pool_size,
            output_fields=["video_source", "shot_id", "ocr_text", "asr_text", "detect_object"]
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
            output_fields=["video_source", "shot_id", "ocr_text", "asr_text", "detect_object"]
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
            output_fields=["video_source", "shot_id", "ocr_text", "asr_text", "detect_object"]
        )
        if obj_hits:
            obj_hits.sort(key=lambda x: calculate_similarity(obj_q, x.get("detect_object", "")), reverse=True)
            modality_results['object'] = obj_hits

    results = []
    
    # 5. Apply Reciprocal Rank Fusion (RRF)
    if modality_results:
        k = 60 # Standard constant for RRF
        rrf_scores = defaultdict(float)
        metadata = {}
        
        for mod, hits in modality_results.items():
            for rank, hit in enumerate(hits):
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
            results.append({
                "frame_id": shot_id,
                "video_id": meta["video_id"],
                "timestamp": meta["timestamp"],
                "image_url": f"/frames/{shot_id}",
                "score": score,
                "ocr_text": hit.get("ocr_text", ""),
                "asr_text": hit.get("asr_text", ""),
                "object_text": hit.get("detect_object", "")
            })
    else:
        # Fallback if no search modalities were triggered
        raw_results = milvus_service.client.query(
            collection_name=col_name,
            filter='id > 0',
            limit=limit,
            output_fields=["video_source", "shot_id", "ocr_text", "asr_text", "detect_object"]
        )
        if raw_results:
            for hit in raw_results:
                video_path = hit.get("video_source", "")
                video_id = os.path.basename(video_path).replace(".mp4", "").replace(".avi", "")
                shot_id = hit.get("shot_id") or f"{video_id}_shot_{hit.get('id')}"
                
                results.append({
                    "frame_id": shot_id,
                    "video_id": video_id,
                    "timestamp": float(hit.get("start_time", 0.0)),
                    "image_url": f"/frames/{shot_id}",
                    "score": 0.0,
                    "ocr_text": hit.get("ocr_text", ""),
                    "asr_text": hit.get("asr_text", ""),
                    "object_text": hit.get("detect_object", "")
                })
                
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
        output_fields=["video_source", "shot_id", "ocr_text", "asr_text", "detect_object"]
    )
    
    results = []
    if raw_results and len(raw_results) > 0:
        for hit in raw_results[0]:
            score = float(hit.get("distance", 0.0))
            video_path = hit.get("video_source", "")
            video_id = os.path.basename(video_path).replace(".mp4", "").replace(".avi", "")
            shot_id = hit.get("shot_id") or f"{video_id}_shot_{hit.get('id')}"
            
            results.append({
                "frame_id": shot_id,
                "video_id": video_id,
                "timestamp": float(hit.get("start_time", 0.0)),
                "image_url": f"/frames/{shot_id}",
                "score": score,
                "ocr_text": hit.get("ocr_text", ""),
                "asr_text": hit.get("asr_text", ""),
                "object_text": hit.get("detect_object", "")
            })
            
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
        output_fields=["video_source", "shot_id", "ocr_text", "asr_text", "detect_object"]
    )
    
    results = []
    if raw_results and len(raw_results) > 0:
        for hit in raw_results[0]:
            score = float(hit.get("distance", 0.0))
            video_path = hit.get("video_source", "")
            video_id = os.path.basename(video_path).replace(".mp4", "").replace(".avi", "")
            shot_id = hit.get("shot_id") or f"{video_id}_shot_{hit.get('id')}"
            
            results.append({
                "frame_id": shot_id,
                "video_id": video_id,
                "timestamp": float(hit.get("start_time", 0.0)),
                "image_url": f"/frames/{shot_id}",
                "score": score,
                "ocr_text": hit.get("ocr_text", ""),
                "asr_text": hit.get("asr_text", ""),
                "object_text": hit.get("detect_object", "")
            })
            
    return results

@router.get("/videos")
async def get_videos():
    root_dir = settings.VIDEO_DIR
    if not os.path.exists(root_dir) or len(glob.glob(os.path.join(root_dir, "*"))) == 0:
        root_dir = "/mnt/data/KHTN2023/AIC2026/data_aic"
    
    video_files = glob.glob(os.path.join(root_dir, "**", "*.mp4"), recursive=True) + \
                  glob.glob(os.path.join(root_dir, "**", "*.avi"), recursive=True)
                  
    video_ids = sorted(list(set([os.path.basename(v).replace(".mp4", "").replace(".avi", "") for v in video_files])))
    return {"videos": video_ids}

@router.get("/video-metadata/{video_name}")
async def get_video_metadata(video_name: str):
    import cv2
    video_path = resolve_video_path(video_name)
    if not video_path or not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Video not found")
        
    import decord
    vr = decord.VideoReader(video_path)
    fps = vr.get_avg_fps()
    frame_count = len(vr)
    # Getting width and height from the first frame or metadata might require inspecting the shape
    # decord returns frames of shape (H, W, C)
    if frame_count > 0:
        first_frame = vr[0]
        height, width, _ = first_frame.shape
    else:
        width, height = 1920, 1080
    
    duration = frame_count / fps if fps else 0.0
    
    return {
        "fps": fps,
        "duration": duration,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "codec": "h264",
        "success": True
    }

@router.get("/video-summary/{video_id}")
async def get_video_summary(video_id: str):
    return await get_video_metadata(video_id)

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
        output_fields=["video_source", "shot_id", "ocr_text", "asr_text", "detect_object"]
    )
    
    results = []
    if raw_results:
        raw_results = sorted(raw_results, key=lambda x: x.get("shot_id", ""))
        for hit in raw_results:
            video_path = hit.get("video_source", "")
            vid_id = os.path.basename(video_path).replace(".mp4", "").replace(".avi", "")
            shot_id = hit.get("shot_id") or f"{vid_id}_shot_{hit.get('id')}"
            
            results.append({
                "frame_id": shot_id,
                "video_id": vid_id,
                "timestamp": float(hit.get("start_time", 0.0)),
                "image_url": f"/frames/{shot_id}",
                "score": 1.0,
                "ocr_text": hit.get("ocr_text", ""),
                "asr_text": hit.get("asr_text", ""),
                "object_text": hit.get("detect_object", "")
            })
    return results

@router.post("/submit-relevant")
async def submit_relevant(params: SubmitRelevantParams):
    return {"success": True, "message": "Relevance submitted successfully"}

@router.post("/submit")
async def submit(params: SubmitParams):
    return {"success": True, "message": "Top 50 submitted successfully"}
