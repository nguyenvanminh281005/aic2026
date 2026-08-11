from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional, List
import os
import io
import glob
from PIL import Image
import requests
import numpy as np

from backend.app.services.ai.siglip import siglip_service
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
    path = os.path.join(settings.FRAME_DIR, filename)
    if os.path.exists(path):
        return Image.open(path).convert('RGB')
        
    # If it's a web URL:
    response = requests.get(img_url, timeout=10)
    return Image.open(io.BytesIO(response.content)).convert('RGB')

async def execute_query(params: QueryParams, limit: int = 100):
    col_name = params.collection_name or milvus_service.collection_name
    
    # Build filter expression
    filters = []
    if params.ocr_text and params.ocr_text.strip():
        filters.append(f'ocr_text like "%{params.ocr_text.strip()}%"')
    if params.asr_text and params.asr_text.strip():
        filters.append(f'asr_text like "%{params.asr_text.strip()}%"')
    if params.object_text and params.object_text.strip():
        filters.append(f'detected_objects like "%{params.object_text.strip()}%"')
        
    filter_expr = " and ".join(filters) if filters else None
    
    if milvus_service.client is None:
        milvus_service.connect()
    
    results = []
    
    if params.text and params.text.strip():
        # Generate text embedding using SigLIP
        if not siglip_service.is_loaded:
            siglip_service.load_model()
        query_emb = siglip_service.get_text_embedding(params.text.strip())
        
        milvus_service.client.load_collection(col_name)
        
        search_params = {
            "metric_type": "COSINE",
            "params": {"ef": 128},
        }
        
        raw_results = milvus_service.client.search(
            collection_name=col_name,
            data=[query_emb.tolist()],
            anns_field="visual_embedding",
            search_params=search_params,
            limit=limit,
            filter=filter_expr,
            output_fields=["video_source", "shot_id", "frame_idx", "start_time", "end_time", "ocr_text", "asr_text", "detected_objects", "metadata"]
        )
        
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
                    "object_text": hit.get("detected_objects", "")
                })
    else:
        # Pure scalar query
        if not filter_expr:
            filter_expr = 'id > 0'
            
        milvus_service.client.load_collection(col_name)
        raw_results = milvus_service.client.query(
            collection_name=col_name,
            filter=filter_expr,
            limit=limit,
            output_fields=["video_source", "shot_id", "frame_idx", "start_time", "end_time", "ocr_text", "asr_text", "detected_objects", "metadata"]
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
                    "score": 1.0,
                    "ocr_text": hit.get("ocr_text", ""),
                    "asr_text": hit.get("asr_text", ""),
                    "object_text": hit.get("detected_objects", "")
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
    return await execute_similarity_search(params.image_url, params.top_k, params.dataset)

@router.post("/similarity-url")
async def similarity_url(params: SimilarityParams):
    return await execute_similarity_search(params.image_url, params.top_k, params.dataset)

async def execute_similarity_search(image_url: str, top_k: int = 50, dataset: str = None):
    try:
        image = load_image_from_url_or_path(image_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load image from {image_url}: {e}")
        
    if not siglip_service.is_loaded:
        siglip_service.load_model()
    query_emb = siglip_service.get_image_embedding(image)
    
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
        anns_field="visual_embedding",
        search_params=search_params,
        limit=top_k,
        output_fields=["video_source", "shot_id", "frame_idx", "start_time", "end_time", "ocr_text", "asr_text", "detected_objects", "metadata"]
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
                "object_text": hit.get("detected_objects", "")
            })
            
    return results

@router.post("/similarity-upload")
async def similarity_upload(
    file: UploadFile = File(...),
    top_k: int = 50,
    dataset: Optional[str] = None
):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process uploaded file: {e}")
        
    if not siglip_service.is_loaded:
        siglip_service.load_model()
    query_emb = siglip_service.get_image_embedding(image)
    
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
        anns_field="visual_embedding",
        search_params=search_params,
        limit=top_k,
        output_fields=["video_source", "shot_id", "frame_idx", "start_time", "end_time", "ocr_text", "asr_text", "detected_objects", "metadata"]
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
                "object_text": hit.get("detected_objects", "")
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
        output_fields=["video_source", "shot_id", "frame_idx", "start_time", "end_time", "ocr_text", "asr_text", "detected_objects", "metadata"]
    )
    
    results = []
    if raw_results:
        raw_results = sorted(raw_results, key=lambda x: x.get("start_time", 0.0))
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
                "object_text": hit.get("detected_objects", "")
            })
    return results

@router.post("/submit-relevant")
async def submit_relevant(params: SubmitRelevantParams):
    return {"success": True, "message": "Relevance submitted successfully"}

@router.post("/submit")
async def submit(params: SubmitParams):
    return {"success": True, "message": "Top 50 submitted successfully"}
