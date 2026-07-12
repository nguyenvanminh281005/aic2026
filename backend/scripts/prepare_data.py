import os
import sys
import glob
import cv2
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from loguru import logger
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

# Add project root to sys.path to import app services
sys.path.append(str(Path(__file__).parent.parent.parent))

from backend.app.services.ai.siglip import siglip_service
from backend.app.services.ai.ocr import ocr_service
from backend.app.services.ai.asr import asr_service
from backend.app.db.milvus_ops import milvus_service
from backend.app.core.path_utils import resolve_video_path
from backend.app.core.config import settings
from PIL import Image

# Fix for Pillow 10+ compatibility
if not hasattr(Image, 'ANTIALIAS'):
    Image.ANTIALIAS = getattr(Image, 'LANCZOS', getattr(Image, 'Resampling', object()).LANCZOS)

VIDEO_INTRO_SKIP_PATTERNS = {
    # "L21_V001": 12.5,  # Video cụ thể có intro khác
    "L21_V": 14.0,
    "L22_V": 8.0,
    "L26_V": 11.0,
    "L27_V": 20.0,
    "L28_V": 41.0,
    "L29_V": 21.0,
    "L30_V": 11.0,
    "K01_V": 7.5,
    "K02_V": 10.0,
    "K03_V": 10.0,
    "K04_V": 7.5,
    "K05_V": 7.5,
    "K06_V": 15.0,
    "K07_V": 8.0,
    "K08_V": 8.0,
    "K09_V": 8.0,
    "K10_V": 8.0,
    "K11_V": 8.0,
    "K12_V": 8.0,
    "K13_V": 8.0,
    "K14_V": 8.0,
    "K15_V": 8.0,
    "K16_V": 8.0,
    "K17_V": 8.0,
    "K18_V": 8.0,
    "K19_V": 8.0,
    "K20_V": 8.0,
}

def get_skip_duration(video_name: str) -> float:
    """Determine the intro skip duration based on filename patterns."""
    name_no_ext = os.path.splitext(video_name)[0]
    
    # Priority 1: Exact match
    if name_no_ext in VIDEO_INTRO_SKIP_PATTERNS:
        return VIDEO_INTRO_SKIP_PATTERNS[name_no_ext]
    
    # Priority 2: Prefix match (longest prefix first)
    sorted_patterns = sorted(VIDEO_INTRO_SKIP_PATTERNS.keys(), key=len, reverse=True)
    for pattern in sorted_patterns:
        if name_no_ext.startswith(pattern):
            return VIDEO_INTRO_SKIP_PATTERNS[pattern]
            
    return 0.0

def find_scenes(video_path, threshold=27.0):
    """Detect scenes in a video using PySceneDetect."""
    video = open_video(video_path, backend='pyav')
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()
    return scene_list

def extract_frame(video_path, timestamp_sec):
    """Extract a frame at a specific timestamp."""
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)
        ret, frame = cap.read()
        cap.release()
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # Convert to RGB for PIL
    
    # Fallback to PyAV (e.g., for AV1 videos which OpenCV fails to decode)
    try:
        import av
        container = av.open(video_path)
        stream = container.streams.video[0]
        pts = int(timestamp_sec / stream.time_base)
        container.seek(pts, stream=stream)
        for frame in container.decode(video=0):
            return frame.to_ndarray(format='rgb24')
    except Exception as e:
        logger.error(f"PyAV frame extraction fallback failed for {video_path}: {e}")
        
    return None

def load_services():
    """Initialize AI models and Database connection."""
    logger.info("Loading AI Models...")
    siglip_service.load_model()
    ocr_service.load_model()
    asr_service.load_model()
    
    # Connect to Milvus
    try:
        milvus_service.connect()
        milvus_service.create_collection()
    except Exception as e:
        logger.error(f"Could not connect to Milvus: {e}")
        sys.exit(1)

def process_single_video(video_path: str):
    """
    Process a single video file: ASR, Scene Detect, OCR, Embedding -> Milvus.
    """
    try:
        video_name = os.path.basename(video_path)
        skip_duration = get_skip_duration(video_name)
        logger.info(f"Processing: {video_name} (Skip intro: {skip_duration}s)")
        
        # 1. ASR - Transcribe entire video first
        asr_segments = asr_service.transcribe_audio(video_path)
        
        # 2. Scene Detection
        scenes = find_scenes(video_path)
        if not scenes:
            logger.warning(f"No scenes detected for {video_name}, skipping.")
            return

        batch_data = []
        
        for idx, scene in enumerate(scenes):
            start_time = scene[0].get_seconds()
            end_time = scene[1].get_seconds()
            
            logger.info(f"Processing frame {idx+1}/{len(scenes)} for {video_name}")

            # Skip scenes that are entirely within the intro
            if end_time <= skip_duration:
                continue
            
            # Trim scene if it starts within the intro
            if start_time < skip_duration:
                start_time = skip_duration
                
            middle_time = (start_time + end_time) / 2
            
            # 3. Extract Middle Frame
            frame_np = extract_frame(video_path, middle_time)
            if frame_np is None:
                continue
            
            pil_image = Image.fromarray(frame_np)
            
            # 4. SigLIP Embedding
            visual_emb = siglip_service.get_image_embedding(pil_image)
            
            # 5. OCR
            ocr_results = ocr_service.extract_text(pil_image)
            ocr_text = " ".join([res[0] for res in ocr_results])
            
            # 6. Map ASR to this shot
            shot_asr_text = []
            for seg_start, seg_end, text in asr_segments:
                # Use midpoint to prevent duplicating text across adjacent shots
                seg_mid = (seg_start + seg_end) / 2
                if start_time <= seg_mid < end_time:
                    shot_asr_text.append(text)
            asr_text_combined = " ".join(shot_asr_text)
            
            # Save compressed frame for storage
            try:
                os.makedirs(settings.FRAME_DIR, exist_ok=True)
                shot_id = f"{video_name}_shot_{idx:04d}"
                save_path = os.path.join(settings.FRAME_DIR, f"{shot_id}.jpg")
                
                # Resize to max 960x540 keeping aspect ratio and compress
                img_to_save = pil_image.copy()
                img_to_save.thumbnail((960, 540)) 
                img_to_save.save(save_path, "JPEG", quality=60, optimize=True)
            except Exception as e:
                logger.error(f"Failed to save frame {shot_id}: {e}")

            # Prepare data dict
            entity = {
                "video_source": video_name,
                "shot_id": f"{video_name}_shot_{idx:04d}",
                "frame_idx": int(middle_time * 25), # Approx frame idx
                "start_time": float(start_time),
                "end_time": float(end_time),
                "visual_embedding": visual_emb.tolist(),
                "ocr_text": ocr_text,
                "asr_text": asr_text_combined,
                "detected_objects": "[]",
                "metadata": {"ocr_confidence": [float(res[1]) for res in ocr_results]}
            }
            
            batch_data.append(entity)
        
        # Batch Insert per video
        if batch_data:
            milvus_service.insert_data(batch_data)
            
    except Exception as e:
        logger.exception(f"Error processing {video_path}: {e}")

def process_directory(directory_path: str):
    """
    Recursively process all videos in a directory.
    """
    if not os.path.exists(directory_path):
        logger.error(f"Directory not found: {directory_path}")
        return

    logger.info(f"Scanning directory: {directory_path}")
    video_files = glob.glob(os.path.join(directory_path, "**", "*.mp4"), recursive=True) + \
                  glob.glob(os.path.join(directory_path, "**", "*.avi"), recursive=True)
    
    logger.info(f"Found {len(video_files)} videos.")
    
    for video_path in tqdm(video_files, desc="Processing Videos"):
        process_single_video(video_path)

def process_specific_folder(folder_name: str, root_dir: str = settings.VIDEO_DIR):
    """
    Process a specific folder inside the root video directory (e.g., 'Videos_K01').
    """
    target_path = os.path.join(root_dir, folder_name)
    process_directory(target_path)

def process_root(root_dir: str = settings.VIDEO_DIR):
    """
    Process the entire root video directory.
    """
    process_directory(root_dir)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Offline Video Processing Pipeline")
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video_path", type=str, help="Path to a single video file")
    group.add_argument("--folder", type=str, help="Name of a specific subfolder in VIDEO_DIR (e.g., Videos_K01)")
    group.add_argument("--dir", type=str, help="Custom directory path to process recursively")
    group.add_argument("--all", action="store_true", help="Process the entire configured VIDEO_DIR")

    args = parser.parse_args()
    
    load_services()

    if args.video_path:
        process_single_video(args.video_path)
    elif args.folder:
        process_specific_folder(args.folder)
    elif args.dir:
        process_directory(args.dir)
    elif args.all:
        process_root()