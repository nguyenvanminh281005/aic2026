import os
import sys
import glob
import json
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from loguru import logger

# Add project root to sys.path to import app services
sys.path.append(str(Path(__file__).parent.parent.parent))

from backend.app.services.ai.ocr import ocr_service
from backend.app.services.ai.asr import asr_service
from backend.app.core.path_utils import resolve_video_path
from backend.app.core.config import settings
from PIL import Image

# Fix for Pillow 10+ compatibility
if not hasattr(Image, 'ANTIALIAS'):
    Image.ANTIALIAS = getattr(Image, 'LANCZOS', getattr(Image, 'Resampling', object()).LANCZOS)

# ---------------------------------------------------------------------------
# Supported extractors
# ---------------------------------------------------------------------------

EXTRACTORS = ("siglip2", "qwen")

def _load_extractor(name: str):
    """
    Import and return the (embedding_service, extract_keyframes_from_video) pair
    for the requested extractor.
    """
    if name == "siglip2":
        from backend.app.services.ai.siglip import siglip_service
        from backend.scripts.extract_keyframes_siglip import (
            extract_keyframes_from_video,
        )
        return siglip_service, extract_keyframes_from_video

    elif name == "qwen":
        from backend.app.services.ai.qwen_embedding import qwen_embedding_service
        from backend.scripts.extract_keyframes_qwen import (
            extract_keyframes_from_video,
        )
        return qwen_embedding_service, extract_keyframes_from_video

    else:
        raise ValueError(f"Unknown extractor '{name}'. Choose from: {EXTRACTORS}")


# ---------------------------------------------------------------------------
# Intro-skip table (shared across all extractors)
# ---------------------------------------------------------------------------

VIDEO_INTRO_SKIP_PATTERNS = {
    "L21_V": 14.0, "L22_V": 8.0,  "L26_V": 11.0, "L27_V": 20.0,
    "L28_V": 41.0, "L29_V": 21.0, "L30_V": 11.0,
    "K01_V": 7.5,  "K02_V": 10.0, "K03_V": 10.0, "K04_V": 7.5,
    "K05_V": 7.5,  "K06_V": 15.0, "K07_V": 8.0,  "K08_V": 8.0,
    "K09_V": 8.0,  "K10_V": 8.0,  "K11_V": 8.0,  "K12_V": 8.0,
    "K13_V": 8.0,  "K14_V": 8.0,  "K15_V": 8.0,  "K16_V": 8.0,
    "K17_V": 8.0,  "K18_V": 8.0,  "K19_V": 8.0,  "K20_V": 8.0,
}


def get_skip_duration(video_name: str) -> float:
    """Determine the intro skip duration based on filename patterns."""
    name_no_ext = os.path.splitext(video_name)[0]
    if name_no_ext in VIDEO_INTRO_SKIP_PATTERNS:
        return VIDEO_INTRO_SKIP_PATTERNS[name_no_ext]
    for pattern in sorted(VIDEO_INTRO_SKIP_PATTERNS, key=len, reverse=True):
        if name_no_ext.startswith(pattern):
            return VIDEO_INTRO_SKIP_PATTERNS[pattern]
    return 0.0


# ---------------------------------------------------------------------------
# Frame extraction helper (used by the old inline pipeline path)
# ---------------------------------------------------------------------------

def extract_frame(video_path, timestamp_sec):
    """Extract a frame at a specific timestamp."""
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)
        ret, frame = cap.read()
        cap.release()
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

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


# ---------------------------------------------------------------------------
# Service loading
# ---------------------------------------------------------------------------

def load_services(embedding_service):
    """Initialize AI models."""
    logger.info("Loading AI Models...")
    embedding_service.load_model()
    ocr_service.load_model()
    asr_service.load_model()


# ---------------------------------------------------------------------------
# Per-video pipeline  (uses pre-extracted keyframes from the extractor)
# ---------------------------------------------------------------------------

def process_single_video(
    video_path: str,
    output_dir: str,
    embedding_service,
    extract_fn,
    extractor_kwargs: dict,
    parquet_dir: str | None = None,
):
    """
    Full pipeline for one video:
      1. Run the chosen keyframe extractor  → saves JPEGs + JSON metadata
      2. For each keyframe: ASR mapping, OCR, visual embedding
      3. Save all frame metadata (including embeddings) to a Parquet file

    The Parquet file is written to *parquet_dir* (defaults to *output_dir*)
    with the name ``<video_name_no_ext>.parquet``.
    """
    try:
        video_name  = os.path.basename(video_path)
        name_no_ext = os.path.splitext(video_name)[0]
        logger.info(f"Processing: {video_name}")

        # ------------------------------------------------------------------
        # Step 1 — Keyframe extraction (delegates to siglip2 or qwen script)
        # ------------------------------------------------------------------
        extract_fn(video_path, output_dir, **extractor_kwargs)

        # Load the JSON metadata written by the extractor
        json_path = os.path.join(output_dir, name_no_ext, f"{name_no_ext}_shots.json")
        if not os.path.exists(json_path):
            logger.warning(f"  No metadata JSON found at {json_path} — skipping Parquet write.")
            return

        with open(json_path, encoding="utf-8") as f:
            keyframes = json.load(f)

        if not keyframes:
            logger.warning(f"  Empty keyframe list for {video_name} — skipping.")
            return

        # ------------------------------------------------------------------
        # Step 2 — ASR over whole video
        # ------------------------------------------------------------------
        asr_segments = asr_service.transcribe_audio(video_path)

        # ------------------------------------------------------------------
        # Step 3 — Per-keyframe: OCR + embedding + ASR mapping
        # ------------------------------------------------------------------
        batch_data = []

        for kf in tqdm(keyframes, desc=f"  Embedding {name_no_ext}", leave=False):
            keyframe_path = kf["keyframe_path"]
            if not os.path.exists(keyframe_path):
                logger.warning(f"  Keyframe image not found: {keyframe_path} — skipped.")
                continue

            pil_image = Image.open(keyframe_path).convert("RGB")

            start_time = float(kf["start_time"])
            end_time   = float(kf["end_time"])
            best_frame = int(kf["best_frame"])

            # Visual embedding
            visual_emb = embedding_service.get_image_embedding(pil_image)

            # OCR
            ocr_results   = ocr_service.extract_text(pil_image)
            ocr_text      = " ".join([res[0] for res in ocr_results])
            ocr_confidence = [float(res[1]) for res in ocr_results]

            # ASR — map segments whose midpoint falls in this shot
            shot_asr = [
                text for seg_start, seg_end, text in asr_segments
                if start_time <= (seg_start + seg_end) / 2 < end_time
            ]
            asr_text = " ".join(shot_asr)

            record = {
                "video_source":      video_name,
                "shot_id":           kf["shot_id"],
                "frame_idx":         best_frame,
                "start_time":        start_time,
                "end_time":          end_time,
                # Store embedding as a JSON string so Parquet stays schema-simple;
                # load with json.loads() or pd.read_parquet() + apply(json.loads).
                "visual_embedding":  json.dumps(visual_emb.tolist()),
                "ocr_text":          ocr_text,
                "ocr_confidence":    json.dumps(ocr_confidence),
                "asr_text":          asr_text,
                "detected_objects":  "[]",
                "keyframe_path":     keyframe_path,
            }
            batch_data.append(record)

        # ------------------------------------------------------------------
        # Step 4 — Persist to Parquet
        # ------------------------------------------------------------------
        if batch_data:
            save_dir = parquet_dir if parquet_dir else output_dir
            os.makedirs(save_dir, exist_ok=True)
            parquet_path = os.path.join(save_dir, f"{name_no_ext}.parquet")
            df = pd.DataFrame(batch_data)
            df.to_parquet(parquet_path, index=False, engine="pyarrow")
            logger.info(f"  Saved {len(batch_data)} records → {parquet_path}")

    except Exception as e:
        logger.exception(f"Error processing {video_path}: {e}")


# ---------------------------------------------------------------------------
# Directory-level helpers
# ---------------------------------------------------------------------------

def process_directory(
    directory_path: str,
    output_dir: str,
    embedding_service,
    extract_fn,
    extractor_kwargs: dict,
    parquet_dir: str | None = None,
):
    if not os.path.exists(directory_path):
        logger.error(f"Directory not found: {directory_path}")
        return
    video_files = (
        glob.glob(os.path.join(directory_path, "**", "*.mp4"), recursive=True)
        + glob.glob(os.path.join(directory_path, "**", "*.avi"), recursive=True)
    )
    logger.info(f"Found {len(video_files)} video(s) in: {directory_path}")
    for vp in tqdm(video_files, desc="Videos"):
        process_single_video(vp, output_dir, embedding_service, extract_fn, extractor_kwargs, parquet_dir=parquet_dir)


def process_specific_folder(
    folder_name: str,
    output_dir: str,
    embedding_service,
    extract_fn,
    extractor_kwargs: dict,
    root_dir: str = settings.VIDEO_DIR,
    parquet_dir: str | None = None,
):
    process_directory(
        os.path.join(root_dir, folder_name),
        output_dir, embedding_service, extract_fn, extractor_kwargs,
        parquet_dir=parquet_dir,
    )


def process_root(
    output_dir: str,
    embedding_service,
    extract_fn,
    extractor_kwargs: dict,
    root_dir: str = settings.VIDEO_DIR,
    parquet_dir: str | None = None,
):
    process_directory(
        root_dir, output_dir, embedding_service, extract_fn, extractor_kwargs,
        parquet_dir=parquet_dir,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Offline Video Processing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Extractor choices:
  siglip2  Use SigLIP2 (google/siglip2-so400m-patch14-384) for frame scoring
  qwen     Use Qwen3-VL-Embedding-2B for frame scoring
        """,
    )

    # Input source (mutually exclusive)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video_path", type=str,
                       help="Path to a single video file.")
    group.add_argument("--folder",     type=str,
                       help="Subfolder name inside VIDEO_DIR (e.g. Videos_K01).")
    group.add_argument("--dir",        type=str,
                       help="Custom directory to process recursively.")
    group.add_argument("--all",        action="store_true",
                       help="Process the entire configured VIDEO_DIR.")

    # Output
    parser.add_argument("--output_dir", type=str, default=settings.FRAME_DIR,
                        help=f"Root output directory for keyframes (default: {settings.FRAME_DIR}).")
    parser.add_argument("--parquet_dir", type=str, default=None,
                        help="Directory where per-video .parquet files are saved "
                             "(default: same as --output_dir).")

    # Extractor selection
    parser.add_argument(
        "--extractor", type=str, default="siglip2", choices=EXTRACTORS,
        help="Keyframe scoring backend: 'siglip2' (default) or 'qwen'.",
    )

    # Extractor tuning (passed through to the chosen extract_keyframes_* function)
    parser.add_argument("--scene_threshold",  type=float, default=27.0,
                        help="Shot-detection sensitivity (default: 27.0). Higher = fewer shots.")
    
    # Qwen-specific args
    parser.add_argument("--n_candidates",     type=int,   default=5,
                        help="[Qwen] Candidate frames sampled per shot (default: 5).")
    parser.add_argument("--sharpness_weight", type=float, default=0.3,
                        help="[Qwen] Sharpness weight 0–1 (default: 0.3).")
    parser.add_argument("--min_shot_frames",  type=int,   default=15,
                        help="[Qwen] Shots shorter than this use 1 candidate only (default: 15).")
                        
    # SigLIP-specific args
    parser.add_argument("--sample_rate",      type=float, default=1.0,
                        help="[SigLIP2] Frames sampled per second within each shot (default: 1.0 FPS).")
    parser.add_argument("--diversity_threshold", type=float, default=0.85,
                        help="[SigLIP2] Similarity threshold to trigger a new keyframe (default: 0.85).")

    parser.add_argument("--no_json",          action="store_true",
                        help="Disable per-video JSON metadata files written by the extractor.")

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Bootstrap
    # ------------------------------------------------------------------
    embedding_service, extract_fn = _load_extractor(args.extractor)
    logger.info(f"Using extractor: {args.extractor}")

    load_services(embedding_service)

    if args.extractor == "siglip2":
        extractor_kwargs = dict(
            scene_threshold     = args.scene_threshold,
            sample_rate         = args.sample_rate,
            diversity_threshold = args.diversity_threshold,
            save_json           = not args.no_json,
        )
    elif args.extractor == "qwen":
        extractor_kwargs = dict(
            scene_threshold  = args.scene_threshold,
            n_candidates     = args.n_candidates,
            sharpness_weight = args.sharpness_weight,
            min_shot_frames  = args.min_shot_frames,
            save_json        = not args.no_json,
        )
    else:
        extractor_kwargs = {}

    os.makedirs(args.output_dir, exist_ok=True)
    if args.parquet_dir:
        os.makedirs(args.parquet_dir, exist_ok=True)

    if args.video_path:
        process_single_video(
            args.video_path, args.output_dir, embedding_service, extract_fn,
            extractor_kwargs, parquet_dir=args.parquet_dir,
        )
    elif args.folder:
        process_specific_folder(
            args.folder, args.output_dir, embedding_service, extract_fn,
            extractor_kwargs, parquet_dir=args.parquet_dir,
        )
    elif args.dir:
        process_directory(
            args.dir, args.output_dir, embedding_service, extract_fn,
            extractor_kwargs, parquet_dir=args.parquet_dir,
        )
    elif args.all:
        process_root(
            args.output_dir, embedding_service, extract_fn,
            extractor_kwargs, parquet_dir=args.parquet_dir,
        )