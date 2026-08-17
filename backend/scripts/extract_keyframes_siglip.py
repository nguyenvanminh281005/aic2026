"""
extract_keyframes_siglip.py

Two-phase dynamic keyframe extraction pipeline:

  Phase 1 — Shot Detection (fast, lightweight):
      Use PySceneDetect (HSV ContentDetector) to split the video into shots.
      Falls back to a built-in Color-Histogram (Bhattacharyya) detector if
      PySceneDetect is not installed.

  Phase 2 — Dynamic Intra-Shot Extraction (quality, semantic):
      For each shot, sample frames at a fixed rate (e.g., 1 or 2 FPS).
      Extract SigLIP embeddings for all sampled frames.
      Always save the first frame of the shot.
      Iterate through the rest: if a frame's similarity to the last saved keyframe
      drops below `diversity_threshold`, save it as a new keyframe.

      → Captures pans, zooms, and dynamic scenes by extracting multiple keyframes
        from a single long shot if the visual content changes significantly.

Usage:
    # Single video
    python scripts/extract_keyframes_siglip.py \\
        --video_path /path/to/video.mp4 \\
        --output_dir ../data_aic/keyframes_siglip

    # Tuned
    python scripts/extract_keyframes_siglip.py \\
        --video_path /path/to/video.mp4 \\
        --scene_threshold 27.0 \\
        --sample_rate 1.0 \\
        --diversity_threshold 0.85 \\
        --output_dir ../data_aic/keyframes_siglip

    # Folder / dir / all
    python scripts/extract_keyframes_siglip.py --folder Videos_K01
    python scripts/extract_keyframes_siglip.py --dir /path/to/videos/
    python scripts/extract_keyframes_siglip.py --all

Arg guide:
  --scene_threshold      27.0   Higher → fewer Phase 1 shots (coarser cuts only)
  --sample_rate          1.0    Frames sampled per second within each shot (e.g., 1.0 or 2.0)
  --diversity_threshold  0.85   SigLIP similarity threshold. Lower = fewer intra-shot keyframes
"""

import os
import sys
import glob
import json
import contextlib
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from loguru import logger

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent
sys.path.append(str(_REPO_ROOT.parent))

from backend.app.core.config import settings
from backend.app.services.ai.siglip import siglip_service


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _suppress_cv2_stderr():
    """Redirect C-level stderr to /dev/null (silences FFmpeg mmco warnings)."""
    devnull_fd      = os.open(os.devnull, os.O_WRONLY)
    saved_stderr_fd = os.dup(2)
    os.dup2(devnull_fd, 2)
    try:
        yield
    finally:
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stderr_fd)
        os.close(devnull_fd)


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
    name_no_ext = os.path.splitext(video_name)[0]
    if name_no_ext in VIDEO_INTRO_SKIP_PATTERNS:
        return VIDEO_INTRO_SKIP_PATTERNS[name_no_ext]
    for pattern in sorted(VIDEO_INTRO_SKIP_PATTERNS, key=len, reverse=True):
        if name_no_ext.startswith(pattern):
            return VIDEO_INTRO_SKIP_PATTERNS[pattern]
    return 0.0


def open_video_reader(video_path: str):
    import decord
    return decord.VideoReader(video_path)


def get_video_info(video_reader):
    """Return (total_frames: int, fps: float) from an open reader."""
    return len(video_reader), float(video_reader.get_avg_fps())


def read_frames_batch(video_reader, frame_indices: list[int]):
    """Decode candidate frames with one VideoReader batch request."""
    valid_indices = sorted(
        set(index for index in frame_indices if 0 <= index < len(video_reader))
    )
    if not valid_indices:
        return [], []

    try:
        frames_rgb = video_reader.get_batch(valid_indices).asnumpy()
        return valid_indices, [Image.fromarray(frame) for frame in frames_rgb]
    except Exception as exc:
        logger.warning(
            f"Batch frame decode failed ({exc!r}); retrying frames individually"
        )

    decoded_indices = []
    images = []
    for frame_index in valid_indices:
        try:
            images.append(Image.fromarray(video_reader[frame_index].asnumpy()))
            decoded_indices.append(frame_index)
        except Exception as exc:
            logger.warning(f"Could not decode frame {frame_index}: {exc}")
    return decoded_indices, images


# ---------------------------------------------------------------------------
# Phase 1 — Shot Detection
# ---------------------------------------------------------------------------

def detect_shots_pyscenedetect(video_path: str, threshold: float, skip_frames: int = 0):
    """
    Use PySceneDetect's ContentDetector (HSV-space) for fast shot detection.
    Returns list of (start_frame, end_frame) tuples (0-indexed, inclusive).

    Uses the stable detect() top-level API (works with PySceneDetect v0.6+).
    Shots before skip_frames are filtered/clipped after detection.
    """
    from scenedetect import detect, ContentDetector, open_video

    scenes = detect(
        video_path,
        ContentDetector(threshold=threshold),
        start_in_scene=True,
    )

    # Get FPS separately (open_video is lightweight — just reads header)
    _v  = open_video(video_path)
    fps = float(_v.frame_rate)   # Fraction → float so json.dump works

    shots = []
    for start_tc, end_tc in scenes:
        s = start_tc.frame_num
        e = end_tc.frame_num - 1   # end_tc is exclusive in PySceneDetect
        if e < skip_frames:
            continue                  # shot entirely inside intro — skip
        s = max(s, skip_frames)       # clip start if it overlaps intro
        shots.append((s, e))

    return shots, fps


def detect_shots_histogram(video_path: str, threshold: float = 0.35, skip_frames: int = 0):
    """
    Fallback shot detector using per-frame HSV colour-histogram Bhattacharyya distance.
    A new shot is declared whenever the distance between consecutive frames exceeds
    *threshold* (range 0–1; typical values 0.25–0.45).

    Returns list of (start_frame, end_frame) tuples and fps.
    """
    import decord
    vr = decord.VideoReader(video_path)
    fps = vr.get_avg_fps()
    total_frames = len(vr)

    shots = []
    shot_start = skip_frames
    prev_hist = None
    
    end_frame = total_frames
    if skip_frames >= end_frame:
        return shots, fps
        
    frames_rgb = vr.get_batch(range(skip_frames, end_frame)).asnumpy()
    
    for i, frame in enumerate(frames_rgb):
        frame_idx = skip_frames + i
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        if prev_hist is not None:
            dist = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            if dist > threshold:
                shots.append((shot_start, frame_idx - 1))
                shot_start = frame_idx

        prev_hist = hist

    # Append last shot
    if shot_start < total_frames - 1:
        shots.append((shot_start, total_frames - 1))

    return shots, fps


def detect_shots(video_path: str, scene_threshold: float, skip_frames: int = 0):
    """
    Phase 1 driver: tries PySceneDetect first, falls back to histogram method.
    Returns (shots: list[(start, end)], fps: float, method_name: str).
    """
    try:
        shots, fps = detect_shots_pyscenedetect(video_path, scene_threshold, skip_frames)
        return shots, fps, "PySceneDetect"
    except ImportError:
        logger.warning(
            "PySceneDetect not installed. Falling back to histogram detector.\n"
            "Install with: pip install scenedetect[opencv]"
        )
        # Map the PySceneDetect-style threshold (0–100) to Bhattacharyya (0–1)
        hist_threshold = min(0.45, max(0.15, scene_threshold / 100.0))
        shots, fps = detect_shots_histogram(video_path, hist_threshold, skip_frames)
        return shots, fps, "Histogram"


# ---------------------------------------------------------------------------
# Phase 2 — Best-Frame Selection
# ---------------------------------------------------------------------------

def sample_candidate_indices_dynamic(start: int, end: int, fps: float, sample_rate: float = 1.0) -> list:
    """
    Sample frames within a shot at a fixed sample_rate (frames per second).
    Example: sample_rate=1.0 means 1 frame per second.
    Always includes the start and end frame if the shot is long enough.
    """
    step = max(1, int(fps / sample_rate))
    indices = list(range(start, end + 1, step))
    if not indices or indices[-1] != end:
        indices.append(end)
    return sorted(set(indices))


def extract_dynamic_keyframes_for_shot(
    video_reader,
    start: int,
    end: int,
    fps: float,
    sample_rate: float,
    diversity_threshold: float,
    embedding_service=None,
) -> list:
    """
    Phase 2 for a single shot [start, end].

    Steps:
      1. Sample candidate frames at `sample_rate` frames per second.
      2. Encode all candidates with SigLIP in ONE batch call.
      3. Always save the first candidate frame.
      4. Iterate through candidates: if similarity to the last saved frame drops below
         `diversity_threshold`, save the candidate as a new keyframe.

    Returns a list of (frame_idx, pil_image) for the shot.
    """
    indices = sample_candidate_indices_dynamic(start, end, fps, sample_rate)

    valid_idxs, pil_images = read_frames_batch(video_reader, indices)

    if not valid_idxs:
        return []

    # ---- SigLIP2 Embeddings ----
    if len(pil_images) == 1:
        return [(valid_idxs[0], pil_images[0])]

    service = embedding_service or siglip_service
    embeddings = service.get_image_embeddings_batch(pil_images)  # (N, dim)

    selected_keyframes = []
    
    # Always pick the first valid frame of the shot
    selected_keyframes.append((valid_idxs[0], pil_images[0]))
    last_saved_emb = embeddings[0]

    # Check remaining frames for diversity
    for i in range(1, len(valid_idxs)):
        # embeddings are L2 normalized, so dot product == cosine similarity
        sim = float(np.dot(embeddings[i], last_saved_emb))
        
        if sim < diversity_threshold:
            selected_keyframes.append((valid_idxs[i], pil_images[i]))
            last_saved_emb = embeddings[i]

    return selected_keyframes


# ---------------------------------------------------------------------------
# Per-video pipeline
# ---------------------------------------------------------------------------

def extract_keyframes_from_video(
    video_path: str,
    output_dir: str,
    scene_threshold: float = 27.0,
    sample_rate: float     = 1.0,
    diversity_threshold: float = 0.85,
    save_json: bool        = True,
    embedding_service=None,
):
    """
    Full two-phase dynamic keyframe extraction for a single video.

    Args:
        video_path:          Path to the input video.
        output_dir:          Root directory for saved images and JSON.
        scene_threshold:     Phase 1 sensitivity (PySceneDetect: 27.0 default).
                             Higher → fewer shots, lower → more shots.
        sample_rate:         Frames sampled per second within each shot (default 1.0).
        diversity_threshold: SigLIP similarity threshold. If a candidate drops below
                             this similarity to the last saved frame, it's saved.
        save_json:           Write per-video JSON metadata when True.
    """
    video_name    = os.path.basename(video_path)
    name_no_ext   = os.path.splitext(video_name)[0]
    skip_duration = get_skip_duration(video_name)

    logger.info(
        f"Processing: {video_name}  "
        f"(intro skip: {skip_duration}s | threshold: {scene_threshold} | "
        f"sample_rate: {sample_rate} FPS | diversity_threshold: {diversity_threshold})"
    )

    video_reader = open_video_reader(video_path)
    total_frames, fps = get_video_info(video_reader)
    skip_frames = int(skip_duration * fps)

    # ------------------------------------------------------------------
    # Phase 1 — Shot detection
    # ------------------------------------------------------------------
    try:
        shots, fps, method = detect_shots(video_path, scene_threshold, skip_frames)
    except Exception as e:
        logger.error(f"  Phase 1 shot detection failed for {video_path}: {e}")
        return

    logger.info(f"  Phase 1 [{method}]: {len(shots)} shots detected.")

    if not shots:
        logger.warning(f"  No shots detected — skipping {video_name}.")
        return

    # ------------------------------------------------------------------
    # Phase 2 — Dynamic Intra-Shot Extraction
    # ------------------------------------------------------------------
    video_out_dir = os.path.join(output_dir, name_no_ext)
    os.makedirs(video_out_dir, exist_ok=True)

    metadata = []

    for shot_idx, (start_frame, end_frame) in enumerate(
        tqdm(shots, desc=f"  {name_no_ext} Phase2", leave=False)
    ):
        keyframes = extract_dynamic_keyframes_for_shot(
            video_reader,
            start_frame,
            end_frame,
            fps,
            sample_rate,
            diversity_threshold,
            embedding_service=embedding_service,
        )

        if not keyframes:
            logger.warning(f"  Shot {shot_idx}: could not read any candidate frame — skipped.")
            continue

        for (best_idx, best_pil) in keyframes:
            best_time = best_idx / fps

            frame_id  = f"{name_no_ext}_frame_{best_idx:06d}"
            save_path = os.path.join(video_out_dir, f"{frame_id}.jpg")
            # Preserve the decoded frame dimensions. Models resize their own
            # inputs, but the canonical keyframe remains at source resolution.
            best_pil.save(save_path, "JPEG", quality=95, optimize=True)

            metadata.append({
                "shot_id":       frame_id,
                "video_source":  video_name,
                "start_frame":   int(start_frame),
                "end_frame":     int(end_frame),
                "start_time":    round(start_frame / fps, 4),
                "end_time":      round(end_frame   / fps, 4),
                "best_frame":    int(best_idx),
                "best_time":     round(best_time, 4),
                "keyframe_path": save_path,
            })

    logger.info(f"  Phase 2: Saved {len(metadata)} keyframes → {video_out_dir}")

    if save_json and metadata:
        json_path = os.path.join(video_out_dir, f"{name_no_ext}_shots.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"  Metadata saved: {json_path}")


# ---------------------------------------------------------------------------
# Fixed-interval keyframe extraction (no SigLIP shot detection at Phase 1)
# ---------------------------------------------------------------------------

def extract_keyframes_fixed_interval(
    video_path: str,
    output_dir: str,
    interval: float = 1.25,
    save_json: bool = True,
) -> list[dict]:
    """
    Extract one keyframe every `interval` seconds from a video, completely
    bypassing PySceneDetect / SigLIP-based shot detection.

    Each sampled frame is saved as a JPEG and recorded in the metadata list
    with the same schema used by extract_keyframes_from_video so that the
    rest of the pipeline (Qwen embedding, OCR, …) is unaffected.

    Args:
        video_path:  Path to the input video.
        output_dir:  Root directory for saved images and JSON.
        interval:    Time between consecutive keyframes in seconds (default 1.25).
        save_json:   Write per-video JSON metadata file when True.

    Returns:
        List of metadata dicts (same schema as extract_keyframes_from_video).
    """
    if interval <= 0:
        raise ValueError(f"interval must be positive, got {interval}")

    video_name  = os.path.basename(video_path)
    name_no_ext = os.path.splitext(video_name)[0]
    skip_duration = get_skip_duration(video_name)

    logger.info(
        f"Fixed-interval extraction: {video_name}  "
        f"(intro skip: {skip_duration}s | interval: {interval}s)"
    )

    video_reader = open_video_reader(video_path)
    total_frames, fps = get_video_info(video_reader)
    skip_frames  = int(skip_duration * fps)
    step_frames  = max(1, int(interval * fps))

    # Build the list of frame indices to sample
    frame_indices = list(range(skip_frames, total_frames, step_frames))
    if not frame_indices:
        logger.warning(f"  No frames to sample for {video_name} — skipping.")
        return []

    logger.info(
        f"  Sampling {len(frame_indices)} frames "
        f"(every {step_frames} frames ≈ {interval}s)"
    )

    video_out_dir = os.path.join(output_dir, name_no_ext)
    os.makedirs(video_out_dir, exist_ok=True)

    metadata: list[dict] = []

    # Decode in one batch; fall back to individual reads on failure
    valid_idxs, pil_images = read_frames_batch(video_reader, frame_indices)

    for frame_idx, pil_image in tqdm(
        zip(valid_idxs, pil_images),
        total=len(valid_idxs),
        desc=f"  {name_no_ext} fixed-interval",
        leave=False,
    ):
        frame_time = frame_idx / fps
        frame_id   = f"{name_no_ext}_frame_{frame_idx:06d}"
        save_path  = os.path.join(video_out_dir, f"{frame_id}.jpg")
        pil_image.save(save_path, "JPEG", quality=95, optimize=True)

        metadata.append({
            "shot_id":       frame_id,
            "video_source":  video_name,
            # For fixed-interval mode the "shot" is defined as the half-interval
            # window around the sampled frame so downstream code has sensible
            # start/end times.
            "start_frame":   max(0, frame_idx - step_frames // 2),
            "end_frame":     min(total_frames - 1, frame_idx + step_frames // 2),
            "start_time":    round(max(0.0, frame_time - interval / 2), 4),
            "end_time":      round(min(total_frames / fps, frame_time + interval / 2), 4),
            "best_frame":    int(frame_idx),
            "best_time":     round(frame_time, 4),
            "keyframe_path": save_path,
        })

    logger.info(f"  Fixed-interval: saved {len(metadata)} keyframes → {video_out_dir}")

    if save_json and metadata:
        json_path = os.path.join(video_out_dir, f"{name_no_ext}_shots.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"  Metadata saved: {json_path}")

    return metadata


# ---------------------------------------------------------------------------
# Directory-level helpers
# ---------------------------------------------------------------------------

def _common_kwargs(args):
    return dict(
        scene_threshold     = args.scene_threshold,
        sample_rate         = args.sample_rate,
        diversity_threshold = args.diversity_threshold,
        save_json           = not args.no_json,
    )


def process_directory(directory_path, output_dir, **kw):
    if not os.path.exists(directory_path):
        logger.error(f"Directory not found: {directory_path}")
        return
    video_files = (
        glob.glob(os.path.join(directory_path, "**", "*.mp4"), recursive=True)
        + glob.glob(os.path.join(directory_path, "**", "*.avi"), recursive=True)
    )
    logger.info(f"Found {len(video_files)} video(s) in: {directory_path}")
    for vp in tqdm(video_files, desc="Videos"):
        extract_keyframes_from_video(vp, output_dir, **kw)


def process_specific_folder(folder_name, output_dir, root_dir=settings.VIDEO_DIR, **kw):
    process_directory(os.path.join(root_dir, folder_name), output_dir, **kw)


def process_root(output_dir, root_dir=settings.VIDEO_DIR, **kw):
    process_directory(root_dir, output_dir, **kw)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Two-phase dynamic keyframe extraction: PySceneDetect + SigLIP2 diversity sampling.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Phase 1 — scene_threshold guide:
  15  → very sensitive (catches subtle cuts) → more shots
  27  → balanced default
  40  → coarse (only hard cuts)             → fewer shots

Phase 2 — diversity_threshold guide:
  0.90 → very sensitive, will save many frames per shot (slight movements detected)
  0.85 → balanced default
  0.70 → coarse, will only save new frames on major visual changes within a shot
        """,
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video_path", type=str,
                       help="Path to a single video file.")
    group.add_argument("--folder",     type=str,
                       help="Subfolder name in VIDEO_DIR (e.g. Videos_K01).")
    group.add_argument("--dir",        type=str,
                       help="Custom directory to process recursively.")
    group.add_argument("--all",        action="store_true",
                       help="Process the entire configured VIDEO_DIR.")

    parser.add_argument("--output_dir", type=str, default=settings.FRAME_DIR,
                        help=f"Output directory (default: {settings.FRAME_DIR}).")

    # Phase 1
    parser.add_argument("--scene_threshold", type=float, default=27.0,
                        help="Shot-detection sensitivity (default: 27.0). "
                             "Higher = fewer shots, lower = more shots.")

    # Phase 2
    parser.add_argument("--sample_rate", type=float, default=1.0,
                        help="Frames to sample per second within each shot (default: 1.0 FPS).")
    parser.add_argument("--diversity_threshold", type=float, default=0.85,
                        help="SigLIP similarity threshold to trigger a new keyframe (default: 0.85).")
    parser.add_argument("--no_json", action="store_true",
                        help="Disable per-video JSON metadata files.")

    args = parser.parse_args()

    # Load SigLIP2 once
    siglip_service.load_model()

    kw = _common_kwargs(args)

    if args.video_path:
        os.makedirs(args.output_dir, exist_ok=True)
        extract_keyframes_from_video(args.video_path, args.output_dir, **kw)
    elif args.folder:
        process_specific_folder(args.folder, args.output_dir, **kw)
    elif args.dir:
        process_directory(args.dir, args.output_dir, **kw)
    elif args.all:
        process_root(args.output_dir, **kw)
