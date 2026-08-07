"""
extract_keyframes_qwen.py

Two-phase keyframe extraction pipeline (Qwen3-VL-Embedding-2B variant):

  Phase 1 — Shot Detection (fast, lightweight):
      Use PySceneDetect (HSV ContentDetector) to split the video into shots.
      Falls back to a built-in Color-Histogram (Bhattacharyya) detector if
      PySceneDetect is not installed.

  Phase 2 — Best-Frame Selection (quality + semantic):
      For each shot, sample --n_candidates evenly-spaced candidate frames.
      Score each candidate by:
          score = sharpness_weight  * sharpness_norm      (Laplacian variance)
                + represent_weight  * representativeness  (mean cosine-sim to peers)

      Representativeness is computed via Qwen3-VL-Embedding-2B:
        - Encode all N candidate frames in ONE batch call  → (N, 2048) embeddings
        - Build N×N cosine-similarity matrix (dot product of L2-normed vecs)
        - represent_score[i] = mean cosine-sim of frame i to all other frames
        - Normalise to [0, 1] and blend with sharpness score

      → Only ONE Qwen embedding batch-call per shot (n_candidates frames at once),
        reducing model calls by ~10–50× compared to per-frame approaches.

      Save the highest-scoring frame as the shot's keyframe.

Usage:
    # Single video
    python scripts/extract_keyframes_qwen.py \\
        --video_path /path/to/video.mp4 \\
        --output_dir ../data_aic/keyframes_qwen

    # Tuned
    python scripts/extract_keyframes_qwen.py \\
        --video_path /path/to/video.mp4 \\
        --scene_threshold 27.0 \\
        --n_candidates 5 \\
        --sharpness_weight 0.3 \\
        --output_dir ../data_aic/keyframes_qwen

    # Folder / dir / all
    python scripts/extract_keyframes_qwen.py --folder Videos_K01
    python scripts/extract_keyframes_qwen.py --dir /path/to/videos/
    python scripts/extract_keyframes_qwen.py --all

Arg guide:
  --scene_threshold   27.0   Higher → fewer shots detected (coarser cuts only)
                             Lower  → more shots detected (catches subtle cuts)
  --n_candidates      5      Frames sampled per shot for scoring (3–7 is typical)
  --sharpness_weight  0.3    Weight for sharpness vs Qwen representativeness
                             0.0 = pure Qwen representativeness, 1.0 = pure sharpness
  --min_shot_frames   15     Shots shorter than this are merged into one frame
"""

import os
import time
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
from backend.app.services.ai.qwen_embedding import qwen_embedding_service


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


def get_video_info(video_path: str):
    """Return (total_frames: int, fps: float)."""
    with _suppress_cv2_stderr():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    return total_frames, fps


def read_frame_at(video_path: str, frame_idx: int):
    """
    Read a single frame by index. Returns (bgr_frame, rgb_pil_image) or (None, None).
    BGR kept separately so we can compute Laplacian sharpness without re-converting.
    """
    with _suppress_cv2_stderr():
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, bgr = cap.read()
        cap.release()
    if not ret or bgr is None:
        return None, None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return bgr, Image.fromarray(rgb)


# ---------------------------------------------------------------------------
# Phase 1 — Shot Detection
# ---------------------------------------------------------------------------

def detect_shots_pyscenedetect(video_path: str, threshold: float, skip_frames: int = 0):
    """
    Use PySceneDetect's ContentDetector (HSV-space) for fast shot detection.
    Returns list of (start_frame, end_frame) tuples (0-indexed, inclusive).
    """
    from scenedetect import detect, ContentDetector, open_video

    scenes = detect(video_path, ContentDetector(threshold=threshold))
    _v  = open_video(video_path)
    fps = float(_v.frame_rate)

    shots = []
    for start_tc, end_tc in scenes:
        s = start_tc.frame_num
        e = end_tc.frame_num - 1
        if e < skip_frames:
            continue
        s = max(s, skip_frames)
        shots.append((s, e))
    return shots, fps


def detect_shots_histogram(video_path: str, threshold: float = 0.35, skip_frames: int = 0):
    """
    Fallback shot detector using per-frame HSV colour-histogram Bhattacharyya distance.
    Returns list of (start_frame, end_frame) tuples and fps.
    """
    with _suppress_cv2_stderr():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if skip_frames > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, skip_frames)

        shots      = []
        shot_start = skip_frames
        prev_hist  = None
        frame_idx  = skip_frames

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                dist = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if dist > threshold:
                    shots.append((shot_start, frame_idx - 1))
                    shot_start = frame_idx
            prev_hist  = hist
            frame_idx += 1
        cap.release()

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
        hist_threshold = min(0.45, max(0.15, scene_threshold / 100.0))
        shots, fps = detect_shots_histogram(video_path, hist_threshold, skip_frames)
        return shots, fps, "Histogram"


# ---------------------------------------------------------------------------
# Phase 2 — Best-Frame Selection
# ---------------------------------------------------------------------------

# Maximum size (longest side) for images fed to the Qwen embedding model.
# 512 keeps input tokens low while retaining enough visual detail.
EMBED_SIZE = 512


def _resize_for_embed(pil_img: Image.Image, max_size: int = EMBED_SIZE) -> Image.Image:
    """
    Resize *pil_img* so its longest side equals *max_size*, preserving aspect ratio.
    Returns a new PIL Image; the original is not modified.
    """
    w, h = pil_img.size
    if max(w, h) <= max_size:
        return pil_img  # already small enough — skip copy
    scale = max_size / max(w, h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    return pil_img.resize((new_w, new_h), Image.LANCZOS)


def compute_sharpness(bgr_frame: np.ndarray) -> float:
    """
    Laplacian variance — higher = sharper frame.
    Computed on the luminance channel of a small 256×144 thumbnail for speed.
    """
    small = cv2.resize(bgr_frame, (256, 144), interpolation=cv2.INTER_AREA)
    gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def sample_candidate_indices(start: int, end: int, n: int) -> list:
    """
    Return up to *n* evenly-spaced frame indices within [start, end].
    Always includes a frame near the middle; adds more around it as n grows.
    """
    if n <= 0:
        return []
    length = end - start + 1
    if length <= 1 or n == 1:
        return [start + (length - 1) // 2]
    if length <= n:
        return list(range(start, end + 1))
    indices = [int(start + i * (length - 1) / (n - 1)) for i in range(n)]
    return sorted(set(indices))


def score_and_pick_best(
    video_path: str,
    start: int,
    end: int,
    n_candidates: int,
    sharpness_weight: float,
) -> tuple:
    """
    Phase 2 for a single shot [start, end].

    Steps:
      1. Sample n_candidates candidate frame indices.
      2. Read + compute Laplacian sharpness for each.
      3. Encode all candidates with Qwen3-VL-Embedding-2B in ONE batch call.
         → embeddings shape: (N, 2048), L2-normalized.
      4. Compute representativeness = mean cosine-sim to all other candidates.
         (identical to SigLIP pipeline: sim_matrix = embeddings @ embeddings.T)
      5. Combine: score = sharpness_weight * sharp_norm + represent_weight * represent_norm
      6. Return (best_frame_idx, best_pil_image, None).

    Returns (None, None, None) on complete read failure.
    """
    represent_weight = 1.0 - sharpness_weight
    indices  = sample_candidate_indices(start, end, n_candidates)

    bgr_frames  = []
    pil_images  = []
    valid_idxs  = []

    for idx in indices:
        bgr, pil = read_frame_at(video_path, idx)
        if bgr is None:
            continue
        bgr_frames.append(bgr)
        pil_images.append(pil)
        valid_idxs.append(idx)

    if not valid_idxs:
        return None, None, None

    # ---- Sharpness ----
    sharpness_vals = np.array([compute_sharpness(b) for b in bgr_frames], dtype=np.float32)
    sharp_max  = sharpness_vals.max()
    sharp_norm = (sharpness_vals / sharp_max) if sharp_max > 0 else np.zeros_like(sharpness_vals)

    # ---- Qwen representativeness ----
    if len(pil_images) == 1:
        represent_norm = np.array([1.0], dtype=np.float32)
    else:
        # Resize to 512px (longest side) before embedding to reduce token count.
        # Sharpness was already computed on the original full-res BGR frames above.
        embed_images = [_resize_for_embed(img) for img in pil_images]
        # One batch call → (N, 2048) L2-normalised embeddings
        embeddings = qwen_embedding_service.get_image_embeddings_batch(embed_images)  # (N, 2048)
        # Cosine-sim matrix (dot product works because embeddings are L2-normed)
        sim_matrix = embeddings @ embeddings.T   # (N, N)
        np.fill_diagonal(sim_matrix, 0.0)
        represent_raw  = sim_matrix.sum(axis=1) / max(1, len(pil_images) - 1)
        r_min, r_max   = represent_raw.min(), represent_raw.max()
        represent_norm = (
            (represent_raw - r_min) / (r_max - r_min)
            if r_max > r_min else np.ones_like(represent_raw)
        )

    # ---- Combined score ----
    scores   = sharpness_weight * sharp_norm + represent_weight * represent_norm
    best_i   = int(scores.argmax())
    best_idx = valid_idxs[best_i]
    best_pil = pil_images[best_i]

    return best_idx, best_pil, None   # timestamp computed by caller


# ---------------------------------------------------------------------------
# Per-video pipeline
# ---------------------------------------------------------------------------

def extract_keyframes_from_video(
    video_path: str,
    output_dir: str,
    scene_threshold: float  = 27.0,
    n_candidates: int       = 5,
    sharpness_weight: float = 0.3,
    min_shot_frames: int    = 15,
    save_json: bool         = True,
):
    """
    Full two-phase keyframe extraction for a single video.

    Args:
        video_path:        Path to the input video.
        output_dir:        Root directory for saved images and JSON.
        scene_threshold:   Phase 1 sensitivity (PySceneDetect: 27.0 default).
                           Higher → fewer shots, lower → more shots.
        n_candidates:      Number of candidate frames sampled per shot (default 5).
        sharpness_weight:  Weight for sharpness in combined score (0–1, default 0.3).
        min_shot_frames:   Shots shorter than this use only 1 candidate frame.
        save_json:         Write per-video JSON metadata when True.
    """
    video_name    = os.path.basename(video_path)
    name_no_ext   = os.path.splitext(video_name)[0]
    skip_duration = get_skip_duration(video_name)

    video_start_time = time.perf_counter()
    logger.info(
        f"Processing: {video_name}  "
        f"(intro skip: {skip_duration}s | threshold: {scene_threshold} | "
        f"n_candidates: {n_candidates} | sharpness_weight: {sharpness_weight})"
    )

    total_frames, fps = get_video_info(video_path)
    skip_frames = int(skip_duration * fps)

    # ------------------------------------------------------------------
    # Phase 1 — Shot detection
    # ------------------------------------------------------------------
    phase1_start = time.perf_counter()
    try:
        shots, fps, method = detect_shots(video_path, scene_threshold, skip_frames)
    except Exception as e:
        logger.error(f"  Phase 1 shot detection failed for {video_path}: {e}")
        return
    phase1_elapsed = time.perf_counter() - phase1_start

    logger.info(
        f"  Phase 1 [{method}]: {len(shots)} shots detected  "
        f"[{phase1_elapsed:.2f}s]"
    )

    if not shots:
        logger.warning(f"  No shots detected — skipping {video_name}.")
        return

    # ------------------------------------------------------------------
    # Phase 2 — Best-frame selection per shot
    # ------------------------------------------------------------------
    video_out_dir = os.path.join(output_dir, name_no_ext)
    os.makedirs(video_out_dir, exist_ok=True)

    metadata = []

    phase2_start = time.perf_counter()
    for shot_idx, (start_frame, end_frame) in enumerate(
        tqdm(shots, desc=f"  {name_no_ext} Phase2", leave=False)
    ):
        shot_length = end_frame - start_frame + 1
        n_cands = 1 if shot_length < min_shot_frames else min(n_candidates, shot_length)

        best_idx, best_pil, _ = score_and_pick_best(
            video_path, start_frame, end_frame, n_cands, sharpness_weight
        )

        if best_idx is None or best_pil is None:
            logger.warning(f"  Shot {shot_idx}: could not read any candidate frame — skipped.")
            continue

        best_time = best_idx / fps

        # Save as JPEG (max 960×540, quality 60)
        thumb = best_pil.copy()
        thumb.thumbnail((960, 540), Image.LANCZOS)

        shot_id   = f"{name_no_ext}_shot_{shot_idx:04d}"
        save_path = os.path.join(video_out_dir, f"{shot_id}.jpg")
        thumb.save(save_path, "JPEG", quality=60, optimize=True)

        metadata.append({
            "shot_id":       shot_id,
            "video_source":  video_name,
            "start_frame":   int(start_frame),
            "end_frame":     int(end_frame),
            "start_time":    round(start_frame / fps, 4),
            "end_time":      round(end_frame   / fps, 4),
            "best_frame":    int(best_idx),
            "best_time":     round(best_time, 4),
            "keyframe_path": save_path,
        })
    phase2_elapsed = time.perf_counter() - phase2_start

    logger.info(
        f"  Phase 2: Saved {len(metadata)} keyframes → {video_out_dir}  "
        f"[{phase2_elapsed:.2f}s]"
    )

    if save_json and metadata:
        json_path = os.path.join(video_out_dir, f"{name_no_ext}_shots.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"  Metadata saved: {json_path}")

    total_elapsed = time.perf_counter() - video_start_time
    logger.info(
        f"  ✓ Done [{video_name}]: total={total_elapsed:.2f}s  "
        f"(phase1={phase1_elapsed:.2f}s | phase2={phase2_elapsed:.2f}s)"
    )
    return total_elapsed


# ---------------------------------------------------------------------------
# Directory-level helpers
# ---------------------------------------------------------------------------

def _common_kwargs(args):
    return dict(
        scene_threshold  = args.scene_threshold,
        n_candidates     = args.n_candidates,
        sharpness_weight = args.sharpness_weight,
        min_shot_frames  = args.min_shot_frames,
        save_json        = not args.no_json,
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
    dir_start = time.perf_counter()
    timings = []
    for vp in tqdm(video_files, desc="Videos"):
        elapsed = extract_keyframes_from_video(vp, output_dir, **kw)
        if elapsed is not None:
            timings.append((os.path.basename(vp), elapsed))
    dir_elapsed = time.perf_counter() - dir_start
    if timings:
        logger.info(
            f"Directory summary — {len(timings)} video(s) processed in {dir_elapsed:.2f}s total  "
            f"(avg {dir_elapsed / len(timings):.2f}s/video)"
        )
        for name, t in timings:
            logger.info(f"  {name}: {t:.2f}s")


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
        description="Two-phase keyframe extraction: PySceneDetect + Qwen3-VL-Embedding-2B scoring.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Phase 1 — scene_threshold guide:
  15  → very sensitive (catches subtle cuts) → more shots
  27  → balanced default
  40  → coarse (only hard cuts)             → fewer shots

Phase 2 — sharpness_weight guide:
  0.0 → pure Qwen representativeness (most semantically central frame)
  0.3 → default (light sharpness preference, mostly semantic)
  0.7 → heavily prefer sharp frames (may sacrifice semantic centrality)
  1.0 → pure sharpness (fastest, Qwen embedding disabled entirely)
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
    parser.add_argument("--n_candidates", type=int, default=5,
                        help="Candidate frames sampled per shot (default: 5).")
    parser.add_argument("--sharpness_weight", type=float, default=0.3,
                        help="Sharpness weight in combined score 0–1 (default: 0.3). "
                             "0 = pure Qwen representativeness, 1 = pure sharpness.")
    parser.add_argument("--min_shot_frames", type=int, default=15,
                        help="Shots shorter than this use only 1 candidate (default: 15).")
    parser.add_argument("--no_json", action="store_true",
                        help="Disable per-video JSON metadata files.")

    args = parser.parse_args()

    # Load Qwen embedding model once (skip if pure-sharpness mode)
    if args.sharpness_weight < 1.0:
        qwen_embedding_service.load_model()
    else:
        logger.info("sharpness_weight=1.0 → Qwen embedding disabled, using sharpness only.")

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
