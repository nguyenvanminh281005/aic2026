"""
extract_keyframes_transnetv2.py

Extract keyframes from videos using TransNetV2 (PyTorch) for shot boundary detection.
Uses the locally cloned inference-pytorch/ directory — no pip install required.

Weights file must be generated once with:
    cd transnetv2/inference-pytorch && python convert_weights.py
which produces: transnetv2/inference-pytorch/transnetv2-pytorch-weights.pth

Usage:
    # Single video (default: 5-min chunks)
    python scripts/extract_keyframes_transnetv2.py --video_path /path/to/video.mp4

    # Custom chunk size (e.g. 2 minutes to save RAM, 10 minutes if you have lots of RAM)
    python scripts/extract_keyframes_transnetv2.py --video_path /path/to/video.mp4 --chunk_minutes 2

    # Specific subfolder inside VIDEO_DIR
    python scripts/extract_keyframes_transnetv2.py --folder Videos_K01

    # Arbitrary directory (recursive)
    python scripts/extract_keyframes_transnetv2.py --dir /path/to/videos/

    # Entire configured VIDEO_DIR
    python scripts/extract_keyframes_transnetv2.py --all

Memory guide (--chunk_minutes):
    2  min → ~360 MB RAM  (safe for 8 GB systems)
    5  min → ~900 MB RAM  (default, good for 16 GB)
    10 min → ~1.8 GB RAM  (fast but needs 32 GB+)

TransNetV2 repo: https://github.com/soCzech/TransNetV2
"""

import os
import sys
import glob
import json
import cv2
import numpy as np
import contextlib
from pathlib import Path
from tqdm import tqdm
from loguru import logger


@contextlib.contextmanager
def _suppress_cv2_stderr():
    """
    Suppress C-level stderr during OpenCV/FFmpeg operations.

    FFmpeg's libavcodec prints warnings like 'mmco: unref short failure'
    directly to file descriptor 2 (stderr), bypassing Python's sys.stderr.
    The only reliable way to silence them is to temporarily redirect fd 2
    to /dev/null at the OS level.
    """
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stderr_fd = os.dup(2)
    os.dup2(devnull_fd, 2)
    try:
        yield
    finally:
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stderr_fd)
        os.close(devnull_fd)

# ---------------------------------------------------------------------------
# Paths to the cloned inference-pytorch/ directory
# ---------------------------------------------------------------------------

_REPO_ROOT        = Path(__file__).parent.parent          # backend/
_INFERENCE_PT_DIR = _REPO_ROOT / "transnetv2" / "inference-pytorch"
_WEIGHTS_PT_PATH  = _INFERENCE_PT_DIR / "transnetv2-pytorch-weights.pth"

# Add project root so backend.app.core.config is importable
sys.path.append(str(_REPO_ROOT.parent))

from backend.app.core.config import settings


# ---------------------------------------------------------------------------
# Intro-skip patterns (mirror from prepare_data.py)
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
# Model loader
# ---------------------------------------------------------------------------

def load_transnet():
    """
    Load TransNetV2 (PyTorch) from the cloned inference-pytorch/ directory.

    Requirements: pip install torch
    Weights:      cd transnetv2/inference-pytorch && python convert_weights.py
    """
    if not _INFERENCE_PT_DIR.is_dir():
        logger.error(f"PyTorch inference directory not found: {_INFERENCE_PT_DIR}")
        sys.exit(1)
    if not _WEIGHTS_PT_PATH.is_file():
        logger.error(
            f"PyTorch weights not found at {_WEIGHTS_PT_PATH}.\n"
            "Generate them first:\n"
            f"  cd {_INFERENCE_PT_DIR}\n"
            "  python convert_weights.py"
        )
        sys.exit(1)

    pt_path = str(_INFERENCE_PT_DIR)
    if pt_path not in sys.path:
        sys.path.insert(0, pt_path)

    try:
        import torch
        from transnetv2_pytorch import TransNetV2

        model = TransNetV2()
        state_dict = torch.load(str(_WEIGHTS_PT_PATH), map_location="cpu")
        model.load_state_dict(state_dict)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.eval().to(device)
        logger.info(f"TransNetV2 loaded [device={device}].")
        return model
    except ImportError as e:
        logger.error(
            f"Cannot import TransNetV2 from {_INFERENCE_PT_DIR}: {e}\n"
            "Install PyTorch: pip install torch"
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# Frame reading helpers
# ---------------------------------------------------------------------------

def _get_video_info(video_path: str):
    """Return (total_frames: int, fps: float) for a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total_frames, fps


def read_chunk_frames_small(video_path: str, start_frame: int, num_frames: int):
    """
    Read *num_frames* frames starting at *start_frame* and resize each one to
    27x48 (TransNetV2 input size) **immediately** before appending.

    This keeps peak RAM usage at ~14 MB per chunk regardless of source resolution
    (e.g. 1080p full-res would be ~23 GB for the same number of frames).

    Returns np.ndarray of shape (N, 27, 48, 3) uint8 RGB.
    N may be less than num_frames at the end of the video.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        # Resize to 27x48 RIGHT HERE — never accumulate full-res frames in RAM
        small = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_LINEAR)
        frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    cap.release()

    if not frames:
        raise RuntimeError(f"Read 0 frames at position {start_frame} in {video_path}")

    return np.stack(frames).astype(np.uint8)


def extract_frame_at(video_path: str, timestamp_sec: float):
    """Extract a single RGB frame at timestamp_sec. Returns None on failure."""
    with _suppress_cv2_stderr():
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)
            ret, frame = cap.read()
            cap.release()
            if ret:
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    try:
        import av
        container = av.open(video_path)
        stream = container.streams.video[0]
        pts = int(timestamp_sec / stream.time_base)
        container.seek(pts, stream=stream)
        for frame in container.decode(video=0):
            return frame.to_ndarray(format="rgb24")
    except Exception as e:
        logger.error(f"PyAV frame extraction failed for {video_path}: {e}")

    return None


# ---------------------------------------------------------------------------
# Shot boundary detection — chunked to control RAM usage
# ---------------------------------------------------------------------------

def _resize_frames_for_transnet(frames: np.ndarray) -> np.ndarray:
    """Resize (N, H, W, 3) → (N, 27, 48, 3) uint8. TransNetV2 input size."""
    return np.stack(
        [cv2.resize(f, (48, 27), interpolation=cv2.INTER_LINEAR) for f in frames]
    ).astype(np.uint8)


def _run_transnet_on_frames(model, small_frames: np.ndarray) -> np.ndarray:
    """
    Run TransNetV2 sliding-window inference on pre-resized (N, 27, 48, 3) frames.
    Returns per-frame boundary probabilities: np.ndarray of shape (N,).
    """
    import torch

    device = next(model.parameters()).device

    # Padding mirrors TF predict_frames() sliding-window strategy
    no_padded_start = 25
    no_padded_end   = 25 + 50 - (len(small_frames) % 50 if len(small_frames) % 50 != 0 else 50)

    padded = np.concatenate(
        [small_frames[[0]]] * no_padded_start
        + [small_frames]
        + [small_frames[[-1]]] * no_padded_end,
        axis=0,
    )

    predictions = []
    ptr = 0
    with torch.no_grad():
        while ptr + 100 <= len(padded):
            window = padded[ptr: ptr + 100]
            inp    = torch.from_numpy(window).unsqueeze(0).to(device)  # (1,100,27,48,3)
            single_pred, _ = model(inp)
            single_pred = torch.sigmoid(single_pred).cpu().numpy()
            predictions.append(single_pred[0, 25:75, 0])  # middle 50 frames
            ptr += 50

    return np.concatenate(predictions)[: len(small_frames)]


def _predictions_to_scenes(predictions: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Convert per-frame boundary probabilities → (start_frame, end_frame) pairs.
    Mirrors TransNetV2.predictions_to_scenes() from the TF inference code.
    """
    predictions = (predictions > threshold).astype(np.uint8)
    scenes = []
    t, t_prev, start = -1, 0, 0
    for i, t in enumerate(predictions):
        if t_prev == 1 and t == 0:
            start = i
        if t_prev == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        t_prev = t
    if t == 0:
        scenes.append([start, i])
    if len(scenes) == 0:
        return np.array([[0, len(predictions) - 1]], dtype=np.int32)
    return np.array(scenes, dtype=np.int32)


def detect_shots(model, video_path: str, threshold: float = 0.5,
                 chunk_minutes: float = 5.0):
    """
    Detect shot boundaries in *video_path* using TransNetV2, processing the video
    in time-based chunks to keep RAM usage under control.

    Memory usage is roughly proportional to chunk_minutes:
        chunk_minutes=2   → ~360 MB  (safe for 8 GB systems)
        chunk_minutes=5   → ~900 MB  (default, good for 16 GB)
        chunk_minutes=10  → ~1.8 GB  (fast, needs 32 GB+)

    Chunks overlap by OVERLAP_FRAMES frames so that shot boundaries that fall
    exactly on a chunk edge are not missed. Duplicate detections from the overlap
    region are merged automatically.

    Args:
        model:         Loaded TransNetV2 PyTorch model.
        video_path:    Path to the video file.
        threshold:     Shot-boundary probability threshold (default 0.5).
                       Lower  → more keyframes (catches weak cuts).
                       Higher → fewer keyframes (only confident cuts).
        chunk_minutes: How many minutes of video to load into RAM per chunk.

    Returns:
        shots: list of (start_frame, end_frame) int tuples (0-indexed, inclusive).
        fps:   float — frames per second of the source video.
    """
    OVERLAP_FRAMES = 50  # overlap between consecutive chunks to avoid missing boundaries

    total_frames, fps = _get_video_info(video_path)
    chunk_frames = max(200, int(chunk_minutes * 60 * fps))  # at least 200 frames

    n_chunks = max(1, int(np.ceil(total_frames / chunk_frames)))
    logger.info(
        f"  {os.path.basename(video_path)}: {total_frames} frames @ {fps:.2f} fps  "
        f"→ {n_chunks} chunk(s) of ~{chunk_minutes:.1f} min  "
        f"(chunk_frames={chunk_frames})"
    )

    # Collect per-frame predictions across the whole video
    all_predictions = np.zeros(total_frames, dtype=np.float32)

    for chunk_idx in range(n_chunks):
        chunk_start = chunk_idx * chunk_frames
        # Extend the read window by OVERLAP_FRAMES on both sides so TransNetV2's
        # context window has enough frames near chunk boundaries.
        read_start  = max(0, chunk_start - OVERLAP_FRAMES)
        read_end    = min(total_frames, chunk_start + chunk_frames + OVERLAP_FRAMES)
        read_count  = read_end - read_start

        logger.info(
            f"  Chunk {chunk_idx + 1}/{n_chunks}: frames {read_start}–{read_end - 1}"
        )

        # Read this chunk already resized to 27x48 — peak RAM ~14 MB regardless of source resolution
        small_frames = read_chunk_frames_small(video_path, read_start, read_count)

        chunk_preds = _run_transnet_on_frames(model, small_frames)
        del small_frames

        # Map predictions back to global frame indices.
        # Only write the "core" region (not the overlap) to avoid double-counting.
        core_start_in_chunk = chunk_start - read_start          # offset within the read window
        core_end_in_chunk   = core_start_in_chunk + chunk_frames
        core_end_in_chunk   = min(core_end_in_chunk, len(chunk_preds))

        global_start = chunk_start
        global_end   = min(total_frames, chunk_start + chunk_frames)

        all_predictions[global_start:global_end] = (
            chunk_preds[core_start_in_chunk:core_end_in_chunk]
        )

        print(
            f"\r[TransNetV2] chunk {chunk_idx+1}/{n_chunks} done  "
            f"({global_end}/{total_frames} frames processed)",
            end="",
        )
    print()

    scenes = _predictions_to_scenes(all_predictions, threshold=threshold)
    shots  = [(int(s[0]), int(s[1])) for s in scenes]
    logger.info(f"  Detected {len(shots)} shots.")
    return shots, fps


# ---------------------------------------------------------------------------
# Keyframe extraction
# ---------------------------------------------------------------------------

def extract_keyframes_from_video(
    model,
    video_path: str,
    output_dir: str,
    threshold: float = 0.5,
    chunk_minutes: float = 5.0,
    save_json: bool = True,
):
    """
    Detect shots via TransNetV2 and save one keyframe (middle frame) per shot.

    Args:
        model:         Loaded TransNetV2 PyTorch model.
        video_path:    Path to the input video.
        output_dir:    Root directory for saved keyframe images and JSON metadata.
        threshold:     Shot-boundary probability threshold.
        chunk_minutes: Minutes of video to load per chunk (controls RAM usage).
        save_json:     Write per-video JSON metadata when True.
    """
    video_name    = os.path.basename(video_path)
    name_no_ext   = os.path.splitext(video_name)[0]
    skip_duration = get_skip_duration(video_name)

    logger.info(f"Processing: {video_name}  (intro skip: {skip_duration}s)")

    try:
        shots, fps = detect_shots(model, video_path,
                                  threshold=threshold, chunk_minutes=chunk_minutes)
    except Exception as e:
        logger.error(f"Shot detection failed for {video_path}: {e}")
        return

    video_out_dir = os.path.join(output_dir, name_no_ext)
    os.makedirs(video_out_dir, exist_ok=True)

    skip_frames = int(skip_duration * fps)
    metadata    = []

    for shot_idx, (start_frame, end_frame) in enumerate(shots):
        start_time = start_frame / fps
        end_time   = end_frame   / fps

        if end_time <= skip_duration:
            continue

        effective_start_frame = max(start_frame, skip_frames)
        mid_frame = (effective_start_frame + end_frame) // 2
        mid_time  = mid_frame / fps

        frame_rgb = extract_frame_at(video_path, mid_time)
        if frame_rgb is None:
            logger.warning(f"  Could not extract frame at {mid_time:.2f}s (shot {shot_idx}).")
            continue

        from PIL import Image
        pil_img = Image.fromarray(frame_rgb)
        pil_img.thumbnail((960, 540), Image.LANCZOS)

        shot_id   = f"{name_no_ext}_shot_{shot_idx:04d}"
        save_path = os.path.join(video_out_dir, f"{shot_id}.jpg")
        pil_img.save(save_path, "JPEG", quality=60, optimize=True)

        metadata.append({
            "shot_id":       shot_id,
            "video_source":  video_name,
            "start_frame":   int(start_frame),
            "end_frame":     int(end_frame),
            "start_time":    round(start_time, 4),
            "end_time":      round(end_time, 4),
            "mid_frame":     int(mid_frame),
            "mid_time":      round(mid_time, 4),
            "keyframe_path": save_path,
        })

    logger.info(f"  Saved {len(metadata)} keyframes to: {video_out_dir}")

    if save_json and metadata:
        json_path = os.path.join(video_out_dir, f"{name_no_ext}_shots.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"  Shot metadata saved: {json_path}")


# ---------------------------------------------------------------------------
# Directory-level processing
# ---------------------------------------------------------------------------

def process_directory(model, directory_path, output_dir,
                      threshold=0.5, chunk_minutes=5.0, save_json=True):
    """Recursively process all .mp4 / .avi videos in *directory_path*."""
    if not os.path.exists(directory_path):
        logger.error(f"Directory not found: {directory_path}")
        return
    video_files = (
        glob.glob(os.path.join(directory_path, "**", "*.mp4"), recursive=True)
        + glob.glob(os.path.join(directory_path, "**", "*.avi"), recursive=True)
    )
    logger.info(f"Found {len(video_files)} video(s) in: {directory_path}")
    for video_path in tqdm(video_files, desc="Videos"):
        extract_keyframes_from_video(model, video_path, output_dir,
                                     threshold=threshold, chunk_minutes=chunk_minutes,
                                     save_json=save_json)


def process_specific_folder(model, folder_name, output_dir,
                             root_dir=settings.VIDEO_DIR,
                             threshold=0.5, chunk_minutes=5.0, save_json=True):
    """Process a named subfolder inside root_dir (e.g. 'Videos_K01')."""
    target_path = os.path.join(root_dir, folder_name)
    process_directory(model, target_path, output_dir,
                      threshold=threshold, chunk_minutes=chunk_minutes, save_json=save_json)


def process_root(model, output_dir, root_dir=settings.VIDEO_DIR,
                 threshold=0.5, chunk_minutes=5.0, save_json=True):
    """Process the entire configured VIDEO_DIR."""
    process_directory(model, root_dir, output_dir,
                      threshold=threshold, chunk_minutes=chunk_minutes, save_json=save_json)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract keyframes from videos using TransNetV2 (PyTorch).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Memory guide (--chunk_minutes):
  --chunk_minutes 2   →  ~360 MB RAM   (safe for 8 GB systems)
  --chunk_minutes 5   →  ~900 MB RAM   (default, good for 16 GB)
  --chunk_minutes 10  →  ~1.8 GB RAM   (fast, needs 32 GB+)

Threshold guide (--threshold):
  --threshold 0.3  →  more keyframes  (catches weak/gradual cuts)
  --threshold 0.5  →  balanced        (default)
  --threshold 0.7  →  fewer keyframes (only hard cuts)
        """,
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video_path", type=str, help="Path to a single video file.")
    group.add_argument("--folder",     type=str,
                       help="Name of a specific subfolder in VIDEO_DIR (e.g. Videos_K01).")
    group.add_argument("--dir",        type=str,
                       help="Custom directory path to process recursively.")
    group.add_argument("--all",        action="store_true",
                       help="Process the entire configured VIDEO_DIR.")

    parser.add_argument(
        "--output_dir", type=str, default=settings.FRAME_DIR,
        help=f"Directory to save keyframes (default: {settings.FRAME_DIR}).",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Shot-boundary probability threshold (default: 0.5). "
             "Lower = more keyframes, higher = fewer keyframes.",
    )
    parser.add_argument(
        "--chunk_minutes", type=float, default=5.0,
        help="Minutes of video to load into RAM per chunk (default: 5.0). "
             "Lower this if your PC runs out of memory.",
    )
    parser.add_argument(
        "--no_json", action="store_true",
        help="Disable saving per-video JSON metadata files.",
    )

    args      = parser.parse_args()
    model     = load_transnet()
    save_json = not args.no_json

    if args.video_path:
        os.makedirs(args.output_dir, exist_ok=True)
        extract_keyframes_from_video(model, args.video_path, args.output_dir,
                                     threshold=args.threshold,
                                     chunk_minutes=args.chunk_minutes,
                                     save_json=save_json)
    elif args.folder:
        process_specific_folder(model, args.folder, args.output_dir,
                                threshold=args.threshold,
                                chunk_minutes=args.chunk_minutes,
                                save_json=save_json)
    elif args.dir:
        process_directory(model, args.dir, args.output_dir,
                          threshold=args.threshold,
                          chunk_minutes=args.chunk_minutes,
                          save_json=save_json)
    elif args.all:
        process_root(model, args.output_dir,
                     threshold=args.threshold,
                     chunk_minutes=args.chunk_minutes,
                     save_json=save_json)
