#!/usr/bin/env python3
"""
scan_video_metadata.py

Scans all .mp4 files under data_aic/ and collects per-video metadata
(fps, duration, frame_count, width, height, file_size_mb).
Saves results to data_aic/video_metadata.json.

Usage (from repo root):
    python -m backend.scripts.scan_video_metadata
    python -m backend.scripts.scan_video_metadata --data_dir ./data_aic --output ./data_aic/video_metadata.json
    python -m backend.scripts.scan_video_metadata --force   # re-scan everything
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# Try fast readers, fall back gracefully
# ---------------------------------------------------------------------------
try:
    import decord
    _USE_DECORD = True
except ImportError:
    _USE_DECORD = False

try:
    import cv2
    _USE_CV2 = True
except ImportError:
    _USE_CV2 = False

if not _USE_DECORD and not _USE_CV2:
    print("ERROR: neither 'decord' nor 'opencv-python' is installed.")
    sys.exit(1)


def extract_metadata(video_path: str) -> dict:
    result = {
        "path": video_path,
        "fps": None,
        "duration": None,
        "frame_count": None,
        "width": None,
        "height": None,
        "file_size_mb": round(os.path.getsize(video_path) / (1024 * 1024), 2),
        "success": False,
        "error": None,
    }
    try:
        if _USE_DECORD:
            vr = decord.VideoReader(video_path, num_threads=1)
            fps = float(vr.get_avg_fps())
            frame_count = len(vr)
            duration = frame_count / fps if fps > 0 else 0.0
            if frame_count > 0:
                frame = vr[0].asnumpy()
                height, width = frame.shape[:2]
            else:
                width = height = 0
        else:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0.0
            cap.release()

        result.update({
            "fps": round(fps, 4),
            "duration": round(duration, 4),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "success": True,
        })
    except Exception as e:
        result["error"] = str(e)
    return result


def video_id_from_path(video_path: str) -> str:
    """Return canonical video ID like 'L21_V001' from file path."""
    return Path(video_path).stem


def scan(data_dir: str, output_path: str, workers: int = 8, force: bool = False) -> None:
    data_dir = os.path.abspath(data_dir)
    output_path = os.path.abspath(output_path)

    print(f"[scan] Data dir  : {data_dir}")
    print(f"[scan] Output    : {output_path}")
    print(f"[scan] Workers   : {workers}")
    print(f"[scan] Force redo: {force}")

    # Load existing cache
    existing: dict = {}
    if not force and os.path.exists(output_path):
        with open(output_path, "r") as f:
            existing = json.load(f)
        print(f"[scan] Loaded {len(existing)} existing entries from cache.")

    # Find all mp4 files
    print("[scan] Discovering videos...")
    all_paths = sorted(str(p) for p in Path(data_dir).rglob("*.mp4"))
    print(f"[scan] Found {len(all_paths)} video files.")

    # Filter: only unprocessed or previously-failed
    to_process = []
    for p in all_paths:
        vid_id = video_id_from_path(p)
        if force or vid_id not in existing or not existing[vid_id].get("success"):
            to_process.append((vid_id, p))

    print(f"[scan] To process: {len(to_process)} videos.")
    if not to_process:
        print("[scan] Nothing to do. Use --force to re-scan everything.")
        return

    results: dict = dict(existing)
    done = 0
    errors = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(extract_metadata, path): vid_id
            for vid_id, path in to_process
        }
        for future in as_completed(future_map):
            vid_id = future_map[future]
            try:
                meta = future.result()
                results[vid_id] = meta
                if meta["success"]:
                    done += 1
                else:
                    errors += 1
                    print(f"  [WARN] {vid_id}: {meta['error']}")
            except Exception as e:
                errors += 1
                print(f"  [ERROR] {vid_id}: {e}")

            total_done = done + errors
            if total_done % 100 == 0 or total_done == len(to_process):
                elapsed = time.time() - t0
                rate = total_done / elapsed if elapsed > 0 else 0
                eta = (len(to_process) - total_done) / rate if rate > 0 else 0
                print(f"  Progress: {total_done}/{len(to_process)} "
                      f"[ok={done} err={errors}] rate={rate:.1f}/s ETA={eta:.0f}s")

        # Save incrementally every 200 done
        if (done + errors) % 200 == 0:
            with open(output_path, "w") as f:
                json.dump(results, f)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n[scan] Done in {elapsed:.1f}s  total={len(results)}  ok={done}  errors={errors}")
    print(f"[scan] Saved -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scan video files and collect metadata.")
    parser.add_argument("--data_dir", default="./data_aic",
                        help="Root directory containing video files (default: ./data_aic)")
    parser.add_argument("--output", default="./data_aic/video_metadata.json",
                        help="Output JSON file (default: ./data_aic/video_metadata.json)")
    parser.add_argument("--workers", type=int, default=8,
                        help="Parallel worker threads (default: 8)")
    parser.add_argument("--force", action="store_true",
                        help="Force re-scan even for cached entries")
    args = parser.parse_args()
    scan(args.data_dir, args.output, workers=args.workers, force=args.force)
