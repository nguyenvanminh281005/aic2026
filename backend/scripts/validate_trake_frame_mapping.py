"""Audit Parquet-to-video frame bookkeeping before running TRAKE retrieval."""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import pandas as pd


FRAME_SUFFIX = re.compile(r"_frame_(\d+)$")
REQUIRED_COLUMNS = {
    "video_source",
    "shot_id",
    "frame_idx",
    "start_time",
    "end_time",
}


def collect_rows(parquet_dir: Path) -> pd.DataFrame:
    files = sorted(parquet_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found under {parquet_dir}")

    frames = []
    for path in files:
        frame = pd.read_parquet(path, columns=list(REQUIRED_COLUMNS))
        frame["parquet_path"] = str(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def index_videos(video_dir: Path) -> dict[str, Path]:
    videos: dict[str, Path] = {}
    for suffix in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"):
        for path in video_dir.rglob(suffix):
            videos.setdefault(path.name, path)
    return videos


def validate_row(row: pd.Series, video_path: Path) -> None:
    frame_idx = int(row["frame_idx"])
    match = FRAME_SUFFIX.search(str(row["shot_id"]))
    if not match or int(match.group(1)) != frame_idx:
        raise AssertionError(
            f"shot_id/frame_idx mismatch: {row['shot_id']} vs {frame_idx}"
        )

    try:
        import decord

        reader = decord.VideoReader(str(video_path), ctx=decord.cpu(0), num_threads=1)
        frame_count = len(reader)
        fps = float(reader.get_avg_fps())
        decoded = reader[frame_idx].asnumpy() if 0 <= frame_idx < frame_count else None
    except ImportError:
        import cv2

        reader = cv2.VideoCapture(str(video_path))
        try:
            frame_count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(reader.get(cv2.CAP_PROP_FPS))
            reader.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = reader.read()
            decoded = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None
        finally:
            reader.release()

    if not 0 <= frame_idx < frame_count:
        raise AssertionError(
            f"Frame {frame_idx} is outside {video_path.name} (0..{frame_count - 1})"
        )
    if decoded is None:
        raise AssertionError(f"Could not decode frame {frame_idx} from {video_path.name}")
    if decoded.ndim != 3 or decoded.shape[2] != 3:
        raise AssertionError(f"Decoded frame has unexpected shape {decoded.shape}")

    if fps <= 0:
        raise AssertionError(f"Invalid FPS {fps} for {video_path.name}")
    timestamp = frame_idx / fps
    start_time = float(row["start_time"])
    end_time = float(row["end_time"])
    tolerance = max(0.1, 2.0 / fps)
    if timestamp < start_time - tolerance or timestamp > end_time + tolerance:
        raise AssertionError(
            f"Frame time {timestamp:.3f}s is outside shot "
            f"[{start_time:.3f}, {end_time:.3f}] for {row['shot_id']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Round-trip random TRAKE frame mappings through real videos"
    )
    parser.add_argument("--parquet_dir", type=Path, required=True)
    parser.add_argument("--video_dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rows = collect_rows(args.parquet_dir)
    videos = index_videos(args.video_dir)
    if not videos:
        raise FileNotFoundError(f"No videos found under {args.video_dir}")

    sample_count = min(args.samples, len(rows))
    sampled_indices = random.Random(args.seed).sample(range(len(rows)), sample_count)
    missing: list[str] = []
    for sample_number, row_index in enumerate(sampled_indices, start=1):
        row = rows.iloc[row_index]
        source_name = Path(str(row["video_source"])).name
        video_path = videos.get(source_name)
        if video_path is None:
            missing.append(source_name)
            continue
        validate_row(row, video_path)
        if sample_number % 25 == 0 or sample_number == sample_count:
            print(f"Validated {sample_number}/{sample_count}")

    if missing:
        unique = sorted(set(missing))
        raise FileNotFoundError(
            f"Missing {len(unique)} sampled video(s): {', '.join(unique[:10])}"
        )
    print(f"Frame mapping audit passed for {sample_count} random rows.")


if __name__ == "__main__":
    main()
