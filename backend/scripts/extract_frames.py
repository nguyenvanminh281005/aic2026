import os
import sys
import argparse
import glob
import pandas as pd
from pathlib import Path
from loguru import logger
from PIL import Image

# Adjust sys.path to be able to import from backend
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(backend_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.app.core.config import settings

def _find_video_files(directory: Path) -> dict:
    VIDEO_EXTENSIONS = (".mp4", ".avi")
    videos = {}
    for extension in VIDEO_EXTENSIONS:
        for path in glob.glob(str(directory / "**" / f"*{extension}"), recursive=True):
            p = Path(path)
            videos[p.name] = p
    return videos

def main():
    parser = argparse.ArgumentParser(description="Extract frames from videos based on shot_id in parquet files")
    parser.add_argument("--path_folder", type=str, required=True, help="Folder containing parquet files")
    parser.add_argument("--output_dir", type=str, default=settings.FRAME_DIR, help="Output directory for frames (e.g. keyframes_siglip)")
    parser.add_argument("--video_dir", type=str, default=settings.VIDEO_DIR, help="Directory containing original videos")
    args = parser.parse_args()

    import decord

    parquet_files = glob.glob(os.path.join(args.path_folder, "*.parquet"))
    if not parquet_files:
        logger.error(f"No parquet files found in {args.path_folder}")
        return

    output_dir = Path(args.output_dir).expanduser().resolve()
    video_dir = Path(args.video_dir).expanduser().resolve()
    
    # Map video filenames to full paths
    video_paths = _find_video_files(video_dir)
    logger.info(f"Found {len(video_paths)} videos in {video_dir}")

    for pf in parquet_files:
        logger.info(f"Processing parquet file: {pf}")
        try:
            df = pd.read_parquet(pf)
        except Exception as e:
            logger.error(f"Failed to read {pf}: {e}")
            continue
            
        if "video_source" not in df.columns or "shot_id" not in df.columns:
            logger.warning(f"Missing required columns ('video_source' or 'shot_id') in {pf}")
            continue

        # Group by video_source to open each video only once
        grouped = df.groupby("video_source")
        for video_source, group in grouped:
            if video_source not in video_paths:
                logger.warning(f"Video {video_source} not found in {video_dir}")
                continue

            video_path = video_paths[video_source]
            video_name_no_ext = os.path.splitext(video_source)[0]
            video_out_dir = output_dir / video_name_no_ext
            video_out_dir.mkdir(parents=True, exist_ok=True)

            logger.info(f"Extracting {len(group)} frames from {video_source}")
            try:
                vr = decord.VideoReader(str(video_path))
            except Exception as e:
                logger.error(f"Failed to open video {video_path}: {e}")
                continue

            for _, row in group.iterrows():
                shot_id = row["shot_id"]
                # shot_id format: L28_V012_frame_022114
                try:
                    frame_idx_str = str(shot_id).split("_frame_")[-1]
                    frame_idx = int(frame_idx_str)
                except Exception as e:
                    logger.error(f"Failed to parse frame_idx from shot_id {shot_id}: {e}")
                    continue

                if frame_idx >= len(vr):
                    logger.warning(f"frame_idx {frame_idx} is out of bounds for {video_source} (len {len(vr)})")
                    continue

                save_path = video_out_dir / f"{shot_id}.jpg"
                if save_path.exists():
                    continue

                try:
                    # decord gets the exact frame directly without needing fps math
                    rgb = vr[frame_idx].asnumpy()
                    pil_img = Image.fromarray(rgb)
                    pil_img.save(str(save_path), "JPEG", quality=95, optimize=True)
                except Exception as e:
                    logger.error(f"Failed to save frame {frame_idx} for {video_source}: {e}")

if __name__ == "__main__":
    main()
