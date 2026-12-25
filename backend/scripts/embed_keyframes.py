"""Step 1 of indexing: encode keyframes with each model into one .npz file per video.

    python -m backend.scripts.embed_keyframes                   # SigLIP2; skips videos already done
    python -m backend.scripts.embed_keyframes --model pe_core   # the second model, same keyframes
    python -m backend.scripts.embed_keyframes --force
"""

import argparse
import json

import numpy as np
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from backend.app.core.config import settings, split_csv
from backend.app.core.library import library, parse_frame_id, video_fps
from backend.app.services.embedding import embedder as siglip_embedder
from backend.app.services.pe_core import pe_embedder

MODELS = {
    "siglip2": (siglip_embedder, settings.embedding_dir),
    "pe_core": (pe_embedder, settings.pe_embedding_dir),
}
embedder, output_dir = MODELS["siglip2"]


def load_batch(paths):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return embedder.preprocess_images(images)


def slide_frames() -> dict[str, set[int]]:
    if not settings.slides_path.is_file():
        return {}
    frames: dict[str, set[int]] = {}
    for slide in json.loads(settings.slides_path.read_text(encoding="utf-8")):
        frames.setdefault(slide["video_id"], set()).add(slide["frame"])
    return frames


def pending_videos(groups: list[str], force: bool, output_dir) -> list[str]:
    videos = []
    for directory in sorted(settings.keyframe_dir.iterdir()):
        video_id = directory.name
        if video_id.split("_")[0] not in groups:
            continue
        if library.video_path(video_id) is None:
            logger.warning(f"{video_id}: no video file, skipped")
        elif force or not (output_dir / f"{video_id}.npz").exists():
            videos.append(video_id)
    return videos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", default=settings.VIDEO_GROUPS, help="Comma separated, e.g. L21,L22")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--model", choices=MODELS, default="siglip2")
    args = parser.parse_args()

    # Data loader workers are forked and call load_batch, which reads these globals.
    global embedder, output_dir
    embedder, output_dir = MODELS[args.model]
    videos = pending_videos(split_csv(args.groups), args.force, output_dir)
    if not videos:
        logger.info("Nothing to embed.")
        return

    frames = {v: sorted((settings.keyframe_dir / v).glob("*.jpg")) for v in videos}
    # Lectures are indexed by slide (scripts/build_slides.py), not by keyframe.
    for video_id, wanted in slide_frames().items():
        if video_id in frames:
            frames[video_id] = [path for path in frames[video_id] if parse_frame_id(path.stem)[1] in wanted]
    batches = [
        paths[i : i + args.batch_size] for paths in frames.values() for i in range(0, len(paths), args.batch_size)
    ]
    embedder.load()
    output_dir.mkdir(parents=True, exist_ok=True)
    total = sum(map(len, frames.values()))
    logger.info(f"Embedding {total} keyframes from {len(videos)} videos")

    loader = DataLoader(batches, batch_size=None, num_workers=args.workers, collate_fn=load_batch, prefetch_factor=2)
    done: list[np.ndarray] = []
    remaining = iter(videos)
    video_id = next(remaining)
    with tqdm(total=total, unit="frame", mininterval=10) as progress:
        for pixels in loader:
            done.append(embedder.encode_pixels(pixels))
            progress.update(len(pixels))
            # Batches arrive in order and never span two videos.
            if sum(map(len, done)) < len(frames[video_id]):
                continue
            target = output_dir / f"{video_id}.npz"
            partial = target.with_suffix(".partial.npz")
            np.savez(
                partial,
                frame_idx=np.asarray([parse_frame_id(p.stem)[1] for p in frames[video_id]], dtype=np.int64),
                embedding=np.concatenate(done).astype(np.float32),
                fps=video_fps(library.video_path(video_id)),
            )
            partial.replace(target)
            done = []
            video_id = next(remaining, None)


if __name__ == "__main__":
    main()
