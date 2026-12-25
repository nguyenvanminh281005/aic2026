"""Step 2 of indexing: fuse both models' .npz embeddings and load them into Milvus.

Also writes the keyframe statistics the fused space needs (embeddings/fusion_stats.npz);
re-run it whenever keyframes are added, so queries and keyframes stay consistent.

OCR/ASR text is optional. When data_aic/text/<video_id>.jsonl exists, each line
{"frame_idx": 420, "ocr_text": "...", "asr_text": "..."} is attached to that keyframe.

    python -m backend.scripts.index_milvus --recreate
    python -m backend.scripts.index_milvus --groups L25 --add   # more videos, the rest stays as it is
"""

import argparse
import json

import numpy as np
from loguru import logger
from tqdm import tqdm

from backend.app.core.config import settings, split_csv
from backend.app.core.library import make_frame_id
from backend.app.db.vector_store import MAX_TEXT_BYTES, TEXT_FIELDS, vector_store
from backend.app.services.fusion import MODEL_NAMES, FusionSpace, load_keyframe_embeddings

BATCH_SIZE = 1000


def clip(text: str) -> str:
    """Lower-case and truncate to the field size, which Milvus counts in bytes."""
    return text.lower().encode()[:MAX_TEXT_BYTES].decode(errors="ignore")


def text_of(video_id: str) -> dict[int, dict]:
    path = settings.DATA_DIR / "text" / f"{video_id}.jsonl"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as lines:
        return {row["frame_idx"]: row for row in map(json.loads, filter(str.strip, lines))}


def rows_of(video_id: str, data: dict, fused: np.ndarray):
    texts = text_of(video_id)
    for frame_idx, embedding in zip(data["frame_idx"].tolist(), fused):
        yield {
            "frame_id": make_frame_id(video_id, frame_idx),
            "video_id": video_id,
            "frame_idx": frame_idx,
            "fps": data["fps"],
            "embedding": embedding.tolist(),
            **{field: clip(texts.get(frame_idx, {}).get(field, "")) for field in TEXT_FIELDS},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", default=settings.VIDEO_GROUPS)
    parser.add_argument("--recreate", action="store_true", help="Drop the collection first")
    parser.add_argument(
        "--add",
        action="store_true",
        help="Keep the saved statistics, so keyframes already indexed stay valid. Refitting them on 4.6 times the "
        "keyframes hardly changed the ranking (data_aic/experiments/x05_bigger_index)",
    )
    args = parser.parse_args()
    if args.add and args.recreate:
        parser.error("--add keeps the collection, --recreate drops it")

    videos = load_keyframe_embeddings(groups=split_csv(args.groups))
    if not videos:
        raise SystemExit(f"No embeddings in {settings.embedding_dir}; run embed_keyframes first.")

    weights = (settings.SIGLIP_WEIGHT, 1 - settings.SIGLIP_WEIGHT)
    if args.add:
        space = FusionSpace(weights, settings.fusion_stats_path)
    else:
        parts = [np.concatenate([data[name] for data in videos.values()]) for name in MODEL_NAMES]
        space = FusionSpace.fit(parts, weights, settings.fusion_stats_path)

    if args.recreate:
        vector_store.recreate()
    else:
        vector_store.create()

    total = 0
    for video_id, data in tqdm(videos.items(), unit="video"):
        fused = space.keyframes([data[name] for name in MODEL_NAMES])
        rows = list(rows_of(video_id, data, fused))
        for start in range(0, len(rows), BATCH_SIZE):
            vector_store.upsert(rows[start : start + BATCH_SIZE])
        total += len(rows)
    vector_store.flush()
    logger.info(f"Upserted {total} keyframes from {len(videos)} videos; collection holds {vector_store.count()}")


if __name__ == "__main__":
    main()
