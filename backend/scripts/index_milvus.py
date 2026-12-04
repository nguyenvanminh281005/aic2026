"""Step 2 of indexing: load the .npz embeddings into Milvus.

OCR/ASR text is optional. When data_aic/text/<video_id>.jsonl exists, each line
{"frame_idx": 420, "ocr_text": "...", "asr_text": "..."} is attached to that keyframe.

    python -m backend.scripts.index_milvus --recreate
"""

import argparse
import json

import numpy as np
from loguru import logger
from tqdm import tqdm

from backend.app.core.config import settings, split_csv
from backend.app.core.library import make_frame_id
from backend.app.db.vector_store import MAX_TEXT_BYTES, TEXT_FIELDS, vector_store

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


def rows_of(path):
    video_id = path.stem
    texts = text_of(video_id)
    with np.load(path) as data:
        fps = float(data["fps"])
        for frame_idx, embedding in zip(data["frame_idx"].tolist(), data["embedding"]):
            yield {
                "frame_id": make_frame_id(video_id, frame_idx),
                "video_id": video_id,
                "frame_idx": frame_idx,
                "fps": fps,
                "embedding": embedding.tolist(),
                **{field: clip(texts.get(frame_idx, {}).get(field, "")) for field in TEXT_FIELDS},
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", default=settings.VIDEO_GROUPS)
    parser.add_argument("--recreate", action="store_true", help="Drop the collection first")
    args = parser.parse_args()

    groups = split_csv(args.groups)
    files = sorted(
        path
        for path in settings.embedding_dir.glob("*.npz")
        if path.stem.split("_")[0] in groups and not path.stem.endswith(".partial")
    )
    if not files:
        raise SystemExit(f"No embeddings in {settings.embedding_dir}; run embed_keyframes first.")

    if args.recreate:
        vector_store.recreate()
    else:
        vector_store.create()

    total = 0
    for path in tqdm(files, unit="video"):
        rows = list(rows_of(path))
        for start in range(0, len(rows), BATCH_SIZE):
            vector_store.upsert(rows[start : start + BATCH_SIZE])
        total += len(rows)
    vector_store.flush()
    logger.info(f"Upserted {total} keyframes from {len(files)} videos; collection holds {vector_store.count()}")


if __name__ == "__main__":
    main()
