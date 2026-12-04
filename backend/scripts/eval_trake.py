"""Score TRAKE variants on a benchmark file with the official metric.

Runs against the .npz embeddings in memory (fused SigLIP2 + PE-Core, as served), so Milvus is not needed.

    python -m backend.scripts.eval_trake --lang en
    python -m backend.scripts.eval_trake --lang vi --refine --limit 20
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from loguru import logger

from backend.app.core.config import settings
from backend.app.core.library import library
from backend.app.services.embedding import embedder
from backend.app.services.fusion import MODEL_NAMES, encoder, load_keyframe_embeddings, space
from backend.app.services.trake.core import evaluate
from backend.app.services.trake.service import TrakeService

# Name -> overrides of TrakeService.search defaults.
VARIANTS = {
    "default": {},
    "dante (paper)": {"calibrate_events": False, "lambda_per_second": 0.001, "keyframe_alternatives": False},
    "no calibration": {"calibrate_events": False},
    "no alternatives": {"keyframe_alternatives": False},
    "lambda 0.003": {"lambda_per_second": 0.003},
    "lambda 0.03": {"lambda_per_second": 0.03},
    "max gap 60s": {"max_gap_seconds": 60.0},
    "candidates 60 videos": {"candidate_videos": 60},
}

class MemoryStore:
    """The parts of VectorStore that TRAKE uses, backed by numpy."""

    def __init__(self, videos):
        self.videos = videos
        self.owner = np.concatenate([[v] * len(d["frame_idx"]) for v, d in videos.items()])
        self.frames = np.concatenate([d["frame_idx"] for d in videos.values()])
        self.matrix = np.concatenate([d["embedding"] for d in videos.values()])

    def search(self, vectors, limit):
        results = []
        for scores in np.asarray(vectors) @ self.matrix.T:
            top = np.argpartition(-scores, limit)[:limit]
            top = top[np.argsort(-scores[top])]
            results.append(
                [{"video_id": self.owner[i], "frame_idx": int(self.frames[i]), "score": float(scores[i])} for i in top]
            )
        return results

    def video_frames(self, video_id, with_embedding=False):
        data = self.videos[video_id]
        return [
            {"video_id": video_id, "frame_idx": int(f), "fps": data["fps"], "embedding": e}
            for f, e in zip(data["frame_idx"], data["embedding"])
        ]


def views(videos, fusion_space=space) -> tuple[dict, dict]:
    """The same keyframes as SigLIP2-only vectors and as fused vectors, in MemoryStore's format."""
    siglip, fused = {}, {}
    for video_id, data in videos.items():
        base = {"frame_idx": data["frame_idx"], "fps": data["fps"]}
        siglip[video_id] = {**base, "embedding": data["siglip2"]}
        fused[video_id] = {**base, "embedding": fusion_space.keyframes([data[name] for name in MODEL_NAMES])}
    return siglip, fused


class CachedEmbedder:
    def __init__(self, encoder=None):
        self.encoder = encoder or embedder
        self.cache = {}

    def encode_texts(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            self.cache.update(zip(missing, self.encoder.encode_texts(missing)))
        return np.stack([self.cache[t] for t in texts])

    def encode_images(self, images):
        return self.encoder.encode_images(images)


def score(result, query):
    windows = [event["window"] for event in query["events"]]
    answers = [(a["video_id"], a["frame_ids"]) for a in result["answers"]]
    ranked = [v["video_id"] for v in result["ranked_videos"]]
    top = result["answers"][0] if result["answers"] else None
    return {
        "score": evaluate(answers, query["video_id"], windows),
        "video@1": float(ranked[:1] == [query["video_id"]]),
        "video@6": float(query["video_id"] in ranked),
        "events@1": float(np.mean([s <= f <= e for f, (s, e) in zip(top["frame_ids"], windows)]))
        if top and top["video_id"] == query["video_id"] else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default=str(settings.DATA_DIR / "benchmarks" / "trake_synthetic.json"))
    parser.add_argument("--lang", choices=["en", "vi"], default="en")
    parser.add_argument("--variants", default="", help="Comma separated names; default all")
    parser.add_argument("--refine", action="store_true", help="Decode videos for exact frames (slow)")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    logger.disable("backend.app.services.trake")

    queries = json.loads(Path(args.benchmark).read_text())["queries"]
    queries = queries[: args.limit or None]
    _, fused = views(load_keyframe_embeddings())
    service = TrakeService(store=MemoryStore(fused), embedder=CachedEmbedder(encoder), library=library)
    names = [n.strip() for n in args.variants.split(",") if n.strip()] or list(VARIANTS)

    print(f"{len(queries)} queries, lang={args.lang}, refine={args.refine}")
    print(f"{'variant':34} {'score':>6} {'video@1':>8} {'video@6':>8} {'events@1':>9} {'sec/q':>6}")
    for name in names:
        started = time.perf_counter()
        rows = []
        for query in queries:
            events = [event[args.lang] for event in query["events"]]
            result = service.search(events, refine=args.refine, **VARIANTS[name])
            rows.append(score(result, query))
        seconds = (time.perf_counter() - started) / len(queries)
        mean = {key: np.mean([row[key] for row in rows]) for key in rows[0]}
        print(f"{name:34} {mean['score']:6.3f} {mean['video@1']:8.3f} {mean['video@6']:8.3f} "
              f"{mean['events@1']:9.3f} {seconds:6.2f}", flush=True)


if __name__ == "__main__":
    main()
