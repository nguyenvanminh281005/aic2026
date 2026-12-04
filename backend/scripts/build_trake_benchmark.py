"""Build a synthetic TRAKE benchmark from the indexed keyframes.

Each query is a chain of 3-4 keyframes from one video, in temporal order and a
few seconds apart. A local vision model (Ollama) writes one English and one
Vietnamese description per keyframe. The ground truth window of an event is the
keyframe +/- `--window` seconds, mirroring the official per-event frame ranges.

Because the descriptions come from indexed keyframes, absolute scores are
optimistic. The benchmark is meant for comparing TRAKE variants with each other.

    python -m backend.scripts.build_trake_benchmark --queries 60
"""

import argparse
import base64
import json
import random
import urllib.request
from pathlib import Path

import numpy as np
from loguru import logger
from tqdm import tqdm

from backend.app.core.config import settings
from backend.app.core.library import make_frame_id

PROMPT = (
    "This is one frame of a news video. Write how a person would describe this exact moment to "
    "find it again: the main action, people, objects and setting, in at most 25 words. Do not "
    "mention that it is a frame or image. Reply with JSON only: "
    '{"en": "<English description>", "vi": "<the same description in Vietnamese>"}'
)


def load_embeddings(video_ids=None):
    videos = {}
    for path in sorted(settings.embedding_dir.glob("*.npz")):
        if path.stem.endswith(".partial") or (video_ids and path.stem not in video_ids):
            continue
        with np.load(path) as data:
            videos[path.stem] = {
                "frame_idx": data["frame_idx"],
                "embedding": data["embedding"],
                "fps": float(data["fps"]),
            }
    return videos


def describe(image_path, model: str, host: str) -> dict:
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0},
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [base64.b64encode(image_path.read_bytes()).decode()],
            }
        ],
    }
    request = urllib.request.Request(
        f"{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        content = json.load(response)["message"]["content"]
    text = json.loads(content)
    return {"en": text["en"].strip(), "vi": text["vi"].strip()}


def distinctiveness(videos) -> dict[str, np.ndarray]:
    """Highest similarity of every keyframe to any keyframe of another video."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = list(videos)
    owner = torch.cat([torch.full((len(videos[v]["frame_idx"]),), i) for i, v in enumerate(ids)]).to(device)
    matrix = torch.from_numpy(np.concatenate([videos[v]["embedding"] for v in ids])).to(device, torch.float16)
    best = torch.empty(len(matrix), device=device)
    for start in range(0, len(matrix), 2048):
        block = matrix[start : start + 2048] @ matrix.T
        block[owner[start : start + 2048, None] == owner[None, :]] = -1
        best[start : start + 2048] = block.max(dim=1).values.float()
    best = best.cpu().numpy()
    result, offset = {}, 0
    for video_id in ids:
        count = len(videos[video_id]["frame_idx"])
        result[video_id] = best[offset : offset + count]
        offset += count
    return result


def pick_chain(video, unique, rng, events, min_gap, max_gap, max_shared):
    """Indices of `events` keyframes in order, gaps in seconds within [min_gap, max_gap]."""
    times = video["frame_idx"] / video["fps"]
    allowed = np.flatnonzero(unique < max_shared)
    if len(allowed) < events:
        return None
    for _ in range(200):
        chain = [int(rng.choice(allowed))]
        while len(chain) < events:
            last = chain[-1]
            gap = times - times[last]
            options = allowed[(gap[allowed] >= min_gap) & (gap[allowed] <= max_gap)]
            # Events must look different from each other, or order cannot be judged.
            options = [
                i for i in options
                if all(video["embedding"][i] @ video["embedding"][j] < 0.85 for j in chain)
            ]
            if not options:
                break
            chain.append(int(rng.choice(options)))
        if len(chain) == events:
            return chain
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=60)
    parser.add_argument("--window", type=float, default=1.0, help="Ground truth half-window in seconds")
    parser.add_argument("--min_gap", type=float, default=3.0)
    parser.add_argument("--max_gap", type=float, default=40.0)
    parser.add_argument("--max_shared", type=float, default=0.9,
                        help="Skip keyframes this similar to another video (anchors, logos)")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=str(settings.DATA_DIR / "benchmarks" / "trake_synthetic.json"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    videos = load_embeddings()
    unique = distinctiveness(videos)
    video_ids = list(videos)
    random.Random(args.seed).shuffle(video_ids)

    queries = []
    with tqdm(total=args.queries, unit="query") as progress:
        for video_id in video_ids * 3:
            if len(queries) >= args.queries:
                break
            video = videos[video_id]
            chain = pick_chain(video, unique[video_id], rng, int(rng.integers(3, 5)),
                               args.min_gap, args.max_gap, args.max_shared)
            if chain is None:
                continue
            fps = video["fps"]
            radius = int(round(args.window * fps))
            events = []
            for index in chain:
                frame_idx = int(video["frame_idx"][index])
                frame_id = make_frame_id(video_id, frame_idx)
                try:
                    text = describe(settings.keyframe_dir / video_id / f"{frame_id}.jpg", args.model, args.host)
                except Exception as exc:
                    logger.warning(f"{frame_id}: {exc}")
                    break
                events.append({"frame_idx": frame_idx, "window": [frame_idx - radius, frame_idx + radius], **text})
            if len(events) == len(chain):
                queries.append({"id": f"q{len(queries) + 1:03d}", "video_id": video_id, "fps": fps, "events": events})
                progress.update()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"window_seconds": args.window, "queries": queries}, ensure_ascii=False, indent=1))
    logger.info(f"Wrote {len(queries)} queries to {output}")


if __name__ == "__main__":
    main()
