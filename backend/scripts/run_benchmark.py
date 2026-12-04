"""Measure the demo end to end and write data_aic/benchmarks/report.json.

The report is served by GET /api/benchmarks and shown on the /benchmark page.
It covers retrieval quality (Recall@K, nDCG@10, MRR), ANN accuracy, TRAKE
variants, latency, throughput and memory, using the synthetic benchmark from
build_trake_benchmark.py. Run it on the host (needs GPU, Milvus and the .npz
embeddings) under a memory cap:

    systemd-run --user --scope -p MemoryMax=8G python -m backend.scripts.run_benchmark
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from backend.app.core.config import settings
from backend.app.core.library import library
from backend.app.db.vector_store import SEARCH_EF, vector_store
from backend.app.services.embedding import embedder
from backend.app.services.trake.service import TrakeService
from backend.scripts.build_trake_benchmark import load_embeddings
from backend.scripts.eval_trake import CachedEmbedder, MemoryStore, score

K_VALUES = (1, 5, 10, 50, 100)
LANGUAGES = {"en": "English", "vi": "Tiếng Việt"}

# The algorithm before this work (DANTE as published) and the variants that led to the new default.
TRAKE_VARIANTS = [
    ("DANTE theo bài báo (mặc định cũ)", {"calibrate_events": False, "lambda_per_second": 0.001, "keyframe_alternatives": False}),
    ("+ chuẩn hóa điểm từng sự kiện, λ 0.01", {"keyframe_alternatives": False}),
    ("+ keyframe thay thế", {"calibrate_events": False, "lambda_per_second": 0.001}),
    ("Chuẩn hóa + λ 0.01 + keyframe thay thế (mặc định)", {}),
    ("Mặc định + khoảng cách tối đa 60 giây", {"max_gap_seconds": 60.0}),
]

# Measured while diagnosing the RAM exhaustion on 2026-12-04 (RssAnon growth over
# 10 SigLIP2 forward passes, batch 24). Reproducing it live would leak memory again.
DECORD_LEAK = {"decord_gb_per_10_forwards": 6.94, "pyav_gb_per_10_forwards": 0.45}


def percentiles(samples: list[float]) -> dict:
    ms = sorted(sample * 1000 for sample in samples)
    return {
        "p50_ms": round(statistics.median(ms), 2),
        "p95_ms": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 2),
        "mean_ms": round(statistics.fmean(ms), 2),
        "runs": len(ms),
    }


def timed(fn, runs: int, warmup: int = 2) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return percentiles(samples)


def gpu_peak(fn) -> float:
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / 2**30, 3)


def retrieval_metrics(queries, videos, lang: str) -> dict:
    """Each event description is a query; its relevant keyframes are those inside the ground-truth window."""
    events = [(q["video_id"], e) for q in queries for e in q["events"]]
    vectors = embedder.encode_texts([e[lang] for _, e in events])
    results = vector_store.search(vectors, max(K_VALUES))
    recall = {k: 0.0 for k in K_VALUES}
    ndcg, mrr, video_hit = [], [], 0.0
    for (video_id, event), hits in zip(events, results):
        start, end = event["window"]
        relevant = [h["video_id"] == video_id and start <= h["frame_idx"] <= end for h in hits]
        video_hit += any(h["video_id"] == video_id for h in hits[:10])
        first = next((rank for rank, rel in enumerate(relevant, 1) if rel), None)
        for k in K_VALUES:
            recall[k] += first is not None and first <= k
        mrr.append(1 / first if first else 0.0)
        # Binary nDCG@10; the ideal list puts every relevant keyframe that exists first.
        frames = videos[video_id]["frame_idx"]
        total_relevant = int(((frames >= start) & (frames <= end)).sum())
        dcg = sum(1 / np.log2(rank + 1) for rank, rel in enumerate(relevant[:10], 1) if rel)
        ideal = sum(1 / np.log2(rank + 1) for rank in range(1, min(total_relevant, 10) + 1))
        ndcg.append(dcg / ideal if ideal else 0.0)
    n = len(events)
    return {
        "queries": n,
        **{f"recall@{k}": round(recall[k] / n, 4) for k in K_VALUES},
        "ndcg@10": round(float(np.mean(ndcg)), 4),
        "mrr": round(float(np.mean(mrr)), 4),
        "video_recall@10": round(video_hit / n, 4),
    }


ANN_EF_VALUES = (200, 400, 800, 1600)
PREVIOUS_EF = 200  # max(128, 2 * top_k) for the default top_k of 100


def ann_recall(queries, matrix: np.ndarray, frame_ids: list[str]) -> dict:
    """Overlap between Milvus HNSW top-100 and the exact brute-force top-100, per search breadth."""
    vectors = embedder.encode_texts([e["en"] for q in queries for e in q["events"]])
    exact = [{frame_ids[i] for i in np.argpartition(-(matrix @ v), 100)[:100]} for v in vectors]
    sweep = []
    for ef in ANN_EF_VALUES:
        overlaps, samples = [], []
        for vector, truth in zip(vectors, exact):
            started = time.perf_counter()
            hits = vector_store.search(vector[None], 100, ef=ef)[0]
            samples.append(time.perf_counter() - started)
            overlaps.append(len(truth & {h["frame_id"] for h in hits}) / 100)
        sweep.append({"ef": ef, "recall@100": round(float(np.mean(overlaps)), 4), **percentiles(samples)})
    return {
        "current_ef": SEARCH_EF,
        "previous_ef": PREVIOUS_EF,
        "sweep": sweep,
        "brute_force_cpu_latency": timed(lambda: np.argpartition(-(matrix @ vectors[0]), 100)[:100], runs=30),
    }


def trake_table(queries, videos) -> list[dict]:
    service = TrakeService(store=MemoryStore(videos), embedder=CachedEmbedder(), library=library)
    rows = []
    for name, overrides in TRAKE_VARIANTS:
        row = {"variant": name, "settings": overrides}
        for lang in LANGUAGES:
            started = time.perf_counter()
            scores = [score(service.search([e[lang] for e in q["events"]], refine=False, **overrides), q) for q in queries]
            row[lang] = {
                "score": round(float(np.mean([s["score"] for s in scores])), 4),
                "video@1": round(float(np.mean([s["video@1"] for s in scores])), 4),
                "events@1": round(float(np.mean([s["events@1"] for s in scores])), 4),
                "seconds_per_query": round((time.perf_counter() - started) / len(queries), 4),
            }
        rows.append(row)
        logger.info(f"TRAKE {name}: {row['en']['score']} / {row['vi']['score']}")
    return rows


def refine_table(queries, videos, count: int) -> dict:
    """Default TRAKE with and without decoding the video around each event, on the first `count` queries."""
    service = TrakeService(store=MemoryStore(videos), embedder=CachedEmbedder(), library=library)
    subset = queries[:count]
    rows = []
    for name, refine in (("Keyframe (mặc định)", False), ("Tinh chỉnh từ video", True)):
        started = time.perf_counter()
        scores = [score(service.search([e["en"] for e in q["events"]], refine=refine), q) for q in subset]
        rows.append({
            "variant": name,
            "score": round(float(np.mean([s["score"] for s in scores])), 4),
            "events@1": round(float(np.mean([s["events@1"] for s in scores])), 4),
            "seconds_per_query": round((time.perf_counter() - started) / len(subset), 3),
        })
        logger.info(f"Refine={refine}: {rows[-1]}")
    return {"queries": len(subset), "language": "en", "rows": rows}


DECODE_CHILD = r"""
import json, random, sys, time
import numpy as np
from pathlib import Path
from backend.app.core.video import read_frames
path = Path(sys.argv[1]); random.seed(0)
import av
with av.open(str(path)) as c: n = c.streams.video[0].frames
ids = sorted(random.sample(range(n), 12)) + list(range(5000, 5060, 3))
t = time.perf_counter(); got = read_frames(path, ids); pyav = time.perf_counter() - t
out = {"frames": len(ids), "pyav_ms_per_frame": round(pyav * 1000 / len(ids), 2)}
try:
    import decord
    r = decord.VideoReader(str(path), num_threads=1)
    t = time.perf_counter(); ref = {i: r[i].asnumpy() for i in ids}; dec = time.perf_counter() - t
    out["decord_ms_per_frame"] = round(dec * 1000 / len(ids), 2)
    out["pixel_identical"] = all(np.array_equal(got[i], ref[i]) for i in ids)
except ImportError:
    pass
print(json.dumps(out))
"""


def decode_benchmark() -> dict:
    """Runs in a child process: decord must never share a process with CUDA work."""
    video = library.video_path("L22_V030") or next(iter(library.videos.values()))
    result = subprocess.run(
        [sys.executable, "-c", DECODE_CHILD, str(video)],
        capture_output=True, text=True, check=True, cwd=Path(__file__).resolve().parents[2],
    )
    return {"video": video.stem, **json.loads(result.stdout.strip().splitlines()[-1])}


def hardware() -> dict:
    import torch

    info = {"python": platform.python_version(), "torch": torch.__version__, "cpu": platform.processor() or platform.machine()}
    try:
        info["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_memory_gb"] = round(props.total_memory / 2**30, 1)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default=str(settings.DATA_DIR / "benchmarks" / "trake_synthetic.json"))
    parser.add_argument("--refine", type=int, default=10, help="Queries for the slow refinement comparison; 0 skips it")
    parser.add_argument("--output", default=str(settings.DATA_DIR / "benchmarks" / "report.json"))
    args = parser.parse_args()
    logger.disable("backend.app.services.trake")

    benchmark = json.loads(Path(args.benchmark).read_text())
    queries = benchmark["queries"]
    videos = load_embeddings()
    matrix = np.concatenate([v["embedding"] for v in videos.values()])
    frame_ids = [f"{vid}_frame_{f:06d}" for vid, v in videos.items() for f in v["frame_idx"]]

    import torch

    embedder.load()
    model = embedder._model
    sample_texts = [queries[0]["events"][0]["en"]]
    keyframes = sorted(settings.keyframe_dir.glob("L22_V030/*.jpg"))[:64]
    images = [Image.open(p).convert("RGB") for p in keyframes]
    query_vector = embedder.encode_texts(sample_texts)

    logger.info("Latency and memory")
    trake = TrakeService()  # real Milvus store, as served by the API
    trake_events = [e["en"] for e in queries[0]["events"]]
    latency = {
        "text_encode": timed(lambda: embedder.encode_texts(sample_texts), runs=50),
        "vector_search_top100": timed(lambda: vector_store.search(query_vector, 100), runs=50),
        "text_search_end_to_end": timed(lambda: vector_store.search(embedder.encode_texts(sample_texts), 100), runs=50),
        "image_encode": timed(lambda: embedder.encode_images(images[:1]), runs=20),
        "trake_search": timed(lambda: trake.search(trake_events, refine=False), runs=10, warmup=1),
    }
    started = time.perf_counter()
    embedder.encode_images(images)
    throughput = round(len(images) / (time.perf_counter() - started), 1)
    vram = {
        "model_weights_gb": round(torch.cuda.memory_allocated() / 2**30, 3),
        "peak_text_query_gb": gpu_peak(lambda: embedder.encode_texts(sample_texts)),
        "peak_image_batch32_gb": gpu_peak(lambda: embedder.encode_images(images[:32])),
    }

    logger.info("Retrieval quality")
    retrieval = {lang: retrieval_metrics(queries, videos, lang) for lang in LANGUAGES}
    logger.info("ANN accuracy")
    ann = ann_recall(queries, matrix, frame_ids)
    logger.info("TRAKE variants")
    trake_rows = trake_table(queries, videos)
    refine = refine_table(queries, videos, args.refine) if args.refine else None
    logger.info("Video decoding")
    decoding = decode_benchmark()

    baseline, default = trake_rows[0], trake_rows[3]
    ann_by_ef = {row["ef"]: row for row in ann["sweep"]}
    improvements = [
        {
            "area": "Vector DB",
            "title": "Độ chính xác ANN (recall@100 so với tìm chính xác)",
            "before": ann_by_ef[PREVIOUS_EF]["recall@100"], "after": ann_by_ef[SEARCH_EF]["recall@100"], "unit": "",
            "higher_is_better": True,
            "detail": f"Tăng ef của HNSW từ {PREVIOUS_EF} lên {SEARCH_EF}; độ trễ p50 "
                      f"{ann_by_ef[PREVIOUS_EF]['p50_ms']} → {ann_by_ef[SEARCH_EF]['p50_ms']} ms.",
        },
        {
            "area": "TRAKE",
            "title": "Điểm TRAKE tiếng Anh (mean R@1,5,20,50,100)",
            "before": baseline["en"]["score"], "after": default["en"]["score"], "unit": "", "higher_is_better": True,
            "detail": "Chuẩn hóa điểm từng sự kiện, λ 0.01/giây, thêm keyframe thay thế quanh mỗi sự kiện.",
        },
        {
            "area": "TRAKE",
            "title": "Điểm TRAKE tiếng Việt",
            "before": baseline["vi"]["score"], "after": default["vi"]["score"], "unit": "", "higher_is_better": True,
            "detail": "Cùng thay đổi; tiếng Việt hưởng lợi nhiều nhất từ việc chuẩn hóa điểm.",
        },
        {
            "area": "Video",
            "title": "Giải mã frame chính xác",
            "before": decoding.get("decord_ms_per_frame"), "after": decoding["pyav_ms_per_frame"], "unit": "ms/frame",
            "higher_is_better": False,
            "detail": "decord → PyAV, cho ra frame giống hệt từng pixel." if decoding.get("pixel_identical") else "decord → PyAV.",
        },
        {
            "area": "Bộ nhớ",
            "title": "RAM rò rỉ sau 10 lần chạy model khi đã đọc video",
            "before": DECORD_LEAK["decord_gb_per_10_forwards"], "after": DECORD_LEAK["pyav_gb_per_10_forwards"], "unit": "GB",
            "higher_is_better": False,
            "detail": "decord làm rò rỉ RAM ở mỗi lần chạy CUDA, từng làm treo máy 30 GB. Số đo ghi lại lúc chẩn đoán.",
        },
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware(),
        "model": {
            "name": settings.SIGLIP_MODEL,
            "parameters_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
            "dtype": str(model.dtype).replace("torch.", ""),
            "embedding_dim": settings.EMBEDDING_DIM,
        },
        "index": {
            "keyframes": vector_store.count(),
            "videos": len(videos),
            "type": "HNSW (M=16, efConstruction=200), cosine",
            "embeddings_mb": round(matrix.nbytes / 2**20, 1),
        },
        "dataset": {
            "description": "Bộ dữ liệu tự sinh: mỗi truy vấn là chuỗi 3–4 keyframe theo thứ tự trong một video, "
                           "được Qwen3.5-VL mô tả bằng tiếng Anh và tiếng Việt. Vì mô tả lấy từ chính keyframe đã index, "
                           "điểm tuyệt đối cao hơn thực tế; dùng để so sánh các phương pháp với nhau.",
            "queries": len(queries),
            "events": sum(len(q["events"]) for q in queries),
            "window_seconds": benchmark["window_seconds"],
        },
        "retrieval": retrieval,
        "ann": ann,
        "trake": trake_rows,
        "trake_refine": refine,
        "latency": latency,
        "throughput": {"image_embedding_per_second": throughput, "batch_size": len(images)},
        "memory": vram,
        "decoding": decoding,
        "improvements": improvements,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    logger.info(f"Wrote {output}")


if __name__ == "__main__":
    main()
