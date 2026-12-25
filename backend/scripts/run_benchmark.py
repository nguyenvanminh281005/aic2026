"""Measure the demo end to end and write data_aic/benchmarks/report.json.

The report is served by GET /api/benchmarks and shown on the /benchmark page.
It covers retrieval quality (Recall@K, nDCG@10, MRR), ANN accuracy, TRAKE
variants, latency, throughput and memory, using the synthetic benchmark from
build_trake_benchmark.py. Run it on the host (needs GPU, Milvus and the .npz
embeddings) under a memory cap:

    systemd-run --user --scope -p MemoryMax=8G python -m backend.scripts.run_benchmark

`--retrieval-only` refreshes just the frame retrieval scores of an existing report, on the
video groups given by `--groups`. It needs no Milvus and also runs on the CPU.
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

from backend.app.core.config import settings, split_csv
from backend.app.core.library import library
from backend.app.db.vector_store import INDEX_PARAMS, INDEX_TYPE, TEXT_FIELDS, VectorStore, vector_store
from backend.app.services.embedding import embedder
from backend.app.services.fusion import FusedEncoder, load_keyframe_embeddings, space
from backend.app.services.lazy_model import LazyModel
from backend.app.services.pe_core import pe_embedder
from backend.app.services.translation import QueryEncoder, Translator
from backend.app.services.trake.service import TrakeService
from backend.scripts.eval_trake import CachedEmbedder, MemoryStore, score, views

K_VALUES = (1, 5, 10, 50, 100)
LANGUAGES = {"en": "English", "vi": "Tiếng Việt"}

# The algorithm before this work (DANTE as published) and the variants that led to the new default.
TRAKE_VARIANTS = [
    ("DANTE theo bài báo (mặc định cũ)", {"calibrate_events": False, "lambda_per_second": 0.001, "keyframe_alternatives": False}),
    ("+ chuẩn hóa điểm từng sự kiện, λ 0.01", {"keyframe_alternatives": False}),
    ("+ keyframe thay thế", {"calibrate_events": False, "lambda_per_second": 0.001}),
    ("Chuẩn hóa + λ 0.01 + keyframe thay thế", {}),
    ("+ khoảng cách tối đa 60 giây", {"max_gap_seconds": 60.0}),
]
TRANSLATED_VARIANT = "+ dịch câu tiếng Việt"
FUSED_VARIANT = "+ dịch câu tiếng Việt + PE-Core (mặc định)"

# Second models compared on 2026-12-04 with exact search over the same keyframes
# (nDCG@10 of the fused ranking; "held-out" is the half of the queries the weight was
# not chosen on). jina-clip-v2 was dropped: its remote code does not load in transformers 5.
SECOND_MODEL_CHOICE = [
    {"setup": "Chỉ SigLIP2", "ndcg_en": 0.6608, "ndcg_vi": 0.5997, "held_out_en": 0.6106, "images_per_s": 44, "vram_gb": 3.3},
    {"setup": "+ MetaCLIP 2 H/14-378 (z-score)", "ndcg_en": 0.6841, "ndcg_vi": 0.6363, "held_out_en": 0.6388, "images_per_s": 39, "vram_gb": 4.9},
    {"setup": "+ PE-Core L/14-336, trộn bằng RRF", "ndcg_en": 0.7008, "ndcg_vi": 0.6387, "held_out_en": 0.6539, "images_per_s": 76, "vram_gb": 2.5},
    {"setup": "+ PE-Core L/14-336, trộn z-score (đang dùng)", "ndcg_en": 0.7455, "ndcg_vi": 0.6692, "held_out_en": 0.7172, "images_per_s": 76, "vram_gb": 2.5},
    {"setup": "+ PE-Core + MetaCLIP 2 (ba model)", "ndcg_en": 0.7440, "ndcg_vi": 0.6729, "held_out_en": 0.7098, "images_per_s": None, "vram_gb": 7.4},
]

# Vietnamese → English translators compared on 2026-12-04 with the same 206 descriptions
# (Recall@1 / nDCG@10 of the translated text alone; latency of one prompt on the RTX 5060 Ti).
# The Ollama run needs a 6.6 GB model outside the container, so it is recorded, not re-run.
TRANSLATOR_CHOICE = [
    {"translator": "Không dịch", "recall@1": 0.3544, "ndcg@10": 0.4980, "latency_ms": 0, "vram_gb": 0},
    {"translator": "Helsinki-NLP/opus-mt-vi-en (Marian, 75M)", "recall@1": 0.4126, "ndcg@10": 0.5159, "latency_ms": 36, "vram_gb": 0.37},
    {"translator": "VietAI/envit5-translation (T5-base, 275M)", "recall@1": 0.4466, "ndcg@10": 0.5687, "latency_ms": 107, "vram_gb": 1.02},
    {"translator": "envit5, trộn 0.7 bản dịch + 0.3 câu gốc (đang dùng)", "recall@1": 0.4660, "ndcg@10": 0.5990, "latency_ms": 107, "vram_gb": 1.02},
    {"translator": "Qwen3.5-9B qua Ollama", "recall@1": 0.5000, "ndcg@10": 0.6089, "latency_ms": 361, "vram_gb": 6.6},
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


RESAMPLES = 10_000


def summarize(video_ids: list[str], scores: dict[str, list[float]]) -> dict:
    """Mean of every metric with a 95% bootstrap interval.

    Whole videos are resampled, not single descriptions: descriptions of one video are easy or hard together,
    and treating them as independent would make the interval too narrow.
    """
    names, owner = np.unique(video_ids, return_inverse=True)
    counts = np.bincount(owner, minlength=len(names))
    draws = np.random.default_rng(0).integers(len(names), size=(RESAMPLES, len(names)))
    metrics, intervals = {}, {}
    for name, values in scores.items():
        totals = np.bincount(owner, weights=values, minlength=len(names))
        resampled = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
        metrics[name] = round(float(np.mean(values)), 4)
        intervals[name] = [round(float(edge), 4) for edge in np.percentile(resampled, [2.5, 97.5])]
    return {"queries": len(video_ids), "videos": len(names), **metrics, "ci95": intervals}


def retrieval_metrics(queries, videos, lang: str, encoder, store=vector_store) -> dict:
    """Each event description is a query; its relevant keyframes are those inside the ground-truth window."""
    events = [(q["video_id"], e) for q in queries for e in q["events"]]
    vectors = encoder.encode_texts([e[lang] for _, e in events])
    results = store.search(vectors, max(K_VALUES))
    scores = {name: [] for name in (*(f"recall@{k}" for k in K_VALUES), "ndcg@10", "mrr", "video_recall@10")}
    for (video_id, event), hits in zip(events, results):
        start, end = event["window"]
        relevant = [h["video_id"] == video_id and start <= h["frame_idx"] <= end for h in hits]
        scores["video_recall@10"].append(float(any(h["video_id"] == video_id for h in hits[:10])))
        first = next((rank for rank, rel in enumerate(relevant, 1) if rel), None)
        for k in K_VALUES:
            scores[f"recall@{k}"].append(float(first is not None and first <= k))
        scores["mrr"].append(1 / first if first else 0.0)
        # Binary nDCG@10; the ideal list puts every relevant keyframe that exists first.
        frames = videos[video_id]["frame_idx"]
        total_relevant = int(((frames >= start) & (frames <= end)).sum())
        dcg = sum(1 / np.log2(rank + 1) for rank, rel in enumerate(relevant[:10], 1) if rel)
        ideal = sum(1 / np.log2(rank + 1) for rank in range(1, min(total_relevant, 10) + 1))
        scores["ndcg@10"].append(dcg / ideal if ideal else 0.0)
    video_ids = [video_id for video_id, _ in events]
    groups = {}
    for group in sorted({video_id.split("_")[0] for video_id in video_ids}):
        rows = [i for i, video_id in enumerate(video_ids) if video_id.startswith(f"{group}_")]
        groups[group] = summarize([video_ids[i] for i in rows], {k: [v[i] for i in rows] for k, v in scores.items()})
    return {**summarize(video_ids, scores), "groups": groups}


def retrieval_table(queries, siglip_videos, siglip_encoder, query_encoder, fused_encoder, fused_store=vector_store) -> dict:
    siglip_store = MemoryStore(siglip_videos)
    return {
        "en": retrieval_metrics(queries, siglip_videos, "en", siglip_encoder, siglip_store),
        "en_fused": retrieval_metrics(queries, siglip_videos, "en", fused_encoder, fused_store),
        "vi": retrieval_metrics(queries, siglip_videos, "vi", siglip_encoder, siglip_store),
        "vi_translated": retrieval_metrics(queries, siglip_videos, "vi", query_encoder, siglip_store),
        "vi_fused": retrieval_metrics(queries, siglip_videos, "vi", fused_encoder, fused_store),
    }


def retrieval_improvements(retrieval: dict, latency: dict) -> list[dict]:
    en, en_fused = retrieval["en"], retrieval["en_fused"]
    vi, vi_translated, vi_fused = retrieval["vi"], retrieval["vi_translated"], retrieval["vi_fused"]
    return [
        {
            "area": "Model thứ hai",
            "title": "Tìm frame bằng câu tiếng Anh: nDCG@10",
            "before": en["ndcg@10"], "after": en_fused["ndcg@10"], "unit": "", "higher_is_better": True,
            "detail": f"Trộn SigLIP2 với PE-Core L/14-336 theo z-score ({settings.SIGLIP_WEIGHT:g}/{1 - settings.SIGLIP_WEIGHT:g}); "
                      f"Recall@1 {en['recall@1']} → {en_fused['recall@1']}. Thêm p50 "
                      f"{latency['text_encode']['p50_ms'] - latency['text_encode_siglip']['p50_ms']:.0f} ms mỗi truy vấn.",
        },
        {
            "area": "Tiếng Việt",
            "title": "Tìm frame bằng câu tiếng Việt: Recall@1",
            "before": vi["recall@1"], "after": vi_fused["recall@1"], "unit": "", "higher_is_better": True,
            "detail": f"Dịch sang tiếng Anh bằng envit5: {vi['recall@1']} → {vi_translated['recall@1']}; "
                      f"thêm PE-Core: → {vi_fused['recall@1']}. nDCG@10 {vi['ndcg@10']} → {vi_fused['ndcg@10']}.",
        },
    ]


def refresh_retrieval(queries, siglip_videos, fused_videos, output: Path) -> None:
    """Replaces the retrieval scores of an existing report, which must describe the same keyframes."""
    report = json.loads(output.read_text())
    keyframes = sum(len(v["frame_idx"]) for v in fused_videos.values())
    if keyframes != report["index"]["keyframes"]:
        raise SystemExit(f"The report covers {report['index']['keyframes']} keyframes, not {keyframes}; check --groups")
    translator = Translator(settings.TRANSLATION_MODEL)
    query_encoder = QueryEncoder(embedder, translator, settings.TRANSLATION_WEIGHT)
    fused_encoder = FusedEncoder(space, siglip_text=query_encoder, pe=pe_embedder, translator=translator, siglip=embedder)
    # The served index is exact (FLAT), so exact search in memory gives the same ranking.
    table = retrieval_table(queries, siglip_videos, embedder, query_encoder, fused_encoder, MemoryStore(fused_videos))
    for name, metrics in table.items():
        old = report["retrieval"].get(name, {})
        logger.info(f"{name}: " + ", ".join(f"{k} {old.get(k)} -> {metrics[k]}" for k in ("recall@1", "recall@10", "ndcg@10")))
    report["retrieval"] = table
    report["retrieval_measured"] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "device": embedder.device}
    cards = {card["title"]: card for card in retrieval_improvements(table, report["latency"])}
    report["improvements"] = [cards.get(card["title"], card) for card in report["improvements"]]
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    logger.info(f"Wrote {output}")


ANN_EF_VALUES = (200, 400, 800, 1600)
PREVIOUS_EF = 200  # max(128, 2 * top_k) for the default top_k of 100
LAST_HNSW_EF = 800  # served before the switch to FLAT


def _search_sweep(store, vectors, exact, ef=None) -> dict:
    overlaps, samples = [], []
    for vector, truth in zip(vectors, exact):
        started = time.perf_counter()
        hits = store.search(vector[None], 100, **({"ef": ef} if ef else {}))[0]
        samples.append(time.perf_counter() - started)
        overlaps.append(len(truth & {h["frame_id"] for h in hits}) / 100)
    return {"recall@100": round(float(np.mean(overlaps)), 4), **percentiles(samples)}


def ann_recall(queries, videos, matrix: np.ndarray, frame_ids: list[str], encoder) -> dict:
    """Overlap of the Milvus top-100 with the exact top-100: the served index, and HNSW for comparison.

    The HNSW numbers come from a temporary copy of the collection, dropped afterwards.
    """
    vectors = encoder.encode_texts([e["en"] for q in queries for e in q["events"]])
    exact = [{frame_ids[i] for i in np.argpartition(-(matrix @ v), 100)[:100]} for v in vectors]

    rows = []
    hnsw = VectorStore(vector_store.uri, f"{vector_store.collection}_hnsw_bench", vector_store.dim, index_type="HNSW")
    hnsw.recreate()
    try:
        batch = []
        for video_id, data in videos.items():
            for frame_idx, embedding in zip(data["frame_idx"].tolist(), data["embedding"]):
                batch.append({
                    "frame_id": f"{video_id}_frame_{frame_idx:06d}", "video_id": video_id, "frame_idx": frame_idx,
                    "fps": data["fps"], "embedding": embedding.tolist(), **{field: "" for field in TEXT_FIELDS},
                })
                if len(batch) == 1000:
                    hnsw.upsert(batch)
                    batch = []
        if batch:
            hnsw.upsert(batch)
        hnsw.flush()
        # Search only once every row is in the HNSW graph; rows still waiting are
        # scanned with a temporary index and would distort the comparison.
        total = len(frame_ids)
        while True:
            info = hnsw.client.describe_index(hnsw.collection, "embedding")
            if info.get("indexed_rows", 0) >= total and not info.get("pending_index_rows"):
                break
            time.sleep(1)
        hnsw.client.release_collection(hnsw.collection)
        hnsw.client.load_collection(hnsw.collection)
        hnsw._loaded = True
        for ef in ANN_EF_VALUES:
            label = "trước đây" if ef == PREVIOUS_EF else "trước khi đổi sang FLAT" if ef == LAST_HNSW_EF else ""
            rows.append({"index": f"HNSW ef={ef}", "note": label, "ef": ef, **_search_sweep(hnsw, vectors, exact, ef)})
    finally:
        hnsw.drop()
    rows.append({"index": INDEX_TYPE, "note": "đang dùng", "ef": None, **_search_sweep(vector_store, vectors, exact)})
    return {
        "current": INDEX_TYPE,
        "hnsw_params": INDEX_PARAMS["HNSW"],
        "rows": rows,
        "brute_force_cpu_latency": timed(lambda: np.argpartition(-(matrix @ vectors[0]), 100)[:100], runs=30),
    }


def trake_table(queries, siglip_videos, fused_videos, query_encoder, fused_encoder) -> list[dict]:
    plain = TrakeService(store=MemoryStore(siglip_videos), embedder=CachedEmbedder(), library=library)
    translated = TrakeService(store=MemoryStore(siglip_videos), embedder=CachedEmbedder(query_encoder), library=library)
    fused = TrakeService(store=MemoryStore(fused_videos), embedder=CachedEmbedder(fused_encoder), library=library)
    variants = [(name, overrides, plain) for name, overrides in TRAKE_VARIANTS]
    variants[4:4] = [
        (TRANSLATED_VARIANT, {"translate_queries": True}, translated),
        (FUSED_VARIANT, {"translate_queries": True, "second_model": "pe_core"}, fused),
    ]
    rows = []
    for name, overrides, service in variants:
        row = {"variant": name, "settings": overrides}
        overrides = {k: v for k, v in overrides.items() if k not in ("translate_queries", "second_model")}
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


def refine_table(queries, videos, count: int, encoder) -> dict:
    """Default TRAKE with and without decoding the video around each event, on the first `count` queries."""
    service = TrakeService(store=MemoryStore(videos), embedder=CachedEmbedder(encoder), library=library)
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


def idle_unload(models: list[LazyModel], warm) -> dict:
    """GPU memory held by the loaded models, after the idle unload, and the cost of the next request."""
    import torch

    torch.cuda.synchronize()
    loaded = torch.cuda.memory_reserved() / 2**30
    for model in models:
        model.unload_if_idle(0)
    unloaded = torch.cuda.memory_reserved() / 2**30
    started = time.perf_counter()
    warm()
    return {
        "vram_loaded_gb": round(loaded, 2),
        "vram_idle_gb": round(unloaded, 2),
        "first_request_after_idle_s": round(time.perf_counter() - started, 2),
        "models": [model.name for model in models],
    }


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
    parser.add_argument("--refine", type=int, default=10, help="Queries for the slow refinement comparison; 0 keeps the previous result")
    parser.add_argument("--output", default=str(settings.DATA_DIR / "benchmarks" / "report.json"))
    parser.add_argument("--groups", default=settings.VIDEO_GROUPS, help="Video groups to search, e.g. L21,L22,L24")
    parser.add_argument("--retrieval-only", action="store_true", help="Refresh only the retrieval scores of the report")
    args = parser.parse_args()
    logger.disable("backend.app.services.trake")

    benchmark = json.loads(Path(args.benchmark).read_text())
    queries = benchmark["queries"]
    siglip_videos, fused_videos = views(load_keyframe_embeddings(groups=split_csv(args.groups)))
    if args.retrieval_only:
        return refresh_retrieval(queries, siglip_videos, fused_videos, Path(args.output))
    matrix = np.concatenate([v["embedding"] for v in fused_videos.values()])
    frame_ids = [f"{vid}_frame_{f:06d}" for vid, v in fused_videos.items() for f in v["frame_idx"]]

    import torch

    def describe(model, name):
        return {
            "name": name,
            "parameters_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
            "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        }

    embedder.load()
    siglip_weights_gb = round(torch.cuda.memory_allocated() / 2**30, 3)
    pe_embedder.load()
    pe_weights_gb = round(torch.cuda.memory_allocated() / 2**30 - siglip_weights_gb, 3)
    model_info = {
        **describe(embedder._model, settings.SIGLIP_MODEL),
        "embedding_dim": settings.SIGLIP_DIM,
        "second": {**describe(pe_embedder._model, settings.PE_MODEL), "embedding_dim": settings.PE_DIM},
        "siglip_weight": settings.SIGLIP_WEIGHT,
    }
    translator = Translator(settings.TRANSLATION_MODEL)
    query_encoder = QueryEncoder(embedder, translator, settings.TRANSLATION_WEIGHT)
    fused_encoder = FusedEncoder(space, siglip_text=query_encoder, pe=pe_embedder, translator=translator, siglip=embedder)
    sample_texts = [queries[0]["events"][0]["en"]]
    keyframes = sorted(settings.keyframe_dir.glob("L22_V030/*.jpg"))[:64]
    images = [Image.open(p).convert("RGB") for p in keyframes]
    query_vector = fused_encoder.encode_texts(sample_texts)

    logger.info("Latency and memory")
    trake = TrakeService(embedder=fused_encoder)  # real Milvus store, as served by the API
    trake_events = [e["en"] for e in queries[0]["events"]]
    latency = {
        "text_encode_siglip": timed(lambda: embedder.encode_texts(sample_texts), runs=50),
        "text_encode": timed(lambda: fused_encoder.encode_texts(sample_texts), runs=50),
        "vector_search_top100": timed(lambda: vector_store.search(query_vector, 100), runs=50),
        "text_search_end_to_end": timed(lambda: vector_store.search(fused_encoder.encode_texts(sample_texts), 100), runs=50),
        "image_encode": timed(lambda: fused_encoder.image_queries(images[:1]), runs=20),
        "trake_search": timed(lambda: trake.search(trake_events, refine=False), runs=10, warmup=1),
    }
    # The translation cache would hide the model; every run gets a prompt it has not seen.
    vi_texts = iter([e["vi"] for q in queries for e in q["events"]])
    translator.load()
    latency["translate_vi"] = timed(lambda: translator.translate([next(vi_texts)]), runs=30)
    latency["text_search_vi_end_to_end"] = timed(
        lambda: vector_store.search(fused_encoder.encode_texts([next(vi_texts)]), 100), runs=30
    )
    throughput = {}
    for name, model in (("siglip2", embedder), ("pe_core", pe_embedder)):
        started = time.perf_counter()
        model.encode_images(images)
        throughput[name] = round(len(images) / (time.perf_counter() - started), 1)
    vram = {
        "model_weights_gb": siglip_weights_gb,
        "pe_weights_gb": pe_weights_gb,
        "peak_text_query_gb": gpu_peak(lambda: fused_encoder.encode_texts(sample_texts)),
        "peak_image_batch32_gb": gpu_peak(lambda: embedder.encode_images(images[:32])),
    }
    vram["translator_weights_gb"] = round(sum(p.numel() * p.element_size() for p in translator._model.parameters()) / 2**30, 3)
    idle = idle_unload(
        [embedder, pe_embedder, translator], warm=lambda: fused_encoder.encode_texts(["một người đàn ông đang đi xe đạp"])
    )

    logger.info("Retrieval quality")
    retrieval = retrieval_table(queries, siglip_videos, embedder, query_encoder, fused_encoder)
    logger.info("ANN accuracy")
    ann = ann_recall(queries, fused_videos, matrix, frame_ids, fused_encoder)
    logger.info("TRAKE variants")
    trake_rows = trake_table(queries, siglip_videos, fused_videos, query_encoder, fused_encoder)
    if args.refine:
        refine = refine_table(queries, fused_videos, args.refine, fused_encoder)
    else:  # keep the last (slow) measurement instead of dropping it from the page
        previous = Path(args.output)
        refine = json.loads(previous.read_text()).get("trake_refine") if previous.exists() else None
    logger.info("Video decoding")
    decoding = decode_benchmark()

    baseline = trake_rows[0]
    default = next(row for row in trake_rows if row["variant"] == FUSED_VARIANT)
    ann_by_ef = {row["ef"]: row for row in ann["rows"]}
    served = ann["rows"][-1]
    improvements = [
        {
            "area": "Vector DB",
            "title": "Độ chính xác ANN (recall@100 so với tìm chính xác)",
            "before": ann_by_ef[PREVIOUS_EF]["recall@100"], "after": served["recall@100"], "unit": "",
            "higher_is_better": True,
            "detail": f"HNSW ef={PREVIOUS_EF} → {INDEX_TYPE} (so với từng vector, kết quả chính xác); độ trễ p50 "
                      f"{ann_by_ef[PREVIOUS_EF]['p50_ms']} → {served['p50_ms']} ms.",
        },
        *retrieval_improvements(retrieval, latency),
        {
            "area": "TRAKE",
            "title": "Điểm TRAKE tiếng Anh (mean R@1,5,20,50,100)",
            "before": baseline["en"]["score"], "after": default["en"]["score"], "unit": "", "higher_is_better": True,
            "detail": "Chuẩn hóa điểm từng sự kiện, λ 0.01/giây, keyframe thay thế quanh mỗi sự kiện, rồi thêm PE-Core.",
        },
        {
            "area": "TRAKE",
            "title": "Điểm TRAKE tiếng Việt",
            "before": baseline["vi"]["score"], "after": default["vi"]["score"], "unit": "", "higher_is_better": True,
            "detail": "Cùng các thay đổi, cộng với dịch câu tiếng Việt sang tiếng Anh.",
        },
        {
            "area": "Bộ nhớ",
            "title": "VRAM giữ khi không có request",
            "before": idle["vram_loaded_gb"], "after": idle["vram_idle_gb"], "unit": "GB", "higher_is_better": False,
            "detail": f"Model tự giải phóng sau {settings.MODEL_IDLE_MINUTES:g} phút không dùng; request đầu tiên sau đó "
                      f"chờ nạp lại {idle['first_request_after_idle_s']} giây. Số đo là bộ nhớ PyTorch; nvidia-smi vẫn thấy "
                      "khoảng 0.2–0.5 GB CUDA context của tiến trình.",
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
        "model": model_info,
        "index": {
            "keyframes": vector_store.count(),
            "videos": len(fused_videos),
            "type": f"{INDEX_TYPE}, tích vô hướng trên vector trộn SigLIP2 + PE-Core",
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
        "second_model": {"choice": SECOND_MODEL_CHOICE},
        "translation": {
            "model": settings.TRANSLATION_MODEL,
            "weight": settings.TRANSLATION_WEIGHT,
            "choice": TRANSLATOR_CHOICE,
        },
        "idle_unload": {"idle_minutes": settings.MODEL_IDLE_MINUTES, **idle},
        "latency": latency,
        "throughput": {
            "image_embedding_per_second": throughput["siglip2"],
            "pe_image_embedding_per_second": throughput["pe_core"],
            "batch_size": len(images),
        },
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
