"""Backfill fixed-interval frames between existing keyframes.

This pipeline leaves the original shots JSON and Parquet files untouched. It
decodes only newly generated frame indices, runs SigLIP, Qwen embedding, local
PP-OCR detection, and PaddleOCR-VL recognition through vLLM. It then writes one
atomic Parquet per video into a separate parquet_v2 directory. Completed
per-video files are resume markers.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence
from urllib.parse import urlparse


def _bootstrap_environment() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--hf_cache_dir", default="../data/cache/")
    parser.add_argument("--cuda_visible_devices", default=None)
    args, _ = parser.parse_known_args()

    cache_dir = Path(args.hf_cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir)
    os.environ["TRANSFORMERS_CACHE"] = str(cache_dir)
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(cache_dir)
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache_dir / "paddlex"))
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices


_bootstrap_environment()

import cv2
import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent.parent))


GROUP_INTERVAL_SECONDS = {
    "L23_a": 1.25,
    "L24_a": 1.25,
    "L25_a": 2.50,
}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
PARQUET_COLUMNS = (
    "video_source",
    "shot_id",
    "frame_idx",
    "start_time",
    "end_time",
    "visual_embedding",
    "qwen_embedding",
    "ocr_text",
    "ocr_confidence",
    "asr_text",
    "detected_objects",
    "keyframe_path",
)


@dataclass
class VideoPlan:
    video_path: Path
    metadata_path: Path
    output_path: Path
    fps: float
    frame_count: int
    frame_ids: tuple[int, ...]
    siglip_embeddings: np.ndarray | None = None
    qwen_embeddings: np.ndarray | None = None


def generate_backfill_frame_ids(
    existing_frame_ids: Sequence[int],
    fps: float,
    interval_seconds: float,
    frame_count: int | None = None,
) -> tuple[int, ...]:
    """Generate unique fixed-interval frames strictly between existing frames."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")

    ordered = sorted(set(int(frame_id) for frame_id in existing_frame_ids))
    existing = set(ordered)
    generated: set[int] = set()
    step = interval_seconds * fps

    for left, right in zip(ordered, ordered[1:]):
        offset = 1
        while True:
            frame_id = int(round(left + offset * step))
            if frame_id >= right:
                break
            if (
                frame_id > left
                and frame_id not in existing
                and (frame_count is None or frame_id < frame_count)
            ):
                generated.add(frame_id)
            offset += 1

    return tuple(sorted(generated))


def _load_existing_frame_ids(metadata_path: Path) -> tuple[int, ...]:
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list: {metadata_path}")

    frame_ids = []
    for index, row in enumerate(data):
        if not isinstance(row, dict) or "best_frame" not in row:
            raise ValueError(
                f"Missing best_frame at row {index} in {metadata_path}"
            )
        frame_ids.append(int(row["best_frame"]))
    if len(set(frame_ids)) < 2:
        raise ValueError(f"At least two keyframes are required: {metadata_path}")
    return tuple(sorted(set(frame_ids)))


def _read_video_info(video_path: Path) -> tuple[float, int]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if fps <= 0 or frame_count <= 0:
        raise RuntimeError(f"Could not read FPS/frame count from {video_path}")
    return fps, frame_count


def _video_index(video_dir: Path) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for path in sorted(video_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if path.stem in output:
            raise RuntimeError(
                f"Multiple video files have the same stem {path.stem}: "
                f"{output[path.stem]} and {path}"
            )
        output[path.stem] = path.resolve()
    return output


def _is_completed_parquet(path: Path, expected_frame_ids: Sequence[int]) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        import pyarrow.parquet as parquet

        schema = set(parquet.read_schema(path).names)
        if not set(PARQUET_COLUMNS).issubset(schema):
            return False
        frame = pd.read_parquet(path, columns=["frame_idx"])
    except Exception as exc:
        logger.warning(f"Invalid v2 Parquet {path}, will rebuild: {exc}")
        return False
    actual = tuple(sorted(set(int(value) for value in frame["frame_idx"])))
    return actual == tuple(expected_frame_ids) and len(frame) == len(expected_frame_ids)


def build_video_plans(args) -> tuple[list[VideoPlan], int, int]:
    video_dir = Path(args.video_dir).expanduser().resolve()
    metadata_dir = Path(args.metadata_dir).expanduser().resolve()
    parquet_dir = Path(args.parquet_dir).expanduser().resolve()
    parquet_dir.mkdir(parents=True, exist_ok=True)

    videos = _video_index(video_dir)
    metadata_paths = sorted(metadata_dir.glob("*/*_shots.json"))
    if args.video_limit is not None:
        metadata_paths = metadata_paths[: args.video_limit]
    if not metadata_paths:
        raise FileNotFoundError(f"No *_shots.json files found under {metadata_dir}")

    plans: list[VideoPlan] = []
    total_new_frames = 0
    completed_videos = 0
    for metadata_path in metadata_paths:
        video_id = metadata_path.parent.name
        video_path = videos.get(video_id)
        if video_path is None:
            raise FileNotFoundError(
                f"Video {video_id} referenced by {metadata_path} was not found "
                f"under {video_dir}"
            )

        fps, frame_count = _read_video_info(video_path)
        existing = _load_existing_frame_ids(metadata_path)
        frame_ids = generate_backfill_frame_ids(
            existing,
            fps,
            args.interval_seconds,
            frame_count,
        )
        output_path = parquet_dir / f"{video_id}.parquet"
        total_new_frames += len(frame_ids)

        if (
            not args.overwrite
            and _is_completed_parquet(output_path, frame_ids)
        ):
            completed_videos += 1
            logger.info(
                f"Skipping completed v2 Parquet: {output_path.name} "
                f"({len(frame_ids)} new frames)"
            )
            continue

        plans.append(
            VideoPlan(
                video_path=video_path,
                metadata_path=metadata_path.resolve(),
                output_path=output_path,
                fps=fps,
                frame_count=frame_count,
                frame_ids=frame_ids,
            )
        )

    return plans, total_new_frames, completed_videos


def _decoded_batches(
    plan: VideoPlan,
    batch_size: int,
) -> Iterator[tuple[tuple[int, ...], list[Image.Image]]]:
    import decord

    reader = decord.VideoReader(
        str(plan.video_path),
        ctx=decord.cpu(0),
        num_threads=4,
    )
    for start in range(0, len(plan.frame_ids), batch_size):
        ids = plan.frame_ids[start : start + batch_size]
        arrays = reader.get_batch(list(ids)).asnumpy()
        images = [Image.fromarray(array).convert("RGB") for array in arrays]
        yield ids, images
    del reader


def _clear_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _embed_images_resilient(service, images: list[Image.Image]) -> np.ndarray:
    try:
        return np.asarray(
            service.get_image_embeddings_batch(images),
            dtype=np.float32,
        )
    except RuntimeError as exc:
        is_oom = "out of memory" in str(exc).lower()
        if not is_oom or len(images) == 1:
            raise
        logger.warning(
            f"Embedding OOM at batch {len(images)}; retrying two halves"
        )
        _clear_cuda_cache()
        middle = len(images) // 2
        return np.concatenate(
            [
                _embed_images_resilient(service, images[:middle]),
                _embed_images_resilient(service, images[middle:]),
            ],
            axis=0,
        )


def _run_embedding_stage(
    plans: list[VideoPlan],
    service,
    attribute: str,
    label: str,
    decode_batch_size: int,
) -> None:
    service.load_model()
    try:
        for plan in tqdm(plans, desc=label):
            chunks = []
            for _ids, images in _decoded_batches(plan, decode_batch_size):
                chunks.append(_embed_images_resilient(service, images))
            embeddings = (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.empty((0, 0), dtype=np.float32)
            )
            if len(embeddings) != len(plan.frame_ids):
                raise RuntimeError(
                    f"{label} returned {len(embeddings)} vectors for "
                    f"{len(plan.frame_ids)} frames in {plan.video_path.name}"
                )
            setattr(plan, attribute, embeddings)
    finally:
        service.unload_model()


def _compact_json(values: np.ndarray | Sequence[float]) -> str:
    return json.dumps(
        np.asarray(values, dtype=np.float32).tolist(),
        separators=(",", ":"),
    )


def _atomic_write_parquet(records: list[dict], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        pd.DataFrame(records, columns=PARQUET_COLUMNS).to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _build_records(
    plan: VideoPlan,
    ocr_texts: Sequence[str],
    ocr_confidences: Sequence[str],
) -> list[dict]:
    if plan.siglip_embeddings is None or plan.qwen_embeddings is None:
        raise RuntimeError(f"Missing embeddings for {plan.video_path.name}")
    if not (
        len(plan.frame_ids)
        == len(plan.siglip_embeddings)
        == len(plan.qwen_embeddings)
        == len(ocr_texts)
        == len(ocr_confidences)
    ):
        raise RuntimeError(f"Backfill output length mismatch for {plan.video_path.name}")

    records = []
    for index, frame_id in enumerate(plan.frame_ids):
        timestamp = float(frame_id / plan.fps)
        shot_id = f"{plan.video_path.stem}_frame_{frame_id:06d}"
        records.append(
            {
                "video_source": plan.video_path.name,
                "shot_id": shot_id,
                "frame_idx": int(frame_id),
                # v2 stores the exact keyframe timestamp, not the parent shot range.
                "start_time": timestamp,
                "end_time": timestamp,
                "visual_embedding": _compact_json(plan.siglip_embeddings[index]),
                "qwen_embedding": _compact_json(plan.qwen_embeddings[index]),
                "ocr_text": ocr_texts[index],
                "ocr_confidence": ocr_confidences[index],
                "asr_text": "",
                "detected_objects": "[]",
                # Images are decoded on demand through /video-frame.
                "keyframe_path": (
                    f"video://{plan.video_path.name}#frame={int(frame_id)}"
                ),
            }
        )
    return records


def _create_ocr_service(args):
    from backend.app.services.ai.paddle_vllm_ocr import PaddleVLLMOCRService

    return PaddleVLLMOCRService(
        server_url=args.ocr_vllm_server_url,
        served_model_name=args.ocr_vllm_model,
        api_key=args.ocr_vllm_api_key,
        request_timeout_seconds=args.ocr_vllm_timeout_seconds,
        max_retries=args.ocr_vllm_max_retries,
        retry_backoff_seconds=args.ocr_vllm_retry_backoff_seconds,
        detector_model=args.ocr_detector_model,
        detector_model_dir=args.ocr_detector_model_dir,
        detector_device=args.ocr_detector_device,
        detector_batch_size=args.ocr_detector_batch_size,
        detector_enable_mkldnn=args.ocr_detector_mkldnn,
        detector_cpu_threads=args.ocr_detector_cpu_threads,
        detector_limit_side_len=args.ocr_detector_limit_side_len,
        detector_pixel_threshold=args.ocr_detector_pixel_threshold,
        detector_box_threshold=args.ocr_detector_box_threshold,
        detector_unclip_ratio=args.ocr_detector_unclip_ratio,
        crop_padding_ratio=args.ocr_crop_padding_ratio,
        min_crop_height=args.ocr_min_crop_height,
        image_max_side=args.ocr_image_max_side,
        max_new_tokens=args.ocr_max_new_tokens,
        recognition_batch_size=args.ocr_batch_size,
        overlay_cache_enabled=args.ocr_overlay_cache,
        overlay_hash_distance=args.ocr_overlay_hash_distance,
        overlay_min_iou=args.ocr_overlay_min_iou,
        prompt_override=args.ocr_prompt,
        use_detector=args.ocr_mode == "detector_crops",
    )


def _run_ocr_and_write(plans: list[VideoPlan], args) -> None:
    service = _create_ocr_service(args)
    service.load_model()
    try:
        for plan in tqdm(plans, desc="PaddleOCR-VL (vLLM) + Parquet v2"):
            service.reset_overlay_cache()
            texts: list[str] = []
            confidences: list[str] = []
            progress = tqdm(
                total=len(plan.frame_ids),
                desc=plan.video_path.name,
                leave=False,
            )
            try:
                for _ids, images in _decoded_batches(
                    plan,
                    args.ocr_frame_batch_size,
                ):
                    if args.ocr_mode == "full_frame":
                        batch_texts = service.extract_full_frames_batch(images)
                        texts.extend(batch_texts)
                        confidences.extend("[]" for _ in batch_texts)
                    else:
                        regions_batch = service.extract_regions_batch(images)
                        for regions in regions_batch:
                            texts.append(
                                "\n".join(region["text"] for region in regions)
                            )
                            confidences.append(
                                json.dumps(
                                    [
                                        region["detection_score"]
                                        for region in regions
                                    ],
                                    separators=(",", ":"),
                                )
                            )
                    progress.update(len(images))
            finally:
                progress.close()

            records = _build_records(plan, texts, confidences)
            _atomic_write_parquet(records, plan.output_path)
            stats = service.overlay_cache_stats()
            logger.info(
                f"Saved {len(records)} new records -> {plan.output_path}; "
                f"OCR regions={stats['regions']}, hits={stats['hits']}, "
                f"misses={stats['misses']}"
            )
            plan.siglip_embeddings = None
            plan.qwen_embeddings = None
            gc.collect()
    finally:
        service.unload_model()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Add fixed-interval frames between existing keyframes and write "
            "only the new records to parquet_v2"
        )
    )
    parser.add_argument(
        "--group",
        required=True,
        choices=tuple(GROUP_INTERVAL_SECONDS),
    )
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--metadata_dir", required=True)
    parser.add_argument("--parquet_dir", required=True)
    parser.add_argument("--interval_seconds", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--video_limit", type=int, default=None)

    parser.add_argument("--hf_cache_dir", default="../data/cache/")
    parser.add_argument("--cuda_visible_devices", default=None)
    parser.add_argument("--embedding_device", default="cuda:0")
    parser.add_argument("--decode_batch_size", type=int, default=64)

    parser.add_argument(
        "--siglip_model",
        default="google/siglip2-so400m-patch14-384",
    )
    parser.add_argument("--siglip_batch_size", type=int, default=64)
    parser.add_argument(
        "--qwen_embedding_model",
        default="Qwen/Qwen3-VL-Embedding-2B",
    )
    parser.add_argument("--qwen_image_max_side", type=int, default=768)
    parser.add_argument("--qwen_batch_size", type=int, default=16)

    parser.add_argument(
        "--ocr_mode",
        choices=("full_frame", "detector_crops"),
        default="detector_crops",
    )
    parser.add_argument(
        "--ocr_vllm_server_url",
        default="http://127.0.0.1:62401/v1",
    )
    parser.add_argument(
        "--ocr_vllm_model",
        default="paddleocr_vl_1.6_fullft",
    )
    parser.add_argument("--ocr_vllm_api_key", default="EMPTY")
    parser.add_argument("--ocr_vllm_timeout_seconds", type=float, default=300.0)
    parser.add_argument("--ocr_vllm_max_retries", type=int, default=3)
    parser.add_argument(
        "--ocr_vllm_retry_backoff_seconds",
        type=float,
        default=1.0,
    )
    parser.add_argument("--ocr_detector_model", default="PP-OCRv6_medium_det")
    parser.add_argument("--ocr_detector_model_dir", default=None)
    parser.add_argument("--ocr_detector_device", default="gpu:0")
    parser.add_argument("--ocr_detector_batch_size", type=int, default=16)
    parser.add_argument("--ocr_detector_cpu_threads", type=int, default=10)
    parser.add_argument(
        "--ocr_detector_mkldnn",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--ocr_detector_limit_side_len", type=int, default=1920)
    parser.add_argument("--ocr_detector_pixel_threshold", type=float, default=0.25)
    parser.add_argument("--ocr_detector_box_threshold", type=float, default=0.45)
    parser.add_argument("--ocr_detector_unclip_ratio", type=float, default=1.7)
    parser.add_argument("--ocr_crop_padding_ratio", type=float, default=0.10)
    parser.add_argument("--ocr_min_crop_height", type=int, default=48)
    parser.add_argument("--ocr_image_max_side", type=int, default=1280)
    parser.add_argument("--ocr_max_new_tokens", type=int, default=128)
    parser.add_argument(
        "--ocr_batch_size",
        type=int,
        default=16,
        help="Maximum concurrent crop requests sent to vLLM",
    )
    parser.add_argument("--ocr_frame_batch_size", type=int, default=16)
    parser.add_argument(
        "--ocr_overlay_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--ocr_overlay_hash_distance", type=int, default=2)
    parser.add_argument("--ocr_overlay_min_iou", type=float, default=0.90)
    parser.add_argument("--ocr_prompt", default="OCR:")
    return parser


def validate_args(args) -> None:
    if args.interval_seconds is None:
        args.interval_seconds = GROUP_INTERVAL_SECONDS[args.group]
    if args.interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    for name in (
        "decode_batch_size",
        "siglip_batch_size",
        "qwen_batch_size",
        "ocr_detector_batch_size",
        "ocr_detector_cpu_threads",
        "ocr_batch_size",
        "ocr_frame_batch_size",
        "ocr_max_new_tokens",
    ):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.video_limit is not None and args.video_limit < 1:
        raise ValueError("video_limit must be positive")
    if args.ocr_vllm_timeout_seconds <= 0:
        raise ValueError("ocr_vllm_timeout_seconds must be positive")
    if args.ocr_vllm_max_retries < 0:
        raise ValueError("ocr_vllm_max_retries must be non-negative")
    if args.ocr_vllm_retry_backoff_seconds < 0:
        raise ValueError("ocr_vllm_retry_backoff_seconds must be non-negative")
    if not args.ocr_vllm_model.strip():
        raise ValueError("ocr_vllm_model must not be empty")
    if not args.ocr_prompt:
        raise ValueError("ocr_prompt must not be empty")
    parsed_ocr_url = urlparse(args.ocr_vllm_server_url)
    if (
        parsed_ocr_url.scheme not in {"http", "https"}
        or not parsed_ocr_url.netloc
    ):
        raise ValueError("ocr_vllm_server_url must be an absolute HTTP(S) URL")
    if not args.dry_run:
        if (
            args.ocr_mode == "detector_crops"
            and args.ocr_detector_model_dir
            and not Path(args.ocr_detector_model_dir).expanduser().is_dir()
        ):
            raise FileNotFoundError(
                f"OCR detector directory not found: {args.ocr_detector_model_dir}"
            )


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    logger.info(
        f"Backfill {args.group}: interval={args.interval_seconds}s | "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unchanged>')}"
    )

    plans, total_new_frames, completed_videos = build_video_plans(args)
    pending_frames = sum(len(plan.frame_ids) for plan in plans)
    logger.info(
        f"Backfill plan: total new frames={total_new_frames}; "
        f"completed videos={completed_videos}; pending videos={len(plans)}; "
        f"pending frames={pending_frames}"
    )
    if args.dry_run or not plans:
        return

    # Fail before the expensive embedding stages when the external OCR service
    # is down or the served model name does not match.
    ocr_preflight = _create_ocr_service(args)
    ocr_preflight.check_server()

    from backend.app.services.ai.qwen_embedding import QwenEmbeddingService
    from backend.app.services.ai.siglip import SigLIPService

    siglip = SigLIPService(
        model_name=args.siglip_model,
        device=args.embedding_device,
        batch_size=args.siglip_batch_size,
    )
    _run_embedding_stage(
        plans,
        siglip,
        "siglip_embeddings",
        "SigLIP v2",
        args.decode_batch_size,
    )

    qwen = QwenEmbeddingService(
        model_name=args.qwen_embedding_model,
        device=args.embedding_device,
        image_max_side=args.qwen_image_max_side,
        batch_size=args.qwen_batch_size,
    )
    _run_embedding_stage(
        plans,
        qwen,
        "qwen_embeddings",
        "Qwen embeddings v2",
        args.decode_batch_size,
    )

    _run_ocr_and_write(plans, args)
    logger.info(
        f"Backfill complete: {len(plans)} new Parquet files written under "
        f"{Path(args.parquet_dir).expanduser().resolve()}"
    )


if __name__ == "__main__":
    main()
