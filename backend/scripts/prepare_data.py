"""Offline video ingestion with SigLIP keyframes and dual visual embeddings."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path


def _bootstrap_environment() -> None:
    """Apply cache/GPU CLI options before importing Torch/Transformers services."""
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
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices


_bootstrap_environment()

import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent.parent))

from backend.app.core.config import settings


VIDEO_EXTENSIONS = (".mp4", ".avi")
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

def _records_frame(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records, columns=PARQUET_COLUMNS)


def _atomic_write_parquet(records: list[dict], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.tmp"
    )
    try:
        _records_frame(records).to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _parquet_dir(args) -> Path:
    return Path(
        args.parquet_dir if args.parquet_dir else args.output_dir
    ).expanduser().resolve()


def parquet_path_for_video(video_path: Path, args) -> Path:
    return _parquet_dir(args) / f"{video_path.stem}.parquet"


def has_completed_parquet(video_path: Path, args) -> bool:
    """Treat only a readable Parquet with the current schema as completed."""
    parquet_path = parquet_path_for_video(video_path, args)
    if not parquet_path.is_file() or parquet_path.stat().st_size == 0:
        return False

    try:
        import pyarrow.parquet as parquet

        columns = set(parquet.read_schema(parquet_path).names)
    except Exception as exc:
        logger.warning(f"Invalid Parquet, will reprocess {video_path.name}: {exc}")
        return False

    return set(PARQUET_COLUMNS).issubset(columns)


def _load_rgb_images(paths: list[Path]) -> list[Image.Image]:
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    return images


def _embed_paths(service, paths: list[Path], batch_size: int) -> np.ndarray:
    chunks = []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        images = _load_rgb_images(batch_paths)
        chunks.append(service.get_image_embeddings_batch(images))
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def _find_video_files(directory: Path) -> list[Path]:
    videos = []
    for extension in VIDEO_EXTENSIONS:
        videos.extend(
            Path(path)
            for path in glob.glob(
                str(directory / "**" / f"*{extension}"),
                recursive=True,
            )
        )
    return sorted(set(videos))


def resolve_video_files(args) -> list[Path]:
    if args.video_path:
        paths = [Path(args.video_path).expanduser().resolve()]
    elif args.folder:
        paths = _find_video_files(
            (Path(settings.VIDEO_DIR) / args.folder).expanduser().resolve()
        )
    elif args.dir:
        paths = _find_video_files(Path(args.dir).expanduser().resolve())
    else:
        paths = _find_video_files(Path(settings.VIDEO_DIR).expanduser().resolve())

    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Video not found: {missing[0]}")
    logger.info(f"Found {len(paths)} video(s)")
    return paths


def _load_keyframe_metadata(video_path: Path, output_dir: Path) -> list[dict]:
    video_name = video_path.stem
    json_path = output_dir / video_name / f"{video_name}_shots.json"
    if not json_path.is_file():
        logger.warning(f"No keyframe metadata found: {json_path}")
        return []
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    return metadata if isinstance(metadata, list) else []


def _reusable_keyframe_metadata(
    video_path: Path,
    output_dir: Path,
) -> list[dict]:
    """Return existing metadata only when every referenced keyframe is present."""
    try:
        metadata = _load_keyframe_metadata(video_path, output_dir)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        logger.warning(f"Invalid keyframe metadata for {video_path.name}: {exc}")
        return []

    if not metadata:
        return []
    for keyframe in metadata:
        try:
            keyframe_path = Path(keyframe["keyframe_path"]).expanduser().resolve()
        except (KeyError, TypeError):
            return []
        if not keyframe_path.is_file():
            logger.warning(f"Missing existing keyframe: {keyframe_path}")
            return []
    return metadata


def run_siglip_stage(video_paths: list[Path], args) -> dict[Path, list[dict]]:
    """Extract original-size keyframes and produce SigLIP embeddings."""
    if not video_paths:
        return {}

    from backend.app.services.ai.siglip import SigLIPService
    from backend.scripts.extract_keyframes_siglip import (
        extract_keyframes_from_video,
    )

    service = SigLIPService(
        model_name=args.siglip_model,
        device=args.embedding_device,
        batch_size=args.siglip_batch_size,
    )
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_by_video: dict[Path, list[dict]] = {}

    service.load_model()
    try:
        for video_path in tqdm(video_paths, desc="SigLIP keyframes"):
            metadata = (
                []
                if args.overwrite
                else _reusable_keyframe_metadata(video_path, output_dir)
            )
            if metadata:
                logger.info(
                    f"Reusing {len(metadata)} existing keyframes for "
                    f"{video_path.name}"
                )
            else:
                extract_keyframes_from_video(
                    str(video_path),
                    str(output_dir),
                    scene_threshold=args.scene_threshold,
                    sample_rate=args.sample_rate,
                    diversity_threshold=args.diversity_threshold,
                    save_json=True,
                    embedding_service=service,
                )
                metadata = _load_keyframe_metadata(video_path, output_dir)
            valid_metadata = []
            keyframe_paths = []
            for keyframe in metadata:
                path = Path(keyframe["keyframe_path"]).expanduser().resolve()
                if not path.is_file():
                    logger.warning(f"Missing keyframe, skipped: {path}")
                    continue
                valid_metadata.append(keyframe)
                keyframe_paths.append(path)

            vectors = _embed_paths(
                service,
                keyframe_paths,
                args.siglip_batch_size,
            )
            if len(vectors) != len(valid_metadata):
                raise RuntimeError(
                    f"SigLIP returned {len(vectors)} vectors for "
                    f"{len(valid_metadata)} keyframes in {video_path.name}"
                )

            records = []
            for keyframe, keyframe_path, vector in zip(
                valid_metadata,
                keyframe_paths,
                vectors,
            ):
                records.append(
                    {
                        "video_source": video_path.name,
                        "shot_id": keyframe["shot_id"],
                        "frame_idx": int(keyframe["best_frame"]),
                        "start_time": float(keyframe["start_time"]),
                        "end_time": float(keyframe["end_time"]),
                        "visual_embedding": json.dumps(vector.tolist()),
                        "qwen_embedding": "[]",
                        "ocr_text": "",
                        "ocr_confidence": "[]",
                        "asr_text": "",
                        "detected_objects": "[]",
                        "keyframe_path": str(keyframe_path),
                    }
                )
            records_by_video[video_path] = records
            logger.info(
                f"Prepared {len(records)} SigLIP records for {video_path.name}"
            )
    finally:
        service.unload_model()

    return records_by_video


def run_fixed_interval_stage(
    video_paths: list[Path], args
) -> dict[Path, list[dict]]:
    """Extract keyframes at a fixed time interval (no SigLIP shot detection).

    Phase 1 is replaced by a simple time-based sampler that cuts one frame
    every ``args.keyframe_interval`` seconds.  Phase 2 (diversity filtering) is
    skipped entirely.  The extracted frames are then embedded by SigLIP exactly
    like in :func:`run_siglip_stage` so the rest of the pipeline is unchanged.
    """
    if not video_paths:
        return {}

    from backend.app.services.ai.siglip import SigLIPService
    from backend.scripts.extract_keyframes_siglip import (
        extract_keyframes_fixed_interval,
    )

    service = SigLIPService(
        model_name=args.siglip_model,
        device=args.embedding_device,
        batch_size=args.siglip_batch_size,
    )
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_by_video: dict[Path, list[dict]] = {}

    service.load_model()
    try:
        for video_path in tqdm(video_paths, desc="Fixed-interval keyframes"):
            metadata = (
                []
                if args.overwrite
                else _reusable_keyframe_metadata(video_path, output_dir)
            )
            if metadata:
                logger.info(
                    f"Reusing {len(metadata)} existing keyframes for "
                    f"{video_path.name}"
                )
            else:
                metadata = extract_keyframes_fixed_interval(
                    str(video_path),
                    str(output_dir),
                    interval=args.keyframe_interval,
                    save_json=True,
                )

            valid_metadata = []
            keyframe_paths = []
            for keyframe in metadata:
                path = Path(keyframe["keyframe_path"]).expanduser().resolve()
                if not path.is_file():
                    logger.warning(f"Missing keyframe, skipped: {path}")
                    continue
                valid_metadata.append(keyframe)
                keyframe_paths.append(path)

            vectors = _embed_paths(service, keyframe_paths, args.siglip_batch_size)
            if len(vectors) != len(valid_metadata):
                raise RuntimeError(
                    f"SigLIP returned {len(vectors)} vectors for "
                    f"{len(valid_metadata)} keyframes in {video_path.name}"
                )

            records = []
            for keyframe, keyframe_path, vector in zip(
                valid_metadata, keyframe_paths, vectors
            ):
                records.append(
                    {
                        "video_source": video_path.name,
                        "shot_id": keyframe["shot_id"],
                        "frame_idx": int(keyframe["best_frame"]),
                        "start_time": float(keyframe["start_time"]),
                        "end_time": float(keyframe["end_time"]),
                        "visual_embedding": json.dumps(vector.tolist()),
                        "qwen_embedding": "[]",
                        "ocr_text": "",
                        "ocr_confidence": "[]",
                        "asr_text": "",
                        "detected_objects": "[]",
                        "keyframe_path": str(keyframe_path),
                    }
                )
            records_by_video[video_path] = records
            logger.info(
                f"Prepared {len(records)} fixed-interval records for {video_path.name}"
            )
    finally:
        service.unload_model()

    return records_by_video


def run_qwen_embedding_stage(records_by_video: dict[Path, list[dict]], args) -> None:
    """Add Qwen3-VL image embeddings using the validated notebook loader."""
    if not records_by_video:
        return

    from backend.app.services.ai.qwen_embedding import QwenEmbeddingService

    service = QwenEmbeddingService(
        model_name=args.qwen_embedding_model,
        device=args.embedding_device,
        image_max_side=args.qwen_image_max_side,
        batch_size=args.qwen_batch_size,
    )
    service.load_model()
    try:
        for video_path, records in tqdm(
            records_by_video.items(),
            desc="Qwen embeddings",
        ):
            paths = [Path(record["keyframe_path"]) for record in records]
            vectors = _embed_paths(service, paths, args.qwen_batch_size)
            if len(vectors) != len(records):
                raise RuntimeError(
                    f"Qwen returned {len(vectors)} vectors for {len(records)} "
                    f"keyframes in {video_path.name}"
                )
            for record, vector in zip(records, vectors):
                record["qwen_embedding"] = json.dumps(vector.tolist())
    finally:
        service.unload_model()


def run_ocr_stage(
    records_by_video: dict[Path, list[dict]],
    args,
    on_video_done=None,
) -> None:
    """Run fine-tuned Qwen OCR on full frames or Paddle-detected crops."""
    if not records_by_video:
        return

    from backend.app.services.ai.paddle_qwen_ocr import PaddleQwenOCRService

    service = PaddleQwenOCRService(
        model_dir=args.ocr_model_dir,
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
        prompt_mode=args.ocr_prompt_mode,
        prompt_override=args.ocr_prompt_override,
        cpu_max_memory_gib=args.ocr_cpu_max_memory_gib,
        use_detector=args.ocr_mode == "detector_crops",
    )
    service.load_model()
    try:
        for video_path, records in tqdm(records_by_video.items(), desc="Qwen OCR"):
            service.reset_overlay_cache()
            with tqdm(total=len(records), desc=video_path.name, leave=False) as progress:
                for start in range(0, len(records), args.ocr_batch_size):
                    batch_records = records[start:start + args.ocr_batch_size]
                    images = _load_rgb_images(
                        [Path(record["keyframe_path"]) for record in batch_records]
                    )
                    if args.ocr_mode == "full_frame":
                        texts = service.extract_full_frames_batch(images)
                        if len(texts) != len(batch_records):
                            raise RuntimeError(
                                f"OCR returned {len(texts)} texts for a batch of "
                                f"{len(batch_records)} full frames"
                            )
                        for record, text in zip(batch_records, texts):
                            record["ocr_text"] = text
                            record["ocr_confidence"] = "[]"
                    else:
                        regions_batch = service.extract_regions_batch(images)
                        if len(regions_batch) != len(batch_records):
                            raise RuntimeError(
                                f"OCR returned {len(regions_batch)} image results "
                                f"for a batch of {len(batch_records)}"
                            )
                        for record, regions in zip(batch_records, regions_batch):
                            record["ocr_text"] = "\n".join(
                                region["text"] for region in regions
                            )
                            # Qwen is generative and has no calibrated score.
                            record["ocr_confidence"] = json.dumps(
                                [
                                    region["detection_score"]
                                    for region in regions
                                ]
                            )
                    progress.update(len(batch_records))
            cache_stats = service.overlay_cache_stats()
            if args.ocr_mode == "full_frame":
                logger.info(
                    f"Full-frame Qwen OCR for {video_path.name}: "
                    f"{cache_stats['full_frames']} frames, "
                    f"recognition={cache_stats['recognition_seconds']:.1f}s"
                )
            else:
                logger.info(
                    f"OCR overlay cache for {video_path.name}: "
                    f"{cache_stats['regions']} regions, "
                    f"{cache_stats['hits']} hits, "
                    f"{cache_stats['misses']} Qwen crops, "
                    f"detection={cache_stats['detection_seconds']:.1f}s, "
                    f"recognition={cache_stats['recognition_seconds']:.1f}s"
                )
            if on_video_done is not None:
                on_video_done(video_path, records)
    finally:
        service.unload_model()


def write_parquet_file(video_path: Path, records: list[dict], args) -> Path:
    parquet_path = parquet_path_for_video(video_path, args)
    _atomic_write_parquet(records, parquet_path)
    logger.info(f"Saved {len(records)} records -> {parquet_path}")
    return parquet_path


def write_parquet_files(records_by_video: dict[Path, list[dict]], args) -> None:
    for video_path, records in records_by_video.items():
        write_parquet_file(video_path, records, args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SigLIP keyframe extraction, SigLIP + Qwen embeddings, and "
            "full-frame or detection-assisted fine-tuned Qwen OCR"
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video_path", help="Path to one video")
    source.add_argument(
        "--folder",
        help="Subfolder inside configured VIDEO_DIR, for example Videos_L21_a",
    )
    source.add_argument("--dir", help="Custom video directory, searched recursively")
    source.add_argument("--all", action="store_true", help="Process all VIDEO_DIR")

    parser.add_argument("--output_dir", default=settings.FRAME_DIR)
    parser.add_argument("--parquet_dir", default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess videos even when a completed Parquet already exists",
    )
    parser.add_argument(
        "--keyframe_mode",
        default="siglip",
        choices=("siglip", "fixed_interval"),
        help=(
            "How to detect keyframes at Phase 1.\n"
            "  siglip         – PySceneDetect shot cuts → SigLIP diversity "
            "filter (default).\n"
            "  fixed_interval – Cut one frame every --keyframe_interval seconds, "
            "skipping shot detection and diversity filtering entirely."
        ),
    )
    parser.add_argument(
        "--keyframe_interval",
        type=float,
        default=1.25,
        help=(
            "Seconds between keyframes when --keyframe_mode=fixed_interval "
            "(default: 1.25). Has no effect in siglip mode."
        ),
    )

    parser.add_argument("--hf_cache_dir", default="../data/cache/")
    parser.add_argument(
        "--cuda_visible_devices",
        default=None,
        help="Physical GPU IDs, e.g. 4 or 4,5. Applied before importing Torch.",
    )
    parser.add_argument(
        "--embedding_device",
        default="cuda:0",
        help="Logical device for SigLIP and Qwen embedding stages",
    )

    parser.add_argument(
        "--siglip_model",
        default="google/siglip2-so400m-patch14-384",
    )
    parser.add_argument("--siglip_batch_size", type=int, default=16)
    parser.add_argument("--scene_threshold", type=float, default=27.0)
    parser.add_argument("--sample_rate", type=float, default=1.0)
    parser.add_argument("--diversity_threshold", type=float, default=0.85)

    parser.add_argument(
        "--qwen_embedding_model",
        default="Qwen/Qwen3-VL-Embedding-2B",
    )
    parser.add_argument("--qwen_image_max_side", type=int, default=768)
    parser.add_argument("--qwen_batch_size", type=int, default=2)

    parser.add_argument(
        "--ocr_model_dir",
        required=True,
        help=(
            "Exact LoRA adapter directory or a trained-model parent containing "
            "lora_adapter/adapter_config.json"
        ),
    )
    parser.add_argument(
        "--ocr_detector_model",
        default="PP-OCRv6_medium_det",
    )
    parser.add_argument(
        "--ocr_mode",
        choices=("full_frame", "detector_crops"),
        default="detector_crops",
        help="Run Qwen on each full keyframe or on Paddle-detected text crops",
    )
    parser.add_argument(
        "--ocr_detector_model_dir",
        default=None,
        help="Local Paddle detector directory; avoids runtime model download",
    )
    parser.add_argument("--ocr_detector_device", default="cpu")
    parser.add_argument("--ocr_detector_batch_size", type=int, default=8)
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
        default=1,
        help="Number of keyframes/text crops batched for Qwen OCR recognition",
    )
    parser.add_argument(
        "--ocr_overlay_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--ocr_overlay_hash_distance", type=int, default=2)
    parser.add_argument("--ocr_overlay_min_iou", type=float, default=0.90)
    parser.add_argument(
        "--ocr_prompt_mode",
        choices=("handwriting", "markdown"),
        default="handwriting",
    )
    parser.add_argument("--ocr_prompt_override", default=None)
    parser.add_argument("--ocr_cpu_max_memory_gib", type=int, default=24)
    return parser


def validate_args(args) -> None:
    if args.siglip_batch_size < 1 or args.qwen_batch_size < 1:
        raise ValueError("Embedding batch sizes must be positive")
    if args.ocr_batch_size < 1:
        raise ValueError("ocr_batch_size must be positive")
    if args.ocr_detector_batch_size < 1:
        raise ValueError("ocr_detector_batch_size must be positive")
    if args.ocr_detector_cpu_threads < 1:
        raise ValueError("ocr_detector_cpu_threads must be positive")
    if args.ocr_overlay_hash_distance < 0:
        raise ValueError("ocr_overlay_hash_distance must be non-negative")
    if not 0 <= args.ocr_overlay_min_iou <= 1:
        raise ValueError("ocr_overlay_min_iou must be in [0, 1]")
    if args.sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if args.keyframe_interval <= 0:
        raise ValueError("keyframe_interval must be positive")

    if not 0 <= args.diversity_threshold <= 1:
        raise ValueError("diversity_threshold must be in [0, 1]")
    if not 0 <= args.ocr_detector_box_threshold <= 1:
        raise ValueError("ocr_detector_box_threshold must be in [0, 1]")
    if not Path(args.ocr_model_dir).expanduser().exists():
        raise FileNotFoundError(f"OCR model directory not found: {args.ocr_model_dir}")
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
    logger.info(f"HF_HOME={os.environ['HF_HOME']}")
    logger.info(
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unchanged>')}"
    )
    logger.info(f"Keyframe mode: {args.keyframe_mode}")
    if args.keyframe_mode == "fixed_interval":
        logger.info(f"  interval={args.keyframe_interval}s")
    else:
        logger.info(
            f"  scene_threshold={args.scene_threshold}  "
            f"sample_rate={args.sample_rate}  "
            f"diversity_threshold={args.diversity_threshold}"
        )
    logger.info(
        f"OCR mode={args.ocr_mode}; batch={args.ocr_batch_size}; "
        f"image_max_side={args.ocr_image_max_side}; "
        f"max_new_tokens={args.ocr_max_new_tokens}"
    )

    video_paths = resolve_video_files(args)
    if not video_paths:
        logger.warning("No .mp4 or .avi videos found")
        return

    pending_videos = []
    completed_count = 0
    for video_path in video_paths:
        if not args.overwrite and has_completed_parquet(video_path, args):
            logger.info(f"Skipping completed video: {video_path.name}")
            completed_count += 1
        else:
            pending_videos.append(video_path)

    if not pending_videos:
        logger.info(f"All {len(video_paths)} videos are already complete")
        return

    if args.keyframe_mode == "fixed_interval":
        records_by_video = run_fixed_interval_stage(pending_videos, args)
    else:
        records_by_video = run_siglip_stage(pending_videos, args)

    # Empty videos are valid completed jobs and should also be skipped on resume.
    for video_path in list(records_by_video):
        if records_by_video[video_path]:
            continue
        write_parquet_file(video_path, [], args)
        completed_count += 1
        del records_by_video[video_path]

    run_qwen_embedding_stage(records_by_video, args)

    def finish_video(video_path: Path, records: list[dict]) -> None:
        write_parquet_file(video_path, records, args)
        logger.info(f"Completed {video_path.name}")

    run_ocr_stage(
        records_by_video,
        args,
        on_video_done=finish_video,
    )

    completed_count += len(records_by_video)
    logger.info(f"Pipeline complete: {completed_count}/{len(video_paths)} videos")


if __name__ == "__main__":
    main()
