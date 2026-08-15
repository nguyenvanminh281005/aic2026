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
    parser.add_argument("--hf_cache_dir", default="~/.cache/huggingface")
    parser.add_argument("--cuda_visible_devices", default=None)
    args, _ = parser.parse_known_args()

    cache_dir = Path(args.hf_cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["TRANSFORMERS_CACHE"] = str(cache_dir)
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


def run_siglip_stage(
    video_paths: list[Path],
    args,
    parquet_dir: Path,
) -> list[Path]:
    """
    Extract keyframes + SigLIP embeddings one video at a time.

    Each video's records are written to a parquet file immediately after
    processing, so RAM never holds more than one video's metadata at once.

    Returns:
        List of parquet files written (one per video with keyframes).
    """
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
    parquet_dir.mkdir(parents=True, exist_ok=True)
    written_parquets: list[Path] = []

    service.load_model()
    try:
        for video_path in tqdm(video_paths, desc="SigLIP keyframes"):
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

            if not valid_metadata:
                logger.warning(f"No valid keyframes for {video_path.name}, skipping")
                continue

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

            records = [
                {
                    "video_source": video_path.name,
                    "shot_id": keyframe["shot_id"],
                    "frame_idx": int(keyframe["best_frame"]),
                    "start_time": float(keyframe["start_time"]),
                    "end_time": float(keyframe["end_time"]),
                    "visual_embedding": json.dumps(vector.tolist()),
                    "qwen_embedding": "[]",          # filled in Stage 2
                    "ocr_text": "",
                    "ocr_confidence": "[]",
                    "asr_text": "",
                    "detected_objects": "[]",
                    "keyframe_path": str(keyframe_path),
                }
                for keyframe, keyframe_path, vector in zip(
                    valid_metadata, keyframe_paths, vectors
                )
            ]

            # Save immediately — RAM is freed after this loop iteration
            parquet_path = parquet_dir / f"{video_path.stem}.parquet"
            pd.DataFrame(records, columns=PARQUET_COLUMNS).to_parquet(
                parquet_path, index=False, engine="pyarrow"
            )
            written_parquets.append(parquet_path)
            logger.info(
                f"[SigLIP] {len(records)} records -> {parquet_path}"
            )
    finally:
        service.unload_model()

    return written_parquets


def run_qwen_embedding_stage(
    parquet_paths: list[Path],
    args,
) -> None:
    """
    Read each parquet written by Stage 1, embed keyframes with Qwen3-VL,
    fill the `qwen_embedding` column, and write the parquet back in place.

    RAM usage: one video's DataFrame at a time.
    """
    from backend.app.services.ai.qwen_embedding import QwenEmbeddingService

    service = QwenEmbeddingService(
        model_name=args.qwen_embedding_model,
        device=args.embedding_device,
        image_max_side=args.qwen_image_max_side,
        batch_size=args.qwen_batch_size,
    )
    service.load_model()
    try:
        for parquet_path in tqdm(parquet_paths, desc="Qwen embeddings"):
            frame = pd.read_parquet(parquet_path, engine="pyarrow")
            if frame.empty:
                logger.warning(f"Empty parquet, skipping: {parquet_path}")
                continue

            keyframe_paths = [Path(p) for p in frame["keyframe_path"]]
            vectors = _embed_paths(service, keyframe_paths, args.qwen_batch_size)
            if len(vectors) != len(frame):
                raise RuntimeError(
                    f"Qwen returned {len(vectors)} vectors for {len(frame)} "
                    f"rows in {parquet_path.name}"
                )

            frame["qwen_embedding"] = [
                json.dumps(v.tolist()) for v in vectors
            ]
            # Overwrite in place with the filled column
            frame.to_parquet(parquet_path, index=False, engine="pyarrow")
            logger.info(f"[Qwen] {len(frame)} rows updated -> {parquet_path}")
    finally:
        service.unload_model()


def run_ocr_stage(records_by_video: dict[Path, list[dict]], args) -> None:
    """Run PP-OCRv6 detection and fine-tuned Qwen recognition per keyframe."""
    from backend.app.services.ai.paddle_qwen_ocr import PaddleQwenOCRService

    service = PaddleQwenOCRService(
        model_dir=args.ocr_model_dir,
        detector_model=args.ocr_detector_model,
        detector_device="cpu",
        detector_limit_side_len=args.ocr_detector_limit_side_len,
        detector_pixel_threshold=args.ocr_detector_pixel_threshold,
        detector_box_threshold=args.ocr_detector_box_threshold,
        detector_unclip_ratio=args.ocr_detector_unclip_ratio,
        crop_padding_ratio=args.ocr_crop_padding_ratio,
        min_crop_height=args.ocr_min_crop_height,
        image_max_side=args.ocr_image_max_side,
        max_new_tokens=args.ocr_max_new_tokens,
        prompt_mode=args.ocr_prompt_mode,
        prompt_override=args.ocr_prompt_override,
        cpu_max_memory_gib=args.ocr_cpu_max_memory_gib,
    )
    service.load_model()
    try:
        for video_path, records in tqdm(records_by_video.items(), desc="Qwen OCR"):
            for record in tqdm(
                records,
                desc=video_path.name,
                leave=False,
            ):
                with Image.open(record["keyframe_path"]) as image:
                    regions = service.extract_regions(image.convert("RGB"))
                record["ocr_text"] = "\n".join(
                    region["text"] for region in regions
                )
                # Qwen is generative and has no calibrated recognition score.
                # Keep Paddle detection confidence for each recognized region.
                record["ocr_confidence"] = json.dumps(
                    [region["detection_score"] for region in regions]
                )
    finally:
        service.unload_model()


def _resolve_parquet_dir(args) -> Path:
    return Path(
        args.parquet_dir if args.parquet_dir else args.output_dir
    ).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SigLIP keyframe extraction, SigLIP + Qwen embeddings, and "
            "PP-OCRv6 + fine-tuned Qwen OCR"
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
        "--extractor",
        default="siglip2",
        choices=("siglip2",),
        help="Keyframe extractor (currently fixed to SigLIP2)",
    )

    parser.add_argument("--hf_cache_dir", default="~/.cache/huggingface")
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
        required=False,
        default=None,
        help=(
            "Exact LoRA adapter directory or a trained-model parent containing "
            "lora_adapter/adapter_config.json"
        ),
    )
    parser.add_argument(
        "--ocr_detector_model",
        default="PP-OCRv6_medium_det",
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
    if args.sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not 0 <= args.diversity_threshold <= 1:
        raise ValueError("diversity_threshold must be in [0, 1]")
    if not 0 <= args.ocr_detector_box_threshold <= 1:
        raise ValueError("ocr_detector_box_threshold must be in [0, 1]")
    # if not Path(args.ocr_model_dir).expanduser().exists():
    #     raise FileNotFoundError(f"OCR model directory not found: {args.ocr_model_dir}")


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    logger.info(f"HF_HOME={os.environ['HF_HOME']}")
    logger.info(
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unchanged>')}"
    )

    parquet_dir = _resolve_parquet_dir(args)

    video_paths = resolve_video_files(args)
    if not video_paths:
        logger.warning("No .mp4 or .avi videos found")
        return

    # Stage 1 — SigLIP: extract keyframes + visual embeddings, save 1 parquet per video.
    # RAM holds only the current video's records at a time.
    written_parquets = run_siglip_stage(video_paths, args, parquet_dir)
    if not written_parquets:
        logger.warning("No keyframes were extracted; stopping")
        return

    # Stage 2 — Qwen: load model once, read each parquet from disk,
    # fill qwen_embedding column, write back. No cross-video RAM accumulation.
    run_qwen_embedding_stage(written_parquets, args)
    # run_ocr_stage(written_parquets, args)  # OCR/ASR/object disabled; fields default to ""


if __name__ == "__main__":
    main()
