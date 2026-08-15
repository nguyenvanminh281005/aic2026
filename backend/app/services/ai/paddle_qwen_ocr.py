"""Fine-tuned Qwen3.5 OCR with optional PP-OCRv6 text detection."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
from loguru import logger
from PIL import Image, ImageOps

from backend.app.services.ai.base import BaseAIModel


class PaddleQwenOCRService(BaseAIModel):
    """Run full-frame Qwen OCR or Paddle detection followed by Qwen OCR."""

    PROMPT_MARKDOWN = (
        "Extract all text from this document. Preserve the layout and use Markdown "
        "for tables, lists, and headings. Response only the result, no explain."
    )
    PROMPT_HANDWRITING = (
        "Extract all text from this document. Preserve the original layout and "
        "reading order. Do not add any formatting. Respond with the result only, "
        "no explanation."
    )

    def __init__(
        self,
        model_dir: str,
        detector_model: str = "PP-OCRv6_medium_det",
        detector_model_dir: str | None = None,
        detector_device: str = "cpu",
        detector_batch_size: int = 1,
        detector_enable_mkldnn: bool = True,
        detector_cpu_threads: int = 10,
        detector_limit_side_len: int = 1920,
        detector_pixel_threshold: float = 0.25,
        detector_box_threshold: float = 0.45,
        detector_unclip_ratio: float = 1.7,
        crop_padding_ratio: float = 0.10,
        min_crop_height: int = 48,
        image_max_side: int | None = 1280,
        max_new_tokens: int = 128,
        recognition_batch_size: int = 1,
        overlay_cache_enabled: bool = True,
        overlay_hash_distance: int = 2,
        overlay_min_iou: float = 0.90,
        prompt_mode: str = "handwriting",
        prompt_override: str | None = None,
        cpu_max_memory_gib: int = 24,
        use_detector: bool = True,
    ):
        super().__init__()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.detector_model = detector_model
        self.detector_model_dir = (
            Path(detector_model_dir).expanduser().resolve()
            if detector_model_dir
            else None
        )
        self.detector_device = detector_device
        if detector_batch_size < 1:
            raise ValueError("detector_batch_size must be positive")
        if detector_cpu_threads < 1:
            raise ValueError("detector_cpu_threads must be positive")
        self.detector_batch_size = detector_batch_size
        self.detector_enable_mkldnn = detector_enable_mkldnn
        self.detector_cpu_threads = detector_cpu_threads
        self.detector_limit_side_len = detector_limit_side_len
        self.detector_pixel_threshold = detector_pixel_threshold
        self.detector_box_threshold = detector_box_threshold
        self.detector_unclip_ratio = detector_unclip_ratio
        self.crop_padding_ratio = crop_padding_ratio
        self.min_crop_height = min_crop_height
        self.image_max_side = image_max_side
        self.max_new_tokens = max_new_tokens
        if recognition_batch_size < 1:
            raise ValueError("recognition_batch_size must be positive")
        self.recognition_batch_size = recognition_batch_size
        if overlay_hash_distance < 0:
            raise ValueError("overlay_hash_distance must be non-negative")
        if not 0 <= overlay_min_iou <= 1:
            raise ValueError("overlay_min_iou must be in [0, 1]")
        self.overlay_cache_enabled = overlay_cache_enabled
        self.overlay_hash_distance = overlay_hash_distance
        self.overlay_min_iou = overlay_min_iou
        self.cpu_max_memory_gib = cpu_max_memory_gib
        self.use_detector = use_detector

        if prompt_mode not in {"markdown", "handwriting"}:
            raise ValueError("prompt_mode must be 'markdown' or 'handwriting'")
        self.prompt = prompt_override or (
            self.PROMPT_HANDWRITING
            if prompt_mode == "handwriting"
            else self.PROMPT_MARKDOWN
        )

        self.adapter_dir: Path | None = None
        self.base_model_name: str | None = None
        self.detector = None
        self.processor = None
        self.base_model = None
        self.model_device = None
        self.reset_overlay_cache()

    def _resolve_adapter_dir(self) -> Path:
        direct = self.model_dir / "adapter_config.json"
        if direct.is_file():
            return self.model_dir

        preferred = self.model_dir / "lora_adapter" / "adapter_config.json"
        if preferred.is_file():
            return preferred.parent

        matches = sorted(self.model_dir.rglob("adapter_config.json"))
        if not matches:
            raise FileNotFoundError(
                f"No adapter_config.json found under OCR model directory: "
                f"{self.model_dir}"
            )
        if len(matches) > 1:
            choices = "\n".join(f"  - {path.parent}" for path in matches)
            raise RuntimeError(
                "Multiple LoRA adapters found. Pass the exact adapter directory "
                f"with --ocr_model_dir:\n{choices}"
            )
        return matches[0].parent

    @staticmethod
    def _compute_dtype(torch):
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16

    def load_model(self):
        if self.is_loaded:
            return
        if not self.model_dir.exists():
            raise FileNotFoundError(f"OCR model directory not found: {self.model_dir}")
        if (
            self.use_detector
            and self.detector_model_dir
            and not self.detector_model_dir.is_dir()
        ):
            raise FileNotFoundError(
                f"OCR detector directory not found: {self.detector_model_dir}"
            )

        import torch
        from peft import PeftModel
        from transformers import (
            AutoModelForMultimodalLM,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen OCR requires at least one CUDA GPU")

        self.adapter_dir = self._resolve_adapter_dir()
        adapter_config_path = self.adapter_dir / "adapter_config.json"
        adapter_weights_path = self.adapter_dir / "adapter_model.safetensors"
        if not adapter_weights_path.is_file():
            raise FileNotFoundError(
                f"Missing LoRA weights: {adapter_weights_path}"
            )

        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        self.base_model_name = adapter_config.get("base_model_name_or_path")
        if not self.base_model_name:
            raise ValueError(
                f"base_model_name_or_path is missing from {adapter_config_path}"
            )

        if self.use_detector:
            import paddle

            paddle.set_device(self.detector_device)
            logger.info(
                f"Loading OCR detector {self.detector_model} on "
                f"{self.detector_device} from "
                f"{self.detector_model_dir or 'official model cache'}; "
                f"batch={self.detector_batch_size}, "
                f"MKL-DNN={self.detector_enable_mkldnn}, "
                f"CPU threads={self.detector_cpu_threads}"
            )
            try:
                self.detector = self._create_detector()
            except Exception as exc:
                if not self._can_retry_without_mkldnn(exc):
                    raise
                logger.warning(
                    f"MKL-DNN detector initialization failed ({exc!r}); "
                    "retrying without MKL-DNN"
                )
                self.detector_enable_mkldnn = False
                self.detector = self._create_detector()
        else:
            logger.info("Full-frame Qwen OCR enabled; skipping text detection")

        dtype = self._compute_dtype(torch)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

        def load_processor(source):
            # Qwen3.5's AutoProcessor also constructs a video processor. Passing
            # the image-only `backend` option through AutoProcessor makes recent
            # Transformers versions try to set a read-only video attribute.
            return AutoProcessor.from_pretrained(
                source,
                trust_remote_code=True,
            )

        try:
            self.processor = load_processor(str(self.adapter_dir))
        except Exception as exc:
            logger.warning(
                f"Could not load processor from adapter ({exc!r}); "
                f"using {self.base_model_name}"
            )
            self.processor = load_processor(self.base_model_name)
        self.processor.tokenizer.padding_side = "left"

        max_memory = {
            index: f"{max(1, int(torch.cuda.get_device_properties(index).total_memory / 1024**3) - 2)}GiB"
            for index in range(torch.cuda.device_count())
        }
        max_memory["cpu"] = f"{self.cpu_max_memory_gib}GiB"
        logger.info(
            f"Loading Qwen OCR base {self.base_model_name}; max_memory={max_memory}"
        )
        self.base_model = AutoModelForMultimodalLM.from_pretrained(
            self.base_model_name,
            quantization_config=quantization_config,
            dtype=dtype,
            device_map="auto",
            max_memory=max_memory,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        self._model = PeftModel.from_pretrained(
            self.base_model,
            str(self.adapter_dir),
            is_trainable=False,
        )
        self._model.eval()
        self.model_device = next(self._model.parameters()).device
        logger.info(
            f"Qwen OCR loaded from {self.adapter_dir} on {self.model_device}; "
            f"recognition batch size: {self.recognition_batch_size}"
        )

    def unload_model(self):
        self._model = None
        self.base_model = None
        self.processor = None
        self.detector = None
        self.model_device = None
        self.reset_overlay_cache()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @staticmethod
    def _result_to_dict(result: Any) -> dict:
        data = getattr(result, "json", result)
        if callable(data):
            data = data()
        if not isinstance(data, dict):
            raise TypeError(f"Unexpected Paddle result type: {type(data)}")
        return data.get("res", data)

    def _create_detector(self):
        from paddleocr import TextDetection

        return TextDetection(
            model_name=self.detector_model,
            model_dir=(
                str(self.detector_model_dir)
                if self.detector_model_dir
                else None
            ),
            device=self.detector_device,
            enable_mkldnn=self.detector_enable_mkldnn,
            cpu_threads=self.detector_cpu_threads,
            limit_side_len=self.detector_limit_side_len,
            limit_type="max",
            thresh=self.detector_pixel_threshold,
            box_thresh=self.detector_box_threshold,
            unclip_ratio=self.detector_unclip_ratio,
        )

    def _can_retry_without_mkldnn(self, exc: Exception) -> bool:
        if not self.detector_enable_mkldnn or not self.detector_device.startswith("cpu"):
            return False
        message = str(exc).lower()
        return any(
            marker in message
            for marker in ("mkldnn", "one-dnn", "onednn", "notimplemented")
        )

    def _parse_detections(self, output: Any) -> list[dict]:
        detections = []
        data = self._result_to_dict(output)
        for polygon, score in zip(
            data.get("dt_polys", []),
            data.get("dt_scores", []),
        ):
            score = float(score)
            if score < self.detector_box_threshold:
                continue
            points = np.asarray(polygon, dtype=np.float32)
            if points.ndim != 2 or points.shape[1] != 2:
                continue
            if len(points) != 4:
                points = cv2.boxPoints(cv2.minAreaRect(points)).astype(
                    np.float32
                )
            detections.append({"polygon": points, "score": score})

        detections.sort(
            key=lambda item: (
                float(item["polygon"][:, 1].min()),
                float(item["polygon"][:, 0].min()),
            )
        )
        return detections

    def _detect_batch(self, images_bgr: list[np.ndarray]) -> list[list[dict]]:
        if not images_bgr:
            return []
        outputs = list(
            self.detector.predict(
                input=images_bgr,
                batch_size=min(self.detector_batch_size, len(images_bgr)),
            )
        )
        if len(outputs) != len(images_bgr):
            raise RuntimeError(
                f"PP-OCR returned {len(outputs)} detection results for "
                f"{len(images_bgr)} images"
            )
        return [self._parse_detections(output) for output in outputs]

    def _detect_batch_resilient(
        self,
        images_bgr: list[np.ndarray],
    ) -> list[list[dict]]:
        try:
            return self._detect_batch(images_bgr)
        except Exception as exc:
            if self._can_retry_without_mkldnn(exc):
                logger.warning(
                    f"MKL-DNN detection failed ({exc!r}); "
                    "rebuilding the detector without MKL-DNN"
                )
                self.detector_enable_mkldnn = False
                self.detector = self._create_detector()
                return self._detect_batch_resilient(images_bgr)
            if len(images_bgr) == 1:
                raise
            midpoint = len(images_bgr) // 2
            logger.warning(
                f"PP-OCR detection batch of {len(images_bgr)} failed ({exc!r}); "
                "retrying as smaller batches"
            )
            return self._detect_batch_resilient(
                images_bgr[:midpoint]
            ) + self._detect_batch_resilient(images_bgr[midpoint:])

    def _detect(self, image_bgr: np.ndarray) -> list[dict]:
        return self._detect_batch_resilient([image_bgr])[0]

    @staticmethod
    def _order_points(points: np.ndarray) -> np.ndarray:
        ordered = np.zeros((4, 2), dtype=np.float32)
        point_sum = points.sum(axis=1)
        point_diff = np.diff(points, axis=1).reshape(-1)
        ordered[0] = points[np.argmin(point_sum)]
        ordered[1] = points[np.argmin(point_diff)]
        ordered[2] = points[np.argmax(point_sum)]
        ordered[3] = points[np.argmax(point_diff)]
        return ordered

    def _perspective_crop(
        self,
        image_bgr: np.ndarray,
        polygon: np.ndarray,
    ) -> np.ndarray:
        points = np.asarray(polygon, dtype=np.float32)
        center = points.mean(axis=0, keepdims=True)
        points = center + (points - center) * (1.0 + self.crop_padding_ratio)

        height, width = image_bgr.shape[:2]
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        points = self._order_points(points)

        crop_width = max(
            2,
            int(
                round(
                    max(
                        np.linalg.norm(points[1] - points[0]),
                        np.linalg.norm(points[2] - points[3]),
                    )
                )
            ),
        )
        crop_height = max(
            2,
            int(
                round(
                    max(
                        np.linalg.norm(points[3] - points[0]),
                        np.linalg.norm(points[2] - points[1]),
                    )
                )
            ),
        )
        destination = np.array(
            [
                [0, 0],
                [crop_width - 1, 0],
                [crop_width - 1, crop_height - 1],
                [0, crop_height - 1],
            ],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(points, destination)
        crop = cv2.warpPerspective(
            image_bgr,
            matrix,
            (crop_width, crop_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if crop.shape[0] > crop.shape[1] * 1.5:
            crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        if crop.shape[0] < self.min_crop_height:
            scale = self.min_crop_height / max(1, crop.shape[0])
            crop = cv2.resize(
                crop,
                (
                    max(2, int(round(crop.shape[1] * scale))),
                    self.min_crop_height,
                ),
                interpolation=cv2.INTER_CUBIC,
            )
        return crop

    def _prepare_model_image(self, crop_bgr: np.ndarray) -> Image.Image:
        image = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        image = ImageOps.exif_transpose(image).convert("RGB")
        if self.image_max_side and max(image.size) > self.image_max_side:
            image.thumbnail(
                (self.image_max_side, self.image_max_side),
                Image.Resampling.LANCZOS,
            )
        return image

    def _recognize_batch(self, crops_bgr: list[np.ndarray]) -> list[str]:
        if not crops_bgr:
            return []

        import torch

        images = [self._prepare_model_image(crop) for crop in crops_bgr]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt},
                    {"type": "image"},
                ],
            }
        ]
        prompt_text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        processor_kwargs = {
            "images": images,
            "text": [prompt_text] * len(images),
            "add_special_tokens": False,
            "padding": True,
            "return_tensors": "pt",
        }
        try:
            inputs = self.processor(
                **processor_kwargs,
                device=self.model_device,
            )
        except (TypeError, ValueError):
            inputs = self.processor(**processor_kwargs)
        inputs = {
            key: value.to(self.model_device) if torch.is_tensor(value) else value
            for key, value in inputs.items()
        }
        input_tokens = int(inputs["input_ids"].shape[-1])
        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.processor.tokenizer.eos_token_id

        with torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_token_id,
            )
        generated_tokens = generated[:, input_tokens:]
        texts = [
            text.strip()
            for text in self.processor.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        ]
        if len(texts) != len(crops_bgr):
            raise RuntimeError(
                f"Qwen OCR returned {len(texts)} texts for "
                f"{len(crops_bgr)} crops"
            )
        return texts

    def _recognize_batch_resilient(
        self,
        crops_bgr: list[np.ndarray],
    ) -> list[str]:
        """Split failed batches so one large crop cannot stop a video."""
        try:
            return self._recognize_batch(crops_bgr)
        except Exception as exc:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

            if len(crops_bgr) == 1:
                logger.exception(f"Qwen OCR failed for one region: {exc}")
                return [""]

            midpoint = len(crops_bgr) // 2
            logger.warning(
                f"Qwen OCR batch of {len(crops_bgr)} failed ({exc!r}); "
                "retrying as smaller batches"
            )
            return self._recognize_batch_resilient(
                crops_bgr[:midpoint]
            ) + self._recognize_batch_resilient(crops_bgr[midpoint:])

    def _recognize(self, crop_bgr: np.ndarray) -> str:
        return self._recognize_batch_resilient([crop_bgr])[0]

    @staticmethod
    def _to_bgr(image: Image.Image | np.ndarray) -> np.ndarray:
        if isinstance(image, Image.Image):
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if isinstance(image, np.ndarray):
            return image
        raise ValueError("image must be a PIL Image or numpy array")

    def reset_overlay_cache(self) -> None:
        self._overlay_cache: dict[tuple[int, int], list[dict]] = {}
        self._overlay_cache_hits = 0
        self._overlay_cache_misses = 0
        self._detected_region_count = 0
        self._detection_seconds = 0.0
        self._recognition_seconds = 0.0
        self._full_frame_count = 0

    def overlay_cache_stats(self) -> dict[str, int | float]:
        return {
            "hits": self._overlay_cache_hits,
            "misses": self._overlay_cache_misses,
            "entries": sum(len(entries) for entries in self._overlay_cache.values()),
            "regions": self._detected_region_count,
            "full_frames": self._full_frame_count,
            "detection_seconds": self._detection_seconds,
            "recognition_seconds": self._recognition_seconds,
        }

    @staticmethod
    def _normalized_box(
        polygon: np.ndarray,
        image_shape: tuple[int, ...],
    ) -> tuple[float, float, float, float]:
        height, width = image_shape[:2]
        points = np.asarray(polygon, dtype=np.float32)
        return (
            float(points[:, 0].min()) / max(1, width),
            float(points[:, 1].min()) / max(1, height),
            float(points[:, 0].max()) / max(1, width),
            float(points[:, 1].max()) / max(1, height),
        )

    @staticmethod
    def _box_iou(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        left = max(first[0], second[0])
        top = max(first[1], second[1])
        right = min(first[2], second[2])
        bottom = min(first[3], second[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        first_area = max(0.0, first[2] - first[0]) * max(
            0.0,
            first[3] - first[1],
        )
        second_area = max(0.0, second[2] - second[0]) * max(
            0.0,
            second[3] - second[1],
        )
        union = first_area + second_area - intersection
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _overlay_fingerprint(crop_bgr: np.ndarray) -> int:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        coefficients = cv2.dct(resized.astype(np.float32))[:8, :8]
        median = float(np.median(coefficients.reshape(-1)[1:]))
        bits = coefficients > median
        fingerprint = 0
        for index, enabled in enumerate(bits.reshape(-1)):
            if enabled:
                fingerprint |= 1 << index
        return fingerprint

    @staticmethod
    def _overlay_bucket(
        normalized_box: tuple[float, float, float, float],
    ) -> tuple[int, int]:
        center_x = (normalized_box[0] + normalized_box[2]) / 2
        center_y = (normalized_box[1] + normalized_box[3]) / 2
        return int(center_x * 20), int(center_y * 20)

    def _find_overlay_match(
        self,
        cache: dict[tuple[int, int], list[dict]],
        fingerprint: int,
        normalized_box: tuple[float, float, float, float],
    ) -> dict | None:
        bucket_x, bucket_y = self._overlay_bucket(normalized_box)
        for offset_x in (-1, 0, 1):
            for offset_y in (-1, 0, 1):
                for entry in cache.get(
                    (bucket_x + offset_x, bucket_y + offset_y),
                    [],
                ):
                    if (
                        (fingerprint ^ entry["fingerprint"]).bit_count()
                        <= self.overlay_hash_distance
                        and self._box_iou(normalized_box, entry["box"])
                        >= self.overlay_min_iou
                    ):
                        return entry
        return None

    def _add_overlay_entry(
        self,
        cache: dict[tuple[int, int], list[dict]],
        entry: dict,
    ) -> None:
        cache.setdefault(self._overlay_bucket(entry["box"]), []).append(entry)

    def extract_regions_batch(
        self,
        images: list[Image.Image | np.ndarray],
    ) -> list[list[dict]]:
        """Detect each image, then recognize all crops in bounded batches."""
        self.check_loaded()
        results: list[list[dict]] = [[] for _ in images]
        pending: list[dict] = []
        images_bgr = [self._to_bgr(image) for image in images]
        detection_started = time.perf_counter()
        detections_batch = self._detect_batch_resilient(images_bgr)
        self._detection_seconds += time.perf_counter() - detection_started

        for image_index, (image_bgr, detections) in enumerate(
            zip(images_bgr, detections_batch)
        ):
            for region_index, detection in enumerate(
                detections,
                start=1,
            ):
                crop = self._perspective_crop(
                    image_bgr,
                    detection["polygon"],
                )
                region = {
                    "region_index": region_index,
                    "detection_score": float(detection["score"]),
                    "box": detection["polygon"].round().astype(int).tolist(),
                    "recognition_confidence": None,
                }
                pending.append(
                    {
                        "image_index": image_index,
                        "region": region,
                        "crop": crop,
                        "fingerprint": self._overlay_fingerprint(crop),
                        "box": self._normalized_box(
                            detection["polygon"],
                            image_bgr.shape,
                        ),
                    }
                )
        self._detected_region_count += len(pending)

        recognized_texts: list[str | None] = [None] * len(pending)
        groups = []
        pending_cache: dict[tuple[int, int], list[dict]] = {}
        for pending_index, item in enumerate(pending):
            cached = None
            if self.overlay_cache_enabled:
                cached = self._find_overlay_match(
                    self._overlay_cache,
                    item["fingerprint"],
                    item["box"],
                )
            if cached is not None:
                recognized_texts[pending_index] = cached["text"]
                self._overlay_cache_hits += 1
                continue

            duplicate = None
            if self.overlay_cache_enabled:
                duplicate = self._find_overlay_match(
                    pending_cache,
                    item["fingerprint"],
                    item["box"],
                )
            if duplicate is not None:
                duplicate["pending_indices"].append(pending_index)
                self._overlay_cache_hits += 1
                continue

            group = {
                "fingerprint": item["fingerprint"],
                "box": item["box"],
                "crop": item["crop"],
                "pending_indices": [pending_index],
            }
            groups.append(group)
            if self.overlay_cache_enabled:
                self._add_overlay_entry(pending_cache, group)

        self._overlay_cache_misses += len(groups)
        for start in range(0, len(groups), self.recognition_batch_size):
            chunk = groups[start:start + self.recognition_batch_size]
            recognition_started = time.perf_counter()
            texts = self._recognize_batch_resilient(
                [group["crop"] for group in chunk]
            )
            self._recognition_seconds += time.perf_counter() - recognition_started
            for group, text in zip(chunk, texts):
                for pending_index in group["pending_indices"]:
                    recognized_texts[pending_index] = text
                if text and self.overlay_cache_enabled:
                    self._add_overlay_entry(
                        self._overlay_cache,
                        {
                            "fingerprint": group["fingerprint"],
                            "box": group["box"],
                            "text": text,
                        },
                    )

        for item, text in zip(pending, recognized_texts):
            if not text:
                continue
            item["region"]["text"] = text
            results[item["image_index"]].append(item["region"])

        return results

    def extract_full_frames_batch(
        self,
        images: list[Image.Image | np.ndarray],
    ) -> list[str]:
        """Recognize each complete image without text detection or cropping."""
        self.check_loaded()
        images_bgr = [self._to_bgr(image) for image in images]
        recognition_started = time.perf_counter()
        texts = self._recognize_batch_resilient(images_bgr)
        self._recognition_seconds += time.perf_counter() - recognition_started
        self._full_frame_count += len(images_bgr)
        return texts

    def extract_regions(self, image: Image.Image | np.ndarray) -> list[dict]:
        return self.extract_regions_batch([image])[0]

    def extract_text(self, image: Image.Image | np.ndarray) -> list[tuple[str, float]]:
        """Compatibility API: confidence values are detector scores."""
        return [
            (region["text"], region["detection_score"])
            for region in self.extract_regions(image)
        ]

    def predict(self, input_data):
        return self.extract_text(input_data)
