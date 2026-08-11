"""PP-OCRv6 text detection followed by fine-tuned Qwen3.5 recognition."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")

import cv2
import numpy as np
from loguru import logger
from PIL import Image, ImageOps

from backend.app.services.ai.base import BaseAIModel


class PaddleQwenOCRService(BaseAIModel):
    """Detect text on CPU and recognize each crop with a Qwen3.5 LoRA."""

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
        detector_device: str = "cpu",
        detector_limit_side_len: int = 1920,
        detector_pixel_threshold: float = 0.25,
        detector_box_threshold: float = 0.45,
        detector_unclip_ratio: float = 1.7,
        crop_padding_ratio: float = 0.10,
        min_crop_height: int = 48,
        image_max_side: int | None = 1280,
        max_new_tokens: int = 128,
        prompt_mode: str = "handwriting",
        prompt_override: str | None = None,
        cpu_max_memory_gib: int = 24,
    ):
        super().__init__()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.detector_model = detector_model
        self.detector_device = detector_device
        self.detector_limit_side_len = detector_limit_side_len
        self.detector_pixel_threshold = detector_pixel_threshold
        self.detector_box_threshold = detector_box_threshold
        self.detector_unclip_ratio = detector_unclip_ratio
        self.crop_padding_ratio = crop_padding_ratio
        self.min_crop_height = min_crop_height
        self.image_max_side = image_max_side
        self.max_new_tokens = max_new_tokens
        self.cpu_max_memory_gib = cpu_max_memory_gib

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

        import paddle
        import torch
        from paddleocr import TextDetection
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

        paddle.set_device("cpu")
        logger.info(
            f"Loading OCR detector {self.detector_model} on {self.detector_device}"
        )
        self.detector = TextDetection(
            model_name=self.detector_model,
            device=self.detector_device,
            limit_side_len=self.detector_limit_side_len,
            limit_type="max",
            thresh=self.detector_pixel_threshold,
            box_thresh=self.detector_box_threshold,
            unclip_ratio=self.detector_unclip_ratio,
        )

        dtype = self._compute_dtype(torch)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

        try:
            self.processor = AutoProcessor.from_pretrained(
                str(self.adapter_dir),
                trust_remote_code=True,
            )
        except Exception as exc:
            logger.warning(
                f"Could not load processor from adapter ({exc!r}); "
                f"using {self.base_model_name}"
            )
            self.processor = AutoProcessor.from_pretrained(
                self.base_model_name,
                trust_remote_code=True,
            )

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
            f"Qwen OCR loaded from {self.adapter_dir} on {self.model_device}"
        )

    def unload_model(self):
        self._model = None
        self.base_model = None
        self.processor = None
        self.detector = None
        self.model_device = None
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

    def _detect(self, image_bgr: np.ndarray) -> list[dict]:
        detections = []
        for output in self.detector.predict(input=image_bgr, batch_size=1):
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

    def _recognize(self, crop_bgr: np.ndarray) -> str:
        import torch

        image = self._prepare_model_image(crop_bgr)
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
        inputs = self.processor(
            images=[image],
            text=[prompt_text],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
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
        return self.processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    def extract_regions(self, image: Image.Image | np.ndarray) -> list[dict]:
        self.check_loaded()
        if isinstance(image, Image.Image):
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            image_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif isinstance(image, np.ndarray):
            image_bgr = image
        else:
            raise ValueError("image must be a PIL Image or numpy array")

        results = []
        for index, detection in enumerate(self._detect(image_bgr), start=1):
            crop = self._perspective_crop(image_bgr, detection["polygon"])
            try:
                text = self._recognize(crop)
            except Exception as exc:
                logger.exception(f"Qwen OCR failed for region {index}: {exc}")
                continue
            if not text:
                continue
            results.append(
                {
                    "region_index": index,
                    "text": text,
                    "detection_score": float(detection["score"]),
                    "box": detection["polygon"].round().astype(int).tolist(),
                    "recognition_confidence": None,
                }
            )
        return results

    def extract_text(self, image: Image.Image | np.ndarray) -> list[tuple[str, float]]:
        """Compatibility API: confidence values are detector scores."""
        return [
            (region["text"], region["detection_score"])
            for region in self.extract_regions(image)
        ]

    def predict(self, input_data):
        return self.extract_text(input_data)
