"""SigLIP2 text and image encoder shared by search, TRAKE and the indexing script."""

from collections.abc import Sequence

import numpy as np
from loguru import logger
from PIL import Image

from backend.app.core.config import settings
from backend.app.services.lazy_model import LazyModel

# Text contract the SigLIP checkpoints were trained with.
TEXT_TEMPLATE = "This is a photo of {}."
TEXT_MAX_LENGTH = 64


class SigLIPEmbedder(LazyModel):
    name = "siglip2"

    def __init__(self, model_name: str, batch_size: int):
        super().__init__()
        self.model_name = model_name
        self.batch_size = batch_size
        # The processor stays in memory after the model is unloaded; it is small and CPU only.
        self.processor = None
        self._model = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            dtype = torch.float32
        else:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        logger.info(f"Loading {self.model_name} on {self.device} ({dtype})")
        if self.processor is None:
            self.processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name, dtype=dtype).eval().to(self.device)

    def _unload(self) -> None:
        self._model = None

    def preprocess_images(self, images: Sequence[Image.Image]):
        """CPU-side preprocessing; safe to run in data loader workers."""
        return self.processor(images=list(images), return_tensors="pt")["pixel_values"]

    def encode_pixels(self, pixel_values) -> np.ndarray:
        import torch

        with self.using(), torch.inference_mode():
            output = self._model.get_image_features(
                pixel_values=pixel_values.to(self.device, self._model.dtype)
            )
            return _normalized(output)

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        self.load()
        return self._in_batches(images, lambda batch: self.encode_pixels(self.preprocess_images(batch)))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.load()

        def encode(batch):
            import torch

            inputs = self.processor(
                text=[TEXT_TEMPLATE.format(text.strip()) for text in batch],
                padding="max_length",
                truncation=True,
                max_length=TEXT_MAX_LENGTH,
                return_tensors="pt",
            )
            with self.using(), torch.inference_mode():
                return _normalized(self._model.get_text_features(**inputs.to(self.device)))

        return self._in_batches(texts, encode)

    def _in_batches(self, items: Sequence, encode) -> np.ndarray:
        return np.concatenate(
            [encode(items[i : i + self.batch_size]) for i in range(0, len(items), self.batch_size)]
        )


def _normalized(output) -> np.ndarray:
    """L2-normalized features; handles both tensor (v4) and pooled-output (v5) returns."""
    features = getattr(output, "pooler_output", output).float()
    return (features / features.norm(dim=-1, keepdim=True)).cpu().numpy()


embedder = SigLIPEmbedder(settings.SIGLIP_MODEL, settings.EMBEDDING_BATCH_SIZE)
