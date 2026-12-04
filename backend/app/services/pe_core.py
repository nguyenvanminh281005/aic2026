"""Perception Encoder (PE-Core L/14-336), the second model fused with SigLIP2.

SigLIP2 alone is weaker on long, compositional descriptions; on data_aic/benchmarks
PE-Core alone is about as good, and the two disagree often enough that fusing them
lifts nDCG@10 from 0.66 to 0.75 (see services/fusion.py). It only reads English,
so Vietnamese prompts reach it translated.
"""

from collections.abc import Sequence

import numpy as np
from loguru import logger
from PIL import Image

from backend.app.core.config import settings
from backend.app.services.lazy_model import LazyModel


class PECoreEmbedder(LazyModel):
    name = "pe_core"

    def __init__(self, model_name: str, batch_size: int):
        super().__init__()
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        # Unloading parks the model in host RAM (~0.6 GB): open_clip rebuilds it in ~3 s, moving it back takes ~0.2 s.
        self._parked = None
        self._transform = None
        self._tokenizer = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self) -> None:
        import open_clip
        import torch

        if self._parked is not None:
            self._model, self._parked = self._parked.to(self.device), None
            return
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        logger.info(f"Loading {self.model_name} on {self.device} ({self.dtype})")
        model, _, transform = open_clip.create_model_and_transforms(self.model_name)
        self._model = model.eval().to(self.device, self.dtype)
        if self._transform is None:
            self._transform = transform
            self._tokenizer = open_clip.get_tokenizer(self.model_name)

    def _unload(self) -> None:
        self._parked, self._model = self._model.to("cpu"), None

    def _ensure_preprocessing(self) -> None:
        # Transform and tokenizer outlive the model, so preprocessing never needs the GPU.
        if self._transform is None:
            self.load()

    def preprocess_images(self, images: Sequence[Image.Image]):
        import torch

        self._ensure_preprocessing()
        return torch.stack([self._transform(image) for image in images])

    def encode_pixels(self, pixel_values) -> np.ndarray:
        import torch

        with self.using(), torch.inference_mode():
            return _normalized(self._model.encode_image(pixel_values.to(self.device, self.dtype)))

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        return self._in_batches(images, lambda batch: self.encode_pixels(self.preprocess_images(batch)))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        self._ensure_preprocessing()

        def encode(batch):
            tokens = self._tokenizer([text.strip() for text in batch])
            with self.using(), torch.inference_mode():
                return _normalized(self._model.encode_text(tokens.to(self.device)))

        return self._in_batches(texts, encode)

    def _in_batches(self, items: Sequence, encode) -> np.ndarray:
        return np.concatenate(
            [encode(items[i : i + self.batch_size]) for i in range(0, len(items), self.batch_size)]
        )


def _normalized(features) -> np.ndarray:
    features = features.float()
    return (features / features.norm(dim=-1, keepdim=True)).cpu().numpy()


pe_embedder = PECoreEmbedder(settings.PE_MODEL, settings.EMBEDDING_BATCH_SIZE)
