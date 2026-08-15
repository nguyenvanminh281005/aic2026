"""
qwen_embedding.py

Qwen3-VL-Embedding-2B service (Qwen/Qwen3-VL-Embedding-2B).

Uses sentence-transformers SentenceTransformer to produce dense L2-normalized
embeddings for text, images, and multimodal (text + image) inputs.
Embedding dimension: 2048.

Supported document formats (same as the upstream model):
  • str  — plain-text passage
  • str  — local file path or URL pointing to an image
  • dict — {"text": "…", "image": "path-or-url"}   (multimodal)
  • PIL.Image.Image — raw PIL image (saved to a temp file internally)

Public API (mirrors siglip.py interface so both are drop-in swappable):
  • get_image_embedding(image)              → np.ndarray (2048,)
  • get_image_embeddings_batch(images)      → np.ndarray (N, 2048)
  • get_text_embedding(text)               → np.ndarray (2048,)
  • get_text_embeddings_batch(texts)       → np.ndarray (N, 2048)
  • encode(documents)                      → np.ndarray (N, 2048)  [generic]
  • similarity(emb_a, emb_b)              → np.ndarray (M, N)

Singleton instance:  qwen_embedding_service
"""

from __future__ import annotations

import gc
import logging
from typing import Union

import numpy as np
from loguru import logger
from PIL import Image

from backend.app.services.ai.base import BaseAIModel

logging.getLogger("transformers.configuration_utils").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Type alias — mirrors what SentenceTransformer accepts
# ---------------------------------------------------------------------------
Document = Union[str, dict, Image.Image]


class QwenEmbeddingService(BaseAIModel):
    """
    Wrapper around Qwen3-VL-Embedding-2B (sentence-transformers).

    This is a true bi-encoder: it encodes text, images, and multimodal
    inputs into a shared 2048-dim embedding space, enabling cosine-similarity
    retrieval — exactly like SigLIP but multimodal and with a larger dim.
    """

    DEFAULT_MODEL = "Qwen/Qwen3-VL-Embedding-2B"

    DOC_INSTRUCTION = "Represent the user's input."
    QRY_INSTRUCTION = (
        "Given a natural-language description of a moment in a "
        "Vietnamese TV video, retrieve the matching video frame."
    )

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        image_max_side: int | None = 768,
        batch_size: int = 2,
    ):
        super().__init__()
        self.model_name = model_name
        if device is not None:
            self.device = device
        self.image_max_side = image_max_side
        self.batch_size = batch_size
        self._st_model = None   # sentence_transformers.SentenceTransformer

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalise(self, arr: np.ndarray) -> np.ndarray:
        """L2-normalise rows of a 2-D array (or a 1-D vector)."""
        if arr.ndim == 1:
            norm = np.linalg.norm(arr)
            return arr / norm if norm > 0 else arr
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.where(norms > 0, norms, 1.0)

    def _prepare_docs(self, documents: list[Document]) -> list[Document]:
        """Resize PIL inputs like the validated embedding notebook."""
        prepared = []
        for doc in documents:
            if isinstance(doc, Image.Image):
                image = doc.convert("RGB")
                if self.image_max_side and max(image.size) > self.image_max_side:
                    image = image.copy()
                    image.thumbnail(
                        (self.image_max_side, self.image_max_side),
                        Image.Resampling.LANCZOS,
                    )
                prepared.append(image)
            else:
                prepared.append(doc)
        return prepared

    def _model_dtype(self):
        import torch

        if not self.device.startswith("cuda"):
            return torch.float32
        device_index = torch.device(self.device).index or 0
        major, _ = torch.cuda.get_device_capability(device_index)
        return torch.bfloat16 if major >= 8 else torch.float16

    # ------------------------------------------------------------------
    # BaseAIModel interface
    # ------------------------------------------------------------------

    def load_model(self):
        """Load the SentenceTransformer model (deferred, called on first use)."""
        if not self.is_loaded:
            logger.info(f"Loading Qwen embedding model: {self.model_name} on {self.device}")
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for QwenEmbeddingService.\n"
                    "Install with:  pip install sentence-transformers"
                ) from exc

            dtype = self._model_dtype()
            self._st_model = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=True,
                model_kwargs={"torch_dtype": dtype},
            )
            self._model = self._st_model   # triggers BaseAIModel.is_loaded
            logger.info("Qwen embedding model loaded successfully.")

    def unload_model(self):
        """Release model memory before loading the OCR model."""
        self._st_model = None
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def predict(self, input_data: Document) -> np.ndarray:
        """
        Generic inference entry-point (BaseAIModel requirement).
        Accepts a single document (str text, str path/URL, PIL Image, or dict).
        Returns a 1-D normalized embedding of shape (2048,).
        """
        return self.encode([input_data])[0]

    # ------------------------------------------------------------------
    # Generic encode (all document types)
    # ------------------------------------------------------------------

    def encode(
        self,
        documents: list[Document],
        instruction: str | None = None,
    ) -> np.ndarray:
        """
        Encode a list of documents (text / image path / dict / PIL Image)
        into L2-normalised embeddings.

        Args:
            documents: List of str, dict, or PIL.Image.Image.

        Returns:
            np.ndarray of float32 shape (N, 2048), L2-normalized.
        """
        self.check_loaded()
        prepared = self._prepare_docs(documents)
        chunks = []
        prompt = instruction or self.DOC_INSTRUCTION
        for start in range(0, len(prepared), self.batch_size):
            batch = prepared[start:start + self.batch_size]
            embeddings = self._st_model.encode(
                batch,
                prompt=prompt,
                batch_size=len(batch),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            chunks.append(np.asarray(embeddings, dtype=np.float32))
        if not chunks:
            return np.empty((0, 2048), dtype=np.float32)
        embeddings = np.concatenate(chunks, axis=0)
        return self._normalise(np.array(embeddings, dtype=np.float32))

    # ------------------------------------------------------------------
    # Image-specific API (mirrors siglip.py)
    # ------------------------------------------------------------------

    def get_image_embedding(self, image: Union[str, Image.Image]) -> np.ndarray:
        """
        Encode a single image (PIL Image or file path / URL).

        Returns:
            np.ndarray of float32 shape (2048,), L2-normalized.
        """
        return self.encode([image], instruction=self.DOC_INSTRUCTION)[0]

    def get_image_embeddings_batch(
        self, images: list[Union[str, Image.Image]]
    ) -> np.ndarray:
        """
        Encode a batch of images in a single model call.

        Args:
            images: List of PIL.Image.Image or file-path / URL strings.

        Returns:
            np.ndarray of float32 shape (N, 2048), L2-normalized.
        """
        return self.encode(images, instruction=self.DOC_INSTRUCTION)

    # ------------------------------------------------------------------
    # Text-specific API (mirrors siglip.py)
    # ------------------------------------------------------------------

    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Encode a single text string.

        Returns:
            np.ndarray of float32 shape (2048,), L2-normalized.
        """
        return self.encode([text], instruction=self.QRY_INSTRUCTION)[0]

    def get_text_embeddings_batch(self, texts: list[str]) -> np.ndarray:
        """
        Encode a batch of text strings in a single model call.

        Returns:
            np.ndarray of float32 shape (N, 2048), L2-normalized.
        """
        return self.encode(texts, instruction=self.QRY_INSTRUCTION)

    # ------------------------------------------------------------------
    # Similarity
    # ------------------------------------------------------------------

    def similarity(
        self,
        embeddings_a: np.ndarray,
        embeddings_b: np.ndarray,
    ) -> np.ndarray:
        """
        Compute cosine similarity matrix between two sets of embeddings.
        Both inputs must already be L2-normalized (which encode() guarantees).

        Args:
            embeddings_a: (M, D) array
            embeddings_b: (N, D) array

        Returns:
            np.ndarray of float32 shape (M, N).
        """
        a = np.atleast_2d(embeddings_a).astype(np.float32)
        b = np.atleast_2d(embeddings_b).astype(np.float32)
        return a @ b.T


# ---------------------------------------------------------------------------
# Singleton instance
# ---------------------------------------------------------------------------
qwen_embedding_service = QwenEmbeddingService()
