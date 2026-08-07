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

import logging
import os
import tempfile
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

    def __init__(self, model_name: str = DEFAULT_MODEL):
        super().__init__()
        self.model_name = model_name
        self._st_model = None   # sentence_transformers.SentenceTransformer

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _pil_to_tmp_path(self, pil_img: Image.Image) -> str:
        """Save a PIL Image to a temp JPEG and return the file path."""
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        pil_img.save(tmp.name, "JPEG", quality=90)
        tmp.close()
        return tmp.name

    def _normalise(self, arr: np.ndarray) -> np.ndarray:
        """L2-normalise rows of a 2-D array (or a 1-D vector)."""
        if arr.ndim == 1:
            norm = np.linalg.norm(arr)
            return arr / norm if norm > 0 else arr
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.where(norms > 0, norms, 1.0)

    def _prepare_docs(
        self, documents: list[Document]
    ) -> tuple[list, list[str]]:
        """
        Convert PIL.Image inputs to temp file paths so SentenceTransformer
        can handle them.  Returns (prepared_docs, tmp_paths_to_clean).
        """
        prepared, tmp_paths = [], []
        for doc in documents:
            if isinstance(doc, Image.Image):
                path = self._pil_to_tmp_path(doc)
                prepared.append(path)
                tmp_paths.append(path)
            else:
                prepared.append(doc)
        return prepared, tmp_paths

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

            self._st_model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
            self._model = self._st_model   # triggers BaseAIModel.is_loaded
            logger.info("Qwen embedding model loaded successfully.")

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

    def encode(self, documents: list[Document]) -> np.ndarray:
        """
        Encode a list of documents (text / image path / dict / PIL Image)
        into L2-normalised embeddings.

        Args:
            documents: List of str, dict, or PIL.Image.Image.

        Returns:
            np.ndarray of float32 shape (N, 2048), L2-normalized.
        """
        self.check_loaded()
        prepared, tmp_paths = self._prepare_docs(documents)
        try:
            embeddings = self._st_model.encode(
                prepared,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        finally:
            for p in tmp_paths:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        return np.array(embeddings, dtype=np.float32)

    # ------------------------------------------------------------------
    # Image-specific API (mirrors siglip.py)
    # ------------------------------------------------------------------

    def get_image_embedding(self, image: Union[str, Image.Image]) -> np.ndarray:
        """
        Encode a single image (PIL Image or file path / URL).

        Returns:
            np.ndarray of float32 shape (2048,), L2-normalized.
        """
        return self.encode([image])[0]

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
        return self.encode(images)

    # ------------------------------------------------------------------
    # Text-specific API (mirrors siglip.py)
    # ------------------------------------------------------------------

    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Encode a single text string.

        Returns:
            np.ndarray of float32 shape (2048,), L2-normalized.
        """
        return self.encode([text])[0]

    def get_text_embeddings_batch(self, texts: list[str]) -> np.ndarray:
        """
        Encode a batch of text strings in a single model call.

        Returns:
            np.ndarray of float32 shape (N, 2048), L2-normalized.
        """
        return self.encode(texts)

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
