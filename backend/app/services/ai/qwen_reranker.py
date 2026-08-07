"""
qwen_reranker.py

Qwen3-VL-Reranker service (Qwen/Qwen3-VL-Reranker-2B).

Uses sentence-transformers CrossEncoder to compute relevance scores between a
query and a list of documents.  Documents can be:

  • str  — a plain-text passage.
  • str  — a URL / local file path pointing to an image.
  • dict — {"text": "…", "image": "url-or-path"}  (multimodal).

The service exposes:
  • score(query, documents, prompt)   → np.ndarray of float scores
  • rank(query, documents, prompt)    → sorted list of {"corpus_id", "score"}
  • get_image_scores(query, images)   → per-image relevance scores
  • get_text_scores(query, texts)     → per-text relevance scores

Singleton instance:  qwen_reranker_service
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

import numpy as np
from loguru import logger
from PIL import Image

from backend.app.services.ai.base import BaseAIModel

logging.getLogger("transformers.configuration_utils").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------
Document = Union[str, dict]


class QwenRerankerService(BaseAIModel):
    """
    Wrapper around Qwen3-VL-Reranker-2B (sentence-transformers CrossEncoder).

    Because CrossEncoder does not have a separate "image embedding" concept
    (it is a reranker / cross-encoder, not a bi-encoder), this service
    computes relevance *scores* rather than dense embeddings.

    For keyframe *selection* (best-frame scoring) the service ranks candidate
    images by their relevance to a textual description of the shot context.
    """

    DEFAULT_MODEL = "Qwen/Qwen3-VL-Reranker-2B"
    DEFAULT_PROMPT = "Retrieve images or text relevant to the user's query."

    def __init__(self, model_name: str = DEFAULT_MODEL):
        super().__init__()
        self.model_name = model_name
        self._cross_encoder = None  # sentence_transformers.CrossEncoder

    # ------------------------------------------------------------------
    # BaseAIModel interface
    # ------------------------------------------------------------------

    def load_model(self):
        """Load the CrossEncoder model (deferred, called on first use)."""
        if not self.is_loaded:
            logger.info(f"Loading Qwen reranker: {self.model_name}")
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for QwenRerankerService.\n"
                    "Install with:  pip install sentence-transformers"
                ) from exc

            self._cross_encoder = CrossEncoder(
                self.model_name,
                device=self.device,
            )
            # BaseAIModel.is_loaded checks self._model
            self._model = self._cross_encoder
            logger.info("Qwen reranker loaded successfully.")

    def predict(self, input_data):
        """
        Generic inference entry-point required by BaseAIModel.

        input_data should be a tuple (query: str, documents: list[Document]).
        Returns np.ndarray of relevance scores.
        """
        if not isinstance(input_data, tuple) or len(input_data) != 2:
            raise ValueError(
                "predict() expects (query: str, documents: list[Document])"
            )
        query, documents = input_data
        return self.score(query, documents)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(
        self,
        query: str,
        documents: list[Document],
        prompt: str | None = None,
    ) -> np.ndarray:
        """
        Compute relevance scores for each document w.r.t. *query*.

        Args:
            query:     The search query string.
            documents: List of documents (str text, str image path/URL, or
                       dict {"text": …, "image": …}).
            prompt:    Optional task instruction prepended to the query.
                       Defaults to DEFAULT_PROMPT.

        Returns:
            np.ndarray of float32 shape (N,) — one score per document.
        """
        self.check_loaded()
        if prompt is None:
            prompt = self.DEFAULT_PROMPT

        pairs = [(query, doc) for doc in documents]
        scores = self._cross_encoder.predict(pairs, prompt=prompt)
        return np.array(scores, dtype=np.float32)

    def rank(
        self,
        query: str,
        documents: list[Document],
        prompt: str | None = None,
    ) -> list[dict]:
        """
        Rank *documents* by relevance to *query* (highest first).

        Returns:
            List of dicts sorted descending by score:
            [{"corpus_id": int, "score": float}, …]
        """
        self.check_loaded()
        if prompt is None:
            prompt = self.DEFAULT_PROMPT

        rankings = self._cross_encoder.rank(query, documents, prompt=prompt)
        return rankings  # already a list of {"corpus_id", "score"}

    def get_image_scores(
        self,
        query: str,
        images: list[Union[str, Image.Image]],
        prompt: str | None = None,
    ) -> np.ndarray:
        """
        Score a list of PIL images or image paths against a text *query*.

        Args:
            query:   Text query.
            images:  List of PIL Images or file paths / URLs (str).
            prompt:  Optional task instruction.

        Returns:
            np.ndarray of float32 shape (N,) — relevance score per image.
        """
        docs: list[Document] = []
        for img in images:
            if isinstance(img, Image.Image):
                # Save PIL image to a temp path so CrossEncoder can load it
                # (CrossEncoder accepts file paths, not PIL objects directly)
                import tempfile, os
                tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                img.save(tmp.name, "JPEG", quality=90)
                tmp.close()
                docs.append(tmp.name)
            else:
                docs.append(str(img))

        return self.score(query, docs, prompt=prompt)

    def get_text_scores(
        self,
        query: str,
        texts: list[str],
        prompt: str | None = None,
    ) -> np.ndarray:
        """
        Score a list of text passages against a text *query*.

        Returns:
            np.ndarray of float32 shape (N,) — relevance score per text.
        """
        return self.score(query, texts, prompt=prompt)

    def get_best_image_index(
        self,
        query: str,
        images: list[Union[str, Image.Image]],
        prompt: str | None = None,
    ) -> int:
        """
        Return the index of the image most relevant to *query*.
        Useful as a drop-in replacement for SigLIP representativeness scoring.
        """
        scores = self.get_image_scores(query, images, prompt=prompt)
        return int(np.argmax(scores))

    def get_image_embeddings_batch(
        self,
        images: list[Union[str, Image.Image]],
        query: str = "a photo",
        prompt: str | None = None,
    ) -> np.ndarray:
        """
        Compatibility shim: returns scores reshaped as (N, 1) so callers that
        expect a 2-D embedding matrix (like the siglip pipeline) can use this
        service interchangeably for *selection* tasks.

        NOTE: Qwen3-VL-Reranker is a cross-encoder, not a bi-encoder, so it
        does NOT produce dense embeddings.  This method returns the reranking
        score for each image (given *query*) as a 1-D feature vector.  If you
        need true dense embeddings, use SigLIP or a bi-encoder model.

        Returns:
            np.ndarray of float32 shape (N, 1).
        """
        scores = self.get_image_scores(query, images, prompt=prompt)
        return scores.reshape(-1, 1)


# ---------------------------------------------------------------------------
# Singleton instance
# ---------------------------------------------------------------------------
qwen_reranker_service = QwenRerankerService()
