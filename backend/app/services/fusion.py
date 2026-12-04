"""SigLIP2 + PE-Core fused into one vector space, so Milvus still does a single search.

The fused score of a query q and a keyframe x is a weighted sum of each model's
z-scored cosine similarity:

    score = Σ_m  w_m · (q_m·x_m − q_m·μ_m) / σ_m(q)     σ_m(q)² = q_mᵀ Σ_m q_m

where μ_m and Σ_m are the mean and covariance of model m's keyframe vectors. z-scoring
puts the two models on one scale whatever their score distributions (SigLIP2 is trained
with a sigmoid loss, PE-Core with softmax). The score is exactly the inner product of

    keyframe:  [x_1 − μ_1, x_2 − μ_2]
    query:     [w_1 q_1 / σ_1(q), w_2 q_2 / σ_2(q)]

so keyframes are stored in the first form and queries are encoded in the second.
On data_aic/benchmarks this beats reciprocal rank fusion, which discards how far apart
the scores are (nDCG@10 0.746 against 0.701 in English).
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from loguru import logger

from backend.app.core.config import settings
from backend.app.services.embedding import embedder as siglip_embedder
from backend.app.services.pe_core import pe_embedder
from backend.app.services.translation import is_vietnamese, query_encoder, translator

MODEL_NAMES = ("siglip2", "pe_core")


class FusionSpace:
    """Per-model keyframe statistics and the maps into the fused space."""

    def __init__(self, weights: Sequence[float], stats_path: Path):
        self.weights = tuple(weights)
        self.stats_path = stats_path
        self._means: list[np.ndarray] | None = None
        self._covariances: list[np.ndarray] | None = None

    @classmethod
    def fit(cls, parts: Sequence[np.ndarray], weights: Sequence[float], stats_path: Path) -> "FusionSpace":
        """Statistics of every indexed keyframe, saved next to the embeddings."""
        space = cls(weights, stats_path)
        space._means = [part.mean(axis=0).astype(np.float64) for part in parts]
        space._covariances = [np.cov(part, rowvar=False) for part in parts]
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            stats_path,
            **{f"mean_{i}": mean for i, mean in enumerate(space._means)},
            **{f"cov_{i}": cov for i, cov in enumerate(space._covariances)},
        )
        logger.info(f"Saved fusion statistics of {len(parts[0])} keyframes to {stats_path}")
        return space

    def _stats(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if self._means is None:
            if not self.stats_path.is_file():
                raise RuntimeError(f"{self.stats_path} is missing; run backend.scripts.index_milvus")
            with np.load(self.stats_path) as data:
                count = len(self.weights)
                self._means = [data[f"mean_{i}"] for i in range(count)]
                self._covariances = [data[f"cov_{i}"] for i in range(count)]
        return self._means, self._covariances

    @property
    def dims(self) -> list[int]:
        return [len(mean) for mean in self._stats()[0]]

    def keyframes(self, parts: Sequence[np.ndarray]) -> np.ndarray:
        """Keyframe vectors (one array per model, rows unit length) → fused keyframe vectors."""
        means, _ = self._stats()
        return np.concatenate([np.asarray(p, np.float32) - m for p, m in zip(parts, means)], axis=1).astype(np.float32)

    def queries(self, parts: Sequence[np.ndarray]) -> np.ndarray:
        """Query vectors (one array per model, rows unit length) → fused query vectors."""
        means, covariances = self._stats()
        blocks = []
        for part, cov, weight in zip(parts, covariances, self.weights):
            part = np.asarray(part, np.float64)
            spread = np.sqrt(np.einsum("ij,jk,ik->i", part, cov, part))
            blocks.append(weight * part / np.clip(spread, 1e-12, None)[:, None])
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def split(self, keyframes: np.ndarray) -> list[np.ndarray]:
        """Fused keyframe vectors → the original per-model vectors."""
        means, _ = self._stats()
        bounds = np.cumsum([0, *self.dims])
        keyframes = np.atleast_2d(np.asarray(keyframes, np.float32))
        return [keyframes[:, a:b] + m for a, b, m in zip(bounds[:-1], bounds[1:], means)]


class FusedEncoder:
    """Encodes prompts and images into the fused space.

    SigLIP2 gets Vietnamese prompts mixed with their translation (QueryEncoder);
    PE-Core, which only reads English, gets the translation.
    """

    def __init__(self, space: FusionSpace, siglip_text=None, pe=pe_embedder, translator=translator, siglip=siglip_embedder):
        self.space = space
        self.siglip = siglip
        self.siglip_text = siglip_text or query_encoder
        self.pe = pe
        self.translator = translator

    def _english(self, texts: list[str]) -> list[str]:
        rows = [i for i, text in enumerate(texts) if is_vietnamese(text)] if self.translator else []
        if not rows:
            return texts
        english = list(texts)
        for i, translation in zip(rows, self.translator.translate([texts[i] for i in rows])):
            english[i] = translation
        return english

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Fused query vectors for prompts."""
        texts = list(texts)
        return self.space.queries([self.siglip_text.encode_texts(texts), self.pe.encode_texts(self._english(texts))])

    def encode_images(self, images) -> np.ndarray:
        """Fused keyframe vectors, comparable with encode_texts (used when TRAKE re-embeds video frames)."""
        return self.space.keyframes([self.siglip.encode_images(images), self.pe.encode_images(images)])

    def image_queries(self, images) -> np.ndarray:
        """Fused query vectors for searching with an example image."""
        return self.space.queries([self.siglip.encode_images(images), self.pe.encode_images(images)])

    def keyframe_queries(self, keyframes: np.ndarray) -> np.ndarray:
        """Fused query vectors for keyframes already in the index ("more like this")."""
        return self.space.queries(self.space.split(keyframes))


def load_keyframe_embeddings(video_ids=None, groups=None) -> dict[str, dict]:
    """Both models' .npz files per video: frame_idx, fps and one (n, dim) array per model."""
    videos = {}
    for path in sorted(settings.embedding_dir.glob("*.npz")):
        video_id = path.stem
        if video_id.endswith(".partial") or (video_ids and video_id not in video_ids):
            continue
        if groups and video_id.split("_")[0] not in groups:
            continue
        pe_path = settings.pe_embedding_dir / path.name
        if not pe_path.is_file():
            logger.warning(f"{video_id}: no PE-Core embeddings, skipped (run embed_keyframes --model pe_core)")
            continue
        with np.load(path) as siglip, np.load(pe_path) as pe:
            if not np.array_equal(siglip["frame_idx"], pe["frame_idx"]):
                raise ValueError(f"{video_id}: SigLIP2 and PE-Core keyframes differ; re-embed one of them")
            videos[video_id] = {
                "frame_idx": siglip["frame_idx"],
                "fps": float(siglip["fps"]),
                "siglip2": siglip["embedding"].astype(np.float32),
                "pe_core": pe["embedding"].astype(np.float32),
            }
    return videos


space = FusionSpace((settings.SIGLIP_WEIGHT, 1 - settings.SIGLIP_WEIGHT), settings.fusion_stats_path)
encoder = FusedEncoder(space)
