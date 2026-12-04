import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.app.services.fusion import FusedEncoder, FusionSpace


def unit_rows(rng, n, dim):
    x = rng.normal(size=(n, dim)) + 0.5  # a shared offset, like real embeddings have
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def zscore(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / scores.std(axis=1, keepdims=True)


class FusionSpaceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.frames = [unit_rows(rng, 500, 6), unit_rows(rng, 500, 4)]
        self.queries = [unit_rows(rng, 3, 6), unit_rows(rng, 3, 4)]
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "stats.npz"
        self.space = FusionSpace.fit(self.frames, (0.6, 0.4), self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_inner_product_equals_weighted_zscores(self):
        fused = self.space.queries(self.queries) @ self.space.keyframes(self.frames).T
        # np.cov uses n-1, std uses n: the two differ by a constant factor per query.
        expected = 0.6 * zscore(self.queries[0] @ self.frames[0].T) + 0.4 * zscore(self.queries[1] @ self.frames[1].T)
        scale = np.sqrt(500 / 499)
        np.testing.assert_allclose(fused * scale, expected, rtol=1e-4, atol=1e-4)

    def test_statistics_reload_from_disk(self):
        reloaded = FusionSpace((0.6, 0.4), self.path)
        np.testing.assert_allclose(reloaded.queries(self.queries), self.space.queries(self.queries), rtol=1e-6)
        self.assertEqual(reloaded.dims, [6, 4])

    def test_split_recovers_model_vectors(self):
        parts = self.space.split(self.space.keyframes(self.frames))
        for part, original in zip(parts, self.frames):
            np.testing.assert_allclose(part, original, atol=1e-6)

    def test_missing_statistics_explain_the_fix(self):
        with self.assertRaisesRegex(RuntimeError, "index_milvus"):
            FusionSpace((0.6, 0.4), Path(self.tmp.name) / "missing.npz").queries(self.queries)


class FakeText:
    def __init__(self, vectors):
        self.vectors = vectors
        self.seen = []

    def encode_texts(self, texts):
        self.seen.append(list(texts))
        return self.vectors[: len(texts)]


class FakeTranslator:
    def translate(self, texts):
        return [f"en:{text}" for text in texts]


class FusedEncoderTests(unittest.TestCase):
    def test_pe_core_reads_the_english_translation(self):
        rng = np.random.default_rng(1)
        frames = [unit_rows(rng, 50, 6), unit_rows(rng, 50, 4)]
        with tempfile.TemporaryDirectory() as tmp:
            space = FusionSpace.fit(frames, (0.6, 0.4), Path(tmp) / "stats.npz")
            siglip_text, pe = FakeText(unit_rows(rng, 2, 6)), FakeText(unit_rows(rng, 2, 4))
            encoder = FusedEncoder(space, siglip_text=siglip_text, pe=pe, translator=FakeTranslator(), siglip=None)
            vectors = encoder.encode_texts(["a dog", "con chó"])
        self.assertEqual(vectors.shape, (2, 10))
        self.assertEqual(siglip_text.seen, [["a dog", "con chó"]])
        self.assertEqual(pe.seen, [["a dog", "en:con chó"]])


if __name__ == "__main__":
    unittest.main()
