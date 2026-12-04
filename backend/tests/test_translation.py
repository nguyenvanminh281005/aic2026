import unittest

import numpy as np

from backend.app.services.lazy_model import LazyModel
from backend.app.services.translation import QueryEncoder, is_vietnamese


class FakeEmbedder:
    """Maps each known text to a fixed unit vector."""

    VECTORS = {
        "con mèo": [1.0, 0.0],
        "a cat": [0.0, 1.0],
        "a dog": [0.6, 0.8],
    }

    def encode_texts(self, texts):
        return np.array([self.VECTORS[text] for text in texts], dtype=np.float32)


class FakeTranslator:
    def __init__(self):
        self.calls = []

    def translate(self, texts):
        self.calls.append(list(texts))
        return ["a cat" for _ in texts]


class QueryEncoderTests(unittest.TestCase):
    def test_detects_vietnamese_by_its_letters(self):
        self.assertTrue(is_vietnamese("Người đàn ông đi xe đạp"))
        self.assertTrue(is_vietnamese("ĐƯỜNG PHỐ"))
        self.assertFalse(is_vietnamese("a man riding a bike"))

    def test_english_prompt_is_not_translated(self):
        translator = FakeTranslator()
        vectors = QueryEncoder(FakeEmbedder(), translator, 0.7).encode_texts(["a dog"])
        np.testing.assert_allclose(vectors, [[0.6, 0.8]])
        self.assertEqual(translator.calls, [])

    def test_vietnamese_prompt_mixes_translation_and_original(self):
        translator = FakeTranslator()
        vectors = QueryEncoder(FakeEmbedder(), translator, 0.7).encode_texts(["a dog", "con mèo"])
        self.assertEqual(translator.calls, [["con mèo"]])
        np.testing.assert_allclose(vectors[0], [0.6, 0.8])
        expected = np.array([0.3, 0.7]) / np.linalg.norm([0.3, 0.7])
        np.testing.assert_allclose(vectors[1], expected, rtol=1e-6)

    def test_without_translator_vectors_are_unchanged(self):
        vectors = QueryEncoder(FakeEmbedder(), None).encode_texts(["con mèo"])
        np.testing.assert_allclose(vectors, [[1.0, 0.0]])


class CountingModel(LazyModel):
    name = "counting"

    def __init__(self):
        super().__init__()
        self.model = None
        self.loads = 0

    @property
    def loaded(self):
        return self.model is not None

    def _load(self):
        self.loads += 1
        self.model = object()

    def _unload(self):
        self.model = None


class LazyModelTests(unittest.TestCase):
    def test_loads_on_use_and_unloads_only_when_idle(self):
        model = CountingModel()
        self.assertFalse(model.loaded)
        with model.using():
            self.assertTrue(model.loaded)
        self.assertFalse(model.unload_if_idle(3600))
        self.assertTrue(model.loaded)
        self.assertTrue(model.unload_if_idle(0))
        self.assertFalse(model.loaded)
        with model.using():
            pass
        self.assertEqual(model.loads, 2)


if __name__ == "__main__":
    unittest.main()
