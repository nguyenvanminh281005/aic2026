import unittest
from unittest.mock import Mock

import numpy as np

from backend.app.db.vector_store import like_pattern
from backend.app.services.headlines import HeadlineIndex
from backend.app.services.retrieval import Retrieval, fuse, prompt_chunks
from backend.app.services.slides import SlideIndex


class FakeEmbedder:
    def encode_texts(self, texts):
        return texts


class FakeStore:
    def search(self, _vectors, _limit):
        return [[{"frame_id": "a", "score": 0.2}, {"frame_id": "b", "score": 0.1}]]

    def match_text(self, field, _term, _limit):
        return [{"frame_id": "b", field: "htv"}]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.retrieval = Retrieval(store=FakeStore(), embedder=FakeEmbedder(), headlines=HeadlineIndex([]), slides=SlideIndex([]))

    def test_prompt_only_keeps_cosine_scores(self):
        rows = self.retrieval.search("news", "", "", 10)
        self.assertEqual([row["score"] for row in rows], [0.2, 0.1])

    def test_prompt_chunks_keep_old_queries_and_bound_long_inputs(self):
        old = "a\nb " * 125
        self.assertEqual(prompt_chunks(old), [old])
        for query in ("x" * 1000, "x " * 500, ("a" * 49 + " ") * 20):
            chunks = prompt_chunks(query)
            self.assertLessEqual(len(chunks), 21)
            self.assertTrue(all(0 < len(c) <= 96 for c in chunks))
            self.assertEqual("".join(chunks).replace(" ", ""), query.replace(" ", ""))

    def test_long_prompt_uses_tail_in_one_search_and_matches_headlines_once(self):
        query = "x" * 576 + " đích"
        embedder, store, titles = Mock(), Mock(), Mock()
        embedder.encode_texts.side_effect = lambda chunks: np.array(
            [[0, 1] if "đích" in chunk else [1, 0] for chunk in chunks], dtype=np.float32
        )
        titles.search.return_value = []
        store.search.return_value = [[]]
        Retrieval(store, embedder, titles, slides=SlideIndex([])).search(query, "", "", 10)
        embedder.encode_texts.assert_called_once()
        titles.search.assert_called_once_with(query)
        store.search.assert_called_once()
        vector, = store.search.call_args.args[0]
        np.testing.assert_allclose(vector, np.array([576, 4]) / 580)

    def test_text_filter_promotes_matching_frame(self):
        rows = self.retrieval.search("news", "HTV", "", 10)
        self.assertEqual([row["frame_id"] for row in rows], ["b", "a"])

    def test_fusion_respects_limit(self):
        self.assertEqual(len(fuse([[{"frame_id": "a"}, {"frame_id": "b"}]], 1)), 1)

    def test_filter_pattern_cannot_break_out(self):
        pattern = like_pattern('x" or frame_id != "%_\\')
        for character in '"%_\\':
            self.assertNotIn(character, pattern)


if __name__ == "__main__":
    unittest.main()
