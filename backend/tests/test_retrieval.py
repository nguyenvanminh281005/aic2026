import unittest

from backend.app.db.vector_store import like_pattern
from backend.app.services.headlines import HeadlineIndex
from backend.app.services.retrieval import Retrieval, fuse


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
        self.retrieval = Retrieval(store=FakeStore(), embedder=FakeEmbedder(), headlines=HeadlineIndex([]))

    def test_prompt_only_keeps_cosine_scores(self):
        rows = self.retrieval.search("news", "", "", 10)
        self.assertEqual([row["score"] for row in rows], [0.2, 0.1])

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
