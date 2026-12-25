import unittest

from backend.app.services.headlines import Headline, HeadlineIndex
from backend.app.services.retrieval import HEADLINE_WEIGHT, Retrieval
from backend.app.services.slides import SlideIndex

HEADLINES = [
    Headline("L21_V001", 1000, 1100, 25.0, "GIA LAI: BÁT QUÀ TANG DÁNH BAC XÓC DIA", "Gia Lai: bắt quả tang đánh bạc xóc đĩa"),
    Headline("L21_V001", 5000, 5100, 25.0, "CHÁY NHÀ TRO TAI TP.HCM", "Cháy nhà trọ tại TP.HCM"),
    Headline("L21_V002", 1000, 1100, 25.0, "SÓNG NHIÊT KÝ LUC NAM CUC", ""),
]


class HeadlineIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = HeadlineIndex(HEADLINES)

    def test_matches_whatever_the_accents(self):
        for prompt in ("đánh bạc xóc đĩa", "danh bac xoc dia"):
            self.assertIs(self.index.search(prompt)[0][0], HEADLINES[0], prompt)

    def test_long_prompt_that_mentions_the_story(self):
        prompt = (
            "Một nhóm người ngồi quanh chiếu trong căn nhà lá, công an mặc áo xanh bước vào, bàn ghế ngổn ngang, "
            "đây là vụ bắt quả tang đánh bạc xóc đĩa, sau đó cảnh sát lập biên bản và đưa mọi người lên xe"
        )
        self.assertIs(self.index.search(prompt)[0][0], HEADLINES[0])

    def test_unrelated_or_empty_prompt(self):
        self.assertEqual(self.index.search("con mèo nằm ngủ"), [])
        self.assertEqual(self.index.search(""), [])
        self.assertEqual(HeadlineIndex([]).search("đánh bạc"), [])

    def test_title_only_near_its_story(self):
        self.assertEqual(self.index.title_at("L21_V001", 1050), HEADLINES[0].title)
        self.assertIsNone(self.index.title_at("L21_V001", 3000))
        self.assertIsNone(self.index.title_at("L21_V002", 1050))  # no readable title


class Store:
    def __init__(self):
        self.ranges = None

    def search(self, _vectors, _limit):
        return [[{"frame_id": "x", "video_id": "L24_V001", "frame_idx": 5, "score": 3.0}]]

    def search_ranges(self, _vector, ranges):
        self.ranges = ranges
        return [{"frame_id": "story", "video_id": "L21_V001", "frame_idx": 1050, "score": 2.0}]


class Embedder:
    def encode_texts(self, texts):
        return texts


class RetrievalWithHeadlinesTests(unittest.TestCase):
    def test_story_frames_are_lifted_above_the_visual_ranking(self):
        store = Store()
        rows = Retrieval(store, Embedder(), HeadlineIndex(HEADLINES), slides=SlideIndex([])).search("đánh bạc xóc đĩa", "", "", 10)
        self.assertEqual([row["frame_id"] for row in rows], ["story", "x"])
        self.assertGreater(rows[0]["score"], 3.0)
        self.assertLessEqual(rows[0]["score"], 2.0 + HEADLINE_WEIGHT)
        self.assertEqual(rows[0]["headline"], HEADLINES[0].title)
        self.assertEqual([row.get("headline_match", False) for row in rows], [True, False])
        self.assertEqual(store.ranges[0], ("L21_V001", 875, 2100))

    def test_other_prompts_keep_their_visual_ranking(self):
        store = Store()
        rows = Retrieval(store, Embedder(), HeadlineIndex(HEADLINES), slides=SlideIndex([])).search("con mèo nằm ngủ", "", "", 10)
        self.assertEqual(rows, [{"frame_id": "x", "video_id": "L24_V001", "frame_idx": 5, "score": 3.0}])
        self.assertIsNone(store.ranges)


if __name__ == "__main__":
    unittest.main()
