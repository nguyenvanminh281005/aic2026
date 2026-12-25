import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.app.schemas import Frame
from backend.app.services.headlines import HeadlineIndex
from backend.app.services.retrieval import Retrieval
from backend.app.services.slides import Slide, SlideIndex
from backend.scripts.build_slides import find_slides

SLIDES = [
    Slide("L25_V001", 900, 400, 25.0, "Rng phòng h, rng sn xut và rng đc dng"),
    Slide("L25_V002", 700, 100, 25.0, "Quá trình nguyên phân và gim phân"),
]


class SlideIndexTests(unittest.TestCase):
    def test_weak_readings_still_match(self):
        self.assertIs(SlideIndex(SLIDES).search("rừng phòng hộ, rừng sản xuất")[0][0], SLIDES[0])
        self.assertIs(SlideIndex(SLIDES).search("nguyen phan")[0][0], SLIDES[1])

    def test_nothing_in_common(self):
        self.assertEqual(SlideIndex(SLIDES).search("con mèo"), [])
        self.assertEqual(SlideIndex(SLIDES).search(""), [])
        self.assertEqual(SlideIndex([]).search("nguyên phân"), [])

    def test_loads_only_served_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slides.json"
            path.write_text(json.dumps([vars(slide) for slide in SLIDES]))
            self.assertEqual(SlideIndex.load(path, ["L25"]).slides, SLIDES)
            self.assertEqual(SlideIndex.load(path, ["L21"]).slides, [])
            self.assertEqual(SlideIndex.load(Path(directory) / "none.json", ["L25"]).slides, [])

    def test_plays_from_the_start_of_the_slide(self):
        with patch("backend.app.schemas.slide_index", SlideIndex(SLIDES)):
            row = {"video_id": "L25_V001", "frame_idx": 900, "fps": 25.0}
            self.assertEqual(Frame.from_row(row).play_from, 16.0)
            self.assertIsNone(Frame.from_row(row | {"frame_idx": 901}).play_from)


class RetrievalWithSlidesTests(unittest.TestCase):
    def test_matching_slide_is_lifted_above_the_visual_ranking(self):
        class Store:
            def search(self, _vectors, _limit):
                return [[{"frame_id": "x", "video_id": "L21_V001", "frame_idx": 5, "score": 5.0}]]

            def search_ranges(self, _vector, ranges):
                self.ranges = ranges
                return [{"frame_id": "slide", "video_id": "L25_V002", "frame_idx": 700, "score": 1.0}]

        class Embedder:
            def encode_texts(self, texts):
                return texts

        store = Store()
        rows = Retrieval(store, Embedder(), HeadlineIndex([]), None, SlideIndex(SLIDES)).search("quá trình nguyên phân", "", "", 10)
        self.assertEqual([row["frame_id"] for row in rows], ["slide", "x"])
        self.assertEqual(store.ranges, [("L25_V002", 700, 700)])


class FindSlidesTests(unittest.TestCase):
    def test_runs_repeats_and_passing_pictures(self):
        rng = np.random.default_rng(0)
        first, second, passing = (rng.integers(0, 255, (90, 160)).astype(np.int16) for _ in range(3))
        blank = np.zeros((90, 160), np.int16)
        slides = find_slides([first] * 5 + [passing] + [second] * 3 + [blank] * 4 + [first] * 3)
        self.assertEqual([(s["first"], s["last"]) for s in slides], [(0, 4), (6, 8)])

    def test_small_board_is_read_again_when_it_changes(self):
        rng = np.random.default_rng(0)
        before = rng.integers(0, 255, (90, 160)).astype(np.int16)
        after = before.copy()
        after[:10, :30] = 255 - after[:10, :30]  # 2% of the picture
        slides = find_slides([before] * 20 + [after] * 20)
        self.assertEqual(len(slides), 1)
        self.assertEqual(slides[0]["read"][0], 39)
        self.assertTrue(any(i < 20 for i in slides[0]["read"]))


if __name__ == "__main__":
    unittest.main()
