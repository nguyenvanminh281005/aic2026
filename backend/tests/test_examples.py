"""Sample prompts of the start page, and the size of the collection shown next to them."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.core.library import VideoLibrary
from backend.app.main import app
from backend.app.schemas import Frame, PromptReading, TextSearch, TextSearchResult
from backend.app.services.examples import Examples

PROMPTS = (("News", "a flooded street"), ("Lion", "a yellow lion"))


def found(params: TextSearch) -> TextSearchResult:
    frame = Frame(frame_id="L21_V001_frame_000010", video_id="L21_V001", frame_idx=10, fps=25, timestamp=0.4,
                  image_url="/api/frames/L21_V001_frame_000010.jpg")
    return TextSearchResult(frames=[] if "lion" in params.query else [frame], reading=PromptReading(searched=params.query))


class ExampleTests(unittest.TestCase):
    def setUp(self):
        self.examples = Examples(PROMPTS)

    def test_only_the_same_prompt_with_default_settings_gets_the_stored_answer(self):
        self.examples.prepare(found)
        self.assertIsNotNone(self.examples.answer(TextSearch(query=" a flooded street ")))
        for other in ({"query": "a street"}, {"query": "a flooded street", "top_k": 5},
                      {"query": "a flooded street", "as_typed": True}, {"query": "a flooded street", "ocr": "x"}):
            self.assertIsNone(self.examples.answer(TextSearch(**other)), other)

    def test_prompts_without_results_are_not_offered(self):
        self.examples.prepare(found)
        self.assertEqual([card["query"] for card in self.examples.cards()], ["a flooded street"])

    def test_a_failure_leaves_normal_search_working(self):
        self.examples.prepare(lambda params: 1 / 0)
        self.assertEqual(self.examples.cards(), [])
        self.assertIsNone(self.examples.answer(TextSearch(query="a flooded street")))

    def test_api_serves_the_stored_answer_and_the_collection_size(self):
        self.examples.prepare(found)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "media-info").mkdir()
            for group, video, length in (("L21", "L21_V001", 5400), ("L21", "L21_V002", 1800), ("L23", "L23_V001", 3600)):
                path = root / f"Videos_{group}_a" / f"{video}.mp4"
                path.parent.mkdir(exist_ok=True)
                path.touch()
                (root / "media-info" / f"{video}.json").write_text(json.dumps({"length": length}))
            with (
                patch("backend.app.api.search.examples", self.examples),
                patch("backend.app.api.search.library", VideoLibrary(root, root)),
                patch("backend.app.api.search.retrieval.search", side_effect=AssertionError("searched again")),
                patch("backend.app.core.request_log.request_log.directory", root / "logs"),
            ):
                client = TestClient(app)
                page = client.get("/api/examples").json()
                answer = client.post("/api/search/text", json={"query": "a flooded street", "ocr": "", "as_typed": False})
        self.assertEqual((page["videos"], page["hours"], len(page["examples"])), (2, 2, 1))
        self.assertEqual(answer.json()["frames"][0]["frame_id"], "L21_V001_frame_000010")


class IntervalTests(unittest.TestCase):
    def test_interval_resamples_whole_videos(self):
        from backend.scripts.run_benchmark import summarize

        # Ten descriptions of two videos: every description of a video agrees, so there are only two observations.
        scores = summarize(["L21_V001"] * 5 + ["L21_V002"] * 5, {"recall@1": [1.0] * 5 + [0.0] * 5})
        self.assertEqual((scores["queries"], scores["videos"], scores["recall@1"]), (10, 2, 0.5))
        self.assertEqual(scores["ci95"]["recall@1"], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
