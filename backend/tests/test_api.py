"""HTTP contract tests: input validation and video streaming. No GPU or Milvus needed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.core.library import VideoLibrary, parse_frame_id
from backend.app.main import app


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        video = root / "Videos_L21_a" / "video" / "L21_V001.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(bytes(range(100)))
        library = VideoLibrary(root, root / "keyframes")
        patcher = patch("backend.app.api.media.library", library)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        log_patcher = patch("backend.app.core.request_log.request_log.directory", root / "logs")
        log_patcher.start()
        self.addCleanup(log_patcher.stop)
        # Not used as a context manager, so the model is not loaded.
        self.client = TestClient(app)

    def test_streams_byte_ranges(self):
        response = self.client.get("/api/videos/L21_V001/stream", headers={"Range": "bytes=10-19"})
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.content, bytes(range(10, 20)))
        self.assertEqual(response.headers["content-range"], "bytes 10-19/100")

    def test_unknown_video(self):
        self.assertEqual(self.client.get("/api/videos/L99_V999/stream").status_code, 404)

    def test_rejects_malformed_identifiers(self):
        for url in (
            '/api/videos/x" or video_id != "/frames',
            "/api/videos/..%2F..%2Fetc/stream",
            "/api/frames/passwd.jpg",
            "/api/frames/..%2F..%2Fsecret/similar",
        ):
            self.assertIn(self.client.get(url).status_code, (404, 422), url)

    def test_rejects_bad_search_input(self):
        for body in ({"query": "   "}, {}, {"ocr": "a" * 201}, {"query": "a", "top_k": 100000}, {"query": "a" * 501}):
            self.assertEqual(self.client.post("/api/search/text", json=body).status_code, 422, body)

    def test_url_based_image_search_is_gone(self):
        self.assertEqual(self.client.post("/similarity-url", json={}).status_code, 404)

    def test_benchmark_report_missing(self):
        with patch("backend.app.api.benchmarks.settings") as settings:
            settings.DATA_DIR = Path(self.tmp.name)
            self.assertEqual(self.client.get("/api/benchmarks").status_code, 404)

    def test_frame_id_round_trip(self):
        self.assertEqual(parse_frame_id("L21_V001_frame_000420"), ("L21_V001", 420))


if __name__ == "__main__":
    unittest.main()
