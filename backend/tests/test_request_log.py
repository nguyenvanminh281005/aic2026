"""Request log: one JSON line per API request, with the Cloudflare client and location headers."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.core.request_log import QUIET_PATHS, request_log
from backend.app.main import app


class RequestLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(request_log, "directory", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app)

    def records(self) -> list[dict]:
        lines = []
        for path in sorted(Path(self.tmp.name).glob("*.jsonl")):
            lines += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        return lines

    def test_logs_text_search_with_client_and_location(self):
        rows = [{"video_id": "L21_V001", "frame_idx": 42, "fps": 25.0, "score": 0.81}]
        headers = {
            "CF-Connecting-IP": "203.0.113.7",
            "CF-IPCountry": "VN",
            # Cloudflare sends city names as raw UTF-8 bytes.
            "CF-IPCity": "Hà Nội".encode("utf-8"),
            "CF-IPLatitude": "21.03",
            "User-Agent": "test-browser",
        }
        with patch("backend.app.api.search.retrieval.search", return_value=rows):
            response = self.client.post("/api/search/text", json={"query": "con mèo", "top_k": 5}, headers=headers)
        self.assertEqual(response.status_code, 200)

        [record] = self.records()
        self.assertEqual(record["request_id"], response.headers["x-request-id"])
        self.assertEqual(record["event"], "search.text")
        self.assertEqual(record["params"], {"query": "con mèo", "top_k": 5})
        self.assertEqual(record["result"]["top"], ["L21_V001_frame_000042"])
        self.assertEqual(record["ip"], "203.0.113.7")
        self.assertEqual(record["city"], "Hà Nội")
        self.assertNotIn("postal_code", record)
        self.assertEqual(record["latitude"], 21.03)
        self.assertEqual(record["user_agent"], "test-browser")
        self.assertTrue(record["ts"].endswith("+07:00"))

    def test_logs_rejected_requests(self):
        self.client.post("/api/search/text", json={"query": "  "})
        [record] = self.records()
        self.assertEqual(record["status"], 422)
        self.assertNotIn("event", record)

    def test_media_and_health_are_quiet(self):
        for path in (
            "/api/health",
            "/api/frames/L21_V001_frame_000042.jpg",
            "/api/videos/L21_V001/stream",
            "/api/videos/L21_V001/metadata",
            "/api/videos/L21_V001/frames/42.jpg",
        ):
            self.assertTrue(QUIET_PATHS.match(path), path)
        for path in ("/api/search/text", "/api/videos/L21_V001/frames", "/api/frames/L21_V001_frame_000042/similar"):
            self.assertFalse(QUIET_PATHS.match(path), path)


if __name__ == "__main__":
    unittest.main()
