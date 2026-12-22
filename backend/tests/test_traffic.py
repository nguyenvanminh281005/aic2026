"""Limits that protect the GPU: budgets, queueing, body sizes, image sizes. No GPU needed."""

import asyncio
import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.traffic import Budget, TrafficLimitMiddleware, client_key
from backend.app.main import app


def scope(path="/api/search/text", ip="1.1.1.1", headers=()):
    return {
        "type": "http", "method": "POST", "path": path, "client": ("172.18.0.1", 1),
        "headers": [(b"cf-connecting-ip", ip.encode()), *headers],
    }


class Endpoint:
    """Stands in for the API; holds every request until `release` is set."""

    def __init__(self):
        self.release = asyncio.Event()
        self.running = self.most = 0
        self.bodies = []

    async def __call__(self, scope, receive, send):
        self.running += 1
        self.most = max(self.most, self.running)
        self.bodies.append((await receive())["body"])
        await self.release.wait()
        self.running -= 1
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})


async def call(limiter, request_scope, chunks=(b"{}",)):
    messages = [{"type": "http.request", "body": c, "more_body": i < len(chunks) - 1} for i, c in enumerate(chunks)]
    sent = []

    async def receive():
        return messages.pop(0) if messages else await asyncio.Event().wait()

    async def send(message):
        sent.append(message)

    await limiter(request_scope, receive, send)
    return sent[0]["status"], dict(sent[0]["headers"])


class BudgetTests(unittest.TestCase):
    def test_refills_over_time_and_separates_clients(self):
        now = [0.0]
        budget = Budget(60, clock=lambda: now[0])
        self.assertEqual([budget.spend("a", 20) for _ in range(3)], [0, 0, 0])
        self.assertAlmostEqual(budget.spend("a", 3), 3)
        self.assertEqual(budget.spend("b", 3), 0)
        now[0] = 3.0
        self.assertEqual(budget.spend("a", 3), 0)

    def test_zero_turns_it_off(self):
        self.assertEqual({Budget(0).spend("a", 3) for _ in range(100)}, {0})

    def test_client_key(self):
        self.assertEqual(client_key("2001:db8:1:2::5"), client_key("2001:db8:1:2:ffff::9"))
        self.assertNotEqual(client_key("2001:db8:1:2::5"), client_key("2001:db8:1:3::5"))
        self.assertEqual(client_key("::ffff:1.2.3.4"), "1.2.3.4")
        self.assertEqual(client_key("nonsense"), "unknown")


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_runs_a_few_queues_some_refuses_the_rest(self):
        endpoint = Endpoint()
        limiter = TrafficLimitMiddleware(endpoint, per_minute=0, per_client=2, running=2, waiting=2, wait_seconds=5)
        tasks = [asyncio.create_task(call(limiter, scope(ip=ip))) for ip in ("1.1.1.1", "1.1.1.1", "2.2.2.2")]
        await asyncio.sleep(0.05)
        self.assertEqual((await call(limiter, scope(ip="1.1.1.1")))[0], 429)
        tasks.append(asyncio.create_task(call(limiter, scope(ip="3.3.3.3"))))
        await asyncio.sleep(0.05)
        self.assertEqual((await call(limiter, scope(ip="4.4.4.4")))[0], 503)
        endpoint.release.set()
        self.assertEqual([status for status, _ in await asyncio.gather(*tasks)], [200] * 4)
        self.assertEqual(endpoint.most, 2)
        self.assertEqual((await call(limiter, scope(ip="4.4.4.4")))[0], 200)

    async def test_gives_up_waiting(self):
        endpoint = Endpoint()
        limiter = TrafficLimitMiddleware(endpoint, per_minute=0, per_client=9, running=1, waiting=5, wait_seconds=0.05)
        first = asyncio.create_task(call(limiter, scope()))
        await asyncio.sleep(0.01)
        self.assertEqual((await call(limiter, scope()))[0], 503)
        endpoint.release.set()
        self.assertEqual((await first)[0], 200)

    async def test_slow_upload_does_not_hold_a_slot(self):
        endpoint = Endpoint()
        endpoint.release.set()
        limiter = TrafficLimitMiddleware(endpoint, per_minute=0, per_client=9, running=1, waiting=5, wait_seconds=1)

        async def never():
            await asyncio.Event().wait()

        stuck = asyncio.create_task(limiter(scope("/api/search/image"), never, None))
        await asyncio.sleep(0.01)
        self.assertEqual((await call(limiter, scope()))[0], 200)
        stuck.cancel()

    async def test_budget_and_retry_after(self):
        endpoint = Endpoint()
        endpoint.release.set()
        limiter = TrafficLimitMiddleware(endpoint, per_minute=10, per_client=9, running=1, waiting=5, wait_seconds=1)
        results = [await call(limiter, scope("/api/trake/search")) for _ in range(3)]
        self.assertEqual([status for status, _ in results], [200, 200, 429])
        self.assertIn(results[2][1][b"retry-after"], (b"29", b"30"))

    async def test_body_is_passed_on_or_refused(self):
        endpoint = Endpoint()
        endpoint.release.set()
        limiter = TrafficLimitMiddleware(endpoint, per_minute=0)
        self.assertEqual((await call(limiter, scope(), (b"ab", b"cd")))[0], 200)
        self.assertEqual(endpoint.bodies, [b"abcd"])
        self.assertEqual((await call(limiter, scope(), (b"x" * 40_000,) * 3))[0], 413)
        self.assertEqual((await call(limiter, scope(headers=[(b"content-length", b"999999")])))[0], 413)
        self.assertEqual((await call(limiter, scope(), (b"x" * 40_000,) * 100))[0], 413)
        self.assertEqual(len(endpoint.bodies), 1)

    async def test_trake_does_not_hold_up_searches(self):
        slow, fast = Endpoint(), Endpoint()
        fast.release.set()

        async def api(request_scope, receive, send):
            await (slow if "trake" in request_scope["path"] else fast)(request_scope, receive, send)

        limiter = TrafficLimitMiddleware(api, per_minute=0, per_client=9, running=1, waiting=9, wait_seconds=5)
        tasks = [asyncio.create_task(call(limiter, scope("/api/trake/search"))) for _ in range(3)]
        await asyncio.sleep(0.01)
        self.assertEqual((await call(limiter, scope()))[0], 200)
        slow.release.set()
        self.assertEqual([status for status, _ in await asyncio.gather(*tasks)], [200] * 3)
        self.assertEqual(slow.most, 1)


class ApiLimitTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("backend.app.core.request_log.request_log.directory", None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app)

    def upload(self, size):
        buffer = io.BytesIO()
        Image.new("1", size).save(buffer, format="PNG")
        return self.client.post("/api/search/image", files={"file": ("a.png", buffer.getvalue(), "image/png")})

    def test_huge_picture_in_a_small_file(self):
        with patch("backend.app.api.search.encoder") as encoder:
            for size in ((8_000, 8_000), (20_000, 20_000)):  # Pillow itself refuses the second
                response = self.upload(size)
                self.assertEqual((response.status_code, response.json()["detail"]), (413, "Image is larger than 50 megapixels"))
        encoder.image_queries.assert_not_called()

    def test_ordinary_picture_is_searched(self):
        with patch("backend.app.api.search.encoder") as encoder, patch("backend.app.api.search._nearest", return_value=[]):
            self.assertEqual(self.upload((640, 480)).status_code, 200)
        self.assertEqual(encoder.image_queries.call_args[0][0][0].mode, "RGB")

    def test_refine_is_off(self):
        with patch("backend.app.api.trake.trake_service") as service:
            response = self.client.post("/api/trake/search", json={"events": ["a", "b"], "refine": True})
        self.assertEqual(response.status_code, 403)
        service.search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
