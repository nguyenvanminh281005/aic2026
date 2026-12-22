"""Keeps one visitor, or a burst of them, from tying up the GPU and the server's memory.

Requests that need the GPU or decode video pass three checks:
  1. a budget per client that refills over time            -> 429 with Retry-After
  2. a cap on how many requests one client has in progress -> 429
  3. a queue: a few run at once, some wait                 -> 503 when it is full or too slow
TRAKE has its own running slot: it can take seconds, and must not hold up ordinary searches.
Request bodies are read here, before queueing, so a slow upload never holds a running slot,
and one that is too large is thrown away as it arrives.
"""

import asyncio
import ipaddress
import math
import re
import time
from collections import Counter

from starlette.responses import JSONResponse

from backend.app.core.config import settings
from backend.app.core.request_log import client_info

# Expensive endpoints: what one call takes from the client's budget, and where it queues.
RULES = (
    (re.compile(r"^/api/search/text$"), 1, "search"),
    (re.compile(r"^/api/search/image$"), 2, "search"),
    (re.compile(r"^/api/frames/[^/]+/similar$"), 1, "search"),
    (re.compile(r"^/api/trake/search$"), 5, "slow"),
    (re.compile(r"^/api/videos/[^/]+/frames/[^/]+\.jpg$"), 1, "slow"),
)
UPLOAD_PATH = "/api/search/image"
MAX_JSON_BYTES = 64 * 1024
MULTIPART_OVERHEAD = 64 * 1024
DRAIN_FACTOR = 5
BODY_TIMEOUT_SECONDS = 120
MAX_TRACKED_CLIENTS = 10_000


class BodyTooLarge(Exception):
    pass


class ClientGone(Exception):
    pass


def client_key(ip: str | None) -> str:
    """One IPv6 subscriber owns a whole /64, so its addresses share a budget."""
    try:
        address = ipaddress.ip_address(ip or "")
    except ValueError:
        return "unknown"
    if address.version == 6 and address.ipv4_mapped is None:
        return str(ipaddress.ip_network((address, 64), strict=False))
    return str(getattr(address, "ipv4_mapped", None) or address)


class Budget:
    """Token bucket per client: holds one minute's worth and refills steadily."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute = per_minute
        self._clock = clock
        self._clients: dict[str, tuple[float, float]] = {}  # key -> (tokens left, when)

    def spend(self, key: str, cost: int) -> float:
        """Takes `cost` and returns 0, or takes nothing and returns the seconds to wait."""
        if self.per_minute <= 0:
            return 0.0
        now = self._clock()
        rate = self.per_minute / 60
        tokens, since = self._clients.get(key, (self.per_minute, now))
        tokens = min(self.per_minute, tokens + (now - since) * rate)
        if tokens < cost:
            self._clients[key] = (tokens, now)
            return (cost - tokens) / rate
        self._clients[key] = (tokens - cost, now)
        if len(self._clients) > MAX_TRACKED_CLIENTS:
            # After a minute of silence a budget is full again, so forgetting it changes nothing.
            self._clients = {k: v for k, v in self._clients.items() if now - v[1] < 60}
        return 0.0


def refuse(status: int, detail: str, retry_after: float | None = None) -> JSONResponse:
    headers = {"Retry-After": str(max(1, math.ceil(retry_after)))} if retry_after is not None else None
    return JSONResponse({"detail": detail}, status_code=status, headers=headers)


async def read_body(scope, receive, limit: int) -> bytes:
    # Answering before the client has finished sending breaks the connection and hides the reason,
    # so a body that is moderately too large is still received, without keeping it.
    declared = dict(scope["headers"]).get(b"content-length", b"")
    if declared.isdigit() and int(declared) > limit * DRAIN_FACTOR:
        raise BodyTooLarge
    body = bytearray()
    received = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise ClientGone
        chunk = message.get("body", b"")
        received += len(chunk)
        if received <= limit:
            body += chunk
        else:
            body.clear()
        if received > limit * DRAIN_FACTOR:
            raise BodyTooLarge
        if not message.get("more_body"):
            if received > limit:
                raise BodyTooLarge
            return bytes(body)


def replay(body: bytes, receive):
    """An ASGI `receive` that hands over a body that was already read."""
    sent = False

    async def receive_again():
        nonlocal sent
        if sent:
            return await receive()
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return receive_again


class TrafficLimitMiddleware:
    """Plain ASGI middleware, so video streams pass through untouched."""

    def __init__(self, app, per_minute=None, per_client=None, running=None, waiting=None, wait_seconds=None):
        def setting(value, default):
            return default if value is None else value

        self.app = app
        self.budget = Budget(setting(per_minute, settings.RATE_LIMIT_PER_MINUTE))
        self.per_client = setting(per_client, settings.MAX_REQUESTS_PER_CLIENT)
        running = setting(running, settings.MAX_RUNNING_REQUESTS)
        self.capacity = running + setting(waiting, settings.MAX_WAITING_REQUESTS)
        self.wait_seconds = setting(wait_seconds, settings.MAX_WAIT_SECONDS)
        self._slots = {"search": asyncio.Semaphore(running), "slow": asyncio.Semaphore(1)}
        self._in_progress = Counter()

    async def __call__(self, scope, receive, send):
        rule = next((rule for rule in RULES if scope["type"] == "http" and rule[0].match(scope["path"])), None)
        if rule is None:
            await self.app(scope, receive, send)
            return

        _, cost, queue = rule
        headers = {name.decode("latin-1").lower(): value.decode("latin-1") for name, value in scope["headers"]}
        peer = scope.get("client")
        key = client_key(client_info(headers, peer[0] if peer else None)["ip"])

        if self._in_progress[key] >= self.per_client:
            await refuse(429, "Too many requests at the same time", 2)(scope, receive, send)
            return
        if self._in_progress.total() >= self.capacity:
            await refuse(503, "The server is busy", 5)(scope, receive, send)
            return
        wait = self.budget.spend(key, cost)
        if wait:
            await refuse(429, "Too many requests", wait)(scope, receive, send)
            return

        self._in_progress[key] += 1
        try:
            await self._run(scope, receive, send, self._slots[queue])
        finally:
            self._in_progress[key] -= 1
            if not self._in_progress[key]:
                del self._in_progress[key]

    async def _run(self, scope, receive, send, slots):
        upload = scope["path"] == UPLOAD_PATH
        limit = settings.MAX_UPLOAD_MB * 1024 * 1024 + MULTIPART_OVERHEAD if upload else MAX_JSON_BYTES
        try:
            body = await asyncio.wait_for(read_body(scope, receive, limit), BODY_TIMEOUT_SECONDS)
        except BodyTooLarge:
            detail = f"Image is larger than {settings.MAX_UPLOAD_MB} MB" if upload else "The request is too large"
            await refuse(413, detail)(scope, receive, send)
            return
        except TimeoutError:
            await refuse(408, "The upload took too long")(scope, receive, send)
            return
        except ClientGone:
            return

        try:
            await asyncio.wait_for(slots.acquire(), self.wait_seconds)
        except TimeoutError:
            await refuse(503, "The server is busy", 5)(scope, receive, send)
            return
        try:
            await self.app(scope, replay(body, receive), send)
        finally:
            slots.release()
