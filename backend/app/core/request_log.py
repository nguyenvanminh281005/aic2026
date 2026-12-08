"""Who asked for what: one JSON line per API request, in one file per day.

    logs/requests/2026-12-08.jsonl   (days in REQUEST_LOG_TIMEZONE)

Every line is a flat object with the same keys, so a day is found by its file name and
anything else with backend/scripts/query_logs.py, grep or jq:

    {"ts": "2026-12-08T14:03:11.532+07:00", "request_id": "…", "event": "search.text",
     "status": 200, "duration_ms": 312.4, "method": "POST", "path": "/api/search/text",
     "ip": "113.161.x.x", "country": "VN", "region": "Ho Chi Minh", "city": "Ho Chi Minh City",
     "latitude": 10.82, "longitude": 106.63, "timezone": "Asia/Ho_Chi_Minh",
     "user_agent": "…", "referer": "…", "cf_ray": "…",
     "params": {"query": "…", "top_k": 100}, "result": {"count": 100, "top": ["L22_V002_frame_014591", …]}}

The client and its location come from the headers Cloudflare adds in front of the tunnel.
Country is always there; city, region and coordinates only once the managed
transform "Add visitor location headers" is on. They locate the client's ISP, not a street.
Image and video fetches are not logged: one search loads a hundred thumbnails.
"""

import json
import re
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger
from starlette.requests import Request

from backend.app.core.config import settings

# Media, which a single search fetches in bulk, and the health probe run every 30 s.
QUIET_PATHS = re.compile(
    r"^/api/(health$|frames/[^/]+\.jpg$|videos/[^/]+/(stream|metadata|frames/[^/]+\.jpg)$)"
)

# Cloudflare request header -> log key. The location ones need the managed transform.
LOCATION_HEADERS = {
    "cf-ipcountry": "country",
    "cf-region": "region",
    "cf-region-code": "region_code",
    "cf-ipcity": "city",
    "cf-iplatitude": "latitude",
    "cf-iplongitude": "longitude",
    "cf-timezone": "timezone",
    "cf-ipcontinent": "continent",
}
NUMERIC = {"latitude", "longitude"}


def note(request: Request, event: str, **fields) -> None:
    """Called by an endpoint to name what the request did and attach its parameters and result."""
    record = request.scope.setdefault("state", {}).setdefault("log", {})
    record["event"] = event
    record.update({key: value for key, value in fields.items() if value is not None})


def _header(headers: dict[str, str], name: str) -> str | None:
    value = headers.get(name)
    if not value:
        return None
    # HTTP headers arrive as latin-1; Cloudflare sends city names as UTF-8 bytes.
    try:
        return value.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return value


def client_info(headers: dict[str, str], peer: str | None) -> dict:
    forwarded = (headers.get("x-forwarded-for") or "").split(",")[0].strip()
    info = {"ip": headers.get("cf-connecting-ip") or forwarded or peer}
    for header, key in LOCATION_HEADERS.items():
        value = _header(headers, header)
        if value is None or value == "XX":  # XX: Cloudflare could not locate the IP
            continue
        if key in NUMERIC:
            try:
                value = float(value)
            except ValueError:
                continue
        info[key] = value
    info["user_agent"] = _header(headers, "user-agent")
    info["referer"] = _header(headers, "referer")
    info["cf_ray"] = headers.get("cf-ray")
    return info


class RequestLog:
    def __init__(self, directory: Path | None, timezone: str, retention_days: int):
        self.directory = directory
        self.zone = ZoneInfo(timezone)
        self.retention_days = retention_days
        self._lock = threading.Lock()
        self._pruned_on = None

    def now(self) -> datetime:
        return datetime.now(self.zone)

    def write(self, record: dict) -> None:
        if self.directory is None:
            return
        day = record["ts"][:10]
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        try:
            with self._lock:
                self.directory.mkdir(parents=True, exist_ok=True)
                with open(self.directory / f"{day}.jsonl", "a", encoding="utf-8") as file:
                    file.write(line)
                if self._pruned_on != day:
                    self._pruned_on = day
                    self._prune(day)
        except OSError as exc:
            logger.warning(f"Request log not written: {exc}")

    def _prune(self, today: str) -> None:
        if self.retention_days <= 0:
            return
        cutoff = (datetime.fromisoformat(today) - timedelta(days=self.retention_days)).date().isoformat()
        for path in self.directory.glob("????-??-??.jsonl"):
            if path.stem < cutoff:
                path.unlink(missing_ok=True)
                logger.info(f"Deleted request log {path.name} (older than {self.retention_days} days)")


request_log = RequestLog(
    settings.REQUEST_LOG_DIR if settings.REQUEST_LOG else None,
    settings.REQUEST_LOG_TIMEZONE,
    settings.REQUEST_LOG_RETENTION_DAYS,
)


class RequestLogMiddleware:
    """Plain ASGI middleware, so video streams pass through untouched."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or QUIET_PATHS.match(scope["path"]):
            await self.app(scope, receive, send)
            return

        started_at = request_log.now()
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:16]
        state = scope.setdefault("state", {})
        status = 500

        async def send_with_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-request-id", request_id.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope["headers"]}
            details = state.get("log", {})
            peer = scope.get("client")
            record = {
                "ts": started_at.isoformat(timespec="milliseconds"),
                "request_id": request_id,
                "event": details.pop("event", None),
                "status": status,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                "method": scope["method"],
                "path": scope["path"],
                "query_string": scope.get("query_string", b"").decode("latin-1") or None,
                **client_info(headers, peer[0] if peer else None),
                **details,
            }
            request_log.write({key: value for key, value in record.items() if value is not None})
