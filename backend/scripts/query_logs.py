#!/usr/bin/env python3
"""Search the request logs written by backend/app/core/request_log.py. Standard library only.

    python3 backend/scripts/query_logs.py                      # today
    python3 backend/scripts/query_logs.py --day 2026-12-08     # one day
    python3 backend/scripts/query_logs.py --last 7d --stats    # who, from where, what, last week
    python3 backend/scripts/query_logs.py --from 2026-12-01 --to 2026-12-07 --city "ho chi minh"
    python3 backend/scripts/query_logs.py --last 30d --grep "xe cứu thương"   # any field, accents optional
    python3 backend/scripts/query_logs.py --ip 113.161.1.2 --last 90d
    python3 backend/scripts/query_logs.py --last 2h --json | jq .   # raw lines
    python3 backend/scripts/query_logs.py --last 30d --csv > requests.csv  # for Excel

Text filters ignore case and Vietnamese accents ("ha noi" finds "Hà Nội").
"""

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "logs" / "requests"
ZONE = ZoneInfo("Asia/Ho_Chi_Minh")
CSV_COLUMNS = [
    "ts", "event", "status", "duration_ms", "ip", "country", "region", "city",
    "latitude", "longitude", "what", "result_count", "user_agent", "path", "request_id",
]


def fold(text) -> str:
    """Lowercase without accents, so "Hồ Chí Minh" == "ho chi minh"."""
    text = unicodedata.normalize("NFD", str(text).replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if unicodedata.category(c) != "Mn").lower()


def parse_time(value: str, end: bool = False) -> datetime:
    """A day (2026-12-08) or a time (2026-12-08T14:30) in local time."""
    moment = datetime.fromisoformat(value)
    if len(value) <= 10 and end:
        moment += timedelta(days=1)
    return moment if moment.tzinfo else moment.replace(tzinfo=ZONE)


def parse_span(value: str) -> timedelta:
    match = re.fullmatch(r"(\d+)\s*([mhdw])", value.strip().lower())
    if not match:
        raise argparse.ArgumentTypeError("use e.g. 30m, 2h, 7d or 4w")
    unit = {"m": "minutes", "h": "hours", "d": "days", "w": "weeks"}[match[2]]
    return timedelta(**{unit: int(match[1])})


def what(record: dict) -> str:
    """One line for what the request asked."""
    params = record.get("params") or {}
    event = record.get("event") or ""
    if event == "search.text":
        parts = [params.get("query", "")]
        parts += [f"{key}:{params[key]}" for key in ("ocr", "asr") if params.get(key)]
        return " | ".join(part for part in parts if part)
    if event == "search.trake":
        return " → ".join(params.get("events", []))
    if event == "search.image":
        return f"{params.get('filename')} ({params.get('bytes', 0) // 1024} KB, {str(params.get('sha256', ''))[:10]})"
    if params:
        return ", ".join(f"{key}={value}" for key, value in params.items() if key != "top_k")
    return record.get("path", "") + (f"?{record['query_string']}" if record.get("query_string") else "")


def place(record: dict) -> str:
    parts = [record.get("city"), record.get("region"), record.get("country")]
    return ", ".join(str(part) for part in parts if part) or "?"


def read(directory: Path, start: datetime, end: datetime):
    day = start.astimezone(ZONE).date()
    last = end.astimezone(ZONE).date()
    while day <= last:
        path = directory / f"{day.isoformat()}.jsonl"
        if path.is_file():
            with open(path, encoding="utf-8") as file:
                for number, line in enumerate(file, 1):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        print(f"skipped bad line {path.name}:{number}", file=sys.stderr)
                        continue
                    if start <= datetime.fromisoformat(record["ts"]) < end:
                        yield record
        day += timedelta(days=1)


def matches(record: dict, args) -> bool:
    if args.ip and not str(record.get("ip", "")).startswith(args.ip):
        return False
    for key in ("city", "country", "region"):
        wanted = getattr(args, key)
        if wanted and fold(wanted) not in fold(record.get(key, "")):
            return False
    if args.event and not str(record.get("event") or "").startswith(args.event):
        return False
    if args.status:
        status = str(record.get("status", ""))
        if not (status == args.status or (args.status.endswith("xx") and status[:1] == args.status[:1])):
            return False
    if args.grep and fold(args.grep) not in fold(json.dumps(record, ensure_ascii=False)):
        return False
    return True


def print_table(records: list[dict]) -> None:
    ip_width = max((len(str(record.get("ip", "?"))) for record in records), default=15)
    for record in records:
        ts = datetime.fromisoformat(record["ts"]).astimezone(ZONE).strftime("%Y-%m-%d %H:%M:%S")
        event = record.get("event") or record.get("method", "")
        print(
            f"{ts}  {str(record.get('ip', '?')):<{ip_width}}  {place(record)[:40]:<40}  {event:<14} "
            f"{record.get('status', ''):>3} {record.get('duration_ms', 0):>7.0f}ms  {what(record)}"
        )
    print(f"\n{len(records)} requests", file=sys.stderr)


def print_stats(records: list[dict], top: int) -> None:
    def section(title: str, counter: Counter):
        print(f"\n{title}")
        for key, count in counter.most_common(top):
            print(f"  {count:>6}  {key}")

    print(f"{len(records)} requests, {len({r.get('ip') for r in records})} distinct IPs")
    section("Per day", Counter(r["ts"][:10] for r in records))
    section("Per event", Counter(r.get("event") or r.get("path") for r in records))
    places = {}
    for record in records:
        places.setdefault(record.get("ip"), place(record))
    section("Top IPs", Counter(f"{r.get('ip')}  ({places[r.get('ip')]})" for r in records))
    section("Top places", Counter(place(r) for r in records))
    searches = [r for r in records if str(r.get("event", "")).startswith("search.")]
    section("Top searches", Counter(what(r) for r in searches))
    section("Errors", Counter(f"{r.get('status')} {r.get('path')}" for r in records if r.get("status", 0) >= 400))
    durations = sorted(r["duration_ms"] for r in searches if "duration_ms" in r)
    if durations:
        p50, p95 = durations[len(durations) // 2], durations[min(len(durations) - 1, int(len(durations) * 0.95))]
        print(f"\nSearch latency: p50 {p50:.0f} ms, p95 {p95:.0f} ms")


def print_csv(records: list[dict]) -> None:
    writer = csv.DictWriter(sys.stdout, CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for record in records:
        row = dict(record, what=what(record), result_count=(record.get("result") or {}).get("count"))
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    when = parser.add_argument_group("when (default: today)")
    when.add_argument("--day", help="one day, e.g. 2026-12-08, or 'yesterday'")
    when.add_argument("--from", dest="start", help="from this day or time, e.g. 2026-12-01 or 2026-12-01T08:00")
    when.add_argument("--to", dest="end", help="up to this day (inclusive) or time")
    when.add_argument("--last", type=parse_span, help="the last 30m, 2h, 7d, 4w")
    who = parser.add_argument_group("filters")
    who.add_argument("--ip", help="IP or prefix, e.g. 113.161.")
    who.add_argument("--city")
    who.add_argument("--region")
    who.add_argument("--country", help="two letters, e.g. VN")
    who.add_argument("--event", help="search.text, search.image, search.similar, search.trake, video.open, or a prefix: search")
    who.add_argument("--status", help="200, 404, or 4xx / 5xx")
    who.add_argument("--grep", help="text anywhere in the record: the prompt, a video id, a browser...")
    out = parser.add_argument_group("output (default: a table)")
    out.add_argument("--stats", action="store_true", help="counts per day, event, IP, place, top searches")
    out.add_argument("--json", action="store_true", help="the raw JSON lines, e.g. for jq")
    out.add_argument("--csv", action="store_true", help="CSV for Excel / Google Sheets")
    out.add_argument("--top", type=int, default=15, help="rows per --stats section")
    out.add_argument("--dir", type=Path, default=DEFAULT_DIR, help=f"log folder (default {DEFAULT_DIR})")
    args = parser.parse_args()

    now = datetime.now(ZONE)
    if args.last:
        start, end = now - args.last, now
    elif args.start or args.end:
        start = parse_time(args.start) if args.start else datetime(2000, 1, 1, tzinfo=ZONE)
        end = parse_time(args.end, end=True) if args.end else now + timedelta(seconds=1)
        if not args.start:
            oldest = min((p.stem for p in args.dir.glob("????-??-??.jsonl")), default=None)
            start = parse_time(oldest) if oldest else end
    else:
        day = args.day or "today"
        day = {"today": now.date(), "yesterday": now.date() - timedelta(days=1)}.get(day) or date.fromisoformat(day)
        start = datetime.combine(day, datetime.min.time(), ZONE)
        end = start + timedelta(days=1)

    if not args.dir.is_dir():
        sys.exit(f"No logs at {args.dir} yet.")
    records = [record for record in read(args.dir, start, end) if matches(record, args)]

    if args.json:
        for record in records:
            print(json.dumps(record, ensure_ascii=False))
    elif args.csv:
        print_csv(records)
    elif args.stats:
        print_stats(records, args.top)
    else:
        print_table(records)


if __name__ == "__main__":
    main()
