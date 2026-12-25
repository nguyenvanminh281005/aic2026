"""Safe lookup of videos and keyframes on disk.

Identifiers coming from requests are validated against strict patterns before
they are used to build a path or a database filter.
"""

import json
import math
import re
from datetime import datetime
from functools import cached_property, lru_cache
from pathlib import Path

from backend.app.core.config import settings
from backend.app.core.video import probe

VIDEO_ID_PATTERN = r"^[A-Z]\d{2}_V\d{3}$"
FRAME_ID_PATTERN = r"^[A-Z]\d{2}_V\d{3}_frame_\d{1,8}$"


def make_frame_id(video_id: str, frame_idx: int) -> str:
    return f"{video_id}_frame_{frame_idx:06d}"


def parse_frame_id(frame_id: str) -> tuple[str, int]:
    if not re.match(FRAME_ID_PATTERN, frame_id):
        raise ValueError(f"Invalid frame id: {frame_id!r}")
    video_id, frame_idx = frame_id.split("_frame_")
    return video_id, int(frame_idx)


class VideoLibrary:
    def __init__(self, data_dir: Path, keyframe_dir: Path):
        self.data_dir = data_dir
        self.keyframe_dir = keyframe_dir

    @cached_property
    def videos(self) -> dict[str, Path]:
        """All videos under data_dir/Videos_*. Scanned once; restart to pick up new files."""
        return {
            path.stem: path
            for path in sorted(self.data_dir.glob("Videos_*/**/*.mp4"))
            if re.match(VIDEO_ID_PATTERN, path.stem)
        }

    def video_path(self, video_id: str) -> Path | None:
        return self.videos.get(video_id)

    @lru_cache(maxsize=1024)
    def result_info(self, video_id: str) -> tuple[str | None, float | None]:
        """Display label and timeline length from the optional local media-info files."""
        if not re.fullmatch(VIDEO_ID_PATTERN, video_id):
            return None, None
        path = self.data_dir / "media-info" / f"{video_id}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, None
        if not isinstance(data, dict):
            return None, None
        length = data.get("length")
        if type(length) not in (float, int) or not 0 < length < math.inf:
            length = None
        title = data.get("title")
        if not isinstance(title, str):
            return None, length
        title = " ".join(title.partition("#")[0].split())
        # Evening broadcasts can be uploaded the following day.
        news = re.match(r"^(60 Giây (?:Sáng|Chiều)) - Ngày (\d{8})\b", title)
        if news:
            try:
                date = datetime.strptime(news[2], "%d%m%Y")
                return f"{news[1]} · {date:%d/%m/%Y}", length
            except ValueError:
                pass
        published = data.get("publish_date")
        if isinstance(published, str) and re.fullmatch(r"\d{2}/\d{2}/\d{4}", published):
            title = f"{title} · Đăng {published}" if title else f"Đăng {published}"
        return title or None, length

    def size(self, groups: list[str]) -> dict:
        """How many videos of these groups can be played, and their total length where it is known."""
        videos = [video_id for video_id in self.videos if video_id.split("_")[0] in groups]
        seconds = sum(self.result_info(video_id)[1] or 0 for video_id in videos)
        return {"videos": len(videos), "hours": round(seconds / 3600)}

    def keyframe_path(self, frame_id: str) -> Path | None:
        try:
            video_id, _ = parse_frame_id(frame_id)
        except ValueError:
            return None
        path = self.keyframe_dir / video_id / f"{frame_id}.jpg"
        return path if path.is_file() else None


def video_metadata(path: Path) -> dict:
    info = probe(path)
    return {
        "fps": round(info.fps, 4),
        "duration": round(info.duration, 3),
        "width": info.width,
        "height": info.height,
        "frame_count": info.frame_count,
    }


def video_fps(path: Path) -> float:
    return probe(path).fps


library = VideoLibrary(settings.DATA_DIR, settings.keyframe_dir)
