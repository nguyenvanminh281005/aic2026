"""Safe lookup of videos and keyframes on disk.

Identifiers coming from requests are validated against strict patterns before
they are used to build a path or a database filter.
"""

import re
from functools import cached_property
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
