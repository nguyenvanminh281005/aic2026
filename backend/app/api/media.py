"""Keyframe images, video streaming and exact-frame decoding."""

import io

from fastapi import APIRouter, HTTPException, Path
from fastapi.responses import FileResponse, Response
from PIL import Image

from backend.app.core.library import FRAME_ID_PATTERN, VIDEO_ID_PATTERN, library, video_metadata
from backend.app.core.video import read_frame
from backend.app.schemas import VideoMetadata

router = APIRouter(tags=["media"])

VideoId = Path(pattern=VIDEO_ID_PATTERN)
IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}
DAILY = {"Cache-Control": "public, max-age=86400"}


class VideoResponse(FileResponse):
    """FileResponse already serves HTTP Range requests; larger chunks suit video."""

    chunk_size = 512 * 1024


def _video_path(video_id: str):
    path = library.video_path(video_id)
    if path is None:
        raise HTTPException(404, "Video not found")
    return path


@router.api_route("/frames/{frame_id}.jpg", methods=["GET", "HEAD"])
def keyframe(frame_id: str = Path(pattern=FRAME_ID_PATTERN)):
    path = library.keyframe_path(frame_id)
    if path is None:
        raise HTTPException(404, "Keyframe not found")
    return FileResponse(path, media_type="image/jpeg", headers=IMMUTABLE)


@router.api_route("/videos/{video_id}/stream", methods=["GET", "HEAD"])
def stream_video(video_id: str = VideoId):
    return VideoResponse(_video_path(video_id), media_type="video/mp4", headers=DAILY)


@router.get("/videos/{video_id}/metadata")
def metadata(video_id: str = VideoId) -> VideoMetadata:
    return VideoMetadata(**video_metadata(_video_path(video_id)))


@router.get("/videos/{video_id}/frames/{frame_idx}.jpg")
def exact_frame(video_id: str = VideoId, frame_idx: int = Path(ge=0)):
    frame = read_frame(_video_path(video_id), frame_idx)
    if frame is None:
        raise HTTPException(404, "Frame is outside the video")
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=88)
    return Response(buffer.getvalue(), media_type="image/jpeg", headers=DAILY)
