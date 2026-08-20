import io
import os
import threading
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image
from backend.app.core.config import settings
from backend.app.core.path_utils import resolve_video_path

router = APIRouter()

_video_reader_lock = threading.Lock()


@lru_cache(maxsize=8)
def _cached_video_reader(video_path: str):
    import decord

    return decord.VideoReader(video_path, ctx=decord.cpu(0), num_threads=2)


def range_requests_response(request: Request, file_path: str, media_type: str = "video/mp4"):
    """
    High-performance HTTP Range Requests response with Cloudflare and browser caching support.
    """
    import anyio

    file_size = os.path.getsize(file_path)
    range_header = request.headers.get("range")

    common_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "public, max-age=86400, stale-while-revalidate=604800",
    }

    # Handle HEAD request
    if request.method == "HEAD":
        headers = {
            **common_headers,
            "Content-Length": str(file_size),
            "Content-Type": media_type,
        }
        return Response(status_code=200, headers=headers, media_type=media_type)

    CHUNK_BUFFER_SIZE = 256 * 1024  # 256 KB streaming buffer
    # Max response slice for open-ended ranges (e.g. "bytes=1000-"). Traffic is
    # HTTP/2 through Cloudflare, which multiplexes many streams over one
    # connection, so there's no need to slice tightly just to free up a
    # browser socket. A larger slice means far fewer round-trips during
    # normal playback (each round-trip pays the full Cloudflare + tunnel
    # latency), while still bounding how long any single stream can run.
    MAX_CHUNK_SLICE = 64 * 1024 * 1024  # 64 MB

    # Full file streaming (no Range header)
    if not range_header:
        async def full_file_iterator():
            async with await anyio.open_file(file_path, "rb") as f:
                while True:
                    if await request.is_disconnected():
                        break
                    chunk = await f.read(CHUNK_BUFFER_SIZE)
                    if not chunk:
                        break
                    yield chunk

        headers = {
            **common_headers,
            "Content-Length": str(file_size),
            "Content-Type": media_type,
        }
        return StreamingResponse(full_file_iterator(), status_code=200, headers=headers, media_type=media_type)

    # Parse Range Header (e.g. "bytes=0-", "bytes=1000-2000", "bytes=-500000")
    try:
        range_str = range_header.replace("bytes=", "").strip()
        if "," in range_str:
            range_str = range_str.split(",")[0].strip()

        start_str, end_str = range_str.split("-", 1)

        if start_str == "":
            # Suffix range: e.g. "bytes=-500000" (the last 500000 bytes)
            suffix_len = int(end_str)
            if suffix_len <= 0:
                raise ValueError("Suffix length must be positive")
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_str)
            if end_str != "":
                end = int(end_str)
            else:
                # Open-ended range (bytes=N-): limit to 8MB slice so HTTP connection completes and frees socket pool
                end = min(start + MAX_CHUNK_SLICE - 1, file_size - 1)

    except (ValueError, IndexError):
        headers = {
            **common_headers,
            "Content-Range": f"bytes */{file_size}",
        }
        return Response(status_code=416, headers=headers, content="Requested range not satisfiable")

    if start >= file_size or start < 0 or start > end:
        headers = {
            **common_headers,
            "Content-Range": f"bytes */{file_size}",
        }
        return Response(status_code=416, headers=headers, content="Requested range not satisfiable")

    end = min(end, file_size - 1)
    content_length = end - start + 1

    async def range_stream_generator():
        async with await anyio.open_file(file_path, "rb") as f:
            await f.seek(start)
            bytes_remaining = content_length
            while bytes_remaining > 0:
                if await request.is_disconnected():
                    break
                read_size = min(CHUNK_BUFFER_SIZE, bytes_remaining)
                data = await f.read(read_size)
                if not data:
                    break
                yield data
                bytes_remaining -= len(data)

    headers = {
        **common_headers,
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Content-Length": str(content_length),
        "Content-Type": media_type,
    }

    return StreamingResponse(range_stream_generator(), status_code=206, headers=headers, media_type=media_type)


@router.get("/frames/{filename}")
@router.head("/frames/{filename}")
async def get_frame_image(filename: str):
    """
    Serve a frame image from the configured FRAME_DIR with long-term caching.
    """
    if not (filename.endswith(".jpg") or filename.endswith(".png") or filename.endswith(".webp")):
        filename += ".jpg"

    # Extract video name (e.g., L30_V083 from L30_V083_frame_002173)
    video_name = filename.split("_frame_")[0]
    
    # Path is FRAME_DIR / video_name / filename
    path = os.path.join(settings.FRAME_DIR, video_name, filename)
    
    if not os.path.isfile(path):
        # Fallback 1: flat directory
        fallback = os.path.join(settings.FRAME_DIR, filename)
        if os.path.isfile(fallback):
            path = fallback
        else:
            raise HTTPException(status_code=404, detail=f"Frame image not found: {filename}")
        
    return FileResponse(
        path,
        headers={
            "Cache-Control": "public, max-age=31536000, immutable",
            "Accept-Ranges": "bytes",
        }
    )


@router.get("/video-frame/{video_id}/{frame_idx}")
@router.head("/video-frame/{video_id}/{frame_idx}")
def get_video_frame(video_id: str, frame_idx: int):
    """Decode an exact source-video frame for TRAKE result inspection."""
    if frame_idx < 0:
        raise HTTPException(status_code=400, detail="frame_idx must be non-negative")

    video_path = resolve_video_path(f"{video_id}.mp4")
    if not video_path or not os.path.isfile(video_path):
        raise HTTPException(status_code=404, detail="Video not found")

    try:
        with _video_reader_lock:
            reader = _cached_video_reader(video_path)
            if frame_idx >= len(reader):
                raise HTTPException(status_code=404, detail="Frame is outside the video")
            frame = reader[frame_idx].asnumpy()
        image = Image.fromarray(frame).convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        return Response(
            content=buffer.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not decode frame: {exc}") from exc


@router.get("/videos/{filename}")
@router.head("/videos/{filename}")
async def get_video_file(filename: str, request: Request):
    """
    Serve a video file with HTTP Range requests support.
    """
    video_path = resolve_video_path(filename)
    
    if video_path and os.path.exists(video_path):
        return range_requests_response(request, video_path)

    raise HTTPException(status_code=404, detail="Video file not found")

