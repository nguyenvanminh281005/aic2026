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
    import anyio
    file_size = os.path.getsize(file_path)
    range_header = request.headers.get("range")
    
    if not range_header:
        # Stream the full file in chunks asynchronously
        async def file_iterator():
            async with await anyio.open_file(file_path, "rb") as f:
                while True:
                    chunk = await f.read(1024 * 1024)
                    if not chunk:
                        break
                    yield chunk
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
        }
        return StreamingResponse(file_iterator(), headers=headers, media_type=media_type)
        
    try:
        range_str = range_header.replace("bytes=", "").strip()
        start_str, end_str = range_str.split("-")
        if start_str == "":
            # Suffix range, e.g. "bytes=-500000" means "the last 500000 bytes".
            suffix_length = int(end_str)
            start = max(0, file_size - suffix_length)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid range header")
        
    start = max(0, start)
    end = min(file_size - 1, end)
    
    # Limit the chunk size to prevent hanging connections and blocking the browser
    # Send a maximum of 5 MB per request. The browser will automatically request the next chunk.
    MAX_CHUNK_SIZE = 5 * 1024 * 1024 # 5 MB
    if (end - start + 1) > MAX_CHUNK_SIZE:
        end = start + MAX_CHUNK_SIZE - 1
    
    if start > end:
        raise HTTPException(status_code=416, detail="Requested range not satisfiable")
        
    chunk_size = end - start + 1
    
    async def chunk_generator():
        async with await anyio.open_file(file_path, "rb") as f:
            await f.seek(start)
            bytes_left = chunk_size
            while bytes_left > 0:
                to_read = min(1024 * 1024, bytes_left)
                data = await f.read(to_read)
                if not data:
                    break
                yield data
                bytes_left -= len(data)
                
    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_size),
        "Content-Type": media_type,
    }
    
    return StreamingResponse(chunk_generator(), status_code=206, headers=headers, media_type=media_type)

@router.get("/frames/{filename}")
async def get_frame_image(filename: str):
    """
    Serve a frame image from the configured FRAME_DIR.
    """
    if not filename.endswith(".jpg"):
        filename += ".jpg"

    # Extract video name (e.g., L30_V083 from L30_V083_frame_002173)
    video_name = filename.split("_frame_")[0]
    
    # Path is FRAME_DIR / video_name / filename
    path = os.path.join(settings.FRAME_DIR, video_name, filename)
    
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Frame image not found")
        
    return FileResponse(path)


@router.get("/video-frame/{video_id}/{frame_idx}")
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
async def get_video_file(filename: str, request: Request):
    """
    Serve a video file with HTTP Range requests support.
    """
    video_path = resolve_video_path(filename)
    
    if video_path and os.path.exists(video_path):
        return range_requests_response(request, video_path)

    raise HTTPException(status_code=404, detail="Video file not found")
