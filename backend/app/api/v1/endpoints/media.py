import os
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from backend.app.core.config import settings
from backend.app.core.path_utils import resolve_video_path

router = APIRouter()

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
        range_str = range_header.replace("bytes=", "")
        start_str, end_str = range_str.split("-")
        start = int(start_str) if start_str else 0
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

@router.get("/videos/{filename}")
async def get_video_file(filename: str, request: Request):
    """
    Serve a video file with HTTP Range requests support.
    """
    video_path = resolve_video_path(filename)
    
    if video_path and os.path.exists(video_path):
        return range_requests_response(request, video_path)

    raise HTTPException(status_code=404, detail="Video file not found")