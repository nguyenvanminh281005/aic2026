import os
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from backend.app.core.config import settings
from backend.app.core.path_utils import resolve_video_path

router = APIRouter()

@router.get("/frames/{filename}")
async def get_frame_image(filename: str):
    """
    Serve a frame image from the configured FRAME_DIR.
    """
    # Ensure extension
    if not filename.endswith(".jpg"):
        filename += ".jpg"

    path = os.path.join(settings.FRAME_DIR, filename)
    
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Frame image not found")
        
    return FileResponse(path)

@router.get("/videos/{filename}")
async def get_video_file(filename: str):
    """
    Serve a video file using the shared path resolution logic.
    """
    video_path = resolve_video_path(filename)
    
    if video_path:
        return FileResponse(video_path)

    raise HTTPException(status_code=404, detail="Video file not found")