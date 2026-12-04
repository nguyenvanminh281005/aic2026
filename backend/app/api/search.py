"""Retrieval endpoints. They are plain functions so FastAPI runs them off the event loop."""

import io

from fastapi import APIRouter, File, HTTPException, Path, Query, UploadFile
from PIL import Image

from backend.app.core.config import settings
from backend.app.core.library import FRAME_ID_PATTERN, VIDEO_ID_PATTERN
from backend.app.db.vector_store import vector_store
from backend.app.schemas import DEFAULT_TOP_K, MAX_TOP_K, Frame, TextSearch
from backend.app.services.embedding import embedder
from backend.app.services.retrieval import retrieval

router = APIRouter(tags=["search"])

TopK = Query(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)


def _nearest(vector, top_k: int) -> list[Frame]:
    return [Frame.from_row(row) for row in vector_store.search([vector], top_k)[0]]


@router.post("/search/text")
def search_by_text(params: TextSearch) -> list[Frame]:
    rows = retrieval.search(params.query, params.ocr, params.asr, params.top_k)
    return [Frame.from_row(row) for row in rows]


@router.post("/search/image")
def search_by_image(file: UploadFile = File(...), top_k: int = TopK) -> list[Frame]:
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    contents = file.file.read(limit + 1)
    if len(contents) > limit:
        raise HTTPException(413, f"Image is larger than {settings.MAX_UPLOAD_MB} MB")
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, "The uploaded file is not a readable image") from exc
    return _nearest(embedder.encode_images([image])[0], top_k)


@router.get("/frames/{frame_id}/similar")
def search_similar(frame_id: str = Path(pattern=FRAME_ID_PATTERN), top_k: int = TopK) -> list[Frame]:
    vector = vector_store.embedding_of(frame_id)
    if vector is None:
        raise HTTPException(404, "Frame is not indexed")
    import numpy as np

    return _nearest(np.asarray(vector, dtype=np.float32), top_k)


@router.get("/videos/{video_id}/frames")
def video_frames(video_id: str = Path(pattern=VIDEO_ID_PATTERN)) -> list[Frame]:
    return [Frame.from_row(row) for row in vector_store.video_frames(video_id)]
