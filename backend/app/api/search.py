"""Retrieval endpoints. They are plain functions so FastAPI runs them off the event loop."""

import hashlib
import io

from fastapi import APIRouter, File, HTTPException, Path, Query, Request, UploadFile
from PIL import Image

from backend.app.core.config import settings
from backend.app.core.library import FRAME_ID_PATTERN, VIDEO_ID_PATTERN, library
from backend.app.core.request_log import note
from backend.app.db.vector_store import vector_store
from backend.app.schemas import DEFAULT_TOP_K, MAX_TOP_K, Frame, PromptReading, TextSearch, TextSearchResult
from backend.app.services.diacritics import prompt_reader
from backend.app.services.examples import examples
from backend.app.services.fusion import encoder
from backend.app.services.retrieval import prompt_chunks, retrieval
from backend.app.services.translation import is_vietnamese, translator

router = APIRouter(tags=["search"])

TopK = Query(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)


def _nearest(vector, top_k: int) -> list[Frame]:
    return [Frame.from_row(row) for row in vector_store.search([vector], top_k)[0]]


def _summary(frames: list[Frame]) -> dict:
    """What the user got back: the count and the first few frames."""
    return {
        "count": len(frames),
        "top": [frame.frame_id for frame in frames[:5]],
        "top_score": round(frames[0].score, 4) if frames and frames[0].score is not None else None,
    }


def answer_text(params: TextSearch) -> TextSearchResult:
    prompt = prompt_reader.read(params.query, params.as_typed)
    rows = retrieval.search(prompt.text, params.ocr, params.asr, params.top_k)
    frames = [Frame.from_row(row) for row in rows]
    reading = PromptReading(searched=prompt.text, restored=prompt.restored, suggestions=list(prompt.suggestions))
    if translator and is_vietnamese(prompt.text):
        chunks = prompt_chunks(prompt.text)
        vietnamese = [chunk for chunk in chunks if is_vietnamese(chunk)]
        translated = iter(translator.translate(vietnamese))  # cached by the search above
        reading.translation = " ".join(next(translated) if is_vietnamese(chunk) else chunk for chunk in chunks)
    return TextSearchResult(frames=frames, reading=reading)


@router.post("/search/text")
def search_by_text(params: TextSearch, request: Request) -> TextSearchResult:
    note(request, "search.text", params=params.model_dump(exclude_defaults=True) | {"top_k": params.top_k})
    stored = examples.answer(params)
    result = stored or answer_text(params)
    summary = _summary(result.frames) | result.reading.model_dump(exclude_defaults=True, exclude={"searched"})
    # Clicks on a sample prompt say nothing about what visitors look for.
    note(request, "search.text", result=summary | ({"example": True} if stored else {}))
    return result


@router.get("/examples")
def sample_prompts() -> dict:
    """What the start page shows: the size of the collection and prompts to try."""
    return {**library.size(settings.video_groups), "examples": examples.cards()}


@router.post("/search/image")
def search_by_image(request: Request, file: UploadFile = File(...), top_k: int = TopK) -> list[Frame]:
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    contents = file.file.read(limit + 1)
    note(
        request,
        "search.image",
        params={
            "filename": file.filename,
            "content_type": file.content_type,
            "bytes": len(contents),
            # Same picture uploaded twice -> same hash.
            "sha256": hashlib.sha256(contents).hexdigest(),
            "top_k": top_k,
        },
    )
    if len(contents) > limit:
        raise HTTPException(413, f"Image is larger than {settings.MAX_UPLOAD_MB} MB")
    try:
        image = Image.open(io.BytesIO(contents))  # reads the header only
        megapixels = image.width * image.height / 1e6
        if megapixels <= settings.MAX_IMAGE_MEGAPIXELS:
            image = image.convert("RGB")
    except Image.DecompressionBombError:  # Pillow refuses to open it at all
        megapixels = float("inf")
    except Exception as exc:
        raise HTTPException(400, "The uploaded file is not a readable image") from exc
    if megapixels > settings.MAX_IMAGE_MEGAPIXELS:
        raise HTTPException(413, f"Image is larger than {settings.MAX_IMAGE_MEGAPIXELS:g} megapixels")
    frames = _nearest(encoder.image_queries([image])[0], top_k)
    note(request, "search.image", result=_summary(frames))
    return frames


@router.get("/frames/{frame_id}/similar")
def search_similar(
    request: Request, frame_id: str = Path(pattern=FRAME_ID_PATTERN), top_k: int = TopK
) -> list[Frame]:
    note(request, "search.similar", params={"frame_id": frame_id, "top_k": top_k})
    vector = vector_store.embedding_of(frame_id)
    if vector is None:
        raise HTTPException(404, "Frame is not indexed")
    frames = _nearest(encoder.keyframe_queries(vector)[0], top_k)
    note(request, "search.similar", result=_summary(frames))
    return frames


@router.get("/videos/{video_id}/frames")
def video_frames(request: Request, video_id: str = Path(pattern=VIDEO_ID_PATTERN)) -> list[Frame]:
    note(request, "video.open", params={"video_id": video_id})
    return [Frame.from_row(row) for row in vector_store.video_frames(video_id)]
