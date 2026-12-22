"""Ordered temporal event retrieval (TRAKE)."""

from fastapi import APIRouter, HTTPException, Request

from backend.app.core.config import settings
from backend.app.core.request_log import note
from backend.app.schemas import TrakeSearch
from backend.app.services.diacritics import prompt_reader
from backend.app.services.trake.service import trake_service

router = APIRouter(prefix="/trake", tags=["trake"])


@router.post("/search")
def search_trake(params: TrakeSearch, request: Request):
    # Only the options the user changed, next to the events.
    note(request, "search.trake", params={"events": params.events, **params.model_dump(exclude={"events"}, exclude_defaults=True)})
    if params.refine and not settings.TRAKE_REFINE:
        raise HTTPException(403, "Refining frames from video is turned off on this server")
    options = params.model_dump(exclude={"events"})
    options["top_videos"] = min(params.top_videos, params.candidate_videos)
    response = trake_service.search([prompt_reader.read(event).text for event in params.events], **options)
    answers = response.get("answers", [])
    note(
        request,
        "search.trake",
        result={"count": len(answers), "top": [answer["csv_line"] for answer in answers[:3]]},
    )
    return response
