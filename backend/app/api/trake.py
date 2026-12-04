"""Ordered temporal event retrieval (TRAKE)."""

from fastapi import APIRouter

from backend.app.schemas import TrakeSearch
from backend.app.services.trake.service import trake_service

router = APIRouter(prefix="/trake", tags=["trake"])


@router.post("/search")
def search_trake(params: TrakeSearch):
    options = params.model_dump(exclude={"events"})
    options["top_videos"] = min(params.top_videos, params.candidate_videos)
    return trake_service.search(params.events, **options)
