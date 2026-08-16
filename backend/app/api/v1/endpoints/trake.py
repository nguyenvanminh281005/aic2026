"""HTTP API for ordered temporal event retrieval (TRAKE)."""

from typing import List

from fastapi import APIRouter, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from backend.app.services.trake.service import trake_service


router = APIRouter()


class TrakeSearchParams(BaseModel):
    events: List[str]
    initial_frames_per_event: int = Field(default=300, ge=20, le=1000)
    candidate_videos: int = Field(default=24, ge=1, le=100)
    top_videos: int = Field(default=6, ge=1, le=12)
    lambda_per_second: float = Field(default=0.001, ge=0.0, le=1.0)
    refine: bool = True
    refine_window_seconds: float = Field(default=5.0, ge=0.5, le=20.0)
    coarse_stride: int = Field(default=3, ge=1, le=30)
    refine_radius_frames: int = Field(default=12, ge=1, le=100)
    peaks_per_event: int = Field(default=3, ge=1, le=10)
    candidates_per_event: int = Field(default=8, ge=1, le=20)
    min_candidate_gap: int = Field(default=8, ge=1, le=100)
    max_answers: int = Field(default=100, ge=1, le=100)


@router.post("/search")
def search_trake(params: TrakeSearchParams):
    events = [event.strip() for event in params.events if event.strip()]
    if not 2 <= len(events) <= 8:
        raise HTTPException(
            status_code=400,
            detail="TRAKE requires between 2 and 8 non-empty events",
        )

    try:
        return trake_service.search(
            events,
            initial_frames_per_event=params.initial_frames_per_event,
            candidate_videos=params.candidate_videos,
            top_videos=min(params.top_videos, params.candidate_videos),
            lambda_per_second=params.lambda_per_second,
            refine=params.refine,
            refine_window_seconds=params.refine_window_seconds,
            coarse_stride=params.coarse_stride,
            refine_radius_frames=params.refine_radius_frames,
            peaks_per_event=params.peaks_per_event,
            candidates_per_event=params.candidates_per_event,
            min_candidate_gap=params.min_candidate_gap,
            max_answers=params.max_answers,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(f"TRAKE search failed: {exc}")
        raise HTTPException(status_code=500, detail=f"TRAKE search failed: {exc}") from exc
