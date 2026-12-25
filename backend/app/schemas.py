from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.core.library import library, make_frame_id
from backend.app.services.headlines import headline_index
from backend.app.services.slides import slide_index

DEFAULT_TOP_K = 100
MAX_TOP_K = 200


class Frame(BaseModel):
    frame_id: str
    video_id: str
    frame_idx: int
    fps: float
    timestamp: float
    image_url: str
    score: float | None = None
    video_label: str | None = None
    video_duration: float | None = None
    # News story on screen around this keyframe, and whether the prompt matched it.
    headline: str | None = None
    headline_match: bool = False
    # Where playback should start: a slide is indexed by its last keyframe, but shown from its first.
    play_from: float | None = None

    @classmethod
    def from_row(cls, row: dict) -> "Frame":
        frame_id = row.get("frame_id") or make_frame_id(row["video_id"], row["frame_idx"])
        label, duration = library.result_info(row["video_id"])
        slide_start = slide_index.start_of(row["video_id"], row["frame_idx"])
        return cls(
            frame_id=frame_id,
            video_id=row["video_id"],
            video_label=label,
            video_duration=duration,
            frame_idx=row["frame_idx"],
            fps=row["fps"],
            timestamp=round(row["frame_idx"] / row["fps"], 3),
            image_url=f"/api/frames/{frame_id}.jpg",
            score=row.get("score"),
            headline=row.get("headline") or headline_index.title_at(row["video_id"], row["frame_idx"]),
            headline_match=row.get("headline_match", False),
            play_from=None if slide_start is None else round(slide_start / row["fps"], 3),
        )


class TextSearch(BaseModel):
    query: str = Field(default="", max_length=1000)
    ocr: str = Field(default="", max_length=200)
    asr: str = Field(default="", max_length=200)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    # Search the prompt exactly as typed, without putting missing Vietnamese accents back.
    as_typed: bool = False

    @field_validator("query", "ocr", "asr")
    @classmethod
    def strip(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def needs_some_text(self):
        if not (self.query or self.ocr or self.asr):
            raise ValueError("provide a query, ocr or asr text")
        return self


class PromptReading(BaseModel):
    """How the prompt was understood, so the user can see it and correct it."""

    searched: str
    # True when missing accents were put back and `searched` differs from what was typed.
    restored: bool = False
    # For prompts too short to rewrite safely: what they may have meant.
    suggestions: list[str] = []
    translation: str | None = None


class TextSearchResult(BaseModel):
    frames: list[Frame]
    reading: PromptReading


class VideoMetadata(BaseModel):
    fps: float
    duration: float
    width: int
    height: int
    frame_count: int


class TrakeSearch(BaseModel):
    events: list[str] = Field(min_length=2, max_length=8)
    initial_frames_per_event: int = Field(default=300, ge=20, le=1000)
    candidate_videos: int = Field(default=24, ge=1, le=100)
    top_videos: int = Field(default=6, ge=1, le=12)
    # Defaults chosen on data_aic/benchmarks (see scripts/eval_trake.py).
    lambda_per_second: float = Field(default=0.01, ge=0.0, le=1.0)
    calibrate_events: bool = True
    max_gap_seconds: float | None = Field(default=None, gt=0, le=3600)
    keyframe_alternatives: bool = True
    refine: bool = False
    refine_window_seconds: float = Field(default=5.0, ge=0.5, le=20.0)
    coarse_stride: int = Field(default=3, ge=1, le=30)
    refine_radius_frames: int = Field(default=12, ge=1, le=100)
    peaks_per_event: int = Field(default=3, ge=1, le=10)
    candidates_per_event: int = Field(default=8, ge=1, le=20)
    min_candidate_gap: int = Field(default=8, ge=1, le=100)
    max_answers: int = Field(default=100, ge=1, le=100)

    @field_validator("events")
    @classmethod
    def clean_events(cls, events: list[str]) -> list[str]:
        cleaned = [event.strip() for event in events if event.strip()]
        if len(cleaned) < 2:
            raise ValueError("at least two non-empty events are required")
        if any(len(event) > 500 for event in cleaned):
            raise ValueError("each event must be at most 500 characters")
        return cleaned
