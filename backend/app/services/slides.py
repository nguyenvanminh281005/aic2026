"""Slides of lecture videos, found by the text on them.

`scripts/build_slides.py` reads one keyframe per slide into data_aic/text/slides.json, and only those keyframes are
indexed. Pictures of slides look alike, so for these videos the text decides: on 48 questions about lectures the right
video was in the first five 38 times by picture alone and 47 times with the text (data_aic/experiments/x20_slides).

Unlike headlines there is no minimum match. OCR loses many accented vowels ("rng đc dng" for "rừng đặc dụng"), so the
right slide often shares only a few terms with the prompt; a weak match adds little.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from backend.app.core.config import settings
from backend.app.services.bm25 import BM25, terms

MAX_SLIDES = 50


@dataclass(frozen=True)
class Slide:
    video_id: str
    frame: int  # the indexed keyframe, at the end of the slide when all its text is shown
    first_frame: int
    fps: float
    text: str


class SlideIndex:
    def __init__(self, slides: Sequence[Slide]):
        self.slides = list(slides)
        self._bm25 = BM25([slide.text for slide in self.slides])
        self._starts = {(slide.video_id, slide.frame): slide.first_frame for slide in self.slides}

    @classmethod
    def load(cls, path: Path, groups: Sequence[str]) -> "SlideIndex":
        if not path.is_file():
            return cls([])
        rows = [row for row in json.loads(path.read_text(encoding="utf-8")) if row["video_id"].split("_")[0] in groups]
        logger.info(f"{len(rows)} slides from {path}")
        return cls([Slide(**row) for row in rows])

    def search(self, prompt: str) -> list[tuple[Slide, float]]:
        """Best matching slides, each with the strength (0-1) of its match."""
        scores = self._bm25.scores(set(terms(prompt)))
        best = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:MAX_SLIDES]
        return [(self.slides[i], strength) for i, strength in best]

    def start_of(self, video_id: str, frame_idx: int) -> int | None:
        """First frame of the slide this keyframe stands for."""
        return self._starts.get((video_id, frame_idx))


slide_index = SlideIndex.load(settings.slides_path, settings.video_groups)
