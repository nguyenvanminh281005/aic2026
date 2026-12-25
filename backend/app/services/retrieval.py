"""Prompt search with on-screen headlines and lecture slides, optionally fused with OCR and ASR text matches."""

from dataclasses import dataclass
from difflib import SequenceMatcher
from textwrap import wrap

import numpy as np

from backend.app.db.vector_store import like_pattern, vector_store
from backend.app.services.fusion import encoder
from backend.app.services.headlines import HeadlineIndex, headline_index
from backend.app.services.sentence_context import ContextIndex, context_index, sentences
from backend.app.services.slides import SlideIndex, slide_index

# Standard constant of reciprocal rank fusion.
RRF_K = 60
CANDIDATES_PER_RESULT = 5
# z-score points a fully matching headline adds to the keyframes of its story. 2, 3, 4 and 6 were compared on
# data_aic/experiments/x03_ocr: from 3 on nothing more is gained, and at 6 ordinary prompts start to lose.
HEADLINE_WEIGHT = 3.0
# Same for a slide whose text fully matches. Real matches are far from full: 0.06 to 0.35 on data_aic/experiments/x20_slides.
SLIDE_WEIGHT = 15.0


@dataclass(frozen=True)
class Lift:
    """Points added to the keyframes of one video between two frames, because of the text on screen."""

    video_id: str
    first_frame: int
    last_frame: int
    points: float
    shown: dict  # what the result tells the user about the match

    def covers(self, row: dict) -> bool:
        return self.video_id == row["video_id"] and self.first_frame <= row["frame_idx"] <= self.last_frame


def prompt_chunks(query: str) -> list[str]:
    """Keep existing prompts intact. Give the tail of longer ones its own encoder input."""
    if len(query) <= 500:
        return [query]
    # Short passages reduce truncation by the translator and the 32-token PE encoder.
    return wrap(" ".join(query.split()), width=96, break_on_hyphens=False)


def fuse(rankings: list[list[dict]], limit: int) -> list[dict]:
    """Reciprocal rank fusion of several ranked lists of frames."""
    scores: dict[str, float] = {}
    rows: dict[str, dict] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            frame_id = row["frame_id"]
            scores[frame_id] = scores.get(frame_id, 0.0) + 1.0 / (RRF_K + rank)
            rows.setdefault(frame_id, row)
    best = sorted(scores, key=lambda frame_id: (-scores[frame_id], frame_id))[:limit]
    return [{**rows[frame_id], "score": scores[frame_id]} for frame_id in best]


class Retrieval:
    def __init__(
        self,
        store=vector_store,
        embedder=encoder,
        headlines: HeadlineIndex = headline_index,
        context: ContextIndex | None = context_index,
        slides: SlideIndex = slide_index,
    ):
        self.store = store
        self.embedder = embedder
        self.headlines = headlines
        self.context = context
        self.slides = slides

    def _lifts(self, query: str, headline_weight: float) -> list[Lift]:
        """Best first within each kind. Headlines and slides belong to different videos, so they never compete."""
        headlines = [
            Lift(
                headline.video_id,
                *headline.frame_range,
                headline_weight * strength,
                {"headline": headline.title or None, "headline_match": True},
            )
            for headline, strength in self.headlines.search(query)
        ]
        slides = [
            Lift(slide.video_id, slide.frame, slide.frame, SLIDE_WEIGHT * strength, {})
            for slide, strength in self.slides.search(query)
        ]
        return headlines + slides

    def _prompt_ranking(self, query: str, limit: int) -> list[dict]:
        """Visual ranking, with the keyframes of matching headlines and slides lifted."""
        chunks = prompt_chunks(query)
        parts = sentences(query) if self.context is not None else []
        vectors = self.embedder.encode_texts([*chunks, *parts])
        vectors, by_sentence = vectors[: len(chunks)], vectors[len(chunks) :]
        # Milvus uses inner products. Averaging vectors averages their visual scores in one search.
        # A short final fragment should not count as much as a full passage.
        vector = vectors[0]
        if len(chunks) > 1:
            weights = np.array([len(chunk) for chunk in chunks], dtype=np.float32)
            vector = np.average(vectors, axis=0, weights=weights)
        if parts:
            return self._context_ranking(query, vector, by_sentence, limit)
        rows = {row["frame_id"]: row for row in self.store.search([vector], limit)[0]}
        lifts = self._lifts(query, HEADLINE_WEIGHT)
        if not lifts:
            return list(rows.values())
        ranges = [(lift.video_id, lift.first_frame, lift.last_frame) for lift in lifts]
        for row in self.store.search_ranges(vector, ranges):
            # Best first, so the first story that contains the frame is the one to credit.
            lift = next(lift for lift in lifts if lift.covers(row))
            rows[row["frame_id"]] = row | {"score": row["score"] + lift.points} | lift.shown
        return sorted(rows.values(), key=lambda row: (-row["score"], row["frame_id"]))[:limit]

    def _context_ranking(self, query: str, vector, by_sentence, limit: int) -> list[dict]:
        """Ranking of a prompt with several sentences.

        A headline speaks for the whole prompt, which is half the score: at full weight, stories with a similar
        headline pushed the right scene down.
        """
        lifts = self._lifts(query, HEADLINE_WEIGHT / 2)
        ranges = [(lift.video_id, lift.first_frame, lift.last_frame, lift.points) for lift in lifts]
        rows = self.context.search(vector, by_sentence, limit, ranges)
        for row in rows:
            if (position := row.pop("lift", None)) is not None:
                row |= lifts[position].shown
        return rows

    def _text_ranking(self, field: str, term: str, limit: int) -> list[dict]:
        rows = self.store.match_text(field, term, limit)
        pattern = like_pattern(term)
        return sorted(rows, key=lambda row: -SequenceMatcher(None, pattern, row[field]).ratio())

    def search(self, query: str, ocr: str, asr: str, top_k: int) -> list[dict]:
        """With only a prompt, scores are fused z-scores (services/fusion.py); with text filters, fused ranks."""
        if query and not (ocr or asr):
            return self._prompt_ranking(query, top_k)

        pool = top_k * CANDIDATES_PER_RESULT
        rankings = []
        if query:
            rankings.append(self._prompt_ranking(query, pool))
        for field, term in (("ocr_text", ocr), ("asr_text", asr)):
            if term:
                rankings.append(self._text_ranking(field, term, pool))
        return fuse(rankings, top_k)


retrieval = Retrieval()
