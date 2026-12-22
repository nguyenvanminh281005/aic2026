"""Prompt search with on-screen headlines, optionally fused with OCR and ASR text matches."""

from difflib import SequenceMatcher

from backend.app.db.vector_store import like_pattern, vector_store
from backend.app.services.fusion import encoder
from backend.app.services.headlines import HeadlineIndex, headline_index

# Standard constant of reciprocal rank fusion.
RRF_K = 60
CANDIDATES_PER_RESULT = 5
# z-score points a fully matching headline adds to the keyframes of its story. 2, 3, 4 and 6 were compared on
# data_aic/experiments/x03_ocr: from 3 on nothing more is gained, and at 6 ordinary prompts start to lose.
HEADLINE_WEIGHT = 3.0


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
    def __init__(self, store=vector_store, embedder=encoder, headlines: HeadlineIndex = headline_index):
        self.store = store
        self.embedder = embedder
        self.headlines = headlines

    def _prompt_ranking(self, query: str, limit: int) -> list[dict]:
        """Visual ranking, with the keyframes of news stories whose headline matches the prompt lifted."""
        vector = self.embedder.encode_texts([query])[0]
        rows = {row["frame_id"]: row for row in self.store.search([vector], limit)[0]}
        matches = self.headlines.search(query)
        if not matches:
            return list(rows.values())
        lifts: dict[str, dict] = {}
        ranges = [(headline.video_id, *headline.frame_range) for headline, _ in matches]
        for row in self.store.search_ranges(vector, ranges):
            # Matches come best first, so the first story that contains the frame is the one to credit.
            headline, strength = next(
                (headline, strength)
                for headline, strength in matches
                if headline.video_id == row["video_id"]
                and headline.frame_range[0] <= row["frame_idx"] <= headline.frame_range[1]
            )
            rows.setdefault(row["frame_id"], row)
            lifts[row["frame_id"]] = {
                "score": row["score"] + HEADLINE_WEIGHT * strength,
                "headline": headline.title or None,
                "headline_match": True,
            }
        lifted = [row | lifts.get(frame_id, {}) for frame_id, row in rows.items()]
        return sorted(lifted, key=lambda row: (-row["score"], row["frame_id"]))[:limit]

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
