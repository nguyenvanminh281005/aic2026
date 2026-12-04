"""Prompt search, optionally fused with OCR and ASR text matches."""

from difflib import SequenceMatcher

from backend.app.db.vector_store import like_pattern, vector_store
from backend.app.services.translation import query_encoder

# Standard constant of reciprocal rank fusion.
RRF_K = 60
CANDIDATES_PER_RESULT = 5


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
    def __init__(self, store=vector_store, embedder=query_encoder):
        self.store = store
        self.embedder = embedder

    def _text_ranking(self, field: str, term: str, limit: int) -> list[dict]:
        rows = self.store.match_text(field, term, limit)
        pattern = like_pattern(term)
        return sorted(rows, key=lambda row: -SequenceMatcher(None, pattern, row[field]).ratio())

    def search(self, query: str, ocr: str, asr: str, top_k: int) -> list[dict]:
        """With only a prompt, scores are cosine similarities; with text filters, fused ranks."""
        if query and not (ocr or asr):
            return self.store.search(self.embedder.encode_texts([query]), top_k)[0]

        pool = top_k * CANDIDATES_PER_RESULT
        rankings = []
        if query:
            rankings.append(self.store.search(self.embedder.encode_texts([query]), pool)[0])
        for field, term in (("ocr_text", ocr), ("asr_text", asr)):
            if term:
                rankings.append(self._text_ranking(field, term, pool))
        return fuse(rankings, top_k)


retrieval = Retrieval()
