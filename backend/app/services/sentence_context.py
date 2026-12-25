"""Prompts that describe several things, scored as a whole and sentence by sentence.

A long prompt often walks through a scene: the reporter first, then the flooded street. No single keyframe shows
all of it, so each sentence may match anywhere within 30 seconds of a keyframe. The final score is

    (score of the whole prompt + mean over sentences of the best score nearby) / 2

Taking the best sentence instead of the mean was tried and dropped: one generic sentence then decides the ranking.

This needs the score of every keyframe for every sentence, so the vectors are kept in RAM (~360 MB for 42k keyframes)
and scanned in ~15 ms. Merging the top hits Milvus returns per sentence was measured first: it misses frames even with
2,000 hits per sentence, and 5,000 take 200 ms (data_aic/experiments/x07_backend).
"""

import re
import threading
from collections.abc import Sequence

import numpy as np
from loguru import logger

from backend.app.core.config import settings
from backend.app.core.library import make_frame_id
from backend.app.services.fusion import load_keyframe_embeddings, space

WINDOW_SECONDS = 30.0
MIN_SENTENCE_CHARS = 9
# Each sentence is translated and encoded. Prompts have up to 1,000 characters, so only lists of fragments reach this.
MAX_SENTENCES = 12


def sentences(prompt: str) -> list[str]:
    """Sentences of a prompt, or [] when there are fewer than two."""
    parts = [part.strip(" -") for part in re.split(r"(?<=[.!?])\s+|\n+", prompt)]
    parts = [part for part in parts if len(part) >= MIN_SENTENCE_CHARS]
    if len(parts) > MAX_SENTENCES:
        groups = np.array_split(np.arange(len(parts)), MAX_SENTENCES)
        parts = [" ".join(parts[i] for i in group) for group in groups]
    return parts if len(parts) > 1 else []


class ContextIndex:
    """Every keyframe vector in RAM, in temporal order per video. Loaded on first use."""

    def __init__(self, load=lambda: load_keyframe_embeddings(groups=settings.video_groups), space=space):
        self._read = load
        self._space = space
        self._matrix: np.ndarray | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._matrix is not None:
                return
            videos = self._read()
            if not videos:
                raise RuntimeError("No keyframe embeddings to load")
            sizes = [len(video["frame_idx"]) for video in videos.values()]
            starts = np.cumsum([0, *sizes])
            self.video_ids = list(videos)
            self.fps = [video["fps"] for video in videos.values()]
            self.frames = [video["frame_idx"] for video in videos.values()]
            self.starts = dict(zip(self.video_ids, starts))
            self.video_of = np.repeat(np.arange(len(sizes)), sizes)
            first, last = [], []
            for frames, fps, start in zip(self.frames, self.fps, starts):
                seconds = frames / fps
                first.append(start + np.searchsorted(seconds, seconds - WINDOW_SECONDS))
                last.append(start + np.searchsorted(seconds, seconds + WINDOW_SECONDS, side="right"))
            # Window starts and ends interleaved, as np.maximum.reduceat wants them.
            self.bounds = np.stack([np.concatenate(first), np.concatenate(last)], axis=1).ravel()
            matrix = np.empty((starts[-1], sum(self._space.dims)), dtype=np.float32)
            for video, start, end in zip(videos.values(), starts, starts[1:]):
                matrix[start:end] = self._space.keyframes([video["siglip2"], video["pe_core"]])
            self._matrix = matrix
            logger.info(f"Sentence context: {len(matrix)} keyframes, {matrix.nbytes / 1e6:.0f} MB in RAM")

    @property
    def count(self) -> int:
        return 0 if self._matrix is None else len(self._matrix)

    def _best_nearby(self, scores: np.ndarray) -> np.ndarray:
        # A window may end at the very end of the array, which reduceat only accepts with a spare entry.
        return np.maximum.reduceat(np.append(scores, -np.inf), self.bounds)[::2]

    def search(
        self,
        whole: np.ndarray,
        by_sentence: Sequence[np.ndarray],
        limit: int,
        lifts: Sequence[tuple[str, int, int, float]] = (),
    ) -> list[dict]:
        """Best keyframes. `lifts` are (video_id, first_frame, last_frame, points); where they overlap the first wins.

        A lifted row carries the position of its lift under "lift".
        """
        self.load()
        scores = self._matrix @ np.stack([whole, *by_sentence]).astype(np.float32).T
        context = np.mean([self._best_nearby(column) for column in scores.T[1:]], axis=0)
        total = (scores[:, 0] + context) / 2
        lifted_by = np.full(len(total), -1)
        for i in reversed(range(len(lifts))):
            video_id, first_frame, last_frame, _ = lifts[i]
            if video_id in self.starts:
                frames = self.frames[self.video_ids.index(video_id)]
                a, b = np.searchsorted(frames, first_frame), np.searchsorted(frames, last_frame, side="right")
                lifted_by[self.starts[video_id] + a : self.starts[video_id] + b] = i
        if len(lifts):
            total = total + np.array([*(points for *_, points in lifts), 0.0])[lifted_by]
        limit = min(limit, len(total))
        best = np.argpartition(-total, limit - 1)[:limit]
        best = best[np.lexsort((best, -total[best]))]
        rows = []
        for i in best:
            video = self.video_of[i]
            video_id = self.video_ids[video]
            frame_idx = int(self.frames[video][i - self.starts[video_id]])
            row = {
                "frame_id": make_frame_id(video_id, frame_idx),
                "video_id": video_id,
                "frame_idx": frame_idx,
                "fps": self.fps[video],
                "score": float(total[i]),
            }
            if lifted_by[i] >= 0:
                row["lift"] = int(lifted_by[i])
            rows.append(row)
        return rows


context_index = ContextIndex() if settings.SENTENCE_CONTEXT else None
