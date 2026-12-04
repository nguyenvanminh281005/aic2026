"""Pure algorithms used by the AIC 2026 TRAKE retrieval pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


SLOT_VALUE_BREAKPOINTS = (1, 5, 20, 50, 100)


@dataclass(frozen=True)
class VideoAlignment:
    """Best ordered keyframe alignment for one video."""

    video_id: str
    score: float
    frame_ids: tuple[int, ...]
    positions: tuple[float, ...]
    event_scores: tuple[float, ...]


@dataclass(frozen=True)
class EventCandidates:
    """Exact-frame candidates for one event, with higher scores preferred."""

    frame_ids: tuple[int, ...]
    scores: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.frame_ids) != len(self.scores):
            raise ValueError("frame_ids and scores must have the same length")

    def spaced(self, min_gap: int = 8, keep: int = 8) -> "EventCandidates":
        """Keep high-confidence candidates that represent distinct frame bets."""
        if min_gap < 0 or keep < 0:
            raise ValueError("min_gap and keep must be non-negative")

        kept_frames: list[int] = []
        kept_scores: list[float] = []
        ranked = sorted(
            zip(self.frame_ids, self.scores),
            key=lambda item: (-item[1], item[0]),
        )
        for frame_id, score in ranked:
            if all(abs(frame_id - other) >= min_gap for other in kept_frames):
                kept_frames.append(int(frame_id))
                kept_scores.append(float(score))
            if len(kept_frames) >= keep:
                break
        return EventCandidates(tuple(kept_frames), tuple(kept_scores))


@dataclass(frozen=True)
class RankedVideoCandidates:
    """One ranked video and its exact-frame candidates for every event."""

    video_id: str
    video_score: float
    events: tuple[EventCandidates, ...]


@dataclass(frozen=True)
class SubmissionAnswer:
    """One complete TRAKE answer ready to serialize."""

    video_id: str
    frame_ids: tuple[int, ...]
    score: float
    video_score: float


def dante_align(
    similarities: np.ndarray,
    positions: np.ndarray | None = None,
    lam: float = 0.001,
    max_gap: float | None = None,
) -> tuple[float, np.ndarray]:
    """Find the best strictly ordered event-to-keyframe assignment.

    The objective is::

        sum(similarities[i, t_i]) - lam * (position[t_N] - position[t_1])

    where ``t_1 < ... < t_N``. Unlike keyframe-index penalties, physical
    positions (normally seconds) keep ``lam`` meaningful when extraction
    density differs between videos. ``max_gap`` optionally bounds the distance
    between consecutive events, as in MADTempo. The implementation is
    O(events * frames).
    """
    scores = np.asarray(similarities, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("similarities must be a two-dimensional array")
    if lam < 0:
        raise ValueError("lam must be non-negative")

    event_count, frame_count = scores.shape
    if event_count == 0:
        return 0.0, np.empty(0, dtype=np.int64)
    if frame_count < event_count:
        return -np.inf, np.empty(0, dtype=np.int64)

    if positions is None:
        pos = np.arange(frame_count, dtype=np.float64)
    else:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.shape != (frame_count,):
            raise ValueError("positions must have one value per keyframe")
        if not np.all(np.isfinite(pos)):
            raise ValueError("positions must be finite")
        if np.any(np.diff(pos) < 0):
            raise ValueError("positions must be sorted in ascending order")

    scores = np.where(np.isfinite(scores), scores, -np.inf)
    if max_gap is not None:
        return _bounded_align(scores, pos, lam, max_gap)
    dp = np.full((event_count, frame_count), -np.inf, dtype=np.float64)
    backpointers = np.full((event_count, frame_count), -1, dtype=np.int64)
    dp[0] = scores[0]

    for event_index in range(1, event_count):
        previous = dp[event_index - 1] + lam * pos
        running_max = np.maximum.accumulate(previous)
        new_best = previous >= running_max
        running_argmax = np.maximum.accumulate(
            np.where(new_best, np.arange(frame_count), -1)
        )

        predecessors = running_max[:-1]
        dp[event_index, 1:] = (
            scores[event_index, 1:]
            + predecessors
            - lam * pos[1:]
        )
        dp[event_index, 1:][~np.isfinite(predecessors)] = -np.inf
        backpointers[event_index, 1:] = running_argmax[:-1]

    final_index = int(np.argmax(dp[-1]))
    final_value = float(dp[-1, final_index])
    if not np.isfinite(final_value):
        return -np.inf, np.empty(0, dtype=np.int64)

    path = np.empty(event_count, dtype=np.int64)
    path[-1] = final_index
    for event_index in range(event_count - 1, 0, -1):
        path[event_index - 1] = backpointers[event_index, path[event_index]]
    return final_value, path


def _bounded_align(scores: np.ndarray, pos: np.ndarray, lam: float, max_gap: float) -> tuple[float, np.ndarray]:
    """dante_align where consecutive events are at most ``max_gap`` apart (sliding-window max)."""
    from collections import deque

    event_count, frame_count = scores.shape
    dp = np.full((event_count, frame_count), -np.inf)
    back = np.full((event_count, frame_count), -1, dtype=np.int64)
    dp[0] = scores[0]
    for event_index in range(1, event_count):
        previous = (dp[event_index - 1] + lam * pos).tolist()
        window: deque[int] = deque()  # candidate predecessors, values decreasing
        start = 0
        for t in range(1, frame_count):
            tau = t - 1
            while window and previous[window[-1]] <= previous[tau]:
                window.pop()
            window.append(tau)
            while pos[t] - pos[start] > max_gap:
                start += 1
            while window and window[0] < start:
                window.popleft()
            if window and np.isfinite(previous[window[0]]):
                dp[event_index, t] = scores[event_index, t] + previous[window[0]] - lam * pos[t]
                back[event_index, t] = window[0]

    final_index = int(np.argmax(dp[-1]))
    final_value = float(dp[-1, final_index])
    if not np.isfinite(final_value):
        return -np.inf, np.empty(0, dtype=np.int64)
    path = np.empty(event_count, dtype=np.int64)
    path[-1] = final_index
    for event_index in range(event_count - 1, 0, -1):
        path[event_index - 1] = back[event_index, path[event_index]]
    return final_value, path


def enumerate_ordered_tuples(
    candidates: Sequence[EventCandidates],
    limit: int,
) -> list[tuple[tuple[int, ...], float]]:
    """Return the best complete tuples satisfying strict temporal order.

    This is a k-best path calculation over a small layered DAG. It avoids
    materializing the full Cartesian product and cannot return frame tuples
    that swap the requested event order.
    """
    if limit <= 0 or not candidates or any(not event.frame_ids for event in candidates):
        return []

    ranked = [
        sorted(
            zip(event.frame_ids, event.scores),
            key=lambda item: (-item[1], item[0]),
        )
        for event in candidates
    ]

    suffixes: list[list[tuple[float, tuple[int, ...]]]] = [
        [(float(score), (int(frame_id),))]
        for frame_id, score in ranked[-1]
    ]

    for event_options in reversed(ranked[:-1]):
        current: list[list[tuple[float, tuple[int, ...]]]] = []
        for frame_id, score in event_options:
            paths: list[tuple[float, tuple[int, ...]]] = []
            for next_paths in suffixes:
                for tail_score, tail_frames in next_paths:
                    if frame_id < tail_frames[0]:
                        paths.append(
                            (
                                float(score) + tail_score,
                                (int(frame_id),) + tail_frames,
                            )
                        )
            paths.sort(key=lambda item: (-item[0], item[1]))
            current.append(paths[:limit])
        suffixes = current

    merged = [path for paths in suffixes for path in paths]
    merged.sort(key=lambda item: (-item[0], item[1]))

    output: list[tuple[tuple[int, ...], float]] = []
    seen: set[tuple[int, ...]] = set()
    for score, frames in merged:
        if frames in seen:
            continue
        seen.add(frames)
        output.append((frames, score))
        if len(output) >= limit:
            break
    return output


def _video_schedule(video_count: int, total: int) -> list[int]:
    """Create a front-loaded but interleaved video schedule for metric cutoffs."""
    if video_count <= 0 or total <= 0:
        return []

    schedule = [0]

    top_three = [index for index in (1, 0, 2, 0) if index < video_count]
    while len(schedule) < min(5, total):
        schedule.append(top_three[(len(schedule) - 1) % len(top_three)])

    top_six = list(range(min(6, video_count)))
    while len(schedule) < min(20, total):
        schedule.append(top_six[(len(schedule) - 5) % len(top_six)])

    # Preserve a strong prior for the best videos while still spending slots
    # on every retained candidate video before the R@50/R@100 cutoffs.
    weighted = []
    for index in range(video_count):
        weighted.extend([index] * max(1, 6 - index))
    while len(schedule) < total:
        schedule.append(weighted[(len(schedule) - 20) % len(weighted)])
    return schedule[:total]


def build_submission(
    ranked: Sequence[RankedVideoCandidates],
    total: int = 100,
    min_gap: int = 8,
    candidates_per_event: int = 8,
) -> list[SubmissionAnswer]:
    """Assemble up to ``total`` ordered answers across ranked videos."""
    if total <= 0:
        return []

    tuple_lists: list[list[tuple[tuple[int, ...], float]]] = []
    for video in ranked:
        spaced = [
            event.spaced(min_gap=min_gap, keep=candidates_per_event)
            for event in video.events
        ]
        tuple_lists.append(enumerate_ordered_tuples(spaced, limit=total))

    pointers = [0] * len(ranked)
    answers: list[SubmissionAnswer] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    schedule = _video_schedule(len(ranked), total * max(2, len(ranked)))

    for preferred_index in schedule:
        available = [
            index
            for index, tuples in enumerate(tuple_lists)
            if pointers[index] < len(tuples)
        ]
        if not available or len(answers) >= total:
            break
        video_index = preferred_index if preferred_index in available else available[0]
        frames, tuple_score = tuple_lists[video_index][pointers[video_index]]
        pointers[video_index] += 1

        key = (ranked[video_index].video_id, frames)
        if key in seen:
            continue
        seen.add(key)
        answers.append(
            SubmissionAnswer(
                video_id=ranked[video_index].video_id,
                frame_ids=frames,
                score=float(ranked[video_index].video_score + tuple_score),
                video_score=float(ranked[video_index].video_score),
            )
        )

    return answers[:total]


def r_score_trake(
    answer: tuple[str, Sequence[int]] | SubmissionAnswer,
    gt_video: str,
    gt_windows: Sequence[tuple[int, int]],
) -> float:
    """Compute the official per-answer TRAKE R-score."""
    if isinstance(answer, SubmissionAnswer):
        video_id, frames = answer.video_id, answer.frame_ids
    else:
        video_id, frames = answer
    if video_id != gt_video or not gt_windows:
        return 0.0
    hits = sum(
        1
        for frame_id, (start, end) in zip(frames, gt_windows)
        if start <= frame_id <= end
    )
    return hits / len(gt_windows)


def final_score(r_scores: Sequence[float]) -> float:
    """Compute mean R@k for k in {1, 5, 20, 50, 100}."""
    values = []
    for cutoff in SLOT_VALUE_BREAKPOINTS:
        prefix = r_scores[:cutoff]
        values.append(max(prefix) if prefix else 0.0)
    return float(np.mean(values))


def evaluate(
    answers: Sequence[tuple[str, Sequence[int]] | SubmissionAnswer],
    gt_video: str,
    gt_windows: Sequence[tuple[int, int]],
) -> float:
    """Evaluate a ranked answer list with the official TRAKE metric."""
    return final_score(
        [r_score_trake(answer, gt_video, gt_windows) for answer in answers]
    )
