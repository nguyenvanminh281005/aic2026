"""End-to-end TRAKE retrieval over Milvus keyframes and source videos."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from loguru import logger
from PIL import Image

from backend.app.core.library import library as default_library
from backend.app.core.library import make_frame_id
from backend.app.core.video import probe, read_frames
from backend.app.db.vector_store import vector_store
from backend.app.services.fusion import encoder as default_embedder
from backend.app.services.trake.core import (
    EventCandidates,
    RankedVideoCandidates,
    VideoAlignment,
    build_submission,
    dante_align,
)


# Keyframe vectors of this many videos stay in memory (~3.5 MB per video at 2176 dims).
# Fetching them from Milvus on every search cost ~1 s of a TRAKE query. Restart the API
# after re-indexing so the cache does not serve old vectors.
TIMELINE_CACHE_VIDEOS = 128


@dataclass(frozen=True)
class VideoTimeline:
    video_id: str
    frame_ids: np.ndarray
    positions: np.ndarray  # seconds
    embeddings: np.ndarray


@dataclass(frozen=True)
class RefinedVideo:
    alignment: VideoAlignment
    candidates: tuple[EventCandidates, ...]
    fps: float | None
    warning: str | None = None


def _l2_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)


def _timeline_fps(timeline: VideoTimeline) -> float | None:
    seconds = timeline.positions[-1]
    return float(timeline.frame_ids[-1] / seconds) if seconds > 0 else None


class TrakeService:
    """Coordinates candidate retrieval, DANTE alignment, and frame refinement."""

    def __init__(self, store=vector_store, embedder=default_embedder, library=default_library) -> None:
        self.store = store
        self.embedder = embedder
        self.library = library
        self._search_lock = threading.Lock()
        self._timelines: OrderedDict[str, VideoTimeline | None] = OrderedDict()
        self._timelines_lock = threading.Lock()

    def _initial_candidates(
        self,
        events: Sequence[str],
        frames_per_event: int,
        candidate_videos: int,
    ) -> tuple[np.ndarray, list[str], np.ndarray]:
        query_embeddings = _l2_normalize(self.embedder.encode_texts(list(events)))
        raw_results = self.store.search(query_embeddings, frames_per_event)
        # Mean and spread of each event's best scores, to put events on one scale.
        stats = np.asarray(
            [[np.mean([h["score"] for h in hits]), np.std([h["score"] for h in hits]) + 1e-6] for hits in raw_results]
        )

        video_scores: dict[str, list[float | None]] = {}
        for event_index, hits in enumerate(raw_results):
            for hit in hits:
                scores = video_scores.setdefault(hit["video_id"], [None] * len(events))
                score = float(hit["score"])
                if scores[event_index] is None or score > scores[event_index]:
                    scores[event_index] = score

        def rank_key(item: tuple[str, list[float | None]]) -> tuple[int, float, str]:
            video_id, scores = item
            present = [score for score in scores if score is not None]
            return (-len(present), -float(np.mean(present)), video_id)

        ranked = [video_id for video_id, _ in sorted(video_scores.items(), key=rank_key)]
        return query_embeddings, ranked[:candidate_videos], stats

    def _load_timeline(self, video_id: str) -> VideoTimeline | None:
        with self._timelines_lock:
            if video_id in self._timelines:
                self._timelines.move_to_end(video_id)
                return self._timelines[video_id]
        timeline = self._fetch_timeline(video_id)
        with self._timelines_lock:
            self._timelines[video_id] = timeline
            while len(self._timelines) > TIMELINE_CACHE_VIDEOS:
                self._timelines.popitem(last=False)
        return timeline

    def _fetch_timeline(self, video_id: str) -> VideoTimeline | None:
        rows = self.store.video_frames(video_id, with_embedding=True)
        if not rows:
            return None
        frame_ids = np.asarray([row["frame_idx"] for row in rows], dtype=np.int64)
        fps = np.asarray([row["fps"] for row in rows], dtype=np.float64)
        return VideoTimeline(
            video_id=video_id,
            frame_ids=frame_ids,
            positions=frame_ids / fps,
            # Fused keyframe vectors are centered, not unit length; normalizing would distort scores.
            embeddings=np.stack([row["embedding"] for row in rows]).astype(np.float32),
        )

    def _rank_videos(
        self,
        query_embeddings: np.ndarray,
        video_ids: Sequence[str],
        lambda_per_second: float,
        top_videos: int,
        event_stats: np.ndarray | None = None,
        max_gap_seconds: float | None = None,
    ) -> tuple[list[VideoAlignment], dict[str, VideoTimeline]]:
        alignments: list[VideoAlignment] = []
        timelines: dict[str, VideoTimeline] = {}

        for video_id in video_ids:
            timeline = self._load_timeline(video_id)
            if timeline is None or len(timeline.frame_ids) < len(query_embeddings):
                continue
            similarities = query_embeddings @ timeline.embeddings.T
            if event_stats is not None:
                similarities = (similarities - event_stats[:, :1]) / event_stats[:, 1:]
            score, path = dante_align(
                similarities,
                positions=timeline.positions,
                lam=lambda_per_second,
                max_gap=max_gap_seconds,
            )
            if not np.isfinite(score):
                continue

            frame_ids = tuple(int(value) for value in timeline.frame_ids[path])
            positions = tuple(float(value) for value in timeline.positions[path])
            event_scores = tuple(
                float(similarities[event_index, keyframe_index])
                for event_index, keyframe_index in enumerate(path)
            )
            alignments.append(
                VideoAlignment(
                    video_id=timeline.video_id,
                    score=float(score),
                    frame_ids=frame_ids,
                    positions=positions,
                    event_scores=event_scores,
                )
            )
            timelines[timeline.video_id] = timeline

        alignments.sort(key=lambda item: (-item.score, item.video_id))
        selected = alignments[:top_videos]
        selected_ids = {item.video_id for item in selected}
        timelines = {
            video_id: timeline
            for video_id, timeline in timelines.items()
            if video_id in selected_ids
        }
        return selected, timelines

    def _embed_video_frames(
        self,
        video_path: Path,
        frame_ids: Sequence[int],
        batch_size: int = 64,
    ) -> dict[int, np.ndarray]:
        """Decode and embed exact frames, a batch at a time to bound memory."""
        output: dict[int, np.ndarray] = {}
        unique_ids = sorted(set(int(frame_id) for frame_id in frame_ids))
        for start in range(0, len(unique_ids), batch_size):
            frames = read_frames(video_path, unique_ids[start : start + batch_size])
            ids = sorted(frames)
            if not ids:
                continue
            embeddings = self.embedder.encode_images([Image.fromarray(frames[i]) for i in ids])
            output.update(zip(ids, embeddings))
        return output

    @staticmethod
    def _top_spaced(
        frame_ids: Sequence[int],
        scores: Sequence[float],
        keep: int,
        min_gap: int,
    ) -> list[int]:
        ranked = sorted(
            zip(frame_ids, scores),
            key=lambda item: (-item[1], item[0]),
        )
        kept: list[int] = []
        for frame_id, _score in ranked:
            if all(abs(frame_id - other) >= min_gap for other in kept):
                kept.append(int(frame_id))
            if len(kept) >= keep:
                break
        return kept

    @staticmethod
    def _normalize_candidate_scores(scores: np.ndarray) -> np.ndarray:
        """Put each event's local scores on the same 0..1 confidence scale."""
        values = np.asarray(scores, dtype=np.float32)
        if values.size == 0:
            return values
        low = float(values.min())
        high = float(values.max())
        if high - low < 1e-8:
            return np.ones_like(values)
        return (values - low) / (high - low)

    def _refine_video(
        self,
        events: Sequence[str],
        alignment: VideoAlignment,
        timeline: VideoTimeline,
        window_seconds: float,
        coarse_stride: int,
        refine_radius_frames: int,
        peaks_per_event: int,
        candidates_per_event: int,
        min_candidate_gap: int,
    ) -> RefinedVideo:
        video_path = self.library.video_path(timeline.video_id)
        if video_path is None:
            coarse = self._coarse_video(alignment)
            return RefinedVideo(
                alignment=alignment,
                candidates=coarse.candidates,
                fps=None,
                warning=f"Video file not found for {timeline.video_id}; using keyframes only",
            )

        info = probe(video_path)
        frame_count = info.frame_count
        fps = info.fps
        radius = max(1, int(round(window_seconds * fps)))
        windows: list[tuple[int, int]] = []
        first_pass_ids: set[int] = set()
        for coarse_frame in alignment.frame_ids:
            start = max(0, coarse_frame - radius)
            end = min(frame_count - 1, coarse_frame + radius)
            windows.append((start, end))
            first_pass_ids.update(range(start, end + 1, coarse_stride))
            first_pass_ids.add(int(coarse_frame))

        text_embeddings = _l2_normalize(self.embedder.encode_texts(list(events)))
        frame_embeddings = self._embed_video_frames(video_path, sorted(first_pass_ids))

        event_peaks: list[list[int]] = []
        peak_gap = max(min_candidate_gap, refine_radius_frames * 2 + 1)
        for event_index, (start, end) in enumerate(windows):
            ids = sorted(
                frame_id
                for frame_id in frame_embeddings
                if start <= frame_id <= end
            )
            if not ids:
                event_peaks.append([alignment.frame_ids[event_index]])
                continue
            matrix = np.stack([frame_embeddings[frame_id] for frame_id in ids])
            scores = self._normalize_candidate_scores(
                matrix @ text_embeddings[event_index]
            )
            event_peaks.append(
                self._top_spaced(ids, scores, peaks_per_event, peak_gap)
            )

        second_pass_by_event: list[set[int]] = []
        second_pass_ids: set[int] = set()
        for peaks, (window_start, window_end) in zip(event_peaks, windows):
            event_ids: set[int] = set()
            for peak in peaks:
                start = max(window_start, peak - refine_radius_frames)
                end = min(window_end, peak + refine_radius_frames)
                event_ids.update(range(start, end + 1))
            second_pass_by_event.append(event_ids)
            second_pass_ids.update(event_ids)

        missing = sorted(second_pass_ids - set(frame_embeddings))
        frame_embeddings.update(self._embed_video_frames(video_path, missing))

        candidates: list[EventCandidates] = []
        for event_index, event_ids in enumerate(second_pass_by_event):
            ids = sorted(frame_id for frame_id in event_ids if frame_id in frame_embeddings)
            if not ids:
                candidates.append(
                    EventCandidates(
                        (alignment.frame_ids[event_index],),
                        (alignment.event_scores[event_index],),
                    )
                )
                continue
            matrix = np.stack([frame_embeddings[frame_id] for frame_id in ids])
            scores = self._normalize_candidate_scores(
                matrix @ text_embeddings[event_index]
            )
            ranked = sorted(
                zip(ids, scores.tolist()),
                key=lambda item: (-item[1], item[0]),
            )
            candidates.append(
                EventCandidates(
                    tuple(frame_id for frame_id, _score in ranked),
                    tuple(float(score) for _frame_id, score in ranked),
                ).spaced(
                    min_gap=min_candidate_gap,
                    keep=candidates_per_event,
                )
            )

        return RefinedVideo(
            alignment=alignment,
            candidates=tuple(candidates),
            fps=fps,
        )

    @staticmethod
    def _keyframe_candidates(
        query_embeddings: np.ndarray,
        alignment: VideoAlignment,
        timeline: VideoTimeline,
        window_seconds: float,
        keep: int,
    ) -> RefinedVideo:
        """Alternative keyframes per event, within a window around the aligned one."""
        candidates = []
        for event_index, center in enumerate(alignment.positions):
            near = np.flatnonzero(np.abs(timeline.positions - center) <= window_seconds)
            scores = timeline.embeddings[near] @ query_embeddings[event_index]
            order = np.argsort(-scores)[:keep]
            candidates.append(
                EventCandidates(
                    tuple(int(f) for f in timeline.frame_ids[near][order]),
                    tuple(float(s) for s in scores[order]),
                )
            )
        return RefinedVideo(alignment=alignment, candidates=tuple(candidates), fps=None)

    @staticmethod
    def _coarse_video(alignment: VideoAlignment) -> RefinedVideo:
        return RefinedVideo(
            alignment=alignment,
            candidates=tuple(
                EventCandidates((frame_id,), (score,))
                for frame_id, score in zip(alignment.frame_ids, alignment.event_scores)
            ),
            fps=None,
        )

    def _frame_payload(
        self,
        video_id: str,
        frame_id: int,
        fps: float | None,
        fallback_timestamp: float | None = None,
    ) -> dict:
        keyframe = make_frame_id(video_id, int(frame_id))
        if self.library.keyframe_path(keyframe):
            image_url = f"/api/frames/{keyframe}.jpg"
        else:
            image_url = f"/api/videos/{video_id}/frames/{int(frame_id)}.jpg"
        return {
            "frame_idx": int(frame_id),
            "timestamp": float(frame_id / fps) if fps else fallback_timestamp,
            "fps": fps,
            "image_url": image_url,
        }

    def search(
        self,
        events: Sequence[str],
        *,
        initial_frames_per_event: int = 300,
        candidate_videos: int = 24,
        top_videos: int = 6,
        lambda_per_second: float = 0.01,
        calibrate_events: bool = True,
        max_gap_seconds: float | None = None,
        keyframe_alternatives: bool = True,
        refine: bool = False,
        refine_window_seconds: float = 5.0,
        coarse_stride: int = 3,
        refine_radius_frames: int = 12,
        peaks_per_event: int = 3,
        candidates_per_event: int = 8,
        min_candidate_gap: int = 8,
        max_answers: int = 100,
    ) -> dict:
        """Run all TRAKE stages and return UI/submission-ready results."""
        clean_events = [event.strip() for event in events if event.strip()]
        if len(clean_events) < 2:
            raise ValueError("TRAKE requires at least two non-empty events")

        timings: dict[str, float] = {}
        warnings: list[str] = []
        started = time.perf_counter()
        logger.info(
            f"TRAKE search: {len(clean_events)} events | "
            f"initial top-k={initial_frames_per_event} | "
            f"candidate videos={candidate_videos} | refine={refine}"
        )

        # The singleton model instances are shared by all endpoints. Serialize
        # this multi-stage GPU job so concurrent requests cannot interleave model calls.
        with self._search_lock:
            stage = time.perf_counter()
            query_embeddings, candidate_ids, event_stats = self._initial_candidates(
                clean_events,
                initial_frames_per_event,
                candidate_videos,
            )
            timings["candidate_retrieval_seconds"] = time.perf_counter() - stage
            logger.info(
                f"TRAKE candidate retrieval: {len(candidate_ids)} videos in "
                f"{timings['candidate_retrieval_seconds']:.2f}s"
            )
            if not candidate_ids:
                timings["total_seconds"] = time.perf_counter() - started
                return {
                    "events": clean_events,
                    "ranked_videos": [],
                    "answers": [],
                    "warnings": ["Milvus returned no candidate videos"],
                    "timings": timings,
                }

            stage = time.perf_counter()
            alignments, timelines = self._rank_videos(
                query_embeddings,
                candidate_ids,
                lambda_per_second,
                top_videos,
                event_stats if calibrate_events else None,
                max_gap_seconds,
            )
            timings["dante_seconds"] = time.perf_counter() - stage
            logger.info(
                "TRAKE DANTE: "
                f"{len(alignments)} videos in {timings['dante_seconds']:.2f}s | "
                f"top={[(item.video_id, round(item.score, 4)) for item in alignments]}"
            )

            stage = time.perf_counter()
            refined: list[RefinedVideo] = []
            for alignment in alignments:
                if refine:
                    video_stage = time.perf_counter()
                    try:
                        result = self._refine_video(
                            clean_events,
                            alignment,
                            timelines[alignment.video_id],
                            refine_window_seconds,
                            coarse_stride,
                            refine_radius_frames,
                            peaks_per_event,
                            candidates_per_event,
                            min_candidate_gap,
                        )
                        logger.info(
                            f"TRAKE refined {alignment.video_id} in "
                            f"{time.perf_counter() - video_stage:.2f}s"
                        )
                    except Exception as exc:
                        logger.exception(
                            f"TRAKE refinement failed for {alignment.video_id}: {exc}"
                        )
                        coarse = self._coarse_video(alignment)
                        result = RefinedVideo(
                            alignment=coarse.alignment,
                            candidates=coarse.candidates,
                            fps=None,
                            warning=(
                                f"Refinement failed for {alignment.video_id}; "
                                "using keyframes only"
                            ),
                        )
                elif keyframe_alternatives:
                    result = self._keyframe_candidates(
                        query_embeddings,
                        alignment,
                        timelines[alignment.video_id],
                        refine_window_seconds,
                        candidates_per_event,
                    )
                else:
                    result = self._coarse_video(alignment)
                if result.warning:
                    warnings.append(result.warning)
                refined.append(result)
            timings["refinement_seconds"] = time.perf_counter() - stage

            ranked_candidates = [
                RankedVideoCandidates(
                    video_id=result.alignment.video_id,
                    video_score=result.alignment.score,
                    events=result.candidates,
                )
                for result in refined
            ]
            answers = build_submission(
                ranked_candidates,
                total=max_answers,
                min_gap=min_candidate_gap,
                candidates_per_event=candidates_per_event,
            )

        fps_by_video = {
            result.alignment.video_id: result.fps or _timeline_fps(timelines[result.alignment.video_id])
            for result in refined
        }
        coarse_timestamps = {
            result.alignment.video_id: dict(
                zip(result.alignment.frame_ids, result.alignment.positions)
            )
            for result in refined
        }
        ranked_payload = []
        for rank, result in enumerate(refined, start=1):
            alignment = result.alignment
            ranked_payload.append(
                {
                    "rank": rank,
                    "video_id": alignment.video_id,
                    "score": alignment.score,
                    "coarse_frames": [
                        {
                            "event_index": event_index,
                            "event": clean_events[event_index],
                            "score": alignment.event_scores[event_index],
                            **self._frame_payload(
                                alignment.video_id,
                                frame_id,
                                fps_by_video[alignment.video_id],
                                alignment.positions[event_index],
                            ),
                        }
                        for event_index, frame_id in enumerate(alignment.frame_ids)
                    ],
                }
            )

        answer_payload = [
            {
                "rank": rank,
                "video_id": answer.video_id,
                "score": answer.score,
                "video_score": answer.video_score,
                "frame_ids": list(answer.frame_ids),
                "csv_line": ",".join([answer.video_id, *map(str, answer.frame_ids)]),
                "frames": [
                    {
                        "event_index": event_index,
                        "event": clean_events[event_index],
                        **self._frame_payload(
                            answer.video_id,
                            frame_id,
                            fps_by_video.get(answer.video_id),
                            coarse_timestamps.get(answer.video_id, {}).get(frame_id),
                        ),
                    }
                    for event_index, frame_id in enumerate(answer.frame_ids)
                ],
            }
            for rank, answer in enumerate(answers, start=1)
        ]
        timings["total_seconds"] = time.perf_counter() - started
        logger.info(
            f"TRAKE complete: {len(answer_payload)} answers in "
            f"{timings['total_seconds']:.2f}s"
        )
        return {
            "events": clean_events,
            "ranked_videos": ranked_payload,
            "answers": answer_payload,
            "warnings": warnings,
            "timings": timings,
        }


trake_service = TrakeService()
