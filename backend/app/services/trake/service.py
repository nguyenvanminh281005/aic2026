"""End-to-end TRAKE retrieval over Milvus keyframes and source videos."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from loguru import logger
from PIL import Image

from backend.app.core.path_utils import resolve_video_path
from backend.app.db.milvus_ops import milvus_service
from backend.app.services.ai.qwen_embedding import qwen_embedding_service
from backend.app.services.ai.siglip import siglip_service
from backend.app.services.trake.core import (
    EventCandidates,
    RankedVideoCandidates,
    VideoAlignment,
    build_submission,
    dante_align,
)


@dataclass(frozen=True)
class VideoTimeline:
    video_id: str
    video_source: str
    frame_ids: np.ndarray
    positions: np.ndarray
    embeddings: np.ndarray
    start_times: np.ndarray
    end_times: np.ndarray


@dataclass(frozen=True)
class RefinedVideo:
    alignment: VideoAlignment
    candidates: tuple[EventCandidates, ...]
    fps: float | None
    video_path: str | None
    warning: str | None = None


def normalize_milvus_hit(hit: object) -> dict:
    """Convert Milvus hit variants to one flat dictionary."""
    if isinstance(hit, dict):
        data = dict(hit)
    else:
        try:
            data = dict(hit)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            data = {
                key: getattr(hit, key)
                for key in ("id", "distance", "entity")
                if hasattr(hit, key)
            }

    entity = data.pop("entity", None)
    if isinstance(entity, dict):
        merged = dict(entity)
        merged.update(data)
        return merged
    return data


def _video_id(video_source: str) -> str:
    return Path(video_source).stem


def _l2_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)


class TrakeService:
    """Coordinates candidate retrieval, DANTE alignment, and frame refinement."""

    def __init__(
        self,
        milvus=milvus_service,
        qwen=qwen_embedding_service,
        siglip=siglip_service,
        video_resolver: Callable[[str], str | None] = resolve_video_path,
    ) -> None:
        self.milvus = milvus
        self.qwen = qwen
        self.siglip = siglip
        self.video_resolver = video_resolver
        self._search_lock = threading.Lock()

    def _ensure_services(self) -> None:
        if not self.qwen.is_loaded:
            self.qwen.load_model()
        if self.milvus.client is None:
            self.milvus.connect()
        self.milvus.client.load_collection(self.milvus.collection_name)

    def _initial_candidates(
        self,
        events: Sequence[str],
        frames_per_event: int,
        candidate_videos: int,
    ) -> tuple[np.ndarray, list[str]]:
        query_embeddings = _l2_normalize(
            self.qwen.get_text_embeddings_batch(list(events))
        )
        raw_results = self.milvus.client.search(
            collection_name=self.milvus.collection_name,
            data=query_embeddings.tolist(),
            anns_field="qwen_embedding",
            search_params={
                "metric_type": "COSINE",
                "params": {"ef": max(256, frames_per_event)},
            },
            limit=frames_per_event,
            output_fields=["video_source", "shot_id"],
        )

        source_scores: dict[str, list[float | None]] = {}
        for event_index, event_hits in enumerate(raw_results or []):
            for raw_hit in event_hits:
                hit = normalize_milvus_hit(raw_hit)
                source = str(hit.get("video_source", "")).strip()
                if not source:
                    continue
                scores = source_scores.setdefault(source, [None] * len(events))
                score = float(hit.get("distance", -1.0))
                if scores[event_index] is None or score > scores[event_index]:
                    scores[event_index] = score

        def rank_key(item: tuple[str, list[float | None]]) -> tuple[int, float, str]:
            source, scores = item
            present = [score for score in scores if score is not None]
            coverage = len(present)
            mean_score = float(np.mean(present)) if present else -1.0
            return (-coverage, -mean_score, source)

        ranked_sources = [
            source
            for source, _scores in sorted(source_scores.items(), key=rank_key)
        ]
        return query_embeddings, ranked_sources[:candidate_videos]

    def _load_timeline(self, video_source: str) -> VideoTimeline | None:
        escaped_source = video_source.replace("\\", "\\\\").replace('"', '\\"')
        rows = self.milvus.client.query(
            collection_name=self.milvus.collection_name,
            filter=f'video_source == "{escaped_source}"',
            limit=4096,
            output_fields=[
                "video_source",
                "shot_id",
                "qwen_embedding",
            ],
        )
        if not rows:
            return None

        valid: dict[int, dict] = {}
        for raw_row in rows:
            row = normalize_milvus_hit(raw_row)
            try:
                # Parse frame_idx from shot_id: e.g. "L28_V012_frame_022114" -> 22114
                shot_id = str(row.get("shot_id", ""))
                if "_frame_" in shot_id:
                    frame_id = int(shot_id.split("_frame_")[-1])
                else:
                    continue
                embedding = np.asarray(row["qwen_embedding"], dtype=np.float32)
            except (KeyError, TypeError, ValueError):
                continue
            if embedding.shape != (self.milvus.qwen_dim,):
                continue
            valid[frame_id] = row

        if not valid:
            return None

        ordered = [valid[frame_id] for frame_id in sorted(valid)]
        frame_ids = np.asarray([
            int(str(row.get("shot_id", "")).split("_frame_")[-1])
            for row in ordered
        ], dtype=np.int64)

        # Read actual FPS from video file metadata so positions are accurate.
        fps = 25.0  # safe fallback
        video_path = self._resolve_video(
            VideoTimeline(
                video_id=_video_id(video_source),
                video_source=video_source,
                frame_ids=frame_ids,
                positions=frame_ids.astype(np.float64),
                embeddings=np.empty((0,)),
                start_times=frame_ids.astype(np.float64),
                end_times=frame_ids.astype(np.float64),
            )
        )
        if video_path:
            try:
                import decord
                vr = decord.VideoReader(video_path, ctx=decord.cpu(0), num_threads=1)
                fps = float(vr.get_avg_fps())
                logger.debug(f"FPS for {video_source}: {fps}")
            except Exception as exc:
                logger.warning(f"Could not read FPS for {video_source}, using 25.0: {exc}")
        else:
            logger.warning(f"Video file not found for {video_source}, using 25.0 FPS")

        positions = frame_ids.astype(np.float64) / fps

        embeddings = _l2_normalize(
            np.stack(
                [np.asarray(row["qwen_embedding"], dtype=np.float32) for row in ordered]
            )
        )
        return VideoTimeline(
            video_id=_video_id(video_source),
            video_source=video_source,
            frame_ids=frame_ids,
            positions=positions,
            embeddings=embeddings,
            start_times=positions,
            end_times=positions,
        )

    def _rank_videos(
        self,
        query_embeddings: np.ndarray,
        video_sources: Sequence[str],
        lambda_per_second: float,
        top_videos: int,
    ) -> tuple[list[VideoAlignment], dict[str, VideoTimeline]]:
        alignments: list[VideoAlignment] = []
        timelines: dict[str, VideoTimeline] = {}

        for source in video_sources:
            timeline = self._load_timeline(source)
            if timeline is None or len(timeline.frame_ids) < len(query_embeddings):
                continue
            similarities = query_embeddings @ timeline.embeddings.T
            score, path = dante_align(
                similarities,
                positions=timeline.positions,
                lam=lambda_per_second,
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

    def _resolve_video(self, timeline: VideoTimeline) -> str | None:
        for candidate in (
            timeline.video_source,
            f"{timeline.video_id}.mp4",
            timeline.video_id,
        ):
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)
            resolved = self.video_resolver(candidate)
            if resolved and os.path.isfile(resolved):
                return resolved
        return None

    def _embed_video_frames(
        self,
        video_reader,
        frame_ids: Sequence[int],
        decode_batch_size: int = 24,
    ) -> dict[int, np.ndarray]:
        """Decode and embed exact frames, reducing a batch after CUDA OOM."""
        output: dict[int, np.ndarray] = {}

        def process(batch_ids: list[int]) -> None:
            if not batch_ids:
                return
            try:
                arrays = video_reader.get_batch(batch_ids).asnumpy()
                images = [Image.fromarray(array).convert("RGB") for array in arrays]
                embeddings = self.siglip.get_image_embeddings_batch(images)
                output.update(
                    (frame_id, embedding)
                    for frame_id, embedding in zip(batch_ids, embeddings)
                )
            except RuntimeError as exc:
                is_oom = "out of memory" in str(exc).lower()
                if not is_oom or len(batch_ids) == 1:
                    raise
                logger.warning(
                    f"TRAKE frame embedding OOM at batch {len(batch_ids)}; retrying halves"
                )
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
                middle = len(batch_ids) // 2
                process(batch_ids[:middle])
                process(batch_ids[middle:])

        unique_ids = sorted(set(int(frame_id) for frame_id in frame_ids))
        for start in range(0, len(unique_ids), decode_batch_size):
            process(unique_ids[start : start + decode_batch_size])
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
        video_path = self._resolve_video(timeline)
        if not video_path:
            fallback = tuple(
                EventCandidates((frame_id,), (score,))
                for frame_id, score in zip(alignment.frame_ids, alignment.event_scores)
            )
            return RefinedVideo(
                alignment=alignment,
                candidates=fallback,
                fps=None,
                video_path=None,
                warning=f"Video file not found for {timeline.video_source}; using keyframes only",
            )

        import decord

        reader = decord.VideoReader(video_path, ctx=decord.cpu(0), num_threads=4)
        frame_count = len(reader)
        fps = float(reader.get_avg_fps())
        radius = max(1, int(round(window_seconds * fps)))
        windows: list[tuple[int, int]] = []
        first_pass_ids: set[int] = set()
        for coarse_frame in alignment.frame_ids:
            start = max(0, coarse_frame - radius)
            end = min(frame_count - 1, coarse_frame + radius)
            windows.append((start, end))
            first_pass_ids.update(range(start, end + 1, coarse_stride))
            first_pass_ids.add(int(coarse_frame))

        if not self.siglip.is_loaded:
            self.siglip.load_model()
        text_embeddings = _l2_normalize(
            self.siglip.get_text_embeddings_batch(list(events))
        )
        frame_embeddings = self._embed_video_frames(reader, sorted(first_pass_ids))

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
        frame_embeddings.update(self._embed_video_frames(reader, missing))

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
            video_path=video_path,
        )

    @staticmethod
    def _coarse_video(alignment: VideoAlignment) -> RefinedVideo:
        return RefinedVideo(
            alignment=alignment,
            candidates=tuple(
                EventCandidates((frame_id,), (score,))
                for frame_id, score in zip(alignment.frame_ids, alignment.event_scores)
            ),
            fps=None,
            video_path=None,
        )

    @staticmethod
    def _frame_payload(
        video_id: str,
        frame_id: int,
        fps: float | None,
        fallback_timestamp: float | None = None,
    ) -> dict:
        return {
            "frame_idx": int(frame_id),
            "timestamp": (
                float(frame_id / fps)
                if fps
                else fallback_timestamp
            ),
            "image_url": f"/video-frame/{video_id}/{int(frame_id)}",
        }

    def search(
        self,
        events: Sequence[str],
        *,
        initial_frames_per_event: int = 300,
        candidate_videos: int = 24,
        top_videos: int = 6,
        lambda_per_second: float = 0.001,
        refine: bool = True,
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
            self._ensure_services()

            stage = time.perf_counter()
            query_embeddings, candidate_sources = self._initial_candidates(
                clean_events,
                initial_frames_per_event,
                candidate_videos,
            )
            timings["candidate_retrieval_seconds"] = time.perf_counter() - stage
            logger.info(
                f"TRAKE candidate retrieval: {len(candidate_sources)} videos in "
                f"{timings['candidate_retrieval_seconds']:.2f}s"
            )
            if not candidate_sources:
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
                candidate_sources,
                lambda_per_second,
                top_videos,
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
                            video_path=None,
                            warning=(
                                f"Refinement failed for {alignment.video_id}; "
                                "using keyframes only"
                            ),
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
            result.alignment.video_id: result.fps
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
                                result.fps,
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
                "csv_line": ",".join(
                    [answer.video_id, *(str(frame_id) for frame_id in answer.frame_ids)]
                ),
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
