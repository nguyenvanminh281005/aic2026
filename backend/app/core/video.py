"""Frame-accurate video access with PyAV.

decord is deliberately not used: once a decord reader has decoded frames, every
CUDA forward pass in the same process leaks host memory (~0.7 GB each with
SigLIP2), which exhausted RAM and froze the machine during TRAKE refinement.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import av
import numpy as np

# Requested frames further apart than this are reached by seeking instead of decoding through.
SEEK_GAP_SECONDS = 4.0


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps


@lru_cache(maxsize=1024)
def probe(path: Path) -> VideoInfo:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0)
        if fps <= 0:
            raise ValueError(f"Could not read FPS of {path}")
        frame_count = stream.frames
        if not frame_count:
            seconds = float(stream.duration * stream.time_base) if stream.duration else container.duration / av.time_base
            frame_count = int(round(seconds * fps))
        return VideoInfo(fps, frame_count, stream.codec_context.width, stream.codec_context.height)


def _runs(frame_ids: list[int], max_gap: int) -> Iterator[list[int]]:
    run = [frame_ids[0]]
    for frame_id in frame_ids[1:]:
        if frame_id - run[-1] > max_gap:
            yield run
            run = []
        run.append(frame_id)
    yield run


def read_frames(path: Path, frame_ids: Iterable[int]) -> dict[int, np.ndarray]:
    """RGB arrays for the requested frame indices; indices past the end are skipped."""
    wanted = sorted(set(int(frame_id) for frame_id in frame_ids if frame_id >= 0))
    if not wanted:
        return {}
    info = probe(path)
    output: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        for run in _runs(wanted, max(1, int(SEEK_GAP_SECONDS * info.fps))):
            # Seek lands on the keyframe at or before the target; decode forward from there.
            container.seek(int((start + run[0] / info.fps) / stream.time_base), stream=stream, backward=True)
            pending = set(run)
            for frame in container.decode(stream):
                index = int(round((frame.time - start) * info.fps))
                if index in pending:
                    output[index] = frame.to_ndarray(format="rgb24")
                    pending.discard(index)
                if not pending or index > run[-1]:
                    break
    return output


def read_frame(path: Path, frame_idx: int) -> np.ndarray | None:
    return read_frames(path, [frame_idx]).get(frame_idx)
