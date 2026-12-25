"""Find and read the slides of lecture videos into data_aic/text/slides.json (see services/slides.py).

Lecture keyframes come every ~2.5 s, so one slide fills dozens of them. Two resumable steps, cached per video
under data_aic/text/slides/:
  1. Quiet runs between changes are slides. The last keyframe of a run, with all the text on it, stands for the slide;
     a slide shown again later in the video is not repeated.
  2. PP-OCRv6 reads that keyframe, and a few earlier ones when a small board changed without starting a new run.

Only these keyframes are embedded and indexed afterwards (embed_keyframes, index_milvus).

    pip install -r backend/requirements-extract.txt
    python -m backend.scripts.build_slides --groups L25
"""

import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image, ImageFilter
from tqdm import tqdm

from backend.app.core.config import settings, split_csv
from backend.app.core.library import library, parse_frame_id, video_fps

# Two pictures differ where a pixel moves by more than this many grey levels ...
PIXEL_CHANGE = 28
# ... and a new slide starts when that is the case for this share of the picture. A gesture changes about 1%.
NEW_SLIDE = 0.04
SAME_SLIDE = 0.02
SMALL_CHANGE = 0.008
LOOK_AGAIN_EVERY = 16  # keyframes, ~40 s
BLANK_DEVIATION = 12
# Fewer letters than this is a logo, an empty board or only the teacher.
MIN_LETTERS = 30
MIN_CONFIDENCE = 0.5


def thumbnail(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        image.draft("L", (320, 180))
        small = image.convert("L").resize((160, 90), Image.BILINEAR).filter(ImageFilter.BoxBlur(1))
        return np.asarray(small, np.int16)


def change(a: np.ndarray, b: np.ndarray) -> float:
    return float((np.abs(a - b) > PIXEL_CHANGE).mean())


def find_slides(pictures: list[np.ndarray]) -> list[dict]:
    """Slides as positions in `pictures`: first and last of the run, and which ones to read."""
    slides, start = [], 0
    for end in range(len(pictures)):
        if end + 1 < len(pictures) and change(pictures[end], pictures[end + 1]) <= NEW_SLIDE:
            continue
        first, start = start, end + 1
        if first == end or pictures[end].std() < BLANK_DEVIATION:
            continue  # passing by, or a blank picture
        looks = [end]
        for i in range(end - LOOK_AGAIN_EVERY, first, -LOOK_AGAIN_EVERY):
            if min(change(pictures[i], pictures[j]) for j in looks) > SMALL_CHANGE:
                looks.append(i)
        known = next((s for s in slides if change(pictures[end], pictures[s["last"]]) < SAME_SLIDE), None)
        if known:
            known["read"] += looks[1:]
        else:
            slides.append({"first": first, "last": end, "read": looks})
    return slides


def slides_of(video_id: str) -> tuple[str, list[dict]]:
    paths = sorted((settings.keyframe_dir / video_id).glob("*.jpg"))
    frames = [parse_frame_id(path.stem)[1] for path in paths]
    return video_id, [
        {"first_frame": frames[s["first"]], "frame": frames[s["last"]], "read": [frames[i] for i in s["read"]]}
        for s in find_slides([thumbnail(path) for path in paths])
    ]


def read_slide(video_id: str, frames: list[int], ocr) -> str:
    lines: dict[str, None] = {}  # keeps the order, drops repeats
    for frame in frames:
        with Image.open(settings.keyframe_dir / video_id / f"{video_id}_frame_{frame:06d}.jpg") as image:
            picture = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        result = ocr.predict(picture)[0]
        lines |= {text: None for text, score in zip(result["rec_texts"], result["rec_scores"]) if score > MIN_CONFIDENCE}
    return " ".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", default="L25", help="Video groups that are lectures with slides")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    groups = split_csv(args.groups)
    videos = [d.name for d in sorted(settings.keyframe_dir.iterdir()) if d.name.split("_")[0] in groups]
    cache = settings.slides_path.parent / "slides"
    cache.mkdir(parents=True, exist_ok=True)
    missing = [v for v in videos if not (cache / f"{v}.json").exists()]
    if missing:
        from paddleocr import PaddleOCR

        with Pool(args.workers) as pool:
            found = dict(pool.imap(slides_of, missing))
        ocr = PaddleOCR(
            text_detection_model_name="PP-OCRv6_medium_det",
            text_recognition_model_name="PP-OCRv6_medium_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        for video_id in tqdm(missing, unit="video"):
            slides = [slide | {"text": read_slide(video_id, slide["read"], ocr)} for slide in found[video_id]]
            data = {"fps": video_fps(library.video_path(video_id)), "slides": slides}
            (cache / f"{video_id}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    rows = []
    for video_id in videos:
        data = json.loads((cache / f"{video_id}.json").read_text(encoding="utf-8"))
        for slide in data["slides"]:
            if len(re.findall(r"[^\W_]", slide["text"])) >= MIN_LETTERS:
                rows.append({
                    "video_id": video_id,
                    "frame": slide["frame"],
                    "first_frame": slide["first_frame"],
                    "fps": data["fps"],
                    "text": slide["text"],
                })
    settings.slides_path.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    logger.info(f"Wrote {len(rows)} slides of {len(videos)} videos to {settings.slides_path}")


if __name__ == "__main__":
    main()
