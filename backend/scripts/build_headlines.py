"""Read the news headlines shown on screen into data_aic/text/headlines.json (see services/headlines.py).

Three resumable steps, cached per video under data_aic/text/headlines/:
  1. PP-OCRv6 reads the headline bar of every keyframe. Fast, but it drops Vietnamese accents.
  2. Repeats of one headline are joined into a single entry with its time span.
  3. A local vision model (Ollama) re-reads each entry once to get the accents right, for display.

    pip install -r backend/requirements-extract.txt
    python -m backend.scripts.build_headlines                 # groups L21,L22
    python -m backend.scripts.build_headlines --skip_titles   # steps 1 and 2 only
"""

import argparse
import base64
import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

import numpy as np
from loguru import logger
from PIL import Image
from tqdm import tqdm

from backend.app.core.config import settings, split_csv
from backend.app.core.library import library, make_frame_id, parse_frame_id, video_fps
from backend.app.services.diacritics import fold

# Layout of the "60 Giây" bulletins at 1280x720: the headline bar sits right above the ticker (y > 648).
FRAME_SIZE = (1280, 720)
BAR_TOP, BAR_BOTTOM = 560, 645
MIN_RED_SHARE = 0.25
MIN_LETTERS = 12
SAME_HEADLINE_SECONDS = 60
SAME_HEADLINE_RATIO = 0.7
TITLE_PROMPT = (
    "This is the headline bar of a Vietnamese TV news story. Copy the headline exactly, with all Vietnamese "
    'accents, in sentence case (keep names capitalised). JSON only: {"title": "<headline>"}'
)


def headline_bar(path) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != FRAME_SIZE:
            image = image.resize(FRAME_SIZE)
        return np.asarray(image)[BAR_TOP:BAR_BOTTOM]


def is_red(bar: np.ndarray) -> bool:
    red, green, blue = (bar[..., i].astype(int) for i in range(3))
    return bool(((red > 110) & (red - green > 60) & (red - blue > 60)).mean() >= MIN_RED_SHARE)


def read_bars(video_id: str, ocr, pool) -> list[dict]:
    rows = []
    paths = sorted((settings.keyframe_dir / video_id).glob("*.jpg"))
    for path, bar in zip(paths, pool.map(headline_bar, paths)):
        if not is_red(bar):
            continue
        result = ocr.predict(bar[:, :, ::-1].copy())[0]
        lines = [
            (int(box[1]), text)
            for text, score, box in zip(result["rec_texts"], result["rec_scores"], result["rec_boxes"])
            if score > 0.6 and len(text) > 5 and box[1] < 72
        ]
        if lines:
            rows.append({"frame": parse_frame_id(path.stem)[1], "text": " ".join(text for _, text in sorted(lines))})
    return rows


def join_repeats(rows: list[dict], fps: float) -> list[dict]:
    """Consecutive readings of one headline → one entry; the longest reading wins."""
    entries: list[dict] = []
    for row in rows:
        text = fold(row["text"])
        if len(re.sub(r"[^a-z0-9]", "", text)) < MIN_LETTERS:
            continue
        last = entries[-1] if entries else None
        if (
            last
            and row["frame"] - last["last_frame"] < SAME_HEADLINE_SECONDS * fps
            and SequenceMatcher(None, text, fold(last["text"])).ratio() > SAME_HEADLINE_RATIO
        ):
            last["last_frame"] = row["frame"]
            if len(row["text"]) > len(last["text"]):
                last["text"], last["best_frame"] = row["text"], row["frame"]
        else:
            entries.append({"first_frame": row["frame"], "last_frame": row["frame"], "best_frame": row["frame"], "text": row["text"]})
    return entries


def read_title(video_id: str, frame_idx: int, model: str, host: str) -> str:
    path = settings.keyframe_dir / video_id / f"{make_frame_id(video_id, frame_idx)}.jpg"
    buffer = io.BytesIO()
    with Image.open(path) as image:
        image.convert("RGB").resize(FRAME_SIZE).crop((280, BAR_TOP - 5, 1280, BAR_BOTTOM + 1)).save(buffer, "PNG")
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 120},
        "messages": [{"role": "user", "content": TITLE_PROMPT, "images": [base64.b64encode(buffer.getvalue()).decode()]}],
    }
    request = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return " ".join(json.loads(json.load(response)["message"]["content"])["title"].split())


def agrees(title: str, text: str) -> bool:
    """Guards against a title the vision model made up: it must share most letters with the OCR reading."""
    letters = [re.sub(r"[^a-z0-9]", "", fold(version)) for version in (title, text)]
    return SequenceMatcher(None, *letters).ratio() > 0.6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", default="L21,L22", help="Video groups that are news bulletins")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--skip_titles", action="store_true")
    args = parser.parse_args()

    groups = split_csv(args.groups)
    videos = [d.name for d in sorted(settings.keyframe_dir.iterdir()) if d.name.split("_")[0] in groups]
    cache = settings.headlines_path.parent / "headlines"
    cache.mkdir(parents=True, exist_ok=True)

    missing = [v for v in videos if not (cache / f"{v}.json").exists()]
    if missing:
        from paddleocr import PaddleOCR

        ocr = PaddleOCR(
            text_detection_model_name="PP-OCRv6_medium_det",
            text_recognition_model_name="PP-OCRv6_medium_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        with ThreadPoolExecutor(4) as pool:
            for video_id in tqdm(missing, unit="video"):
                fps = video_fps(library.video_path(video_id))
                entries = join_repeats(read_bars(video_id, ocr, pool), fps)
                (cache / f"{video_id}.json").write_text(json.dumps({"fps": fps, "entries": entries}, ensure_ascii=False))

    headlines = []
    for video_id in tqdm(videos, unit="video", mininterval=10):
        path = cache / f"{video_id}.json"
        data = json.loads(path.read_text())
        for entry in data["entries"]:
            if args.skip_titles or "title" in entry:
                continue
            try:
                title = read_title(video_id, entry["best_frame"], args.model, args.host)
            except (ValueError, KeyError) as exc:
                logger.warning(f"{video_id} frame {entry['best_frame']}: {exc}")
                title = ""
            entry["title"] = title if agrees(title, entry["text"]) else ""
        path.write_text(json.dumps(data, ensure_ascii=False))
        for entry in data["entries"]:
            headlines.append({
                "video_id": video_id,
                "first_frame": entry["first_frame"],
                "last_frame": entry["last_frame"],
                "fps": data["fps"],
                "text": entry["text"],
                "title": entry.get("title", ""),
            })
    settings.headlines_path.write_text(json.dumps(headlines, ensure_ascii=False, indent=0))
    logger.info(f"Wrote {len(headlines)} headlines, {sum(bool(h['title']) for h in headlines)} with a title, to {settings.headlines_path}")


if __name__ == "__main__":
    main()
