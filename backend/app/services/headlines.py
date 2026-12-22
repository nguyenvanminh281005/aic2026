"""News headlines shown on screen, searched next to the visual index.

`scripts/build_headlines.py` reads the headline bar of every bulletin into data_aic/text/headlines.json.
A prompt is matched with BM25 over accent-free syllables and syllable pairs (most Vietnamese words are
two syllables), because on-screen text is read with accents missing. A headline that explains enough of
the prompt lifts the keyframes of its story; other prompts keep their visual ranking untouched.
"""

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from backend.app.core.config import settings
from backend.app.services.diacritics import fold

K1, B = 1.2, 0.75
# A headline matches when it covers this share of the prompt's information (short prompts about the news story) ...
MIN_PROMPT_SHARE = 0.15
# ... or when the prompt covers this share of the headline, with at least two whole words in common (long prompts that
# describe the scene and only mention the story). Chosen on the dev half of data_aic/experiments/x02_testset.
MIN_HEADLINE_SHARE = 0.35
MIN_SHARED_PAIRS = 2
MAX_STORIES = 20
# A headline speaks for its story: from shortly before it appears until a while after it was last seen.
SECONDS_BEFORE, SECONDS_AFTER = 5.0, 40.0
LABEL_SECONDS_AFTER = 10.0


def terms(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", fold(text))
    return words + [f"{first}_{second}" for first, second in zip(words, words[1:])]


@dataclass(frozen=True)
class Headline:
    video_id: str
    first_frame: int
    last_frame: int
    fps: float
    text: str  # as read on screen, used for matching
    title: str = ""  # with correct accents, used for display

    @property
    def frame_range(self) -> tuple[int, int]:
        return (
            max(0, int(self.first_frame - SECONDS_BEFORE * self.fps)),
            int(self.last_frame + SECONDS_AFTER * self.fps),
        )


class HeadlineIndex:
    def __init__(self, headlines: list[Headline]):
        self.headlines = headlines
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths = []
        for i, headline in enumerate(headlines):
            counts = Counter(terms(headline.text))
            self._lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self._postings[term].append((i, count))
        self._information = [
            sum(self._idf(term) for term in set(terms(headline.text))) or 1.0 for headline in headlines
        ]
        self._mean_length = sum(self._lengths) / max(len(headlines), 1)
        self._by_video: dict[str, list[Headline]] = defaultdict(list)
        for headline in headlines:
            self._by_video[headline.video_id].append(headline)

    @classmethod
    def load(cls, path: Path) -> "HeadlineIndex":
        if not path.is_file():
            return cls([])
        rows = json.loads(path.read_text(encoding="utf-8"))
        logger.info(f"{len(rows)} headlines from {path}")
        return cls([Headline(**row) for row in rows])

    def _idf(self, term: str) -> float:
        found = len(self._postings.get(term, ()))
        return math.log(1 + (len(self.headlines) - found + 0.5) / (found + 0.5))

    def search(self, prompt: str) -> list[tuple[Headline, float]]:
        """Matching headlines, best first, each with the strength (0-1) of its match."""
        wanted = set(terms(prompt))
        if not wanted or not self.headlines:
            return []
        scores: dict[int, float] = defaultdict(float)
        shared: dict[int, float] = defaultdict(float)
        pairs: Counter = Counter()
        for term in wanted:
            weight = self._idf(term)
            for i, count in self._postings.get(term, ()):
                saturation = count + K1 * (1 - B + B * self._lengths[i] / self._mean_length)
                scores[i] += weight * count * (K1 + 1) / saturation
                shared[i] += weight
                pairs[i] += "_" in term
        best = sum(self._idf(term) * (K1 + 1) for term in wanted)
        matches = []
        for i, score in scores.items():
            of_prompt, of_headline = score / best, shared[i] / self._information[i]
            if of_headline >= MIN_HEADLINE_SHARE and pairs[i] >= MIN_SHARED_PAIRS:
                matches.append((max(of_prompt, of_headline), i))
            elif of_prompt >= MIN_PROMPT_SHARE:
                matches.append((of_prompt, i))
        matches.sort(key=lambda match: (-match[0], match[1]))
        return [(self.headlines[i], strength) for strength, i in matches[:MAX_STORIES]]

    def title_at(self, video_id: str, frame_idx: int) -> str | None:
        """Title of the story on screen around a keyframe. Narrower than `frame_range`: a wrong label is worse than none."""
        titles = [
            (headline.first_frame, headline.title)
            for headline in self._by_video.get(video_id, ())
            if headline.title
            and headline.first_frame - SECONDS_BEFORE * headline.fps
            <= frame_idx
            <= headline.last_frame + LABEL_SECONDS_AFTER * headline.fps
        ]
        return max(titles)[1] if titles else None


headline_index = HeadlineIndex.load(settings.headlines_path)
