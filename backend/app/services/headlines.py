"""News headlines shown on screen, searched next to the visual index.

`scripts/build_headlines.py` reads the headline bar of every bulletin into data_aic/text/headlines.json.
A prompt is matched with BM25 (services/bm25.py). A headline that explains enough of
the prompt lifts the keyframes of its story; other prompts keep their visual ranking untouched.
"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from backend.app.core.config import settings
from backend.app.services.bm25 import BM25, terms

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
        self._bm25 = BM25([headline.text for headline in headlines])
        self._information = [
            sum(self._bm25.idf(term) for term in set(terms(headline.text))) or 1.0 for headline in headlines
        ]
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

    def search(self, prompt: str) -> list[tuple[Headline, float]]:
        """Matching headlines, best first, each with the strength (0-1) of its match."""
        wanted = set(terms(prompt))
        shared: dict[int, float] = defaultdict(float)
        pairs: Counter = Counter()
        for term in wanted:
            weight = self._bm25.idf(term)
            for i, _ in self._bm25.postings.get(term, ()):
                shared[i] += weight
                pairs[i] += "_" in term
        matches = []
        for i, of_prompt in self._bm25.scores(wanted).items():
            of_headline = shared[i] / self._information[i]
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
