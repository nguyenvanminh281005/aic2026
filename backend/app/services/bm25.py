"""BM25 over accent-free syllables and syllable pairs, for text read on screen.

On-screen text is read with accents missing, and most Vietnamese words are two syllables.
"""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

from backend.app.services.diacritics import fold

K1, B = 1.2, 0.75


def terms(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", fold(text))
    return words + [f"{first}_{second}" for first, second in zip(words, words[1:])]


class BM25:
    def __init__(self, texts: Sequence[str]):
        self.size = len(texts)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths = []
        for i, text in enumerate(texts):
            counts = Counter(terms(text))
            self._lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((i, count))
        self._mean_length = sum(self._lengths) / max(self.size, 1)

    def idf(self, term: str) -> float:
        found = len(self.postings.get(term, ()))
        return math.log(1 + (self.size - found + 0.5) / (found + 0.5))

    def scores(self, wanted: set[str]) -> dict[int, float]:
        """Score of every text sharing a term with the prompt, as a share (0-1) of the best score possible."""
        scores: dict[int, float] = defaultdict(float)
        for term in wanted:
            weight = self.idf(term)
            for i, count in self.postings.get(term, ()):
                saturation = count + K1 * (1 - B + B * self._lengths[i] / self._mean_length)
                scores[i] += weight * count * (K1 + 1) / saturation
        best = sum(self.idf(term) * (K1 + 1) for term in wanted)
        return {i: score / best for i, score in scores.items()}
