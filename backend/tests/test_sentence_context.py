import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from backend.app.services.headlines import Headline, HeadlineIndex
from backend.app.services.retrieval import SLIDE_WEIGHT, Retrieval
from backend.app.services.sentence_context import MAX_SENTENCES, ContextIndex, sentences
from backend.app.services.slides import Slide, SlideIndex

SPACE = SimpleNamespace(dims=[3, 2], keyframes=lambda parts: np.concatenate(parts, axis=1))


def make_index(sizes=(40, 1, 25), seed=0):
    rng = np.random.default_rng(seed)
    videos = {
        f"L21_V{i:03d}": {
            "frame_idx": np.sort(rng.choice(5000, size, replace=False)),
            "fps": 25.0,
            "siglip2": rng.standard_normal((size, 3)).astype(np.float32),
            "pe_core": rng.standard_normal((size, 2)).astype(np.float32),
        }
        for i, size in enumerate(sizes, start=1)
    }
    return ContextIndex(lambda: videos, SPACE), videos


def brute_force(videos, whole, by_sentence, lifts=()):
    expected = {}
    for video_id, video in videos.items():
        vectors = np.concatenate([video["siglip2"], video["pe_core"]], axis=1)
        seconds = video["frame_idx"] / video["fps"]
        for i, frame in enumerate(video["frame_idx"]):
            near = np.abs(seconds - seconds[i]) <= 30
            context = np.mean([(vectors[near] @ sentence).max() for sentence in by_sentence])
            lift = next((p for v, a, b, p in lifts if v == video_id and a <= frame <= b), 0)
            expected[f"{video_id}_frame_{frame:06d}"] = (vectors[i] @ whole + context) / 2 + lift
    return expected


class SentencesTests(unittest.TestCase):
    def test_one_sentence_is_not_split(self):
        for prompt in ("", "một người đi xe đạp", "Một người đi xe đạp trên đường ngập.", "Hay. Một người đi xe đạp."):
            self.assertEqual(sentences(prompt), [], prompt)

    def test_splits_on_punctuation_and_lines(self):
        self.assertEqual(
            sentences("Phóng viên đứng nói. Sau đó là đường ngập!\n- Xe tải 2.5 tấn đi qua"),
            ["Phóng viên đứng nói.", "Sau đó là đường ngập!", "Xe tải 2.5 tấn đi qua"],
        )

    def test_many_fragments_are_grouped_without_losing_text(self):
        prompt = "\n".join(f"fragment {i:03d}" for i in range(70))
        parts = sentences(prompt)
        self.assertEqual(len(parts), MAX_SENTENCES)
        self.assertEqual(" ".join(parts).split(), prompt.split())


class ContextIndexTests(unittest.TestCase):
    def test_matches_brute_force_within_each_video(self):
        for seed in range(5):
            index, videos = make_index(seed=seed)
            rng = np.random.default_rng(seed)
            whole, *by_sentence = rng.standard_normal((4, 5)).astype(np.float32)
            lifts = [("L21_V001", 500, 2500, 2.0), ("L21_V001", 2000, 4000, 1.0), ("L99_V001", 0, 9, 9.0)]
            expected = brute_force(videos, whole, by_sentence, lifts)
            rows = index.search(whole, by_sentence, 1000, lifts)
            self.assertEqual(len(rows), 66)
            for row in rows:
                self.assertAlmostEqual(row["score"], expected[row["frame_id"]], places=4)
            self.assertEqual([r["score"] for r in rows], sorted((r["score"] for r in rows), reverse=True))
            top = index.search(whole, by_sentence, 7, lifts)
            self.assertEqual([r["frame_id"] for r in top], [r["frame_id"] for r in rows[:7]])


class RetrievalWithContextTests(unittest.TestCase):
    def setUp(self):
        self.index, self.videos = make_index()
        self.store, self.embedder = Mock(), Mock()
        self.store.search.return_value = [[]]
        self.embedder.encode_texts.side_effect = lambda texts: np.ones((len(texts), 5), dtype=np.float32)

    def retrieval(self, headlines=(), slides=()):
        return Retrieval(self.store, self.embedder, HeadlineIndex(list(headlines)), self.index, SlideIndex(slides))

    def test_single_sentence_still_asks_milvus(self):
        self.retrieval().search("một người đi xe đạp", "", "", 5)
        self.embedder.encode_texts.assert_called_once_with(["một người đi xe đạp"])
        self.store.search.assert_called_once()

    def test_several_sentences_are_encoded_in_one_batch(self):
        prompt = "Phóng viên đứng nói. Sau đó là đường ngập."
        rows = self.retrieval().search(prompt, "", "", 5)
        self.embedder.encode_texts.assert_called_once_with([prompt, "Phóng viên đứng nói.", "Sau đó là đường ngập."])
        self.store.search.assert_not_called()
        self.assertEqual(len(rows), 5)

    def test_prompt_longer_than_one_passage(self):
        prompt = "Một người đi xe đạp trên con đường ngập nước. " * 20
        rows = self.retrieval().search(prompt.strip(), "", "", 5)
        self.assertEqual(len(rows), 5)

    def test_matching_headline_is_shown(self):
        story = Headline("L21_V003", 0, 5000, 25.0, "chay lon tai kho xuong phe lieu", "Cháy lớn tại kho xưởng phế liệu")
        prompt = "Bản tin cháy lớn tại kho xưởng phế liệu. Sau đó là lính cứu hỏa phun nước."
        rows = self.retrieval([story]).search(prompt, "", "", 100)
        for row in rows:
            self.assertNotIn("lift", row)
            self.assertEqual(row.get("headline_match", False), row["video_id"] == "L21_V003")

    def test_matching_slide_is_lifted(self):
        frame = int(self.videos["L21_V003"]["frame_idx"][4])
        slide = Slide("L21_V003", frame, 0, 25.0, "Phong xa la hien tuong hat nhan khong ben vung")
        prompt = "Bài giảng về phóng xạ. Hạt nhân không bền vững."
        plain, lifted = (
            {row["frame_id"]: row["score"] for row in self.retrieval(slides=slides).search(prompt, "", "", 100)}
            for slides in ((), (slide,))
        )
        strength = SlideIndex([slide]).search(prompt)[0][1]
        gains = {frame_id: lifted[frame_id] - score for frame_id, score in plain.items()}
        self.assertAlmostEqual(gains.pop(f"L21_V003_frame_{frame:06d}"), SLIDE_WEIGHT * strength, places=4)
        self.assertTrue(all(abs(gain) < 1e-6 for gain in gains.values()))


if __name__ == "__main__":
    unittest.main()
