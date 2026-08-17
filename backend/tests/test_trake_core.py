import itertools
import unittest

import numpy as np

from backend.app.services.trake.core import (
    EventCandidates,
    RankedVideoCandidates,
    build_submission,
    dante_align,
    enumerate_ordered_tuples,
    final_score,
    r_score_trake,
)


class TrakeCoreTests(unittest.TestCase):
    def test_time_aware_dante_matches_brute_force(self):
        rng = np.random.default_rng(2026)
        for _trial in range(200):
            event_count = int(rng.integers(2, 5))
            frame_count = int(rng.integers(event_count, 10))
            scores = rng.normal(size=(event_count, frame_count))
            positions = np.cumsum(rng.uniform(0.1, 5.0, size=frame_count))
            lam = float(rng.choice([0.0, 0.001, 0.01, 0.1]))

            actual, path = dante_align(scores, positions=positions, lam=lam)
            expected = -np.inf
            for combo in itertools.combinations(range(frame_count), event_count):
                value = sum(scores[index, frame] for index, frame in enumerate(combo))
                value -= lam * (positions[combo[-1]] - positions[combo[0]])
                expected = max(expected, value)

            self.assertAlmostEqual(actual, expected)
            self.assertTrue(np.all(np.diff(path) > 0))

    def test_time_penalty_is_independent_of_keyframe_density(self):
        sparse_scores = np.asarray([[1.0, 0.0, 0.9], [0.0, 0.0, 1.0]])
        dense_scores = np.asarray(
            [[1.0, 0.0, 0.0, 0.0, 0.9], [0.0, 0.0, 0.0, 0.0, 1.0]]
        )
        sparse_time = np.asarray([0.0, 5.0, 10.0])
        dense_time = np.asarray([0.0, 2.5, 5.0, 7.5, 10.0])

        sparse_value, _ = dante_align(sparse_scores, sparse_time, lam=0.01)
        dense_value, _ = dante_align(dense_scores, dense_time, lam=0.01)

        self.assertAlmostEqual(sparse_value, dense_value)

    def test_ordered_tuple_enumeration_rejects_swapped_events(self):
        candidates = [
            EventCandidates((300, 100), (1.0, 0.8)),
            EventCandidates((200, 400), (1.0, 0.7)),
            EventCandidates((250, 500), (1.0, 0.6)),
        ]

        answers = enumerate_ordered_tuples(candidates, limit=20)

        self.assertTrue(answers)
        self.assertTrue(all(np.all(np.diff(frames) > 0) for frames, _ in answers))
        self.assertNotIn((300, 200, 250), [frames for frames, _ in answers])

    def test_submission_hedges_videos_before_rank_five(self):
        ranked = []
        for video_index in range(3):
            ranked.append(
                RankedVideoCandidates(
                    video_id=f"L01_V00{video_index + 1}",
                    video_score=1.0 - video_index * 0.1,
                    events=(
                        EventCandidates((10, 20, 30), (0.9, 0.8, 0.7)),
                        EventCandidates((100, 110, 120), (0.9, 0.8, 0.7)),
                    ),
                )
            )

        answers = build_submission(ranked, total=20, min_gap=1)
        first_five_videos = [answer.video_id for answer in answers[:5]]

        self.assertEqual(first_five_videos[0], "L01_V001")
        self.assertIn("L01_V002", first_five_videos)
        self.assertIn("L01_V003", first_five_videos)
        self.assertTrue(
            all(np.all(np.diff(answer.frame_ids) > 0) for answer in answers)
        )
        self.assertEqual(
            len({(answer.video_id, answer.frame_ids) for answer in answers}),
            len(answers),
        )

    def test_official_metric_examples(self):
        scores = [0.5, 0.1, 0.8] + [0.1] * 11 + [0.6] + [0.0] * 85
        self.assertAlmostEqual(final_score(scores), 0.74)

        windows = [(95, 105), (145, 155), (195, 205), (245, 255)]
        self.assertEqual(
            r_score_trake(
                ("L10_V010", [101, 156, 203, 251]),
                "L10_V010",
                windows,
            ),
            0.75,
        )
        self.assertEqual(
            r_score_trake(
                ("L10_V011", [101, 151, 203, 251]),
                "L10_V010",
                windows,
            ),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
