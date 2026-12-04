import unittest

import numpy as np

from backend.app.services.trake.service import TrakeService


class FakeEmbedder:
    def encode_texts(self, _texts):
        return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)


class FakeStore:
    def search(self, _vectors, _limit):
        return [
            [{"video_id": "L21_V002", "score": 0.9}, {"video_id": "L21_V001", "score": 0.8}],
            [{"video_id": "L21_V001", "score": 0.9}, {"video_id": "L21_V002", "score": 0.8}],
        ]

    def video_frames(self, video_id, with_embedding=False):
        ordered = video_id == "L21_V001"
        embeddings = ([0.1, 0.1], [1, 0], [0, 1], [0.1, 0.1]) if ordered else ([0.1, 0.1], [0, 1], [1, 0], [0.1, 0.1])
        return [
            {"video_id": video_id, "frame_idx": idx, "fps": 10.0, "embedding": vector}
            for idx, vector in zip((10, 20, 30, 40), embeddings)
        ]


class FakeLibrary:
    def video_path(self, _video_id):
        return None

    def keyframe_path(self, _frame_id):
        return None


class TrakeServiceTests(unittest.TestCase):
    def test_local_candidate_scores_are_normalized_per_event(self):
        normalized = TrakeService._normalize_candidate_scores(np.asarray([0.2, 0.3, 0.7], dtype=np.float32))
        np.testing.assert_allclose(normalized, [0.0, 0.2, 1.0], atol=1e-6)

    def test_search_ranks_ordered_video_and_maps_real_frames(self):
        service = TrakeService(store=FakeStore(), embedder=FakeEmbedder(), library=FakeLibrary())

        result = service.search(["one", "two"], top_videos=2, candidate_videos=2, lambda_per_second=0.0, refine=False)

        best = result["answers"][0]
        self.assertEqual(best["video_id"], "L21_V001")
        self.assertEqual(best["frame_ids"], [20, 30])
        self.assertEqual([frame["timestamp"] for frame in best["frames"]], [2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
