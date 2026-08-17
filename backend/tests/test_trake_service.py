import importlib.util
import sys
import types
import unittest

import numpy as np

if "loguru" not in sys.modules and importlib.util.find_spec("loguru") is None:
    logger = types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )
    sys.modules["loguru"] = types.SimpleNamespace(logger=logger)

if "pymilvus" not in sys.modules and importlib.util.find_spec("pymilvus") is None:
    pymilvus = types.ModuleType("pymilvus")
    pymilvus.MilvusClient = object
    pymilvus.DataType = types.SimpleNamespace()
    sys.modules["pymilvus"] = pymilvus

from backend.app.services.trake.service import TrakeService, normalize_milvus_hit


class FakeQwen:
    is_loaded = True

    def get_text_embeddings_batch(self, _events):
        return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)


class FakeSiglip:
    is_loaded = True


class FakeMilvusClient:
    def load_collection(self, _collection_name):
        return None

    def search(self, **_kwargs):
        return [
            [
                {
                    "distance": 0.9,
                    "entity": {"video_source": "L01_V002.mp4", "frame_idx": 30},
                },
                {
                    "distance": 0.8,
                    "entity": {"video_source": "L01_V001.mp4", "frame_idx": 20},
                },
            ],
            [
                {
                    "distance": 0.9,
                    "entity": {"video_source": "L01_V001.mp4", "frame_idx": 30},
                },
                {
                    "distance": 0.8,
                    "entity": {"video_source": "L01_V002.mp4", "frame_idx": 20},
                },
            ],
        ]

    def query(self, filter, **_kwargs):
        video_one = "L01_V001.mp4" in filter
        if video_one:
            embeddings = ([0.1, 0.1], [1.0, 0.0], [0.0, 1.0], [0.1, 0.1])
        else:
            embeddings = ([0.1, 0.1], [0.0, 1.0], [1.0, 0.0], [0.1, 0.1])
        source = "L01_V001.mp4" if video_one else "L01_V002.mp4"
        return [
            {
                "video_source": source,
                "shot_id": f"{source[:-4]}_frame_{frame_id:06d}",
                "frame_idx": frame_id,
                "start_time": frame_id / 10.0,
                "end_time": frame_id / 10.0 + 1.0,
                "qwen_embedding": list(embedding),
            }
            for frame_id, embedding in zip((10, 20, 30, 40), embeddings)
        ]


class FakeMilvus:
    collection_name = "test"
    qwen_dim = 2

    def __init__(self):
        self.client = FakeMilvusClient()


class TrakeServiceTests(unittest.TestCase):
    def test_local_candidate_scores_are_normalized_per_event(self):
        normalized = TrakeService._normalize_candidate_scores(
            np.asarray([0.2, 0.3, 0.7], dtype=np.float32)
        )
        np.testing.assert_allclose(normalized, [0.0, 0.2, 1.0], atol=1e-6)

    def test_normalize_milvus_entity(self):
        normalized = normalize_milvus_hit(
            {
                "id": "row-1",
                "distance": 0.75,
                "entity": {"video_source": "L01_V001.mp4", "frame_idx": 20},
            }
        )
        self.assertEqual(normalized["video_source"], "L01_V001.mp4")
        self.assertEqual(normalized["distance"], 0.75)

    def test_search_ranks_ordered_video_and_maps_real_frames(self):
        service = TrakeService(
            milvus=FakeMilvus(),
            qwen=FakeQwen(),
            siglip=FakeSiglip(),
            video_resolver=lambda _source: None,
        )

        result = service.search(
            ["event one", "event two"],
            initial_frames_per_event=10,
            candidate_videos=2,
            top_videos=2,
            lambda_per_second=0.0,
            refine=False,
            max_answers=10,
        )

        self.assertEqual(result["ranked_videos"][0]["video_id"], "L01_V001")
        self.assertEqual(
            [frame["frame_idx"] for frame in result["ranked_videos"][0]["coarse_frames"]],
            [20, 30],
        )
        self.assertEqual(result["answers"][0]["video_id"], "L01_V001")
        self.assertEqual(result["answers"][0]["frame_ids"], [20, 30])
        self.assertEqual(
            [frame["timestamp"] for frame in result["answers"][0]["frames"]],
            [2.0, 3.0],
        )
        self.assertEqual(result["answers"][0]["csv_line"], "L01_V001,20,30")


if __name__ == "__main__":
    unittest.main()
