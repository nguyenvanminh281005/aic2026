import asyncio
import unittest
from unittest.mock import patch

import numpy as np

from backend.app.api.v1.endpoints import search


class FakeMilvusClient:
    def load_collection(self, collection_name):
        self.collection_name = collection_name

    def search(self, **kwargs):
        # Mirrors the real Milvus schema: frame_idx/start_time/end_time are
        # NOT stored fields, so build_frame_result() must derive frame_idx
        # from shot_id and the timestamp from frame_idx/fps.
        return [[{
            "id": 42,
            "distance": 0.875,
            "entity": {
                "video_source": "L30_V015.mp4",
                "shot_id": "L30_V015_frame_006558",
                "ocr_text": "Tac gia: Ngoc Phuong",
                "asr_text": "",
                "detect_object": "[]",
            },
        }]]

    def query(self, **kwargs):
        raise AssertionError("Vector-only search must not issue a scalar query")


class SearchResultTest(unittest.TestCase):
    def test_normalize_milvus_hit_flattens_entity(self):
        hit = search.normalize_milvus_hit({
            "id": 7,
            "distance": 0.75,
            "entity": {"video_source": "L01_V001.mp4", "shot_id": "frame-1"},
        })

        self.assertEqual(hit["id"], 7)
        self.assertEqual(hit["distance"], 0.75)
        self.assertEqual(hit["video_source"], "L01_V001.mp4")
        self.assertEqual(hit["shot_id"], "frame-1")
        self.assertNotIn("entity", hit)

    def test_vector_only_query_returns_cosine_and_entity_metadata(self):
        original_client = search.milvus_service.client
        search.milvus_service.client = FakeMilvusClient()
        # Seed a known fps so the frame_idx/fps timestamp calc is deterministic
        # instead of falling back to the 25.0 default (no real video file here).
        search._load_metadata_cache()["L30_V015"] = {"fps": 30.0, "success": True}
        try:
            with patch.object(
                search.qwen_embedding_service,
                "_model",
                object(),
            ), patch.object(
                search.qwen_embedding_service,
                "get_text_embedding",
                return_value=np.array([1.0, 0.0], dtype=np.float32),
            ):
                results = asyncio.run(search.execute_query(
                    search.QueryParams(text="a television author credit", model="qwen"),
                    limit=1,
                ))
        finally:
            search.milvus_service.client = original_client
            del search._VIDEO_METADATA_CACHE["L30_V015"]

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["frame_id"], "L30_V015_frame_006558")
        self.assertEqual(results[0]["video_id"], "L30_V015")
        self.assertEqual(results[0]["frame_idx"], 6558)
        self.assertEqual(
            results[0]["image_url"],
            "/video-frame/L30_V015/6558",
        )
        # 6558 / 30.0 fps
        self.assertAlmostEqual(results[0]["timestamp"], 218.6)
        self.assertAlmostEqual(results[0]["end_time"], 218.6)
        self.assertAlmostEqual(results[0]["score"], 0.875)
        self.assertEqual(results[0]["ocr_text"], "Tac gia: Ngoc Phuong")


if __name__ == "__main__":
    unittest.main()
