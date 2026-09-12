import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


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
    pymilvus.DataType = types.SimpleNamespace(
        INT64="INT64",
        FLOAT="FLOAT",
        VARCHAR="VARCHAR",
        FLOAT_VECTOR="FLOAT_VECTOR",
    )
    sys.modules["pymilvus"] = pymilvus

from backend.app.db.milvus_ops import MilvusService
from backend.scripts import import_metadata


class FakeSchema:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.fields = []

    def add_field(self, **kwargs):
        self.fields.append(kwargs)


class FakeMilvusClient:
    def __init__(self, existing_description=None):
        self.existing_description = existing_description
        self.schema = None
        self.rows = []
        self.flush_count = 0

    def has_collection(self, _collection_name):
        return self.existing_description is not None

    def describe_collection(self, collection_name):
        return self.existing_description

    def create_schema(self, **kwargs):
        self.schema = FakeSchema(**kwargs)
        return self.schema

    def create_collection(self, collection_name, schema):
        self.created_collection = (collection_name, schema)

    def prepare_index_params(self):
        return types.SimpleNamespace(add_index=lambda **_kwargs: None)

    def create_index(self, **_kwargs):
        return None

    def insert(self, collection_name, data):
        self.rows.extend(data)
        return {"ids": list(range(len(data)))}

    def flush(self, _collection_name):
        self.flush_count += 1


class MilvusImportTests(unittest.TestCase):
    def test_schema_uses_auto_id_primary_key_and_expected_fields(self):
        service = MilvusService()
        service.client = FakeMilvusClient()

        service.create_collection()

        self.assertTrue(service.client.schema.options["auto_id"])
        fields = {
            field["field_name"]: field
            for field in service.client.schema.fields
        }
        self.assertTrue(fields["id"]["is_primary"])
        self.assertTrue(fields["id"]["auto_id"])
        self.assertIn("shot_id", fields)
        self.assertIn("video_source", fields)
        self.assertIn("siglip_embedding", fields)
        self.assertIn("qwen_embedding", fields)
        self.assertIn("ocr_text", fields)
        self.assertIn("asr_text", fields)
        self.assertIn("detect_object", fields)
        self.assertNotIn("frame_idx", fields)
        self.assertNotIn("start_time", fields)
        self.assertNotIn("end_time", fields)

    def test_old_collection_schema_is_rejected(self):
        service = MilvusService()
        service.client = FakeMilvusClient({
            "fields": [
                {"name": "id", "is_primary": True},
                {"name": "shot_id", "is_primary": False},
            ],
        })

        with self.assertRaisesRegex(RuntimeError, "missing fields"):
            service.create_collection()

    def test_insert_data(self):
        service = MilvusService()
        service.client = FakeMilvusClient()

        service.insert_data([{"shot_id": "frame-1", "ocr_text": "text1"}])
        service.insert_data([{"shot_id": "frame-2", "ocr_text": "text2"}])

        self.assertEqual(len(service.client.rows), 2)
        self.assertEqual(service.client.rows[0]["shot_id"], "frame-1")
        self.assertEqual(service.client.rows[1]["shot_id"], "frame-2")

    def test_import_maps_fields_to_milvus(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.parquet"
            pd.DataFrame([
                {
                    "video_source": "L01_V001.mp4",
                    "shot_id": "L01_V001_frame_000123",
                    "visual_embedding": json.dumps(
                        [0.1] * import_metadata.milvus_service.siglip_dim
                    ),
                    "qwen_embedding": json.dumps(
                        [0.2] * import_metadata.milvus_service.qwen_dim
                    ),
                    "ocr_text": "Xin Chao",
                    "asr_text": "",
                    "detected_objects": "[]",
                }
            ]).to_parquet(path, index=False)

            batches = []
            with patch.object(
                import_metadata.milvus_service,
                "insert_data",
                side_effect=lambda batch: batches.append(batch),
            ):
                count = import_metadata.process_parquet_file(str(path))

        self.assertEqual(count, 1)
        self.assertEqual(batches[0][0]["video_source"], "L01_V001.mp4")
        self.assertEqual(batches[0][0]["shot_id"], "L01_V001_frame_000123")
        self.assertEqual(batches[0][0]["ocr_text"], "xin chao")
        self.assertEqual(batches[0][0]["detect_object"], "[]")
        self.assertNotIn("id", batches[0][0])
        self.assertNotIn("frame_idx", batches[0][0])
        self.assertNotIn("start_time", batches[0][0])
        self.assertNotIn("end_time", batches[0][0])
        self.assertEqual(len(batches[0][0]["siglip_embedding"]), import_metadata.milvus_service.siglip_dim)
        self.assertEqual(len(batches[0][0]["qwen_embedding"]), import_metadata.milvus_service.qwen_dim)


if __name__ == "__main__":
    unittest.main()
