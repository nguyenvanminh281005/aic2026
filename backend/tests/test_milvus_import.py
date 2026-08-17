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
        self.rows = {}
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

    def upsert(self, collection_name, data):
        for row in data:
            self.rows[row["shot_id"]] = dict(row)
        return {"upsert_count": len(data)}

    def flush(self, _collection_name):
        self.flush_count += 1


class MilvusImportTests(unittest.TestCase):
    def test_new_schema_uses_shot_id_primary_key_and_temporal_fields(self):
        service = MilvusService()
        service.client = FakeMilvusClient()

        service.create_collection()

        self.assertFalse(service.client.schema.options["auto_id"])
        fields = {
            field["field_name"]: field
            for field in service.client.schema.fields
        }
        self.assertTrue(fields["shot_id"]["is_primary"])
        self.assertFalse(fields["shot_id"]["auto_id"])
        self.assertIn("frame_idx", fields)
        self.assertIn("start_time", fields)
        self.assertIn("end_time", fields)
        self.assertNotIn("id", fields)

    def test_old_collection_schema_is_rejected(self):
        service = MilvusService()
        service.client = FakeMilvusClient({
            "primary_field_name": "id",
            "fields": [
                {"name": "id", "is_primary": True},
                {"name": "shot_id", "is_primary": False},
            ],
        })

        with self.assertRaisesRegex(RuntimeError, "--recreate_collection"):
            service.create_collection()

    def test_upsert_replaces_an_existing_shot(self):
        service = MilvusService()
        service.client = FakeMilvusClient()

        service.upsert_data([{"shot_id": "frame-1", "ocr_text": "old"}])
        service.upsert_data([{"shot_id": "frame-1", "ocr_text": "new"}])

        self.assertEqual(len(service.client.rows), 1)
        self.assertEqual(service.client.rows["frame-1"]["ocr_text"], "new")

    def test_import_maps_frame_and_time_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.parquet"
            pd.DataFrame([
                {
                    "video_source": "L01_V001.mp4",
                    "shot_id": "L01_V001_frame_000123",
                    "frame_idx": 123,
                    "start_time": 4.0,
                    "end_time": 5.5,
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
                "upsert_data",
                side_effect=lambda batch: batches.append(batch),
            ):
                count = import_metadata.process_parquet_file(str(path))

        self.assertEqual(count, 1)
        self.assertEqual(batches[0][0]["frame_idx"], 123)
        self.assertEqual(batches[0][0]["start_time"], 4.0)
        self.assertEqual(batches[0][0]["end_time"], 5.5)
        self.assertEqual(batches[0][0]["ocr_text"], "xin chao")


if __name__ == "__main__":
    unittest.main()
