import json
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

if importlib.util.find_spec("loguru") is None:
    logger = types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
        exception=lambda *args, **kwargs: None,
        debug=lambda *args, **kwargs: None,
    )
    sys.modules["loguru"] = types.SimpleNamespace(logger=logger)

from backend.app.services.ai.paddle_qwen_ocr import PaddleQwenOCRService
from backend.scripts import prepare_data


class FakeEmbeddingService:
    def __init__(self):
        self.batch_lengths = []

    def get_image_embeddings_batch(self, images):
        self.batch_lengths.append(len(images))
        return np.asarray(
            [[image.width, image.height] for image in images],
            dtype=np.float32,
        )


class PrepareDataTests(unittest.TestCase):
    def test_embed_paths_batches_without_resizing_saved_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sizes = [(101, 53), (205, 107), (319, 173)]
            paths = []
            for index, size in enumerate(sizes):
                path = root / f"frame_{index}.png"
                Image.new("RGB", size).save(path)
                paths.append(path)

            service = FakeEmbeddingService()
            vectors = prepare_data._embed_paths(service, paths, batch_size=2)

            self.assertEqual(service.batch_lengths, [2, 1])
            np.testing.assert_array_equal(vectors, np.asarray(sizes, np.float32))
            for path, expected_size in zip(paths, sizes):
                with Image.open(path) as image:
                    self.assertEqual(image.size, expected_size)

    def test_parquet_contains_separate_qwen_embedding_and_empty_asr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "sample.mp4"
            record = {
                "video_source": video_path.name,
                "shot_id": "sample_frame_000010",
                "frame_idx": 10,
                "start_time": 0.0,
                "end_time": 1.0,
                "visual_embedding": json.dumps([0.1, 0.2]),
                "qwen_embedding": json.dumps([0.3, 0.4, 0.5]),
                "ocr_text": "xin chao",
                "ocr_confidence": json.dumps([0.9]),
                "asr_text": "",
                "detected_objects": "[]",
                "keyframe_path": str(root / "frame.jpg"),
            }
            args = SimpleNamespace(parquet_dir=str(root), output_dir=str(root))

            prepare_data.write_parquet_files({video_path: [record]}, args)

            frame = pd.read_parquet(root / "sample.parquet")
            self.assertEqual(tuple(frame.columns), prepare_data.PARQUET_COLUMNS)
            self.assertEqual(frame.loc[0, "asr_text"], "")
            self.assertEqual(json.loads(frame.loc[0, "qwen_embedding"]), [0.3, 0.4, 0.5])

    def test_ocr_model_parent_resolves_lora_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "lora_adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                '{"base_model_name_or_path": "unsloth/Qwen3.5-9B"}',
                encoding="utf-8",
            )

            service = PaddleQwenOCRService(model_dir=str(root))

            self.assertEqual(service._resolve_adapter_dir(), adapter)

    def test_prepare_data_does_not_load_asr(self):
        source = Path(prepare_data.__file__).read_text(encoding="utf-8")
        self.assertNotIn("asr_service", source)
        self.assertIn('"asr_text": ""', source)


if __name__ == "__main__":
    unittest.main()
