import json
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

if "loguru" not in sys.modules and importlib.util.find_spec("loguru") is None:
    logger = types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
        exception=lambda *args, **kwargs: None,
        debug=lambda *args, **kwargs: None,
    )
    sys.modules["loguru"] = types.SimpleNamespace(logger=logger)

from backend.app.services.ai.paddle_qwen_ocr import PaddleQwenOCRService
from backend.scripts import extract_keyframes_siglip, prepare_data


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
    @staticmethod
    def parquet_args(root: Path):
        return SimpleNamespace(
            parquet_dir=str(root / "parquet"),
            output_dir=str(root / "frames"),
        )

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

    def test_completed_parquet_is_used_as_resume_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "sample.mp4"
            video_path.write_bytes(b"video")
            args = self.parquet_args(root)
            records = [
                {
                    "video_source": video_path.name,
                    "shot_id": "sample_frame_000010",
                    "frame_idx": 10,
                    "start_time": 0.0,
                    "end_time": 1.0,
                    "visual_embedding": "[0.1, 0.2]",
                    "qwen_embedding": "[]",
                    "ocr_text": "",
                    "ocr_confidence": "[]",
                    "asr_text": "",
                    "detected_objects": "[]",
                    "keyframe_path": str(root / "frame.jpg"),
                }
            ]

            prepare_data.write_parquet_file(video_path, records, args)

            self.assertTrue(prepare_data.has_completed_parquet(video_path, args))
            self.assertTrue(
                prepare_data.parquet_path_for_video(video_path, args).is_file()
            )

    def test_existing_keyframes_are_reused_only_when_all_files_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_dir = root / "keyframes"
            video_path = root / "sample.mp4"
            video_path.write_bytes(b"video")
            video_output = output_dir / video_path.stem
            video_output.mkdir(parents=True)
            frame_path = video_output / "sample_frame_000010.jpg"
            Image.new("RGB", (64, 32)).save(frame_path)
            metadata_path = video_output / "sample_shots.json"
            metadata_path.write_text(
                json.dumps(
                    [
                        {
                            "shot_id": "sample_frame_000010",
                            "best_frame": 10,
                            "start_time": 0.0,
                            "end_time": 1.0,
                            "keyframe_path": str(frame_path),
                        }
                    ]
                ),
                encoding="utf-8",
            )

            metadata = prepare_data._reusable_keyframe_metadata(
                video_path,
                output_dir,
            )
            self.assertEqual(len(metadata), 1)

            frame_path.unlink()
            self.assertEqual(
                prepare_data._reusable_keyframe_metadata(video_path, output_dir),
                [],
            )

    def test_incomplete_parquet_schema_is_not_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "sample.mp4"
            video_path.write_bytes(b"video")
            args = self.parquet_args(root)
            parquet_path = prepare_data.parquet_path_for_video(video_path, args)
            parquet_path.parent.mkdir(parents=True)
            pd.DataFrame({"video_source": [video_path.name]}).to_parquet(
                parquet_path,
                index=False,
                engine="pyarrow",
            )

            self.assertFalse(prepare_data.has_completed_parquet(video_path, args))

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

    def test_ocr_regions_are_batched_and_mapped_to_source_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = PaddleQwenOCRService(
                model_dir=tmp,
                recognition_batch_size=2,
                overlay_cache_enabled=False,
            )
            service._model = object()
            polygon = np.asarray(
                [[0, 0], [3, 0], [3, 3], [0, 3]],
                dtype=np.float32,
            )
            service._detect_batch_resilient = lambda images: [
                [
                    {"polygon": polygon, "score": 0.9},
                    {"polygon": polygon, "score": 0.8},
                ]
                for _ in images
            ]
            service._perspective_crop = lambda image, _polygon: image
            batch_lengths = []

            def recognize(crops):
                batch_lengths.append(len(crops))
                return [f"pixel-{int(crop[0, 0, 0])}" for crop in crops]

            service._recognize_batch = recognize
            images = [
                np.full((4, 4, 3), 10, dtype=np.uint8),
                np.full((4, 4, 3), 20, dtype=np.uint8),
            ]

            regions = service.extract_regions_batch(images)

            self.assertEqual(batch_lengths, [2, 2])
            self.assertEqual(
                [[region["text"] for region in image] for image in regions],
                [["pixel-10", "pixel-10"], ["pixel-20", "pixel-20"]],
            )
            self.assertEqual(
                [[region["region_index"] for region in image] for image in regions],
                [[1, 2], [1, 2]],
            )

    def test_ocr_batch_falls_back_to_smaller_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = PaddleQwenOCRService(
                model_dir=tmp,
                recognition_batch_size=4,
            )
            attempted_batch_lengths = []

            def recognize(crops):
                attempted_batch_lengths.append(len(crops))
                if len(crops) > 1:
                    raise RuntimeError("CUDA out of memory")
                return [str(int(crops[0][0, 0, 0]))]

            service._recognize_batch = recognize
            crops = [
                np.full((2, 2, 3), value, dtype=np.uint8)
                for value in (1, 2, 3, 4)
            ]

            texts = service._recognize_batch_resilient(crops)

            self.assertEqual(texts, ["1", "2", "3", "4"])
            self.assertEqual(attempted_batch_lengths, [4, 2, 1, 1, 2, 1, 1])

    def test_full_frame_ocr_bypasses_detection_and_preserves_image_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = PaddleQwenOCRService(
                model_dir=tmp,
                recognition_batch_size=2,
                use_detector=False,
            )
            service._model = object()
            service._detect_batch_resilient = lambda _images: self.fail(
                "full-frame OCR must not call text detection"
            )
            batch_lengths = []

            def recognize(images):
                batch_lengths.append(len(images))
                return [f"frame-{int(image[0, 0, 0])}" for image in images]

            service._recognize_batch = recognize
            images = [
                np.full((4, 6, 3), 10, dtype=np.uint8),
                np.full((4, 6, 3), 20, dtype=np.uint8),
            ]

            texts = service.extract_full_frames_batch(images)

            self.assertEqual(texts, ["frame-10", "frame-20"])
            self.assertEqual(batch_lengths, [2])
            stats = service.overlay_cache_stats()
            self.assertEqual(stats["full_frames"], 2)
            self.assertEqual(stats["regions"], 0)

    def test_paddle_detector_receives_image_batch(self):
        class FakeDetector:
            def __init__(self):
                self.calls = []

            def predict(self, input, batch_size):
                self.calls.append((len(input), batch_size))
                for index in range(len(input)):
                    yield {
                        "res": {
                            "dt_polys": np.asarray(
                                [[[0, 0], [3, 0], [3, 3], [0, 3]]]
                            ),
                            "dt_scores": np.asarray([0.9 - index * 0.1]),
                        }
                    }

        with tempfile.TemporaryDirectory() as tmp:
            service = PaddleQwenOCRService(
                model_dir=tmp,
                detector_batch_size=4,
            )
            service.detector = FakeDetector()
            images = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(3)]

            detections = service._detect_batch(images)

            self.assertEqual(service.detector.calls, [(3, 3)])
            self.assertEqual([len(items) for items in detections], [1, 1, 1])

    def test_overlay_cache_deduplicates_same_crop_and_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = PaddleQwenOCRService(
                model_dir=tmp,
                recognition_batch_size=8,
                overlay_cache_enabled=True,
                overlay_hash_distance=0,
                overlay_min_iou=1.0,
            )
            service._model = object()
            polygon = np.asarray(
                [[0, 0], [7, 0], [7, 7], [0, 7]],
                dtype=np.float32,
            )
            service._detect_batch_resilient = lambda images: [
                [{"polygon": polygon, "score": 0.9}]
                for _ in images
            ]
            service._perspective_crop = lambda image, _polygon: image
            recognized_batch_lengths = []

            def recognize(crops):
                recognized_batch_lengths.append(len(crops))
                return ["tuoi tre TV"] * len(crops)

            service._recognize_batch = recognize
            images = [np.full((8, 8, 3), 50, dtype=np.uint8) for _ in range(2)]

            first = service.extract_regions_batch(images)
            second = service.extract_regions_batch([images[0]])

            self.assertEqual(recognized_batch_lengths, [1])
            self.assertEqual(first[0][0]["text"], "tuoi tre TV")
            self.assertEqual(first[1][0]["text"], "tuoi tre TV")
            self.assertEqual(second[0][0]["text"], "tuoi tre TV")
            self.assertEqual(service.overlay_cache_stats()["hits"], 2)

    def test_keyframe_decoder_uses_one_batch_request(self):
        class FakeBatch:
            def __init__(self, array):
                self.array = array

            def asnumpy(self):
                return self.array

        class FakeVideoReader:
            def __init__(self):
                self.calls = []
                self.frames = np.stack(
                    [np.full((3, 4, 3), value, dtype=np.uint8) for value in range(5)]
                )

            def __len__(self):
                return len(self.frames)

            def get_batch(self, indices):
                self.calls.append(list(indices))
                return FakeBatch(self.frames[indices])

        reader = FakeVideoReader()
        indices, images = extract_keyframes_siglip.read_frames_batch(
            reader,
            [3, 1, 3, 9],
        )

        self.assertEqual(indices, [1, 3])
        self.assertEqual(reader.calls, [[1, 3]])
        self.assertEqual([image.getpixel((0, 0))[0] for image in images], [1, 3])

    def test_pyscenedetect_keeps_a_video_with_no_detected_cuts(self):
        calls = []

        class FakeTimecode:
            def __init__(self, frame_num):
                self.frame_num = frame_num

        class FakeContentDetector:
            def __init__(self, threshold):
                self.threshold = threshold

        def fake_detect(video_path, detector, start_in_scene=False):
            calls.append((video_path, detector.threshold, start_in_scene))
            return [(FakeTimecode(0), FakeTimecode(100))]

        fake_module = types.SimpleNamespace(
            detect=fake_detect,
            ContentDetector=FakeContentDetector,
            open_video=lambda _path: SimpleNamespace(frame_rate=25.0),
        )
        with patch.dict(sys.modules, {"scenedetect": fake_module}):
            shots, fps = extract_keyframes_siglip.detect_shots_pyscenedetect(
                "continuous.mp4",
                threshold=24.0,
            )

        self.assertEqual(calls, [("continuous.mp4", 24.0, True)])
        self.assertEqual(shots, [(0, 99)])
        self.assertEqual(fps, 25.0)

    def test_prepare_data_does_not_load_asr(self):
        source = Path(prepare_data.__file__).read_text(encoding="utf-8")
        self.assertNotIn("asr_service", source)
        self.assertIn('"asr_text": ""', source)


if __name__ == "__main__":
    unittest.main()
