import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

if "loguru" not in sys.modules and importlib.util.find_spec("loguru") is None:
    logger = types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
        exception=lambda *args, **kwargs: None,
    )
    sys.modules["loguru"] = types.SimpleNamespace(logger=logger)

from backend.scripts import backfill_keyframes


class BackfillKeyframesTests(unittest.TestCase):
    def test_generates_frames_from_each_left_keyframe_using_real_fps(self):
        generated = backfill_keyframes.generate_backfill_frame_ids(
            [100, 200],
            fps=25.0,
            interval_seconds=1.25,
            frame_count=300,
        )

        self.assertEqual(generated, (131, 162, 194))

    def test_generates_only_frames_strictly_between_existing_keyframes(self):
        generated = backfill_keyframes.generate_backfill_frame_ids(
            [0, 25, 100],
            fps=25.0,
            interval_seconds=1.0,
            frame_count=100,
        )

        self.assertEqual(generated, (50, 75))
        self.assertTrue(set(generated).isdisjoint({0, 25, 100}))

    def test_records_contain_only_new_frames_and_virtual_video_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = backfill_keyframes.VideoPlan(
                video_path=root / "L23_V001.mp4",
                metadata_path=root / "L23_V001_shots.json",
                output_path=root / "L23_V001.parquet",
                fps=25.0,
                frame_count=1000,
                frame_ids=(131, 162),
                siglip_embeddings=np.asarray([[0.1, 0.2], [0.3, 0.4]], np.float32),
                qwen_embeddings=np.asarray([[0.5, 0.6], [0.7, 0.8]], np.float32),
            )

            records = backfill_keyframes._build_records(
                plan,
                ["first", "second"],
                ["[0.9]", "[0.8]"],
            )

            self.assertEqual([row["frame_idx"] for row in records], [131, 162])
            self.assertEqual(records[0]["start_time"], 131 / 25.0)
            self.assertEqual(records[0]["end_time"], 131 / 25.0)
            self.assertEqual(
                records[0]["keyframe_path"],
                "video://L23_V001.mp4#frame=131",
            )
            self.assertEqual(records[0]["asr_text"], "")

    def test_atomic_parquet_is_a_resume_marker_for_exact_frame_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.parquet"
            records = [
                {
                    "video_source": "sample.mp4",
                    "shot_id": f"sample_frame_{frame_id:06d}",
                    "frame_idx": frame_id,
                    "start_time": frame_id / 25.0,
                    "end_time": frame_id / 25.0,
                    "visual_embedding": "[0.1]",
                    "qwen_embedding": "[0.2]",
                    "ocr_text": "",
                    "ocr_confidence": "[]",
                    "asr_text": "",
                    "detected_objects": "[]",
                    "keyframe_path": f"video://sample.mp4#frame={frame_id}",
                }
                for frame_id in (10, 20)
            ]

            backfill_keyframes._atomic_write_parquet(records, path)

            self.assertTrue(
                backfill_keyframes._is_completed_parquet(path, (10, 20))
            )
            self.assertFalse(
                backfill_keyframes._is_completed_parquet(path, (10, 20, 30))
            )
            frame = pd.read_parquet(path)
            self.assertEqual(tuple(frame.columns), backfill_keyframes.PARQUET_COLUMNS)


if __name__ == "__main__":
    unittest.main()
