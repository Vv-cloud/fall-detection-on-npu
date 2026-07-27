from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.event_metrics import evaluate_dataset
from evaluation.run_dataset import run_dataset


def _make_fall_video(path: Path) -> None:
    fps, width, height, seconds = 25, 320, 180, 18
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("无法创建批量预测测试视频")
    for index in range(fps * seconds):
        timestamp = index / fps
        frame = np.full((height, width, 3), (24, 28, 32), dtype=np.uint8)
        if timestamp >= 2.0:
            if timestamp < 6.0:
                cv2.rectangle(frame, (130, 45), (165, 155), (235, 235, 235), -1)
            elif timestamp < 7.0:
                progress = timestamp - 6.0
                x = int(130 - 40 * progress)
                y = int(45 + 75 * progress)
                box_width = int(35 + 90 * progress)
                box_height = int(110 - 75 * progress)
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + box_width, y + box_height),
                    (235, 235, 235),
                    -1,
                )
            else:
                cv2.rectangle(frame, (90, 120), (215, 155), (235, 235, 235), -1)
        writer.write(frame)
    writer.release()


class RunDatasetTests(unittest.TestCase):
    def test_生成预测清单并衔接事件评测(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-batch-") as temporary:
            root = Path(temporary)
            video_path = root / "fall.mp4"
            _make_fall_video(video_path)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "videos": [
                            {
                                "video_id": "rgb/fall-01",
                                "path": video_path.name,
                                "domain": "rgb",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            report = run_dataset(
                manifest_path,
                root / "output",
                pose_backend="motion",
            )

            self.assertEqual(len(report["videos"]), 1)
            self.assertEqual(report["failures"], [])
            self.assertTrue((root / "output" / "predictions.json").is_file())
            self.assertEqual(report["input_manifest"]["videos"], 1)
            self.assertEqual(len(report["input_manifest"]["sha256"]), 64)
            self.assertIsNone(report["model"])
            self.assertGreaterEqual(
                report["videos"][0]["summary"]["confirmed_falls"],
                1,
            )
            ground_truth = {
                "videos": [
                    {
                        "video_id": "rgb/fall-01",
                        "domain": "rgb",
                        "duration_s": 18.0,
                        "events": [{"event_id": "gt-1", "start_s": 5.0, "end_s": 13.0}],
                    }
                ]
            }
            metrics = evaluate_dataset(ground_truth, report)
            self.assertEqual(metrics["overall"]["counts"]["tp"], 1)
            self.assertEqual(metrics["overall"]["counts"]["fp"], 0)

    def test_拒绝重复视频编号(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-batch-") as temporary:
            root = Path(temporary)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "videos": [
                            {"video_id": "same", "path": "missing-a.mp4"},
                            {"video_id": "same", "path": "missing-b.mp4"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                run_dataset(manifest_path, root / "output")


if __name__ == "__main__":
    unittest.main()
