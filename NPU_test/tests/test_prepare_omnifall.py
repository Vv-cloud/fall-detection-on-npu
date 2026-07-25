from __future__ import annotations

import csv
import io
import random
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.prepare_omnifall import (
    Segment,
    balanced_sample,
    extract_frames,
    load_split_sets,
    validate_archive,
)


class PrepareOmniFallTests(unittest.TestCase):
    def test_官方划分存在重叠时拒绝继续(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-omnifall-split-") as temporary:
            root = Path(temporary)
            split_rows = {
                "train": ["scene/a"],
                "val": ["scene/b"],
                "test": ["scene/a"],
            }
            for split, paths in split_rows.items():
                destination = root / f"splits/syn/random/{split}.csv"
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=("path",))
                    writer.writeheader()
                    writer.writerows({"path": path} for path in paths)

            with self.assertRaisesRegex(ValueError, "数据划分存在视频泄漏"):
                load_split_sets(root)

    def test_相同种子不受输入顺序影响(self) -> None:
        segments = [
            Segment(
                split="test",
                video_path=f"scene/video_{index:02d}",
                source_label=8,
                class_index=0,
                start_s=float(index),
                end_s=float(index + 1),
            )
            for index in range(12)
        ]
        first = balanced_sample(segments, 5, random.Random(42))
        second = balanced_sample(list(reversed(segments)), 5, random.Random(42))

        self.assertEqual(first, second)

    def test_归档大小和tar结构必须同时有效(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-omnifall-tar-") as temporary:
            archive_path = Path(temporary) / "sample.tar"
            payload = b"phasefall"
            with tarfile.open(archive_path, "w") as archive:
                info = tarfile.TarInfo("videos/sample.mp4")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

            evidence = validate_archive(
                archive_path,
                expected_size_bytes=archive_path.stat().st_size,
            )
            self.assertEqual(evidence["size_bytes"], archive_path.stat().st_size)
            self.assertEqual(evidence["first_member"], "videos/sample.mp4")
            self.assertEqual(len(evidence["sha256"]), 64)

            with self.assertRaisesRegex(ValueError, "归档大小不完整"):
                validate_archive(
                    archive_path,
                    expected_size_bytes=archive_path.stat().st_size + 1,
                )

    def test_严格模式拒绝写入缺帧清单(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-omnifall-frame-") as temporary:
            root = Path(temporary)
            selected = {
                "test": [
                    Segment(
                        split="test",
                        video_path="missing/video",
                        source_label=1,
                        class_index=4,
                        start_s=0.0,
                        end_s=1.0,
                    )
                ]
            }

            with self.assertRaisesRegex(RuntimeError, "严格模式拒绝写入"):
                extract_frames(
                    root,
                    selected,
                    videos={},
                    jpeg_quality=90,
                    workers=1,
                )
            self.assertFalse((root / "test_manifest.csv").exists())


if __name__ == "__main__":
    unittest.main()
