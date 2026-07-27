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
    CLASS_NAMES,
    REMOTE_FILES,
    Segment,
    balanced_sample,
    build_preparation_report,
    extract_frames,
    load_split_sets,
    parse_low_support_exceptions,
    select_split_segments,
    validate_archive,
)


class PrepareOmniFallTests(unittest.TestCase):
    @staticmethod
    def _segments_by_class(
        split: str,
        counts: dict[int, int],
    ) -> list[Segment]:
        return [
            Segment(
                split=split,
                video_path=f"{split}/class_{class_index}/video_{index:03d}",
                source_label=class_index,
                class_index=class_index,
                start_s=float(index),
                end_s=float(index + 1),
            )
            for class_index, count in counts.items()
            for index in range(count)
        ]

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


    def test_普通类别不足目标时立即失败(self) -> None:
        segments = self._segments_by_class(
            "test",
            {class_index: 2 for class_index in range(len(CLASS_NAMES))},
        )
        segments = [
            segment
            for segment in segments
            if segment.class_index != 0 or segment.video_path.endswith("000")
        ]

        with self.assertRaisesRegex(ValueError, "test/standing.*未声明稀缺类别例外"):
            select_split_segments(
                "test",
                segments,
                target_max=2,
                rng=random.Random(42),
                low_support_exceptions={},
            )

    def test_稀缺类别按声明全量选择且不重复采样(self) -> None:
        segments = self._segments_by_class(
            "test",
            {0: 3, 1: 1, 2: 3, 3: 3, 4: 3},
        )
        selected, coverage = select_split_segments(
            "test",
            segments,
            target_max=2,
            rng=random.Random(42),
            low_support_exceptions={"bending": {"test": 1}},
        )

        bending = [
            segment for segment in selected if segment.class_index == 1
        ]
        self.assertEqual(len(bending), 1)
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(coverage["bending"]["available_segments"], 1)
        self.assertEqual(coverage["bending"]["selected_segments"], 1)
        self.assertEqual(coverage["bending"]["target_max"], 2)
        self.assertEqual(coverage["bending"]["coverage_status"], "LOW_SUPPORT")

    def test_稀缺类别实际数量与声明不一致时失败(self) -> None:
        segments = self._segments_by_class(
            "val",
            {0: 2, 1: 1, 2: 2, 3: 2, 4: 2},
        )
        with self.assertRaisesRegex(ValueError, "与稀缺类别例外声明 26 不一致"):
            select_split_segments(
                "val",
                segments,
                target_max=2,
                rng=random.Random(42),
                low_support_exceptions={"bending": {"val": 26}},
            )

    def test_默认稀缺类别例外可审计且显式参数会替代默认值(self) -> None:
        defaults = parse_low_support_exceptions(None)
        self.assertEqual(
            defaults["bending"],
            {"train": 239, "val": 26, "test": 27},
        )
        explicit = parse_low_support_exceptions(["lying=10,11,12"])
        self.assertEqual(
            explicit,
            {"lying": {"train": 10, "val": 11, "test": 12}},
        )

    def test_准备报告包含逐划分逐类别覆盖字段(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-omnifall-report-") as temporary:
            root = Path(temporary)
            for relative_path in REMOTE_FILES:
                path = root / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture\n", encoding="utf-8")
            selected = {
                split: self._segments_by_class(
                    split,
                    {class_index: 1 for class_index in range(len(CLASS_NAMES))},
                )
                for split in ("train", "val", "test")
            }
            coverage = {
                split: {
                    class_name: {
                        "available_segments": 1,
                        "selected_segments": 1,
                        "target_max": 2,
                        "coverage_status": (
                            "LOW_SUPPORT" if class_name == "bending" else "PASS"
                        ),
                        "low_support_expected_available": (
                            1 if class_name == "bending" else None
                        ),
                    }
                    for class_name in CLASS_NAMES
                }
                for split in ("train", "val", "test")
            }
            frame_summaries = {
                split: {
                    "manifest": f"{split}_manifest.csv",
                    "manifest_sha256": "a" * 64,
                    "selected_segments": len(CLASS_NAMES),
                    "written_samples": len(CLASS_NAMES),
                    "failures": 0,
                    "unique_videos": len(CLASS_NAMES),
                    "classes": {
                        class_name: {
                            "written_samples": 1,
                            "unique_videos": 1,
                        }
                        for class_name in CLASS_NAMES
                    },
                }
                for split in ("train", "val", "test")
            }

            report = build_preparation_report(
                root,
                {"sha256": "b" * 64},
                selected,
                frame_summaries,
                coverage,
                seed=42,
                limits={"train": 2, "val": 2, "test": 2},
                low_support_exceptions={
                    "bending": {"train": 1, "val": 1, "test": 1}
                },
                jpeg_quality=90,
            )

            bending = report["splits"]["test"]["class_coverage"]["bending"]
            required_fields = {
                "available_segments",
                "selected_segments",
                "written_samples",
                "unique_videos",
                "target_max",
                "coverage_status",
            }
            self.assertEqual(required_fields - set(bending), set())
            self.assertEqual(bending["coverage_status"], "LOW_SUPPORT")


if __name__ == "__main__":
    unittest.main()
