from __future__ import annotations

import csv
import hashlib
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

from evaluation.classifier_accuracy import verify_preparation_report
from training.image_artifacts import write_jpeg_verified
from training.omnifall_archive import (
    OFFICIAL_ARCHIVE_SHA256,
    OFFICIAL_ARCHIVE_SIZE_BYTES,
    OFFICIAL_METADATA_REVISION,
    OFFICIAL_METADATA_SHA256,
)
from training.prepare_roi_dataset import (
    ROI_PREPARATION_REPORT_NAME,
    ROI_PREPARATION_SCHEMA,
    convert_dataset,
)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class PrepareRoiDatasetTest(unittest.TestCase):
    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _formal_source_fixture(self, root: Path) -> dict[str, Path]:
        data_root = root / "source"
        bbox_manifest = root / "boxes.csv"
        detector_report = root / "person_detections.report.json"
        bbox_report = root / "boxes.report.json"
        model_sha256 = "a" * 64
        class_names = ("standing", "bending", "sitting", "lying", "falling")
        manifest_rows: list[dict[str, object]] = []
        bbox_rows: list[dict[str, object]] = []
        for class_index, class_name in enumerate(class_names):
            image = f"test/{class_name}/sample.jpg.bin"
            image_path = data_root / "frames" / image
            image_path.parent.mkdir(parents=True, exist_ok=True)
            write_jpeg_verified(
                image_path,
                np.full(
                    (32, 48, 3),
                    30 + class_index * 20,
                    dtype=np.uint8,
                ),
                90,
            )
            manifest_rows.append(
                {
                    "image": image,
                    "image_sha256": self._sha256(image_path),
                    "class_index": class_index,
                    "class_name": class_name,
                }
            )
            bbox_rows.append(
                {
                    "image": image,
                    "x": 0.1,
                    "y": 0.1,
                    "w": 0.8,
                    "h": 0.8,
                    "confidence": 0.9,
                    "track_id": str(class_index),
                    "bbox_source": "fixture-detector",
                    "bbox_source_version": "1.0",
                    "bbox_model_sha256": model_sha256,
                    "source_width": 48,
                    "source_height": 32,
                }
            )
        bbox_rows.append(
            {
                "image": "test/standing/sample.jpg.bin",
                "x": 0.2,
                "y": 0.2,
                "w": 0.2,
                "h": 0.3,
                "confidence": 0.95,
                "track_id": "standing-secondary",
                "bbox_source": "fixture-detector",
                "bbox_source_version": "1.0",
                "bbox_model_sha256": model_sha256,
                "source_width": 48,
                "source_height": 32,
            }
        )
        source_manifest = data_root / "test_manifest.csv"
        write_csv(
            source_manifest,
            ["image", "image_sha256", "class_index", "class_name"],
            manifest_rows,
        )
        write_csv(
            bbox_manifest,
            [
                "image",
                "x",
                "y",
                "w",
                "h",
                "confidence",
                "track_id",
                "bbox_source",
                "bbox_source_version",
                "bbox_model_sha256",
                "source_width",
                "source_height",
            ],
            bbox_rows,
        )
        detector_report.write_text(
            json.dumps(
                {
                    "schema_version": "phasefall-person-detection-v1",
                    "formal_eligible": True,
                    "model_sha256": model_sha256,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        bbox_report.write_text(
            json.dumps(
                {
                    "schema_version": "omnifall-detector-bbox-v1",
                    "formal_eligible": True,
                    "detector": "fixture-detector",
                    "detector_version": "1.0",
                    "model_sha256": model_sha256,
                    "output_manifest": bbox_manifest.name,
                    "output_manifest_sha256": self._sha256(bbox_manifest),
                    "box_count": len(bbox_rows),
                    "expected_image_count": len(manifest_rows),
                    "covered_image_count": len(manifest_rows),
                    "missing_image_count": 0,
                    "missing_rate": 0.0,
                    "coverage": {
                        "expected_images": len(manifest_rows),
                        "covered_images": len(manifest_rows),
                        "missing_images": 0,
                        "missing_rate": 0.0,
                    },
                    "detector_report": {
                        "path": detector_report.name,
                        "sha256": self._sha256(detector_report),
                        "schema_version": "phasefall-person-detection-v1",
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        path_set_hash = "e" * 64
        dataset = {
            "formal_eligible": True,
            "revision": OFFICIAL_METADATA_REVISION,
            "archive": {
                "path": "omnifall-synthetic_av1.tar",
                "size_bytes": OFFICIAL_ARCHIVE_SIZE_BYTES,
                "sha256": OFFICIAL_ARCHIVE_SHA256,
                "video_count": 12_000,
                "official_size_verified": True,
                "official_sha256_verified": True,
                "formal_eligible": True,
                "metadata_coverage": {
                    "complete": True,
                    "expected_video_count": 12_000,
                    "matched_video_count": 12_000,
                    "path_set_sha256_match": True,
                    "expected_video_paths_sha256": path_set_hash,
                    "archive_video_paths_sha256": path_set_hash,
                },
                "metadata_contract": {
                    "verified": True,
                    "total_video_count": 12_000,
                    "split_video_counts": {
                        "train": 9_600,
                        "val": 1_200,
                        "test": 1_200,
                    },
                },
            },
            "metadata": [
                {
                    "path": path,
                    "sha256": digest,
                    "expected_sha256": digest,
                    "official_sha256_verified": True,
                }
                for path, digest in OFFICIAL_METADATA_SHA256.items()
            ],
        }
        coverage = {
            class_name: {
                "available_segments": 1,
                "selected_segments": 1,
                "written_samples": 1,
                "unique_videos": 1,
                "target_max": 1,
                "coverage_status": "PASS",
            }
            for class_name in class_names
        }
        source_preparation = data_root / "preparation_report.json"
        source_preparation.write_text(
            json.dumps(
                {
                    "schema_version": "phasefall-omnifall-preparation-v1",
                    "dataset": dataset,
                    "configuration": {"low_support_exceptions": {}},
                    "splits": {
                        "test": {
                            "manifest": source_manifest.name,
                            "manifest_sha256": self._sha256(source_manifest),
                            "selected_segments": 5,
                            "written_samples": 5,
                            "failures": 0,
                            "class_coverage": coverage,
                        }
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return {
            "data_root": data_root,
            "bbox_manifest": bbox_manifest,
            "bbox_report": bbox_report,
            "detector_report": detector_report,
            "source_manifest": source_manifest,
            "source_preparation": source_preparation,
            "first_image": data_root / "frames/test/standing/sample.jpg.bin",
        }

    def test_converts_dataset_with_largest_box(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-roi-data-") as temporary:
            root = Path(temporary)
            data_root = root / "source"
            output_root = root / "output"
            image_name = "train/standing/sample.jpg.bin"
            image_path = data_root / "frames" / image_name
            image_path.parent.mkdir(parents=True)

            y_grid, x_grid = np.mgrid[0:80, 0:120]
            frame = np.stack(
                (
                    x_grid % 256,
                    y_grid % 256,
                    (x_grid + y_grid) % 256,
                ),
                axis=2,
            ).astype(np.uint8)
            write_jpeg_verified(image_path, frame, 90)
            write_csv(
                data_root / "train_manifest.csv",
                ["image", "class_index", "class_name"],
                [
                    {
                        "image": image_name,
                        "class_index": 0,
                        "class_name": "standing",
                    }
                ],
            )
            bbox_manifest = root / "boxes.csv"
            write_csv(
                bbox_manifest,
                ["image", "x", "y", "w", "h", "confidence", "track_id"],
                [
                    {
                        "image": image_name,
                        "x": 0.1,
                        "y": 0.1,
                        "w": 0.2,
                        "h": 0.3,
                        "confidence": 0.99,
                        "track_id": "",
                    },
                    {
                        "image": image_name,
                        "x": 0.2,
                        "y": 0.1,
                        "w": 0.5,
                        "h": 0.7,
                        "confidence": 0.70,
                        "track_id": "large",
                    },
                ],
            )

            report = convert_dataset(
                data_root=data_root,
                bbox_manifest=bbox_manifest,
                output_root=output_root,
                splits=("train",),
                roi_size=32,
            )

            roi = cv2.imread(str(output_root / "frames" / image_name))
            self.assertIsNotNone(roi)
            self.assertEqual(roi.shape, (32, 32, 3))
            self.assertEqual(report["roi_policy"], "fallguard-roi-v1")
            self.assertEqual(report["splits"]["train"]["written"], 1)

            with (output_root / "train_manifest.csv").open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                output_row = next(csv.DictReader(handle))
            self.assertEqual(output_row["roi_track_id"], "large")
            self.assertEqual(output_row["roi_bbox_w"], "0.5")
            self.assertEqual(output_row["roi_size"], "32")
            self.assertEqual(output_row["roi_policy"], "fallguard-roi-v1")
            self.assertEqual(
                output_row["roi_bbox_manifest_sha256"],
                self._sha256(bbox_manifest),
            )
            self.assertTrue((output_root / "roi_report.json").is_file())

    def test_rejects_missing_bbox_before_conversion(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-roi-missing-") as temporary:
            root = Path(temporary)
            data_root = root / "source"
            image_name = "train/standing/sample.jpg.bin"
            image_path = data_root / "frames" / image_name
            image_path.parent.mkdir(parents=True)
            write_jpeg_verified(
                image_path,
                np.zeros((16, 16, 3), dtype=np.uint8),
                90,
            )
            write_csv(
                data_root / "train_manifest.csv",
                ["image", "class_index"],
                [{"image": image_name, "class_index": 0}],
            )
            bbox_manifest = root / "boxes.csv"
            write_csv(
                bbox_manifest,
                ["image", "x", "y", "w", "h"],
                [],
            )

            with self.assertRaisesRegex(RuntimeError, "人体框缺失率"):
                convert_dataset(
                    data_root=data_root,
                    bbox_manifest=bbox_manifest,
                    output_root=root / "output",
                    splits=("train",),
                )
            self.assertFalse((root / "output").exists())

    def test_rejects_box_outside_image(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-roi-invalid-") as temporary:
            bbox_manifest = Path(temporary) / "boxes.csv"
            write_csv(
                bbox_manifest,
                ["image", "x", "y", "w", "h"],
                [
                    {
                        "image": "train/standing/sample.jpg.bin",
                        "x": 1.2,
                        "y": 0.1,
                        "w": 0.2,
                        "h": 0.3,
                    }
                ],
            )

            with self.assertRaisesRegex(ValueError, "未与图片范围相交"):
                convert_dataset(
                    data_root=Path(temporary) / "source",
                    bbox_manifest=bbox_manifest,
                    output_root=Path(temporary) / "output",
                    splits=("train",),
                )

    def test_bbox清单拒绝NaN与Inf(self) -> None:
        for field, value in (
            ("x", "NaN"),
            ("w", "-Inf"),
            ("confidence", "Inf"),
        ):
            with self.subTest(field=field):
                with tempfile.TemporaryDirectory(
                    prefix=f"fallguard-roi-non-finite-{field}-"
                ) as temporary:
                    root = Path(temporary)
                    row: dict[str, object] = {
                        "image": "test/standing/sample.jpg.bin",
                        "x": 0.1,
                        "y": 0.1,
                        "w": 0.8,
                        "h": 0.8,
                        "confidence": 0.9,
                    }
                    row[field] = value
                    bbox_manifest = root / "boxes.csv"
                    write_csv(
                        bbox_manifest,
                        ["image", "x", "y", "w", "h", "confidence"],
                        [row],
                    )

                    with self.assertRaisesRegex(
                        ValueError,
                        "NaN 或 Inf",
                    ):
                        convert_dataset(
                            data_root=root / "source",
                            bbox_manifest=bbox_manifest,
                            output_root=root / "output",
                            splits=("test",),
                        )

    def test_ROI扩边拒绝NaN与Inf(self) -> None:
        for margin in (float("nan"), float("inf")):
            with self.subTest(margin=margin):
                with self.assertRaisesRegex(ValueError, "有限数"):
                    convert_dataset(
                        data_root=Path("unused-source"),
                        bbox_manifest=Path("unused-boxes.csv"),
                        output_root=Path("unused-output"),
                        splits=("test",),
                        roi_margin=margin,
                    )

    def test_正式ROI派生报告可被classifier完整验证(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-roi-formal-") as temporary:
            root = Path(temporary)
            fixture = self._formal_source_fixture(root)
            output_root = root / "output"

            report = convert_dataset(
                data_root=fixture["data_root"],
                bbox_manifest=fixture["bbox_manifest"],
                output_root=output_root,
                source_preparation_report=fixture["source_preparation"],
                bbox_report=fixture["bbox_report"],
                splits=("test",),
                roi_size=32,
            )

            derived_path = output_root / ROI_PREPARATION_REPORT_NAME
            output_manifest = output_root / "test_manifest.csv"
            evidence = verify_preparation_report(
                derived_path,
                output_manifest,
                self._sha256(output_manifest),
                5,
                {
                    "standing": 1,
                    "bending": 1,
                    "sitting": 1,
                    "lying": 1,
                    "falling": 1,
                },
            )

            self.assertTrue(report["formal_eligible"])
            self.assertEqual(evidence["schema_version"], ROI_PREPARATION_SCHEMA)
            self.assertTrue(evidence["formal_eligible"])
            self.assertEqual(
                evidence["roi_derivation"]["source_manifest"][
                    "image_hashes_verified"
                ],
                5,
            )
            self.assertEqual(
                evidence["roi_derivation"]["replayed_samples"],
                5,
            )
            derived = json.loads(derived_path.read_text(encoding="utf-8"))
            bbox_evidence = derived["roi"]["bbox_report"]
            self.assertEqual(
                bbox_evidence["sha256"],
                self._sha256(fixture["bbox_report"]),
            )
            self.assertEqual(
                bbox_evidence["schema_version"],
                "omnifall-detector-bbox-v1",
            )
            self.assertEqual(
                bbox_evidence["detector_report"]["sha256"],
                self._sha256(fixture["detector_report"]),
            )
            self.assertEqual(
                report["bbox_report"]["sha256"],
                bbox_evidence["sha256"],
            )

    def test_正式ROI必须提供bbox报告(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="fallguard-roi-bbox-report-required-"
        ) as temporary:
            root = Path(temporary)
            fixture = self._formal_source_fixture(root)

            with self.assertRaisesRegex(ValueError, "--bbox-report"):
                convert_dataset(
                    data_root=fixture["data_root"],
                    bbox_manifest=fixture["bbox_manifest"],
                    output_root=root / "output",
                    source_preparation_report=fixture["source_preparation"],
                    splits=("test",),
                )

    def test_正式ROI拒绝bbox报告关键证据篡改(self) -> None:
        mutations = {
            "schema": lambda payload: payload.update(
                {"schema_version": "tampered-schema"}
            ),
            "formal": lambda payload: payload.update(
                {"formal_eligible": False}
            ),
            "person_boxes_sha": lambda payload: payload.update(
                {"output_manifest_sha256": "b" * 64}
            ),
            "model_sha": lambda payload: payload.update(
                {"model_sha256": "b" * 64}
            ),
            "coverage": lambda payload: payload["coverage"].update(
                {
                    "covered_images": 4,
                    "missing_images": 1,
                    "missing_rate": 0.2,
                }
            ),
            "detector_report_sha": lambda payload: payload[
                "detector_report"
            ].update({"sha256": "b" * 64}),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                with tempfile.TemporaryDirectory(
                    prefix=f"fallguard-roi-bbox-report-{label}-"
                ) as temporary:
                    root = Path(temporary)
                    fixture = self._formal_source_fixture(root)
                    payload = json.loads(
                        fixture["bbox_report"].read_text(encoding="utf-8")
                    )
                    mutate(payload)
                    fixture["bbox_report"].write_text(
                        json.dumps(payload, ensure_ascii=False),
                        encoding="utf-8",
                    )

                    with self.assertRaisesRegex(
                        ValueError,
                        (
                            "schema_version|formal_eligible|SHA-256|"
                            "模型|覆盖|缺失"
                        ),
                    ):
                        convert_dataset(
                            data_root=fixture["data_root"],
                            bbox_manifest=fixture["bbox_manifest"],
                            output_root=root / "output",
                            source_preparation_report=fixture[
                                "source_preparation"
                            ],
                            bbox_report=fixture["bbox_report"],
                            splits=("test",),
                        )
                    self.assertFalse((root / "output").exists())

    def test_正式ROI拒绝不唯一track与未知额外图片(self) -> None:
        for mutation in ("empty_track", "duplicate_track", "unknown_image"):
            with self.subTest(mutation=mutation):
                with tempfile.TemporaryDirectory(
                    prefix=f"fallguard-roi-formal-box-{mutation}-"
                ) as temporary:
                    root = Path(temporary)
                    fixture = self._formal_source_fixture(root)
                    with fixture["bbox_manifest"].open(
                        "r",
                        encoding="utf-8",
                        newline="",
                    ) as handle:
                        reader = csv.DictReader(handle)
                        fieldnames = list(reader.fieldnames or [])
                        rows = [dict(row) for row in reader]
                    if mutation == "empty_track":
                        rows[0]["track_id"] = ""
                        expected_error = "track_id 不能为空"
                    elif mutation == "duplicate_track":
                        rows.append(dict(rows[0]))
                        expected_error = "同图同 track_id 重复"
                    else:
                        extra = dict(rows[0])
                        extra["image"] = "test/standing/unknown-extra.jpg.bin"
                        rows.append(extra)
                        expected_error = "未知额外图片"
                    write_csv(
                        fixture["bbox_manifest"],
                        fieldnames,
                        rows,
                    )

                    with self.assertRaisesRegex(
                        ValueError,
                        expected_error,
                    ):
                        convert_dataset(
                            data_root=fixture["data_root"],
                            bbox_manifest=fixture["bbox_manifest"],
                            output_root=root / "output",
                            source_preparation_report=fixture[
                                "source_preparation"
                            ],
                            bbox_report=fixture["bbox_report"],
                            splits=("test",),
                        )

    def test_正式ROI转换拒绝被替换的源图(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-roi-source-") as temporary:
            root = Path(temporary)
            fixture = self._formal_source_fixture(root)
            fixture["first_image"].write_bytes(b"tampered-source-image")

            with self.assertRaisesRegex(
                ValueError,
                "源图片 SHA-256 与 manifest 不一致",
            ):
                convert_dataset(
                    data_root=fixture["data_root"],
                    bbox_manifest=fixture["bbox_manifest"],
                    output_root=root / "output",
                    source_preparation_report=fixture["source_preparation"],
                    bbox_report=fixture["bbox_report"],
                    splits=("test",),
                )

    def test_classifier拒绝ROI派生链任一关键文件篡改(self) -> None:
        for target_name in (
            "source_preparation",
            "source_manifest",
            "bbox_manifest",
        ):
            with self.subTest(target=target_name):
                with tempfile.TemporaryDirectory(
                    prefix=f"fallguard-roi-{target_name}-"
                ) as temporary:
                    root = Path(temporary)
                    fixture = self._formal_source_fixture(root)
                    output_root = root / "output"
                    convert_dataset(
                        data_root=fixture["data_root"],
                        bbox_manifest=fixture["bbox_manifest"],
                        output_root=output_root,
                        source_preparation_report=fixture["source_preparation"],
                        bbox_report=fixture["bbox_report"],
                        splits=("test",),
                    )
                    fixture[target_name].write_bytes(
                        fixture[target_name].read_bytes() + b"tampered"
                    )
                    output_manifest = output_root / "test_manifest.csv"

                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        verify_preparation_report(
                            output_root / ROI_PREPARATION_REPORT_NAME,
                            output_manifest,
                            self._sha256(output_manifest),
                            5,
                            {
                                "standing": 1,
                                "bending": 1,
                                "sitting": 1,
                                "lying": 1,
                                "falling": 1,
                            },
                        )

    def test_classifier拒绝替换ROI后同步重签manifest与报告(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="fallguard-roi-resigned-"
        ) as temporary:
            root = Path(temporary)
            fixture = self._formal_source_fixture(root)
            output_root = root / "output"
            convert_dataset(
                data_root=fixture["data_root"],
                bbox_manifest=fixture["bbox_manifest"],
                output_root=output_root,
                source_preparation_report=fixture["source_preparation"],
                bbox_report=fixture["bbox_report"],
                splits=("test",),
                roi_size=32,
            )

            output_manifest = output_root / "test_manifest.csv"
            with output_manifest.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                reader = csv.DictReader(handle)
                fieldnames = list(reader.fieldnames or [])
                rows = [dict(row) for row in reader]
            replaced_path = output_root / "frames" / rows[0]["image"]
            write_jpeg_verified(
                replaced_path,
                np.full((32, 32, 3), 255, dtype=np.uint8),
                90,
            )
            rows[0]["image_sha256"] = self._sha256(replaced_path)
            write_csv(output_manifest, fieldnames, rows)

            derived_path = output_root / ROI_PREPARATION_REPORT_NAME
            derived = json.loads(derived_path.read_text(encoding="utf-8"))
            derived["splits"]["test"]["manifest_sha256"] = self._sha256(
                output_manifest
            )
            derived_path.write_text(
                json.dumps(derived, ensure_ascii=False),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "ROI 重放"):
                verify_preparation_report(
                    derived_path,
                    output_manifest,
                    self._sha256(output_manifest),
                    5,
                    {
                        "standing": 1,
                        "bending": 1,
                        "sitting": 1,
                        "lying": 1,
                        "falling": 1,
                    },
                )

    def test_classifier拒绝篡改ROI选框字段后同步重签(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="fallguard-roi-metadata-resigned-"
        ) as temporary:
            root = Path(temporary)
            fixture = self._formal_source_fixture(root)
            output_root = root / "output"
            convert_dataset(
                data_root=fixture["data_root"],
                bbox_manifest=fixture["bbox_manifest"],
                output_root=output_root,
                source_preparation_report=fixture["source_preparation"],
                bbox_report=fixture["bbox_report"],
                splits=("test",),
                roi_size=32,
            )

            output_manifest = output_root / "test_manifest.csv"
            with output_manifest.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                reader = csv.DictReader(handle)
                fieldnames = list(reader.fieldnames or [])
                rows = [dict(row) for row in reader]
            rows[0]["roi_bbox_x"] = "0.2"
            write_csv(output_manifest, fieldnames, rows)

            derived_path = output_root / ROI_PREPARATION_REPORT_NAME
            derived = json.loads(derived_path.read_text(encoding="utf-8"))
            derived["splits"]["test"]["manifest_sha256"] = self._sha256(
                output_manifest
            )
            derived_path.write_text(
                json.dumps(derived, ensure_ascii=False),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "ROI 派生元数据.*不一致",
            ):
                verify_preparation_report(
                    derived_path,
                    output_manifest,
                    self._sha256(output_manifest),
                    5,
                    {
                        "standing": 1,
                        "bending": 1,
                        "sitting": 1,
                        "lying": 1,
                        "falling": 1,
                    },
                )

    def test_classifier拒绝篡改源继承字段后同步重签(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="fallguard-roi-source-field-resigned-"
        ) as temporary:
            root = Path(temporary)
            fixture = self._formal_source_fixture(root)
            output_root = root / "output"
            convert_dataset(
                data_root=fixture["data_root"],
                bbox_manifest=fixture["bbox_manifest"],
                output_root=output_root,
                source_preparation_report=fixture["source_preparation"],
                bbox_report=fixture["bbox_report"],
                splits=("test",),
                roi_size=32,
            )

            output_manifest = output_root / "test_manifest.csv"
            with output_manifest.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                reader = csv.DictReader(handle)
                fieldnames = list(reader.fieldnames or [])
                rows = [dict(row) for row in reader]
            rows[0]["class_name"] = "falling"
            write_csv(output_manifest, fieldnames, rows)

            derived_path = output_root / ROI_PREPARATION_REPORT_NAME
            derived = json.loads(derived_path.read_text(encoding="utf-8"))
            derived["splits"]["test"]["manifest_sha256"] = self._sha256(
                output_manifest
            )
            derived_path.write_text(
                json.dumps(derived, ensure_ascii=False),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "未完整继承源 manifest 字段",
            ):
                verify_preparation_report(
                    derived_path,
                    output_manifest,
                    self._sha256(output_manifest),
                    5,
                    {
                        "standing": 1,
                        "bending": 1,
                        "sitting": 1,
                        "lying": 1,
                        "falling": 1,
                    },
                )

    def test_classifier拒绝篡改configuration后同步重签(self) -> None:
        mutations = {
            "源配置": lambda payload: payload["configuration"].update(
                {"seed": 999}
            ),
            "ROI策略": lambda payload: payload["configuration"]["roi"].update(
                {"margin": 0.2}
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                with tempfile.TemporaryDirectory(
                    prefix="fallguard-roi-configuration-resigned-"
                ) as temporary:
                    root = Path(temporary)
                    fixture = self._formal_source_fixture(root)
                    output_root = root / "output"
                    convert_dataset(
                        data_root=fixture["data_root"],
                        bbox_manifest=fixture["bbox_manifest"],
                        output_root=output_root,
                        source_preparation_report=fixture[
                            "source_preparation"
                        ],
                        bbox_report=fixture["bbox_report"],
                        splits=("test",),
                        roi_size=32,
                    )

                    derived_path = (
                        output_root / ROI_PREPARATION_REPORT_NAME
                    )
                    derived = json.loads(
                        derived_path.read_text(encoding="utf-8")
                    )
                    mutate(derived)
                    derived_path.write_text(
                        json.dumps(derived, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    output_manifest = output_root / "test_manifest.csv"

                    with self.assertRaisesRegex(
                        ValueError,
                        "configuration.*(?:被修改|策略不一致)",
                    ):
                        verify_preparation_report(
                            derived_path,
                            output_manifest,
                            self._sha256(output_manifest),
                            5,
                            {
                                "standing": 1,
                                "bending": 1,
                                "sitting": 1,
                                "lying": 1,
                                "falling": 1,
                            },
                        )

    def test_超大ROI扩边值被安全拒绝(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="fallguard-roi-overflow-"
        ) as temporary:
            root = Path(temporary)
            fixture = self._formal_source_fixture(root)
            output_root = root / "output"
            convert_dataset(
                data_root=fixture["data_root"],
                bbox_manifest=fixture["bbox_manifest"],
                output_root=output_root,
                source_preparation_report=fixture["source_preparation"],
                bbox_report=fixture["bbox_report"],
                splits=("test",),
                roi_size=32,
            )
            derived_path = output_root / ROI_PREPARATION_REPORT_NAME
            derived = json.loads(derived_path.read_text(encoding="utf-8"))
            derived["roi"]["margin"] = 10**400
            derived_path.write_text(
                json.dumps(derived, ensure_ascii=False),
                encoding="utf-8",
            )
            output_manifest = output_root / "test_manifest.csv"

            with self.assertRaisesRegex(ValueError, "裁剪策略"):
                verify_preparation_report(
                    derived_path,
                    output_manifest,
                    self._sha256(output_manifest),
                    5,
                    {
                        "standing": 1,
                        "bending": 1,
                        "sitting": 1,
                        "lying": 1,
                        "falling": 1,
                    },
                )

    def test_rejects_dot_only_image_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-roi-dot-") as temporary:
            root = Path(temporary)
            data_root = root / "source"
            write_csv(
                data_root / "test_manifest.csv",
                ["image", "class_index"],
                [{"image": ".", "class_index": 0}],
            )
            bbox_manifest = root / "boxes.csv"
            write_csv(
                bbox_manifest,
                ["image", "x", "y", "w", "h"],
                [{"image": ".", "x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8}],
            )

            with self.assertRaisesRegex(ValueError, "图片相对路径.*无效|别名"):
                convert_dataset(
                    data_root=data_root,
                    bbox_manifest=bbox_manifest,
                    output_root=root / "output",
                    splits=("test",),
                )

    def test_ROI准备复用严格Windows图片路径门禁(self) -> None:
        invalid_paths = (
            "test/a.jpg.bin:payload",
            "test/a.jpg.bin.",
            "test /a.jpg.bin",
            "test/PRN.jpg.bin",
            "test/lpt9.jpg.bin",
        )
        for image in invalid_paths:
            with self.subTest(image=image):
                with tempfile.TemporaryDirectory(
                    prefix="fallguard-roi-windows-path-"
                ) as temporary:
                    root = Path(temporary)
                    bbox_manifest = root / "boxes.csv"
                    write_csv(
                        bbox_manifest,
                        ["image", "x", "y", "w", "h"],
                        [
                            {
                                "image": image,
                                "x": 0.1,
                                "y": 0.1,
                                "w": 0.8,
                                "h": 0.8,
                            }
                        ],
                    )

                    with self.assertRaisesRegex(
                        ValueError,
                        "ADS|尾随点或空格|保留设备名",
                    ):
                        convert_dataset(
                            data_root=root / "source",
                            bbox_manifest=bbox_manifest,
                            output_root=root / "output",
                            splits=("test",),
                        )


if __name__ == "__main__":
    unittest.main()
