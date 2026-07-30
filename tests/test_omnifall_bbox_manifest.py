from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.image_artifacts import write_jpeg_verified
from training.omnifall_bbox_manifest import (
    DETECTION_FIELDS,
    _normalize_relative_path,
    audit_official_metadata,
    convert_detector_manifest,
    sha256_file,
)


def write_csv(
    path: Path,
    fieldnames: list[str] | tuple[str, ...],
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_frame_dataset(
    root: Path,
    images: list[str],
    split: str = "train",
) -> dict[str, str]:
    image_hashes: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    for index, image in enumerate(images):
        image_path = root / "frames" / image
        image_path.parent.mkdir(parents=True, exist_ok=True)
        frame = np.full((80, 120, 3), index * 20, dtype=np.uint8)
        image_hash = write_jpeg_verified(image_path, frame, 90)
        image_hashes[image] = image_hash
        rows.append(
            {
                "image": image,
                "image_sha256": image_hash,
                "class_index": 0,
            }
        )
    write_csv(
        root / f"{split}_manifest.csv",
        ["image", "image_sha256", "class_index"],
        rows,
    )
    return image_hashes


class OmniFallMetadataAuditTest(unittest.TestCase):
    def test_rejects_absolute_and_parent_paths(self) -> None:
        for value in (
            "C:/frames/sample.jpg.bin",
            "/frames/sample.jpg.bin",
            "../sample.jpg.bin",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "安全的相对路径"):
                    _normalize_relative_path(value, "image")

    def test_reports_missing_spatial_annotations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-audit-") as temporary:
            root = Path(temporary)
            write_csv(
                root / "labels" / "of-syn.csv",
                [
                    "path",
                    "label",
                    "start",
                    "end",
                    "subject",
                    "cam",
                    "dataset",
                    "age_group",
                ],
                [
                    {
                        "path": "fall/a",
                        "label": 1,
                        "start": 0,
                        "end": 1,
                        "subject": -1,
                        "cam": -1,
                        "dataset": "of-syn",
                        "age_group": "adult",
                    },
                    {
                        "path": "adl/b",
                        "label": 8,
                        "start": 0,
                        "end": 1,
                        "subject": -1,
                        "cam": -1,
                        "dataset": "of-syn",
                        "age_group": "adult",
                    },
                ],
            )
            for split, paths in (
                ("train", ["fall/a"]),
                ("val", ["adl/b"]),
                ("test", []),
            ):
                write_csv(
                    root / "splits" / "syn" / "random" / f"{split}.csv",
                    ["path"],
                    [{"path": path} for path in paths],
                )

            report = audit_official_metadata(root)

            self.assertFalse(report["can_generate_ground_truth_bbox_from_metadata"])
            self.assertFalse(report["labels"]["bbox_coordinate_fields_present"])
            self.assertEqual(report["labels"]["segment_count"], 2)
            self.assertEqual(report["labels"]["video_count"], 2)
            self.assertEqual(
                report["split_integrity"]["overlap_video_counts"]["train_val"],
                0,
            )
            self.assertIn(
                "official_segment_labels_have_no_spatial_coordinates",
                report["reason_codes"],
            )


class OmniFallDetectorConversionTest(unittest.TestCase):
    def detection_row(
        self,
        image: str,
        source_image_sha256: str,
        **overrides: object,
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "image": image,
            "source_image_sha256": source_image_sha256,
            "category": "person",
            "x1": 12,
            "y1": 8,
            "x2": 72,
            "y2": 72,
            "image_width": 120,
            "image_height": 80,
            "confidence": 0.9,
            "track_id": "person-1",
            "coordinate_space": "pixel_xyxy",
            "detector": "human-detector",
            "detector_version": "1.0.0",
            "model_sha256": "a" * 64,
        }
        row.update(overrides)
        return row

    def build_formal_fixture(
        self,
        root: Path,
        *,
        images: list[str] | None = None,
        detection_rows: list[dict[str, object]] | None = None,
    ) -> dict[str, Any]:
        data_root = root / "data"
        images = images or ["train/standing/sample.jpg.bin"]
        image_hashes = write_frame_dataset(data_root, images)

        model_path = root / "detector.onnx"
        model_path.write_bytes(b"fixed-person-detector-model")
        model_sha256 = sha256_file(model_path)

        if detection_rows is None:
            detection_rows = [
                self.detection_row(
                    image,
                    image_hashes[image],
                    track_id=f"person-{index + 1}",
                    model_sha256=model_sha256,
                )
                for index, image in enumerate(images)
            ]
        detections = root / "detections.csv"
        write_csv(detections, DETECTION_FIELDS, detection_rows)

        manifest_path = data_root / "train_manifest.csv"
        manifest_sha256 = sha256_file(manifest_path)
        preparation = {
            "schema_version": "phasefall-omnifall-preparation-v1",
            "dataset": {"formal_eligible": True},
            "splits": {
                "train": {
                    "manifest_sha256": manifest_sha256,
                    "written_samples": len(images),
                }
            },
        }
        preparation_path = data_root / "preparation_report.json"
        preparation_path.write_text(
            json.dumps(preparation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        person_images = {
            str(row["image"]).replace("\\", "/")
            for row in detection_rows
            if str(row["category"]).casefold() == "person"
        }
        detector_report = {
            "schema_version": "phasefall-person-detection-v1",
            "formal_eligible": True,
            "output_manifest": {
                "path": "detections.csv",
                "sha256": sha256_file(detections),
                "row_count": len(detection_rows),
                "images_with_detections": len(person_images),
            },
            "model": {
                "name": "human-detector",
                "version": "1.0.0",
                "path": "detector.onnx",
                "sha256": model_sha256,
                "size_bytes": model_path.stat().st_size,
                "license": "Apache-2.0",
            },
            "runtime": {"provider": "CPUExecutionProvider"},
            "configuration": {"confidence_threshold": 0.25},
            "source_preparation_report": {
                "path": "data/preparation_report.json",
                "sha256": sha256_file(preparation_path),
                "schema_version": "phasefall-omnifall-preparation-v1",
            },
            "source_manifests": {
                "train": {
                    "path": "data/train_manifest.csv",
                    "sha256": manifest_sha256,
                    "samples": len(images),
                    "image_hashes_verified": len(images),
                }
            },
            "coverage": {
                "expected_images": len(images),
                "attempted_images": len(images),
                "succeeded_images": len(images),
                "failed_images": 0,
                "zero_person_images": 0,
                "images_with_detections": len(person_images),
                "rows": len(detection_rows),
                "missing_rate": 0.0,
            },
        }
        detector_report_path = root / "detector_report.json"
        detector_report_path.write_text(
            json.dumps(detector_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {
            "data_root": data_root,
            "images": images,
            "image_hashes": image_hashes,
            "model_path": model_path,
            "model_sha256": model_sha256,
            "detections": detections,
            "detector_report": detector_report_path,
            "detector_report_payload": detector_report,
            "preparation": preparation_path,
            "output": root / "derived" / "person_boxes.csv",
        }

    def rewrite_detector_report(
        self,
        fixture: dict[str, Any],
        payload: dict[str, Any],
    ) -> None:
        fixture["detector_report"].write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def test_converts_pixel_boxes_with_traceable_provenance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-convert-") as temporary:
            root = Path(temporary)
            data_root = root / "data"
            image = "train/standing/sample.jpg.bin"
            image_hash = write_frame_dataset(data_root, [image])[image]
            detections = root / "detections.csv"
            write_csv(
                detections,
                DETECTION_FIELDS,
                [
                    self.detection_row(
                        image,
                        image_hash,
                        x1=-12,
                        x2=132,
                        confidence=0.8,
                        track_id="large",
                    ),
                    self.detection_row(
                        image,
                        image_hash,
                        x1=24,
                        x2=48,
                        confidence=0.95,
                        track_id="small",
                    ),
                    self.detection_row(
                        image,
                        image_hash,
                        category="chair",
                        confidence=0.99,
                    ),
                ],
            )
            output = root / "person_boxes.csv"

            report = convert_detector_manifest(
                data_root=data_root,
                detector_manifest=detections,
                output_path=output,
                splits=("train",),
                min_confidence=0.5,
            )

            with output.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["track_id"], "large")
            self.assertEqual(rows[0]["x"], "0")
            self.assertEqual(rows[0]["w"], "1")
            self.assertEqual(rows[0]["y"], "0.1")
            self.assertEqual(rows[0]["h"], "0.8")
            self.assertEqual(rows[0]["bbox_model_sha256"], "a" * 64)
            self.assertFalse(report["formal_eligible"])
            self.assertIsNone(report["detector_report"])
            self.assertEqual(report["boundary"], "detector_derived_not_ground_truth")
            self.assertEqual(report["coverage"]["covered_images"], 1)
            self.assertEqual(report["box_count"], 2)

    def test_accepts_audited_formal_report_and_multiple_people(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-formal-") as temporary:
            root = Path(temporary)
            image = "train/standing/sample.jpg.bin"
            data_root = root / "data"
            image_hash = write_frame_dataset(data_root, [image])[image]
            model_path = root / "detector.onnx"
            model_path.write_bytes(b"fixed-person-detector-model")
            model_sha = sha256_file(model_path)
            rows = [
                self.detection_row(
                    image,
                    image_hash,
                    track_id="person-large",
                    x1=0,
                    x2=100,
                    model_sha256=model_sha,
                ),
                self.detection_row(
                    image,
                    image_hash,
                    track_id="person-small",
                    x1=30,
                    x2=60,
                    model_sha256=model_sha,
                ),
            ]
            fixture = self.build_formal_fixture(
                root,
                images=[image],
                detection_rows=rows,
            )

            report = convert_detector_manifest(
                data_root=fixture["data_root"],
                detector_manifest=fixture["detections"],
                detector_report=fixture["detector_report"],
                output_path=fixture["output"],
                splits=("train",),
            )

            self.assertTrue(report["formal_eligible"])
            self.assertEqual(report["box_count"], 2)
            self.assertEqual(report["coverage"]["expected_images"], 1)
            self.assertEqual(report["coverage"]["covered_images"], 1)
            self.assertEqual(report["coverage"]["missing_images"], 0)
            self.assertEqual(
                report["detector_report"]["schema_version"],
                "phasefall-person-detection-v1",
            )
            self.assertEqual(
                report["detector_report"]["sha256"],
                sha256_file(fixture["detector_report"]),
            )
            referenced_report = (
                fixture["output"].parent / report["detector_report"]["path"]
            ).resolve()
            self.assertEqual(referenced_report, fixture["detector_report"].resolve())
            saved_report = json.loads(
                fixture["output"].with_suffix(".report.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                saved_report["output_manifest_sha256"],
                report["output_manifest_sha256"],
            )

    def test_formal_data_requires_explicit_detector_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-no-report-") as temporary:
            fixture = self.build_formal_fixture(Path(temporary))

            with self.assertRaisesRegex(ValueError, "--detector-report"):
                convert_detector_manifest(
                    data_root=fixture["data_root"],
                    detector_manifest=fixture["detections"],
                    output_path=fixture["output"],
                    splits=("train",),
                )
            self.assertFalse(fixture["output"].exists())

    def test_analysis_only_allows_bounded_missing_on_formal_source(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-analysis-") as temporary:
            root = Path(temporary)
            images = [
                "train/standing/one.jpg.bin",
                "train/standing/two.jpg.bin",
            ]
            fixture = self.build_formal_fixture(root, images=images)
            rows = []
            with fixture["detections"].open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))[:1]
            write_csv(fixture["detections"], DETECTION_FIELDS, rows)

            report = convert_detector_manifest(
                data_root=fixture["data_root"],
                detector_manifest=fixture["detections"],
                output_path=fixture["output"],
                splits=("train",),
                max_missing_rate=0.5,
                analysis_only=True,
            )

            self.assertFalse(report["formal_eligible"])
            self.assertTrue(report["analysis_only"])
            self.assertEqual(report["coverage"]["missing_images"], 1)
            self.assertIsNone(report["detector_report"])

    def test_analysis_only_rejects_formal_detector_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-analysis-") as temporary:
            fixture = self.build_formal_fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError, "must not provide"):
                convert_detector_manifest(
                    data_root=fixture["data_root"],
                    detector_manifest=fixture["detections"],
                    detector_report=fixture["detector_report"],
                    output_path=fixture["output"],
                    splits=("train",),
                    analysis_only=True,
                )

    def test_rejects_non_formal_detector_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-not-formal-") as temporary:
            fixture = self.build_formal_fixture(Path(temporary))
            payload = fixture["detector_report_payload"]
            payload["formal_eligible"] = False
            self.rewrite_detector_report(fixture, payload)

            with self.assertRaisesRegex(ValueError, "formal_eligible=true"):
                convert_detector_manifest(
                    data_root=fixture["data_root"],
                    detector_manifest=fixture["detections"],
                    detector_report=fixture["detector_report"],
                    output_path=fixture["output"],
                    splits=("train",),
                )

    def test_rejects_tampered_detector_csv(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-csv-tamper-") as temporary:
            fixture = self.build_formal_fixture(Path(temporary))
            with fixture["detections"].open(
                "a",
                encoding="utf-8",
                newline="",
            ) as handle:
                handle.write("\n")

            with self.assertRaisesRegex(ValueError, "输出 CSV SHA-256"):
                convert_detector_manifest(
                    data_root=fixture["data_root"],
                    detector_manifest=fixture["detections"],
                    detector_report=fixture["detector_report"],
                    output_path=fixture["output"],
                    splits=("train",),
                )

    def test_rejects_tampered_model_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-model-tamper-") as temporary:
            fixture = self.build_formal_fixture(Path(temporary))
            fixture["model_path"].write_bytes(b"tampered-model")

            with self.assertRaisesRegex(ValueError, "模型文件 SHA-256"):
                convert_detector_manifest(
                    data_root=fixture["data_root"],
                    detector_manifest=fixture["detections"],
                    detector_report=fixture["detector_report"],
                    output_path=fixture["output"],
                    splits=("train",),
                )

    def test_rejects_tampered_source_manifest_evidence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-source-tamper-") as temporary:
            fixture = self.build_formal_fixture(Path(temporary))
            payload = fixture["detector_report_payload"]
            payload["source_manifests"]["train"]["sha256"] = "f" * 64
            self.rewrite_detector_report(fixture, payload)

            with self.assertRaisesRegex(ValueError, "train manifest SHA-256"):
                convert_detector_manifest(
                    data_root=fixture["data_root"],
                    detector_manifest=fixture["detections"],
                    detector_report=fixture["detector_report"],
                    output_path=fixture["output"],
                    splits=("train",),
                )

    def test_rejects_source_image_replaced_after_formal_preparation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-frame-tamper-") as temporary:
            fixture = self.build_formal_fixture(Path(temporary))
            image = fixture["images"][0]
            replaced_frame = np.full((80, 120, 3), 255, dtype=np.uint8)
            replaced_sha256 = write_jpeg_verified(
                fixture["data_root"] / "frames" / image,
                replaced_frame,
                90,
            )
            replacement_row = self.detection_row(
                image,
                replaced_sha256,
                model_sha256=fixture["model_sha256"],
            )
            write_csv(
                fixture["detections"],
                DETECTION_FIELDS,
                [replacement_row],
            )
            payload = fixture["detector_report_payload"]
            payload["output_manifest"]["sha256"] = sha256_file(
                fixture["detections"]
            )
            self.rewrite_detector_report(fixture, payload)

            with self.assertRaisesRegex(
                ValueError,
                "源图像 SHA-256 与 train manifest 不一致",
            ):
                convert_detector_manifest(
                    data_root=fixture["data_root"],
                    detector_manifest=fixture["detections"],
                    detector_report=fixture["detector_report"],
                    output_path=fixture["output"],
                    splits=("train",),
                )

    def test_rejects_source_image_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-image-sha-") as temporary:
            root = Path(temporary)
            data_root = root / "data"
            image = "train/standing/sample.jpg.bin"
            write_frame_dataset(data_root, [image])
            detections = root / "detections.csv"
            write_csv(
                detections,
                DETECTION_FIELDS,
                [self.detection_row(image, "b" * 64)],
            )

            with self.assertRaisesRegex(ValueError, "源图像 SHA-256 不一致"):
                convert_detector_manifest(
                    data_root=data_root,
                    detector_manifest=detections,
                    output_path=root / "person_boxes.csv",
                    splits=("train",),
                )

    def test_rejects_non_finite_values(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-nonfinite-") as temporary:
            root = Path(temporary)
            data_root = root / "data"
            image = "train/standing/sample.jpg.bin"
            image_hash = write_frame_dataset(data_root, [image])[image]
            detections = root / "detections.csv"
            write_csv(
                detections,
                DETECTION_FIELDS,
                [self.detection_row(image, image_hash, confidence="nan")],
            )

            with self.assertRaisesRegex(ValueError, "非有限数值"):
                convert_detector_manifest(
                    data_root=data_root,
                    detector_manifest=detections,
                    output_path=root / "person_boxes.csv",
                    splits=("train",),
                )

    def test_rejects_empty_or_duplicate_track_id(self) -> None:
        for track_ids, expected_error in (
            ([""], "track_id 不能为空"),
            (["same", "same"], "track_id 重复"),
        ):
            with self.subTest(track_ids=track_ids):
                with tempfile.TemporaryDirectory(
                    prefix="omnifall-bbox-track-"
                ) as temporary:
                    root = Path(temporary)
                    data_root = root / "data"
                    image = "train/standing/sample.jpg.bin"
                    image_hash = write_frame_dataset(data_root, [image])[image]
                    detections = root / "detections.csv"
                    write_csv(
                        detections,
                        DETECTION_FIELDS,
                        [
                            self.detection_row(
                                image,
                                image_hash,
                                track_id=track_id,
                                x1=12 + index,
                            )
                            for index, track_id in enumerate(track_ids)
                        ],
                    )

                    with self.assertRaisesRegex(ValueError, expected_error):
                        convert_detector_manifest(
                            data_root=data_root,
                            detector_manifest=detections,
                            output_path=root / "person_boxes.csv",
                            splits=("train",),
                        )

    def test_rejects_unknown_image_and_mixed_provenance(self) -> None:
        cases = (
            (
                lambda image, image_hash: [
                    self.detection_row(
                        "train/standing/unknown.jpg.bin",
                        image_hash,
                    )
                ],
                "未知图像",
            ),
            (
                lambda image, image_hash: [
                    self.detection_row(image, image_hash, track_id="one"),
                    self.detection_row(
                        image,
                        image_hash,
                        track_id="two",
                        detector_version="2.0.0",
                    ),
                ],
                "一组检测器版本",
            ),
        )
        for row_factory, expected_error in cases:
            with self.subTest(expected_error=expected_error):
                with tempfile.TemporaryDirectory(
                    prefix="omnifall-bbox-input-"
                ) as temporary:
                    root = Path(temporary)
                    data_root = root / "data"
                    image = "train/standing/sample.jpg.bin"
                    image_hash = write_frame_dataset(data_root, [image])[image]
                    detections = root / "detections.csv"
                    write_csv(
                        detections,
                        DETECTION_FIELDS,
                        row_factory(image, image_hash),
                    )
                    with self.assertRaisesRegex(ValueError, expected_error):
                        convert_detector_manifest(
                            data_root=data_root,
                            detector_manifest=detections,
                            output_path=root / "person_boxes.csv",
                            splits=("train",),
                        )

    def test_rejects_missing_person_box_before_writing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-missing-") as temporary:
            root = Path(temporary)
            data_root = root / "data"
            images = [
                "train/standing/one.jpg.bin",
                "train/standing/two.jpg.bin",
            ]
            hashes = write_frame_dataset(data_root, images)
            detections = root / "detections.csv"
            write_csv(
                detections,
                DETECTION_FIELDS,
                [self.detection_row(images[0], hashes[images[0]])],
            )
            output = root / "person_boxes.csv"

            with self.assertRaisesRegex(RuntimeError, "缺失率 50.00%"):
                convert_detector_manifest(
                    data_root=data_root,
                    detector_manifest=detections,
                    output_path=output,
                    splits=("train",),
                )
            self.assertFalse(output.exists())

    def test_rejects_reported_image_size_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-size-") as temporary:
            root = Path(temporary)
            data_root = root / "data"
            image = "train/standing/sample.jpg.bin"
            image_hash = write_frame_dataset(data_root, [image])[image]
            detections = root / "detections.csv"
            write_csv(
                detections,
                DETECTION_FIELDS,
                [self.detection_row(image, image_hash, image_width=121)],
            )

            with self.assertRaisesRegex(ValueError, "与源图 120x80 不一致"):
                convert_detector_manifest(
                    data_root=data_root,
                    detector_manifest=detections,
                    output_path=root / "person_boxes.csv",
                    splits=("train",),
                )


if __name__ == "__main__":
    unittest.main()
