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

from training.build_bbox_review_set import (
    Candidate,
    DIAGNOSTIC_SAMPLING_MODE,
    DETECTION_FIELDS,
    FORMAL_SAMPLE_SIZE,
    FORMAL_SAMPLING_MODE,
    REVIEW_FIELDS,
    SourceItem,
    build_bbox_review_set,
    select_uniform_candidates,
    sha256_file,
)


def write_csv(
    path: Path,
    fieldnames: tuple[str, ...] | list[str],
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def make_box(
    image: str,
    image_hash: str,
    *,
    kind: str,
    model_hash: str,
) -> list[dict[str, object]]:
    common = {
        "image": image,
        "source_image_sha256": image_hash,
        "category": "person",
        "image_width": 100,
        "image_height": 100,
        "track_id": "0",
        "coordinate_space": "pixel_xyxy",
        "detector": "fake-person-detector",
        "detector_version": "1.0",
        "model_sha256": model_hash,
    }
    if kind == "no_detection":
        return []
    values: list[tuple[float, float, float, float, float]]
    if kind == "multi_person":
        values = [(25, 10, 70, 90, 0.9), (2, 5, 20, 45, 0.8)]
    elif kind == "low_confidence":
        values = [(25, 10, 70, 90, 0.3)]
    elif kind == "small_person":
        values = [(10, 10, 20, 30, 0.9)]
    elif kind == "border_touch":
        values = [(0, 10, 50, 90, 0.9)]
    elif kind == "extreme_aspect":
        values = [(10, 40, 90, 70, 0.9)]
    elif kind == "invalid_box":
        values = [(-1, 10, 50, 90, 0.9)]
    else:
        values = [(30, 10, 70, 90, 0.9)]
    return [
        {
            **common,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "confidence": confidence,
        }
        for x1, y1, x2, y2, confidence in values
    ]


def build_formal_fixture(root: Path, image_count: int = 750) -> dict[str, Path]:
    data_root = root / "data"
    frame = np.full((100, 100, 3), 127, dtype=np.uint8)
    encoded, buffer = cv2.imencode(".jpg", frame)
    if not encoded:
        raise RuntimeError("测试 JPEG 编码失败")
    image_payload = buffer.tobytes()
    image_hash = hashlib.sha256(image_payload).hexdigest()
    class_names = ["standing", "bending", "sitting", "lying", "falling"]
    difficulties = [
        "no_detection",
        "multi_person",
        "low_confidence",
        "small_person",
        "border_touch",
        "extreme_aspect",
        "invalid_box",
        "nominal",
    ]
    model_path = root / "fake_person_detector.onnx"
    model_path.write_bytes(b"fake-person-detector-model")
    model_hash = sha256_file(model_path)
    detector_rows: list[dict[str, object]] = []
    split_summaries: dict[str, dict[str, object]] = {}
    manifest_descriptors: dict[str, dict[str, object]] = {}
    per_split = image_count // 3
    remainder = image_count % 3
    created = 0
    for split_index, split in enumerate(("train", "val", "test")):
        count = per_split + (1 if split_index < remainder else 0)
        manifest_rows: list[dict[str, object]] = []
        for local_index in range(count):
            global_index = created + local_index
            class_index = global_index % len(class_names)
            image = (
                f"{split}/{class_names[class_index]}/"
                f"sample_{global_index:04d}.jpg.bin"
            )
            image_path = data_root / "frames" / image
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(image_payload)
            manifest_rows.append(
                {
                    "image": image,
                    "image_sha256": image_hash,
                    "class_index": class_index,
                    "class_name": class_names[class_index],
                    "video_path": f"source/{split}/video_{global_index // 2:04d}",
                }
            )
            detector_rows.extend(
                make_box(
                    image,
                    image_hash,
                    kind=difficulties[global_index % len(difficulties)],
                    model_hash=model_hash,
                )
            )
        created += count
        manifest_path = data_root / f"{split}_manifest.csv"
        write_csv(
            manifest_path,
            [
                "image",
                "image_sha256",
                "class_index",
                "class_name",
                "video_path",
            ],
            manifest_rows,
        )
        manifest_hash = sha256_file(manifest_path)
        split_summaries[split] = {
            "manifest": f"{split}_manifest.csv",
            "manifest_sha256": manifest_hash,
            "written_samples": len(manifest_rows),
            "failures": 0,
        }
        manifest_descriptors[split] = {
            "path": f"{split}_manifest.csv",
            "sha256": manifest_hash,
            "samples": len(manifest_rows),
        }

    preparation = data_root / "preparation_report.json"
    preparation.write_text(
        json.dumps(
            {
                "schema_version": "phasefall-omnifall-preparation-v1",
                "dataset": {"formal_eligible": True},
                "configuration": {"class_names": class_names},
                "splits": split_summaries,
            }
        ),
        encoding="utf-8",
    )
    detector_csv = data_root / "person_detections.csv"
    write_csv(detector_csv, DETECTION_FIELDS, detector_rows)
    images_with_detections = len(
        {str(row["image"]) for row in detector_rows}
    )
    detector_report = data_root / "person_detections.report.json"
    detector_report.write_text(
        json.dumps(
            {
                "schema_version": "phasefall-person-detection-v1",
                "formal_eligible": False,
                "model": {
                    "name": "fake-person-detector",
                    "version": "1.0",
                    "path": str(model_path),
                    "sha256": sha256_file(model_path),
                },
                "source_preparation_report": {
                    "path": str(preparation),
                    "sha256": sha256_file(preparation)
                },
                "source_manifests": manifest_descriptors,
                "coverage": {
                    "expected_images": image_count,
                    "attempted_images": image_count,
                    "succeeded_images": image_count,
                    "failed_images": 0,
                    "missing_checkpoint_images": 0,
                    "zero_person_images": image_count
                    - images_with_detections,
                    "images_with_detections": images_with_detections,
                },
                "output_manifest": {
                    "path": str(detector_csv),
                    "sha256": sha256_file(detector_csv),
                    "row_count": len(detector_rows),
                    "images_with_detections": images_with_detections,
                },
            }
        ),
        encoding="utf-8",
    )
    return {
        "data_root": data_root,
        "preparation": preparation,
        "detector_csv": detector_csv,
        "detector_report": detector_report,
        "model": model_path,
    }


class BboxReviewSetTest(unittest.TestCase):
    def test_uniform_selection_is_independent_of_detector_outcome(self) -> None:
        first: list[Candidate] = []
        second: list[Candidate] = []
        for index in range(300):
            source = SourceItem(
                image=f"test/standing/sample_{index:04d}.jpg.bin",
                source_image_sha256=f"{index:064x}",
                split="test",
                class_index=0,
                class_name="standing",
                video_path=f"source/test/video_{index:04d}",
                source_manifest_sha256="a" * 64,
            )
            first.append(
                Candidate(
                    source=source,
                    boxes=(),
                    difficulty_type="no_detection",
                    difficulty_score=1.0,
                    selected_box=None,
                )
            )
            second.append(
                Candidate(
                    source=source,
                    boxes=(),
                    difficulty_type="nominal",
                    difficulty_score=0.0,
                    selected_box=None,
                )
            )
        selected_first = select_uniform_candidates(
            first,
            sample_size=240,
            seed=20260729,
        )
        selected_second = select_uniform_candidates(
            second,
            sample_size=240,
            seed=20260729,
        )
        self.assertEqual(
            [item.source.image for item in selected_first],
            [item.source.image for item in selected_second],
        )

    def test_builds_stable_formal_uniform_package_without_fake_metrics(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = build_formal_fixture(root)
            reports = []
            manifests = []
            for name in ("first", "second"):
                output = root / name
                reports.append(
                    build_bbox_review_set(
                        data_root=fixture["data_root"],
                        detector_csv=fixture["detector_csv"],
                        detector_report=fixture["detector_report"],
                        preparation_report=fixture["preparation"],
                        output_dir=output,
                        sample_size=FORMAL_SAMPLE_SIZE,
                        copy_images=False,
                    )
                )
                manifests.append((output / "review_manifest.csv").read_bytes())
            self.assertEqual(manifests[0], manifests[1])
            self.assertEqual(
                reports[0]["metrics_status"],
                "not_computed_without_human_ground_truth",
            )
            self.assertTrue(reports[0]["formal_eligible"])
            self.assertTrue(reports[0]["review_ready"])
            self.assertTrue(reports[0]["artifact_integrity_verified"])
            self.assertFalse(reports[0]["detector_coverage_gate_passed"])
            rows = read_csv(root / "first" / "review_manifest.csv")
            self.assertEqual(len(rows), FORMAL_SAMPLE_SIZE)
            self.assertEqual(set(rows[0]), set(REVIEW_FIELDS))
            self.assertEqual({row["split"] for row in rows}, {"test"})
            self.assertEqual(
                {row["sampling_mode"] for row in rows},
                {FORMAL_SAMPLING_MODE},
            )
            self.assertEqual(
                {row["detector_csv_sha256"] for row in rows},
                {sha256_file(fixture["detector_csv"])},
            )
            template = read_csv(root / "first" / "ground_truth_template.csv")
            self.assertEqual(len(template), FORMAL_SAMPLE_SIZE)
            self.assertEqual(
                {row["annotation_state"] for row in template},
                {"pending"},
            )
            self.assertEqual({row["category"] for row in template}, {""})
            blinded = read_csv(
                root / "first" / "blinded_annotation_manifest.csv"
            )
            self.assertEqual(len(blinded), FORMAL_SAMPLE_SIZE)
            self.assertNotIn("difficulty_type", blinded[0])
            self.assertNotIn("detector_person_count", blinded[0])
            self.assertEqual(
                reports[0]["selection"]["candidate_population"],
                250,
            )
            self.assertEqual(
                reports[0]["selection"]["inclusion_probability"],
                FORMAL_SAMPLE_SIZE / 250,
            )

    def test_diagnostic_stratified_is_never_formal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = build_formal_fixture(root)
            report = build_bbox_review_set(
                data_root=fixture["data_root"],
                detector_csv=fixture["detector_csv"],
                detector_report=fixture["detector_report"],
                preparation_report=fixture["preparation"],
                output_dir=root / "diagnostic",
                splits=("train", "val", "test"),
                sample_size=200,
                seed=1234,
                sampling_mode=DIAGNOSTIC_SAMPLING_MODE,
                copy_images=False,
            )
            self.assertFalse(report["formal_eligible"])
            self.assertFalse(report["selection"]["outcome_independent"])

    def test_rejects_detector_csv_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = build_formal_fixture(root)
            with fixture["detector_csv"].open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "检测 CSV SHA-256"):
                build_bbox_review_set(
                    data_root=fixture["data_root"],
                    detector_csv=fixture["detector_csv"],
                    detector_report=fixture["detector_report"],
                    preparation_report=fixture["preparation"],
                    output_dir=root / "output",
                    sample_size=FORMAL_SAMPLE_SIZE,
                    copy_images=False,
                )

    def test_refuses_formal_cherry_pick_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = build_formal_fixture(root)
            cases = (
                {"sample_size": 239},
                {"seed": 7},
                {"splits": ("train",)},
                {"low_confidence_threshold": 0.6},
            )
            for overrides in cases:
                with self.subTest(overrides=overrides):
                    with self.assertRaisesRegex(
                        ValueError,
                        "formal_uniform_test 固定要求",
                    ):
                        build_bbox_review_set(
                            data_root=fixture["data_root"],
                            detector_csv=fixture["detector_csv"],
                            detector_report=fixture["detector_report"],
                            preparation_report=fixture["preparation"],
                            output_dir=root / "output",
                            copy_images=False,
                            **overrides,
                        )


if __name__ == "__main__":
    unittest.main()
