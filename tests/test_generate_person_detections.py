from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fall_detection_mvp import REVIEW_CLASSES
from training.generate_person_detections import (
    DETECTION_FIELDS,
    _write_json_atomic,
    _validated_detections,
    generate_person_detections,
    sha256_file,
)
from training.image_artifacts import write_jpeg_verified


@dataclass(frozen=True)
class FakeDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


class FakeDetector:
    def __init__(
        self,
        model_path: Path,
        *,
        zero_images: set[int] | None = None,
        confidence: float = 0.9,
    ) -> None:
        self.model_sha256 = sha256_file(model_path)
        self.model_metadata = {
            "detector_name": "fake-person-onnx",
            "version": "1.0",
            "license": "test-only",
        }
        self.runtime_metadata = {
            "runtime": "fake",
            "runtime_version": "1",
            "providers": ["FakeExecutionProvider"],
        }
        self.zero_images = zero_images or set()
        self.confidence = confidence
        self.calls = 0

    def detect(self, frame_bgr: np.ndarray) -> tuple[FakeDetection, ...]:
        call_index = self.calls
        self.calls += 1
        if call_index in self.zero_images:
            return ()
        height, width = frame_bgr.shape[:2]
        return (
            FakeDetection(
                x1=1.0,
                y1=2.0,
                x2=float(width - 1),
                y2=float(height - 2),
                confidence=self.confidence,
            ),
        )


def write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_dataset(root: Path) -> tuple[Path, list[str]]:
    images: list[str] = []
    for split_index, split in enumerate(("train", "val", "test")):
        image = f"{split}/{REVIEW_CLASSES[0]}/sample_{split}.jpg.bin"
        image_path = root / "frames" / image
        frame = np.full((40, 60, 3), 40 + split_index, dtype=np.uint8)
        image_hash = write_jpeg_verified(image_path, frame, 90)
        write_csv(
            root / f"{split}_manifest.csv",
            ["image", "image_sha256", "class_index", "class_name"],
            [
                {
                    "image": image,
                    "image_sha256": image_hash,
                    "class_index": 0,
                    "class_name": REVIEW_CLASSES[0],
                }
            ],
        )
        images.append(image)
    preparation = root / "preparation_report.json"
    preparation.write_text(
        json.dumps(
            {
                "schema_version": "phasefall-omnifall-preparation-v1",
                "formal_eligible": True,
            }
        ),
        encoding="utf-8",
    )
    return preparation, images


def fake_preparation_verification(
    _report: Path,
    manifest_path: Path,
    _manifest_sha256: str,
    _manifest_samples: int,
    _manifest_class_counts: dict[str, int],
    *,
    require_formal: bool,
) -> dict[str, object]:
    return {
        "split": manifest_path.stem.removesuffix("_manifest"),
        "formal_eligible": require_formal,
    }


class DetectionValidationTest(unittest.TestCase):
    def test_rejects_non_finite_and_out_of_bounds_boxes(self) -> None:
        invalid = (
            FakeDetection(0.0, 0.0, 20.0, 20.0, float("nan")),
            FakeDetection(-1.0, 0.0, 20.0, 20.0, 0.8),
            FakeDetection(0.0, 0.0, 101.0, 20.0, 0.8),
            FakeDetection(10.0, 10.0, 10.0, 20.0, 0.8),
        )
        for detection in invalid:
            with self.subTest(detection=detection):
                with self.assertRaises(ValueError):
                    _validated_detections(
                        (detection,),
                        image_width=100,
                        image_height=100,
                    )

    def test_sorts_by_area_then_confidence_deterministically(self) -> None:
        detections = _validated_detections(
            (
                FakeDetection(0, 0, 10, 10, 0.9),
                FakeDetection(0, 0, 20, 20, 0.7),
                FakeDetection(1, 1, 11, 11, 0.95),
            ),
            image_width=100,
            image_height=100,
        )
        self.assertEqual(
            [item["confidence"] for item in detections],
            [0.7, 0.95, 0.9],
        )


class GeneratePersonDetectionsTest(unittest.TestCase):
    def test_atomic_json_write_retries_temporary_windows_file_lock(self) -> None:
        with tempfile.TemporaryDirectory(prefix="person-detection-") as temporary:
            path = Path(temporary) / "state.json"
            real_replace = __import__("os").replace
            calls = 0

            def flaky_replace(source: Path, destination: Path) -> None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise PermissionError("temporary sharing violation")
                real_replace(source, destination)

            with patch(
                "training.generate_person_detections.os.replace",
                side_effect=flaky_replace,
            ), patch("training.generate_person_detections.time.sleep"):
                _write_json_atomic(path, {"status": "running"})

            self.assertEqual(calls, 2)
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["status"],
                "running",
            )

    def run_generation(
        self,
        temporary: str,
        *,
        detector: FakeDetector,
        resume: bool = False,
        fallback_confidence_threshold: float | None = None,
        analysis_only: bool = False,
        preparation_schema: str = "phasefall-omnifall-preparation-v1",
    ) -> tuple[dict[str, object], Path, Path, Path]:
        root = Path(temporary) / "data"
        preparation, _ = build_dataset(root)
        if preparation_schema != "phasefall-omnifall-preparation-v1":
            preparation.write_text(
                json.dumps({"schema_version": preparation_schema}),
                encoding="utf-8",
            )
        model = Path(temporary) / "person.onnx"
        if not model.exists():
            model.write_bytes(b"fake-onnx-model")
        output = root / "person_detections.csv"
        state = root / "background_logs" / "latest.json"
        with patch(
            "training.generate_person_detections.verify_preparation_report",
            side_effect=fake_preparation_verification,
        ):
            report = generate_person_detections(
                data_root=root,
                model_path=model,
                output_path=output,
                preparation_report=preparation,
                detector=detector,
                job_state_path=state,
                resume=resume,
                fallback_confidence_threshold=fallback_confidence_threshold,
                analysis_only=analysis_only,
            )
        return report, output, state, preparation

    def test_full_generation_binds_hashes_and_writes_formal_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="person-detection-") as temporary:
            model = Path(temporary) / "person.onnx"
            model.write_bytes(b"fake-onnx-model")
            detector = FakeDetector(model)

            report, output, state, preparation = self.run_generation(
                temporary,
                detector=detector,
            )

            self.assertTrue(report["formal_eligible"])
            self.assertEqual(report["coverage"]["expected_images"], 3)
            self.assertEqual(report["coverage"]["images_with_detections"], 3)
            self.assertEqual(report["coverage"]["failed_images"], 0)
            self.assertEqual(report["coverage"]["zero_person_images"], 0)
            self.assertEqual(report["coverage"]["fallback_rescued_images"], 0)
            self.assertEqual(report["output_manifest"]["row_count"], 3)
            self.assertEqual(
                report["quality_proxy"]["selected_box_confidence"]["minimum"],
                0.9,
            )
            self.assertEqual(
                report["quality_proxy"]["multi_detection_images"],
                0,
            )
            self.assertEqual(
                report["source_preparation_report"]["sha256"],
                sha256_file(preparation),
            )
            self.assertEqual(report["model"]["sha256"], sha256_file(model))
            self.assertEqual(report["model"]["version"], "1.0")
            self.assertEqual(detector.calls, 3)

            with output.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), DETECTION_FIELDS)
                rows = list(reader)
            self.assertEqual(len(rows), 3)
            self.assertTrue(
                all(len(row["source_image_sha256"]) == 64 for row in rows)
            )
            self.assertEqual([row["track_id"] for row in rows], ["0", "0", "0"])
            self.assertEqual(
                json.loads(state.read_text(encoding="utf-8"))["status"],
                "completed",
            )

    def test_zero_person_is_reported_and_blocks_formal_eligibility(self) -> None:
        with tempfile.TemporaryDirectory(prefix="person-detection-") as temporary:
            model = Path(temporary) / "person.onnx"
            model.write_bytes(b"fake-onnx-model")
            detector = FakeDetector(model, zero_images={1})

            report, _, state, _ = self.run_generation(
                temporary,
                detector=detector,
            )

            self.assertFalse(report["formal_eligible"])
            self.assertEqual(report["coverage"]["zero_person_images"], 1)
            self.assertEqual(report["coverage"]["images_with_detections"], 2)
            self.assertEqual(
                json.loads(state.read_text(encoding="utf-8"))["status"],
                "gate_failed",
            )

    def test_fallback_rescue_is_recorded_in_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="person-detection-") as temporary:
            model = Path(temporary) / "person.onnx"
            model.write_bytes(b"fake-onnx-model")
            detector = FakeDetector(model, confidence=0.08)

            report, _, _, _ = self.run_generation(
                temporary,
                detector=detector,
                fallback_confidence_threshold=0.05,
            )

            self.assertEqual(report["coverage"]["fallback_rescued_images"], 3)
            self.assertEqual(
                report["configuration"]["detection_policy"],
                "primary-then-zero-detection-fallback-v1",
            )

    def test_analysis_only_accepts_derived_report_and_stays_nonformal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="person-detection-") as temporary:
            model = Path(temporary) / "person.onnx"
            model.write_bytes(b"fake-onnx-model")
            detector = FakeDetector(model)
            report, _, _, _ = self.run_generation(
                temporary,
                detector=detector,
                analysis_only=True,
                preparation_schema="fallguard-training-derivation-v1",
            )

            self.assertFalse(report["formal_eligible"])
            self.assertTrue(report["configuration"]["analysis_only"])
            self.assertEqual(
                report["source_preparation_report"]["schema_version"],
                "fallguard-training-derivation-v1",
            )

    def test_resume_reuses_verified_checkpoint_without_reinference(self) -> None:
        with tempfile.TemporaryDirectory(prefix="person-detection-") as temporary:
            model = Path(temporary) / "person.onnx"
            model.write_bytes(b"fake-onnx-model")
            first = FakeDetector(model)
            first_report, _, _, _ = self.run_generation(
                temporary,
                detector=first,
            )
            second = FakeDetector(model)

            second_report, _, _, _ = self.run_generation(
                temporary,
                detector=second,
                resume=True,
            )

            self.assertEqual(first.calls, 3)
            self.assertEqual(second.calls, 0)
            self.assertEqual(
                second_report["checkpoint"]["resumed_results"],
                3,
            )
            self.assertEqual(
                first_report["output_manifest"]["sha256"],
                second_report["output_manifest"]["sha256"],
            )

    def test_model_hash_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="person-detection-") as temporary:
            root = Path(temporary) / "data"
            preparation, _ = build_dataset(root)
            model = Path(temporary) / "person.onnx"
            model.write_bytes(b"fake-onnx-model")
            detector = FakeDetector(model)
            detector.model_sha256 = "0" * 64
            with patch(
                "training.generate_person_detections.verify_preparation_report",
                side_effect=fake_preparation_verification,
            ):
                with self.assertRaisesRegex(ValueError, "实际哈希"):
                    generate_person_detections(
                        data_root=root,
                        model_path=model,
                        output_path=root / "person_detections.csv",
                        preparation_report=preparation,
                        detector=detector,
                    )


if __name__ == "__main__":
    unittest.main()
