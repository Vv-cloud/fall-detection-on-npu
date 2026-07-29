from __future__ import annotations

import csv
import hashlib
import json
import sys
import tarfile
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.audit_person_detection_resampling import (
    audit_resampling,
    main,
)
from training.image_artifacts import write_jpeg_verified


@dataclass(frozen=True)
class FakeKeypoint:
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class FakeDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    keypoints: tuple[FakeKeypoint, ...]


class FakeDetector:
    def __init__(
        self,
        model_path: Path,
        *,
        mode: str = "good",
        minimum_mean: float = 80.0,
    ) -> None:
        self.model_path = model_path.resolve()
        self.model_sha256 = sha256_file(model_path)
        self.confidence_threshold = 0.25
        self.nms_iou_threshold = 0.45
        self.input_size = 640
        self.include_keypoints = True
        self.runtime_metadata = {
            "runtime": "fake-test-runtime",
            "runtime_version": "1",
            "providers": ["CPUExecutionProvider"],
        }
        self.mode = mode
        self.minimum_mean = minimum_mean
        self.calls = 0

    def detect(self, frame_bgr: np.ndarray) -> tuple[FakeDetection, ...]:
        self.calls += 1
        mean = float(frame_bgr.mean())
        if self.mode == "none" or mean < self.minimum_mean:
            return ()
        confidence = min(0.99, 0.30 + mean / 300.0)
        if self.mode == "edge":
            box = (0.0, 0.0, 63.0, 47.0)
        elif self.mode == "tiny":
            box = (4.0, 4.0, 6.0, 6.0)
        else:
            box = (4.0, 4.0, 44.0, 36.0)
        keypoint_count = 2 if self.mode == "few_keypoints" else 5
        keypoints = tuple(
            FakeKeypoint(10.0 + index, 10.0 + index, 0.9)
            for index in range(keypoint_count)
        )
        return (FakeDetection(*box, confidence, keypoints),)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def write_test_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    if not writer.isOpened():
        raise RuntimeError("测试环境无法创建 MP4 临时视频")
    try:
        for index in range(21):
            writer.write(
                np.full(
                    (48, 64, 3),
                    min(250, index * 10),
                    dtype=np.uint8,
                )
            )
    finally:
        writer.release()


def rewrite_json(path: Path, mutate) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return sha256_file(path)


def refresh_checkpoint_evidence(
    fixture: dict[str, Path | str],
) -> None:
    fixture["baseline_sha256"] = rewrite_json(
        fixture["baseline"],
        lambda payload: payload["checkpoint"].update(
            {"sha256": sha256_file(fixture["checkpoint"])}
        ),
    )


def refresh_output_evidence(
    fixture: dict[str, Path | str],
) -> None:
    fixture["baseline_sha256"] = rewrite_json(
        fixture["baseline"],
        lambda payload: payload["output_manifest"].update(
            {"sha256": sha256_file(fixture["output_csv"])}
        ),
    )


def build_fixture(
    root: Path,
    *,
    zero_split: str = "train",
    official_split: str | None = None,
    source_label: int = 1,
) -> dict[str, Path | str]:
    data_root = root / "data"
    data_root.mkdir()
    official_split = official_split or zero_split
    class_name = "falling" if source_label == 1 else "lying"
    image = (
        f"{zero_split}/{class_name}/"
        f"scene__demo__{source_label}_0000000_0.jpg.bin"
    )
    image_path = data_root / "frames" / image
    image_hash = write_jpeg_verified(
        image_path,
        np.full((48, 64, 3), 20, dtype=np.uint8),
        90,
    )
    detected_image = (
        f"{zero_split}/standing/scene__demo__8_0000000_1.jpg.bin"
    )
    detected_image_path = data_root / "frames" / detected_image
    detected_image_hash = write_jpeg_verified(
        detected_image_path,
        np.full((48, 64, 3), 100, dtype=np.uint8),
        90,
    )
    selected_video = data_root / "selected_videos/scene/demo.mp4"
    write_test_video(selected_video)
    archive_path = root / "omnifall.tar"
    with tarfile.open(archive_path, "w") as archive:
        archive.add(selected_video, arcname="./scene/demo.mp4")

    labels_path = data_root / "labels/of-syn.csv"
    write_csv(
        labels_path,
        ["path", "label", "start", "end"],
        [
            {
                "path": "scene/demo",
                "label": source_label,
                "start": 0.0,
                "end": 2.0,
            },
            {
                "path": "scene/demo",
                "label": 8,
                "start": 0.0,
                "end": 2.0,
            },
            {"path": "scene/unrelated", "label": 9, "start": 1.0, "end": 1.0},
        ],
    )
    split_paths: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        split_path = data_root / f"splits/syn/random/{split}.csv"
        write_csv(
            split_path,
            ["path"],
            [{"path": "scene/demo"}] if split == official_split else [],
        )
        split_paths[split] = split_path

    manifest_fields = [
        "image",
        "image_sha256",
        "class_name",
        "source_label",
        "video_path",
        "timestamp_s",
    ]
    source_manifests: dict[str, dict[str, object]] = {}
    split_summaries: dict[str, dict[str, object]] = {}
    expected_ratio = 0.60 if source_label in {1, 3, 5, 7, 10, 12, 15} else 0.50
    for split in ("train", "val", "test"):
        rows: list[dict[str, object]] = []
        if split == zero_split:
            rows.append(
                {
                    "image": image,
                    "image_sha256": image_hash,
                    "class_name": class_name,
                    "source_label": source_label,
                    "video_path": "scene/demo",
                    "timestamp_s": f"{2.0 * expected_ratio:.4f}",
                }
            )
            rows.append(
                {
                    "image": detected_image,
                    "image_sha256": detected_image_hash,
                    "class_name": "standing",
                    "source_label": 8,
                    "video_path": "scene/demo",
                    "timestamp_s": "1.0000",
                }
            )
        manifest_path = data_root / f"{split}_manifest.csv"
        write_csv(manifest_path, manifest_fields, rows)
        manifest_hash = sha256_file(manifest_path)
        source_manifests[split] = {
            "path": manifest_path.name,
            "sha256": manifest_hash,
            "samples": len(rows),
        }
        split_summaries[split] = {
            "manifest": manifest_path.name,
            "manifest_sha256": manifest_hash,
            "selected_segments": len(rows),
            "written_samples": len(rows),
            "failures": 0,
        }

    metadata = [{"path": "labels/of-syn.csv", "sha256": sha256_file(labels_path)}]
    metadata.extend(
        {
            "path": f"splits/syn/random/{split}.csv",
            "sha256": sha256_file(path),
        }
        for split, path in split_paths.items()
    )
    preparation_path = data_root / "preparation_report.json"
    preparation_path.write_text(
        json.dumps(
            {
                "schema_version": "phasefall-omnifall-preparation-v1",
                "dataset": {
                    "formal_eligible": True,
                    "archive": {
                        "path": archive_path.name,
                        "size_bytes": archive_path.stat().st_size,
                        "sha256": sha256_file(archive_path),
                    },
                    "metadata": metadata,
                },
                "configuration": {"jpeg_quality": 90},
                "splits": split_summaries,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    model_path = root / "person.onnx"
    model_path.write_bytes(b"fake-person-model")
    checkpoint_path = data_root / "background_logs/person.progress.jsonl"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    selected_images_hash = hashlib.sha256(
        (image + "\n" + detected_image + "\n").encode("utf-8")
    ).hexdigest()
    with checkpoint_path.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "schema_version": (
                        "phasefall-person-detection-checkpoint-v1"
                    ),
                    "kind": "header",
                    "identity": {
                        "model_sha256": sha256_file(model_path),
                        "confidence_threshold": 0.25,
                        "nms_iou_threshold": 0.45,
                        "provider": "CPUExecutionProvider",
                        "input_size": 640,
                        "splits": ["train", "val", "test"],
                        "selected_images": 2,
                        "selected_images_sha256": selected_images_hash,
                        "source_manifests": {
                            split: {
                                "samples": evidence["samples"],
                                "sha256": evidence["sha256"],
                            }
                            for split, evidence in source_manifests.items()
                        },
                    },
                }
            )
            + "\n"
        )
        handle.write(
            json.dumps(
                {
                    "kind": "image",
                    "image": image,
                    "source_image_sha256": image_hash,
                    "image_width": 64,
                    "image_height": 48,
                    "detections": [],
                    "error": None,
                }
            )
            + "\n"
        )
        handle.write(
            json.dumps(
                {
                    "kind": "image",
                    "image": detected_image,
                    "source_image_sha256": detected_image_hash,
                    "image_width": 64,
                    "image_height": 48,
                    "detections": [
                        {
                            "x1": 4.0,
                            "y1": 4.0,
                            "x2": 44.0,
                            "y2": 36.0,
                            "confidence": 0.9,
                        }
                    ],
                    "error": None,
                }
            )
            + "\n"
        )
    output_csv = data_root / "person_detections.csv"
    write_csv(
        output_csv,
        [
            "image",
            "source_image_sha256",
            "category",
            "x1",
            "y1",
            "x2",
            "y2",
            "image_width",
            "image_height",
            "confidence",
            "track_id",
            "coordinate_space",
            "detector",
            "detector_version",
            "model_sha256",
        ],
        [
            {
                "image": detected_image,
                "source_image_sha256": detected_image_hash,
                "category": "person",
                "x1": "4",
                "y1": "4",
                "x2": "44",
                "y2": "36",
                "image_width": "64",
                "image_height": "48",
                "confidence": "0.9",
                "track_id": "0",
                "coordinate_space": "pixel_xyxy",
                "detector": "fake",
                "detector_version": "1",
                "model_sha256": sha256_file(model_path),
            }
        ],
    )
    baseline_path = data_root / "person_detections.report.json"
    baseline_path.write_text(
        json.dumps(
            {
                "schema_version": "phasefall-person-detection-v1",
                "formal_eligible": False,
                "model": {
                    "sha256": sha256_file(model_path),
                    "size_bytes": model_path.stat().st_size,
                },
                "configuration": {
                    "provider": "CPUExecutionProvider",
                    "input_size": 640,
                    "confidence_threshold": 0.25,
                    "nms_iou_threshold": 0.45,
                    "selection": {
                        "splits": ["train", "val", "test"],
                        "sample_per_class": None,
                        "limit": None,
                    },
                },
                "source_preparation_report": {
                    "path": preparation_path.name,
                    "sha256": sha256_file(preparation_path),
                    "schema_version": "phasefall-omnifall-preparation-v1",
                },
                "source_manifests": source_manifests,
                "coverage": {
                    "expected_images": 2,
                    "attempted_images": 2,
                    "succeeded_images": 2,
                    "failed_images": 0,
                    "failed_examples": [],
                    "missing_checkpoint_images": 0,
                    "zero_person_images": 1,
                    "zero_person_examples": [image],
                    "images_with_detections": 1,
                    "rows": 1,
                },
                "output_manifest": {
                    "path": output_csv.name,
                    "sha256": sha256_file(output_csv),
                    "row_count": 1,
                    "images_with_detections": 1,
                },
                "checkpoint": {
                    "path": "background_logs/person.progress.jsonl",
                    "sha256": sha256_file(checkpoint_path),
                    "resumed_results": 0,
                    "new_attempts": 2,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "data_root": data_root,
        "model": model_path,
        "archive": archive_path,
        "baseline": baseline_path,
        "baseline_sha256": sha256_file(baseline_path),
        "preparation": preparation_path,
        "image": image_path,
        "detected_image": detected_image_path,
        "selected_video": selected_video,
        "checkpoint": checkpoint_path,
        "output_csv": output_csv,
        "train_manifest": data_root / "train_manifest.csv",
    }


def run_audit(
    fixture: dict[str, Path | str],
    detector: FakeDetector,
    *,
    ratios=(0.50, 0.75),
    output_path: Path | None = None,
):
    return audit_resampling(
        data_root=fixture["data_root"],
        baseline_report_path=fixture["baseline"],
        expected_baseline_report_sha256=fixture["baseline_sha256"],
        model_path=fixture["model"],
        archive_path=fixture["archive"],
        candidate_ratios=ratios,
        detector=detector,
        allow_injected_test_detector=True,
        output_path=output_path,
    )


class PersonDetectionResamplingAuditTest(unittest.TestCase):
    def test_validates_full_chain_and_returns_raw_candidate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            detector = FakeDetector(fixture["model"])
            report = run_audit(
                fixture,
                detector,
                ratios=(0.75, 0.50, 0.51, 0.90),
            )

            self.assertTrue(
                report["baseline_detection_output"]["full_baseline_verified"]
            )
            self.assertTrue(
                report["baseline_detection_output"]["checkpoint"][
                    "full_checkpoint_verified"
                ]
            )
            self.assertTrue(
                report["archive"]["sha256_verified_against_preparation"]
            )
            self.assertTrue(report["injected_test_detector"])
            self.assertFalse(report["real_audit_eligible"])
            image = report["images"][0]
            self.assertEqual(image["status"], "raw_detector_candidate_found")
            self.assertTrue(image["manual_visual_review_required"])
            self.assertEqual(
                image["raw_detector_candidate"]["candidate_ratio"],
                0.5,
            )
            self.assertEqual(
                image["source_video"]["eligible_candidate_ratios"],
                [0.5, 0.51, 0.75],
            )
            self.assertTrue(
                image["source_video"]["skipped_duplicate_candidates"]
            )
            for candidate in image["candidates"]:
                self.assertLessEqual(
                    candidate["seek_error_pos_msec_to_frame_s"],
                    0.111,
                )
            self.assertTrue(report["manual_visual_review_required"])
            self.assertNotIn(
                str(Path(temporary).resolve()),
                json.dumps(report, ensure_ascii=False),
            )

    def test_rejects_limited_baseline_and_split_misplacement(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            fixture["baseline_sha256"] = rewrite_json(
                fixture["baseline"],
                lambda payload: payload["configuration"]["selection"].update(
                    {"limit": 1}
                ),
            )
            with self.assertRaisesRegex(ValueError, "全量运行"):
                run_audit(fixture, FakeDetector(fixture["model"]))

        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(
                Path(temporary),
                zero_split="train",
                official_split="val",
            )
            with self.assertRaisesRegex(ValueError, "不属于官方 train"):
                run_audit(fixture, FakeDetector(fixture["model"]))

    def test_rejects_incomplete_baseline_coverage(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            fixture["baseline_sha256"] = rewrite_json(
                fixture["baseline"],
                lambda payload: payload["coverage"].update(
                    {"succeeded_images": 0}
                ),
            )
            with self.assertRaisesRegex(
                ValueError,
                "expected/attempted/succeeded",
            ):
                run_audit(fixture, FakeDetector(fixture["model"]))

    def test_rejects_missing_or_tampered_checkpoint(self) -> None:
        for mode in ("missing", "tampered", "semantic"):
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory(
                    prefix="resampling-audit-"
                ) as temporary:
                    fixture = build_fixture(Path(temporary))
                    if mode == "missing":
                        fixture["checkpoint"].unlink()
                    else:
                        if mode == "tampered":
                            with fixture["checkpoint"].open(
                                "a",
                                encoding="utf-8",
                            ) as handle:
                                handle.write("tampered\n")
                        else:
                            lines = fixture["checkpoint"].read_text(
                                encoding="utf-8"
                            ).splitlines()
                            header = json.loads(lines[0])
                            header["identity"]["selected_images"] = 0
                            fixture["checkpoint"].write_text(
                                json.dumps(header)
                                + "\n"
                                + lines[1]
                                + "\n",
                                encoding="utf-8",
                            )
                            fixture["baseline_sha256"] = rewrite_json(
                                fixture["baseline"],
                                lambda payload: payload["checkpoint"].update(
                                    {
                                        "sha256": sha256_file(
                                            fixture["checkpoint"]
                                        )
                                    }
                                ),
                            )
                    with self.assertRaisesRegex(
                        (FileNotFoundError, ValueError),
                        "checkpoint",
                    ):
                        run_audit(
                            fixture,
                            FakeDetector(fixture["model"]),
                        )

    def test_binds_header_input_size_and_baseline_provider(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            fixture["baseline_sha256"] = rewrite_json(
                fixture["baseline"],
                lambda payload: payload["configuration"].update(
                    {"provider": "WrongExecutionProvider"}
                ),
            )
            with self.assertRaisesRegex(ValueError, "Provider"):
                run_audit(fixture, FakeDetector(fixture["model"]))

        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            lines = fixture["checkpoint"].read_text(
                encoding="utf-8"
            ).splitlines()
            header = json.loads(lines[0])
            header["identity"]["input_size"] = 320
            lines[0] = json.dumps(header)
            fixture["checkpoint"].write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8",
            )
            refresh_checkpoint_evidence(fixture)
            with self.assertRaisesRegex(ValueError, "header identity"):
                run_audit(fixture, FakeDetector(fixture["model"]))

    def test_checkpoint_last_write_wins_old_failure_then_success(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            lines = fixture["checkpoint"].read_text(
                encoding="utf-8"
            ).splitlines()
            latest_zero = json.loads(lines[1])
            old_failure = {
                "kind": "image",
                "image": latest_zero["image"],
                "source_image_sha256": latest_zero["source_image_sha256"],
                "detections": [],
                "error": "RuntimeError: 历史失败",
            }
            lines.insert(1, json.dumps(old_failure, ensure_ascii=False))
            fixture["checkpoint"].write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8",
            )
            refresh_checkpoint_evidence(fixture)

            report = run_audit(fixture, FakeDetector(fixture["model"]))

            self.assertEqual(
                report["baseline_detection_output"]["checkpoint"][
                    "duplicate_or_resumed_records"
                ],
                1,
            )

    def test_rejects_latest_record_schema_box_and_canonical_alias(self) -> None:
        for mode in ("missing_error", "bad_box", "case_alias"):
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory(
                    prefix="resampling-audit-"
                ) as temporary:
                    fixture = build_fixture(Path(temporary))
                    lines = fixture["checkpoint"].read_text(
                        encoding="utf-8"
                    ).splitlines()
                    latest = json.loads(lines[-1])
                    if mode == "missing_error":
                        latest.pop("error")
                    elif mode == "bad_box":
                        latest["detections"][0].pop("x2")
                    else:
                        latest["image"] = latest["image"].upper()
                    lines[-1] = json.dumps(latest)
                    fixture["checkpoint"].write_text(
                        "\n".join(lines) + "\n",
                        encoding="utf-8",
                    )
                    refresh_checkpoint_evidence(fixture)
                    expected = {
                        "missing_error": "缺少 error",
                        "bad_box": "detection 缺少字段",
                        "case_alias": "canonical",
                    }[mode]
                    with self.assertRaisesRegex(ValueError, expected):
                        run_audit(
                            fixture,
                            FakeDetector(fixture["model"]),
                        )

    def test_rejects_checkpoint_csv_box_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            with fixture["output_csv"].open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                reader = csv.DictReader(handle)
                fields = list(reader.fieldnames or ())
                rows = list(reader)
            rows[0]["x1"] = "5"
            write_csv(fixture["output_csv"], fields, rows)
            refresh_output_evidence(fixture)
            with self.assertRaisesRegex(ValueError, "逐框不一致"):
                run_audit(fixture, FakeDetector(fixture["model"]))

    def test_rejects_test_zero_and_tampered_selected_video(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary), zero_split="test")
            detector = FakeDetector(fixture["model"])
            with self.assertRaisesRegex(ValueError, "拒绝使用 test"):
                run_audit(fixture, detector)
            self.assertEqual(detector.calls, 0)

        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            with fixture["selected_video"].open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "归档成员不一致"):
                run_audit(fixture, FakeDetector(fixture["model"]))

    def test_quality_gate_rejects_fake_boxes(self) -> None:
        for mode, reason in (
            ("edge", "bbox_touches_image_edge"),
            ("tiny", "bbox_area_ratio_out_of_range"),
            ("few_keypoints", "insufficient_valid_keypoints"),
        ):
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory(
                    prefix="resampling-audit-"
                ) as temporary:
                    fixture = build_fixture(Path(temporary))
                    report = run_audit(
                        fixture,
                        FakeDetector(fixture["model"], mode=mode),
                        ratios=(0.5,),
                    )
                    image = report["images"][0]
                    self.assertEqual(
                        image["status"],
                        "no_raw_detector_candidate",
                    )
                    rejection = image["candidates"][0][
                        "detection_summary"
                    ]["detections"][0]["rejection_reasons"]
                    self.assertIn(reason, rejection)

    def test_static_segment_allows_full_ratio_range(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary), source_label=6)
            report = run_audit(
                fixture,
                FakeDetector(fixture["model"]),
                ratios=(0.05, 0.95),
            )
            self.assertEqual(
                report["images"][0]["source_video"][
                    "eligible_candidate_ratios"
                ],
                [0.05, 0.95],
            )

    def test_output_collision_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError, "覆盖任何输入"):
                run_audit(
                    fixture,
                    FakeDetector(fixture["model"]),
                    output_path=fixture["baseline"],
                )

    def test_job_state_collision_never_overwrites_protected_input(self) -> None:
        for protected_name in ("model", "baseline", "archive"):
            with self.subTest(protected_name=protected_name):
                with tempfile.TemporaryDirectory(
                    prefix="resampling-audit-"
                ) as temporary:
                    root = Path(temporary)
                    fixture = build_fixture(root)
                    protected_path = fixture[protected_name]
                    before = protected_path.read_bytes()
                    argv = [
                        "--data-root",
                        str(fixture["data_root"]),
                        "--baseline-report",
                        str(fixture["baseline"]),
                        "--baseline-report-sha256",
                        str(fixture["baseline_sha256"]),
                        "--model",
                        str(fixture["model"]),
                        "--archive",
                        str(fixture["archive"]),
                        "--output",
                        str(root / "evidence/audit.json"),
                        "--job-state",
                        str(protected_path),
                    ]
                    with self.assertRaises(ValueError):
                        main(argv)
                    self.assertEqual(before, protected_path.read_bytes())

    def test_safe_job_state_records_initial_identity_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            root = Path(temporary)
            fixture = build_fixture(root)
            fixture["baseline"].write_text("{", encoding="utf-8")
            baseline_before = fixture["baseline"].read_bytes()
            job_state = root / "logs/failed-job.json"
            argv = [
                "--data-root",
                str(fixture["data_root"]),
                "--baseline-report",
                str(fixture["baseline"]),
                "--baseline-report-sha256",
                str(fixture["baseline_sha256"]),
                "--model",
                str(fixture["model"]),
                "--archive",
                str(fixture["archive"]),
                "--output",
                str(root / "evidence/audit.json"),
                "--job-state",
                str(job_state),
            ]
            with self.assertRaises(ValueError):
                main(argv)
            state = json.loads(job_state.read_text(encoding="utf-8"))
            self.assertEqual(state["status"], "failed")
            self.assertEqual(baseline_before, fixture["baseline"].read_bytes())
            self.assertNotIn(
                str(root.resolve()),
                json.dumps(state, ensure_ascii=False),
            )

    def test_main_writes_completed_job_state_atomically(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resampling-audit-") as temporary:
            root = Path(temporary)
            fixture = build_fixture(root)
            output = root / "evidence/audit.json"
            job_state = root / "logs/job.json"
            fake_report = {"summary": {"audited_zero_images": 1}}
            argv = [
                "--data-root",
                str(fixture["data_root"]),
                "--baseline-report",
                str(fixture["baseline"]),
                "--baseline-report-sha256",
                str(fixture["baseline_sha256"]),
                "--model",
                str(fixture["model"]),
                "--archive",
                str(fixture["archive"]),
                "--output",
                str(output),
                "--job-state",
                str(job_state),
            ]
            def fake_audit(**_kwargs):
                running = json.loads(job_state.read_text(encoding="utf-8"))
                self.assertEqual(running["status"], "running")
                self.assertIn("input_hashes", running)
                self.assertIn("output", running)
                return fake_report
            with patch(
                "training.audit_person_detection_resampling.audit_resampling",
                side_effect=fake_audit,
            ):
                main(argv)
            state = json.loads(job_state.read_text(encoding="utf-8"))
            self.assertEqual(state["schema_version"], "phasefall-background-job-v1")
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["summary"], fake_report["summary"])
            self.assertEqual(state["report_sha256"], sha256_file(output))
            self.assertNotIn(
                str(root.resolve()),
                json.dumps(state, ensure_ascii=False),
            )


if __name__ == "__main__":
    unittest.main()
