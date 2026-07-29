from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REVIEW_PATH = (
    PROJECT_ROOT
    / "evidence"
    / "bbox"
    / "yolov8n_pose_zero_detection_visual_review.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ZeroDetectionVisualReviewEvidenceTest(unittest.TestCase):
    def test_visual_review_matches_threshold_audit(self) -> None:
        review = json.loads(REVIEW_PATH.read_text(encoding="utf-8"))
        threshold_ref = review["threshold_audit"]
        threshold_path = PROJECT_ROOT / threshold_ref["path"]
        threshold = json.loads(threshold_path.read_text(encoding="utf-8"))

        self.assertEqual(_sha256(threshold_path), threshold_ref["sha256"])
        self.assertFalse(review["accuracy_claim"])
        self.assertFalse(review["formal_ground_truth"])
        self.assertFalse(review["candidate_adoption_authorized"])
        self.assertTrue(review["team_confirmation_required"])

        threshold_images = {
            item["image"]: (
                item["split"],
                item["class_name"],
                item["image_sha256"],
                len(item["detections_at_min_threshold"]),
            )
            for item in threshold["images"]
        }
        review_images = review["images"]
        self.assertEqual(len(review_images), 12)
        self.assertEqual(len({item["image"] for item in review_images}), 12)
        self.assertEqual({item["image"] for item in review_images}, set(threshold_images))

        for item in review_images:
            self.assertEqual(
                (
                    item["split"],
                    item["class_name"],
                    item["image_sha256"],
                    item["candidate_count_at_0_10"],
                ),
                threshold_images[item["image"]],
            )
            self.assertNotEqual(item["split"], "test")

    def test_summary_is_recomputed_from_rows(self) -> None:
        review = json.loads(REVIEW_PATH.read_text(encoding="utf-8"))
        rows = review["images"]
        summary = review["summary"]

        visible = [item for item in rows if item["visible_person"]]
        no_person = [item for item in rows if not item["visible_person"]]
        usable = [
            item
            for item in rows
            if item["assessment"] in {"usable_candidate", "borderline_candidate"}
        ]
        false_positive = [
            item
            for item in rows
            if item["assessment"]
            in {"false_positive_candidate", "false_positive_largest_candidate"}
        ]
        visible_without_candidate = [
            item
            for item in visible
            if item["candidate_count_at_0_10"] == 0
        ]

        self.assertEqual(summary["reviewed_images"], len(rows))
        self.assertEqual(summary["visible_person_images"], len(visible))
        self.assertEqual(summary["no_visible_person_images"], len(no_person))
        self.assertEqual(
            summary["numeric_recovered_at_0_10"],
            sum(item["candidate_count_at_0_10"] > 0 for item in rows),
        )
        self.assertEqual(summary["largest_candidate_usable_or_borderline"], len(usable))
        self.assertEqual(
            summary["largest_candidate_clear_false_positive"],
            len(false_positive),
        )
        self.assertEqual(
            summary["visible_person_with_no_candidate_at_0_10"],
            len(visible_without_candidate),
        )
        self.assertEqual(
            summary["train_images"],
            sum(item["split"] == "train" for item in rows),
        )
        self.assertEqual(
            summary["val_images"],
            sum(item["split"] == "val" for item in rows),
        )
        self.assertEqual(
            summary["test_images"],
            sum(item["split"] == "test" for item in rows),
        )


if __name__ == "__main__":
    unittest.main()
