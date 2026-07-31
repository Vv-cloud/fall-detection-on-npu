from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.run_dataset import _sha256_file, _validate_ir_source_report
from fallguard.infrared import InfraredConfig, InfraredFrameAdapter, config_from_mapping


class InfraredFrameAdapterTests(unittest.TestCase):
    def test_uint8_monochrome_outputs_three_channel_contract(self) -> None:
        frame = np.arange(64, dtype=np.uint8).reshape(8, 8)
        adapter = InfraredFrameAdapter(InfraredConfig(clahe_clip_limit=0.0))

        output = adapter.apply(frame)

        self.assertEqual(output.shape, (8, 8, 3))
        self.assertEqual(output.dtype, np.uint8)
        np.testing.assert_array_equal(output[:, :, 0], frame)
        self.assertEqual(adapter.metadata()["observed_inputs"][0]["channels"], 1)
        self.assertEqual(adapter.metadata()["observed_inputs"][0]["bit_depth"], 8)

    def test_uint16_thermal_uses_declared_sensor_range(self) -> None:
        frame = np.array([[1000, 1500], [2000, 2500]], dtype=np.uint16)
        adapter = InfraredFrameAdapter(
            InfraredConfig(
                sensor_min=1000,
                sensor_max=2000,
                clahe_clip_limit=0.0,
            )
        )

        output = adapter.apply(frame)

        self.assertEqual(int(output[0, 0, 0]), 0)
        self.assertIn(int(output[0, 1, 0]), {127, 128})
        self.assertEqual(int(output[1, 0, 0]), 255)
        self.assertEqual(int(output[1, 1, 0]), 255)
        self.assertEqual(adapter.metadata()["mapping_methods"], ["declared_sensor_range"])

    def test_pseudocolor_preserves_three_channels(self) -> None:
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        frame[:, :, 2] = 200
        adapter = InfraredFrameAdapter(
            InfraredConfig(encoding="pseudocolor", clahe_clip_limit=0.0)
        )

        np.testing.assert_array_equal(adapter.apply(frame), frame)

    def test_config_rejects_partial_sensor_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "provided together"):
            config_from_mapping({"sensor_min": 0})


class InfraredSourceEvidenceTests(unittest.TestCase):
    def test_real_ir_report_is_bound_to_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-ir-source-") as temporary:
            root = Path(temporary)
            manifest_path = root / "manifest.json"
            manifest = {
                "schema_version": "fallguard-video-manifest-v1",
                "ir_source_report": "ir-source.json",
                "videos": [
                    {"video_id": "ir-1", "path": "ir-1.mp4", "domain": "ir"}
                ],
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            source_path = root / "ir-source.json"
            source_path.write_text(
                json.dumps(
                    {
                        "schema_version": "fallguard-ir-source-v1",
                        "domain": "ir",
                        "capture_type": "real",
                        "sensor_model": "Test Thermal Sensor",
                        "source_videos": 1,
                        "ground_truth_sha256": "a" * 64,
                        "input_manifest_sha256": _sha256_file(manifest_path),
                    }
                ),
                encoding="utf-8",
            )

            evidence = _validate_ir_source_report(manifest_path, manifest)

            self.assertEqual(evidence["capture_type"], "real")
            self.assertEqual(evidence["sensor_model"], "Test Thermal Sensor")

    def test_ir_manifest_without_source_report_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-ir-source-") as temporary:
            root = Path(temporary)
            manifest_path = root / "manifest.json"
            manifest = {
                "videos": [
                    {"video_id": "ir-1", "path": "ir-1.mp4", "domain": "ir"}
                ]
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "real IR source report"):
                _validate_ir_source_report(manifest_path, manifest)


if __name__ == "__main__":
    unittest.main()
