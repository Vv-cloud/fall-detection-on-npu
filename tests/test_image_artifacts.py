from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from training.image_artifacts import write_jpeg_verified


class ImageArtifactsTests(unittest.TestCase):
    def test_bulk_jpeg_write_is_verified_without_per_file_fsync(self) -> None:
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "frame.jpg.bin"
            with patch("training.image_artifacts.os.fsync") as fsync:
                digest = write_jpeg_verified(destination, frame, 90)

            fsync.assert_not_called()
            self.assertTrue(destination.is_file())
            self.assertEqual(
                hashlib.sha256(destination.read_bytes()).hexdigest(),
                digest,
            )
            self.assertEqual(
                list(destination.parent.glob(f".{destination.name}.*.tmp")),
                [],
            )

    def test_durable_jpeg_write_explicitly_calls_fsync(self) -> None:
        frame = np.full((16, 16, 3), 127, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "durable.jpg.bin"
            with patch("training.image_artifacts.os.fsync") as fsync:
                write_jpeg_verified(
                    destination,
                    frame,
                    90,
                    durable=True,
                )

            fsync.assert_called_once()
            self.assertTrue(destination.is_file())


if __name__ == "__main__":
    unittest.main()
