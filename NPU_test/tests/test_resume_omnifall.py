from __future__ import annotations

import io
import os
import stat
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.resume_omnifall import (
    audit_candidates,
    build_curl_command,
    finalize_candidate,
    prepare_candidate,
)


class OmniFallResumeAuditTest(unittest.TestCase):
    def test_rejects_inconsistent_prefixes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-resume-") as temporary:
            root = Path(temporary)
            shorter = root / "short.partial"
            longer = root / "long.partial"
            shorter.write_bytes(b"common-wrong")
            longer.write_bytes(b"common-right-and-longer")

            with self.assertRaisesRegex(ValueError, "前缀不一致"):
                audit_candidates([shorter, longer], expected_bytes=100)

    def test_rejects_empty_and_oversized_candidates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-resume-") as temporary:
            root = Path(temporary)
            empty = root / "empty.partial"
            oversized = root / "oversized.partial"
            empty.write_bytes(b"")
            oversized.write_bytes(b"x" * 11)

            with self.assertRaisesRegex(ValueError, "为空"):
                audit_candidates([empty], expected_bytes=10)
            with self.assertRaisesRegex(ValueError, "超过预期长度"):
                audit_candidates([oversized], expected_bytes=10)

    def test_selects_largest_consistent_candidate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-resume-") as temporary:
            root = Path(temporary)
            payload = b"0123456789" * 10
            paths = []
            for name, length in (("small", 13), ("large", 89), ("middle", 47)):
                path = root / f"{name}.partial"
                path.write_bytes(payload[:length])
                paths.append(path)

            report = audit_candidates(paths, expected_bytes=len(payload))

            self.assertEqual(report["selected"]["path"], str(paths[1].resolve()))
            self.assertEqual(report["selected"]["length_bytes"], 89)
            self.assertAlmostEqual(report["selected"]["completion_ratio"], 0.89)
            self.assertTrue(report["selected"]["selected"])
            self.assertEqual(len(report["selected"]["sha256"]), 64)


class OmniFallPrepareTest(unittest.TestCase):
    def test_copies_readonly_source_to_writable_persistent_candidate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-prepare-") as temporary:
            root = Path(temporary)
            source = root / "source.partial"
            target = root / "persistent" / "archive.tar.candidate"
            source.write_bytes(b"recoverable-prefix")
            source.chmod(stat.S_IREAD)

            report = prepare_candidate(source, target, expected_bytes=100)

            self.assertEqual(target.read_bytes(), source.read_bytes())
            self.assertTrue(target.stat().st_mode & stat.S_IWRITE)
            self.assertEqual(report["action"], "copied")

            # Windows 上只读临时文件可能阻止 TemporaryDirectory 清理。
            source.chmod(stat.S_IWRITE | stat.S_IREAD)

    def test_keeps_larger_consistent_target_and_rejects_divergence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-prepare-") as temporary:
            root = Path(temporary)
            source = root / "source.partial"
            target = root / "archive.tar.candidate"
            source.write_bytes(b"prefix")
            target.write_bytes(b"prefix-with-more-data")

            report = prepare_candidate(source, target, expected_bytes=100)
            self.assertEqual(report["action"], "kept_larger_consistent_target")
            self.assertEqual(target.read_bytes(), b"prefix-with-more-data")

            source.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "前缀不一致"):
                prepare_candidate(source, target, expected_bytes=100)


class OmniFallFinalizeTest(unittest.TestCase):
    @staticmethod
    def _write_small_tar(path: Path) -> None:
        payload = b"synthetic-video-bytes"
        with tarfile.open(path, "w") as archive:
            member = tarfile.TarInfo("videos/fall/sample.mp4")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))

    def test_rejects_incomplete_candidate_before_tar_scan(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-finalize-") as temporary:
            root = Path(temporary)
            candidate = root / "archive.tar.candidate"
            candidate.write_bytes(b"partial")

            with self.assertRaisesRegex(ValueError, "尚未完成"):
                finalize_candidate(
                    candidate,
                    root / "archive.tar",
                    expected_bytes=candidate.stat().st_size + 1,
                )
            self.assertTrue(candidate.exists())
            self.assertFalse((root / "archive.tar").exists())

    def test_promotes_complete_readable_tar_atomically(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-finalize-") as temporary:
            root = Path(temporary)
            candidate = root / "archive.tar.candidate"
            final_archive = root / "archive.tar"
            self._write_small_tar(candidate)
            expected = candidate.stat().st_size

            report = finalize_candidate(
                candidate, final_archive, expected_bytes=expected
            )

            self.assertFalse(candidate.exists())
            self.assertTrue(final_archive.is_file())
            self.assertEqual(report["action"], "promoted")
            self.assertTrue(report["finalized"])
            self.assertEqual(report["archive"]["length_bytes"], expected)
            self.assertEqual(report["tar"]["video_count"], 1)

    def test_replaces_only_consistent_incomplete_final_prefix(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-finalize-") as temporary:
            root = Path(temporary)
            candidate = root / "archive.tar.candidate"
            final_archive = root / "archive.tar"
            self._write_small_tar(candidate)
            complete_payload = candidate.read_bytes()
            final_archive.write_bytes(complete_payload[:512])

            report = finalize_candidate(
                candidate,
                final_archive,
                expected_bytes=len(complete_payload),
            )

            self.assertEqual(report["action"], "replaced_incomplete_prefix")
            self.assertFalse(candidate.exists())
            self.assertEqual(final_archive.read_bytes(), complete_payload)

            self._write_small_tar(candidate)
            final_archive.write_bytes(b"different-prefix")
            with self.assertRaisesRegex(FileExistsError, "内容不同"):
                finalize_candidate(
                    candidate,
                    final_archive,
                    expected_bytes=candidate.stat().st_size,
                )


class OmniFallResumeCommandTest(unittest.TestCase):
    def test_curl_command_is_argument_array(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-command-") as temporary:
            candidate = Path(temporary) / "name with spaces.candidate"
            command = build_curl_command(
                candidate,
                url="https://example.test/archive.tar?token=a&b=c",
            )

            self.assertIsInstance(command, list)
            self.assertIn(str(candidate.resolve()), command)
            self.assertEqual(command[-1], "https://example.test/archive.tar?token=a&b=c")
            self.assertNotIn("shell", command)


if __name__ == "__main__":
    unittest.main()
