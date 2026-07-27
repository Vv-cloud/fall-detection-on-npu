"""审计并安全恢复 OmniFall OF-Syn 官方归档。

本模块只使用 Python 标准库。默认命令不会访问网络；只有 ``resume --execute``
会以参数数组启动 curl，避免把路径或 URL 拼接到 shell 命令中。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Sequence
from urllib.parse import urlparse


OFFICIAL_ARCHIVE_SIZE_BYTES = 9_716_480_000
OFFICIAL_ARCHIVE_URL = (
    "https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/"
    "data_files/omnifall-synthetic_av1.tar?download=true"
)
SCHEMA_VERSION = "fallguard-omnifall-resume-v1"
READ_CHUNK_BYTES = 4 * 1024 * 1024
VIDEO_SUFFIXES = {".avi", ".mkv", ".mov", ".mp4", ".webm"}


def sha256_file(path: Path) -> str:
    """以流式方式计算文件 SHA-256。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(READ_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_file(path: Path, expected_bytes: int) -> tuple[Path, int]:
    if expected_bytes <= 0:
        raise ValueError("预期归档字节数必须大于 0")
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"找不到候选文件：{resolved}")
    length = resolved.stat().st_size
    if length == 0:
        raise ValueError(f"候选文件为空：{resolved}")
    if length > expected_bytes:
        raise ValueError(
            f"候选文件超过预期长度：{resolved}，"
            f"{length} > {expected_bytes} bytes"
        )
    return resolved, length


def file_is_prefix(smaller: Path, larger: Path) -> bool:
    """流式判断较小文件是否逐字节等于较大文件的前缀。"""

    smaller = smaller.resolve()
    larger = larger.resolve()
    smaller_size = smaller.stat().st_size
    larger_size = larger.stat().st_size
    if smaller_size > larger_size:
        return False
    if smaller == larger:
        return True

    remaining = smaller_size
    with smaller.open("rb") as small_handle, larger.open("rb") as large_handle:
        while remaining:
            wanted = min(READ_CHUNK_BYTES, remaining)
            small_chunk = small_handle.read(wanted)
            large_chunk = large_handle.read(wanted)
            if len(small_chunk) != wanted or small_chunk != large_chunk:
                return False
            remaining -= wanted
    return True


def audit_candidates(
    candidate_paths: Sequence[Path | str],
    *,
    expected_bytes: int = OFFICIAL_ARCHIVE_SIZE_BYTES,
) -> dict[str, Any]:
    """审计显式候选列表并选择最大且与其余候选前缀一致的文件。"""

    if not candidate_paths:
        raise ValueError("必须显式提供至少一个候选路径")

    validated: list[tuple[int, Path, int]] = []
    seen: set[Path] = set()
    for index, raw_path in enumerate(candidate_paths):
        path, length = _validated_file(Path(raw_path), expected_bytes)
        if path in seen:
            raise ValueError(f"候选路径重复：{path}")
        seen.add(path)
        validated.append((index, path, length))

    # 相同长度时保留调用方显式列表中的首个路径，确保选择结果稳定。
    selected_index, selected_path, selected_length = max(
        validated, key=lambda item: (item[2], -item[0])
    )
    del selected_index
    for _, path, length in validated:
        if not file_is_prefix(path, selected_path):
            raise ValueError(
                "候选文件前缀不一致，拒绝选择恢复点："
                f"{path}（{length} bytes）与 "
                f"{selected_path}（{selected_length} bytes）"
            )

    candidates: list[dict[str, Any]] = []
    for _, path, length in validated:
        ratio = length / expected_bytes
        candidates.append(
            {
                "path": str(path),
                "length_bytes": length,
                "sha256": sha256_file(path),
                "completion_ratio": ratio,
                "completion_percent": ratio * 100.0,
                "selected": path == selected_path,
            }
        )
    selected_record = next(item for item in candidates if item["selected"])
    return {
        "schema_version": SCHEMA_VERSION,
        "operation": "audit",
        "expected_bytes": expected_bytes,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "selected": dict(selected_record),
    }


def _make_writable(path: Path) -> None:
    """清除 Windows 只读属性，同时为 POSIX 用户补充写权限。"""

    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IWRITE | stat.S_IWUSR)


def _atomic_copy(source: Path, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        with source.open("rb") as source_handle, temporary_path.open(
            "wb"
        ) as destination_handle:
            shutil.copyfileobj(source_handle, destination_handle, READ_CHUNK_BYTES)
            destination_handle.flush()
            os.fsync(destination_handle.fileno())
        if sha256_file(temporary_path) != expected_sha256:
            raise OSError("候选副本 SHA-256 与源文件不一致")
        _make_writable(temporary_path)
        if destination.exists():
            _make_writable(destination)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def prepare_candidate(
    selected_source: Path | str,
    destination: Path | str,
    *,
    expected_bytes: int = OFFICIAL_ARCHIVE_SIZE_BYTES,
) -> dict[str, Any]:
    """把已选恢复点安全复制到持久候选，不覆盖不一致内容。"""

    source, source_length = _validated_file(Path(selected_source), expected_bytes)
    source_sha256 = sha256_file(source)
    target = Path(destination).expanduser().resolve()

    if target == source:
        _make_writable(target)
        action = "kept_same_path"
    elif target.exists():
        target, target_length = _validated_file(target, expected_bytes)
        if target_length <= source_length:
            if not file_is_prefix(target, source):
                raise ValueError("持久候选不是选中源的前缀，拒绝静默覆盖")
            if target_length == source_length:
                action = "kept_identical"
            else:
                _atomic_copy(source, target, source_sha256)
                action = "replaced_with_larger_source"
        else:
            if not file_is_prefix(source, target):
                raise ValueError("持久候选与选中源前缀不一致，拒绝静默覆盖")
            action = "kept_larger_consistent_target"
        _make_writable(target)
    else:
        _atomic_copy(source, target, source_sha256)
        action = "copied"

    final_length = target.stat().st_size
    final_sha256 = sha256_file(target)
    return {
        "schema_version": SCHEMA_VERSION,
        "operation": "prepare",
        "expected_bytes": expected_bytes,
        "selected_source": {
            "path": str(source),
            "length_bytes": source_length,
            "sha256": source_sha256,
        },
        "candidate": {
            "path": str(target),
            "length_bytes": final_length,
            "sha256": final_sha256,
            "completion_ratio": final_length / expected_bytes,
            "completion_percent": final_length / expected_bytes * 100.0,
        },
        "action": action,
    }


def validate_tar_structure(path: Path | str) -> dict[str, Any]:
    """完整扫描 tar 头并拒绝空归档、危险路径或无视频文件的结构。"""

    archive_path = Path(path).resolve()
    member_count = 0
    file_count = 0
    video_count = 0
    first_member: str | None = None
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            for member in archive:
                member_count += 1
                if first_member is None:
                    first_member = member.name
                normalized = member.name.replace("\\", "/")
                pure_path = PurePosixPath(normalized)
                if (
                    pure_path.is_absolute()
                    or ".." in pure_path.parts
                    or not normalized.strip("/")
                ):
                    raise ValueError(f"tar 包含不安全成员路径：{member.name}")
                if member.isfile():
                    file_count += 1
                    if pure_path.suffix.lower() in VIDEO_SUFFIXES:
                        video_count += 1
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ValueError(f"候选不是可完整读取的 tar：{archive_path}") from exc

    if member_count == 0 or file_count == 0:
        raise ValueError(f"tar 归档为空或不含普通文件：{archive_path}")
    if video_count == 0:
        raise ValueError(f"tar 结构中未发现视频文件：{archive_path}")
    return {
        "member_count": member_count,
        "file_count": file_count,
        "video_count": video_count,
        "first_member": first_member,
        "safe_member_paths": True,
    }


def finalize_candidate(
    candidate: Path | str,
    final_archive: Path | str,
    *,
    expected_bytes: int = OFFICIAL_ARCHIVE_SIZE_BYTES,
) -> dict[str, Any]:
    """校验完整候选，并在同一目录中原子晋升为正式归档。"""

    candidate_path, length = _validated_file(Path(candidate), expected_bytes)
    if length != expected_bytes:
        raise ValueError(
            f"候选归档尚未完成：{length} / {expected_bytes} bytes，禁止 finalize"
        )
    structure = validate_tar_structure(candidate_path)
    digest = sha256_file(candidate_path)
    final_path = Path(final_archive).expanduser().resolve()
    final_path.parent.mkdir(parents=True, exist_ok=True)

    if candidate_path.parent != final_path.parent:
        raise ValueError("为保证原子晋升，candidate 与正式归档必须位于同一目录")
    if candidate_path == final_path:
        raise ValueError("candidate 与正式归档路径不能相同")
    if final_path.exists():
        final_length = final_path.stat().st_size
        if (
            final_length == length
            and file_is_prefix(candidate_path, final_path)
            and sha256_file(final_path) == digest
        ):
            action = "kept_identical_final"
        elif final_length < length and file_is_prefix(final_path, candidate_path):
            # 只允许用已验证完整归档替换它的较短前缀，覆盖前先清除只读属性。
            _make_writable(final_path)
            _make_writable(candidate_path)
            os.replace(candidate_path, final_path)
            action = "replaced_incomplete_prefix"
        else:
            raise FileExistsError(f"正式归档已存在且内容不同：{final_path}")
    else:
        _make_writable(candidate_path)
        os.replace(candidate_path, final_path)
        action = "promoted"

    return {
        "schema_version": SCHEMA_VERSION,
        "operation": "finalize",
        "expected_bytes": expected_bytes,
        "archive": {
            "path": str(final_path),
            "length_bytes": length,
            "sha256": digest,
        },
        "tar": structure,
        "action": action,
        "finalized": True,
    }


def build_curl_command(
    candidate: Path | str,
    *,
    url: str = OFFICIAL_ARCHIVE_URL,
    curl_executable: str = "curl.exe",
) -> list[str]:
    """构造不经过 shell 的 curl 断点续传参数数组。"""

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("续传 URL 必须是有效的 HTTP 或 HTTPS 地址")
    target = Path(candidate).expanduser().resolve()
    return [
        curl_executable,
        "--silent",
        "--show-error",
        "--fail",
        "--location",
        "--retry",
        "100",
        "--retry-all-errors",
        "--retry-delay",
        "5",
        "--connect-timeout",
        "20",
        "--continue-at",
        "-",
        "--output",
        str(target),
        url,
    ]


def resume_candidate(
    candidate: Path | str,
    *,
    url: str = OFFICIAL_ARCHIVE_URL,
    curl_executable: str = "curl.exe",
    execute: bool = False,
    expected_bytes: int = OFFICIAL_ARCHIVE_SIZE_BYTES,
) -> dict[str, Any]:
    """打印或显式执行 curl；默认只生成命令，不访问网络。"""

    target, length = _validated_file(Path(candidate), expected_bytes)
    _make_writable(target)
    command = build_curl_command(
        target, url=url, curl_executable=curl_executable
    )
    if execute:
        subprocess.run(command, check=True, shell=False)
    final_length = target.stat().st_size
    if final_length > expected_bytes:
        raise ValueError(
            f"续传后候选超过预期长度：{final_length} > {expected_bytes} bytes"
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "operation": "resume",
        "candidate": str(target),
        "length_bytes_before": length,
        "length_bytes_after": final_length,
        "complete": final_length == expected_bytes,
        "command": command,
        "executed": execute,
    }


def _add_expected_bytes(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--expected-bytes",
        type=int,
        default=OFFICIAL_ARCHIVE_SIZE_BYTES,
        help=f"预期归档字节数，默认 {OFFICIAL_ARCHIVE_SIZE_BYTES}",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="审计、安全复制并恢复 OF-Syn 官方归档"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="审计候选并选择最大一致恢复点")
    audit_parser.add_argument(
        "--candidate",
        type=Path,
        action="append",
        required=True,
        help="候选文件路径；可重复提供",
    )
    _add_expected_bytes(audit_parser)

    prepare_parser = subparsers.add_parser(
        "prepare", help="审计候选并复制到持久候选路径"
    )
    prepare_parser.add_argument(
        "--candidate",
        type=Path,
        action="append",
        required=True,
        help="候选文件路径；可重复提供",
    )
    prepare_parser.add_argument(
        "--destination", type=Path, required=True, help="持久候选目标路径"
    )
    _add_expected_bytes(prepare_parser)

    finalize_parser = subparsers.add_parser(
        "finalize", help="严格校验并原子晋升正式归档"
    )
    finalize_parser.add_argument("--candidate", type=Path, required=True)
    finalize_parser.add_argument("--archive", type=Path, required=True)
    _add_expected_bytes(finalize_parser)

    resume_parser = subparsers.add_parser(
        "resume", help="打印 curl 续传命令；只有 --execute 才访问网络"
    )
    resume_parser.add_argument("--candidate", type=Path, required=True)
    resume_parser.add_argument("--url", default=OFFICIAL_ARCHIVE_URL)
    resume_parser.add_argument("--curl", default="curl.exe", dest="curl_executable")
    resume_parser.add_argument(
        "--execute",
        action="store_true",
        help="显式执行 curl；默认仅打印 JSON 参数数组",
    )
    _add_expected_bytes(resume_parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            report = audit_candidates(
                args.candidate, expected_bytes=args.expected_bytes
            )
        elif args.command == "prepare":
            audit = audit_candidates(
                args.candidate, expected_bytes=args.expected_bytes
            )
            report = prepare_candidate(
                Path(audit["selected"]["path"]),
                args.destination,
                expected_bytes=args.expected_bytes,
            )
            report["audit"] = audit
        elif args.command == "finalize":
            report = finalize_candidate(
                args.candidate,
                args.archive,
                expected_bytes=args.expected_bytes,
            )
        else:
            report = resume_candidate(
                args.candidate,
                url=args.url,
                curl_executable=args.curl_executable,
                execute=args.execute,
                expected_bytes=args.expected_bytes,
            )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
