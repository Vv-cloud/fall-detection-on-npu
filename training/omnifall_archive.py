"""OmniFall 串接 TAR 的统一扫描与成员路径契约。"""

from __future__ import annotations

import hashlib
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterable


TAR_BLOCK_BYTES = 512
END_MARKER_BYTES = TAR_BLOCK_BYTES * 2
OFFICIAL_VIDEO_SUFFIX = ".mp4"
ARCHIVE_PREFIXES = ("videos/", "omnifall-synthetic/")
OFFICIAL_ARCHIVE_SIZE_BYTES = 9_716_480_000
OFFICIAL_ARCHIVE_SHA256 = (
    "c1f7b3beeedf2ffbdb3a3c131da512ceef0d788a93aac93c656b3978a945f13a"
)
OFFICIAL_METADATA_REVISION = "68e5cee56a4bad38cca4aea791cac248f96e79a0"
OFFICIAL_METADATA_SHA256 = {
    "labels/of-syn.csv": (
        "c2b92c08a388fcd54e19fbe6236c38fc976c5c25701c44f178d9f30ca985ed7a"
    ),
    "splits/syn/random/train.csv": (
        "d7c53856c81c6c86524b280fd6cdf1f6f4c6b8a58e37ca0f8ea1abce36e3567b"
    ),
    "splits/syn/random/val.csv": (
        "ed194f857f6dd2481657ee516ae6bb8a09531f9dee0a5b9272144285897dbe5f"
    ),
    "splits/syn/random/test.csv": (
        "3b7a96450d613ffdb1ea7e3a7ab4c98e72ad7372a09d5af9709ec2f571638703"
    ),
}


@dataclass(frozen=True)
class OmniFallArchiveScan:
    """完整串接归档扫描结果。"""

    member_count: int
    file_count: int
    video_count: int
    payload_bytes: int
    first_member: str
    last_member: str
    tar_stream_count: int
    tar_stream_start_offsets: tuple[int, ...]
    video_members: dict[str, str]
    action_video_counts: dict[str, int]

    @property
    def logical_video_paths_sha256(self) -> str:
        digest = hashlib.sha256()
        for path in sorted(self.video_members):
            digest.update(path.encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    def evidence(self) -> dict[str, object]:
        """返回可直接写入 JSON 的结构证据，不嵌入上万条路径。"""

        return {
            "member_count": self.member_count,
            "file_count": self.file_count,
            "video_count": self.video_count,
            "payload_bytes": self.payload_bytes,
            "first_member": self.first_member,
            "last_member": self.last_member,
            "tar_stream_count": self.tar_stream_count,
            "tar_stream_start_offsets": list(self.tar_stream_start_offsets),
            "logical_video_paths_sha256": self.logical_video_paths_sha256,
            "action_video_counts": self.action_video_counts,
            "safe_member_paths": True,
            "duplicate_member_paths": 0,
            "duplicate_logical_video_paths": 0,
        }


def open_concatenated_tar(
    path: Path | str,
) -> tarfile.TarFile:
    """打开未压缩 TAR，并跨越各逻辑段的结束零块继续读取。"""

    return tarfile.open(
        Path(path).expanduser().resolve(),
        mode="r:",
        ignore_zeros=True,
    )


def validate_member_path(member_name: str) -> str:
    """验证 TAR 成员路径并返回统一使用正斜杠的原始相对路径。"""

    normalized = member_name.replace("\\", "/")
    pure_path = PurePosixPath(normalized)
    first_part = pure_path.parts[0] if pure_path.parts else ""
    if (
        not normalized
        or pure_path.is_absolute()
        or ".." in pure_path.parts
        or ":" in first_part
        or "\x00" in normalized
    ):
        raise ValueError(f"tar 包含不安全成员路径：{member_name}")
    return normalized


def logical_video_path(member_name: str) -> str | None:
    """把安全的 MP4 成员名转换为与官方 metadata 一致的逻辑路径。"""

    normalized = validate_member_path(member_name)
    parts = tuple(part for part in PurePosixPath(normalized).parts if part != ".")
    relative = "/".join(parts).casefold()
    if not relative.endswith(OFFICIAL_VIDEO_SUFFIX):
        return None
    stem = relative[: -len(OFFICIAL_VIDEO_SUFFIX)]
    for prefix in ARCHIVE_PREFIXES:
        if stem.startswith(prefix):
            return stem[len(prefix) :]
    return stem


def normalize_expected_video_path(path: str) -> str:
    """规范化 metadata 中不带扩展名的视频路径，并拒绝目录逃逸。"""

    normalized = path.replace("\\", "/").strip()
    pure_path = PurePosixPath(normalized)
    first_part = pure_path.parts[0] if pure_path.parts else ""
    if (
        not normalized
        or pure_path.is_absolute()
        or ".." in pure_path.parts
        or ":" in first_part
        or "\x00" in normalized
    ):
        raise ValueError(f"视频逻辑路径不安全：{path}")
    parts = tuple(part for part in pure_path.parts if part != ".")
    logical = "/".join(parts).casefold()
    if logical.endswith(OFFICIAL_VIDEO_SUFFIX):
        logical = logical[: -len(OFFICIAL_VIDEO_SUFFIX)]
    if not logical:
        raise ValueError(f"视频逻辑路径为空：{path}")
    return logical


def _all_zero(handle: BinaryIO, start: int, length: int) -> bool:
    handle.seek(start)
    remaining = length
    while remaining:
        chunk = handle.read(min(1024 * 1024, remaining))
        if not chunk or any(chunk):
            return False
        remaining -= len(chunk)
    return True


def _validate_physical_layout(
    archive_path: Path,
    members: list[tarfile.TarInfo],
) -> tuple[int, tuple[int, ...]]:
    """验证成员间只存在标准结束零块，并返回各 TAR 段起始偏移。"""

    archive_size = archive_path.stat().st_size
    if archive_size % TAR_BLOCK_BYTES:
        raise ValueError(
            f"tar 物理长度不是 {TAR_BLOCK_BYTES} 字节块的整数倍：{archive_size}"
        )
    if members[0].offset != 0:
        raise ValueError(
            f"tar 首个成员不在偏移 0：{members[0].offset}"
        )

    stream_starts = [members[0].offset]
    with archive_path.open("rb") as handle:
        previous_end = members[0].offset
        for member in members:
            if member.offset < previous_end:
                raise ValueError(f"tar 成员物理范围重叠：{member.name}")
            gap = member.offset - previous_end
            if gap:
                if (
                    gap < END_MARKER_BYTES
                    or gap % TAR_BLOCK_BYTES
                    or not _all_zero(handle, previous_end, gap)
                ):
                    raise ValueError(
                        f"tar 段间存在无效数据：偏移 {previous_end}，长度 {gap}"
                    )
                stream_starts.append(member.offset)
            padded_payload = (
                (member.size + TAR_BLOCK_BYTES - 1)
                // TAR_BLOCK_BYTES
                * TAR_BLOCK_BYTES
            )
            previous_end = member.offset_data + padded_payload
            if previous_end > archive_size:
                raise ValueError(
                    f"tar 成员越过归档末尾：{member.name}"
                )

        trailing = archive_size - previous_end
        if (
            trailing < END_MARKER_BYTES
            or trailing % TAR_BLOCK_BYTES
            or not _all_zero(handle, previous_end, trailing)
        ):
            raise ValueError(
                f"tar 末尾缺少完整结束零块：偏移 {previous_end}，长度 {trailing}"
            )
    return len(stream_starts), tuple(stream_starts)


def scan_omnifall_archive(path: Path | str) -> OmniFallArchiveScan:
    """严格扫描串接 TAR 的全部成员、物理边界和逻辑视频索引。"""

    archive_path = Path(path).expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"找不到 OmniFall 归档：{archive_path}")
    try:
        with open_concatenated_tar(archive_path) as archive:
            members = archive.getmembers()
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ValueError(
            f"归档不是可完整读取的串接 TAR：{archive_path}"
        ) from exc

    if not members:
        raise ValueError(f"tar 归档为空：{archive_path}")

    member_paths: set[str] = set()
    video_members: dict[str, str] = {}
    file_count = 0
    payload_bytes = 0
    for member in members:
        normalized_member = validate_member_path(member.name)
        if not member.isfile():
            continue
        file_count += 1
        payload_bytes += member.size
        physical_key = normalized_member.casefold()
        if physical_key in member_paths:
            raise ValueError(f"tar 包含重复成员路径：{member.name}")
        member_paths.add(physical_key)
        logical_path = logical_video_path(member.name)
        if logical_path is None:
            continue
        existing = video_members.get(logical_path)
        if existing is not None:
            raise ValueError(
                "tar 包含重复逻辑视频路径："
                f"{logical_path}（{existing}、{member.name}）"
            )
        video_members[logical_path] = member.name

    if file_count == 0:
        raise ValueError(f"tar 归档不含普通文件：{archive_path}")
    if not video_members:
        raise ValueError(f"tar 结构中未发现 MP4 视频：{archive_path}")

    stream_count, stream_starts = _validate_physical_layout(
        archive_path, members
    )
    action_counts = Counter(
        path.split("/", 1)[0] for path in video_members
    )
    return OmniFallArchiveScan(
        member_count=len(members),
        file_count=file_count,
        video_count=len(video_members),
        payload_bytes=payload_bytes,
        first_member=members[0].name,
        last_member=members[-1].name,
        tar_stream_count=stream_count,
        tar_stream_start_offsets=stream_starts,
        video_members=video_members,
        action_video_counts=dict(sorted(action_counts.items())),
    )


def audit_expected_video_paths(
    scan: OmniFallArchiveScan,
    expected_paths: Iterable[str],
) -> dict[str, object]:
    """核对归档逻辑视频与官方 metadata/split 路径全集。"""

    normalized_expected: set[str] = set()
    original_by_path: dict[str, str] = {}
    for path in expected_paths:
        normalized = normalize_expected_video_path(path)
        existing = original_by_path.get(normalized)
        if existing is not None:
            raise ValueError(
                f"官方视频路径规范化后重复：{existing}、{path}"
            )
        original_by_path[normalized] = path
        normalized_expected.add(normalized)

    actual = set(scan.video_members)
    missing = sorted(normalized_expected - actual)
    unexpected = sorted(actual - normalized_expected)
    expected_digest = hashlib.sha256()
    for path in sorted(normalized_expected):
        expected_digest.update(path.encode("utf-8"))
        expected_digest.update(b"\n")
    expected_paths_sha256 = expected_digest.hexdigest()
    evidence = {
        "expected_video_count": len(normalized_expected),
        "matched_video_count": len(normalized_expected & actual),
        "missing_video_count": len(missing),
        "unexpected_video_count": len(unexpected),
        "expected_video_paths_sha256": expected_paths_sha256,
        "archive_video_paths_sha256": scan.logical_video_paths_sha256,
        "path_set_sha256_match": (
            expected_paths_sha256 == scan.logical_video_paths_sha256
        ),
        "missing_examples": missing[:10],
        "unexpected_examples": unexpected[:10],
        "complete": not missing and not unexpected,
    }
    if missing or unexpected:
        raise ValueError(
            "OmniFall 归档与官方视频路径全集不一致："
            f"缺少 {len(missing)} 个，多出 {len(unexpected)} 个；"
            f"缺少示例 {missing[:3]}，多出示例 {unexpected[:3]}"
        )
    return evidence
