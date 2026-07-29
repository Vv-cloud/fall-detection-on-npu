from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import tarfile
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import cv2
from huggingface_hub import hf_hub_download

from training.image_artifacts import JPEG_CONTAINER_SUFFIX, write_jpeg_verified
from training.omnifall_archive import (
    OFFICIAL_ARCHIVE_SHA256,
    OFFICIAL_ARCHIVE_SIZE_BYTES,
    OFFICIAL_METADATA_REVISION,
    OFFICIAL_METADATA_SHA256,
    audit_expected_video_paths,
    logical_video_path,
    normalize_expected_video_path,
    open_concatenated_tar,
    scan_omnifall_archive,
    validate_member_path,
)


REPO_ID = "simplexsigil2/omnifall"
DATASET_REVISION = OFFICIAL_METADATA_REVISION
CLASS_NAMES = ("standing", "bending", "sitting", "lying", "falling")
PREPARATION_REPORT_NAME = "preparation_report.json"
SPLIT_NAMES = ("train", "val", "test")
OFFICIAL_SPLIT_VIDEO_COUNTS = {"train": 9_600, "val": 1_200, "test": 1_200}
OFFICIAL_ACTION_VIDEO_COUNT = 1_200
# OF-Syn 官方标签在过滤小于 0.12 秒的片段后，bending 的可用量低于
# 默认抽样上限。例外必须声明精确可用量，防止元数据缺失被误判为正常稀缺。
DEFAULT_LOW_SUPPORT_EXCEPTIONS = {
    "bending": {"train": 239, "val": 26, "test": 27},
}

# OmniFall labels -> application review labels.
LABEL_MAP = {
    0: 0,   # walk
    1: 4,   # fall
    2: 4,   # fallen
    3: 2,   # sit_down
    4: 2,   # sitting
    5: 3,   # lie_down
    6: 3,   # lying
    7: 0,   # stand_up
    8: 0,   # standing
    9: 0,   # other
    10: 1,  # kneel_down
    11: 1,  # kneeling
    12: 1,  # squat_down
    13: 1,  # squatting
    14: 0,  # exercise/other upright activity
    15: 0,  # jump
}

REMOTE_FILES = (
    "labels/of-syn.csv",
    "splits/syn/random/train.csv",
    "splits/syn/random/val.csv",
    "splits/syn/random/test.csv",
)


@dataclass(frozen=True)
class Segment:
    split: str
    video_path: str
    source_label: int
    class_index: int
    start_s: float
    end_s: float

    @property
    def sample_time_s(self) -> float:
        duration = max(0.0, self.end_s - self.start_s)
        # Dynamic segments benefit from a slightly later sample, while static
        # segments are well represented at the midpoint.
        ratio = 0.60 if self.source_label in {1, 3, 5, 7, 10, 12, 15} else 0.50
        return self.start_s + duration * ratio


def download_file(root: Path, filename: str) -> Path:
    destination = root / filename
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=filename,
        revision=DATASET_REVISION,
        local_dir=root,
    )
    return Path(cached)


def download_metadata(root: Path) -> None:
    for filename in REMOTE_FILES:
        path = download_file(root, filename)
        print(f"metadata: {path}")


def download_archive(root: Path) -> Path:
    filename = "data_files/omnifall-synthetic_av1.tar"
    path = download_file(root, filename)
    print(f"archive: {path} ({path.stat().st_size / 1024**3:.2f} GiB)")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split_paths(path: Path) -> set[str]:
    """读取一个 split，并拒绝规范化后重复的视频路径。"""

    paths: set[str] = set()
    original_by_path: Dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_path = row.get("path", "").strip()
            if not raw_path:
                continue
            normalized = normalize_expected_video_path(raw_path)
            existing = original_by_path.get(normalized)
            if existing is not None:
                raise ValueError(
                    f"官方划分存在重复视频路径：{existing}、{raw_path}"
                )
            original_by_path[normalized] = raw_path
            paths.add(normalized)
    return paths


def validate_metadata_files(
    root: Path,
    expected_sha256: Dict[str, str] = OFFICIAL_METADATA_SHA256,
) -> list[dict[str, object]]:
    """在解析前核对固定 revision 的 metadata 内容哈希。"""

    evidence: list[dict[str, object]] = []
    for relative_path, expected_digest in expected_sha256.items():
        path = root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"缺少 OmniFall metadata：{path}")
        actual_digest = sha256_file(path)
        if actual_digest.casefold() != expected_digest.casefold():
            raise ValueError(
                "OmniFall metadata SHA-256 不一致："
                f"{relative_path} 实际 {actual_digest}，预期 {expected_digest}"
            )
        evidence.append(
            {
                "path": relative_path,
                "size_bytes": path.stat().st_size,
                "sha256": actual_digest,
                "expected_sha256": expected_digest,
                "official_sha256_verified": True,
            }
        )
    return evidence


def validate_official_split_contract(
    split_paths: Dict[str, set[str]],
) -> dict[str, object]:
    """核对固定官方 split 的数量和十大动作目录分布。"""

    split_counts = {split: len(paths) for split, paths in split_paths.items()}
    if split_counts != OFFICIAL_SPLIT_VIDEO_COUNTS:
        raise ValueError(
            "OmniFall 官方 split 数量不一致："
            f"实际 {split_counts}，预期 {OFFICIAL_SPLIT_VIDEO_COUNTS}"
        )
    all_paths = set().union(*split_paths.values())
    action_counts: Dict[str, int] = dict(
        sorted(
            (action, sum(path.startswith(f"{action}/") for path in all_paths))
            for action in {
                path.split("/", 1)[0] for path in all_paths
            }
        )
    )
    if (
        len(action_counts) != 10
        or any(count != OFFICIAL_ACTION_VIDEO_COUNT for count in action_counts.values())
    ):
        raise ValueError(
            "OmniFall 官方动作目录分布不一致："
            f"实际 {action_counts}，预期 10 个目录且各 "
            f"{OFFICIAL_ACTION_VIDEO_COUNT} 个视频"
        )
    return {
        "dataset_revision": DATASET_REVISION,
        "split_video_counts": split_counts,
        "total_video_count": len(all_paths),
        "action_video_counts": action_counts,
        "verified": True,
    }


def load_split_sets(root: Path) -> Dict[str, set[str]]:
    """读取并验证官方划分，拒绝同一视频跨集合泄漏。"""

    split_paths = {
        split: load_split_paths(root / f"splits/syn/random/{split}.csv")
        for split in ("train", "val", "test")
    }
    overlaps: List[str] = []
    split_names = tuple(split_paths)
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            shared = sorted(split_paths[left] & split_paths[right])
            if shared:
                preview = "、".join(shared[:3])
                suffix = "……" if len(shared) > 3 else ""
                overlaps.append(
                    f"{left}/{right} 重叠 {len(shared)} 个：{preview}{suffix}"
                )
    if overlaps:
        raise ValueError("OmniFall 数据划分存在视频泄漏：" + "；".join(overlaps))
    return split_paths


def load_segments(root: Path) -> Dict[str, List[Segment]]:
    split_paths = load_split_sets(root)
    path_to_split = {
        video_path: split for split, paths in split_paths.items() for video_path in paths
    }
    segments: Dict[str, List[Segment]] = {"train": [], "val": [], "test": []}
    with (root / "labels/of-syn.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            video_path = normalize_expected_video_path(row["path"])
            split = path_to_split.get(video_path)
            source_label = int(row["label"])
            class_index = LABEL_MAP.get(source_label)
            if split is None or class_index is None:
                continue
            start_s = float(row["start"])
            end_s = float(row["end"])
            if end_s - start_s < 0.12:
                continue
            segments[split].append(
                Segment(split, video_path, source_label, class_index, start_s, end_s)
            )
    return segments


def balanced_sample(
    segments: Sequence[Segment], max_per_class: int, rng: random.Random
) -> List[Segment]:
    grouped: Dict[int, List[Segment]] = defaultdict(list)
    for segment in segments:
        grouped[segment.class_index].append(segment)
    selected: List[Segment] = []
    for class_index in range(len(CLASS_NAMES)):
        candidates = sorted(
            grouped[class_index],
            key=lambda item: (
                item.video_path,
                item.start_s,
                item.end_s,
                item.source_label,
            ),
        )
        rng.shuffle(candidates)
        chosen = candidates[:max_per_class]
        selected.extend(chosen)
        print(
            f"  {CLASS_NAMES[class_index]:>8}: selected {len(chosen):4d} / {len(candidates):5d}"
        )
    rng.shuffle(selected)
    return selected


def parse_low_support_exceptions(
    values: Sequence[str] | None,
) -> Dict[str, Dict[str, int]]:
    """解析 CLASS=TRAIN,VAL,TEST 格式的稀缺类别声明。"""

    if values is None:
        return {
            class_name: dict(expected)
            for class_name, expected in DEFAULT_LOW_SUPPORT_EXCEPTIONS.items()
        }
    parsed: Dict[str, Dict[str, int]] = {}
    for value in values:
        class_name, separator, counts_text = value.partition("=")
        class_name = class_name.strip()
        if not separator or class_name not in CLASS_NAMES:
            raise ValueError(
                "稀缺类别例外格式无效，应为 "
                "CLASS=TRAIN,VAL,TEST，例如 bending=239,26,27"
            )
        if class_name in parsed:
            raise ValueError(f"稀缺类别例外重复声明：{class_name}")
        count_parts = [part.strip() for part in counts_text.split(",")]
        if len(count_parts) != len(SPLIT_NAMES):
            raise ValueError(
                f"{class_name} 的稀缺类别例外必须依次声明 train,val,test 三个数量"
            )
        try:
            counts = [int(part) for part in count_parts]
        except ValueError as exc:
            raise ValueError(f"{class_name} 的稀缺类别例外数量必须为整数") from exc
        if any(count <= 0 for count in counts):
            raise ValueError(f"{class_name} 的稀缺类别例外数量必须大于 0")
        parsed[class_name] = dict(zip(SPLIT_NAMES, counts))
    return parsed


def select_split_segments(
    split: str,
    segments: Sequence[Segment],
    target_max: int,
    rng: random.Random,
    low_support_exceptions: Dict[str, Dict[str, int]],
) -> tuple[List[Segment], Dict[str, Dict[str, object]]]:
    """抽样并生成逐类覆盖审计；未声明的样本短缺立即失败。"""

    if split not in SPLIT_NAMES:
        raise ValueError(f"不支持的数据划分：{split}")
    if target_max <= 0:
        raise ValueError(f"{split} 每类抽样上限必须大于 0")

    grouped: Dict[int, List[Segment]] = defaultdict(list)
    for segment in segments:
        grouped[segment.class_index].append(segment)

    selected: List[Segment] = []
    coverage: Dict[str, Dict[str, object]] = {}
    failures: List[str] = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        candidates = sorted(
            grouped[class_index],
            key=lambda item: (
                item.video_path,
                item.start_s,
                item.end_s,
                item.source_label,
            ),
        )
        available = len(candidates)
        expected = low_support_exceptions.get(class_name, {}).get(split)
        if available >= target_max:
            status = "PASS"
            chosen_count = target_max
        elif expected is None:
            status = "FAIL"
            chosen_count = available
            failures.append(
                f"{split}/{class_name}: 可用 {available}，目标 {target_max}，"
                "且未声明稀缺类别例外"
            )
        elif available != expected:
            status = "FAIL"
            chosen_count = available
            failures.append(
                f"{split}/{class_name}: 可用 {available}，"
                f"与稀缺类别例外声明 {expected} 不一致"
            )
        else:
            status = "LOW_SUPPORT"
            chosen_count = available

        rng.shuffle(candidates)
        chosen = candidates[:chosen_count]
        selected.extend(chosen)
        coverage[class_name] = {
            "available_segments": available,
            "selected_segments": len(chosen),
            "target_max": target_max,
            "coverage_status": status,
            "low_support_expected_available": expected,
        }
        print(
            f"  {class_name:>8}: selected {len(chosen):4d} / {available:5d} "
            f"[{status}]"
        )

    if failures:
        raise ValueError(
            "OF-Syn 类别覆盖审计失败："
            + "；".join(failures)
            + "。不得重复采样伪造独立样本；仅可通过 "
            "--low-support-exception 显式声明经核验的真实可用量。"
        )
    rng.shuffle(selected)
    return selected, coverage


def validate_archive(
    archive_path: Path,
    expected_size_bytes: int = OFFICIAL_ARCHIVE_SIZE_BYTES,
    expected_sha256: str | None = OFFICIAL_ARCHIVE_SHA256,
    expected_video_paths: Iterable[str] | None = None,
) -> Dict[str, object]:
    """在正式抽帧前校验归档大小、官方哈希、全段结构和视频全集。"""

    archive_path = archive_path.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"找不到 OmniFall 归档：{archive_path}")
    actual_size = archive_path.stat().st_size
    if expected_size_bytes > 0 and actual_size != expected_size_bytes:
        raise ValueError(
            "OmniFall 归档大小不完整："
            f"实际 {actual_size} 字节，预期 {expected_size_bytes} 字节"
        )
    actual_sha256 = sha256_file(archive_path)
    if expected_sha256 and actual_sha256.casefold() != expected_sha256.casefold():
        raise ValueError(
            "OmniFall 归档 SHA-256 与官方文件不一致："
            f"实际 {actual_sha256}，预期 {expected_sha256}"
        )

    scan = scan_omnifall_archive(archive_path)
    evidence: Dict[str, object] = {
        "path": archive_path.name,
        "size_bytes": actual_size,
        "sha256": actual_sha256,
        "official_size_verified": (
            actual_size == OFFICIAL_ARCHIVE_SIZE_BYTES
        ),
        "official_sha256_verified": (
            actual_sha256.casefold() == OFFICIAL_ARCHIVE_SHA256
        ),
        "formal_eligible": False,
        **scan.evidence(),
    }
    if expected_video_paths is not None:
        evidence["metadata_coverage"] = audit_expected_video_paths(
            scan, expected_video_paths
        )
    coverage = evidence.get("metadata_coverage")
    evidence["formal_eligible"] = (
        evidence["official_size_verified"] is True
        and evidence["official_sha256_verified"] is True
        and isinstance(coverage, dict)
        and coverage.get("complete") is True
        and scan.video_count == 12_000
    )
    return evidence


def find_archive_members(archive: tarfile.TarFile, video_paths: Iterable[str]) -> Dict[str, tarfile.TarInfo]:
    wanted: Dict[str, str] = {}
    for path in video_paths:
        logical_path = normalize_expected_video_path(path)
        existing = wanted.get(logical_path)
        if existing is not None and existing != path:
            raise ValueError(
                f"请求中存在重复逻辑视频路径：{existing}、{path}"
            )
        wanted[logical_path] = path

    matched: Dict[str, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        validate_member_path(member.name)
        if not member.isfile():
            continue
        logical_path = logical_video_path(member.name)
        if logical_path not in wanted:
            continue
        requested_path = wanted[logical_path]
        if requested_path in matched:
            raise ValueError(
                f"归档中存在重复逻辑视频路径：{logical_path}"
            )
        matched[requested_path] = member
    return matched


def archive_member_matches_file(
    archive: tarfile.TarFile,
    member: tarfile.TarInfo,
    path: Path,
) -> bool:
    """逐字节核对已有缓存，避免仅凭相同大小复用错误视频。"""

    if not path.is_file() or path.stat().st_size != member.size:
        return False
    source = archive.extractfile(member)
    if source is None:
        raise RuntimeError(f"无法读取归档成员：{member.name}")
    with source, path.open("rb") as cached:
        while True:
            source_chunk = source.read(4 * 1024 * 1024)
            cached_chunk = cached.read(4 * 1024 * 1024)
            if source_chunk != cached_chunk:
                return False
            if not source_chunk:
                return True


def extract_selected_videos(
    archive_path: Path, root: Path, video_paths: set[str]
) -> Dict[str, Path]:
    videos_root = root / "selected_videos"
    resolved: Dict[str, Path] = {}
    print(f"Scanning archive for {len(video_paths)} selected videos...")
    with open_concatenated_tar(archive_path) as archive:
        members = find_archive_members(archive, video_paths)
        print(f"Matched {len(members)} / {len(video_paths)} videos")
        unmatched = sorted(video_paths - set(members))
        if unmatched:
            preview = "、".join(unmatched[:5])
            suffix = "……" if len(unmatched) > 5 else ""
            raise RuntimeError(
                f"归档缺少 {len(unmatched)} 个入选视频：{preview}{suffix}"
            )
        videos_root.mkdir(parents=True, exist_ok=True)
        for index, (relative, member) in enumerate(members.items(), start=1):
            destination = videos_root / f"{relative}.mp4"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if archive_member_matches_file(
                archive, member, destination
            ):
                resolved[relative] = destination
                continue

            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"无法读取归档成员：{member.name}")
            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
            )
            temporary_path = Path(temporary_name)
            try:
                with source, os.fdopen(file_descriptor, "wb") as output:
                    shutil.copyfileobj(
                        source, output, length=4 * 1024 * 1024
                    )
                    output.flush()
                    os.fsync(output.fileno())
                if temporary_path.stat().st_size != member.size:
                    raise RuntimeError(
                        "归档成员提取长度不一致："
                        f"{member.name}，实际 {temporary_path.stat().st_size}，"
                        f"预期 {member.size}"
                    )
                os.replace(temporary_path, destination)
                resolved[relative] = destination
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()
            if index % 250 == 0 or index == len(members):
                print(f"  extracted {index}/{len(members)}")
    return resolved


def resize_for_storage(frame, max_side: int = 720):
    height, width = frame.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale >= 1.0:
        return frame
    return cv2.resize(
        frame,
        (max(2, int(width * scale)), max(2, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def extract_frames(
    root: Path,
    selected: Dict[str, List[Segment]],
    videos: Dict[str, Path],
    jpeg_quality: int,
    workers: int,
    allow_failures: bool = False,
) -> Dict[str, Dict[str, object]]:
    frames_root = root / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)
    summaries: Dict[str, Dict[str, object]] = {}
    for split, segments in selected.items():
        manifest_path = root / f"{split}_manifest.csv"
        grouped: Dict[str, List[Segment]] = defaultdict(list)
        for segment in segments:
            grouped[segment.video_path].append(segment)
        rows = []
        failures = 0

        def process_video(video_path: str, video_segments: List[Segment]):
            video_rows = []
            video_failures = 0
            source_path = videos.get(video_path)
            if source_path is None:
                return video_rows, len(video_segments)
            capture = cv2.VideoCapture(str(source_path))
            if not capture.isOpened():
                return video_rows, len(video_segments)
            try:
                for segment_index, segment in enumerate(video_segments):
                    filename = (
                        f"{split}/{CLASS_NAMES[segment.class_index]}/"
                        f"{video_path.replace('/', '__')}__{segment.source_label}_"
                        f"{int(segment.start_s * 1000):07d}_{segment_index}"
                        f"{JPEG_CONTAINER_SUFFIX}"
                    )
                    destination = frames_root / filename
                    capture.set(
                        cv2.CAP_PROP_POS_MSEC,
                        segment.sample_time_s * 1000.0,
                    )
                    ok, frame = capture.read()
                    if not ok:
                        video_failures += 1
                        continue
                    frame = resize_for_storage(frame)
                    try:
                        image_sha256 = write_jpeg_verified(
                            destination,
                            frame,
                            jpeg_quality,
                        )
                    except (OSError, RuntimeError):
                        video_failures += 1
                        continue
                    video_rows.append(
                        {
                            "image": filename,
                            "image_sha256": image_sha256,
                            "class_index": segment.class_index,
                            "class_name": CLASS_NAMES[segment.class_index],
                            "source_label": segment.source_label,
                            "video_path": segment.video_path,
                            "timestamp_s": f"{segment.sample_time_s:.4f}",
                        }
                    )
            finally:
                capture.release()
            return video_rows, video_failures

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(process_video, video_path, video_segments)
                for video_path, video_segments in grouped.items()
            ]
            for video_index, future in enumerate(as_completed(futures), start=1):
                video_rows, video_failures = future.result()
                rows.extend(video_rows)
                failures += video_failures
                if video_index % 250 == 0 or video_index == len(futures):
                    print(f"  {split}: videos {video_index}/{len(futures)}, frames {len(rows)}")

        rows.sort(
            key=lambda row: (
                row["image"],
                row["video_path"],
                row["timestamp_s"],
                row["source_label"],
            )
        )
        if failures and not allow_failures:
            raise RuntimeError(
                f"{split} 抽帧失败 {failures} 个样本；"
                "严格模式拒绝写入可能不完整的正式清单"
            )
        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "image",
                    "image_sha256",
                    "class_index",
                    "class_name",
                    "source_label",
                    "video_path",
                    "timestamp_s",
                ),
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"{split}: wrote {len(rows)} samples, failures={failures}, manifest={manifest_path}")
        summaries[split] = {
            "manifest": manifest_path.name,
            "manifest_sha256": sha256_file(manifest_path),
            "selected_segments": len(segments),
            "written_samples": len(rows),
            "failures": failures,
            "unique_videos": len(grouped),
            "classes": {
                class_name: {
                    "written_samples": sum(
                        row["class_name"] == class_name for row in rows
                    ),
                    "unique_videos": len(
                        {
                            row["video_path"]
                            for row in rows
                            if row["class_name"] == class_name
                        }
                    ),
                }
                for class_name in CLASS_NAMES
            },
        }
    return summaries


def build_preparation_report(
    root: Path,
    archive_evidence: Dict[str, object],
    selected: Dict[str, List[Segment]],
    frame_summaries: Dict[str, Dict[str, object]],
    coverage: Dict[str, Dict[str, Dict[str, object]]],
    *,
    seed: int,
    limits: Dict[str, int],
    low_support_exceptions: Dict[str, Dict[str, int]],
    jpeg_quality: int,
) -> Dict[str, object]:
    """生成不含时间戳的规范化报告，使同输入可以得到同一证据内容。"""

    metadata = []
    for relative_path in REMOTE_FILES:
        path = root / relative_path
        digest = sha256_file(path)
        expected_digest = OFFICIAL_METADATA_SHA256[relative_path]
        metadata.append(
            {
                "path": relative_path,
                "size_bytes": path.stat().st_size,
                "sha256": digest,
                "expected_sha256": expected_digest,
                "official_sha256_verified": digest == expected_digest,
            }
        )
    splits: Dict[str, Dict[str, object]] = {}
    for split in SPLIT_NAMES:
        segments = selected[split]
        by_class = {
            CLASS_NAMES[class_index]: sum(
                segment.class_index == class_index for segment in segments
            )
            for class_index in range(len(CLASS_NAMES))
        }
        written_classes = frame_summaries[split]["classes"]
        class_coverage = {
            class_name: {
                **coverage[split][class_name],
                **written_classes[class_name],
            }
            for class_name in CLASS_NAMES
        }
        splits[split] = {
            **frame_summaries[split],
            "selected_by_class": by_class,
            "class_coverage": class_coverage,
        }
    metadata_formal = all(
        item["official_sha256_verified"] is True for item in metadata
    )
    splits_formal = all(
        summary.get("failures") == 0
        and summary.get("selected_segments")
        == summary.get("written_samples")
        and set(summary.get("class_coverage", {})) == set(CLASS_NAMES)
        and all(
            isinstance(class_summary, dict)
            and class_summary.get("selected_segments")
            == class_summary.get("written_samples")
            for class_summary in summary.get("class_coverage", {}).values()
        )
        for summary in splits.values()
    )
    metadata_contract = archive_evidence.get("metadata_contract")
    formal_eligible = (
        archive_evidence.get("formal_eligible") is True
        and isinstance(metadata_contract, dict)
        and metadata_contract.get("verified") is True
        and metadata_formal
        and splits_formal
    )
    return {
        "schema_version": "phasefall-omnifall-preparation-v1",
        "dataset": {
            "repository": REPO_ID,
            "revision": DATASET_REVISION,
            "variant": "OF-Syn",
            "formal_eligible": formal_eligible,
            "archive": archive_evidence,
            "metadata": metadata,
        },
        "configuration": {
            "seed": seed,
            "per_class_limits": limits,
            "low_support_exceptions": low_support_exceptions,
            "jpeg_quality": jpeg_quality,
            "class_names": list(CLASS_NAMES),
            "label_map": {str(key): value for key, value in LABEL_MAP.items()},
        },
        "splits": splits,
    }


def write_preparation_report(root: Path, report: Dict[str, object]) -> Path:
    output_path = root / PREPARATION_REPORT_NAME
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="准备可复现的 OmniFall 平衡帧数据集")
    parser.add_argument("--root", type=Path, default=Path("data/omnifall"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--download-archive", action="store_true")
    parser.add_argument("--train-per-class", type=int, default=800)
    parser.add_argument("--val-per-class", type=int, default=160)
    parser.add_argument("--test-per-class", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--low-support-exception",
        action="append",
        metavar="类别=训练数,验证数,测试数",
        help=(
            "显式声明稀缺类别在 train,val,test 的真实可用片段数；可重复指定。"
            "未指定时使用官方 OF-Syn 默认 bending=239,26,27；"
            "一旦显式指定，将完全替代默认例外"
        ),
    )
    parser.add_argument(
        "--expected-archive-bytes",
        type=int,
        default=OFFICIAL_ARCHIVE_SIZE_BYTES,
        help="官方归档预期字节数；传 0 仅用于明确接受重新打包的归档",
    )
    parser.add_argument(
        "--expected-archive-sha256",
        default=OFFICIAL_ARCHIVE_SHA256,
        help=(
            "官方归档 SHA-256；传空字符串仅用于明确接受重新打包的非官方实验"
        ),
    )
    parser.add_argument(
        "--allow-frame-failures",
        action="store_true",
        help="允许写入有抽帧失败的非正式清单；正式复测不得启用",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    download_metadata(root)
    validate_metadata_files(root)
    archive = args.archive.resolve() if args.archive else root / "data_files/omnifall-synthetic_av1.tar"
    if args.download_archive:
        archive = download_archive(root)
    if not archive.is_file():
        raise FileNotFoundError(
            f"OmniFall archive not found: {archive}. Run with --download-archive."
        )
    split_sets = load_split_sets(root)
    split_contract = validate_official_split_contract(split_sets)
    all_segments = load_segments(root)
    expected_video_paths = set().union(*split_sets.values())
    archive_evidence = validate_archive(
        archive,
        expected_size_bytes=args.expected_archive_bytes,
        expected_sha256=args.expected_archive_sha256 or None,
        expected_video_paths=expected_video_paths,
    )
    archive_evidence["metadata_contract"] = split_contract
    archive_evidence["formal_eligible"] = (
        archive_evidence.get("formal_eligible") is True
        and split_contract["verified"] is True
    )
    print(
        "archive verified: "
        f"{archive_evidence['size_bytes']} bytes, "
        f"{archive_evidence['video_count']} videos, "
        f"{archive_evidence['tar_stream_count']} tar streams, "
        f"sha256={archive_evidence['sha256']}"
    )

    rng = random.Random(args.seed)
    limits = {
        "train": args.train_per_class,
        "val": args.val_per_class,
        "test": args.test_per_class,
    }
    low_support_exceptions = parse_low_support_exceptions(
        args.low_support_exception
    )
    selected: Dict[str, List[Segment]] = {}
    coverage: Dict[str, Dict[str, Dict[str, object]]] = {}
    for split in SPLIT_NAMES:
        print(f"Selecting {split} segments")
        selected[split], coverage[split] = select_split_segments(
            split,
            all_segments[split],
            limits[split],
            rng,
            low_support_exceptions,
        )

    video_paths = {segment.video_path for segments in selected.values() for segment in segments}
    videos = extract_selected_videos(archive, root, video_paths)
    frame_summaries = extract_frames(
        root,
        selected,
        videos,
        args.jpeg_quality,
        max(1, args.workers),
        allow_failures=args.allow_frame_failures,
    )
    report = build_preparation_report(
        root,
        archive_evidence,
        selected,
        frame_summaries,
        coverage,
        seed=args.seed,
        limits=limits,
        low_support_exceptions=low_support_exceptions,
        jpeg_quality=args.jpeg_quality,
    )
    report_path = write_preparation_report(root, report)
    print(f"preparation report: {report_path}")


if __name__ == "__main__":
    main()
