from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

from training.image_artifacts import JPEG_CONTAINER_SUFFIX, write_jpeg_verified
from training.prepare_omnifall import LABEL_MAP, Segment, normalize_expected_video_path


DERIVATION_REPORT_NAME = "training_derivation_report.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def supplemental_ratios(original_ratio: float, total_frames: int) -> tuple[float, ...]:
    """Choose spread-out segment positions while retaining the existing frame."""

    if total_frames < 1:
        raise ValueError("total_frames must be at least one")
    if not 0.0 <= original_ratio <= 1.0:
        raise ValueError("original_ratio must be in [0, 1]")
    if total_frames == 1:
        return ()
    grid = [
        0.15 + index * 0.70 / max(total_frames - 1, 1)
        for index in range(total_frames)
    ]
    remove_index = min(
        range(len(grid)), key=lambda index: abs(grid[index] - original_ratio)
    )
    return tuple(round(value, 6) for index, value in enumerate(grid) if index != remove_index)


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_bending_segments(labels_path: Path) -> dict[tuple[str, int], list[Segment]]:
    grouped: dict[tuple[str, int], list[Segment]] = defaultdict(list)
    with labels_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            source_label = int(row["label"])
            if LABEL_MAP.get(source_label) != 1:
                continue
            video_path = normalize_expected_video_path(row["path"])
            start_s = float(row["start"])
            end_s = float(row["end"])
            if end_s - start_s < 0.12:
                continue
            grouped[(video_path, source_label)].append(
                Segment("train", video_path, source_label, 1, start_s, end_s)
            )
    for values in grouped.values():
        values.sort(key=lambda item: (item.start_s, item.end_s))
    return grouped


def locate_segment(
    row: dict[str, str],
    segments: dict[tuple[str, int], list[Segment]],
) -> Segment:
    video_path = normalize_expected_video_path(row["video_path"])
    source_label = int(row["source_label"])
    timestamp_s = float(row["timestamp_s"])
    candidates = [
        segment
        for segment in segments.get((video_path, source_label), ())
        if segment.start_s - 1e-4 <= timestamp_s <= segment.end_s + 1e-4
    ]
    if not candidates:
        raise ValueError(
            "Cannot locate source bending segment for "
            f"{video_path} label={source_label} timestamp={timestamp_s:.4f}"
        )
    return min(candidates, key=lambda item: abs(item.sample_time_s - timestamp_s))


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def verify_video_split_isolation(rows_by_split: dict[str, list[dict[str, str]]]) -> None:
    paths = {
        split: {normalize_expected_video_path(row["video_path"]) for row in rows}
        for split, rows in rows_by_split.items()
    }
    split_names = tuple(paths)
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            overlap = paths[left] & paths[right]
            if overlap:
                raise ValueError(
                    f"Video leakage between {left} and {right}: {sorted(overlap)[:3]}"
                )


def derive_dataset(
    source_root: Path,
    output_root: Path,
    *,
    bending_frames_per_segment: int,
    jpeg_quality: int,
    workers: int,
) -> dict[str, object]:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    if source_root == output_root or source_root in output_root.parents:
        raise ValueError("output_root must not be the source dataset or one of its children")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_root}")
    if bending_frames_per_segment < 1:
        raise ValueError("bending_frames_per_segment must be at least one")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be in [1, 100]")
    if workers < 1:
        raise ValueError("workers must be at least one")

    manifest_paths = {
        split: source_root / f"{split}_manifest.csv"
        for split in ("train", "val", "test")
    }
    rows_by_split = {split: load_manifest(path) for split, path in manifest_paths.items()}
    verify_video_split_isolation(rows_by_split)
    train_rows = rows_by_split["train"]
    bending_rows = [row for row in train_rows if int(row["class_index"]) == 1]
    segments = load_bending_segments(source_root / "labels/of-syn.csv")
    located = [(row, locate_segment(row, segments)) for row in bending_rows]

    output_root.mkdir(parents=True, exist_ok=True)
    for rows in rows_by_split.values():
        for row in rows:
            link_or_copy(
                source_root / "frames" / row["image"],
                output_root / "frames" / row["image"],
            )

    grouped: dict[str, list[tuple[dict[str, str], Segment]]] = defaultdict(list)
    for row, segment in located:
        grouped[segment.video_path].append((row, segment))

    def process_video(
        video_path: str,
        items: list[tuple[dict[str, str], Segment]],
    ) -> list[dict[str, str]]:
        video_rows: list[dict[str, str]] = []
        source_video = source_root / "selected_videos" / f"{video_path}.mp4"
        capture = cv2.VideoCapture(str(source_video))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open selected training video: {source_video}")
        try:
            for row, segment in items:
                duration_s = segment.end_s - segment.start_s
                original_ratio = (
                    (float(row["timestamp_s"]) - segment.start_s) / duration_s
                )
                ratios = supplemental_ratios(original_ratio, bending_frames_per_segment)
                stem = Path(row["image"]).name.removesuffix(JPEG_CONTAINER_SUFFIX)
                for ratio_index, ratio in enumerate(ratios):
                    timestamp_s = segment.start_s + duration_s * ratio
                    capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_s * 1000.0)
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise RuntimeError(
                            f"Cannot decode {video_path} at {timestamp_s:.4f}s"
                        )
                    filename = (
                        f"train/bending_temporal/{stem}__t{ratio_index}"
                        f"{JPEG_CONTAINER_SUFFIX}"
                    )
                    image_sha256 = write_jpeg_verified(
                        output_root / "frames" / filename,
                        frame,
                        jpeg_quality,
                    )
                    video_rows.append(
                        {
                            "image": filename,
                            "image_sha256": image_sha256,
                            "class_index": row["class_index"],
                            "class_name": row["class_name"],
                            "source_label": row["source_label"],
                            "video_path": row["video_path"],
                            "timestamp_s": f"{timestamp_s:.4f}",
                            "temporal_augmented": "true",
                            "temporal_ratio": f"{ratio:.6f}",
                        }
                    )
        finally:
            capture.release()
        return video_rows

    supplemental_rows: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(process_video, video_path, items)
            for video_path, items in sorted(grouped.items())
        ]
        for video_index, future in enumerate(as_completed(futures), start=1):
            supplemental_rows.extend(future.result())
            if video_index % 50 == 0 or video_index == len(futures):
                print(
                    f"bending videos {video_index}/{len(futures)}, "
                    f"supplemental frames {len(supplemental_rows)}",
                    flush=True,
                )

    train_fieldnames = list(train_rows[0]) + ["temporal_augmented", "temporal_ratio"]
    derived_train_rows = [
        {**row, "temporal_augmented": "false", "temporal_ratio": ""}
        for row in train_rows
    ] + supplemental_rows
    derived_train_rows.sort(key=lambda row: row["image"])
    train_manifest = output_root / "train_manifest.csv"
    with train_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=train_fieldnames)
        writer.writeheader()
        writer.writerows(derived_train_rows)

    for split in ("val", "test"):
        shutil.copy2(manifest_paths[split], output_root / manifest_paths[split].name)
    report: dict[str, object] = {
        "schema_version": "fallguard-training-derivation-v1",
        "source_root": str(source_root),
        "source_preparation_report_sha256": sha256_file(
            source_root / "preparation_report.json"
        ),
        "configuration": {
            "bending_frames_per_segment": bending_frames_per_segment,
            "jpeg_quality": jpeg_quality,
            "workers": workers,
            "validation_and_test_unchanged": True,
        },
        "training": {
            "source_samples": len(train_rows),
            "source_bending_segments": len(bending_rows),
            "supplemental_bending_frames": len(supplemental_rows),
            "derived_samples": len(derived_train_rows),
            "derived_bending_samples": len(bending_rows) + len(supplemental_rows),
            "manifest": train_manifest.name,
            "manifest_sha256": sha256_file(train_manifest),
        },
        "held_out_manifests": {
            split: {
                "source_sha256": sha256_file(manifest_paths[split]),
                "derived_sha256": sha256_file(output_root / manifest_paths[split].name),
                "byte_identical": (
                    (output_root / manifest_paths[split].name).read_bytes()
                    == manifest_paths[split].read_bytes()
                ),
            }
            for split in ("val", "test")
        },
        "video_split_isolation_verified": True,
    }
    report_path = output_root / DERIVATION_REPORT_NAME
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Derive a train-only temporal expansion for OmniFall bending segments"
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bending-frames-per-segment", type=int, default=4)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--workers", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = derive_dataset(
        args.source_root,
        args.output_root,
        bending_frames_per_segment=args.bending_frames_per_segment,
        jpeg_quality=args.jpeg_quality,
        workers=args.workers,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
