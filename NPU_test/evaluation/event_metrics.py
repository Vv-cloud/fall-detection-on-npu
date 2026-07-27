from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class EvaluationConfig:
    cooldown_s: float = 5.0
    tolerance_before_s: float = 0.0
    tolerance_after_s: float = 2.0


def sha256_file(path: Path) -> str:
    """流式计算输入文件哈希，避免事件报告与数据版本脱钩。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(path: Path) -> str:
    """优先记录工作目录相对路径，减少证据中的个人绝对路径。"""

    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _validate_config(config: EvaluationConfig) -> None:
    for name, value in (
        ("cooldown_s", config.cooldown_s),
        ("tolerance_before_s", config.tolerance_before_s),
        ("tolerance_after_s", config.tolerance_after_s),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} 必须是非负有限数")


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _alarm_time(event: dict[str, Any]) -> float:
    if "alarm_s" in event:
        value = float(event["alarm_s"])
    elif "trigger_time_s" in event:
        value = float(event["trigger_time_s"])
    else:
        raise ValueError("预测事件缺少 alarm_s 或 trigger_time_s")
    if not math.isfinite(value) or value < 0:
        raise ValueError("预测事件时间必须是非负有限数")
    return value


def _is_alarm(event: dict[str, Any]) -> bool:
    if bool(event.get("dismissed", False)):
        return False
    final_state = event.get("final_state")
    return final_state is None or str(final_state).upper() == "CONFIRMED"


def _merge_duplicate_predictions(
    events: Iterable[dict[str, Any]],
    cooldown_s: float,
) -> list[dict[str, Any]]:
    alarms = [dict(event) for event in events if _is_alarm(event)]
    alarms.sort(key=_alarm_time)
    merged: list[dict[str, Any]] = []
    last_by_track: dict[str, dict[str, Any]] = {}

    for index, event in enumerate(alarms):
        track_id = event.get("track_id")
        if track_id in {None, ""}:
            merged.append(event)
            continue
        track_key = str(track_id)
        previous = last_by_track.get(track_key)
        if (
            previous is not None
            and _alarm_time(event) - _alarm_time(previous) <= cooldown_s
        ):
            previous["confidence"] = max(
                float(previous.get("confidence", 0.0)),
                float(event.get("confidence", 0.0)),
            )
            previous.setdefault("merged_event_ids", []).append(
                event.get("event_id", f"prediction-{index}")
            )
            continue
        event.setdefault("merged_event_ids", [])
        merged.append(event)
        last_by_track[track_key] = event
    return merged


def _validate_ground_truth(video: dict[str, Any]) -> None:
    if not video.get("video_id"):
        raise ValueError("真实标注视频缺少 video_id")
    duration_s = float(video.get("duration_s", 0.0))
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError(f"视频 {video['video_id']} 的 duration_s 必须大于 0")
    for event in video.get("events", []):
        if "start_s" not in event:
            raise ValueError(f"视频 {video['video_id']} 的真实事件缺少 start_s")
        start_s = float(event["start_s"])
        end_s = float(event.get("end_s", start_s))
        if not math.isfinite(start_s) or not math.isfinite(end_s):
            raise ValueError(f"视频 {video['video_id']} 的事件时间必须是有限数")
        if start_s < 0 or end_s > duration_s:
            raise ValueError(
                f"视频 {video['video_id']} 的事件时间必须位于视频时长范围内"
            )
        if end_s < start_s:
            raise ValueError(
                f"视频 {video['video_id']} 的真实事件 end_s 不能早于 start_s"
            )


def _evaluate_videos(
    ground_truth_videos: list[dict[str, Any]],
    prediction_by_video: dict[str, dict[str, Any]],
    config: EvaluationConfig,
) -> dict[str, Any]:
    true_positive = 0
    false_positive = 0
    false_negative = 0
    total_duration_s = 0.0
    negative_duration_s = 0.0
    negative_video_count = 0
    false_alarms_on_negative_videos = 0
    detection_delays: list[float] = []
    matches: list[dict[str, Any]] = []
    unmatched_predictions: list[dict[str, Any]] = []
    unmatched_ground_truth: list[dict[str, Any]] = []

    for video in ground_truth_videos:
        _validate_ground_truth(video)
        video_id = str(video["video_id"])
        video_duration_s = float(video["duration_s"])
        total_duration_s += video_duration_s
        ground_truth_events = [dict(event) for event in video.get("events", [])]
        is_negative_video = not ground_truth_events
        if is_negative_video:
            negative_video_count += 1
            negative_duration_s += video_duration_s
        prediction_video = prediction_by_video.get(video_id, {"events": []})
        predictions = _merge_duplicate_predictions(
            prediction_video.get("events", []),
            config.cooldown_s,
        )
        matched_ground_truth: set[int] = set()

        for prediction_index, prediction in enumerate(predictions):
            alarm_s = _alarm_time(prediction)
            prediction_track = prediction.get("track_id")
            candidates: list[tuple[float, int]] = []
            for ground_truth_index, ground_truth in enumerate(ground_truth_events):
                if ground_truth_index in matched_ground_truth:
                    continue
                start_s = float(ground_truth["start_s"])
                end_s = float(ground_truth.get("end_s", start_s))
                if not (
                    start_s - config.tolerance_before_s
                    <= alarm_s
                    <= end_s + config.tolerance_after_s
                ):
                    continue
                ground_truth_track = ground_truth.get("track_id")
                if (
                    prediction_track not in {None, ""}
                    and ground_truth_track not in {None, ""}
                    and str(prediction_track) != str(ground_truth_track)
                ):
                    continue
                candidates.append((abs(alarm_s - start_s), ground_truth_index))

            if not candidates:
                false_positive += 1
                if is_negative_video:
                    false_alarms_on_negative_videos += 1
                unmatched_predictions.append(
                    {
                        "video_id": video_id,
                        "prediction_index": prediction_index,
                        "event_id": prediction.get("event_id"),
                        "alarm_s": alarm_s,
                        "track_id": prediction_track,
                    }
                )
                continue

            _, ground_truth_index = min(candidates)
            matched_ground_truth.add(ground_truth_index)
            ground_truth = ground_truth_events[ground_truth_index]
            delay_s = alarm_s - float(ground_truth["start_s"])
            detection_delays.append(delay_s)
            true_positive += 1
            matches.append(
                {
                    "video_id": video_id,
                    "ground_truth_event_id": ground_truth.get(
                        "event_id",
                        f"ground-truth-{ground_truth_index}",
                    ),
                    "prediction_event_id": prediction.get(
                        "event_id",
                        f"prediction-{prediction_index}",
                    ),
                    "track_id": prediction_track or ground_truth.get("track_id"),
                    "alarm_s": alarm_s,
                    "start_s": float(ground_truth["start_s"]),
                    "delay_s": round(delay_s, 6),
                }
            )

        for ground_truth_index, ground_truth in enumerate(ground_truth_events):
            if ground_truth_index in matched_ground_truth:
                continue
            false_negative += 1
            unmatched_ground_truth.append(
                {
                    "video_id": video_id,
                    "ground_truth_event_id": ground_truth.get(
                        "event_id",
                        f"ground-truth-{ground_truth_index}",
                    ),
                    "start_s": float(ground_truth["start_s"]),
                    "end_s": float(
                        ground_truth.get("end_s", ground_truth["start_s"])
                    ),
                    "track_id": ground_truth.get("track_id"),
                }
            )

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    duration_hours = total_duration_s / 3600.0
    negative_duration_hours = negative_duration_s / 3600.0
    false_alarms_per_hour = (
        false_alarms_on_negative_videos / negative_duration_hours
        if negative_duration_hours > 0
        else None
    )
    false_alarms_per_total_hour = (
        false_positive / duration_hours if duration_hours > 0 else None
    )

    return {
        "counts": {
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
            "ground_truth_events": true_positive + false_negative,
            "predicted_events": true_positive + false_positive,
            "negative_videos": negative_video_count,
            "false_alarms_on_negative_videos": false_alarms_on_negative_videos,
        },
        "metrics": {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "false_alarms_per_hour": (
                round(false_alarms_per_hour, 6)
                if false_alarms_per_hour is not None
                else None
            ),
            "false_alarms_per_total_hour": (
                round(false_alarms_per_total_hour, 6)
                if false_alarms_per_total_hour is not None
                else None
            ),
            "ttd_median_s": (
                round(float(_percentile(detection_delays, 50)), 6)
                if detection_delays
                else None
            ),
            "ttd_p95_s": (
                round(float(_percentile(detection_delays, 95)), 6)
                if detection_delays
                else None
            ),
            "total_duration_s": round(total_duration_s, 6),
            "negative_duration_s": round(negative_duration_s, 6),
        },
        "matches": matches,
        "unmatched_predictions": unmatched_predictions,
        "unmatched_ground_truth": unmatched_ground_truth,
    }


def evaluate_dataset(
    ground_truth: dict[str, Any],
    predictions: dict[str, Any],
    config: EvaluationConfig | None = None,
    *,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or EvaluationConfig()
    _validate_config(config)
    ground_truth_videos = list(ground_truth.get("videos", []))
    prediction_videos = list(predictions.get("videos", []))
    if not ground_truth_videos:
        raise ValueError("真实标注中没有 videos")

    prediction_by_video: dict[str, dict[str, Any]] = {}
    for video in prediction_videos:
        video_id = str(video.get("video_id", ""))
        if not video_id:
            raise ValueError("预测结果视频缺少 video_id")
        if video_id in prediction_by_video:
            raise ValueError(f"预测结果中存在重复 video_id：{video_id}")
        prediction_by_video[video_id] = video

    ground_truth_ids: set[str] = set()
    for video in ground_truth_videos:
        video_id = str(video.get("video_id", ""))
        if not video_id:
            raise ValueError("真实标注视频缺少 video_id")
        if video_id in ground_truth_ids:
            raise ValueError(f"真实标注中存在重复 video_id：{video_id}")
        ground_truth_ids.add(video_id)
    unknown_video_ids = sorted(set(prediction_by_video) - ground_truth_ids)
    if unknown_video_ids:
        raise ValueError(f"预测结果包含未知视频：{unknown_video_ids}")

    overall = _evaluate_videos(ground_truth_videos, prediction_by_video, config)
    domains = sorted(
        {
            str(video.get("domain", "unspecified"))
            for video in ground_truth_videos
        }
    )
    by_domain = {
        domain: _evaluate_videos(
            [
                video
                for video in ground_truth_videos
                if str(video.get("domain", "unspecified")) == domain
            ],
            prediction_by_video,
            config,
        )
        for domain in domains
    }
    report = {
        "schema_version": "fallguard-event-accuracy-v1",
        "evidence_scope": "视频跌倒事件级评测",
        "config": {
            "cooldown_s": config.cooldown_s,
            "tolerance_before_s": config.tolerance_before_s,
            "tolerance_after_s": config.tolerance_after_s,
        },
        "overall": overall,
        "by_domain": by_domain,
    }
    if evidence is not None:
        report["inputs"] = evidence
    return report


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到 JSON 文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="计算视频跌倒事件级评测指标")
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cooldown-s", type=float, default=5.0)
    parser.add_argument("--tolerance-before-s", type=float, default=0.0)
    parser.add_argument("--tolerance-after-s", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ground_truth_path = args.ground_truth.resolve()
    predictions_path = args.predictions.resolve()
    ground_truth = load_json(ground_truth_path)
    predictions = load_json(predictions_path)
    prediction_failures = predictions.get("failures")
    failures_count = (
        len(prediction_failures) if isinstance(prediction_failures, list) else None
    )
    config = EvaluationConfig(
        cooldown_s=args.cooldown_s,
        tolerance_before_s=args.tolerance_before_s,
        tolerance_after_s=args.tolerance_after_s,
    )
    result = evaluate_dataset(
        ground_truth,
        predictions,
        config,
        evidence={
            "ground_truth": {
                "path": portable_path(ground_truth_path),
                "sha256": sha256_file(ground_truth_path),
                "schema_version": ground_truth.get("schema_version"),
            },
            "predictions": {
                "path": portable_path(predictions_path),
                "sha256": sha256_file(predictions_path),
                "schema_version": predictions.get("schema_version"),
                "failures_count": failures_count,
            },
            "input_manifest": predictions.get("input_manifest"),
            "model": predictions.get("model"),
        },
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        output_path = args.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
        print(f"已生成事件级评测报告：{output_path}")
    else:
        print(text)


if __name__ == "__main__":
    main()
