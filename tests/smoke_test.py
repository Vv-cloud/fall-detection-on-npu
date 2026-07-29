from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fallguard.processor import VideoProcessor


def make_video(path: Path) -> None:
    fps, width, height, seconds = 25, 640, 360, 18
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("无法创建冒烟测试视频")
    for index in range(fps * seconds):
        timestamp = index / fps
        frame = np.full((height, width, 3), (24, 28, 32), dtype=np.uint8)
        cv2.line(frame, (0, 315), (width, 315), (80, 80, 80), 2)
        if timestamp >= 2.0:
            if timestamp < 6.0:
                x = 260 + int(10 * np.sin(timestamp * 2.0))
                cv2.rectangle(frame, (x, 90), (x + 70, 310), (235, 235, 235), -1)
            elif timestamp < 7.0:
                progress = timestamp - 6.0
                x = int(260 - 80 * progress)
                y = int(90 + 150 * progress)
                box_width = int(70 + 180 * progress)
                box_height = int(220 - 150 * progress)
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + box_width, y + box_height),
                    (235, 235, 235),
                    -1,
                )
            else:
                x = 180 + int(3 * np.sin(timestamp * 5.0))
                cv2.rectangle(frame, (x, 240), (x + 250, 310), (235, 235, 235), -1)
        writer.write(frame)
    writer.release()


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="fallguard-test-") as temporary:
        root = Path(temporary)
        input_path = root / "input.mp4"
        make_video(input_path)
        updates = []

        def progress(percent: float, stage: str, message: str, state: str) -> bool:
            updates.append((percent, stage, state))
            return True

        result = VideoProcessor(pose_backend="motion").analyze(input_path, root, progress)
        assert (root / result.output_filename).is_file()
        assert result.summary["frames_processed"] == 450
        assert result.summary["confirmed_falls"] >= 1
        assert result.events[0]["final_state"] == "CONFIRMED"
        details = root / result.events[0]["json_filename"]
        assert json.loads(details.read_text(encoding="utf-8"))["frame_count"] <= 21
        assert updates[-1][0] == 98.0
        print("冒烟测试通过")
        print(json.dumps(result.summary, indent=2))


if __name__ == "__main__":
    main()

