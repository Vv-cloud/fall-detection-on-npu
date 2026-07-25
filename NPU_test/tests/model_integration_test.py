from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fallguard.processor import VideoProcessor
from tests.smoke_test import make_video


DEFAULT_MODEL = (
    PROJECT_ROOT
    / "models"
    / "fall_mobilenetv3_small_v1"
    / "fall_classifier_fp32.onnx"
)


def main() -> None:
    model_path = DEFAULT_MODEL.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到集成测试模型：{model_path}")

    with tempfile.TemporaryDirectory(prefix="fallguard-model-test-") as temporary:
        root = Path(temporary)
        input_path = root / "input.mp4"
        make_video(input_path)

        def progress(percent: float, stage: str, message: str, state: str) -> bool:
            return True

        with patch.dict(
            os.environ,
            {
                "FALL_REVIEW_DEVICE": "cpu",
                "FALL_NPU_PROVIDER": "auto",
            },
        ):
            result = VideoProcessor(
                pose_backend="motion",
                model_path=str(model_path),
            ).analyze(input_path, root, progress)

        assert (root / result.output_filename).is_file()
        assert result.summary["frames_processed"] == 450
        assert result.summary["events_detected"] >= 1
        assert result.runtime["review_backend"] == "OpenCvOnnxReviewBackend"
        assert result.runtime["execution_provider"] is None
        assert result.events[0]["reviewed_frame_count"] > 0

        print("ONNX 模型集成测试通过")
        print(
            json.dumps(
                {
                    "model": model_path.name,
                    "runtime": result.runtime,
                    "summary": result.summary,
                    "event": {
                        "final_state": result.events[0]["final_state"],
                        "confidence": result.events[0]["confidence"],
                        "reviewed_frame_count": result.events[0][
                            "reviewed_frame_count"
                        ],
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
