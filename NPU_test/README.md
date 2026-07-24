# FallGuard Edge

FallGuard Edge is a local video-analysis workbench for the CPU-NPU cascade fall-detection design in this repository. It accepts a video upload, runs low-cost CPU screening, reviews candidate windows, renders an annotated result video, and presents event-level evidence in the browser.

## Run

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8000`.

The current environment already contains the required FastAPI, Uvicorn, OpenCV, NumPy, and multipart packages. `app.py` also supports direct Uvicorn startup:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Detector modes

- Default: motion-box CPU fallback plus heuristic candidate review. This makes the entire application runnable without model files, but it is not the competition accuracy target.
- CPU landmarks: install MediaPipe and set `FALL_POSE_BACKEND=mediapipe`.
- ONNX review model: set `FALL_ONNX_MODEL` to a five-class ONNX model. Output order must be `standing, bending, sitting, lying, falling`.
- Portable NPU: install the target machine's ONNX Runtime execution provider, set `FALL_REVIEW_DEVICE=npu`, and select `FALL_NPU_PROVIDER=amd`, `intel`, `ascend`, or `qualcomm`.

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `FALL_RUNTIME_DIR` | `runtime` | Uploaded videos and job results |
| `FALL_MAX_UPLOAD_MB` | `500` | Maximum upload size |
| `FALL_WORKERS` | `2` | Concurrent analysis jobs |
| `FALL_POSE_BACKEND` | `auto` | `auto`, `mediapipe`, or `motion` |
| `FALL_ONNX_MODEL` | unset | Optional five-class ONNX model path |
| `FALL_REVIEW_DEVICE` | `auto` | `auto`, `npu`, or CPU reference fallback |
| `FALL_NPU_PROVIDER` | `auto` | NPU alias or exact ONNX Runtime provider name |
| `FALL_NPU_PROVIDER_OPTIONS` | unset | Provider-specific options as a JSON object |
| `FALL_NPU_STRICT` | `0` | Set to `1` to disable CPU execution fallback |
| `FALL_NPU_CACHE` | model-side cache | AMD Vitis AI compiled-model cache |
| `FALL_OPENVINO_DEVICE` | `NPU` | Intel OpenVINO target device |
| `FALL_CANN_DEVICE_ID` | `0` | Huawei Ascend device index |
| `FALL_QNN_BACKEND` | platform default | Qualcomm QNN HTP backend library |

## Trained model

The clean training run is in `models/fall_mobilenetv3_small_v1`. Use:

```powershell
$env:FALL_ONNX_MODEL="D:\learning\NPU_test\models\fall_mobilenetv3_small_v1\fall_classifier_fp32.onnx"
$env:FALL_REVIEW_DEVICE="auto"
python app.py
```

The OmniFall test split result is 66.12% accuracy and 0.5790 macro F1. The `falling` class has 73.39% precision, 56.88% recall, and 0.6409 F1. The generic INT8 experiment lost 37.75 percentage points and is deliberately stored as `fall_classifier_int8_rejected.onnx`; it must not be used for deployment. The FP32 ONNX file is the portable source model. Each target NPU may compile it to a different vendor artifact or precision while preserving the input and output contract.

For a strict NPU launch after installing AMD Ryzen AI Software 1.8.0:

```powershell
conda activate ryzen-ai-1.8.0
cd D:\learning\NPU_test
python training\benchmark_npu.py --provider amd
$env:FALL_NPU_PROVIDER="amd"
$env:FALL_NPU_STRICT="1"
$env:FALL_ONNX_MODEL="D:\learning\NPU_test\models\fall_mobilenetv3_small_v1\fall_classifier_fp32.onnx"
$env:FALL_REVIEW_DEVICE="npu"
python app.py
```

See `NPU多平台测试.md` for Intel, Huawei Ascend, Qualcomm, and strict acceptance commands.

## Verify

```powershell
python -B fall_detection_mvp.py --self-test
python -B tests/smoke_test.py
```

The smoke test creates a temporary standing-to-fall video, runs the complete processor, checks the annotated output, and requires at least one confirmed fall event.
