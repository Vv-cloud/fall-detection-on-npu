# FallGuard model training

The training target is a five-class MobileNetV3-Small review model:

1. `standing`: walking, standing, standing up, jumping, other upright activity
2. `bending`: kneeling and squatting transitions/states
3. `sitting`: sitting down and sitting
4. `lying`: intentional lying down and lying
5. `falling`: falling and post-fall state

The prepared subset contains 3,439 training, 666 validation, and 667 test frames from OmniFall OF-Syn. Videos are split by source video before frame extraction. The `bending` class uses every available segment (239/26/27), while the training sampler oversamples it with random augmentation.

```powershell
python -m training.prepare_omnifall --download-archive
python -m training.train_classifier --output models/fall_mobilenetv3_small_v1 --batch-size 128 --workers 8
python -m training.export_quantize --checkpoint models/fall_mobilenetv3_small_v1/best.pt --output models/fall_mobilenetv3_small_v1
```

Training uses the NVIDIA GPU when CUDA is available. Generic INT8 QDQ quantization was rejected because its measured accuracy drop exceeded the 3% guardrail. `fall_classifier_fp32.onnx` is the portable source model; each target NPU may compile it to a vendor-specific precision or artifact while preserving the model contract.

Run the strict benchmark inside the target vendor environment:

```powershell
cd D:\learning\NPU_test
python training\benchmark_npu.py --provider intel
```

Provider aliases are `amd`, `intel`, `ascend`, and `qualcomm`. See `NPU多平台测试.md` for the target-machine acceptance procedure.
