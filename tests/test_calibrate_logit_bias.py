from __future__ import annotations

import tempfile
import sys
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.calibrate_logit_bias import patch_classifier_bias


class PatchClassifierBiasTests(unittest.TestCase):
    def test_appends_output_bias_when_classifier_initializer_is_absent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source.onnx"
            output = root / "calibrated.onnx"
            graph = helper.make_graph(
                [helper.make_node("Identity", ["input"], ["logits"])],
                "targeted-head-model",
                [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 5])],
                [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 5])],
            )
            model = helper.make_model(
                graph,
                opset_imports=[helper.make_opsetid("", 13)],
            )
            model.ir_version = 10
            onnx.save(model, source)
            delta = np.asarray([0.1, -0.2, 0.3, -0.4, 0.5], dtype=np.float32)

            initializer_name = patch_classifier_bias(source, output, delta)

            self.assertEqual(initializer_name, "fallguard.validation_logit_bias")
            onnx.checker.check_model(onnx.load(output))
            session = ort.InferenceSession(
                str(output), providers=["CPUExecutionProvider"]
            )
            values = np.asarray([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=np.float32)
            actual = session.run(None, {"input": values})[0]
            np.testing.assert_allclose(actual, values + delta, rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
