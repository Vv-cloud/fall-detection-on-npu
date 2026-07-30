from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

from fall_detection_mvp import preprocess_review_roi, review_inference_views
from training.calibrate_logit_bias import calibration_score, optimize_bias
from training.expand_bending_training import supplemental_ratios

from training.classifier_model import (
    EDGE_PRIOR_CHANNELS,
    DUAL_STEM_EDGE_MODEL_VARIANT,
    DualStemEdgePriorMobileNetV3,
    EdgePriorMobileNetV3,
    MultiscaleEdgePriorMobileNetV3,
    SobelEdgePrior,
    checkpoint_backbone,
    checkpoint_edge_fusion,
    checkpoint_uses_edge_prior,
    checkpoint_uses_targeted_auxiliary,
    describe_model,
)
from training.train_classifier import (
    ClassificationLoss,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_model,
    checkpoint_selection_score,
    apply_class_weight_multipliers,
    compute_class_weights,
    make_transforms,
    mixup_batch,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SobelEdgePriorTests(unittest.TestCase):
    def test_custom_class_weight_multipliers_are_normalized(self) -> None:
        weights = apply_class_weight_multipliers(None, (1.0, 0.6, 1.0, 1.0, 1.2))

        assert weights is not None
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)
        self.assertLess(float(weights[1]), float(weights[0]))
        self.assertGreater(float(weights[4]), float(weights[0]))

    def test_bending_hard_negative_weight_penalizes_false_positive(self) -> None:
        logits = torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0]])
        target = torch.tensor([0])

        plain = ClassificationLoss()(logits, target)
        weighted = ClassificationLoss(bending_hard_negative_weight=2.5)(
            logits, target
        )

        self.assertAlmostEqual(float(weighted / plain), 2.5, places=5)

    def test_one_vs_rest_auxiliary_losses_add_class_specific_gradients(self) -> None:
        logits = torch.zeros((2, 5), requires_grad=True)
        targets = torch.tensor([1, 4])
        plain = ClassificationLoss()(logits, targets)
        auxiliary = ClassificationLoss(
            bending_ovr_weight=0.5,
            falling_ovr_weight=0.5,
            ovr_positive_weight=4.0,
        )(logits, targets)

        self.assertGreater(float(auxiliary), float(plain))
        auxiliary.backward()
        self.assertLess(float(logits.grad[0, 1]), 0.0)
        self.assertLess(float(logits.grad[1, 4]), 0.0)

    def test_temporal_bending_ratios_cover_segment_without_duplicate(self) -> None:
        ratios = supplemental_ratios(0.6, 4)

        self.assertEqual(len(ratios), 3)
        self.assertEqual(len(set(ratios)), 3)
        self.assertTrue(all(0.0 < ratio < 1.0 for ratio in ratios))
        self.assertTrue(any(ratio < 0.3 for ratio in ratios))
        self.assertTrue(any(ratio > 0.7 for ratio in ratios))
        self.assertTrue(all(abs(ratio - 0.6) > 0.05 for ratio in ratios))

    def setUp(self) -> None:
        self.prior = SobelEdgePrior(IMAGENET_MEAN, IMAGENET_STD)

    @staticmethod
    def normalize(images: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).reshape(1, 3, 1, 1)
        return (images - mean) / std

    def test_constant_image_has_no_interior_edges(self) -> None:
        images = torch.full((1, 3, 12, 12), 0.4)
        edges = self.prior(self.normalize(images))
        self.assertEqual(tuple(edges.shape), (1, EDGE_PRIOR_CHANNELS, 12, 12))
        self.assertLess(float(edges[:, :, 1:-1, 1:-1].abs().max()), 1e-6)

    def test_vertical_line_activates_horizontal_gradient(self) -> None:
        images = torch.zeros((1, 3, 16, 16))
        images[:, :, :, 8:] = 1.0
        edges = self.prior(self.normalize(images))
        interior = edges[:, :, 1:-1, 1:-1]
        self.assertGreater(float(interior[:, 0].max()), 0.9)
        self.assertLess(float(interior[:, 1].max()), 1e-6)
        self.assertGreater(float(interior[:, 2].max()), 0.45)

    def test_strong_augmentation_keeps_classifier_input_contract(self) -> None:
        train_transform, eval_transform = make_transforms(64, "strong")
        image = Image.new("RGB", (96, 72), color=(80, 120, 160))
        for transform in (train_transform, eval_transform):
            tensor = transform(image)
            self.assertEqual(tuple(tensor.shape), (3, 64, 64))
            self.assertTrue(torch.isfinite(tensor).all())

    def test_edge_dual_view_preprocessing_keeps_runtime_contract(self) -> None:
        roi = np.zeros((45, 80, 3), dtype=np.uint8)
        roi[:, :20, 2] = 255
        views = review_inference_views("edge-dual-view")
        self.assertEqual(views, ("stretch", "center-crop-flip"))
        tensors = [preprocess_review_roi(roi, 32, view) for view in views]
        for tensor in tensors:
            self.assertEqual(tuple(tensor.shape), (1, 3, 32, 32))
            self.assertEqual(tensor.dtype, np.float32)
            self.assertTrue(tensor.flags.c_contiguous)
        self.assertFalse(np.array_equal(tensors[0], tensors[1]))

        multiview = review_inference_views("edge-multiview")
        self.assertEqual(
            multiview,
            ("center-crop", "stretch-flip", "center-crop-flip"),
        )
        multiview_tensors = [
            preprocess_review_roi(roi, 32, view) for view in multiview
        ]
        self.assertTrue(
            all(tuple(tensor.shape) == (1, 3, 32, 32) for tensor in multiview_tensors)
        )


class ClassifierTrainingStrategyTests(unittest.TestCase):
    def test_pose_preserving_augmentation_keeps_expected_shape(self) -> None:
        train_transform, eval_transform = make_transforms(64, "pose-preserving")
        image = Image.new("RGB", (160, 90), color=(80, 120, 160))
        self.assertEqual(tuple(train_transform(image).shape), (3, 64, 64))
        self.assertEqual(tuple(eval_transform(image).shape), (3, 64, 64))

    def test_inverse_sqrt_weights_are_normalized_and_favor_minority(self) -> None:
        weights = compute_class_weights(
            [0, 0, 0, 0, 1, 2, 2, 3, 3, 4, 4], "inverse-sqrt"
        )
        assert weights is not None
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)
        self.assertGreater(float(weights[1]), float(weights[0]))
        self.assertIsNone(compute_class_weights([0, 1, 2, 3, 4], "none"))

    def test_mixup_preserves_shape_and_uses_two_label_sets(self) -> None:
        np.random.seed(7)
        torch.manual_seed(7)
        images = torch.arange(48, dtype=torch.float32).reshape(4, 3, 2, 2)
        labels = torch.tensor([0, 1, 2, 3])
        mixed, first, second, mixture = mixup_batch(images, labels, 0.2)
        self.assertEqual(tuple(mixed.shape), tuple(images.shape))
        torch.testing.assert_close(first, labels)
        self.assertEqual(tuple(second.shape), tuple(labels.shape))
        self.assertGreaterEqual(mixture, 0.0)
        self.assertLessEqual(mixture, 1.0)

    def test_focal_loss_downweights_easy_examples(self) -> None:
        logits = torch.tensor([[8.0, -2.0], [0.1, 0.0]])
        targets = torch.tensor([0, 0])
        plain = ClassificationLoss()(logits, targets)
        focal = ClassificationLoss(focal_gamma=2.0)(logits, targets)
        self.assertLess(float(focal), float(plain))

    def test_checkpoint_score_can_prioritize_falling_recall(self) -> None:
        metrics = {
            "macro_f1": 0.6,
            "classes": [
                {"class": name, "recall": 0.8 if name == "falling" else 0.5}
                for name in ("standing", "bending", "sitting", "lying", "falling")
            ],
        }
        self.assertAlmostEqual(checkpoint_selection_score(metrics, 0.25), 0.8)

    def test_checkpoint_selection_can_reward_bending_f1(self) -> None:
        metrics = {
            "macro_f1": 0.6,
            "classes": [
                {
                    "class": name,
                    "recall": 0.8 if name == "falling" else 0.5,
                    "f1": 0.7 if name == "bending" else 0.5,
                }
                for name in ("standing", "bending", "sitting", "lying", "falling")
            ],
        }
        self.assertAlmostEqual(checkpoint_selection_score(metrics, 0.25, 0.5), 1.15)

    def test_bias_calibration_improves_minority_recall_objective(self) -> None:
        logits = np.array(
            [
                [3.0, 0.0, 0.0, 0.0, 0.0],
                [2.0, 1.8, 0.0, 0.0, 0.0],
                [2.0, 1.7, 0.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 3.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 3.0],
            ],
            dtype=np.float32,
        )
        labels = np.array([0, 1, 1, 2, 3, 4], dtype=np.int64)
        _, calibrated, score = optimize_bias(
            logits, labels, max_abs_bias=0.75, steps=(0.2, 0.1, 0.05)
        )
        uncalibrated = {
            "accuracy": 4 / 6,
            "macro_f1": (0.5 + 0.0 + 1.0 + 1.0 + 1.0) / 5,
            "classes": [
                {"class": name, "recall": 0.0 if name == "bending" else 1.0, "f1": 0.0}
                for name in ("standing", "bending", "sitting", "lying", "falling")
            ],
        }
        self.assertGreater(score, calibration_score(uncalibrated))
        bending = next(item for item in calibrated["classes"] if item["class"] == "bending")
        self.assertGreater(float(bending["recall"]), 0.0)


class EdgePriorMobileNetV3Tests(unittest.TestCase):
    def test_zero_initialized_fusion_preserves_baseline_output(self) -> None:
        torch.manual_seed(7)
        baseline = build_model(5, pretrained=False).eval()
        torch.manual_seed(7)
        enhanced = build_model(
            5,
            pretrained=False,
            edge_prior=True,
            edge_fusion="concat",
        ).eval()
        self.assertIsInstance(enhanced, EdgePriorMobileNetV3)

        images = torch.randn(2, 3, 64, 64)
        with torch.inference_mode():
            baseline_output = baseline(images)
            enhanced_output = enhanced(images)
        torch.testing.assert_close(enhanced_output, baseline_output)

        baseline_parameters = sum(item.numel() for item in baseline.parameters())
        enhanced_parameters = sum(item.numel() for item in enhanced.parameters())
        self.assertEqual(enhanced_parameters - baseline_parameters, 432)

    def test_edge_wrapper_does_not_advance_global_rng(self) -> None:
        torch.manual_seed(13)
        build_model(5, pretrained=False)
        baseline_next = torch.rand(8)
        torch.manual_seed(13)
        build_model(5, pretrained=False, edge_prior=True, edge_fusion="concat")
        enhanced_next = torch.rand(8)
        torch.testing.assert_close(enhanced_next, baseline_next)

        torch.manual_seed(13)
        build_model(5, pretrained=False)
        baseline_next = torch.rand(8)
        torch.manual_seed(13)
        build_model(5, pretrained=False, edge_prior=True, edge_fusion="dual_stem")
        dual_stem_next = torch.rand(8)
        torch.testing.assert_close(dual_stem_next, baseline_next)

    def test_edge_channels_are_trainable_and_checkpoint_is_self_describing(self) -> None:
        model = build_model(
            5,
            pretrained=False,
            edge_prior=True,
            edge_fusion="concat",
        ).eval()
        images = torch.randn(2, 3, 64, 64)
        model(images).square().mean().backward()

        stem = model.backbone.features[0][0]
        edge_gradient = stem.weight.grad[:, 3:]
        self.assertGreater(float(edge_gradient.abs().sum()), 0.0)
        config = describe_model(model)
        self.assertTrue(config["edge_prior"]["enabled"])
        self.assertTrue(checkpoint_uses_edge_prior({"model_config": config}))
        self.assertFalse(checkpoint_uses_edge_prior({}))

    def test_dual_stem_is_lightweight_trainable_and_self_describing(self) -> None:
        baseline = build_model(5, pretrained=False)
        model = build_model(5, pretrained=False, edge_prior=True).eval()
        self.assertIsInstance(model, DualStemEdgePriorMobileNetV3)
        parameter_delta = sum(item.numel() for item in model.parameters()) - sum(
            item.numel() for item in baseline.parameters()
        )
        self.assertEqual(parameter_delta, 480)

        model(torch.randn(2, 3, 64, 64)).square().mean().backward()
        self.assertGreater(float(model.edge_stem[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.edge_gate.grad.abs().sum()), 0.0)
        config = describe_model(model)
        self.assertEqual(config["variant"], DUAL_STEM_EDGE_MODEL_VARIANT)
        self.assertEqual(config["edge_prior"]["fusion"], "dual_stem")
        checkpoint = {"model_config": config}
        self.assertTrue(checkpoint_uses_edge_prior(checkpoint))
        self.assertEqual(checkpoint_edge_fusion(checkpoint), "dual_stem")

        legacy = {
            "model_config": {
                "variant": "mobilenet_v3_small_sobel",
                "edge_prior": {"enabled": True, "fusion": "stem_concat"},
            }
        }
        self.assertEqual(checkpoint_edge_fusion(legacy), "concat")

    def test_large_dual_stem_stays_within_model_resource_limits(self) -> None:
        model = build_model(
            5,
            pretrained=False,
            edge_prior=True,
            edge_fusion="dual_stem",
            backbone_name="large",
        )
        parameters = sum(item.numel() for item in model.parameters())
        self.assertLess(parameters, 20_000_000)
        self.assertLess(parameters * 4, 80_000_000)
        config = describe_model(model)
        self.assertEqual(config["backbone"], "large")
        self.assertEqual(checkpoint_backbone({"model_config": config}), "large")

    def test_targeted_auxiliary_head_is_lightweight_and_checkpoint_bound(self) -> None:
        baseline = build_model(
            5,
            pretrained=False,
            edge_prior=True,
            backbone_name="large",
        ).eval()
        targeted = build_model(
            5,
            pretrained=False,
            edge_prior=True,
            backbone_name="large",
            targeted_auxiliary_head=True,
        ).eval()
        parameters = sum(item.numel() for item in targeted.parameters())
        parameter_delta = parameters - sum(
            item.numel() for item in baseline.parameters()
        )
        self.assertLess(parameter_delta, 350_000)
        self.assertLess(parameters, 20_000_000)
        self.assertLess(parameters * 4, 80_000_000)
        output = targeted(torch.randn(2, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (2, 5))
        config = describe_model(targeted)
        self.assertTrue(config["targeted_auxiliary_head"]["enabled"])
        self.assertTrue(
            checkpoint_uses_targeted_auxiliary({"model_config": config})
        )

    def test_multiscale_fusion_is_lightweight_trainable_and_described(self) -> None:
        baseline = build_model(5, pretrained=False, backbone_name="large")
        model = build_model(
            5,
            pretrained=False,
            edge_prior=True,
            edge_fusion="multiscale",
            backbone_name="large",
        ).eval()
        self.assertIsInstance(model, MultiscaleEdgePriorMobileNetV3)
        parameter_delta = sum(item.numel() for item in model.parameters()) - sum(
            item.numel() for item in baseline.parameters()
        )
        self.assertLess(parameter_delta, 10_000)

        model(torch.randn(2, 3, 64, 64)).square().mean().backward()
        self.assertGreater(float(model.edge_pyramid[0][0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.edge_gates[-1].grad.abs().sum()), 0.0)
        config = describe_model(model)
        self.assertEqual(config["edge_prior"]["fusion"], "multiscale")
        self.assertEqual(checkpoint_edge_fusion({"model_config": config}), "multiscale")
        self.assertEqual(config["edge_prior"]["fusion_trainable_parameters"], parameter_delta)

    def test_onnx_runs_on_reference_backends_without_custom_operators(self) -> None:
        model = build_model(5, pretrained=False, edge_prior=True).eval()
        sample = torch.randn(1, 3, 224, 224)
        with TemporaryDirectory(prefix="fallguard-edge-onnx-") as temporary:
            model_path = Path(temporary) / "edge_prior.onnx"
            torch.onnx.export(
                model,
                sample,
                model_path,
                input_names=["images"],
                output_names=["logits"],
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
            graph = onnx.load(model_path)
            onnx.checker.check_model(graph)
            self.assertNotIn("Pad", {node.op_type for node in graph.graph.node})

            session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )
            ort_output = session.run(None, {"images": sample.numpy()})[0]
            net = cv2.dnn.readNetFromONNX(str(model_path))
            net.setInput(sample.numpy())
            opencv_output = net.forward()

        self.assertEqual(tuple(ort_output.shape), (1, 5))
        np.testing.assert_allclose(opencv_output, ort_output, rtol=1e-4, atol=1e-5)


class EdgePriorEvidenceTests(unittest.TestCase):
    def test_exploratory_ablation_evidence_is_self_consistent(self) -> None:
        evidence = json.loads(
            (
                PROJECT_ROOT
                / "evidence/accuracy/sobel_edge_prior_ablation.json"
            ).read_text(encoding="utf-8")
        )
        conclusion = evidence["conclusion"]
        runtime = evidence["onnx_runtime_preprocessing"]
        baseline = runtime["baseline"]
        sobel = runtime["sobel"]
        baseline_falling = next(
            item for item in baseline["classes"] if item["class"] == "falling"
        )
        sobel_falling = next(
            item for item in sobel["classes"] if item["class"] == "falling"
        )

        self.assertEqual(evidence["status"], "EXPLORATORY")
        self.assertEqual(conclusion["decision"], "DO_NOT_PROMOTE")
        self.assertFalse(conclusion["overall_accuracy_improved"])
        self.assertAlmostEqual(
            conclusion["runtime_accuracy_delta"],
            sobel["accuracy"] - baseline["accuracy"],
        )
        self.assertAlmostEqual(
            conclusion["runtime_macro_f1_delta"],
            sobel["macro_f1"] - baseline["macro_f1"],
        )
        self.assertAlmostEqual(
            conclusion["falling_recall_delta"],
            sobel_falling["recall"] - baseline_falling["recall"],
        )
        self.assertAlmostEqual(
            conclusion["falling_f1_delta"],
            sobel_falling["f1"] - baseline_falling["f1"],
        )
        self.assertEqual(
            evidence["models"]["sobel"]["parameters"]
            - evidence["models"]["baseline"]["parameters"],
            432,
        )
        boundary = evidence["evidence_boundary"]
        self.assertFalse(boundary["formal_eligible"])
        self.assertNotEqual(
            boundary["local_test_manifest_sha256"],
            boundary["current_formal_test_manifest_sha256"],
        )

    def test_multiscale_exploratory_evidence_is_self_consistent(self) -> None:
        evidence = json.loads(
            (
                PROJECT_ROOT
                / "evidence/accuracy/multiscale_edge_prior_exploratory.json"
            ).read_text(encoding="utf-8")
        )
        single = evidence["opencv"]["single_view"]
        candidate = evidence["opencv"]["edge_multiview"]
        delta = evidence["opencv"]["multiview_delta"]
        boundary = evidence["evidence_boundary"]

        self.assertEqual(evidence["status"], "EXPLORATORY")
        self.assertTrue(evidence["conclusion"]["target_reached"])
        self.assertGreaterEqual(candidate["accuracy"], 0.75)
        self.assertEqual(candidate["selection_split"], "validation")
        self.assertAlmostEqual(delta["accuracy"], candidate["accuracy"] - single["accuracy"])
        self.assertAlmostEqual(delta["macro_f1"], candidate["macro_f1"] - single["macro_f1"])
        self.assertFalse(boundary["formal_eligible"])
        self.assertFalse(boundary["npu_measured"])
        self.assertFalse(evidence["quantization"]["accepted"])
        self.assertEqual(evidence["formal_release_state"]["model_pass"], "FAIL")


if __name__ == "__main__":
    unittest.main()
