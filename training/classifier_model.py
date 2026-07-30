from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)


BASE_MODEL_VARIANT = "mobilenet_v3_small"
EDGE_MODEL_VARIANT = "mobilenet_v3_small_sobel"
DUAL_STEM_EDGE_MODEL_VARIANT = "mobilenet_v3_small_sobel_dual_stem"
MULTISCALE_EDGE_MODEL_VARIANT = "mobilenet_v3_small_sobel_multiscale"
BACKBONES = ("small", "large")
EDGE_FUSIONS = ("concat", "dual_stem", "multiscale")
EDGE_PRIOR_CHANNELS = 3
TARGETED_AUXILIARY_CLASSES = (1, 4)


class TargetedAuxiliaryClassifier(nn.Module):
    """Add small nonlinear bending/falling corrections to the shared logits."""

    def __init__(
        self,
        base: nn.Linear,
        input_features: int,
        num_classes: int,
        hidden_features: int = 128,
    ) -> None:
        super().__init__()
        if num_classes != 5:
            raise ValueError("targeted auxiliary classifier requires five classes")
        self.base = base
        with torch.random.fork_rng(devices=[]):
            self.auxiliary = nn.Sequential(
                nn.Linear(input_features, hidden_features),
                nn.Hardswish(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(hidden_features, len(TARGETED_AUXILIARY_CLASSES)),
            )
        nn.init.zeros_(self.auxiliary[-1].weight)
        nn.init.zeros_(self.auxiliary[-1].bias)
        fusion = torch.zeros(
            len(TARGETED_AUXILIARY_CLASSES),
            num_classes,
            dtype=torch.float32,
        )
        for row, class_index in enumerate(TARGETED_AUXILIARY_CLASSES):
            fusion[row, class_index] = 1.0
        self.register_buffer("fusion", fusion)
        self.hidden_features = hidden_features

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.base(features) + self.auxiliary(features) @ self.fusion


def _variant(backbone: str, fusion: str | None) -> str:
    suffixes = {
        None: "",
        "concat": "_sobel",
        "dual_stem": "_sobel_dual_stem",
        "multiscale": "_sobel_multiscale",
    }
    suffix = suffixes[fusion]
    return f"mobilenet_v3_{backbone}{suffix}"


class SobelEdgePrior(nn.Module):
    """Extract horizontal, vertical, and combined edges with fixed kernels."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        self.register_buffer(
            "mean",
            torch.tensor(mean, dtype=torch.float32).reshape(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor(std, dtype=torch.float32).reshape(1, 3, 1, 1),
        )
        self.register_buffer(
            "luminance_kernel",
            torch.tensor((0.2989, 0.5870, 0.1140), dtype=torch.float32).reshape(
                1, 3, 1, 1
            ),
        )
        sobel_x = torch.tensor(
            ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0)),
            dtype=torch.float32,
        )
        sobel_y = sobel_x.transpose(0, 1)
        self.register_buffer(
            "sobel_kernels",
            torch.stack((sobel_x, sobel_y), dim=0).unsqueeze(1) / 4.0,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        rgb = images * self.std + self.mean
        gray = F.conv2d(rgb, self.luminance_kernel)
        gradients = F.conv2d(gray, self.sobel_kernels, padding=1).abs()
        horizontal = gradients[:, 0:1].clamp(max=1.0)
        vertical = gradients[:, 1:2].clamp(max=1.0)
        combined = ((horizontal + vertical) * 0.5).clamp(max=1.0)
        return torch.cat((horizontal, vertical, combined), dim=1)


class EdgePriorMobileNetV3(nn.Module):
    """Legacy fusion that concatenates Sobel features before the RGB stem."""

    def __init__(
        self,
        backbone: nn.Module,
        mean: Sequence[float],
        std: Sequence[float],
    ) -> None:
        super().__init__()
        self.edge_prior = SobelEdgePrior(mean, std)
        stem = backbone.features[0][0]
        if not isinstance(stem, nn.Conv2d) or stem.in_channels != 3:
            raise TypeError("MobileNetV3 stem must be a three-channel Conv2d")
        # Keep the global RNG stream identical to the baseline for fair ablations.
        with torch.random.fork_rng(devices=[]):
            fused_stem = nn.Conv2d(
                stem.in_channels + EDGE_PRIOR_CHANNELS,
                stem.out_channels,
                kernel_size=stem.kernel_size,
                stride=stem.stride,
                padding=stem.padding,
                dilation=stem.dilation,
                groups=stem.groups,
                bias=stem.bias is not None,
                padding_mode=stem.padding_mode,
            )
        with torch.no_grad():
            fused_stem.weight[:, : stem.in_channels].copy_(stem.weight)
            fused_stem.weight[:, stem.in_channels :].zero_()
            if stem.bias is not None:
                fused_stem.bias.copy_(stem.bias)
        backbone.features[0][0] = fused_stem
        self.backbone = backbone

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        edges = self.edge_prior(images)
        return self.backbone(torch.cat((images, edges), dim=1))


class DualStemEdgePriorMobileNetV3(nn.Module):
    """Normalize edge features separately and fuse them after the RGB stem."""

    def __init__(
        self,
        backbone: nn.Module,
        mean: Sequence[float],
        std: Sequence[float],
        gate_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.edge_prior = SobelEdgePrior(mean, std)
        stem = backbone.features[0]
        stem_conv = stem[0]
        if not isinstance(stem_conv, nn.Conv2d) or stem_conv.in_channels != 3:
            raise TypeError("MobileNetV3 stem must start with a three-channel Conv2d")
        with torch.random.fork_rng(devices=[]):
            edge_conv = nn.Conv2d(
                EDGE_PRIOR_CHANNELS,
                stem_conv.out_channels,
                kernel_size=stem_conv.kernel_size,
                stride=stem_conv.stride,
                padding=stem_conv.padding,
                dilation=stem_conv.dilation,
                groups=stem_conv.groups,
                bias=False,
                padding_mode=stem_conv.padding_mode,
            )
            edge_norm = nn.BatchNorm2d(stem_conv.out_channels)
        with torch.no_grad():
            luminance_weight = stem_conv.weight.mean(dim=1, keepdim=True)
            edge_conv.weight.copy_(
                luminance_weight.repeat(1, EDGE_PRIOR_CHANNELS, 1, 1)
                / EDGE_PRIOR_CHANNELS
            )
        self.edge_stem = nn.Sequential(
            edge_conv,
            edge_norm,
            nn.Hardswish(inplace=True),
        )
        self.edge_gate = nn.Parameter(
            torch.full((1, stem_conv.out_channels, 1, 1), gate_init)
        )
        self.backbone = backbone

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        rgb_features = self.backbone.features[0](images)
        edge_features = self.edge_stem(self.edge_prior(images))
        features = rgb_features + self.edge_gate * edge_features
        features = self.backbone.features[1:](features)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        return self.backbone.classifier(features)


def _edge_downsample(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=in_channels,
            bias=False,
        ),
        nn.BatchNorm2d(in_channels),
        nn.Hardswish(inplace=True),
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.Hardswish(inplace=True),
    )


class MultiscaleEdgePriorMobileNetV3(nn.Module):
    """Inject a lightweight learned edge pyramid into three backbone scales."""

    _STAGES = {
        "small": ((1, 16), (3, 24), (8, 48)),
        "large": ((3, 24), (6, 40), (10, 80)),
    }

    def __init__(
        self,
        backbone: nn.Module,
        backbone_name: str,
        mean: Sequence[float],
        std: Sequence[float],
        gate_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.edge_prior = SobelEdgePrior(mean, std)
        stem = backbone.features[0]
        stem_conv = stem[0]
        if not isinstance(stem_conv, nn.Conv2d) or stem_conv.in_channels != 3:
            raise TypeError("MobileNetV3 stem must start with a three-channel Conv2d")

        stage_specs = self._STAGES[backbone_name]
        with torch.random.fork_rng(devices=[]):
            edge_conv = nn.Conv2d(
                EDGE_PRIOR_CHANNELS,
                stem_conv.out_channels,
                kernel_size=stem_conv.kernel_size,
                stride=stem_conv.stride,
                padding=stem_conv.padding,
                bias=False,
            )
            edge_norm = nn.BatchNorm2d(stem_conv.out_channels)
            edge_pyramid = nn.ModuleList()
            in_channels = stem_conv.out_channels
            for _, out_channels in stage_specs:
                edge_pyramid.append(_edge_downsample(in_channels, out_channels))
                in_channels = out_channels

        with torch.no_grad():
            luminance_weight = stem_conv.weight.mean(dim=1, keepdim=True)
            edge_conv.weight.copy_(
                luminance_weight.repeat(1, EDGE_PRIOR_CHANNELS, 1, 1)
                / EDGE_PRIOR_CHANNELS
            )

        self.edge_stem = nn.Sequential(
            edge_conv,
            edge_norm,
            nn.Hardswish(inplace=True),
        )
        self.edge_pyramid = edge_pyramid
        self.edge_gates = nn.ParameterList(
            [
                nn.Parameter(torch.full((1, stem_conv.out_channels, 1, 1), gate_init)),
                *[
                    nn.Parameter(torch.full((1, channels, 1, 1), gate_init))
                    for _, channels in stage_specs
                ],
            ]
        )
        self.stage_ends = tuple(index for index, _ in stage_specs)
        self.backbone = backbone

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        edge_features = self.edge_stem(self.edge_prior(images))
        features = self.backbone.features[0](images)
        features = features + self.edge_gates[0] * edge_features

        feature_start = 1
        for stage_index, feature_end in enumerate(self.stage_ends):
            features = self.backbone.features[feature_start : feature_end + 1](features)
            edge_features = self.edge_pyramid[stage_index](edge_features)
            features = features + self.edge_gates[stage_index + 1] * edge_features
            feature_start = feature_end + 1

        features = self.backbone.features[feature_start:](features)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        return self.backbone.classifier(features)


def build_model(
    num_classes: int,
    pretrained: bool,
    *,
    edge_prior: bool = False,
    edge_fusion: str = "dual_stem",
    backbone_name: str = "small",
    targeted_auxiliary_head: bool = False,
    mean: Sequence[float],
    std: Sequence[float],
) -> nn.Module:
    if edge_fusion not in EDGE_FUSIONS:
        raise ValueError(f"Unsupported edge fusion: {edge_fusion}")
    if backbone_name not in BACKBONES:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    if backbone_name == "small":
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
    else:
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_large(weights=weights)
    input_features = backbone.classifier[-1].in_features
    final_classifier = nn.Linear(input_features, num_classes)
    backbone.classifier[-1] = (
        TargetedAuxiliaryClassifier(
            final_classifier,
            input_features,
            num_classes,
        )
        if targeted_auxiliary_head
        else final_classifier
    )
    backbone._fallguard_backbone = backbone_name
    backbone._fallguard_targeted_auxiliary = targeted_auxiliary_head
    if not edge_prior:
        return backbone
    if edge_fusion == "concat":
        model = EdgePriorMobileNetV3(backbone, mean, std)
    elif edge_fusion == "dual_stem":
        model = DualStemEdgePriorMobileNetV3(backbone, mean, std)
    else:
        model = MultiscaleEdgePriorMobileNetV3(
            backbone,
            backbone_name,
            mean,
            std,
        )
    model._fallguard_backbone = backbone_name
    model._fallguard_targeted_auxiliary = targeted_auxiliary_head
    return model


def describe_model(model: nn.Module) -> dict[str, Any]:
    concat = isinstance(model, EdgePriorMobileNetV3)
    dual_stem = isinstance(model, DualStemEdgePriorMobileNetV3)
    multiscale = isinstance(model, MultiscaleEdgePriorMobileNetV3)
    enabled = concat or dual_stem or multiscale
    fusion = (
        "multiscale"
        if multiscale
        else "dual_stem"
        if dual_stem
        else "stem_concat"
        if concat
        else None
    )
    backbone_name = getattr(model, "_fallguard_backbone", "small")
    targeted_auxiliary = bool(
        getattr(model, "_fallguard_targeted_auxiliary", False)
    )
    fusion_parameters = 0
    if concat:
        fusion_parameters = 432
    elif enabled:
        fusion_parameters = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if name.startswith(("edge_stem.", "edge_gate", "edge_pyramid."))
        )
    return {
        "architecture": f"MobileNetV3-{backbone_name.title()}",
        "backbone": backbone_name,
        "variant": _variant(
            backbone_name,
            "multiscale" if multiscale else "dual_stem" if dual_stem else "concat" if concat else None,
        ) + ("_targeted_aux" if targeted_auxiliary else ""),
        "input_channels": 3,
        "edge_prior": {
            "enabled": enabled,
            "type": "fixed_sobel" if enabled else None,
            "features": ["horizontal", "vertical", "combined"] if enabled else [],
            "fusion": fusion,
            "trainable_parameters": 0,
            "fusion_trainable_parameters": fusion_parameters,
        },
        "targeted_auxiliary_head": {
            "enabled": targeted_auxiliary,
            "classes": ["bending", "falling"] if targeted_auxiliary else [],
            "hidden_features": 128 if targeted_auxiliary else None,
        },
    }


def checkpoint_uses_edge_prior(checkpoint: Mapping[str, Any]) -> bool:
    config = checkpoint.get("model_config")
    if not isinstance(config, Mapping):
        return False
    variant = config.get("variant")
    if isinstance(variant, str) and "_sobel" in variant:
        return True
    edge_prior = config.get("edge_prior")
    return isinstance(edge_prior, Mapping) and edge_prior.get("enabled") is True


def checkpoint_backbone(checkpoint: Mapping[str, Any]) -> str:
    config = checkpoint.get("model_config")
    if not isinstance(config, Mapping):
        return "small"
    backbone = config.get("backbone")
    if backbone in BACKBONES:
        return str(backbone)
    variant = config.get("variant")
    if isinstance(variant, str) and "mobilenet_v3_large" in variant:
        return "large"
    return "small"


def checkpoint_edge_fusion(checkpoint: Mapping[str, Any]) -> str:
    config = checkpoint.get("model_config")
    if not isinstance(config, Mapping):
        return "dual_stem"
    if config.get("variant") == EDGE_MODEL_VARIANT:
        return "concat"
    if config.get("variant") == DUAL_STEM_EDGE_MODEL_VARIANT:
        return "dual_stem"
    if config.get("variant") == MULTISCALE_EDGE_MODEL_VARIANT:
        return "multiscale"
    edge_prior = config.get("edge_prior")
    if isinstance(edge_prior, Mapping) and edge_prior.get("fusion") == "stem_concat":
        return "concat"
    if isinstance(edge_prior, Mapping) and edge_prior.get("fusion") == "multiscale":
        return "multiscale"
    return "dual_stem"


def checkpoint_uses_targeted_auxiliary(checkpoint: Mapping[str, Any]) -> bool:
    config = checkpoint.get("model_config")
    if not isinstance(config, Mapping):
        return False
    auxiliary = config.get("targeted_auxiliary_head")
    if isinstance(auxiliary, Mapping):
        return auxiliary.get("enabled") is True
    variant = config.get("variant")
    return isinstance(variant, str) and variant.endswith("_targeted_aux")


def optimizer_parameter_groups(
    model: nn.Module,
    learning_rate: float,
    edge_learning_rate_multiplier: float,
) -> list[dict[str, Any]]:
    if not isinstance(
        model,
        (DualStemEdgePriorMobileNetV3, MultiscaleEdgePriorMobileNetV3),
    ):
        return [{"params": list(model.parameters()), "lr": learning_rate}]
    if isinstance(model, MultiscaleEdgePriorMobileNetV3):
        edge_parameters = [
            *model.edge_stem.parameters(),
            *model.edge_pyramid.parameters(),
            *model.edge_gates.parameters(),
        ]
    else:
        edge_parameters = [*model.edge_stem.parameters(), model.edge_gate]
    edge_ids = {id(parameter) for parameter in edge_parameters}
    base_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in edge_ids
    ]
    return [
        {"params": base_parameters, "lr": learning_rate},
        {
            "params": edge_parameters,
            "lr": learning_rate * edge_learning_rate_multiplier,
        },
    ]
