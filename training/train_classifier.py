from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from training.classifier_model import BACKBONES, EDGE_FUSIONS
from training.classifier_model import build_model as _build_model
from training.classifier_model import describe_model, optimizer_parameter_groups


CLASS_NAMES = ("standing", "bending", "sitting", "lying", "falling")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ManifestDataset(Dataset):
    def __init__(self, root: Path, manifest: Path, transform) -> None:
        self.root = root
        self.transform = transform
        with manifest.open("r", encoding="utf-8", newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        self.labels = [int(row["class_index"]) for row in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.root / "frames" / row["image"]
        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, int(row["class_index"])


def make_transforms(image_size: int, augmentation_profile: str = "standard"):
    if augmentation_profile == "standard":
        train_steps = [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.72, 1.0),
                ratio=(0.78, 1.28),
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.28,
                contrast=0.28,
                saturation=0.18,
                hue=0.03,
            ),
            transforms.RandomGrayscale(p=0.18),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    elif augmentation_profile == "strong":
        train_steps = [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.62, 1.0),
                ratio=(0.70, 1.35),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [
                    transforms.RandomAffine(
                        degrees=12,
                        translate=(0.06, 0.06),
                        scale=(0.90, 1.10),
                        shear=(-6, 6, -4, 4),
                        interpolation=InterpolationMode.BILINEAR,
                    )
                ],
                p=0.65,
            ),
            transforms.RandomPerspective(
                distortion_scale=0.15,
                p=0.20,
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ColorJitter(
                brightness=0.32,
                contrast=0.32,
                saturation=0.20,
                hue=0.03,
            ),
            transforms.RandomGrayscale(p=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(
                p=0.20,
                scale=(0.02, 0.12),
                ratio=(0.4, 2.5),
                value="random",
            ),
        ]
    else:
        raise ValueError(f"Unsupported augmentation profile: {augmentation_profile}")
    train_transform = transforms.Compose(train_steps)
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def build_model(
    num_classes: int,
    pretrained: bool,
    *,
    edge_prior: bool = False,
    edge_fusion: str = "dual_stem",
    backbone_name: str = "small",
) -> nn.Module:
    return _build_model(
        num_classes,
        pretrained,
        edge_prior=edge_prior,
        edge_fusion=edge_fusion,
        backbone_name=backbone_name,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )


def confusion_metrics(confusion: np.ndarray) -> Dict[str, object]:
    total = int(confusion.sum())
    accuracy = float(np.trace(confusion) / max(total, 1))
    class_metrics = []
    f1_values = []
    for index, name in enumerate(CLASS_NAMES):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum() - true_positive)
        false_negative = int(confusion[index, :].sum() - true_positive)
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        f1_values.append(f1)
        class_metrics.append(
            {
                "class": name,
                "precision": round(precision, 5),
                "recall": round(recall, 5),
                "f1": round(f1, 5),
                "support": int(confusion[index, :].sum()),
            }
        )
    return {
        "accuracy": round(accuracy, 5),
        "macro_f1": round(float(np.mean(f1_values)), 5),
        "classes": class_metrics,
        "confusion_matrix": confusion.tolist(),
    }


class ClassificationLoss(nn.Module):
    def __init__(
        self,
        *,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        focal_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        if class_weights is None:
            self.class_weights = None
        else:
            self.register_buffer("class_weights", class_weights.detach().clone())
        self.label_smoothing = label_smoothing
        self.focal_gamma = focal_gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        losses = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        if self.focal_gamma > 0.0:
            target_probabilities = logits.softmax(dim=1).gather(
                1, targets.unsqueeze(1)
            ).squeeze(1)
            losses = losses * (1.0 - target_probabilities).pow(self.focal_gamma)
        return losses.mean()


def mixup_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if alpha <= 0.0 or images.shape[0] < 2:
        return images, labels, labels, 1.0
    mixture = float(np.random.beta(alpha, alpha))
    permutation = torch.randperm(images.shape[0], device=images.device)
    mixed_images = mixture * images + (1.0 - mixture) * images[permutation]
    return mixed_images, labels, labels[permutation], mixture


def class_metric(metrics: Dict[str, object], class_name: str) -> Dict[str, object]:
    classes = metrics.get("classes", [])
    if not isinstance(classes, list):
        raise ValueError("metrics classes must be a list")
    for item in classes:
        if isinstance(item, dict) and item.get("class") == class_name:
            return item
    raise ValueError(f"Missing metrics for class: {class_name}")


def checkpoint_selection_score(
    metrics: Dict[str, object],
    falling_recall_weight: float,
) -> float:
    falling_recall = float(class_metric(metrics, "falling")["recall"])
    return float(metrics["macro_f1"]) + falling_recall_weight * falling_recall


def backbone_features(model: nn.Module) -> nn.Module:
    backbone = getattr(model, "backbone", model)
    features = getattr(backbone, "features", None)
    if not isinstance(features, nn.Module):
        raise TypeError("Classifier must expose MobileNetV3 features")
    return features


def set_backbone_features_trainable(model: nn.Module, trainable: bool) -> None:
    for parameter in backbone_features(model).parameters():
        parameter.requires_grad = trainable


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    mixup_alpha: float = 0.0,
    mixup_probability: float = 0.0,
    freeze_backbone_features: bool = False,
) -> Tuple[float, Dict[str, object]]:
    training = optimizer is not None
    model.train(training)
    if training and freeze_backbone_features:
        backbone_features(model).eval()
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    loss_sum = 0.0
    sample_count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        original_labels = labels
        mixed_labels = labels
        mixture = 1.0
        if training and mixup_alpha > 0.0 and random.random() < mixup_probability:
            images, original_labels, mixed_labels, mixture = mixup_batch(
                images, labels, mixup_alpha
            )
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
            loss = mixture * criterion(logits, original_labels) + (
                1.0 - mixture
            ) * criterion(logits, mixed_labels)
        if training:
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        predictions = logits.argmax(dim=1)
        for actual, predicted in zip(labels.detach().cpu().numpy(), predictions.detach().cpu().numpy()):
            confusion[int(actual), int(predicted)] += 1
        batch_size = labels.shape[0]
        loss_sum += float(loss.detach()) * batch_size
        sample_count += batch_size
    return loss_sum / max(sample_count, 1), confusion_metrics(confusion)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    image_size: int,
    metrics: Dict[str, object],
    training_config: Dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "image_size": image_size,
            "class_names": CLASS_NAMES,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "model_config": describe_model(model),
            "training_config": training_config,
            "metrics": metrics,
        },
        path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the five-class FallGuard review model")
    parser.add_argument("--data", type=Path, default=Path("data/omnifall"))
    parser.add_argument("--output", type=Path, default=Path("models/fall_mobilenetv3_small"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--sampler",
        choices=("natural", "sqrt-balanced", "balanced"),
        default="balanced",
        help="Training sampler; sqrt-balanced reduces minority oversampling",
    )
    parser.add_argument(
        "--loss-weighting",
        choices=("none", "inverse-sqrt", "inverse-frequency"),
        default="none",
    )
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--mixup-probability", type=float, default=0.0)
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=0,
        help="Initially train only the classifier and edge branch",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many non-improving epochs; zero disables it",
    )
    parser.add_argument(
        "--selection-falling-recall-weight",
        type=float,
        default=0.0,
        help="Validation score = macro-F1 + weight * falling recall",
    )
    parser.add_argument(
        "--augmentation-profile",
        choices=("standard", "strong"),
        default="standard",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--edge-prior",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the fixed Sobel edge prior (default: enabled)",
    )
    parser.add_argument(
        "--edge-fusion",
        choices=EDGE_FUSIONS,
        default="dual_stem",
        help="Choose concat, dual-stem, or multiscale edge fusion",
    )
    parser.add_argument(
        "--backbone",
        choices=BACKBONES,
        default="small",
        help="MobileNetV3 backbone size (default: small)",
    )
    parser.add_argument(
        "--edge-learning-rate-multiplier",
        type=float,
        default=5.0,
        help="Learning-rate multiplier for trainable edge-branch parameters",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use deterministic CUDA algorithms for reproducible ablations",
    )
    parser.add_argument(
        "--evaluate-test",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate test after training; disable while selecting candidates",
    )
    return parser


def make_train_sampler(
    dataset: ManifestDataset,
    mode: str,
    seed: int,
) -> WeightedRandomSampler | None:
    counts = np.bincount(dataset.labels, minlength=len(CLASS_NAMES))
    if np.any(counts == 0):
        missing = [CLASS_NAMES[index] for index, count in enumerate(counts) if count == 0]
        raise ValueError(f"Training split has no samples for: {', '.join(missing)}")
    print(
        "train_class_counts="
        + ", ".join(f"{CLASS_NAMES[index]}:{count}" for index, count in enumerate(counts))
    )
    if mode == "natural":
        print(f"train_samples_per_epoch={len(dataset)} sampler=natural")
        return None
    if mode == "sqrt-balanced":
        weights = [1.0 / math.sqrt(float(counts[label])) for label in dataset.labels]
        samples_per_epoch = len(dataset)
    elif mode == "balanced":
        weights = [1.0 / float(counts[label]) for label in dataset.labels]
        samples_per_epoch = int(counts.max()) * len(CLASS_NAMES)
    else:
        raise ValueError(f"Unsupported sampler: {mode}")
    print(f"train_samples_per_epoch={samples_per_epoch} sampler={mode}")
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        weights,
        samples_per_epoch,
        replacement=True,
        generator=generator,
    )


def make_balanced_sampler(dataset: ManifestDataset) -> WeightedRandomSampler:
    sampler = make_train_sampler(dataset, "balanced", seed=42)
    assert sampler is not None
    return sampler


def compute_class_weights(
    labels: Sequence[int],
    mode: str,
) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("Cannot compute class weights with an empty class")
    if mode == "inverse-sqrt":
        weights = 1.0 / np.sqrt(counts)
    elif mode == "inverse-frequency":
        weights = 1.0 / counts
    else:
        raise ValueError(f"Unsupported loss weighting: {mode}")
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def main() -> None:
    args = build_parser().parse_args()
    if args.edge_learning_rate_multiplier <= 0:
        raise ValueError("edge-learning-rate-multiplier must be positive")
    if not 0.0 <= args.label_smoothing < 1.0:
        raise ValueError("label-smoothing must be in [0, 1)")
    if args.focal_gamma < 0.0:
        raise ValueError("focal-gamma must be non-negative")
    if args.mixup_alpha < 0.0:
        raise ValueError("mixup-alpha must be non-negative")
    if not 0.0 <= args.mixup_probability <= 1.0:
        raise ValueError("mixup-probability must be in [0, 1]")
    if args.freeze_backbone_epochs < 0:
        raise ValueError("freeze-backbone-epochs must be non-negative")
    if args.early_stopping_patience < 0:
        raise ValueError("early-stopping-patience must be non-negative")
    if args.selection_falling_recall_weight < 0.0:
        raise ValueError("selection-falling-recall-weight must be non-negative")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = not args.deterministic
        torch.backends.cudnn.deterministic = args.deterministic
    torch.use_deterministic_algorithms(args.deterministic)
    torch.set_float32_matmul_precision("high")

    data_root = args.data.resolve()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    train_transform, eval_transform = make_transforms(
        args.image_size,
        args.augmentation_profile,
    )
    datasets = {
        "train": ManifestDataset(data_root, data_root / "train_manifest.csv", train_transform),
        "val": ManifestDataset(data_root, data_root / "val_manifest.csv", eval_transform),
    }
    if args.evaluate_test:
        datasets["test"] = ManifestDataset(
            data_root, data_root / "test_manifest.csv", eval_transform
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none'}")
    print("samples=" + ", ".join(f"{name}:{len(dataset)}" for name, dataset in datasets.items()))

    train_sampler = make_train_sampler(datasets["train"], args.sampler, args.seed)
    loaders = {}
    for name, dataset in datasets.items():
        worker_count = args.workers if name == "train" else 0
        loaders[name] = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=train_sampler if name == "train" else None,
            shuffle=name == "train" and train_sampler is None,
            num_workers=worker_count,
            pin_memory=device.type == "cuda",
            persistent_workers=worker_count > 0,
        )
    model = build_model(
        len(CLASS_NAMES),
        pretrained=True,
        edge_prior=args.edge_prior,
        edge_fusion=args.edge_fusion,
        backbone_name=args.backbone,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model_config = describe_model(model)
    training_config = {
        "seed": args.seed,
        "deterministic": args.deterministic,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "sampler": args.sampler,
        "loss_weighting": args.loss_weighting,
        "focal_gamma": args.focal_gamma,
        "mixup_alpha": args.mixup_alpha,
        "mixup_probability": args.mixup_probability,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "selection_falling_recall_weight": args.selection_falling_recall_weight,
        "evaluate_test": args.evaluate_test,
        "augmentation_profile": args.augmentation_profile,
        "workers": args.workers,
        "backbone": args.backbone,
        "edge_fusion": args.edge_fusion if args.edge_prior else None,
        "edge_learning_rate_multiplier": (
            args.edge_learning_rate_multiplier if args.edge_prior else None
        ),
    }
    print(f"model_variant={model_config['variant']}")
    print(f"parameters={parameter_count:,} ({parameter_count / 1e6:.3f}M)")
    loss_weights = compute_class_weights(datasets["train"].labels, args.loss_weighting)
    criterion = ClassificationLoss(
        class_weights=loss_weights,
        label_smoothing=args.label_smoothing,
        focal_gamma=args.focal_gamma,
    ).to(device)
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(
            model,
            args.learning_rate,
            args.edge_learning_rate_multiplier,
        ),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = -math.inf
    epochs_without_improvement = 0
    log_path = output_root / "training_log.jsonl"
    log_path.unlink(missing_ok=True)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        freeze_features = epoch <= args.freeze_backbone_epochs
        set_backbone_features_trainable(model, not freeze_features)
        train_loss, train_metrics = run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            optimizer,
            scaler,
            mixup_alpha=args.mixup_alpha,
            mixup_probability=args.mixup_probability,
            freeze_backbone_features=freeze_features,
        )
        with torch.inference_mode():
            val_loss, val_metrics = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        selection_score = checkpoint_selection_score(
            val_metrics, args.selection_falling_recall_weight
        )
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "train": train_metrics,
            "val": val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
            "edge_lr": (
                optimizer.param_groups[1]["lr"]
                if len(optimizer.param_groups) > 1
                else None
            ),
            "backbone_frozen": freeze_features,
            "selection_score": round(selection_score, 6),
            "seconds": round(time.perf_counter() - started, 2),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"epoch={epoch:02d} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['macro_f1']:.4f} "
            f"fall_recall={class_metric(val_metrics, 'falling')['recall']:.4f} "
            f"score={selection_score:.4f} seconds={record['seconds']}"
        )
        save_checkpoint(
            output_root / "last.pt",
            model,
            epoch,
            args.image_size,
            val_metrics,
            training_config,
        )
        if selection_score > best_score:
            best_score = selection_score
            epochs_without_improvement = 0
            save_checkpoint(
                output_root / "best.pt",
                model,
                epoch,
                args.image_size,
                val_metrics,
                training_config,
            )
        else:
            epochs_without_improvement += 1
        if (
            args.early_stopping_patience > 0
            and epoch > args.freeze_backbone_epochs
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(
                f"early_stopping epoch={epoch} "
                f"best_selection_score={best_score:.4f}"
            )
            break

    checkpoint = torch.load(output_root / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    selection_report = {
        "checkpoint_epoch": checkpoint["epoch"],
        "model_config": model_config,
        "training_config": training_config,
        "selection_score": round(best_score, 6),
        "parameters": parameter_count,
        "model_size_fp32_mb": round(parameter_count * 4 / 1024**2, 3),
        "validation": checkpoint["metrics"],
    }
    (output_root / "selection_report.json").write_text(
        json.dumps(selection_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not args.evaluate_test:
        print(json.dumps(selection_report, ensure_ascii=False, indent=2))
        return
    with torch.inference_mode():
        test_loss, test_metrics = run_epoch(model, loaders["test"], criterion, device)
    report = {
        "checkpoint_epoch": checkpoint["epoch"],
        "model_config": model_config,
        "training_config": training_config,
        "selection_score": round(best_score, 6),
        "parameters": parameter_count,
        "model_size_fp32_mb": round(parameter_count * 4 / 1024**2, 3),
        "test_loss": round(test_loss, 6),
        "test": test_metrics,
    }
    (output_root / "test_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
