from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


BACKBONE_PRESETS = {
    "convnext_tiny": {
        "identifier": "hf-hub:timm/convnext_tiny.dinov3_lvd1689m",
        "tile_size": 224,
    },
    "resnet18": {"identifier": "resnet18.a1_in1k", "tile_size": 224},
    "vit_small": {
        "identifier": "hf-hub:timm/vit_small_patch16_dinov3.lvd1689m",
        "tile_size": 256,
    },
}


@dataclass(frozen=True)
class DataConfig:
    root: str = "data/raw/oxford-iiit-pet/images"
    manifest: str = "data/splits.json"
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    test_fraction: float = 0.1
    split_seed: int = 41
    train_seed: int = 43
    validation_seed: int = 47
    test_seed: int = 53
    tile_size: int = 224


@dataclass(frozen=True)
class ModelConfig:
    backbone: str = BACKBONE_PRESETS["convnext_tiny"]["identifier"]
    pretrained: bool = True
    tile_size: int = 224
    d_model: int = 256
    heads: int = 8
    layers: int = 2
    feedforward_dim: int = 512
    dropout: float = 0.1


@dataclass(frozen=True)
class LossConfig:
    name: str = "cross_entropy"
    sinkhorn_iterations: int = 30
    sinkhorn_temperature: float = 1.0


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 4
    workers: int = 0
    epochs: int = 10
    accumulation_steps: int = 1
    precision: str = "auto"
    backbone_lr: float = 1e-5
    head_lr: float = 3e-4
    weight_decay: float = 0.01
    gradient_clip_norm: float = 1.0
    freeze_backbone_epochs: int = 1
    early_stopping_patience: int = 3
    output_dir: str = "outputs/resnet18-baseline"
    checkpoint_every_epochs: int = 5
    max_train_images: int | None = None
    max_validation_images: int | None = None


@dataclass(frozen=True)
class AppConfig:
    seed: int = 41
    mode: str = "smoke"
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    loss: LossConfig = LossConfig()
    training: TrainingConfig = TrainingConfig()

    def validate(self) -> None:
        if self.mode not in {"debug", "smoke", "full"}:
            raise ValueError("mode must be one of: debug, smoke, full")
        if self.data.tile_size < 16 or self.model.tile_size < 16:
            raise ValueError("tile sizes must be at least 16 pixels")
        if self.data.tile_size != self.model.tile_size:
            raise ValueError("data.tile_size and model.tile_size must match")
        fractions = (
            self.data.train_fraction,
            self.data.validation_fraction,
            self.data.test_fraction,
        )
        if any(value <= 0 or value >= 1 for value in fractions):
            raise ValueError("all split fractions must be between 0 and 1")
        if abs(sum(fractions) - 1.0) > 1e-8:
            raise ValueError("train/validation/test fractions must sum to 1")
        if self.model.d_model % self.model.heads:
            raise ValueError("model.d_model must be divisible by model.heads")
        if min(self.model.layers, self.model.heads, self.model.feedforward_dim) < 1:
            raise ValueError("Transformer dimensions and layer count must be positive")
        if not 0 <= self.model.dropout < 1:
            raise ValueError("model.dropout must be in [0, 1)")
        if self.loss.name not in {"cross_entropy", "sinkhorn"}:
            raise ValueError("loss.name must be 'cross_entropy' or 'sinkhorn'")
        if self.loss.sinkhorn_iterations < 1 or self.loss.sinkhorn_temperature <= 0:
            raise ValueError("Sinkhorn iterations and temperature must be positive")
        if self.training.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("training.precision must be auto, fp32, fp16, or bf16")
        if min(
            self.training.batch_size,
            self.training.epochs,
            self.training.accumulation_steps,
            self.training.checkpoint_every_epochs,
        ) < 1:
            raise ValueError("batch size, epochs, accumulation, and checkpoint interval must be positive")
        if self.training.workers < 0:
            raise ValueError("training.workers cannot be negative")
        if min(
            self.training.backbone_lr,
            self.training.head_lr,
            self.training.gradient_clip_norm,
        ) <= 0:
            raise ValueError("learning rates and gradient clip norm must be positive")
        if self.training.weight_decay < 0 or self.training.freeze_backbone_epochs < 0:
            raise ValueError("weight decay and frozen-backbone epochs cannot be negative")
        if self.training.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")
        for limit in (self.training.max_train_images, self.training.max_validation_images):
            if limit is not None and limit < 1:
                raise ValueError("dataset image limits must be positive when set")


def _construct(cls: type, values: dict[str, Any]) -> Any:
    valid = {field.name for field in fields(cls)}
    unknown = set(values) - valid
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {', '.join(sorted(unknown))}")
    return cls(**values)


def load_config(path: str | Path, overrides: list[str] | None = None) -> AppConfig:
    with Path(path).open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping")
    for section in ("data", "model", "loss", "training"):
        if section in raw and not isinstance(raw[section], dict):
            raise ValueError(f"Configuration section {section!r} must be a mapping")
    for override in overrides or []:
        key, separator, value = override.partition("=")
        path_parts = key.split(".")
        if not separator or len(path_parts) != 2 or path_parts[0] not in {
            "data",
            "model",
            "loss",
            "training",
        }:
            raise ValueError(f"Invalid override {override!r}; use section.field=value")
        section, field_name = path_parts
        if section not in raw:
            raw[section] = {}
        raw[section][field_name] = yaml.safe_load(value)
    config = AppConfig(
        seed=raw.get("seed", 41),
        mode=raw.get("mode", "smoke"),
        data=_construct(DataConfig, raw.get("data", {})),
        model=_construct(ModelConfig, raw.get("model", {})),
        loss=_construct(LossConfig, raw.get("loss", {})),
        training=_construct(TrainingConfig, raw.get("training", {})),
    )
    config.validate()
    return config


def config_to_dict(config: AppConfig) -> dict[str, Any]:
    return {
        "seed": config.seed,
        "mode": config.mode,
        "data": vars(config.data),
        "model": vars(config.model),
        "loss": vars(config.loss),
        "training": vars(config.training),
    }
