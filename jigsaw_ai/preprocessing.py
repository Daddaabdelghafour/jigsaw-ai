from __future__ import annotations

from typing import Any, Sequence

from PIL import Image

from .data import pil_to_tensor

_INTERPOLATIONS = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def preprocessing_config(
    pretrained_cfg: dict[str, Any],
    tile_size: int,
) -> dict[str, Any]:
    mean = tuple(float(value) for value in pretrained_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(value) for value in pretrained_cfg.get("std", (0.229, 0.224, 0.225)))
    input_size = pretrained_cfg.get("input_size", (3, tile_size, tile_size))
    if len(input_size) != 3 or input_size[0] != 3:
        raise ValueError(f"Expected RGB checkpoint input_size, received {input_size}")
    if len(mean) != 3 or len(std) != 3 or any(value <= 0 for value in std):
        raise ValueError("Checkpoint preprocessing must provide three RGB means and positive std values")
    interpolation = str(pretrained_cfg.get("interpolation", "bicubic")).lower()
    if interpolation not in _INTERPOLATIONS:
        raise ValueError(f"Unsupported checkpoint interpolation {interpolation!r}")
    return {
        "input_size": [3, int(tile_size), int(tile_size)],
        "checkpoint_input_size": [int(value) for value in input_size],
        "mean": list(mean),
        "std": list(std),
        "interpolation": interpolation,
        "resize_policy": "bicubic whole-image square resize to 3T, then exact 3x3 crop",
        "checkpoint_crop_pct": pretrained_cfg.get("crop_pct"),
    }


def make_preprocess(
    config: dict[str, Any],
):
    size = int(config["input_size"][1])
    mean: Sequence[float] = config["mean"]
    std: Sequence[float] = config["std"]
    resample = _INTERPOLATIONS[config["interpolation"]]
    return lambda image: pil_to_tensor(
        image, size=size, mean=mean, std=std, resample=resample
    )
