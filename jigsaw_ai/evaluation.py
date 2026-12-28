from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import AppConfig, config_to_dict
from .data import load_manifest
from .model import backbone_pretrained_config
from .preprocessing import preprocessing_config
from .training import (
    build_datasets,
    build_loaders,
    evaluate_loader,
    load_selected_model,
    select_device,
)
from .losses import build_loss


def evaluate_checkpoint(
    config: AppConfig,
    checkpoint_path: str | Path,
    *,
    split: str = "validation",
    final_selected: bool = False,
) -> dict[str, Any]:
    if split not in {"validation", "test"}:
        raise ValueError("split must be validation or test")
    if split == "test" and not final_selected:
        raise PermissionError(
            "Test evaluation is reserved until model selection is recorded; pass final_selected=True only then"
        )
    device = select_device()
    model, checkpoint = load_selected_model(checkpoint_path, config, device=device)
    datasets, manifest = build_datasets(config, model)
    loaders = build_loaders(datasets, config)
    loss_fn = build_loss(
        config.loss.name,
        sinkhorn_iterations=config.loss.sinkhorn_iterations,
        temperature=config.loss.sinkhorn_temperature,
    )
    metrics = evaluate_loader(
        model,
        loaders[split],
        device=device,
        loss_fn=loss_fn,
        precision=config.training.precision,
    )
    report = {
        "split": split,
        "final_selected": bool(final_selected),
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_backbone": checkpoint.get("backbone"),
        "split_manifest_sha256": manifest.get("manifest_sha256"),
        "preprocessing": manifest.get("preprocessing")
        or preprocessing_config(
            backbone_pretrained_config(model), config.model.tile_size
        ),
        "evaluation": metrics,
        "config": config_to_dict(config),
        "assignment_method": "scipy.optimize.linear_sum_assignment(maximize=True)",
    }
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}-metrics.json"
    temporary = output_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    report["report_path"] = str(output_path)
    return report


def validate_run_manifest(path: str | Path) -> dict[str, Any]:
    manifest = load_manifest(path)
    if not manifest["splits"]["validation"] or not manifest["splits"]["test"]:
        raise ValueError("Validation and test splits must both be non-empty")
    return manifest
