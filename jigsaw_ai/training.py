from __future__ import annotations

import csv
import json
import math
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from .assignment import solve_batch
from .checkpoint import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint
from .config import AppConfig, config_to_dict
from .data import PuzzleDataset, load_manifest, seed_worker
from .losses import build_loss
from .metrics import evaluate_scores
from .model import JigsawModel, backbone_pretrained_config
from .preprocessing import make_preprocess, preprocessing_config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_report(device: torch.device) -> dict[str, Any]:
    report: dict[str, Any] = {
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        report.update(
            {
                "gpu_name": properties.name,
                "gpu_memory_bytes": int(properties.total_memory),
                "cuda_version": torch.version.cuda,
            }
        )
    return report


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def precision_settings(name: str, device: torch.device) -> tuple[bool, torch.dtype | None, bool]:
    if name == "auto":
        name = "fp16" if device.type == "cuda" else "fp32"
    if name == "fp32":
        return False, None, False
    if name == "fp16":
        if device.type != "cuda":
            raise ValueError("fp16 mixed precision requires a CUDA device")
        return True, torch.float16, True
    if name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support bf16")
        return True, torch.bfloat16, False
    raise ValueError(f"Unsupported precision mode: {name}")


def build_optimizer(model: JigsawModel, config: AppConfig) -> torch.optim.Optimizer:
    backbone_parameters = list(model.backbone.parameters())
    backbone_ids = {id(parameter) for parameter in backbone_parameters}
    head_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in backbone_ids
    ]
    return torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": config.training.backbone_lr},
            {"params": head_parameters, "lr": config.training.head_lr},
        ],
        weight_decay=config.training.weight_decay,
    )


def build_datasets(config: AppConfig, model: JigsawModel) -> tuple[dict[str, PuzzleDataset], dict[str, Any]]:
    manifest = load_manifest(config.data.manifest)
    preprocess_cfg = preprocessing_config(
        backbone_pretrained_config(model), config.model.tile_size
    )
    transform = make_preprocess(preprocess_cfg)
    root = manifest["root"]
    seeds = {
        "train": config.data.train_seed,
        "validation": config.data.validation_seed,
        "test": config.data.test_seed,
    }
    limits = {
        "train": config.training.max_train_images,
        "validation": config.training.max_validation_images,
        "test": None,
    }
    datasets: dict[str, PuzzleDataset] = {}
    for split_name, records in manifest["splits"].items():
        selected = records[: limits[split_name]] if limits[split_name] else records
        datasets[split_name] = PuzzleDataset(
            root,
            selected,
            tile_size=config.model.tile_size,
            seed=seeds[split_name],
            training=split_name == "train",
            transform=transform,
        )
    manifest["preprocessing"] = preprocess_cfg
    return datasets, manifest


def build_loaders(
    datasets: dict[str, PuzzleDataset], config: AppConfig
) -> dict[str, DataLoader]:
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    return {
        name: DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=name == "train",
            num_workers=config.training.workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=generator if name == "train" else None,
            persistent_workers=config.training.workers > 0,
        )
        for name, dataset in datasets.items()
    }


def _autocast(device: torch.device, enabled: bool, dtype: torch.dtype | None):
    if not enabled:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=True)


def run_smoke_test(
    model: JigsawModel,
    batch: dict[str, Any],
    *,
    config: AppConfig,
    output_path: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    enabled, dtype, use_scaler = precision_settings(config.training.precision, device)
    model.to(device)
    optimizer = build_optimizer(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    loss_fn = build_loss(
        config.loss.name,
        sinkhorn_iterations=config.loss.sinkhorn_iterations,
        temperature=config.loss.sinkhorn_temperature,
    )
    initial_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    initial_rng = capture_rng_state()
    was_training = model.training
    tiles = batch["tiles"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    model.train()
    try:
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, enabled, dtype):
            logits = model(tiles)
            loss = loss_fn(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Smoke test loss is non-finite")
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        gradients = [
            parameter.grad for parameter in model.parameters() if parameter.grad is not None
        ]
        if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
            raise FloatingPointError("Smoke test produced missing or non-finite gradients")
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_norm)
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        save_checkpoint(
            output_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler if use_scaler else None,
            epoch=0,
            best_metric=None,
            config=config_to_dict(config),
            metadata={"smoke_test": True, **device_report(device)},
        )
        return {"loss": float(loss.detach().cpu()), "checkpoint": str(output_path)}
    finally:
        model.load_state_dict(initial_state, strict=True)
        model.train(was_training)
        restore_rng_state(initial_rng)


def evaluate_loader(
    model: JigsawModel,
    loader: DataLoader,
    *,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    precision: str,
) -> dict[str, Any]:
    enabled, dtype, _ = precision_settings(precision, device)
    model.eval()
    all_scores: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    total_loss = 0.0
    total_puzzles = 0
    with torch.no_grad():
        for batch in loader:
            tiles = batch["tiles"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with _autocast(device, enabled, dtype):
                scores = model(tiles)
                loss = loss_fn(scores, labels)
            count = labels.shape[0]
            total_loss += float(loss.detach().cpu()) * count
            total_puzzles += count
            all_scores.append(scores.float().cpu())
            all_labels.append(labels.cpu())
    if not total_puzzles:
        raise ValueError("Evaluation loader is empty")
    metrics = evaluate_scores(torch.cat(all_scores), torch.cat(all_labels))
    metrics["loss"] = total_loss / total_puzzles
    return metrics


def _train_epoch(
    model: JigsawModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
    precision: str,
    accumulation_steps: int,
    gradient_clip_norm: float,
    scaler: Any,
) -> float:
    enabled, dtype, use_scaler = precision_settings(precision, device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_puzzles = 0
    total_steps = len(loader)
    if total_steps == 0:
        raise ValueError("Training loader is empty")
    for step, batch in enumerate(loader):
        tiles = batch["tiles"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with _autocast(device, enabled, dtype):
            scores = model(tiles)
            loss = loss_fn(scores, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {step}")
        group_start = (step // accumulation_steps) * accumulation_steps
        group_size = min(accumulation_steps, total_steps - group_start)
        scaled_loss = loss / group_size
        if use_scaler:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        should_step = (step + 1) % accumulation_steps == 0 or step + 1 == total_steps
        if should_step:
            if use_scaler:
                scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), gradient_clip_norm
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"Non-finite gradient norm at batch {step}")
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        count = labels.shape[0]
        total_loss += float(loss.detach().cpu()) * count
        total_puzzles += count
    return total_loss / total_puzzles


def _append_history(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def fit(
    model: JigsawModel,
    loaders: dict[str, DataLoader],
    *,
    config: AppConfig,
    manifest: dict[str, Any],
    resume_path: str | Path | None = None,
) -> dict[str, Any]:
    device = select_device()
    model.to(device)
    optimizer = build_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=1, factor=0.5
    )
    _, _, use_scaler = precision_settings(config.training.precision, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    start_epoch = 0
    best_accuracy = -math.inf
    if resume_path:
        checkpoint = load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if use_scaler else None,
            expected_config=config_to_dict(config),
        )
        saved_manifest = checkpoint.get("metadata", {}).get("split_manifest_sha256")
        requested_manifest = manifest.get("manifest_sha256")
        if saved_manifest != requested_manifest:
            raise ValueError(
                "Checkpoint cannot be resumed with a different or unidentified split manifest"
            )
        start_epoch = int(checkpoint["epoch"]) + 1
        saved_best = checkpoint["best_metric"]
        best_accuracy = float(saved_best) if saved_best is not None else -math.inf
    loss_fn = build_loss(
        config.loss.name,
        sinkhorn_iterations=config.loss.sinkhorn_iterations,
        temperature=config.loss.sinkhorn_temperature,
    )
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": config_to_dict(config),
        "split_manifest_sha256": manifest.get("manifest_sha256"),
        "device": device_report(device),
        "backbone": config.model.backbone,
        "preprocessing": manifest.get("preprocessing"),
        "loss": config.loss.name,
    }
    (output_dir / "run.json").write_text(
        json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8"
    )
    started = time.monotonic()
    patience = 0
    for epoch in range(start_epoch, config.training.epochs):
        if epoch < config.training.freeze_backbone_epochs:
            for parameter in model.backbone.parameters():
                parameter.requires_grad_(False)
        else:
            for parameter in model.backbone.parameters():
                parameter.requires_grad_(True)
        train_loss = _train_epoch(
            model,
            loaders["train"],
            optimizer,
            loss_fn=loss_fn,
            device=device,
            precision=config.training.precision,
            accumulation_steps=config.training.accumulation_steps,
            gradient_clip_norm=config.training.gradient_clip_norm,
            scaler=scaler,
        )
        validation = evaluate_loader(
            model,
            loaders["validation"],
            device=device,
            loss_fn=loss_fn,
            precision=config.training.precision,
        )
        scheduler.step(validation["exact_puzzle_accuracy"])
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation["loss"],
            "validation_tile_accuracy": validation["tile_accuracy"],
            "validation_exact_puzzle_accuracy": validation["exact_puzzle_accuracy"],
            "validation_assignment_validity": validation["assignment_validity"],
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
        }
        _append_history(output_dir / "history.csv", row)
        is_best = validation["exact_puzzle_accuracy"] > best_accuracy
        if is_best:
            best_accuracy = validation["exact_puzzle_accuracy"]
            patience = 0
        else:
            patience += 1
        checkpoint_kwargs = {
            "model": model,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "scaler": scaler if use_scaler else None,
            "epoch": epoch,
            "best_metric": best_accuracy,
            "config": config_to_dict(config),
            "metadata": {
                **run_metadata,
                "epoch_metrics": row,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        if is_best:
            save_checkpoint(output_dir / "best.pt", **checkpoint_kwargs)
        print(json.dumps(row))
        should_stop = patience >= config.training.early_stopping_patience
        is_final_epoch = epoch + 1 == config.training.epochs
        if (
            (epoch + 1) % config.training.checkpoint_every_epochs == 0
            or should_stop
            or is_final_epoch
        ):
            save_checkpoint(output_dir / "last.pt", **checkpoint_kwargs)
        if should_stop:
            break
    run_metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
    run_metadata["duration_seconds"] = time.monotonic() - started
    run_metadata["best_validation_exact_puzzle_accuracy"] = best_accuracy
    (output_dir / "run.json").write_text(
        json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8"
    )
    return run_metadata


def load_selected_model(
    checkpoint_path: str | Path,
    config: AppConfig,
    *,
    device: torch.device | None = None,
) -> tuple[JigsawModel, dict[str, Any]]:
    model = JigsawModel(
        config.model.backbone,
        pretrained=False,
        tile_size=config.model.tile_size,
        d_model=config.model.d_model,
        heads=config.model.heads,
        layers=config.model.layers,
        feedforward_dim=config.model.feedforward_dim,
        dropout=config.model.dropout,
    )
    checkpoint = load_checkpoint(
        checkpoint_path,
        model=model,
        expected_config=config_to_dict(config),
        restore_rng=False,
    )
    model.to(device or select_device()).eval()
    return model, checkpoint
