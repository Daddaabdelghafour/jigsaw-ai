from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> list[str]:
    restored: list[str] = []
    if "python" in state:
        random.setstate(state["python"])
        restored.append("python")
    if "numpy" in state:
        np.random.set_state(state["numpy"])
        restored.append("numpy")
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
        restored.append("torch_cpu")
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
        restored.append("torch_cuda")
    return restored


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    epoch: int,
    best_metric: float | None,
    config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "format_version": 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "best_metric": best_metric,
        "config": config,
        "backbone": getattr(model, "backbone_name", None),
        "rng_state": capture_rng_state(),
        "metadata": metadata or {},
    }
    handle, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    try:
        torch.save(state, temporary_name)
        os.replace(temporary_name, destination)
    except Exception:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    expected_config: dict[str, Any] | None = None,
    restore_rng: bool = True,
) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported or malformed checkpoint format")
    if expected_config is not None:
        saved_model = expected_config.get("model", {})
        checkpoint_model = checkpoint.get("config", {}).get("model", {})
        for key in ("backbone", "tile_size", "d_model", "heads", "layers", "feedforward_dim"):
            if key in saved_model and saved_model.get(key) != checkpoint_model.get(key):
                raise ValueError(
                    f"Checkpoint is incompatible: model.{key} is "
                    f"{checkpoint_model.get(key)!r}, requested {saved_model.get(key)!r}"
                )
    model.load_state_dict(checkpoint["model"], strict=True)
    if optimizer is not None:
        if checkpoint.get("optimizer") is None:
            raise ValueError("Checkpoint does not contain optimizer state required for resume")
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        if checkpoint.get("scheduler") is None:
            raise ValueError("Checkpoint does not contain scheduler state required for resume")
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None:
        if checkpoint.get("scaler") is None:
            raise ValueError("Checkpoint does not contain scaler state required for resume")
        scaler.load_state_dict(checkpoint["scaler"])
    checkpoint["restored_rng"] = (
        restore_rng_state(checkpoint.get("rng_state", {})) if restore_rng else []
    )
    return checkpoint
