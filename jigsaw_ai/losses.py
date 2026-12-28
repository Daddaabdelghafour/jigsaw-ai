from __future__ import annotations

import torch
from torch.nn import functional as F


def validate_labels(logits: torch.Tensor, labels: torch.Tensor) -> None:
    if logits.ndim != 3 or tuple(logits.shape[1:]) != (9, 9):
        raise ValueError("logits must have shape (B,9,9)")
    if labels.shape != logits.shape[:2]:
        raise ValueError(f"labels must have shape {tuple(logits.shape[:2])}")
    if labels.dtype not in (torch.int32, torch.int64):
        raise TypeError("labels must contain integer destination indices")
    if torch.any((labels < 0) | (labels >= 9)):
        raise ValueError("labels must contain destination indices from 0 to 8")
    expected = torch.arange(9, device=labels.device).expand(labels.shape[0], -1)
    if not torch.equal(labels.sort(dim=1).values, expected):
        raise ValueError("each puzzle's labels must be a permutation of 0..8")


def labels_to_matrix(labels: torch.Tensor) -> torch.Tensor:
    if labels.ndim != 2 or labels.shape[1] != 9:
        raise ValueError("labels must have shape (B,9)")
    if torch.any((labels < 0) | (labels >= 9)):
        raise ValueError("labels must contain destination indices from 0 to 8")
    expected = torch.arange(9, device=labels.device).expand(labels.shape[0], -1)
    if not torch.equal(labels.sort(dim=1).values, expected):
        raise ValueError("each puzzle's labels must be a permutation of 0..8")
    return F.one_hot(labels.to(torch.long), num_classes=9).to(dtype=torch.float32)


def row_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    validate_labels(logits, labels)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("logits contain non-finite values")
    return F.cross_entropy(logits.reshape(-1, 9).float(), labels.reshape(-1).long())


def sinkhorn_log_assignment(
    logits: torch.Tensor,
    *,
    iterations: int = 30,
    temperature: float = 1.0,
) -> torch.Tensor:
    if logits.ndim != 3 or tuple(logits.shape[1:]) != (9, 9):
        raise ValueError("logits must have shape (B,9,9)")
    if iterations < 1 or temperature <= 0:
        raise ValueError("iterations and temperature must be positive")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("logits contain non-finite values")
    log_probabilities = logits.float() / temperature
    for _ in range(iterations):
        log_probabilities = log_probabilities - torch.logsumexp(
            log_probabilities, dim=-1, keepdim=True
        )
        log_probabilities = log_probabilities - torch.logsumexp(
            log_probabilities, dim=-2, keepdim=True
        )
    if not torch.isfinite(log_probabilities).all():
        raise FloatingPointError("Sinkhorn normalization produced non-finite values")
    return log_probabilities


def sinkhorn_assignment_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    iterations: int = 30,
    temperature: float = 1.0,
) -> torch.Tensor:
    validate_labels(logits, labels)
    log_assignment = sinkhorn_log_assignment(
        logits, iterations=iterations, temperature=temperature
    )
    targets = labels_to_matrix(labels).to(device=logits.device)
    return -(targets * log_assignment).sum(dim=(-2, -1)).mean() / 9.0


def build_loss(name: str, *, sinkhorn_iterations: int = 30, temperature: float = 1.0):
    if name == "cross_entropy":
        return row_cross_entropy
    if name == "sinkhorn":
        return lambda logits, labels: sinkhorn_assignment_loss(
            logits,
            labels,
            iterations=sinkhorn_iterations,
            temperature=temperature,
        )
    raise ValueError(f"Unknown loss strategy: {name}")
