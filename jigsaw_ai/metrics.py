from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .assignment import solve_batch


def evaluate_scores(
    scores: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    score_array = scores.detach().cpu().numpy() if isinstance(scores, torch.Tensor) else np.asarray(scores)
    label_array = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    if score_array.ndim != 3 or score_array.shape[1:] != (9, 9):
        raise ValueError("scores must have shape (B,9,9)")
    if label_array.shape != score_array.shape[:2]:
        raise ValueError("labels must have shape (B,9)")
    if not np.isfinite(score_array).all():
        raise ValueError("scores contain non-finite values")
    if np.any((label_array < 0) | (label_array >= 9)):
        raise ValueError("labels must contain values from 0 to 8")
    if not np.all(np.sort(label_array, axis=1) == np.arange(9)):
        raise ValueError("each label row must be a permutation of 0..8")
    if not 1 <= top_k <= 9:
        raise ValueError("top_k must be between 1 and 9")
    predictions = solve_batch(score_array)
    correct = predictions == label_array
    top_indices = np.argpartition(score_array, kth=9 - top_k, axis=-1)[..., -top_k:]
    top_k_correct = np.any(top_indices == label_array[..., None], axis=-1)
    confusion = np.zeros((9, 9), dtype=np.int64)
    np.add.at(confusion, (label_array.reshape(-1), predictions.reshape(-1)), 1)
    return {
        "tile_accuracy": float(correct.mean()),
        "exact_puzzle_accuracy": float(correct.all(axis=1).mean()),
        "assignment_validity": float(
            np.all(np.sort(predictions, axis=1) == np.arange(9), axis=1).mean()
        ),
        "top_k_tile_accuracy": float(top_k_correct.mean()),
        "top_k": top_k,
        "puzzle_count": int(score_array.shape[0]),
        "tile_count": int(score_array.shape[0] * 9),
        "confusion_matrix_true_destination_rows": confusion.tolist(),
        "input_to_destination_predictions": predictions.tolist(),
    }
