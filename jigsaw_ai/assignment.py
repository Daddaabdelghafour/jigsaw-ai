from __future__ import annotations

import numpy as np
import torch


def solve_assignment(scores: np.ndarray | torch.Tensor) -> np.ndarray:
    """Return input-tile -> destination indices for the maximum-score bijection."""
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as error:
        raise RuntimeError("SciPy is required for exact one-to-one assignment inference") from error
    array = scores.detach().cpu().numpy() if isinstance(scores, torch.Tensor) else np.asarray(scores)
    if array.shape != (9, 9):
        raise ValueError(f"scores must have shape (9,9), received {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("scores contain non-finite values")
    rows, destinations = linear_sum_assignment(array, maximize=True)
    if not np.array_equal(rows, np.arange(9)) or len(np.unique(destinations)) != 9:
        raise RuntimeError("Assignment solver did not return a complete bijection")
    mapping = np.empty(9, dtype=np.int64)
    mapping[rows] = destinations
    return mapping


def solve_batch(scores: np.ndarray | torch.Tensor) -> np.ndarray:
    array = scores.detach().cpu().numpy() if isinstance(scores, torch.Tensor) else np.asarray(scores)
    if array.ndim != 3 or array.shape[1:] != (9, 9):
        raise ValueError("batched scores must have shape (B,9,9)")
    return np.stack([solve_assignment(score) for score in array])


def reconstruct_tiles(
    tiles: list | tuple | np.ndarray,
    input_to_destination: np.ndarray,
) -> list:
    if len(tiles) != 9:
        raise ValueError("exactly nine input tiles are required")
    mapping = np.asarray(input_to_destination)
    if mapping.shape != (9,) or not np.array_equal(np.sort(mapping), np.arange(9)):
        raise ValueError("input_to_destination must be a permutation of 0..8")
    destinations = [None] * 9
    for input_index, destination in enumerate(mapping):
        destinations[int(destination)] = tiles[input_index]
    return destinations
