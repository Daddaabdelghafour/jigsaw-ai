import numpy as np
import pytest

from jigsaw_ai.assignment import reconstruct_tiles, solve_assignment
from jigsaw_ai.metrics import evaluate_scores


def test_linear_assignment_enforces_unique_destinations_and_mapping_orientation():
    scores = np.full((9, 9), -10.0)
    scores[np.arange(9), np.arange(9)] = 10.0
    scores[0, 1] = 9.0
    scores[1, 1] = 9.0
    mapping = solve_assignment(scores)
    assert np.array_equal(np.sort(mapping), np.arange(9))
    assert mapping[0] == 0
    assert mapping[1] == 1
    tiles = list("abcdefghi")
    assert reconstruct_tiles(tiles, mapping) == tiles


def test_metrics_on_perfect_assignment_and_reject_nonfinite_scores():
    scores = np.full((2, 9, 9), -1.0)
    labels = np.tile(np.arange(9), (2, 1))
    scores[:, np.arange(9), np.arange(9)] = 1.0
    metrics = evaluate_scores(scores, labels)
    assert metrics["tile_accuracy"] == 1.0
    assert metrics["exact_puzzle_accuracy"] == 1.0
    assert metrics["assignment_validity"] == 1.0
    assert metrics["puzzle_count"] == 2
    scores[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_scores(scores, labels)
