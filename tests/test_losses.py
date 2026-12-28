import pytest
import torch

from jigsaw_ai.losses import (
    labels_to_matrix,
    row_cross_entropy,
    sinkhorn_assignment_loss,
    sinkhorn_log_assignment,
)


def test_permutation_labels_roundtrip_and_losses_backpropagate():
    labels = torch.tensor([[2, 0, 1, 3, 4, 5, 6, 8, 7]])
    target = labels_to_matrix(labels)
    assert target.shape == (1, 9, 9)
    assert torch.equal(target.sum(1), torch.ones((1, 9)))
    assert torch.equal(target.sum(2), torch.ones((1, 9)))

    for loss_fn in (row_cross_entropy, sinkhorn_assignment_loss):
        logits = torch.randn(1, 9, 9, requires_grad=True)
        loss = loss_fn(logits, labels)
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(logits.grad).all()


def test_sinkhorn_is_finite_for_extreme_logits_and_approximately_bistochastic():
    logits = torch.linspace(-1e4, 1e4, 81).reshape(1, 9, 9).requires_grad_()
    log_assignment = sinkhorn_log_assignment(logits, iterations=100)
    assignment = log_assignment.exp()
    assert torch.isfinite(log_assignment).all()
    assert torch.allclose(assignment.sum(-1), torch.ones((1, 9)), atol=1e-3)
    assert torch.allclose(assignment.sum(-2), torch.ones((1, 9)), atol=1e-3)


def test_losses_reject_duplicate_destinations():
    logits = torch.randn(1, 9, 9)
    labels = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6, 7]])
    with pytest.raises(ValueError, match="permutation"):
        row_cross_entropy(logits, labels)
