import torch
from torch import nn

from jigsaw_ai.checkpoint import load_checkpoint, save_checkpoint
from jigsaw_ai.model import JigsawModel


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 12)

    def forward(self, images):
        return self.projection(images.mean(dim=(-2, -1)))


def _model():
    return JigsawModel(
        "test-tiny",
        tile_size=16,
        d_model=16,
        heads=4,
        layers=1,
        feedforward_dim=32,
        dropout=0,
        backbone=TinyBackbone(),
    )


def test_model_shape_and_permutation_equivariance():
    torch.manual_seed(4)
    model = _model().eval()
    tiles = torch.randn(2, 9, 3, 16, 16)
    permutation = torch.tensor([8, 2, 4, 0, 1, 7, 3, 5, 6])
    with torch.no_grad():
        scores = model(tiles)
        permuted_scores = model(tiles[:, permutation])
    assert scores.shape == (2, 9, 9)
    assert torch.allclose(permuted_scores, scores[:, permutation], atol=1e-6)


def test_checkpoint_roundtrip_and_architecture_guard(tmp_path):
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    config = {"model": {"backbone": "test-tiny", "tile_size": 16, "d_model": 16}}
    checkpoint_path = tmp_path / "last.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        epoch=2,
        best_metric=0.25,
        config=config,
    )
    restored = _model()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    state = load_checkpoint(
        checkpoint_path,
        model=restored,
        optimizer=restored_optimizer,
        expected_config=config,
        restore_rng=False,
    )
    assert state["epoch"] == 2
    assert state["best_metric"] == 0.25
    assert all(
        torch.equal(left, right)
        for left, right in zip(model.state_dict().values(), restored.state_dict().values())
    )


def test_checkpoint_rejects_model_mismatch(tmp_path):
    model = _model()
    checkpoint_path = tmp_path / "last.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        epoch=0,
        best_metric=None,
        config={"model": {"backbone": "test-tiny", "tile_size": 16}},
    )
    with torch.no_grad():
        model.prediction_head.weight.add_(1)
    try:
        load_checkpoint(
            checkpoint_path,
            model=model,
            expected_config={"model": {"backbone": "other", "tile_size": 16}},
            restore_rng=False,
        )
    except ValueError as error:
        assert "incompatible" in str(error)
    else:
        raise AssertionError("Expected architecture mismatch to fail")
