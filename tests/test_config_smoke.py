import torch
from torch import nn

from jigsaw_ai.config import AppConfig, DataConfig, ModelConfig, TrainingConfig, load_config
from jigsaw_ai.model import JigsawModel
from jigsaw_ai.training import run_smoke_test


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 12)

    def forward(self, images):
        return self.projection(images.mean(dim=(-2, -1)))


def test_default_config_is_valid():
    config = load_config("configs/default.yaml")
    assert config.model.backbone == "hf-hub:timm/convnext_tiny.dinov3_lvd1689m"
    assert config.data.tile_size == config.model.tile_size


def test_smoke_test_updates_then_restores_model_and_saves_checkpoint(tmp_path):
    config = AppConfig(
        mode="smoke",
        data=DataConfig(tile_size=16),
        model=ModelConfig(
            backbone="test-tiny",
            pretrained=False,
            tile_size=16,
            d_model=16,
            heads=4,
            layers=1,
            feedforward_dim=32,
            dropout=0,
        ),
        training=TrainingConfig(
            batch_size=1,
            workers=0,
            epochs=1,
            precision="fp32",
            output_dir=str(tmp_path),
        ),
    )
    model = JigsawModel(
        "test-tiny",
        tile_size=16,
        d_model=16,
        heads=4,
        layers=1,
        feedforward_dim=32,
        dropout=0,
        backbone=TinyBackbone(),
    )
    initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
    batch = {"tiles": torch.randn(1, 9, 3, 16, 16), "labels": torch.arange(9).unsqueeze(0)}
    result = run_smoke_test(
        model,
        batch,
        config=config,
        output_path=tmp_path / "smoke.pt",
        device=torch.device("cpu"),
    )
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert (tmp_path / "smoke.pt").is_file()
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in initial.items())
