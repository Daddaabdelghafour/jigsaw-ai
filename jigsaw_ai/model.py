from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import nn


BACKBONE_IDS = {
    "convnext_tiny": "hf-hub:timm/convnext_tiny.dinov3_lvd1689m",
    "resnet18": "resnet18.a1_in1k",
    "vit_small": "hf-hub:timm/vit_small_patch16_dinov3.lvd1689m",
}


def create_timm_backbone(identifier: str, pretrained: bool = True) -> nn.Module:
    try:
        import timm
    except ImportError as error:
        raise RuntimeError("Install the project dependencies to use timm backbones") from error
    return timm.create_model(
        identifier,
        pretrained=pretrained,
        num_classes=0,
        global_pool="avg",
    )


def _pooled_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    if hasattr(backbone, "forward_features") and hasattr(backbone, "forward_head"):
        features = backbone.forward_features(images)
        forward_head = backbone.forward_head
        if "pre_logits" in inspect.signature(forward_head).parameters:
            output = forward_head(features, pre_logits=True)
        else:
            output = forward_head(features)
    else:
        output = backbone(images)
    if isinstance(output, (tuple, list, dict)):
        raise TypeError(
            "Backbone output must be a pooled feature tensor; configure an explicit timm feature head"
        )
    if not isinstance(output, torch.Tensor) or output.ndim != 2:
        shape = getattr(output, "shape", None)
        raise ValueError(f"Expected pooled backbone features of shape (N,F); received {shape}")
    if not torch.isfinite(output).all():
        raise FloatingPointError("Backbone produced non-finite pooled features")
    return output


class JigsawModel(nn.Module):
    """Shared visual encoder and permutation-equivariant tile-set predictor."""

    def __init__(
        self,
        backbone_name: str = BACKBONE_IDS["resnet18"],
        *,
        pretrained: bool = True,
        tile_size: int = 224,
        d_model: int = 256,
        heads: int = 8,
        layers: int = 2,
        feedforward_dim: int = 512,
        dropout: float = 0.1,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        if tile_size < 16 or min(d_model, heads, layers, feedforward_dim) < 1:
            raise ValueError("tile size and Transformer dimensions must be positive")
        self.backbone_name = backbone_name
        self.tile_size = tile_size
        self.backbone = (
            backbone if backbone is not None else create_timm_backbone(backbone_name, pretrained)
        )
        self.feature_dim = self._discover_feature_dim()
        self.projection = nn.Linear(self.feature_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.prediction_head = nn.Linear(d_model, 9)

    def _discover_feature_dim(self) -> int:
        device = next(self.backbone.parameters(), torch.empty(0)).device
        try:
            parameter = next(self.backbone.parameters())
            dtype = parameter.dtype if parameter.is_floating_point() else torch.float32
        except StopIteration:
            device, dtype = torch.device("cpu"), torch.float32
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            with torch.no_grad():
                probe = torch.zeros((1, 3, self.tile_size, self.tile_size), device=device, dtype=dtype)
                features = _pooled_features(self.backbone, probe)
        finally:
            self.backbone.train(was_training)
        return int(features.shape[-1])

    def forward(self, tiles: torch.Tensor) -> torch.Tensor:
        if tiles.ndim != 5 or tuple(tiles.shape[1:3]) != (9, 3):
            raise ValueError("tiles must have shape (B,9,3,H,W)")
        batch, _, channels, height, width = tiles.shape
        if (height, width) != (self.tile_size, self.tile_size):
            raise ValueError(
                f"Expected tile dimensions {(self.tile_size, self.tile_size)}, got {(height, width)}"
            )
        flattened = tiles.reshape(batch * 9, channels, height, width)
        features = _pooled_features(self.backbone, flattened)
        if features.shape[0] != batch * 9 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Backbone feature shape changed: expected ({batch * 9},{self.feature_dim}), "
                f"received {tuple(features.shape)}"
            )
        tile_features = features.reshape(batch, 9, self.feature_dim)
        encoded = self.encoder(self.projection(tile_features))
        return self.prediction_head(encoded)


def backbone_pretrained_config(model: JigsawModel) -> dict[str, Any]:
    config = getattr(model.backbone, "pretrained_cfg", None)
    if config is None:
        config = getattr(model.backbone, "default_cfg", {})
    return dict(config)
