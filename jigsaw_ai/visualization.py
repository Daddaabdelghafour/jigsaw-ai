from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from .assignment import reconstruct_tiles, solve_assignment
from .data import PuzzleDataset
from .model import JigsawModel


def _denormalize(tensor: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> Image.Image:
    value = tensor.detach().cpu().float()
    mean_tensor = torch.tensor(mean).view(3, 1, 1)
    std_tensor = torch.tensor(std).view(3, 1, 1)
    value = (value * std_tensor + mean_tensor).clamp(0, 1)
    array = (value.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def save_reconstruction(
    model: JigsawModel,
    dataset: PuzzleDataset,
    *,
    index: int,
    output_path: str | Path,
    mean: Sequence[float],
    std: Sequence[float],
    device: torch.device,
) -> Path:
    sample = dataset[index]
    tiles = sample["tiles"]
    model.eval()
    with torch.no_grad():
        logits = model(tiles.unsqueeze(0).to(device))[0]
    mapping = solve_assignment(logits)
    predicted = reconstruct_tiles(
        [_denormalize(tile, mean, std) for tile in tiles], mapping
    )
    tile_size = predicted[0].width
    canvas = Image.new("RGB", (6 * tile_size + 24, 3 * tile_size + 36), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((0, 2), "Input order", fill="black")
    draw.text((3 * tile_size + 12, 2), "Predicted assembly", fill="black")
    for i, tile in enumerate(tiles):
        x = (i % 3) * tile_size
        y = 18 + (i // 3) * tile_size
        canvas.paste(_denormalize(tile, mean, std), (x, y))
    for destination, tile in enumerate(predicted):
        x = 3 * tile_size + 12 + (destination % 3) * tile_size
        y = 18 + (destination // 3) * tile_size
        canvas.paste(tile, (x, y))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path
