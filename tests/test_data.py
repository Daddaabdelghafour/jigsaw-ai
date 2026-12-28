import json

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from jigsaw_ai.data import (
    PuzzleDataset,
    load_manifest,
    make_split_manifest,
    scan_images,
    split_tiles,
    validate_manifest,
)


def _write_image(path, color):
    Image.new("RGB", (90, 60), color).save(path)


def test_split_tiles_and_labels_use_row_major_destinations():
    image = Image.new("RGB", (30, 30))
    draw = ImageDraw.Draw(image)
    colors = []
    for row in range(3):
        for col in range(3):
            color = (row * 80, col * 70, 30)
            colors.append(color)
            draw.rectangle((col * 10, row * 10, col * 10 + 9, row * 10 + 9), fill=color)
    tiles = split_tiles(image, 10)
    assert len(tiles) == 9
    assert [tile.getpixel((5, 5)) for tile in tiles] == colors


def test_manifest_deduplicates_and_dataset_eval_is_deterministic(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    for index in range(6):
        _write_image(root / f"{index}.png", (index * 30, 20, 10))
    (root / "duplicate.png").write_bytes((root / "0.png").read_bytes())
    (root / "broken.png").write_bytes(b"not an image")

    manifest_path = tmp_path / "splits.json"
    manifest = make_split_manifest(root, manifest_path, seed=7)
    assert all(count > 0 for count in manifest["counts"].values())
    assert sum(manifest["counts"].values()) == 6
    assert len(manifest["rejected"]) == 2
    loaded = load_manifest(manifest_path)
    assert sum(loaded["counts"].values()) == 6
    dataset = PuzzleDataset(
        loaded["root"],
        loaded["splits"]["validation"],
        tile_size=16,
        seed=23,
        training=False,
    )
    first = dataset[0]
    second = dataset[0]
    assert first["tiles"].shape == (9, 3, 16, 16)
    assert torch.equal(first["labels"], second["labels"])
    assert np.array_equal(first["labels"].sort().values.numpy(), np.arange(9))


def test_manifest_rejects_source_image_leakage():
    duplicate = {"source_id": "same", "path": "x.png"}
    manifest = {
        "splits": {
            "train": [duplicate],
            "validation": [{"source_id": "validation", "path": "y.png"}],
            "test": [duplicate],
        }
    }
    with pytest.raises(ValueError, match="leakage"):
        validate_manifest(manifest)
