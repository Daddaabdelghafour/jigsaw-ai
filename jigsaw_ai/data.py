from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    path: str
    source_id: str
    sha256: str
    width: int
    height: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_images(root: str | Path) -> tuple[list[ImageRecord], list[dict[str, str]]]:
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root_path}")
    records: list[ImageRecord] = []
    rejected: list[dict[str, str]] = []
    seen_hashes: dict[str, str] = {}
    for path in sorted(
        item for item in root_path.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    ):
        relative = path.relative_to(root_path).as_posix()
        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                if width < 3 or height < 3:
                    raise ValueError(f"image is too small: {width}x{height}")
            digest = _sha256(path)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            rejected.append({"path": relative, "reason": str(error)})
            continue
        if digest in seen_hashes:
            rejected.append(
                {
                    "path": relative,
                    "reason": f"exact duplicate of {seen_hashes[digest]} (SHA-256 {digest})",
                }
            )
            continue
        seen_hashes[digest] = relative
        records.append(
            ImageRecord(
                path=relative,
                source_id=digest,
                sha256=digest,
                width=width,
                height=height,
            )
        )
    if len(records) < 3:
        raise ValueError(f"At least three unique valid images are required; found {len(records)}")
    return records, rejected


def _split_counts(count: int, fractions: Sequence[float]) -> tuple[int, int, int]:
    if count < 3:
        raise ValueError("At least three source images are required for non-empty splits")
    counts = np.floor(np.asarray(fractions, dtype=np.float64) * count).astype(int)
    remainder = count - int(counts.sum())
    order = np.argsort(-(np.asarray(fractions) * count - counts), kind="stable")
    for index in order[:remainder]:
        counts[index] += 1
    for index in range(3):
        if counts[index] == 0:
            donor = int(np.argmax(counts))
            if counts[donor] <= 1:
                raise ValueError("Not enough source images to populate all splits")
            counts[donor] -= 1
            counts[index] += 1
    return tuple(int(value) for value in counts)


def make_split_manifest(
    root: str | Path,
    manifest_path: str | Path,
    *,
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 41,
) -> dict[str, Any]:
    if len(fractions) != 3 or any(value <= 0 or value >= 1 for value in fractions):
        raise ValueError("fractions must contain three values between 0 and 1")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("split fractions must sum to 1")
    root_path = Path(root).expanduser().resolve()
    records, rejected = scan_images(root_path)
    permutation = np.random.default_rng(seed).permutation(len(records))
    counts = _split_counts(len(records), fractions)
    names = ("train", "validation", "test")
    split_records: dict[str, list[dict[str, Any]]] = {}
    cursor = 0
    for name, count in zip(names, counts):
        selected = permutation[cursor : cursor + count]
        split_records[name] = [
            vars(records[int(index)]) for index in sorted(selected, key=lambda i: records[int(i)].path)
        ]
        cursor += count
    manifest: dict[str, Any] = {
        "version": 1,
        "root": str(root_path),
        "seed": seed,
        "fractions": dict(zip(names, (float(value) for value in fractions))),
        "image_policy": "RGB conversion; resize whole source to square 3T x 3T using bicubic; split into 3x3 tiles",
        "duplicate_policy": "exact-content SHA-256 duplicates are excluded, retaining first sorted path",
        "splits": split_records,
        "rejected": rejected,
        "counts": {name: len(split_records[name]) for name in names},
    }
    validate_manifest(manifest)
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    destination = Path(manifest_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
            file.write("\n")
        os.replace(temporary_name, destination)
    except Exception:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> None:
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "validation", "test"}:
        raise ValueError("Manifest must contain train, validation, and test splits")
    identities: dict[str, str] = {}
    for split_name, entries in splits.items():
        if not entries:
            raise ValueError(f"Split {split_name!r} is empty")
        for entry in entries:
            source_id = entry.get("source_id")
            if not source_id:
                raise ValueError(f"Missing source_id in split {split_name!r}")
            previous = identities.get(source_id)
            if previous is not None:
                raise ValueError(
                    f"Source-image leakage: {source_id} occurs in {previous} and {split_name}"
                )
            identities[source_id] = split_name


def load_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    validate_manifest(manifest)
    root = Path(manifest["root"]).resolve()
    for entries in manifest["splits"].values():
        for entry in entries:
            image_path = (root / entry["path"]).resolve()
            if root not in image_path.parents:
                raise ValueError(f"Manifest image path escapes dataset root: {entry['path']}")
            if not image_path.is_file():
                raise FileNotFoundError(f"Manifest image is missing: {image_path}")
    return manifest


def split_tiles(image: Image.Image, tile_size: int) -> list[Image.Image]:
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    square = image.convert("RGB").resize(
        (3 * tile_size, 3 * tile_size), resample=Image.Resampling.BICUBIC
    )
    return [
        square.crop((col * tile_size, row * tile_size, (col + 1) * tile_size, (row + 1) * tile_size))
        for row in range(3)
        for col in range(3)
    ]


def pil_to_tensor(
    image: Image.Image,
    *,
    size: int,
    mean: Sequence[float],
    std: Sequence[float],
    resample: int = Image.Resampling.BICUBIC,
) -> torch.Tensor:
    resized = image.convert("RGB").resize((size, size), resample=resample)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    mean_tensor = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean_tensor) / std_tensor


class PuzzleDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        records: Sequence[dict[str, Any]],
        *,
        tile_size: int,
        seed: int,
        training: bool,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.records = list(records)
        self.tile_size = tile_size
        self.seed = seed
        self.training = training
        self.transform = transform or (
            lambda image: pil_to_tensor(
                image,
                size=tile_size,
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            )
        )
        if tile_size < 16:
            raise ValueError("tile_size must be at least 16")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        path = (self.root / record["path"]).resolve()
        if self.root not in path.parents:
            raise ValueError(f"Image path escapes dataset root: {record['path']}")
        try:
            with Image.open(path) as image:
                tiles = split_tiles(image, self.tile_size)
        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(f"Unable to decode source image {record['path']}: {error}") from error
        if self.training:
            permutation = np.random.permutation(9)
        else:
            rng = np.random.default_rng(np.random.SeedSequence((self.seed, index)))
            permutation = rng.permutation(9)
        shuffled = [tiles[int(source_index)] for source_index in permutation]
        return {
            "tiles": torch.stack([self.transform(tile) for tile in shuffled]),
            "labels": torch.as_tensor(permutation.copy(), dtype=torch.long),
            "source_id": record["source_id"],
            "source_path": record["path"],
        }


def seed_worker(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
