from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

OXFORD_PETS_IMAGES_URL = "https://thor.robots.ox.ac.uk/pets/images.tar.gz"
OXFORD_PETS_DATASET_PAGE = "https://www.robots.ox.ac.uk/~vgg/data/pets/"


def _safe_extract_tar(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive.getmembers():
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive member path: {member.name}")
            target = (root / Path(*relative.parts)).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Archive member escapes extraction directory: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported non-file archive member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite existing file: {target}")
            source = archive.extractfile(member)
            if source is None:
                raise OSError(f"Could not read archive member: {member.name}")
            with source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def download_oxford_pets(destination: str | Path) -> Path:
    """Download and safely extract the official Oxford-IIIT Pet image archive."""
    destination_path = Path(destination).expanduser().resolve()
    image_dir = destination_path / "images"
    if image_dir.is_dir() and any(image_dir.iterdir()):
        raise FileExistsError(
            f"Dataset images already exist at {image_dir}; refusing to overwrite them"
        )
    destination_path.mkdir(parents=True, exist_ok=True)
    archive_path = destination_path / "images.tar.gz"
    if not archive_path.is_file():
        handle, partial_name = tempfile.mkstemp(
            prefix="oxford-pets-", suffix=".part", dir=destination_path
        )
        try:
            with os.fdopen(handle, "wb") as output, urlopen(
                OXFORD_PETS_IMAGES_URL, timeout=60
            ) as response:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
            os.replace(partial_name, archive_path)
        except Exception:
            if os.path.exists(partial_name):
                os.unlink(partial_name)
            raise
    _safe_extract_tar(archive_path, destination_path)
    if not image_dir.is_dir() or not any(image_dir.iterdir()):
        raise RuntimeError(f"Archive extraction completed but {image_dir} is empty")
    return image_dir
