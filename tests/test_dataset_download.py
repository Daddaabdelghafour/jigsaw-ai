import io
import tarfile

import pytest

from jigsaw_ai.dataset_download import _safe_extract_tar


def test_safe_extract_rejects_parent_traversal(tmp_path):
    archive_path = tmp_path / "unsafe.tar.gz"
    payload = b"should not be written"
    with tarfile.open(archive_path, "w:gz") as archive:
        info = tarfile.TarInfo("../outside.txt")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="Unsafe archive"):
        _safe_extract_tar(archive_path, tmp_path / "extracted")
    assert not (tmp_path / "outside.txt").exists()
