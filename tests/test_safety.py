from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from spriteforge.backends.registry import create_backend
from spriteforge.config import Settings
from spriteforge.data import read_json
from spriteforge.datasets import check_manifest
from spriteforge.licenses import LicenseError, check_license, load_registry
from spriteforge.storage.images import ImageRejected, read_image
from spriteforge.storage.paths import UnsafePath, check_id, safe_join


@pytest.mark.parametrize("bad", [
    "../x", "..", "/etc/passwd", "a/../../b", "a\\b", "C:\\x", "", ".hidden", "a//b", "a\x00b"])
def test_path_traversal_is_refused(tmp_path: Path, bad: str) -> None:
    with pytest.raises(UnsafePath):
        safe_join(tmp_path, bad)
    with pytest.raises(UnsafePath):
        check_id(bad)


def test_symlinks_cannot_leave_the_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    try:
        (root / "link").symlink_to(tmp_path)
    except OSError:
        pytest.skip("symlinks need extra rights on this system")
    with pytest.raises(UnsafePath):
        safe_join(root, "link", "secret.txt")


def test_untrusted_images() -> None:
    with pytest.raises(ImageRejected):
        read_image(b"\x80\x04pickle")
    import numpy as np

    from spriteforge.storage.images import png_bytes

    with pytest.raises(ImageRejected, match="pixels"):
        read_image(png_bytes(np.zeros((20, 20, 4), np.uint8)), max_pixels=100)


def test_registry_is_valid_and_defaults_are_commercial() -> None:
    entries = {m["model_id"]: m for m in load_registry()}
    from spriteforge.backends.registry import BACKENDS

    for cls in BACKENDS.values():
        assert entries[cls.default_model]["license_status"] == "approved"
        assert entries[cls.default_model]["commercial_use"] is True


def test_strict_mode_blocks_risky_models(tmp_path: Path) -> None:
    for model in ("black-forest-labs/FLUX.1-dev", "Qwen/Qwen-Image-2.1", "someone/unknown"):
        with pytest.raises(LicenseError):
            check_license(model)
        with pytest.raises(LicenseError):
            create_backend("flux", Settings(home=tmp_path, strict_license_mode=True), model)
    assert check_license("someone/unknown", strict=False)["license"] == "unknown"


def test_calibration_invents_no_thresholds() -> None:
    for entry in read_json("benchmarks/calibration.json")["metrics"].values():
        assert entry["kind"] == "contract" or entry["threshold"] is None


def _manifest(folder: Path, **changes: object) -> Path:
    (folder / "a.png").write_bytes(b"data")
    entry = {
        "asset_id": "a", "file": "a.png", "sha256": hashlib.sha256(b"data").hexdigest(),
        "source": "own", "author": "me", "license": "CC0-1.0", "commercial_use": True,
        "derivatives": True, "training_allowed": True, "review_status": "approved", **changes}
    path = folder / "dataset_manifest.jsonl"
    path.write_text(json.dumps(entry) + "\n", "utf-8")
    return path


def test_dataset_rules(tmp_path: Path) -> None:
    assert check_manifest(_manifest(tmp_path))[1] == []
    for change in ({"review_status": "pending"}, {"license": "CC-BY-SA-3.0"}, {"sha256": "0" * 64},
                   {"training_allowed": False}, {"file": "../a.png"}, {"extra": 1}):
        assert check_manifest(_manifest(tmp_path, **change))[1], change
    assert check_manifest(_manifest(tmp_path, review_status="pending"), strict=False)[1] == []
