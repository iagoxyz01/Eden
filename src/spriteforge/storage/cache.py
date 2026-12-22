"""Content-addressed cache for expensive backend images."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from spriteforge import __version__
from spriteforge.domain.base import sha256_json
from spriteforge.storage.images import Rgba, png_bytes, read_image


def cache_key(**parts: Any) -> str:
    """Hash of everything that can change the pixels, including the software version."""
    return sha256_json({"software": __version__, **parts})


class ImageCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache keys are SHA-256 hex digests")
        return self.root / key[:2] / f"{key}.png"

    def get(self, key: str) -> Rgba | None:
        path = self._path(key)
        return read_image(path) if path.is_file() else None

    def put(self, key: str, image: Rgba) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        partial.write_bytes(png_bytes(image))
        os.replace(partial, path)  # readers never see a half-written file
