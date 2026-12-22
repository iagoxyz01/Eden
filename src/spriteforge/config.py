"""Settings from SPRITEFORGE_* environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes", "on", "sim")


def _home() -> Path:
    return Path(os.environ.get("SPRITEFORGE_HOME", "spriteforge_data")).expanduser().resolve()


@dataclass
class Settings:
    home: Path = field(default_factory=_home)
    strict_license_mode: bool = field(
        default_factory=lambda: _flag("SPRITEFORGE_STRICT_LICENSE", True))
    allow_downloads: bool = field(
        default_factory=lambda: _flag("SPRITEFORGE_ALLOW_DOWNLOADS", False))
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 4096 * 4096
