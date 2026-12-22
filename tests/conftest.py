from __future__ import annotations

from pathlib import Path

import pytest

from spriteforge.config import Settings
from spriteforge.engine import SpriteForge


@pytest.fixture
def forge(tmp_path: Path) -> SpriteForge:
    return SpriteForge(Settings(home=tmp_path / "ws", strict_license_mode=True))


@pytest.fixture
def knight(forge: SpriteForge) -> str:
    spec, _ = forge.create_character(
        "cavaleiro com capa vermelha", character_id="knight", seed=7, width=48, height=48)
    return spec.id
