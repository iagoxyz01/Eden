"""The painted fighter that comes with the program. No model runs."""

from __future__ import annotations

from typing import ClassVar

from PIL import Image

from spriteforge.backends.base import BackendRequest, BackendUnavailable, GenerationBackend
from spriteforge.fighter.kit import FOLDER


class KitBackend(GenerationBackend):
    name: ClassVar[str] = "kit"
    neural: ClassVar[bool] = False
    default_model: ClassVar[str] = "spriteforge/fighter-kit"
    capabilities: ClassVar[frozenset[str]] = frozenset({"fighter"})

    def availability(self) -> tuple[bool, str]:
        return (FOLDER / "poses.json").is_file(), "ready (one painted fighter, any colours)"

    def generate(self, request: BackendRequest) -> Image.Image:
        raise BackendUnavailable("the kit only makes fighters")
