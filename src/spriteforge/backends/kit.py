"""The painted fighter that comes with the program. No model runs."""

from __future__ import annotations

from typing import ClassVar

from PIL import Image

from spriteforge.backends.base import BackendRequest, BackendUnavailable, GenerationBackend
from spriteforge.fighter.kit import FOLDER
from spriteforge.fighter.physique import DEFAULT


class KitBackend(GenerationBackend):
    name: ClassVar[str] = "kit"
    neural: ClassVar[bool] = False
    default_model: ClassVar[str] = "spriteforge/fighter-kit"
    capabilities: ClassVar[frozenset[str]] = frozenset({"fighter", "overworld"})

    def availability(self) -> tuple[bool, str]:
        return (FOLDER / DEFAULT / "poses.json").is_file(), "ready (painted fighters, any colours)"

    def generate(self, request: BackendRequest) -> Image.Image:
        raise BackendUnavailable("the kit only makes fighters")
