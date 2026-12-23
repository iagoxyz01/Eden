from __future__ import annotations

from typing import ClassVar

from spriteforge.adapters.base import Adapter
from spriteforge.compiler.bundle import Bundle


class GenericAdapter(Adapter):
    """The bundle as it is, for engines that read JSON."""

    name: ClassVar[str] = "generic"
    title: ClassVar[str] = "Pacote neutro (PNG + JSON)"
    verified: ClassVar[str] = "Lido e jogado pelo motor de teste deste projeto."

    def export(self, bundle: Bundle) -> dict[str, bytes]:
        root = f"characters/{bundle.manifest.character_id}"
        return {f"{root}/{path}": data for path, data in bundle.files.items()}
