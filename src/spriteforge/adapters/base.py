from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from spriteforge.compiler.bundle import Bundle


class Adapter(ABC):
    name: ClassVar[str]
    title: ClassVar[str]
    verified: ClassVar[str] = ""  # how it was tested, shown to the user

    @abstractmethod
    def export(self, bundle: Bundle) -> dict[str, bytes]:
        """Path inside the game project -> content. The bundle is already checked."""
