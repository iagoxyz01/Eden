from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass
class ReferenceConditioner:
    """Approved images that show who the character is."""

    images: list[Image.Image]
    scale: float = 0.6
