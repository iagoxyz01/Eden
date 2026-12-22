from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass
class ControlNetConditioner:
    """Any ControlNet checkpoint and the control image it expects."""

    model_id: str
    image: Image.Image
    scale: float = 0.6
