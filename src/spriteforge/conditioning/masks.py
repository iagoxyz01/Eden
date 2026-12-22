from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from spriteforge.pixel.cleanup import dilate


@dataclass
class MaskConditioner:
    """White pixels may change; black pixels must be kept."""

    image: Image.Image

    @classmethod
    def from_mask(
        cls, mask: NDArray[np.bool_], width: int, height: int, grow: int = 1
    ) -> MaskConditioner:
        grown = dilate(mask, grow).astype(np.uint8) * 255
        return cls(Image.fromarray(grown).resize((width, height), Image.Resampling.NEAREST))
