"""The deterministic pixel-art chain applied to every backend's output."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.cleanup import binary_alpha, redraw_outline, remove_specks
from spriteforge.pixel.grid import dominant_resize, nearest_resize
from spriteforge.pixel.palette import palette_array
from spriteforge.pixel.quantize import Space, nearest_index, quantize

Rgba = NDArray[np.uint8]


def pixelize(
    image: Rgba, width: int, height: int, palette: list[str], *, space: Space = "oklab",
    outline: str | None = None, cleanup: bool = True,
) -> Rgba:
    """Large RGBA image in, native-resolution sprite with binary alpha out.

    Quantising happens before shrinking, so no intermediate colour is ever invented.
    """
    h, w = image.shape[:2]
    solid = binary_alpha(image)
    if h % height == 0 and w % width == 0 and (h, w) != (height, width):
        labels = np.full((h, w), -1, dtype=np.int64)
        visible = solid[..., 3] > 0
        if visible.any():
            labels[visible] = nearest_index(solid[visible][:, :3], palette, space)
        small = dominant_resize(labels, width, height)
        out = np.zeros((height, width, 4), dtype=np.uint8)
        on = small >= 0
        out[on, :3] = palette_array(palette)[small[on]]
        out[on, 3] = 255
    else:
        out = quantize(nearest_resize(solid, width, height), palette, space)
    if cleanup:
        out = remove_specks(out)
    if outline:
        out = redraw_outline(out, outline)
    return out
