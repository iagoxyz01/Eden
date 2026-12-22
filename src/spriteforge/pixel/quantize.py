"""Map pixels to a fixed palette."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import rgb_to_oklab
from spriteforge.pixel.palette import palette_array

Space = Literal["oklab", "rgb"]


def nearest_index(
    rgb: NDArray[np.uint8], colors: list[str], space: Space = "oklab"
) -> NDArray[np.int64]:
    if not colors:
        raise ValueError("palette is empty")
    table = palette_array(colors)
    flat = rgb.reshape(-1, 3)
    unique, inverse = np.unique(flat, axis=0, return_inverse=True)
    if space == "oklab":
        a, b = rgb_to_oklab(unique), rgb_to_oklab(table)
    else:
        a, b = unique.astype(np.float64), table.astype(np.float64)
    best = np.concatenate([
        ((part[:, None] - b[None]) ** 2).sum(-1).argmin(1)
        for part in np.array_split(a, max(1, len(a) // 4096))
    ])
    return np.asarray(best[inverse.reshape(-1)].reshape(rgb.shape[:-1]))


def quantize(
    image: NDArray[np.uint8], colors: list[str], space: Space = "oklab"
) -> NDArray[np.uint8]:
    """Snap the colour of every visible pixel to the palette. Alpha is left alone."""
    out = image.copy()
    visible = image[..., 3] > 0
    if visible.any():
        index = nearest_index(image[visible][:, :3], colors, space)
        out[visible, :3] = palette_array(colors)[index]
    out[~visible] = 0
    return out
