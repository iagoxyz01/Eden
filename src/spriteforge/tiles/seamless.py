"""Seamless materials, seam repair for generated textures and numeric seam tests."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from spriteforge.tiles.ground import GROUND, PALETTES, ground

Rgb = NDArray[np.uint8]
MATERIAL_COLORS = {name: tones[GROUND] for name, tones in PALETTES.items()}


def material_texture(material: str, size: int, seed: int) -> Rgb:
    """Draw a material that wraps on both axes by construction."""
    return ground(material, size, seed)


def make_seamless(image: Rgb, blend: float = 0.25) -> Rgb:
    """Cross-fade a generated texture with its half-offset copy so that its edges wrap."""
    h, w = image.shape[:2]
    out = image.astype(np.float64)
    for axis, n in ((1, w), (0, h)):
        band = max(1, int(n * blend))
        dist = np.minimum(np.arange(n), np.arange(n)[::-1])
        keep = np.clip(dist / band, 0, 1)
        keep = keep * keep * (3 - 2 * keep)
        shape = [1] * out.ndim
        shape[axis] = n
        keep = keep.reshape(shape)
        out = out * keep + np.roll(out, n // 2, axis) * (1 - keep)
    return np.asarray(np.rint(out), dtype=np.uint8)


def seam_error(tile: NDArray[np.uint8], axis: int) -> float:
    """Excess step across the wrapped edge, compared with the steps inside the tile (0..1).

    A seamless texture still changes between its last and first line, so the baseline is the
    95th percentile of the interior steps. 0 means that the seam is not a visible outlier.
    """
    data = tile.astype(np.float64) / 255
    if data.shape[axis] < 3:
        return 0.0
    other = tuple(i for i in range(data.ndim) if i != axis)
    interior = np.abs(np.diff(data, axis=axis)).mean(other)
    first, last = np.take(data, 0, axis), np.take(data, -1, axis)
    return max(0.0, float(np.abs(first - last).mean() - np.percentile(interior, 95)))


def corner_error(tile: NDArray[np.uint8]) -> float:
    """Largest seam error over the 2x2 corner windows of the wrapped tile."""
    data = tile.astype(np.float64) / 255
    rolled = np.roll(data, (data.shape[0] // 2, data.shape[1] // 2), (0, 1))
    cy, cx = data.shape[0] // 2, data.shape[1] // 2

    def spread(y: int, x: int) -> float:
        window = rolled[y - 1: y + 1, x - 1: x + 1].reshape(4, -1)
        return float((window.max(0) - window.min(0)).mean())

    inside = [
        spread(y, x) for y in range(1, data.shape[0]) for x in range(1, data.shape[1])
        if y != cy and x != cx  # the seam lines themselves are not a fair baseline
    ]
    return max(0.0, spread(cy, cx) - max(inside))
