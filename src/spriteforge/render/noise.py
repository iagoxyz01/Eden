"""Tileable value noise."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def periodic_noise(
    width: int, height: int, cells_x: int, cells_y: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Smooth noise in 0..1 that wraps on both axes."""
    lattice = rng.random((cells_y, cells_x))
    fx = (np.arange(width) + 0.5) / width * cells_x
    fy = (np.arange(height) + 0.5) / height * cells_y
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - x0, fy - y0
    tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
    x1, y1 = (x0 + 1) % cells_x, (y0 + 1) % cells_y
    x0, y0 = x0 % cells_x, y0 % cells_y
    top = lattice[y0][:, x0] * (1 - tx) + lattice[y0][:, x1] * tx
    bottom = lattice[y1][:, x0] * (1 - tx) + lattice[y1][:, x1] * tx
    return np.asarray(top * (1 - ty[:, None]) + bottom * ty[:, None], dtype=np.float64)


def fractal(
    width: int, height: int, cells: int, octaves: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    total = np.zeros((height, width))
    weight = 1.0
    norm = 0.0
    for o in range(octaves):
        c = cells * 2**o
        total += weight * periodic_noise(width, height, c, c, rng)
        norm += weight
        weight *= 0.5
    total /= norm
    low, high = total.min(), total.max()
    return np.asarray((total - low) / max(high - low, 1e-9))
