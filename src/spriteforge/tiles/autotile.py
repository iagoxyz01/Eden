"""Blob autotiles: 47 tiles chosen by an 8-neighbour bitmask."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

BITS = {"N": 1, "NE": 2, "E": 4, "SE": 8, "S": 16, "SW": 32, "W": 64, "NW": 128}
_CORNER_NEEDS = {"NE": ("N", "E"), "SE": ("S", "E"), "SW": ("S", "W"), "NW": ("N", "W")}


def reduce_mask(mask: int) -> int:
    """Drop corner bits that have no visible effect because a side next to them is missing."""
    for corner, sides in _CORNER_NEEDS.items():
        if any(not mask & BITS[s] for s in sides):
            mask &= ~BITS[corner]
    return mask


BLOB_MASKS = sorted({reduce_mask(m) for m in range(256)})
MASK_TO_TILE = {m: BLOB_MASKS.index(reduce_mask(m)) for m in range(256)}


def neighbour_mask(cells: NDArray[np.bool_], y: int, x: int) -> int:
    """Bitmask for one map cell. Cells outside the map count as empty."""
    offsets = {
        "N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1),
        "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1),
    }
    mask = 0
    for name, (dy, dx) in offsets.items():
        ny, nx = y + dy, x + dx
        if 0 <= ny < cells.shape[0] and 0 <= nx < cells.shape[1] and cells[ny, nx]:
            mask |= BITS[name]
    return mask


def blob_mask(mask: int, size: int, wobble: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Coverage of the terrain for a reduced mask.

    Distances are measured to the missing neighbours, so the inset at a shared edge is the
    same seen from both tiles.
    """
    u = np.arange(size) + 0.5
    x, y = np.meshgrid(u, u)
    dist = np.full((size, size), float(size))
    missing = {k: not mask & bit for k, bit in BITS.items()}
    sides = {"N": y, "S": size - y, "W": x, "E": size - x}
    for name, d in sides.items():
        if missing[name]:
            dist = np.minimum(dist, d)
    for corner, (a, b) in _CORNER_NEEDS.items():
        if missing[corner] and not missing[a] and not missing[b]:
            dist = np.minimum(dist, np.hypot(sides[a], sides[b]))
        elif missing[a] and missing[b]:  # round the outer corner
            r = size * 0.42
            da, db = np.maximum(r - sides[a], 0), np.maximum(r - sides[b], 0)
            dist = np.where((da > 0) & (db > 0), np.minimum(dist, r - np.hypot(da, db)), dist)
    inset = size * 0.14
    # The wobble fades out at the tile border, where neighbouring tiles must agree.
    border = np.minimum(np.minimum(x, size - x), np.minimum(y, size - y))
    calm = np.clip(border / (size * 0.18), 0, 1)
    return np.asarray(dist + (wobble - 0.5) * size * 0.16 * calm > inset)
