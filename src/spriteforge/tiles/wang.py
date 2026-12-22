"""Corner Wang tiles: 16 tiles indexed by which corners hold the upper terrain."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# bit: NW=1, NE=2, SW=4, SE=8
CORNERS = {"NW": 1, "NE": 2, "SW": 4, "SE": 8}


def wang_mask(index: int, size: int, wobble: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Coverage of the upper terrain.

    The value on an edge depends only on that edge's two corners plus noise shared by every
    tile, so two tiles with equal corners always line up.
    """
    c = [float(bool(index & bit)) for bit in CORNERS.values()]
    u = (np.arange(size) + 0.5) / size
    x, y = np.meshgrid(u, u)
    field = (c[0] * (1 - x) + c[1] * x) * (1 - y) + (c[2] * (1 - x) + c[3] * x) * y
    if index in (6, 9):  # opposite corners: join them, instead of leaving specks at the saddle
        field += 0.3 * np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
    return np.asarray(field + (wobble - 0.5) * 0.3 > 0.5)


def wang_neighbours_match(left: int, right: int) -> bool:
    """True when ``right`` may sit to the right of ``left``."""
    return bool(left & 2) == bool(right & 1) and bool(left & 8) == bool(right & 4)
