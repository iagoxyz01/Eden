"""Masks that grow, shrink and close. The time does not depend on how far, unlike a rank filter."""
from __future__ import annotations

import numpy as np

Mask = np.ndarray


def _count(mask: Mask, side: int) -> np.ndarray:
    """How many pixels of the mask are in the square around each pixel. The border goes on outside."""
    half = side // 2
    total = np.pad(mask, half, mode="edge").astype(np.int32).cumsum(0).cumsum(1)
    total = np.pad(total, ((1, 0), (1, 0)))
    rows = total[side:] - total[:-side]
    return np.asarray(rows[:, side:] - rows[:, :-side])


def odd(size: float) -> int:
    return max(3, int(size) | 1)


def grow(mask: Mask, side: int) -> Mask:
    """The mask and all within a square of ``side``, an odd number."""
    return np.asarray(_count(mask, side) > 0)


def shrink(mask: Mask, side: int) -> Mask:
    return np.asarray(_count(mask, side) == side * side)


def closed(mask: Mask, side: int) -> Mask:
    """The mask with its gaps and notches filled."""
    return shrink(grow(np.pad(mask, side), side), side)[side:-side, side:-side]
