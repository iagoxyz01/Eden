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


def waist_of(
    up: np.ndarray, side: np.ndarray, belt: np.ndarray, beyond: float = 0,
) -> tuple[np.ndarray, float] | None:
    """How far up the sash is at each distance from the spine, and how wide it is.

    Under a big belly it slopes. All three are pictures of the same size, ``belt`` a mask.
    Its hanging ends do not count. ``beyond`` is how far the slope goes on past the seen part.
    """
    across, high = side[belt], up[belt]
    if len(across) < 60:
        return None
    first, last = (float(v) for v in np.quantile(across, (0.03, 0.97)))
    if last - first < 1e-3:
        return None
    share = np.clip((across - first) / (last - first) * 8, 0, 7.999).astype(int)
    spots = [(float(np.median(across[share == i])), float(np.quantile(high[share == i], 0.8)))
             for i in range(8) if (share == i).sum() >= 8]
    if len(spots) < 4:
        return None
    x, y = np.array(spots).T
    # The middle slope of all pairs, so that one odd spot does not turn the line.
    slopes = [(y[j] - y[i]) / (x[j] - x[i])
              for j in range(len(x)) for i in range(j) if x[j] > x[i] + 1e-6]
    if not slopes:
        return None
    slope = float(np.median(slopes))
    line = np.median(y - slope * x) + slope * np.clip(side, first - beyond, last + beyond)
    return np.asarray(line), last - first
