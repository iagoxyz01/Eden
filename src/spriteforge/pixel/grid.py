"""Resizing that never blends colours."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Rgba = NDArray[np.uint8]
GRID_SIZES = (16, 24, 32, 48, 64, 128)


def nearest_resize(image: Rgba, width: int, height: int) -> Rgba:
    """Nearest-neighbour sampling at the centre of each destination pixel."""
    h, w = image.shape[:2]
    ys = np.minimum(((np.arange(height) + 0.5) * h / height).astype(int), h - 1)
    xs = np.minimum(((np.arange(width) + 0.5) * w / width).astype(int), w - 1)
    return np.asarray(image[ys][:, xs])


def dominant_resize(labels: NDArray[np.int64], width: int, height: int) -> NDArray[np.int64]:
    """Shrink a palette-index image by majority vote. Index -1 means transparent.

    A vote is steadier than single-sample nearest when the source has fine generated detail,
    and it still cannot create a colour that is not in the palette.
    """
    h, w = labels.shape
    if h % height or w % width:
        raise ValueError("source size must be a multiple of the target size")
    fy, fx = h // height, w // width
    cells = labels.reshape(height, fy, width, fx).swapaxes(1, 2).reshape(height * width, -1)
    count = int(labels.max()) + 2
    votes = np.zeros((height * width, count), dtype=np.int64)
    np.add.at(votes, (np.arange(height * width)[:, None], cells + 1), 1)
    solid = votes[:, 1:].sum(1) * 2 >= fy * fx
    best = votes[:, 1:].argmax(1) if count > 1 else np.zeros(height * width, dtype=np.int64)
    return np.asarray(np.where(solid, best, -1).reshape(height, width))


def detect_scale(image: Rgba) -> int:
    """Largest integer upscale factor already present in the image; 1 means native pixels."""
    h, w = image.shape[:2]
    for factor in range(min(h, w), 1, -1):
        if h % factor or w % factor:
            continue
        small = image[::factor, ::factor]
        if np.array_equal(np.repeat(np.repeat(small, factor, 0), factor, 1), image):
            return factor
    return 1
