"""Alpha and edge cleanup for pixel art."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import parse_hex

Rgba = NDArray[np.uint8]
Mask = NDArray[np.bool_]


def shifted(mask: Mask, dy: int, dx: int) -> Mask:
    out = np.zeros_like(mask)
    h, w = mask.shape
    out[max(dy, 0): h + min(dy, 0), max(dx, 0): w + min(dx, 0)] = mask[
        max(-dy, 0): h + min(-dy, 0), max(-dx, 0): w + min(-dx, 0)]
    return out


def dilate(mask: Mask, times: int = 1) -> Mask:
    out = mask.copy()
    for _ in range(times):
        grown = out.copy()
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            grown |= shifted(out, dy, dx)
        out = grown
    return out


def inner_edge(mask: Mask) -> Mask:
    """Opaque pixels that touch a transparent pixel. The canvas border is not an edge."""
    padded = np.pad(mask, 1, mode="edge")
    solid = padded.copy()
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        solid &= np.roll(padded, (dy, dx), (0, 1))
    return np.asarray(mask & ~solid[1:-1, 1:-1])


def binary_alpha(image: Rgba, threshold: int = 128) -> Rgba:
    out = image.copy()
    solid = image[..., 3] >= threshold
    out[solid, 3] = 255
    out[~solid] = 0
    return out


def remove_specks(image: Rgba) -> Rgba:
    """Clear opaque pixels with no opaque 8-neighbour."""
    solid = image[..., 3] > 0
    near = np.zeros(solid.shape, dtype=int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                near += shifted(solid, dy, dx)
    out = image.copy()
    out[solid & (near == 0)] = 0
    return out


def redraw_outline(image: Rgba, colour: str) -> Rgba:
    out = image.copy()
    out[inner_edge(image[..., 3] > 0), :3] = parse_hex(colour)
    return out


def key_background(image: NDArray[np.uint8], tolerance: float = 38.0) -> Mask:
    """Foreground mask of an RGB image on a plain background, by flood fill from the border."""
    rgb = image[..., :3].astype(np.float64)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    similar = np.linalg.norm(rgb - np.median(border, axis=0), axis=-1) < tolerance
    seed = np.zeros(similar.shape, dtype=bool)
    seed[[0, -1]], seed[:, [0, -1]] = similar[[0, -1]], similar[:, [0, -1]]
    while True:
        grown = seed.copy()
        for axis in (0, 1):  # sweeping both ways converges in a few passes
            for flip in (False, True):
                g = np.flip(grown, axis) if flip else grown
                s = np.flip(similar, axis) if flip else similar
                g, s = (g, s) if axis == 0 else (g.T, s.T)
                for i in range(1, g.shape[0]):
                    g[i] |= g[i - 1] & s[i]
        if np.array_equal(grown, seed):
            return ~seed
        seed = grown
