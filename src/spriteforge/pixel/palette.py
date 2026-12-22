"""Palette extraction, reduction and violation checks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import oklab_to_rgb, parse_hex, rgb_to_oklab, to_hex


def palette_array(colors: list[str]) -> NDArray[np.uint8]:
    return np.array([parse_hex(c) for c in colors], dtype=np.uint8).reshape(-1, 3)


def opaque_colors(images: list[NDArray[np.uint8]]) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    pixels = np.concatenate([im[im[..., 3] > 0][:, :3] for im in images])
    if not len(pixels):
        return np.zeros((0, 3), np.uint8), np.zeros(0, np.int64)
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    return colors, counts


def extract_palette(images: list[NDArray[np.uint8]], max_colors: int) -> list[str]:
    """Deterministic weighted k-means in OKLab, seeded by farthest-point sampling."""
    colors, counts = opaque_colors(images)
    if len(colors) <= max_colors:
        order = np.argsort(-counts, kind="stable")
        return [to_hex(colors[i]) for i in order]
    # Coarse bins bound the cost for photographic input.
    keys = (colors >> 3).astype(np.int64) @ np.array([1024, 32, 1])
    _, inverse = np.unique(keys, return_inverse=True)
    weight = np.bincount(inverse, counts).astype(np.float64)
    lab = rgb_to_oklab(colors)
    points = np.stack([np.bincount(inverse, counts * lab[:, i]) for i in range(3)], 1)
    points = points.astype(np.float64) / weight[:, None]
    centers = [points[int(weight.argmax())]]
    dist = ((points - centers[0]) ** 2).sum(1)
    for _ in range(min(max_colors, len(points)) - 1):
        centers.append(points[int((dist * np.sqrt(weight)).argmax())])
        dist = np.minimum(dist, ((points - centers[-1]) ** 2).sum(1))
    center = np.array(centers)
    for _ in range(12):
        owner = ((points[:, None] - center[None]) ** 2).sum(-1).argmin(1)
        for k in range(len(center)):
            mine = owner == k
            if mine.any():
                center[k] = np.average(points[mine], axis=0, weights=weight[mine])
    return list(dict.fromkeys(to_hex(c) for c in oklab_to_rgb(center)))


def reduce_palette(colors: list[str], max_colors: int) -> list[str]:
    """Merge the closest pair, keeping the earlier colour, until the palette fits."""
    out = list(dict.fromkeys(colors))
    while len(out) > max_colors:
        lab = rgb_to_oklab(palette_array(out))
        dist = ((lab[:, None] - lab[None]) ** 2).sum(-1)
        dist[np.tril_indices(len(out))] = np.inf
        _, j = np.unravel_index(int(dist.argmin()), dist.shape)
        out.pop(int(j))
    return out


def violation_rate(image: NDArray[np.uint8], colors: list[str]) -> float:
    """Share of opaque pixels whose colour is not in the palette."""
    pixels = image[image[..., 3] > 0][:, :3].astype(np.int64)
    if not len(pixels):
        return 0.0
    code = pixels @ np.array([65536, 256, 1])
    allowed = palette_array(colors).astype(np.int64) @ np.array([65536, 256, 1])
    return float((~np.isin(code, allowed)).mean())


def coverage(images: list[NDArray[np.uint8]], colors: list[str]) -> float:
    """Share of the palette that is actually used."""
    if not colors:
        return 0.0
    used, _ = opaque_colors(images)
    return len({to_hex(c) for c in used} & set(colors)) / len(colors)
