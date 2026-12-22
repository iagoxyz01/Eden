"""Seamless materials, seam repair for generated textures and numeric seam tests."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import parse_hex, ramp
from spriteforge.render.noise import fractal, periodic_noise

Rgb = NDArray[np.uint8]
MATERIAL_COLORS = {
    "grass": "#5a9e44", "dirt": "#94683f", "stone": "#868b98", "water": "#3f86c9",
    "sand": "#dbbd7c", "lava": "#d9532a", "snow": "#dfe9f3", "wood": "#a06c3c",
    "brick": "#a8503f",
}


def material_palette(material: str) -> list[str]:
    return ramp(MATERIAL_COLORS[material], 4, 0.55 if material in ("snow", "sand") else 0.75)


def material_texture(material: str, size: int, seed: int) -> Rgb:
    """Draw a material that wraps on both axes by construction."""
    rng = np.random.default_rng([seed, *material.encode()])
    level = np.full((size, size), 2)
    cells = max(2, size // 8)
    noise = fractal(size, size, cells, 2, rng)
    yy, xx = np.mgrid[0:size, 0:size]

    def stamp(points: list[tuple[int, int]], x: int, y: int, value: int) -> None:
        for dx, dy in points:
            level[(y + dy) % size, (x + dx) % size] = value

    area = size * size / 256
    if material == "grass":
        level[noise < 0.24] = 1
        for _ in range(round(area * 5)):
            x, y = rng.integers(0, size, 2)
            stamp([(0, 0), (0, -1), (2, 0), (2, -1)], x, y, 1)
            stamp([(1, -1), (1, -2)], x, y, 3)
    elif material in ("dirt", "sand"):
        if material == "dirt":
            level[noise < 0.17] = 1
        for _ in range(round(area * (5 if material == "dirt" else 6))):
            x, y = rng.integers(0, size, 2)
            stamp([(0, 0), (1, 0)], x, y, 3)
            stamp([(0, 1), (1, 1)], x, y, 1)
    elif material == "snow":
        level[noise > 0.45] = 3
        for _ in range(round(area * 2)):
            x, y = rng.integers(0, size, 2)
            stamp([(0, 0), (1, 0), (2, 1)], x, y, 1)
    elif material in ("water", "lava"):
        # Integer wave numbers keep both axes periodic.
        k = max(1, size // 16)
        phase = 2 * np.pi * yy / size
        wave = np.sin(2 * np.pi * (2 * k * yy) / size + 2.2 * np.sin(2 * np.pi * k * xx / size))
        ripple = wave + (periodic_noise(size, size, 4 * k, 4 * k, rng) - 0.5) * 1.6
        ripple += 0.2 * np.sin(phase)
        level = np.digitize(ripple, [-0.95, 0.72, 1.18])
        level = np.clip(level + 1, 1, 3)
        if material == "lava":
            crust = fractal(size, size, 2 * k, 2, rng)
            level = np.where(crust > 0.55, 0, level)
    elif material == "wood":
        plank = max(4, size // 4)
        level[noise > 0.66] = 1
        level[yy % plank == 0] = 3
        level[yy % plank == plank - 1] = 0
        for row in range(int(np.ceil(size / plank))):
            level[row * plank: (row + 1) * plank, int(rng.integers(0, size))] = 0
    elif material == "brick":
        bh = max(4, size // 4)
        bw = max(8, size // 2)
        shift = (yy // bh % 2) * (bw // 2)
        inside_x = (xx + shift) % bw
        shade = rng.integers(0, 3, (size // bh + 1, size // bw + 1))
        column = ((xx + shift) % size) // bw
        level = np.where(shade[yy // bh, column] == 0, 1, 2)
        level[yy % bh == 0] = 3
        level[(yy % bh == bh - 1) | (inside_x == bw - 1)] = 0
    elif material == "stone":
        # Wrapped Voronoi cells look like cobblestones.
        count = max(4, round(area * 4.5))
        side = max(2, round(count**0.5))
        grid = np.array([(i, j) for i in range(side) for j in range(side)], dtype=float)
        points = (grid + 0.5 + rng.uniform(-0.32, 0.32, grid.shape)) * size / side
        d = np.stack([
            np.hypot((xx - px + size / 2) % size - size / 2, (yy - py + size / 2) % size - size / 2)
            for px, py in points
        ])
        order = np.sort(d, axis=0)
        owner = d.argmin(0)
        level = np.where(rng.random(len(points))[owner] > 0.65, 1, 2)
        dy = (yy - points[owner, 1] + size / 2) % size - size / 2
        dx = (xx - points[owner, 0] + size / 2) % size - size / 2
        level[(dy + dx < -size / side * 0.42)] = 3
        level[order[1] - order[0] < max(1.2, size / 28)] = 0
    table = np.array([parse_hex(c) for c in material_palette(material)], dtype=np.uint8)
    return np.asarray(table[level])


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
