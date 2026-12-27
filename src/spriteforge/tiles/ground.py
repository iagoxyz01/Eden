"""Pixel-art ground seen from above: calm areas, small hand-placed details, and real edges.

Every material is a level map over a short palette written by hand, darkest first. The level maps
wrap on both axes. ``edge`` draws where one ground ends and another begins: blades of grass that
hang over, a stone lip with its wall, or the wet bank of a pond.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import parse_hex

Levels = NDArray[np.int64]
Mask = NDArray[np.bool_]
Rgb = NDArray[np.uint8]
Stamp = tuple[str, ...]

# Six tones: wall/outline, shadow, low, ground, light, glint.
PALETTES: dict[str, tuple[str, str, str, str, str, str]] = {
    "grass": ("#22483f", "#2f6a45", "#4a9049", "#5ca24c", "#7cbd54", "#b2dc6c"),
    "lawn": ("#22483f", "#2f7048", "#4c9a4c", "#5aa84f", "#74bc58", "#a6d86c"),
    "leaves": ("#43283a", "#6f3d39", "#94573a", "#ab6c3f", "#cf8d44", "#efc05c"),
    "dirt": ("#4c3140", "#7a5243", "#a27450", "#b3855b", "#c99e6e", "#e2c08c"),
    "soil": ("#33222f", "#4d3238", "#6b4540", "#80554a", "#99695a", "#b88870"),
    "sand": ("#8a5f4d", "#bd8f62", "#dcb877", "#e8c988", "#f3dca2", "#fff1c6"),
    "snow": ("#5f7aa6", "#93b2d4", "#cfe0f0", "#e4eff8", "#f6fbff", "#ffffff"),
    "ice": ("#3f6c9c", "#6ba4cb", "#96cbe4", "#aedcee", "#cfeff7", "#ffffff"),
    "stone": ("#3a3c52", "#565a72", "#7b8096", "#8d92a6", "#a6abbb", "#c8ccd6"),
    "path": ("#4a4152", "#72687a", "#a1968f", "#b5aa9d", "#cbc1b0", "#e6dec9"),
    "floor": ("#26283c", "#3b3f58", "#565b77", "#646a86", "#7b819b", "#a0a6ba"),
    "asphalt": ("#24252f", "#33353f", "#454852", "#4d505a", "#5b5e68", "#e9dfb8"),
    "wood": ("#4a2c33", "#734636", "#a0693f", "#b47a48", "#ca935a", "#e4b57a"),
    "brick": ("#4a2838", "#74393f", "#a4513f", "#b9614a", "#cf7a5c", "#e79e7c"),
    "water": ("#274b86", "#3069ab", "#3c86c4", "#479ad0", "#7cc4e4", "#e2f8fb"),
    "lava": ("#3a1c30", "#7a2230", "#c93f2c", "#ea6a2c", "#f9a53a", "#ffe682"),
    "mud": ("#33242a", "#4a3434", "#60453d", "#6f5146", "#876657", "#b0917c"),
    "swamp": ("#25352f", "#33503c", "#4a6b3e", "#5b7d42", "#86a24c", "#c3d678"),
    "moss": ("#2c3a3c", "#46585a", "#69787a", "#7b8a88", "#6fa04c", "#a2cc62"),
    "gloom": ("#241c3c", "#352c58", "#463d70", "#524a80", "#7466a4", "#b79be0"),
    "marble": ("#4a4c68", "#8a8ca8", "#5d6080", "#dcdce8", "#f0f0f8", "#ffffff"),
    "tiles": ("#5a86a4", "#8fb4c8", "#c4dde6", "#dcecf0", "#f0f9fa", "#ffffff"),
    "carpet": ("#4c1830", "#701f38", "#92293f", "#a83244", "#c9503f", "#f0c050"),
    "metal": ("#272c3c", "#454d62", "#66708a", "#76819a", "#97a3b8", "#c8d2e0"),
    "cloud": ("#6f8fc4", "#a3bfe6", "#d2e2f6", "#e8f1fc", "#f8fbff", "#ffffff"),
    "cracked": ("#5c3a34", "#8a5640", "#c08a5c", "#d09c68", "#e0b27e", "#f0cc9c"),
    "ash": ("#1e1a24", "#322c38", "#484250", "#544e5c", "#6c6674", "#e8703a"),
    "gravel": ("#4a4850", "#6a6870", "#8c8a90", "#a09ea2", "#bab8ba", "#dcdad8"),
    "crystal": ("#2c1c54", "#4a2f86", "#6a48b4", "#8462cc", "#ac8ce8", "#f0e0ff"),
    "candy": ("#a84a7c", "#d870a0", "#f0a0c4", "#f8b8d4", "#fcd4e4", "#fff4c0"),
    "tatami": ("#4a4a30", "#707038", "#a8a858", "#b8b868", "#ccca80", "#e4e0a4"),
    "hexes": ("#141a2c", "#22304c", "#2e4064", "#38507a", "#4a90c0", "#8af0f8"),
    "bones": ("#2c2430", "#483c48", "#645660", "#74666c", "#c8bca4", "#f0e8d0"),
    "flowers": ("#22483f", "#2f6a45", "#4a9049", "#5ca24c", "#f07a9c", "#ffe48a"),
    "circuit": ("#0c2a28", "#124038", "#185448", "#1c6052", "#3ac08a", "#f0d85a"),
    "gold": ("#6a3c24", "#a4662c", "#d8983a", "#ecb44a", "#f8d06c", "#fff4b8"),
    "coral": ("#6a2f58", "#a04a74", "#d07090", "#e48aa0", "#f4b0b4", "#fff0dc"),
    "blood": ("#38060f", "#5c0c1c", "#8c1428", "#a41c30", "#d04050", "#f8a0a0"),
    "acid": ("#1c4420", "#2c6c24", "#50a42c", "#64bc34", "#98e04c", "#e8fc98"),
}
GROUND = 3

_TUFT: tuple[Stamp, ...] = (
    ("4.4", "141", ".1."), (".4.", "414", "111"), ("4..4", "1441", ".11."))
_BLADE: tuple[Stamp, ...] = (("4", "1"), ("2", "2"), ("4.", "24"))
_PEBBLE: tuple[Stamp, ...] = ((".44.", "4332", ".11."), ("44", "21"), ("452", "111"))
_GRAIN: tuple[Stamp, ...] = (("4",), ("2",), ("22",), ("44",))
_LEAF: tuple[Stamp, ...] = (("44", "14"), ("5.", "41"), ("22", "12"), ("4.4", "141"))
_BONE: tuple[Stamp, ...] = (
    (".55..55.", "5444445.", ".5111.55"), (".555.", "51515", "55455", ".5.5."), ("55..", ".45.", "..55"))
_BLOOM: tuple[Stamp, ...] = ((".4.", "454", ".4.", ".1."), ("44", "44", "1."), ("5.", "11"))
_TUFT_LOW: tuple[Stamp, ...] = (("2.2", "121", ".1."),)
_BLADE_LOW: tuple[Stamp, ...] = (("2", "1"),)
_SPARK: tuple[Stamp, ...] = ((".5.", "555", ".5."), ("5",))


def _stamp(level: Levels, art: Stamp, x: int, y: int) -> None:
    size = level.shape[0]
    for dy, row in enumerate(art):
        for dx, mark in enumerate(row):
            if mark != ".":
                level[(y + dy) % size, (x + dx) % size] = int(mark)


def _scatter(
    level: Levels, rng: np.random.Generator, arts: tuple[Stamp, ...], per_16: float, apart: float,
    taken: list[tuple[int, int]],
) -> None:
    """Place details at random but never crowded, measured across the wrapped edges."""
    size = level.shape[0]
    for _ in range(max(1, round(per_16 * size * size / 256))):
        for _attempt in range(12):
            x, y = (int(v) for v in rng.integers(0, size, 2))
            gaps = [np.hypot((x - a + size / 2) % size - size / 2, (y - b + size / 2) % size - size / 2)
                    for a, b in taken]
            if not gaps or min(gaps) >= apart:
                _stamp(level, arts[int(rng.integers(len(arts)))], x, y)
                taken.append((x, y))
                break


def _soft(kind: str) -> Callable[[int, np.random.Generator], Levels]:
    """Grounds without a structure: an even tone and details, since a patch would show as a grid."""
    details: dict[str, list[tuple[tuple[Stamp, ...], float, float]]] = {
        "grass": [(_TUFT, 0.8, 9), (_BLADE, 3.4, 4)],
        "leaves": [(_LEAF, 6.0, 3.4)],
        "dirt": [(_PEBBLE, 0.5, 11), (_GRAIN, 4.5, 4)],
        "sand": [(_PEBBLE[1:2], 0.25, 12), (_GRAIN, 3.0, 4)],
        "gloom": [(_TUFT, 0.9, 8), (_BLADE, 3.0, 4), (_SPARK[1:], 0.4, 11)],
        "gravel": [(_PEBBLE, 11.0, 3.1), (_GRAIN, 9.0, 2)],
        "bones": [(_BONE, 0.9, 8), (_GRAIN[1:3], 3.0, 4)],
        "flowers": [(_BLOOM, 2.6, 4.6), (_TUFT_LOW, 1.6, 4), (_BLADE_LOW, 2.0, 3)],
        "snow": [(_SPARK, 0.3, 12), (_GRAIN[1:3], 2.0, 5)],
    }
    stamps = details[kind]

    def draw(size: int, rng: np.random.Generator) -> Levels:
        level = np.full((size, size), GROUND)
        if kind == "sand":  # the wind leaves low ridges
            yy, xx = np.mgrid[0:size, 0:size]
            k = max(1, size // 16)
            wave = np.sin(2 * np.pi * (2 * k * yy) / size + 1.4 * np.sin(2 * np.pi * k * xx / size))
            level[wave < -0.93] = GROUND - 1
            level[wave > 0.95] = GROUND + 1
        taken: list[tuple[int, int]] = []
        for arts, amount, apart in stamps:
            _scatter(level, rng, arts, amount, apart, taken)
        return level

    return draw


def _lawn(size: int, rng: np.random.Generator) -> Levels:
    level = np.where(np.arange(size)[None, :] * 2 // size == 0, GROUND, GROUND - 1)
    level = np.repeat(level, size, 0)
    _scatter(level, rng, (("4",), ("4", "4")), 2.0, 5, [])
    return level


def _soil(size: int, rng: np.random.Generator) -> Levels:
    """Furrows, as a hoe leaves them."""
    pitch = size // max(1, round(size / 8))
    row = np.arange(size) % pitch
    tone = np.select([row == 0, row == 1, row == pitch - 1, row == pitch - 2], [4, 4, 0, 1], 3)
    level = np.repeat(tone[:, None], size, 1)
    for y in range(0, size, pitch):  # broken ridges look like clods, not like ruled lines
        for x in range(size):
            if rng.random() < 0.28:
                level[y, x] = 3
            if rng.random() < 0.22:
                level[(y + 2) % size, x] = 2
            if rng.random() < 0.25:
                level[(y + pitch - 2) % size, x] = 2
    _scatter(level, rng, (("5",),), 0.8, 7, [])
    return level


def _bevel(owner: Levels, edge: Mask, tone: NDArray[np.int64]) -> Levels:
    """Stones with a dark joint, a lit upper left rim and a shaded lower right one."""
    level = tone[owner].copy()
    lit = np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
    dim = np.roll(edge, -1, 0) | np.roll(edge, -1, 1)
    level[dim] = np.minimum(level[dim], GROUND - 1)
    level[lit & ~dim] = np.maximum(level[lit & ~dim], GROUND + 1)
    level[edge] = 1
    return level


def _cells(size: int, rng: np.random.Generator, per_16: float) -> tuple[Levels, Mask]:
    """Wrapped, slightly shaken cells and the joints between them."""
    side = max(2, round(size / 16 * per_16))
    jj, ii = np.mgrid[0:side, 0:side]
    px = (ii + 0.5 + (jj % 2) * 0.5 * (side % 2 == 0) + rng.uniform(-0.2, 0.2, ii.shape)) * size / side
    py = (jj + 0.5 + rng.uniform(-0.2, 0.2, ii.shape)) * size / side
    yy, xx = np.mgrid[0:size, 0:size]
    gap = np.stack([np.hypot((xx - a + size / 2) % size - size / 2,
                             ((yy - b + size / 2) % size - size / 2) * 1.12)
                    for a, b in zip(px.ravel(), py.ravel(), strict=True)])
    owner = gap.argmin(0)
    edge = (owner != np.roll(owner, -1, 0)) | (owner != np.roll(owner, -1, 1))
    return owner, np.asarray(edge)


def _stones(per_16: float) -> Callable[[int, np.random.Generator], Levels]:
    def draw(size: int, rng: np.random.Generator) -> Levels:
        owner, edge = _cells(size, rng, per_16)
        tone = np.where(rng.random(int(owner.max()) + 1) > 0.7, GROUND - 1, GROUND)
        level = _bevel(owner, edge, tone)
        corner = edge & (np.roll(edge, 1, 0) & np.roll(edge, 1, 1))
        level[corner] = 0
        return level

    return draw


def _blocks(rows_16: int, long: int, stagger: bool) -> Callable[[int, np.random.Generator], Levels]:
    """Bricks, slabs and boards. ``long`` is the length of a block in rows."""

    def draw(size: int, rng: np.random.Generator) -> Levels:
        rows = max(2, round(size / 16 * rows_16) // 2 * 2)
        columns = max(1, round(rows / long))
        yy, xx = np.mgrid[0:size, 0:size]
        row = yy * rows // size
        moved = (xx + (row % 2) * (size // columns // 2) * stagger) % size
        owner = row * columns + moved * columns // size
        edge = (owner != np.roll(owner, -1, 0)) | (owner != np.roll(owner, -1, 1))
        if columns == 1:  # one block wraps onto itself, so its joint is drawn by position
            edge |= moved == size - 1
        tone = np.where(rng.random(rows * columns) > 0.66, GROUND - 1, GROUND)
        return _bevel(owner, np.asarray(edge), tone)

    return draw


def _slabs(size: int, rng: np.random.Generator) -> Levels:
    level = _blocks(2, 1, False)(size, rng)
    for _ in range(max(1, size // 32)):  # a crack
        x, y = (int(v) for v in rng.integers(0, size, 2))
        for _step in range(int(rng.integers(3, 6))):
            level[y % size, x % size] = 1
            x, y = x + int(rng.integers(-1, 2)), y + 1
    return level


def _boards(size: int, rng: np.random.Generator) -> Levels:
    rows = max(2, round(size / 8))
    pitch = size / rows
    yy = np.mgrid[0:size, 0:size][0]
    row = (yy // pitch).astype(int)
    inside = yy - np.ceil(row * pitch)
    level = np.where(rng.random(rows)[row] > 0.6, GROUND - 1, GROUND)
    level[inside == 0] = GROUND + 1
    for r in range(rows):
        top, bottom = int(np.ceil(r * pitch)), int(np.ceil((r + 1) * pitch))
        joint = int(rng.integers(0, size))
        level[bottom - 1, :] = 0
        level[top:bottom, joint] = 1
        for side in (-2, 2):  # nails
            level[(top + bottom) // 2 - 1, (joint + side) % size] = 1
        for _ in range(max(1, size // 16)):  # grain
            x, y = int(rng.integers(0, size)), int(rng.integers(top + 1, max(top + 2, bottom - 1)))
            for dx in range(int(rng.integers(3, 7))):
                level[y, (x + dx) % size] = GROUND - 1
    return level


def _checker(size: int, rng: np.random.Generator) -> Levels:
    """Two marbles, side by side, with a vein across some of the squares."""
    half = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    dark = (yy // half + xx // half) % 2 == 1
    level = np.where(dark, 2, GROUND)
    y, x = yy % half, xx % half
    level[(y == 0) | (x == 0)] = np.where(dark, 1, 4)[(y == 0) | (x == 0)]
    level[(y == half - 1) | (x == half - 1)] = np.where(dark, 0, 1)[(y == half - 1) | (x == half - 1)]
    for left, top in ((0, 0), (half, half), (half, 0), (0, half)):
        at = int(rng.integers(half // 3, half - 2))
        for step in range(half - 3):
            at = int(np.clip(at + rng.integers(-1, 1), 2, half - 3))
            if rng.random() < 0.75:
                level[top + 2 + step - (step > half - 5), left + at] = 1 if not dark[top, left] else 0
    return level


def _tiles(size: int, rng: np.random.Generator) -> Levels:
    """Small glazed squares with a glint, as in a kitchen or a bathroom."""
    pitch = max(4, size // max(1, round(size / 8)))
    yy, xx = np.mgrid[0:size, 0:size]
    y, x = yy % pitch, xx % pitch
    tone = np.where(rng.random((size // pitch + 1, size // pitch + 1)) > 0.8, 2, GROUND)
    level = tone[yy // pitch, xx // pitch]
    level[(y == 0) | (x == 0)] = 4
    level[(y == pitch - 1) | (x == pitch - 1)] = 1
    level[(y == 1) & (x == 1)] = 5
    return np.asarray(level)


def _carpet(size: int, rng: np.random.Generator) -> Levels:
    """A woven lattice with a small flower where the threads cross and one in each opening."""
    pitch = size // max(1, round(size / 16))
    yy, xx = np.mgrid[0:size, 0:size]
    y, x = yy % pitch, xx % pitch
    level = np.where((yy + xx) % 2 == 0, GROUND, 2)
    middle = pitch // 2
    far = np.abs(x - middle) + np.abs(y - middle)
    level[far == middle] = 4
    level[far == middle - 1] = 1
    level[far <= 2] = 4
    level[far == 0] = 5
    around = np.minimum(x, pitch - x) + np.minimum(y, pitch - y)
    level[around <= 1] = 5
    return level


def _plates(size: int, rng: np.random.Generator) -> Levels:
    """Steel plates with a rivet in each corner and a few scratches."""
    pitch = size // max(1, round(size / 16))
    yy, xx = np.mgrid[0:size, 0:size]
    y, x = yy % pitch, xx % pitch
    level = np.where((yy // pitch + xx // pitch) % 2 == 0, GROUND, 2)
    for _ in range(max(2, size // 8)):
        a, b = (int(v) for v in rng.integers(0, size, 2))
        for step in range(int(rng.integers(2, 5))):
            level[(a - step) % size, (b + step) % size] = 4
    level[(y == 0) | (x == 0)] = 4
    level[(y == pitch - 1) | (x == pitch - 1)] = 0
    for corner_y in (3, pitch - 4):
        for corner_x in (3, pitch - 4):
            level[(y == corner_y) & (x == corner_x)] = 5
            level[(y == corner_y + 1) & (x == corner_x)] = 1
    return level


def _mossy(size: int, rng: np.random.Generator) -> Levels:
    """Old stones: the moss, in the two light tones, fills joints and covers some corners."""
    owner, edge = _cells(size, rng, 2.2)
    level = np.where(rng.random(int(owner.max()) + 1) > 0.6, 2, GROUND)[owner]
    level[np.roll(edge, -1, 0) | np.roll(edge, -1, 1)] = 1
    level[edge] = 0
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(max(2, size // 7)):
        b, a = (int(v) for v in rng.integers(0, size, 2))
        far = np.hypot((xx - a + size / 2) % size - size / 2,
                       ((yy - b + size / 2) % size - size / 2) * 1.3)
        patch = far < rng.uniform(1.8, 3.6) + 0.8 * rng.random((size, size))
        level[patch] = 4
        level[patch & np.roll(~patch, 1, 0)] = 5
    return level


def _puffs(size: int, rng: np.random.Generator) -> Levels:
    """Clouds from above: round heads lit from the upper left, one over the other."""
    level = np.full((size, size), GROUND)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(max(4, round(size * size / 256 * 3))):
        b, a = (int(v) for v in rng.integers(0, size, 2))
        dx, dy = (xx - a + size / 2) % size - size / 2, (yy - b + size / 2) % size - size / 2
        radius = rng.uniform(2.6, 5.0)
        far = np.hypot(dx, dy)
        level[far < radius] = GROUND
        level[(far < radius) & (dx + dy < -radius * 0.55)] = 4
        level[(np.abs(far - radius) < 0.6) & (dx + dy > radius * 0.5)] = 2
    return level


def _mud(size: int, rng: np.random.Generator) -> Levels:
    """Wet earth with puddles that shine."""
    level = np.full((size, size), GROUND)
    _scatter(level, rng, _GRAIN, 4.0, 4, [])
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(max(1, size // 14)):
        b, a = (int(v) for v in rng.integers(0, size, 2))
        dx, dy = (xx - a + size / 2) % size - size / 2, (yy - b + size / 2) % size - size / 2
        far = np.hypot(dx / 1.7, dy) / rng.uniform(1.8, 3.0)
        level[far < 1] = 1
        level[(far >= 1) & (far < 1.5) & (dy > 0)] = 4
        level[(np.abs(dx + 1) < 1.1) & (dy == -1)] = 5
    return level


def _asphalt(size: int, rng: np.random.Generator) -> Levels:
    level = np.full((size, size), GROUND)
    _scatter(level, rng, (("4",), ("2",), ("22",), ("1",)), 5.0, 3, [])
    return level


def _ice(size: int, rng: np.random.Generator) -> Levels:
    level = np.full((size, size), GROUND)
    for _ in range(max(1, size // 12)):  # glints run in one direction
        x, y = (int(v) for v in rng.integers(0, size, 2))
        for i in range(int(rng.integers(4, 8))):
            level[(y - i) % size, (x + i) % size] = 5
            level[(y - i) % size, (x + i + 2) % size] = 4
    return level


def _cracked(size: int, rng: np.random.Generator) -> Levels:
    """Dry mud in plates, with the joints open."""
    owner, edge = _cells(size, rng, 2.1)
    level = np.where(rng.random(int(owner.max()) + 1) > 0.6, 2, GROUND)[owner]
    level[np.roll(edge, 1, 0) & ~edge] = 4
    level[edge] = 1
    level[edge & np.roll(edge, 1, 0) & np.roll(edge, 1, 1)] = 0
    _scatter(level, rng, (("2",), ("4",)), 1.6, 4, [])
    return level


def _ash(size: int, rng: np.random.Generator) -> Levels:
    """Burnt ground where a few cracks still glow."""
    owner, edge = _cells(size, rng, 1.9)
    level = np.full((size, size), GROUND)
    level[edge] = 1
    level[np.roll(edge, 1, 0) & ~edge] = 2
    hot = rng.random(int(owner.max()) + 1) > 0.72
    level[edge & hot[owner]] = 5
    _scatter(level, rng, (("4",), ("2",), ("22", ".2"), ("0",)), 4.5, 3, [])
    return level


def _facets(size: int, rng: np.random.Generator) -> Levels:
    """Crystal cut in planes that each face the light in their own way."""
    owner, edge = _cells(size, rng, 2.4)
    yy, xx = np.mgrid[0:size, 0:size]
    tone = rng.integers(1, 5, int(owner.max()) + 1)
    level = np.asarray(tone[owner]).copy()
    shine = ((xx + yy) % max(4, size // 4) == 0) & (level >= 3)
    level[shine] = np.minimum(level[shine] + 1, 5)
    level[edge] = 0
    level[np.roll(edge, 1, 0) & np.roll(edge, 1, 1) & ~edge] = 5
    return level


def _sweets(size: int, rng: np.random.Generator) -> Levels:
    """Icing with sprinkles, and drops of cream."""
    level = np.full((size, size), GROUND)
    _scatter(level, rng, ((".44.", "4554", "4444", ".22."), (".4.", "454", ".2.")), 0.8, 8, [])
    _scatter(level, rng, (("1.", ".1"), ("11",), (".5", "5."), ("55",), ("2", "2")), 5.0, 3, [])
    return level


def _tatami(size: int, rng: np.random.Generator) -> Levels:
    """Two mats of straw side by side, each with its dark border."""
    yy, xx = np.mgrid[0:size, 0:size]
    half = size // 2
    y = yy % half
    level = np.where(xx % 3 == 0, 2, GROUND)
    level[(yy % 2 == 0) & (xx % 3 == 1)] = 4
    rim = max(1, size // 16)
    level[y < rim] = 1
    level[y >= half - rim] = 1
    level[y == 0] = 0
    return np.asarray(level)


def _hexes(size: int, rng: np.random.Generator) -> Levels:
    """Plates with six sides and light in some of the joints."""
    across = max(2, round(size / 8))
    down = max(2, round(size / 8 / 0.866 / 2) * 2)
    yy, xx = np.mgrid[0:size, 0:size]
    j, i = np.mgrid[0:down, 0:across]
    px, py = ((i + 0.5 * (j % 2)) * size / across).ravel(), (j * size / down).ravel()
    gap = np.stack([np.hypot((xx - a + size / 2) % size - size / 2,
                             (yy - b + size / 2) % size - size / 2)
                    for a, b in zip(px, py, strict=True)])
    owner = gap.argmin(0)
    edge = (owner != np.roll(owner, -1, 0)) | (owner != np.roll(owner, -1, 1))
    lit = rng.random(across * down) > 0.75
    level = np.where(rng.random(across * down) > 0.6, 2, GROUND)[owner]
    level[np.roll(edge, 1, 0) & ~edge] = np.where(lit[owner], 4, GROUND)[np.roll(edge, 1, 0) & ~edge]
    level[edge] = np.where(lit[owner], 5, 0)[edge]
    return np.asarray(level)


def _circuit(size: int, rng: np.random.Generator) -> Levels:
    """A printed board: tracks that turn, with a pad where each one ends."""
    level = np.full((size, size), GROUND)
    for _ in range(max(3, size * size // 64)):
        y, x = (int(v) for v in rng.integers(0, size // 4, 2) * 4 + 1)
        ends = [(y, x)]
        for leg in range(int(rng.integers(1, 4))):
            sign = 1 if rng.random() < 0.5 else -1
            for _ in range(4 * int(rng.integers(1, 3))):
                y, x = (y + sign * (leg % 2), x + sign * (1 - leg % 2))
                level[y % size, x % size] = 4
        for a, b in [*ends, (y, x)]:
            for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                level[(a + dy) % size, (b + dx) % size] = 5
    dark = (level == GROUND) & (np.roll(level, 1, 0) >= 4)
    level[dark] = 1
    return level


def _treasure(size: int, rng: np.random.Generator) -> Levels:
    """Coins, one over the other."""
    level = np.full((size, size), 1)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(max(16, size * size // 16)):
        b, a = (int(v) for v in rng.integers(0, size, 2))
        dx, dy = (xx - a + size / 2) % size - size / 2, (yy - b + size / 2) % size - size / 2
        far = np.hypot(dx, dy * 1.35)
        level[(far < 4.2) & (dy > 0)] = 0
        level[(far < 4.2) & (dy <= 1)] = 2
        level[far < 3.2] = GROUND
        level[(far < 3.2) & (dx + dy < -1.8)] = 4
        level[(np.abs(dx) < 1) & (np.abs(dy) < 2)] = 2
        level[(dx == -2) & (dy == -1)] = 5
    return level


def _reef(size: int, rng: np.random.Generator) -> Levels:
    """The bed of the sea with coral: round heads with pores."""
    level = np.full((size, size), 2)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(max(5, size * size // 60)):
        b, a = (int(v) for v in rng.integers(0, size, 2))
        dx, dy = (xx - a + size / 2) % size - size / 2, (yy - b + size / 2) % size - size / 2
        radius = rng.uniform(2.2, 4.4)
        far = np.hypot(dx, dy)
        level[far < radius + 0.9] = 1
        level[far < radius] = GROUND
        level[(far < radius) & (dx + dy < -radius * 0.4)] = 4
        level[(far < radius - 1) & (xx % 2 == 0) & (yy % 2 == 0)] = 2
        level[(np.abs(dx + 1) < 0.6) & (np.abs(dy + 1) < 0.6)] = 5
    return level


def _liquid(kind: str, phase: float = 0.0) -> Callable[[int, np.random.Generator], Levels]:
    """Short crests that drift; ``phase`` from 0 to 1 closes a loop."""

    def draw(size: int, rng: np.random.Generator) -> Levels:
        level = np.full((size, size), GROUND)
        if kind == "lava":  # plates of crust that glow where they meet
            owner, joint = _cells(size, rng, 2.2)
            warm = joint | np.roll(joint, 1, 0) | np.roll(joint, 1, 1)
            hot = warm | np.roll(warm, 1, 0) | np.roll(warm, -1, 1)
            age = (rng.random(int(owner.max()) + 1)[owner] + phase) % 1
            level = np.where(age < 0.5, 0, 1)
            level[hot] = 2
            level[warm] = 3
            level[joint] = np.where(np.sin(2 * np.pi * age) > 0, 5, 4)[joint]
            return level
        if kind == "swamp":  # weed that floats still, under the moving crests
            still = np.random.default_rng([size, 7])
            _scatter(level, still, ((".22.", "2222", ".22."), ("44.", "444", ".1."), ("5",)), 2.4, 5, [])
        for _ in range(max(2, round(size * size / 256 * 1.6))):
            x, y = (int(v) for v in rng.integers(0, size, 2))
            beat = (rng.random() + phase) % 1
            wide = round(5 * float(np.sin(np.pi * beat)))
            for dx in range(-wide // 2, wide // 2 + 1 if wide else 0):
                level[y, (x + dx) % size] = GROUND + 1
            if wide >= 4:
                level[(y + 1) % size, (x + 1) % size] = GROUND - 1
                level[(y + 1) % size, x] = GROUND - 1
                level[y, x] = 5
        return level

    return draw


DRAW: dict[str, Callable[[int, np.random.Generator], Levels]] = {
    **{k: _soft(k) for k in ("grass", "leaves", "dirt", "sand", "snow", "gloom", "gravel", "bones",
                              "flowers")},
    "cracked": _cracked, "ash": _ash, "crystal": _facets, "candy": _sweets, "tatami": _tatami,
    "hexes": _hexes, "circuit": _circuit, "gold": _treasure, "coral": _reef,
    "blood": _liquid("blood"), "acid": _liquid("acid"),
    "lawn": _lawn, "soil": _soil, "stone": _stones(2.6), "path": _stones(1.7), "floor": _slabs,
    "brick": _blocks(4, 2, True), "wood": _boards, "asphalt": _asphalt, "ice": _ice,
    "water": _liquid("water"), "lava": _liquid("lava"), "swamp": _liquid("swamp"),
    "mud": _mud, "moss": _mossy, "marble": _checker, "tiles": _tiles, "carpet": _carpet,
    "metal": _plates,
    "cloud": _puffs,
}
LIQUIDS = frozenset({"water", "lava", "swamp", "blood", "acid"})
HARD = frozenset({"stone", "path", "floor", "brick", "wood", "asphalt", "ice", "moss", "marble",
                  "tiles", "carpet",
                  "metal", "crystal", "tatami", "hexes", "circuit"})
BLADES = frozenset({"grass", "lawn", "leaves", "gloom", "flowers"})


def tones(material: str) -> Rgb:
    return np.array([parse_hex(c) for c in PALETTES[material]], dtype=np.uint8)


def _calm(level: Levels) -> tuple[int, int]:
    """How far to roll a square so that its borders fall where the drawing changes least."""
    steps = [np.abs(level - np.roll(level, 1, axis)).mean(1 - axis) for axis in (0, 1)]
    return -int(steps[0].argmin()), -int(steps[1].argmin())


def ground(material: str, size: int, seed: int, phase: float = 0.0) -> Rgb:
    """One square of ground that repeats without a seam."""
    def draw(at: float) -> Levels:
        rng = np.random.default_rng([seed, *material.encode()])
        return (_liquid(material, at) if material in LIQUIDS else DRAW[material])(size, rng)

    level = draw(phase)
    still = draw(0.0) if phase else level  # every beat of a liquid moves by the same amount
    return np.asarray(tones(material)[np.roll(level, _calm(still), (0, 1))])


# Things that lie on the ground, so that a large field does not look like one repeated tile.
_FLOWER: Stamp = (".a.", "aba", ".a.", ".g.")
_DAISIES: Stamp = (".a.....", "aba..a.", ".a..aba", ".g...a.")
SCRAPS: dict[str, tuple[tuple[Stamp, dict[str, str]], ...]] = {
    "grass": (
        ((".4..4..4.", "4141414.4", "141414141", ".1111111."), {}),
        (_DAISIES, {"a": "#f7f3e4", "b": "#f2c14b", "g": "#2f6a45"}),
        (("..4....", "4.4.a..", "141aba.", ".1..a.."), {"a": "#e8705f", "b": "#ffe08a"}),
        ((".sss..", "stttS.", "sttSS.", ".SSS11"), {"s": "#c8ccd6", "t": "#a6abbb", "S": "#7b8096"}),
    ),
    "dirt": (
        ((".55..", "54432", "44322", ".111."), {}), (("2.2..", ".121.", "..2.2"), {}),
        ((".4.4.", ".141.", "..1.."), {"4": "#7cbd54", "1": "#4a9049"}),
    ),
    "sand": (
        ((".55.", "5445", "4114", ".11."), {}), (("..5..", ".545.", "54245", ".1.1."), {}),
        (("222...", "...222"), {}),
    ),
    "snow": (((".444.", "44443", "23322", ".111."), {}), ((".2.2", "2.2.", "...2"), {}),
             (("4.4", "141", ".1."), {"4": "#7cbd54", "1": "#4a9049"})),
    "soil": (((".g.g.", "gGgGg", ".GgG.", "..G.."), {"g": "#8fcf5a", "G": "#4a9049"}),
             (("..g..", ".gGg.", "gGoGg", ".oOo.", "..O.."),
              {"g": "#8fcf5a", "G": "#4a9049", "o": "#f39a43", "O": "#c9622f"}),
             ((".gg..", "gGrg.", ".rGrg", ".GgG."), {"g": "#8fcf5a", "G": "#3b7d45", "r": "#e2493f"})),
    "leaves": (((".55.4", "54415", "1441.", ".11.."), {}), (("44.5", ".155", "4411"), {}),),
}


def scraps(material: str) -> int:
    return len(SCRAPS.get(material, ()))


def decorated(tile: Rgb, material: str, which: int, seed: int) -> Rgb:
    """The plain tile with one small thing on it, kept off the edges."""
    art, own = SCRAPS[material][which]
    table = tones(material)
    size = tile.shape[0]
    out = tile.copy()
    times = max(1, size // 48 + 1) if material != "soil" else 1
    wide, high = max(map(len, art)), len(art)
    rng = np.random.default_rng([seed, which, 5])
    for _ in range(times):
        room_x, room_y = max(1, size - wide - 2), max(1, size - high - 2)
        x, y = 1 + int(rng.integers(room_x)), 1 + int(rng.integers(room_y))
        if material == "soil":
            x, y = (size - wide) // 2, (size - high) // 2
        for dy, row in enumerate(art):
            for dx, mark in enumerate(row):
                if mark != "." and y + dy < size and x + dx < size:
                    colour = parse_hex(own[mark]) if mark in own else table[int(mark)]
                    out[y + dy, x + dx] = colour
    return out


def _grown(mask: Mask, dy: int, dx: int) -> Mask:
    """The mask moved by a few pixels; what enters from outside repeats the border."""
    pad = max(abs(dy), abs(dx))
    big = np.pad(mask, pad, mode="edge")
    return np.asarray(np.roll(big, (dy, dx), (0, 1))[pad:-pad, pad:-pad])


def fringe(mask: Mask, material: str) -> Mask:
    """Blades hang over the lower edge. The pattern has the period of a tile, so tiles still join."""
    if material not in BLADES:
        return mask
    size = mask.shape[0]
    hang = np.array([0, 1, 2, 1, 0, 1, 1, 0])[np.arange(size) % 8]
    out = mask.copy()
    for step in (1, 2):
        out |= _grown(mask, step, 0) & (hang >= step)[None, :]
    return out


def edge(
    mask: Mask, top: Rgb, base: Rgb | None, material: str, below: str | None
) -> NDArray[np.uint8]:
    """Put ``material`` on the ground ``below`` with the border that the pair asks for."""
    size = mask.shape[0]
    mask = fringe(mask, material)
    table = tones(material)
    out = np.zeros((size, size, 4), np.uint8)
    if base is not None:
        out[..., :3], out[..., 3] = base, 255
    out[mask, :3], out[mask, 3] = top[mask], 255
    north, south = mask & ~_grown(mask, 1, 0), mask & ~_grown(mask, -1, 0)
    west, east = mask & ~_grown(mask, 0, 1), mask & ~_grown(mask, 0, -1)
    rim = north | south | west | east

    def paint(where: Mask, colour: NDArray[np.uint8]) -> None:
        out[where & (out[..., 3] > 0), :3] = colour

    if material in LIQUIDS:  # the ground stands higher than the liquid
        bank = tones(below)[1] if below and below not in LIQUIDS else table[0]
        lip = tones(below)[0] if below and below not in LIQUIDS else table[0]
        glow = table[5 if material == "lava" else 4]
        paint(mask & (_grown(~mask, 0, 2) | _grown(~mask, 0, -2) | _grown(~mask, -2, 0)), glow)
        for step, colour in ((5, glow), (4, lip), (3, bank), (2, bank)):  # the bank faces the viewer
            paint(mask & _grown(~mask, step, 0), colour)
        paint(rim, lip)
        return out
    if base is not None and below in LIQUIDS:  # a shore: wall, then foam
        for step, colour in ((3, tones(below)[5]), (2, table[0]), (1, table[1])):
            paint(~mask & _grown(mask, step, 0), colour)
        paint(~mask & (_grown(mask, 0, 1) | _grown(mask, 0, -1) | _grown(mask, -1, 0))
              & ~_grown(mask, 1, 0) & ~_grown(mask, 2, 0), tones(below)[4])
    elif base is not None and below:
        paint(~mask & _grown(mask, 1, 0), tones(below)[1])
        if material in HARD:
            paint(~mask & _grown(mask, 2, 0), tones(below)[1])
    if material == "soil":
        paint(rim, table[1])
        return out
    paint(west | east, table[2])
    paint(north, table[4])
    paint(south, table[1 if material in BLADES else 0])
    if material in BLADES:
        paint(mask & _grown(south, -1, 0) & ~south, table[4])
    return out
