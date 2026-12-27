"""Pixel-art ground for games seen from the side: 47 tiles with a crust, soil and lit edges."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from spriteforge.domain.tileset_spec import TilesetSpec
from spriteforge.pixel.color import parse_hex, ramp
from spriteforge.tiles.autotile import _CORNER_NEEDS, BITS, BLOB_MASKS, MASK_TO_TILE
from spriteforge.tiles.seamless import MATERIAL_COLORS, material_texture

Rgba = NDArray[np.uint8]
Ints = NDArray[np.int64]
INK = "#1b1526"
SOFT = frozenset({"grass", "snow", "sand", "dirt"})  # these lie on soil with an uneven lower edge
LIQUID = frozenset({"water", "lava", "swamp"})
# The earth under a crust belongs to the same place: sandstone in the desert, cold soil in the snow.
EARTH = {"sand": "#c08a4e", "snow": "#6d6f8c"}
PEBBLE = ("011110", "122221", "123321", "012210")


def _tones(material: str, colour: str = "") -> NDArray[np.uint8]:
    """Line, deep, shade, base, light."""
    colours = ramp(colour or MATERIAL_COLORS[material], 5, 0.8 if material in ("snow", "sand") else 1.0)
    table = np.array([parse_hex(c) for c in colours], dtype=np.float64)
    table[0] = table[0] * 0.55 + np.array(parse_hex(INK)) * 0.45
    return table.astype(np.uint8)


def _soil(size: int, unit: int, rng: np.random.Generator) -> Ints:
    """Earth with a few pebbles and roots. It repeats in both directions."""
    n = size // unit
    level = np.full((n, n), 2)
    for _ in range(max(2, n * n // 170)):  # darker lumps
        x, y = rng.integers(0, n, 2)
        for dy, (a, b) in enumerate(((1, 4), (0, 6), (0, 5), (2, 4))):
            level[(y + dy) % n, (x + np.arange(a, b)) % n] = 1
    for _ in range(max(1, n * n // 900)):  # pebbles, lit from above
        x, y = rng.integers(0, n, 2)
        for dy, row in enumerate(PEBBLE):
            for dx, c in enumerate(row):
                if c != "0":
                    level[(y + len(PEBBLE) - 1 - dy) % n, (x + dx) % n] = 2 + (c == "3")
                    if c == "1":
                        level[(y + len(PEBBLE) - 1 - dy) % n, (x + dx) % n] = 1
    for _ in range(max(2, n * n // 200)):  # short light dashes
        x, y = rng.integers(0, n, 2)
        level[y, (x + np.arange(2)) % n] = 3
    return np.repeat(np.repeat(level, unit, 0), unit, 1)


def _strata(size: int, unit: int) -> Ints:
    """Sandstone: uneven beds, one above the other. It repeats in both directions."""
    n = size // unit
    y, x = np.mgrid[0:n, 0:n]
    turn = x / n * 2 * np.pi
    row = (y + np.rint(n * 0.03 * np.sin(turn) + n * 0.02 * np.sin(3 * turn + 1)).astype(int)) % n
    level = np.full((n, n), 2)
    for bed, start in enumerate((0.0, 0.36, 0.62)):
        first = round(n * start)
        level[(row == first) & ((x + bed * n // 3) % n > n // 6)] = 1
        level[(row == (first + 1) % n) & ((x + bed * n // 4) % n > n // 2)] = 3
    level[(row > n * 0.62) & (level == 2) & ((x + 2 * y) % 7 == 0) & (y % 3 == 0)] = 1
    return np.repeat(np.repeat(level, unit, 0), unit, 1)


def _fringe(size: int, unit: int, material: str, rng: np.random.Generator) -> Ints:
    """How deep the crust hangs at each column, repeating from tile to tile."""
    n = size // unit
    base = max(2, round(n * 0.20))
    depth = np.full(n, base)
    if material == "grass":  # tufts of three to five blades
        x = 0
        while x < n:
            wide = min(int(rng.integers(3, 6)), n - x)
            long = int(rng.integers(1, max(2, n // 8) + 1))
            for i in range(wide):
                depth[x + i] = base + round(long * (1 - abs(2 * i / max(wide - 1, 1) - 1) * 0.8))
            x += wide
    elif material == "snow":  # rounded drips
        u = np.arange(n) / n * 2 * np.pi
        depth = np.rint(base + n * 0.05 * (np.sin(2 * u) + np.sin(5 * u + 1))).astype(int)
    elif material not in SOFT:  # a straight slab
        depth[:] = max(3, round(n * 0.17))
    else:
        u = np.arange(n) / n * 2 * np.pi
        depth = np.rint(base * 0.8 + n * 0.03 * (np.sin(3 * u) + np.sin(4 * u + 2))).astype(int)
    fringe: NDArray[np.int64] = np.repeat(np.maximum(depth, 2), unit) * unit
    return fringe


def _tile(
    bits: int, spec: TilesetSpec, unit: int, soil: Rgba, soil_tones: NDArray[np.uint8],
    hang: Ints, crust: NDArray[np.uint8],
) -> Rgba:
    size = spec.tile_size
    y, x = np.mgrid[0:size, 0:size]
    side = {"N": y, "S": size - 1 - y, "W": x, "E": size - 1 - x}
    lacks = {k: not bits & b for k, b in BITS.items()}
    out = np.zeros((size, size, 4), np.uint8)
    out[..., :3] = soil
    out[..., 3] = 255
    away = np.full((size, size), size)  # distance to the nearest open side, except the top
    for name in ("S", "W", "E"):
        if lacks[name]:
            away = np.minimum(away, side[name])
    solid = np.ones((size, size), bool)
    edge = np.zeros((size, size), bool)
    r = max(3 * unit, size // 6)
    for corner, (a, b) in _CORNER_NEEDS.items():
        if lacks[a] and lacks[b]:
            inside = (side[a] < r) & (side[b] < r)
            reach = np.hypot(r - side[a] - 0.5, r - side[b] - 0.5)
            solid &= ~(inside & (reach > r))
            edge |= inside & (reach > r - unit)
            away = np.where(inside, np.minimum(away, np.maximum(r - reach, 0)), away)
        elif lacks[corner] and not lacks[a] and not lacks[b]:
            edge |= (side[a] < unit) & (side[b] < unit)
            away = np.minimum(away, np.maximum(side[a], side[b]))
    # The edge of the earth: a line, then a darker band on the side away from the light.
    dim = max(2 * unit, size // 10)
    if spec.material not in LIQUID:
        out[(away < dim) & (away >= unit), :3] = np.minimum(
            out[(away < dim) & (away >= unit), :3], soil_tones[1])
        out[away < unit, :3] = soil_tones[0]
    if lacks["N"]:
        if spec.material in LIQUID:
            out[y < 3 * unit, :3] = crust[4]
            wave = (x // unit + (y // unit) * 3) % max(4, size // unit // 2) < 3
            out[(y < 5 * unit) & (y >= 3 * unit) & wave, :3] = crust[4]
        else:
            deep = hang[x]
            out[(y >= deep) & (y < deep + 2 * unit), :3] = soil_tones[1]
            cover = y < deep
            tone = np.where(y >= deep - 2 * unit, 2, 3)
            tone = np.where((y < 3 * unit) | ((y < 4 * unit) & (x // unit % 5 < 2)), 4, tone)
            tone = np.where((y >= deep - unit) & (hang[x] > np.roll(hang, unit)[x]), 1, tone)
            if spec.material not in SOFT:  # joints between the stones of the slab
                tone = np.where(y >= deep - unit, 1, tone)
                tone = np.where(x // unit % max(8, size // unit // 2) == 0, 1, tone)
            out[cover, :3] = crust[tone][cover]
            for name in ("W", "E"):
                if lacks[name]:
                    out[cover & (side[name] < unit), :3] = crust[0]
        out[y < unit, :3] = crust[0] if spec.material not in LIQUID else crust[4]
    top = crust[0] if lacks["N"] else soil_tones[0]
    out[edge & solid, :3] = np.where((y < size // 2)[edge & solid][:, None], top, soil_tones[0])
    out[~solid] = 0
    return out


def side_tiles(spec: TilesetSpec) -> tuple[list[tuple[str, Rgba]], dict[str, Any]]:
    size = spec.tile_size
    unit = max(1, size // 48) if size % max(1, size // 48) == 0 else 1
    rng = np.random.default_rng([spec.seed, 47])
    under = spec.material if spec.material in LIQUID else spec.base or spec.material
    tones = _tones(under, EARTH.get(spec.material, "") if under == "dirt" else "")
    beds = spec.material == "sand" and under == "dirt"
    soil = (tones[_strata(size, unit) if beds else _soil(size, unit, rng)] if under in SOFT
            else material_texture(under, size, spec.seed))
    hang = _fringe(size, unit, spec.material, rng)
    crust = _tones(spec.material)
    tiles, info = [], []
    for i, bits in enumerate(BLOB_MASKS):
        tiles.append((f"blob_{bits:03d}", _tile(bits, spec, unit, soil, tones, hang, crust)))
        info.append({"id": i, "mask": bits, "neighbours": [k for k, b in BITS.items() if bits & b]})
    return tiles, {
        "layout": "blob47", "tile_size": size, "columns": spec.columns, "terrain": spec.material,
        "base": spec.base, "view": "side", "bits": BITS,
        "mask_to_tile": {str(m): t for m, t in MASK_TO_TILE.items()}, "tiles": info,
    }
