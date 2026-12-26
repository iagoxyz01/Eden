"""Compose terrain masks and materials into tiles with engine metadata."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from spriteforge.domain.tileset_spec import TilesetSpec
from spriteforge.pixel.color import parse_hex, ramp
from spriteforge.render.noise import fractal
from spriteforge.tiles.autotile import BITS, BLOB_MASKS, MASK_TO_TILE, blob_mask
from spriteforge.tiles.ground import decorated, edge, scraps
from spriteforge.tiles.seamless import MATERIAL_COLORS, material_texture
from spriteforge.tiles.wang import CORNERS, wang_mask

Rgba = NDArray[np.uint8]


def _opaque(rgb: NDArray[np.uint8]) -> Rgba:
    return np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])


def _compose(
    mask: NDArray[np.bool_], top: NDArray[np.uint8], base: NDArray[np.uint8] | None, material: str
) -> Rgba:
    size = mask.shape[0]
    out = _opaque(base) if base is not None else np.zeros((size, size, 4), np.uint8)
    out[mask] = _opaque(top)[mask]
    padded = np.pad(mask, 1, mode="edge")
    inside = padded[1:-1, 1:-1]
    exposed = np.zeros_like(mask)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        exposed |= inside & ~np.roll(padded, (dy, dx), (0, 1))[1:-1, 1:-1]
    tones = ramp(MATERIAL_COLORS[material], 5, 1.0)
    out[exposed] = (*parse_hex(tones[0]), 255)
    if base is not None:  # drop shadow under the lower lip
        below = np.roll(padded, 1, 0)[1:-1, 1:-1] & ~mask
        shadow = out[below].astype(np.float64)
        out[below, :3] = (shadow[:, :3] * 0.72).astype(np.uint8)
    return out


def build_tileset(
    spec: TilesetSpec, top: NDArray[np.uint8] | None = None, under: NDArray[np.uint8] | None = None
) -> tuple[list[tuple[str, Rgba]], dict[str, Any]]:
    """``top`` and ``under`` replace the procedural materials, for example with painted textures."""
    size = spec.tile_size
    texture = material_texture(spec.material, size, spec.seed) if top is None else top
    base = None
    if spec.base:
        base = material_texture(spec.base, size, spec.seed) if under is None else under
    rng = np.random.default_rng([spec.seed, 77])
    wobble = 0.5 + (fractal(size, size, 3, 2, rng) - 0.5) * 2 * spec.roughness
    meta: dict[str, Any] = {
        "layout": spec.layout, "tile_size": size, "columns": spec.columns,
        "terrain": spec.material, "base": spec.base,
    }
    tiles: list[tuple[str, Rgba]] = []
    drawn = top is None and under is None

    def compose(mask: NDArray[np.bool_]) -> Rgba:
        if drawn:
            return edge(mask, texture, base, spec.material, spec.base)
        return _compose(mask, texture, base, spec.material)

    if spec.layout == "seamless":
        tiles.append((f"{spec.material}_center", _opaque(texture)))
        if base is not None and spec.base != spec.material:
            tiles.append((f"{spec.base}_center", _opaque(base)))
        meta["tiles"] = [{"id": i, "name": n} for i, (n, _) in enumerate(tiles)]
    elif spec.layout == "wang16":
        meta["corner_bits"] = CORNERS
        meta["tiles"] = []
        for index in range(16):
            mask = wang_mask(index, size, wobble)
            tiles.append((f"wang_{index:02d}", compose(mask)))
            meta["tiles"].append({
                "id": index, "corners": [k for k, bit in CORNERS.items() if index & bit]})
    else:
        meta["bits"] = BITS
        meta["mask_to_tile"] = {str(m): t for m, t in MASK_TO_TILE.items()}
        meta["tiles"] = []
        for i, bits in enumerate(BLOB_MASKS):
            mask = blob_mask(bits, size, wobble)
            tiles.append((f"blob_{bits:03d}", compose(mask)))
            meta["tiles"].append({
                "id": i, "mask": bits, "neighbours": [k for k, b in BITS.items() if bits & b]})
    if spec.variants and drawn:
        meta["variants"] = {}
        for name in dict.fromkeys(m for m in (spec.material, spec.base) if m):
            plain = texture if name == spec.material else base
            if plain is None:
                continue
            for which in range(scraps(name)):
                meta["variants"].setdefault(name, []).append(len(tiles))
                meta["tiles"].append({"id": len(tiles), "variant_of": name})
                tiles.append((f"{name}_extra_{which}",
                              _opaque(decorated(plain, name, which, spec.seed))))
    return tiles, meta
