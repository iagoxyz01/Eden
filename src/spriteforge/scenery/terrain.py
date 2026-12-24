"""Ground cut from the painted layers: platforms, and tiles for games seen from the side."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from spriteforge.domain.prompt import normalise
from spriteforge.domain.tileset_spec import TilesetSpec
from spriteforge.render.noise import periodic_noise
from spriteforge.scenery.pieces import index, piece, resized
from spriteforge.storage.images import Rgba
from spriteforge.tiles.autotile import _CORNER_NEEDS as CORNERS
from spriteforge.tiles.autotile import BITS, BLOB_MASKS, MASK_TO_TILE

INK = (30, 22, 40)
# ground piece, the words that choose it, and whether people built it (straight edges)
GROUNDS: tuple[tuple[str, str, bool], ...] = (
    ("chao_neve", r"\bneve|\bgelo|snow|\bice\b", False),
    ("chao_areia", r"areia|\bsand|deserto|desert|praia", False),
    ("chao_madeira", r"madeira|\bwood|tabua|\bdeck", True),
    ("chao_rua", r"concreto|asfalto|\brua\b|concrete|asphalt|urban|cidade", True),
    ("chao_rocha", r"rocha|caverna|vulca|lava|\brock|\bcave", False),
    ("chao_pedra", r"pedra|tijolo|castelo|\bstone|brick|castle|ruina", True),
    ("chao_grama", r"grama|terra\b|floresta|flutuante|\bgrass|\bdirt|forest|plataforma|platform", False),
)
MATERIALS = {
    "grass": "chao_grama",
    "dirt": "chao_grama",
    "sand": "chao_areia",
    "snow": "chao_neve",
    "stone": "chao_pedra",
    "brick": "chao_pedra",
    "wood": "chao_madeira",
    "lava": "chao_rocha",
}


def is_platform(prompt: str) -> bool:
    return bool(
        re.search(
            r"plataforma|platform|chao flutuante|ilha flutuante|floating island", normalise(prompt)
        )
    )


def find_ground(prompt: str) -> tuple[str, bool] | None:
    text = normalise(prompt)
    return next(
        ((n, built) for n, words, built in GROUNDS if n in index() and re.search(words, text)), None
    )


def _stretch(source: Rgba, wide: int, seed: int) -> Rgba:
    """``wide`` columns whose two ends match, so that they repeat."""
    total = source.shape[1]
    looped = np.concatenate([source, source[:, : wide + 24]], 1)
    small = looped[::4, :, :3].astype(np.float32)
    cost = np.abs(small[:, :total] - small[:, wide : wide + total]).mean((0, 2))
    odd = np.abs(small - np.median(small, 1, keepdims=True)).max(-1)  # a stone would show in every tile
    busy = np.cumsum(np.concatenate([[0.0], (odd**2).mean(0)]))
    cost = cost + 0.25 * np.sqrt(np.maximum(busy[wide : wide + total] - busy[:total], 0) / wide)
    best = np.argsort(np.convolve(np.concatenate([cost, cost[:8]]), np.ones(8), "valid")[:total])[:12]
    at = int(best[seed % len(best)])
    part = looped[:, at : at + wide].astype(np.float32)
    after = np.concatenate([looped, source], 1)[:, at + wide : at + wide + 16].astype(np.float32)
    fade = np.linspace(1, 0, 16)[None, :, None]  # what would come next leads into the first columns
    part[:, :16] = after * fade + part[:, :16] * (1 - fade)
    made: Rgba = np.rint(part).astype(np.uint8)
    return made


def _ink(image: Rgba, solid: NDArray[np.bool_], wide: int) -> None:
    """A dark line inside the edge of the shape; the walking surface keeps its own look."""
    near = solid.copy()
    for _ in range(wide):
        padded = np.pad(near, 1, constant_values=False)
        padded[0] = padded[1]
        near = near & padded[2:, 1:-1] & padded[1:-1, 2:] & padded[1:-1, :-2] & padded[:-2, 1:-1]
    image[solid & ~near] = (*INK, 255)


def platform(prompt: str, width: int, height: int, seed: int) -> list[tuple[str, Rgba]] | None:
    """A platform and its three pieces: the middle one repeats for any length."""
    found = find_ground(prompt)
    if not found:
        return None
    name, built = found
    unit = max(4, width // 3)
    source, start = piece(name), index()[name]["ground"]
    show = 170 if not built else 130  # rows of the painting that fit
    lip = 14  # blades of grass above the surface
    scale = height / (show + lip)
    strip = _stretch(source[start - lip : start + show], max(20, round(unit / scale)), seed)
    small = resized(strip, unit, height, wraps=True)
    image = np.concatenate([small, small, small], 1)
    w = image.shape[1]
    x, y = np.arange(w), np.arange(height)[:, None]
    if built:
        solid = np.broadcast_to(y < height * 0.96, (height, w)).copy()
    else:
        rng = np.random.default_rng([seed, 3])
        wave = np.tile(
            periodic_noise(unit, 1, 5, 1, rng)[0] * 0.6 + periodic_noise(unit, 1, 11, 1, rng)[0] * 0.4, 3
        )
        depth = height * (0.70 + 0.26 * wave)
        end = np.clip(np.minimum(x + 1, w - x) / (0.75 * unit), 0, 1)
        solid = y < height * 0.22 + (depth - height * 0.22) * np.sqrt(1 - (1 - end) ** 2)[None, :]
        body = np.minimum(x + 0.5, w - x - 0.5) >= height * 0.05 * np.clip(
            y / (height * 0.2) - 0.4, 0, 1
        )
        solid &= body
    image[~solid] = 0
    shade = np.clip((y / height - 0.45) * 0.55, 0, 0.3)[..., None]
    image[..., :3] = (image[..., :3] * (1 - shade)).astype(np.uint8)
    _ink(image, solid & (image[..., 3] > 128), max(1, round(height / 48)))
    out = [
        ("esquerda", image[:, :unit]),
        ("meio", image[:, unit : 2 * unit]),
        ("direita", image[:, 2 * unit :]),
    ]
    whole = np.zeros((height, width, 4), np.uint8)
    left = (width - w) // 2
    whole[:, max(left, 0) : max(left, 0) + min(w, width)] = image[:, :width]
    return [*((n, im.copy()) for n, im in out), ("inteira", whole)]


def texture(material: str, size: int) -> NDArray[np.uint8] | None:
    """The painted material seen from above. It repeats in both directions."""
    name = f"tex_{material}"
    if name not in index():
        return None
    whole = piece(name)
    pad = 32  # taken from the other side, so that the smaller picture still repeats
    wide = np.pad(whole[..., :3], ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
    box = (pad, pad, pad + whole.shape[1], pad + whole.shape[0])
    small = Image.fromarray(wide).resize((size, size), Image.Resampling.BOX, box)
    return np.asarray(small)


def side_tiles(spec: TilesetSpec) -> tuple[list[tuple[str, Rgba]], dict[str, Any]] | None:
    """47 tiles for a game seen from the side, with the painted surface wherever nothing is above."""
    name = MATERIALS.get(spec.material)
    if name not in index():
        return None
    size = spec.tile_size
    source, start = piece(str(name)), index()[str(name)]["ground"]
    unit = 128  # one tile of the painting
    lip = 10
    soil = _stretch(source[start + 60 : start + 60 + unit + 24], unit, spec.seed)
    body = soil[:unit].astype(np.float32)
    fade = np.linspace(1, 0, 24)[:, None, None]
    body[:24] = soil[unit:].astype(np.float32) * fade + body[:24] * (1 - fade)
    fill = resized(np.rint(body).astype(np.uint8), size, size, wraps=True)
    fill[..., 3] = 255
    rows = 74
    crust = _stretch(source[start - lip : start - lip + rows], unit, spec.seed)
    if spec.material == "dirt":
        crust = _stretch(source[start + 50 : start + 50 + rows], unit, spec.seed)
    crust = crust.astype(np.float32)
    crust[lip:, :, 3] = 255 * np.clip((rows - np.arange(lip, rows)) / 22, 0, 1)[:, None]
    high = max(2, round(size * rows / unit))
    top = resized(np.rint(crust).astype(np.uint8), size, high, wraps=True)
    tiles: list[tuple[str, Rgba]] = []
    info: list[dict[str, Any]] = []
    for i, bits in enumerate(BLOB_MASKS):
        tiles.append((f"blob_{bits:03d}", _tile(bits, size, fill, top)))
        info.append({"id": i, "mask": bits, "neighbours": [k for k, b in BITS.items() if bits & b]})
    return tiles, {
        "layout": "blob47",
        "tile_size": size,
        "columns": spec.columns,
        "terrain": spec.material,
        "base": None,
        "view": "side",
        "bits": BITS,
        "mask_to_tile": {str(m): t for m, t in MASK_TO_TILE.items()},
        "tiles": info,
    }


def _tile(bits: int, size: int, fill: Rgba, top: Rgba) -> Rgba:
    u = np.arange(size) + 0.5
    x, y = np.meshgrid(u, u)
    side = {"N": y, "S": size - y, "W": x, "E": size - x}
    lacks = {k: not bits & b for k, b in BITS.items()}
    away = np.full((size, size), float(size))  # distance to the nearest open side
    for name in ("S", "W", "E"):
        if lacks[name]:
            away = np.minimum(away, side[name])
    solid = np.ones((size, size), bool)
    r = size * 0.22
    for corner, (a, b) in CORNERS.items():
        if lacks[a] and lacks[b]:  # an outer corner is round
            da, db = np.maximum(r - side[a], 0), np.maximum(r - side[b], 0)
            curve = r - np.hypot(da, db)
            solid &= ~((da > 0) & (db > 0) & (curve < 0))
            if a == "S":
                away = np.where((da > 0) & (db > 0), np.minimum(away, curve), away)
        elif lacks[corner] and not lacks[a] and not lacks[b]:
            away = np.minimum(away, np.hypot(side[a], side[b]))
    out = fill.copy()
    shade = 1 - 0.34 * np.clip(1 - away / (size * 0.22), 0, 1)
    out[..., :3] = (out[..., :3] * shade[..., None]).astype(np.uint8)
    line = max(1.0, size / 32)
    out[away < line] = (*INK, 255)
    if lacks["N"]:
        cover = top[..., 3:].astype(np.float32) / 255
        part = out[: len(top)].astype(np.float32)
        surface = top[:size].astype(np.float32)
        part[..., :3] = surface[..., :3] * cover[:size] + part[..., :3] * (1 - cover[:size])
        out[: len(top)] = np.rint(part).astype(np.uint8)
        edge = max(1, math.floor(size * 10 / 128))
        out[:edge, :, 3] = top[:edge, :, 3]  # blades of grass over the air
    out[~solid] = 0
    out[..., 3] = np.where(out[..., 3] > 110, 255, 0)  # tiles touch: no half-transparent seams
    out[out[..., 3] == 0] = 0
    return out
