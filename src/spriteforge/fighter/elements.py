"""Cel-shaded elements: flames, ice, bolts and so on, painted over a mask that says where.

A mask is a soft picture of how much of the element a pixel holds. Noise that belongs to the
element eats its edge, and four flat tones from rim to core fill what is left.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.fighter.talents import Element
from spriteforge.pixel.color import parse_hex
from spriteforge.render.noise import fractal
from spriteforge.storage.images import Rgba

Field = NDArray[np.float32]
TILE = 256
# How far the noise eats into the mask, how solid the element is, and where its tones begin.
_LOOK: dict[str, tuple[float, int, tuple[float, float, float, float]]] = {
    "fogo": (1.05, 235, (0.30, 0.47, 0.68, 0.92)), "gelo": (0.55, 240, (0.26, 0.42, 0.60, 0.80)),
    "raio": (0.95, 170, (0.46, 0.62, 0.86, 1.05)), "agua": (0.60, 225, (0.26, 0.42, 0.66, 0.90)),
    "vento": (1.10, 150, (0.44, 0.60, 0.78, 1.00)), "terra": (0.80, 250, (0.34, 0.50, 0.68, 0.88)),
    "veneno": (0.80, 225, (0.30, 0.46, 0.70, 0.92)), "sombra": (1.00, 235, (0.28, 0.72, 0.92, 1.12)),
    "luz": (0.45, 215, (0.26, 0.42, 0.60, 0.80)), "sangue": (0.75, 240, (0.32, 0.48, 0.74, 0.98)),
}
_FACETS = {"gelo", "terra"}  # broken by straight cracks instead of clouds
_SPARK = (255, 236, 110)  # the middle of a bolt
_RISES = {"fogo", "sombra"}  # tongues that point up


@lru_cache(maxsize=16)
def _noise(name: str) -> Field:
    """A tile of noise in -0.5..0.5 that repeats without a seam."""
    rng = np.random.default_rng(sum(map(ord, name)))
    if name not in _FACETS:
        return np.asarray(fractal(TILE, TILE, 7, 3, rng) - 0.5, dtype=np.float32)
    seeds = rng.random((70, 2)) * TILE
    level = rng.random(70)
    y, x = np.mgrid[:TILE, :TILE].astype(np.float32)
    apart = [np.abs(axis[..., None] - seeds[:, i]) for i, axis in enumerate((x, y))]
    far = np.hypot(*(np.minimum(a, TILE - a) for a in apart))
    return np.asarray(level[far.argmin(-1)] - 0.5, dtype=np.float32)


def _sample(name: str, shape: tuple[int, int], unit: float, beat: int) -> Field:
    """Noise at the scale of the body. Flames climb from one drawing to the next."""
    tile = _noise(name)
    h, w = shape
    zoom = TILE / (0.55 * unit)
    tall = 0.55 if name in _RISES else 1.0
    y = ((np.arange(h) * zoom * tall + beat * (61 if name in _RISES else 23)) % TILE).astype(int)
    x = ((np.arange(w) * zoom + beat * 37) % TILE).astype(int)
    out: Field = tile[y][:, x]
    return out


def paint(mask: Image.Image, element: Element, unit: float, beat: int = 0) -> Image.Image:
    """Fill a mask (mode L) with the element. ``unit`` is the height of the body in pixels."""
    eat, solid, steps = _LOOK[element.name]
    box = mask.getbbox()
    if not box:
        return Image.new("RGBA", mask.size)
    rise = round(0.13 * unit) if element.name in _RISES else round(0.02 * unit)
    box = (max(0, box[0] - 4), max(0, box[1] - rise),
           min(mask.width, box[2] + 4), min(mask.height, box[3] + 4))
    heat = np.asarray(mask.crop(box), dtype=np.float32) / 255
    if element.name in _RISES:  # smear the mask upwards, so that it ends in tongues
        for share in (0.4, 0.3, 0.2, 0.1):
            shift = max(1, round(rise * share))
            up = np.zeros_like(heat)
            up[:-shift] = heat[shift:] * 0.9 - 0.3 * share  # the longer, the thinner
            heat = np.maximum(heat, up)
    noise = _sample(element.name, (heat.shape[0], heat.shape[1]), unit, beat)
    heat = heat * 1.12 + np.where(heat > 0.02, noise * eat, -1)
    tones = np.array([parse_hex(t) for t in element.tones], dtype=np.uint8)
    level = np.digitize(heat, steps)
    out = np.zeros((*heat.shape, 4), dtype=np.uint8)
    out[..., :3] = tones[np.maximum(level - 1, 0)]
    out[..., 3] = np.where(level > 0, solid, 0)
    whole = Image.new("RGBA", mask.size)
    whole.paste(Image.fromarray(out), box[:2])
    return whole


def bits(
    layer: Image.Image, element: Element, path: NDArray[np.float64], wide: float, unit: float, beat: int
) -> None:
    """What flies off along a path: embers, splinters, bolts, drops, stones."""
    pen = ImageDraw.Draw(layer)
    rng = np.random.default_rng(1000 + beat * 17 + len(path))
    rim, body, light, core = (parse_hex(t) for t in element.tones)
    kind = element.name

    def spot(spread: float) -> tuple[float, float, NDArray[np.float64]]:
        at = path[int(rng.integers(len(path) // 3, len(path)))] + rng.normal(0, spread * wide, 2)
        return float(at[0]), float(at[1]), at

    if kind in ("raio", "luz", "vento"):
        if kind == "raio":
            closed = np.allclose(path[0], path[-1])
            for n in range(0 if closed else 2):
                _bolt(pen, path, wide * (0.35 + 0.35 * n), unit, rng, (body, _SPARK, core))
            middle = path.mean(0)
            for _ in range(7 if closed else 4):
                start = path[int(rng.integers(len(path) // 3, len(path)))]
                way = start - middle if closed else rng.normal(0, 1, 2)
                way = way / max(float(np.hypot(*way)), 1e-6) * unit * float(rng.uniform(0.07, 0.17))
                first = middle + (start - middle) * 0.3 if closed else start
                _bolt(pen, np.linspace(first, start + way, 7), 0.022 * unit, unit * 0.7, rng,
                      (body, _SPARK, core))
        for _ in range(4 if kind == "vento" else 0):
            x, y, _at = spot(0.4)
            r = unit * float(rng.uniform(0.07, 0.15))
            turn = float(rng.uniform(0, 360))
            for tone, thick in ((rim, 0.012), (core, 0.006)):
                pen.arc([x - r, y - r * 0.6, x + r, y + r * 0.6], turn, turn + 130,
                        fill=(*tone, 235), width=max(1, round(thick * unit)))
        for _ in range(5 if kind == "luz" else 0):
            x, y, _at = spot(1.1)
            r = unit * float(rng.uniform(0.018, 0.045))
            star = [(x + r * (1 if i % 2 == 0 else 0.22) * math.cos(i * math.pi / 4),
                     y + r * (1 if i % 2 == 0 else 0.22) * math.sin(i * math.pi / 4)) for i in range(8)]
            pen.polygon(star, fill=(*core, 245))
        return
    count = {"fogo": 9, "sombra": 6, "gelo": 9, "terra": 10}.get(kind, 9)
    for _ in range(count):
        x, y, _at = spot(1.25)
        r = unit * float(rng.uniform(0.007, 0.022))
        if kind in ("gelo", "terra"):
            turn = float(rng.uniform(0, math.pi))
            long = 2.3 if kind == "gelo" else 1.15
            angles = (0, 1.1, math.pi, 4.2) if kind == "gelo" else (0, 1.2, 2.3, 3.4, 4.9)
            shape = [(x + r * (long * math.cos(a) * math.cos(turn) - math.sin(a) * math.sin(turn)),
                      y + r * (long * math.cos(a) * math.sin(turn) + math.sin(a) * math.cos(turn)))
                     for a in angles]
            pen.polygon(shape, fill=(*body, 250), outline=(*rim, 255))
            pen.polygon([shape[0], shape[1], shape[2]], fill=(*light, 250))
        elif kind == "fogo":
            y -= unit * 0.04
            pen.polygon([(x, y - 2.4 * r), (x + r, y), (x, y + r), (x - r, y)], fill=(*light, 235))
        elif kind == "sombra":
            pen.ellipse([x - r, y - r, x + r, y + r], fill=(*body, 220))
        else:  # drops
            pen.ellipse([x - r, y - r, x + r, y + r], fill=(*body, 235), outline=(*rim, 235))
            pen.ellipse([x - r * .5, y - r * .6, x + r * .1, y], fill=(*core, 235))


def _bolt(
    pen: ImageDraw.ImageDraw, path: NDArray[np.float64], wide: float, unit: float,
    rng: np.random.Generator, tones: tuple[tuple[int, int, int], ...],
) -> None:
    picks = path[np.linspace(0, len(path) - 1, min(len(path), 9)).astype(int)].copy()
    picks[1:-1] += rng.normal(0, 0.55 * wide + 0.008 * unit, picks[1:-1].shape)
    line = [(float(x), float(y)) for x, y in picks]
    for tone, share in zip(tones, (0.022, 0.013, 0.005), strict=True):
        pen.line(line, fill=(*tone, 250), width=max(1, round(share * unit)))


def along(
    size: tuple[int, int], start: tuple[float, float], end: tuple[float, float], element: Element,
    unit: float, beat: int,
) -> Image.Image:
    """The element running along a blade, broader at the tip."""
    path = np.linspace(start, end, 24)
    mask = Image.new("L", size)
    pen = ImageDraw.Draw(mask)
    for share, light in ((1.0, 190), (0.5, 255)):
        for t, (x, y) in zip(np.linspace(0.35, 1, 24), path, strict=True):
            r = 0.042 * unit * t * share
            pen.ellipse([x - r, y - r, x + r, y + r], fill=light)
    layer = paint(mask.filter(ImageFilter.GaussianBlur(0.012 * unit)), element, unit, beat)
    bits(layer, element, path, 0.04 * unit, unit, beat)
    return layer


def flare(
    size: tuple[int, int], at: tuple[float, float], reach: float, element: Element, unit: float,
    beat: int,
) -> Image.Image:
    """A burst of the element around a point, such as a fist that burns."""
    x, y = at
    mask = Image.new("L", size)
    pen = ImageDraw.Draw(mask)
    pen.ellipse([x - reach, y - reach, x + reach, y + reach], fill=205)
    pen.ellipse([x - reach * .5, y - reach * .5, x + reach * .5, y + reach * .5], fill=255)
    near = (int(x - 2.6 * reach), int(y - 2.6 * reach), int(x + 2.6 * reach), int(y + 2.6 * reach))
    mask.paste(mask.crop(near).filter(ImageFilter.GaussianBlur(reach * 0.42)), near[:2])
    layer = paint(mask, element, unit, beat)
    ring = np.linspace(0, 2 * math.pi, 16)
    path = np.stack([x + reach * 0.8 * np.cos(ring), y + reach * 0.8 * np.sin(ring)], -1)
    bits(layer, element, path, reach * 0.35, unit, beat)
    return layer


def icon(element: Element, side: int, beat: int = 0) -> Rgba:
    """The element flying to the right as a projectile, for previews and engines."""
    big = side * 2
    unit = big * 1.6
    mask = Image.new("L", (big, big))
    pen = ImageDraw.Draw(mask)
    mid, head, r = big / 2, big * 0.66, big * 0.17
    pen.polygon([(big * .1, mid), (head, mid - r), (head, mid + r)], fill=190)
    pen.ellipse([head - r, mid - r, head + r, mid + r], fill=225)
    pen.ellipse([head - r * .55, mid - r * .55, head + r * .55, mid + r * .55], fill=255)
    layer = paint(mask.filter(ImageFilter.GaussianBlur(big * 0.025)), element, unit, beat)
    path = np.stack([np.linspace(big * .15, head, 24), np.full(24, mid)], -1)
    bits(layer, element, path, r * 0.7, unit, beat)
    small: Rgba = np.asarray(layer.reduce(2))
    return small


def impact(element: Element, side: int, age: float, beat: int = 0) -> Rgba:
    """What a blow leaves behind: it bursts at once and breaks up. ``age`` goes from 0 to 1."""
    big = side * 2
    reach = big * (0.13 + 0.14 * math.sqrt(age))
    layer = flare((big, big), (big / 2, big * 0.54), reach, element, big * 1.6, beat)
    if age > 0.35:  # a hole opens in the middle
        hole = Image.new("L", (big, big))
        r = reach * 1.25 * (age - 0.2)
        ImageDraw.Draw(hole).ellipse([big / 2 - r, big * .54 - r, big / 2 + r, big * .54 + r], fill=255)
        cut = np.asarray(hole.filter(ImageFilter.GaussianBlur(r * 0.2))) > 127 + 120 * _sample(
            element.name, (big, big), big, beat)
        pixels = np.asarray(layer).copy()
        pixels[cut, 3] = 0
        layer = Image.fromarray(pixels)
    small: Rgba = np.asarray(layer.reduce(2))
    return small
