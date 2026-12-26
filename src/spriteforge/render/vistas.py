"""Places for the backgrounds: beach, sea floor, swamp, clouds, castle, farm, jungle and more.

Each one draws three layers, from far to near, on a canvas that repeats sideways: everything is put
with ``x`` modulo the width, so no piece is ever cut at the border.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import parse_hex, ramp
from spriteforge.render.noise import periodic_noise

Rgba = NDArray[np.uint8]
Floats = NDArray[np.float64]
Tone = NDArray[np.uint8]
Ints = NDArray[np.int64]
Point = tuple[float, float]


def tone(colour: str) -> Tone:
    return np.array(parse_hex(colour), np.uint8)


@dataclass
class Sheet:
    """One layer, with the few shapes that the places are made of. Lengths are parts of the height."""

    px: Rgba
    tones: Tone  # shade, base, light and rim
    rng: np.random.Generator

    @property
    def h(self) -> int:
        return int(self.px.shape[0])

    @property
    def w(self) -> int:
        return int(self.px.shape[1])

    @property
    def wide(self) -> float:
        return self.w / self.h

    def put(self, ys: Ints, xs: Ints, colour: Tone) -> None:
        keep = (ys >= 0) & (ys < self.h)
        self.px[ys[keep], xs[keep] % self.w] = (*colour, 255)

    def _grid(self, x0: float, y0: float, x1: float, y1: float) -> tuple[Ints, Ints]:
        h = self.h
        ys, xs = np.mgrid[int(np.floor(y0 * h)) - 1:int(np.ceil(y1 * h)) + 2,
                          int(np.floor(x0 * h)) - 1:int(np.ceil(x1 * h)) + 2]
        return ys, xs

    def shape(self, points: list[Point], colour: Tone) -> None:
        """A filled polygon."""
        px, py = (np.array(p) for p in zip(*points, strict=True))
        ys, xs = self._grid(px.min(), py.min(), px.max(), py.max())
        x, y = (xs + 0.5) / self.h, (ys + 0.5) / self.h
        inside = np.zeros(xs.shape, bool)
        for ax, ay, bx, by in zip(px, py, np.roll(px, -1), np.roll(py, -1), strict=True):
            if ay != by:
                inside ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
        self.put(ys[inside], xs[inside], colour)

    def box(self, x0: float, y0: float, x1: float, y1: float, colour: Tone) -> None:
        self.shape([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], colour)

    def disc(self, x: float, y: float, r: float, colour: Tone, flat: float = 1.0,
             floor: float = np.inf) -> None:
        ys, xs = self._grid(x - r, y - r * flat, x + r, y + r * flat)
        on = np.hypot((xs + 0.5) / self.h - x, ((ys + 0.5) / self.h - y) / flat) < max(r, 0.6 / self.h)
        on &= ys < floor * self.h
        self.put(ys[on], xs[on], colour)

    def line(self, points: list[Point], thick: float, colour: Tone, end: float | None = None) -> None:
        """A bent stroke that may get thinner."""
        last = thick if end is None else end
        steps = max(2, int(sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairwise(points))
                           * self.h * 1.6))
        at = np.linspace(0, len(points) - 1, steps)
        xs = np.interp(at, range(len(points)), [p[0] for p in points])
        ys = np.interp(at, range(len(points)), [p[1] for p in points])
        for x, y, t in zip(xs, ys, np.linspace(0, 1, steps), strict=True):
            self.disc(float(x), float(y), (thick + (last - thick) * t) / 2, colour)

    def ground(self, level: float, wave: float, cells: int, edge: bool = True) -> Floats:
        """Land down to the bottom. Gives its height at each column, as a part of the canvas."""
        soft = periodic_noise(self.w, 1, cells, 1, self.rng)[0]
        top = level + (0.5 - soft) * wave
        rows = (np.arange(self.h)[:, None] + 0.5) / self.h
        self.px[rows >= top[None, :]] = (*self.tones[1], 255)
        if edge:
            rim = (rows >= top[None, :]) & (rows < top[None, :] + max(0.014, 1.5 / self.h))
            self.px[rim, :3] = self.tones[2]
        return np.asarray(top)

    def height(self, top: Floats, x: float) -> float:
        return float(top[int(x * self.h) % self.w])

    def spread(self, gap: float, least: int = 2) -> list[float]:
        """Places along the layer, about ``gap`` apart and never in a row like soldiers."""
        count = max(least, round(self.wide / gap))
        return [(k + self.rng.uniform(0.22, 0.78)) * self.wide / count for k in range(count)]

    def pick(self, low: float, high: float) -> float:
        return float(self.rng.uniform(low, high))


def _mist(s: Sheet, colour: Tone, y: float, cells: int = 5) -> None:
    top = y + (0.5 - periodic_noise(s.w, 1, cells, 1, s.rng)[0]) * 0.10
    rows, cols = np.mgrid[0:s.h, 0:s.w]
    deep = rows / s.h - top[None, :]
    on = (deep > 0.06) | ((deep > 0) & ((rows + cols) % 2 == 0))
    s.px[on] = (*colour, 255)


def _palm(s: Sheet, x: float, foot: float, tall: float, trunk: Tone) -> None:
    lean = s.pick(-0.22, 0.22) * tall
    top = (x + lean, foot - tall)
    path = [(x, foot), (x + lean * 0.25, foot - tall * 0.5), top]
    s.line(path, tall * 0.085, trunk[0], tall * 0.055)
    s.line([(px - tall * 0.012, py) for px, py in path], tall * 0.04, trunk[2], tall * 0.026)
    for shade, drop in ((0, 0.03), (1, 0.0), (2, -0.022)):
        for a in (-168, -140, -108, -72, -40, -12):
            way = np.radians(a)
            reach = tall * (0.40 if shade < 2 else 0.30)
            mid = (top[0] + reach * 0.55 * np.cos(way),
                   top[1] + reach * 0.50 * np.sin(way) + drop * tall)
            tip = (top[0] + reach * 1.05 * np.cos(way),
                   top[1] + reach * (0.52 * np.sin(way) + 0.46) + drop * tall)
            s.line([top, mid, tip], tall * (0.095 if shade < 2 else 0.035), s.tones[shade], tall * 0.02)
    for dx in (-0.045, 0.035):
        s.disc(top[0] + dx * tall, top[1] + 0.055 * tall, tall * 0.045, trunk[0])


def _bare_tree(s: Sheet, x: float, foot: float, tall: float, moss: Tone | None = None) -> None:
    """A dead tree; with ``moss``, long beards hang from its branches."""
    s.shape([(x - tall * 0.13, foot), (x - tall * 0.045, foot - tall * 0.22),
             (x + tall * 0.045, foot - tall * 0.22), (x + tall * 0.13, foot)], s.tones[1])
    crown = (x + s.pick(-0.06, 0.06) * tall, foot - tall * 0.62)
    s.line([(x, foot), crown], tall * 0.10, s.tones[1], tall * 0.07)
    s.line([(x - tall * 0.03, foot), (crown[0] - tall * 0.018, crown[1])], tall * 0.026, s.tones[2])
    for sign in (-1, 1):
        for up, out, rise in ((0.02, 0.30, 0.26), (0.16, 0.36, 0.10), (-0.02, 0.10, 0.38)):
            root = (crown[0], crown[1] + up * tall)
            bend = (root[0] + sign * out * 0.6 * tall, root[1] - rise * 0.35 * tall)
            tip = (root[0] + sign * out * tall, root[1] - rise * tall)
            s.line([root, bend, tip], tall * 0.05, s.tones[1], tall * 0.012)
            fork = (bend[0] + sign * 0.15 * tall, bend[1] - 0.03 * tall)
            s.line([bend, fork], tall * 0.026, s.tones[1], tall * 0.010)
            if moss is not None:
                for at in (bend, fork, tip):
                    s.line([at, (at[0], at[1] + s.pick(0.08, 0.20) * tall)], tall * 0.045, moss,
                           tall * 0.012)


def _cloud(s: Sheet, x: float, y: float, size: float, light: Tone, mid: Tone, dark: Tone) -> None:
    puffs = [(k * size * 0.62, size * (0.62 - 0.12 * abs(k)) * s.pick(0.85, 1.15)) for k in range(-3, 4)]
    for colour, off, cut in ((dark, 0.0, 0.34), (mid, -0.10, 0.20), (light, -0.24, 0.02)):
        for dx, r in puffs:
            s.disc(x + dx, y + off * size, r * (1 if off == 0 else 0.92), colour, 0.86, y + cut * size)


def _house(s: Sheet, x: float, foot: float, size: float, wall: Tone, roof: Tone, lit: Tone) -> None:
    half, high = size * 0.42, size * 0.46
    s.box(x - half, foot - high, x + half, foot + size * 0.2, wall[1])
    s.box(x - half, foot - high, x - half * 0.80, foot + size * 0.2, wall[2])
    s.box(x + half * 0.72, foot - high, x + half, foot + size * 0.2, wall[0])
    s.box(x + half * 0.34, foot - size * 0.98, x + half * 0.60, foot - high, wall[0])
    peak = foot - size * 0.92
    s.shape([(x - half * 1.24, foot - high * 0.94), (x - half * 0.5, peak), (x + half * 0.5, peak),
             (x + half * 1.24, foot - high * 0.94)], roof[1])
    s.shape([(x - half * 1.24, foot - high * 0.94), (x - half * 0.5, peak), (x - half * 0.26, peak),
             (x - half * 0.94, foot - high * 0.94)], roof[2])
    s.box(x - half * 1.24, foot - high * 0.98, x + half * 1.24, foot - high * 0.86, roof[0])
    s.box(x - half * 0.14, foot - high * 0.56, x + half * 0.22, foot + size * 0.2, roof[0])
    for dx in (-0.56, 0.52):
        s.box(x + half * (dx - 0.15), foot - high * 0.60, x + half * (dx + 0.15),
              foot - high * 0.26, lit)


def _fence(s: Sheet, level: Callable[[float], float], tall: float, tones: Tone) -> None:
    count = max(4, round(s.wide / (tall * 0.95)))
    for k in range(count):
        x = k * s.wide / count
        after = (k + 1) * s.wide / count
        for up in (0.40, 0.76):
            a, b = level(x) - tall * up, level(after) - tall * up
            s.line([(x, a), (after, b)], tall * 0.13, tones[0])
            s.line([(x, a - tall * 0.03), (after, b - tall * 0.03)], tall * 0.06, tones[2])
    for k in range(count):
        x = k * s.wide / count
        s.box(x - tall * 0.08, level(x) - tall, x + tall * 0.08, level(x) + tall * 0.1, tones[1])
        s.box(x - tall * 0.08, level(x) - tall, x - tall * 0.02, level(x) + tall * 0.1, tones[2])


def _shades(colour: str) -> Tone:
    return np.array([parse_hex(c) for c in ramp(colour, 4, 0.62)], np.uint8)


# --- places -----------------------------------------------------------------------------------------
def _beach(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:  # islands and the sea, with glints
        for x in s.spread(0.8):
            size = s.pick(0.16, 0.30)
            s.disc(x, 0.60, size, s.tones[0], 0.42, 0.60)
            s.disc(x - size * 0.12, 0.60, size * 0.80, s.tones[1], 0.40, 0.60)
        sea = _shades("#2f8fc0")
        s.box(0, 0.58, s.wide, 1.0, sea[1])
        s.box(0, 0.58, s.wide, 0.592, sea[3])
        for row in np.linspace(0.62, 0.86, 9):
            for x in s.spread(0.22):
                s.box(x, float(row), x + s.pick(0.03, 0.10), float(row) + 0.008, sea[2])
    elif i == 1:  # foam along the shore, and palms
        wash = s.ground(0.755, 0.05, 5, False)
        rows = (np.arange(s.h)[:, None] + 0.5) / s.h
        s.px[(rows >= wash[None, :] - 0.014) & (rows < wash[None, :] + 0.010)] = (244, 250, 250, 255)
        keep, s.tones = s.tones, _shades("#3f9a58")
        for x in s.spread(0.52):
            _palm(s, x, s.height(wash, x) + 0.03, s.pick(0.34, 0.50), _shades("#9a6a44"))
        s.tones = keep
    else:
        top = s.ground(0.88, 0.07, 4)
        for x in s.spread(0.30):
            y = s.height(top, x) + s.pick(0.03, 0.08)
            s.disc(x, y, 0.018, s.tones[3], 0.7)
            s.disc(x + 0.15, y + 0.02, 0.009, s.tones[0])
        for x in s.spread(1.1, 1):  # a parasol
            y = s.height(top, x) + 0.03
            s.line([(x, y), (x + 0.03, y - 0.23)], 0.014, tone("#f2ede0"))
            s.disc(x + 0.03, y - 0.19, 0.15, tone("#e0503f"), 0.72, y - 0.19)
            for left, right in ((-0.10, -0.045), (0.02, 0.075)):  # stripes that meet at the top
                s.shape([(x + 0.03 + left * 0.25, y - 0.296), (x + 0.03 + right * 0.25, y - 0.296),
                         (x + 0.03 + right * 0.9, y - 0.25), (x + 0.03 + right, y - 0.19),
                         (x + 0.03 + left, y - 0.19), (x + 0.03 + left * 0.9, y - 0.25)],
                        tone("#f6efe0"))


def _coral(s: Sheet, x: float, foot: float, tall: float, tones: Tone) -> None:
    for dx, up in ((-0.42, 0.72), (0.40, 0.80), (0.0, 1.0), (-0.20, 0.92), (0.22, 0.62)):
        path = [(x, foot), (x + dx * tall * 0.5, foot - up * tall * 0.4),
                (x + dx * tall, foot - up * tall)]
        s.line(path, tall * 0.17, tones[1], tall * 0.12)
        s.line([(a - tall * 0.03, b) for a, b in path], tall * 0.05, tones[3], tall * 0.05)
        s.disc(path[-1][0], path[-1][1], tall * 0.09, tones[2])


def _weed(s: Sheet, x: float, foot: float, tall: float, tones: Tone) -> None:
    phase = s.pick(0, 6)
    path = [(float(x + 0.10 * tall * np.sin(phase + 5.5 * t)), float(foot - tall * t))
            for t in np.linspace(0, 1, 9)]
    s.line(path, tall * 0.055, tones[1], tall * 0.02)
    for k, (px, py) in enumerate(path[1:-1]):
        sign = 1 if k % 2 else -1
        s.line([(px, py), (px + sign * tall * 0.12, py - tall * 0.08)], tall * 0.07,
               tones[2 if sign < 0 else 0], tall * 0.02)


def _sea(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        rows, cols = np.mgrid[0:s.h, 0:s.w]
        slant = (cols + rows * 0.45) / s.w * max(3, round(s.wide * 2.6)) % 1  # rays from the surface
        ray = (slant < 0.26) & (rows < s.h * (0.40 + 0.30 * np.sin(cols / s.w * 6 * np.pi)))
        s.px[ray & ((rows + cols) % 2 == 0)] = (*sky[0], 255)
        top = s.ground(0.66, 0.34, 6, False)
        for x in s.spread(0.6):
            s.disc(x, s.height(top, x) + 0.04, s.pick(0.10, 0.17), s.tones[1], 1.1)
        for _ in range(2):  # shoals of small fish
            x, y = s.pick(0, s.wide), s.pick(0.24, 0.46)
            for _ in range(7):
                a, b = x + s.pick(-0.16, 0.16), y + s.pick(-0.07, 0.07)
                s.disc(a, b, 0.017, s.tones[0], 0.55)
                s.shape([(a - 0.014, b), (a - 0.034, b - 0.014), (a - 0.034, b + 0.014)], s.tones[0])
    elif i == 1:
        top = s.ground(0.80, 0.16, 5)
        for k, x in enumerate(s.spread(0.17)):
            y = s.height(top, x) + 0.02
            if k % 3:
                _weed(s, x, y, s.pick(0.20, 0.44), _shades("#2f9a80"))
            else:
                _coral(s, x, y, s.pick(0.13, 0.20), _shades("#a85a9c"))
        for _ in range(round(12 * s.wide)):
            x, y, r = s.pick(0, s.wide), s.pick(0.08, 0.70), s.pick(0.006, 0.016)
            s.disc(x, y, r, sky[1])
            s.disc(x - r * 0.3, y - r * 0.3, r * 0.4, tone("#ffffff"))
    else:
        top = s.ground(0.90, 0.06, 4)
        for k, x in enumerate(s.spread(0.24)):
            y = s.height(top, x) + 0.03
            if k % 4 == 3:
                for size, level in ((0.055, 0), (0.046, 1), (0.026, 2)):
                    s.disc(x - (0.055 - size) * 0.4, y - (0.055 - size) * 0.4, size,
                           _shades("#5f7f9a")[level], 0.72)
            else:
                _coral(s, x, y, s.pick(0.12, 0.19), _shades(("#e8604f", "#f0a03c", "#d8548c")[k % 3]))


def _swamp(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for x in s.spread(0.22):
            _bare_tree(s, x, 0.80, s.pick(0.42, 0.60))
        _mist(s, s.tones[2], 0.66)
    elif i == 1:
        top = s.ground(0.78, 0.06, 5)
        for x in s.spread(0.55):
            _bare_tree(s, x, s.height(top, x) + 0.03, s.pick(0.52, 0.72), _shades("#6f8a4a")[1])
    else:  # still water, with lily pads and cattails
        water = _shades("#4a6a52")
        s.box(0, 0.86, s.wide, 1.0, water[1])
        for row in (0.875, 0.905, 0.945, 0.975):
            for x in s.spread(0.24):
                s.box(x, row, x + s.pick(0.05, 0.14), row + 0.008, water[2 if row < 0.92 else 0])
        pad = _shades("#6fae4a")
        for k, x in enumerate(s.spread(0.26)):
            y = s.pick(0.90, 0.97)
            s.disc(x, y + 0.006, 0.038, pad[0], 0.36)
            s.disc(x, y, 0.036, pad[2], 0.36)
            if k % 3 == 0:
                for dx in (-0.012, 0, 0.012):
                    s.disc(x + dx, y - 0.014 - 0.006 * (dx == 0), 0.010, tone("#f2a6c8"))
        for x in s.spread(0.42):
            for dx, tall in ((-0.05, 0.17), (-0.02, 0.25), (0.012, 0.20), (0.045, 0.14)):
                tip = (x + dx * 1.7, 0.90 - tall)
                s.line([(x + dx, 0.90), tip], 0.012, s.tones[1], 0.008)
                s.line([tip, (tip[0], tip[1] + 0.055)], 0.024, tone("#6a432c"))


def _heights(s: Sheet, i: int, sky: Tone) -> None:
    white, soft, dark = tone("#ffffff"), s.tones[3], s.tones[1]
    if i == 1:  # islands that float, with grass, roots and a waterfall
        grass, earth = _shades("#5fb04a"), _shades("#9a7050")
        for k, x in enumerate(s.spread(0.72)):
            y, r = s.pick(0.38, 0.56), s.pick(0.15, 0.22)
            for t in np.linspace(0, 1, 12):
                size = r * (1 - t) ** 0.7
                at = x + r * 0.10 * float(np.sin(5 * t))
                s.disc(at, y + r * 1.05 * t, size, earth[1], 0.40)
                s.disc(at + size * 0.55, y + r * 1.05 * t, size * 0.45, earth[0], 0.40)
            s.disc(x, y, r * 1.06, grass[0], 0.32)
            s.disc(x, y - 0.012, r * 1.02, grass[1], 0.28)
            s.disc(x - r * 0.2, y - 0.022, r * 0.66, grass[2], 0.18)
            if k % 2:
                s.line([(x + r * 0.62, y), (x + r * 0.66, y + r * 1.5)], 0.030, tone("#bfe6f6"), 0.012)
            for dx, tall in ((-0.45, 0.13), (0.10, 0.17)):
                s.line([(x + dx * r, y - 0.01), (x + dx * r, y - tall * 0.6)], 0.018, earth[0])
                for off, level in ((0.0, 0), (-0.014, 1), (-0.030, 2)):
                    s.disc(x + dx * r + off * 0.6, y - tall * 0.8 + off, 0.052 - 0.014 * level,
                           grass[level])
        return
    sea, puff, gap = (0.74, 0.20, 0.26) if i == 0 else (0.95, 0.24, 0.30)
    s.box(0, sea + puff * 0.05, s.wide, 1.0, soft if i else dark)
    for x in s.spread(gap):
        _cloud(s, x, sea + s.pick(-0.03, 0.03), puff * s.pick(0.8, 1.2), white if i else soft,
               soft if i else s.tones[2], s.tones[2] if i else dark)


def _tower(s: Sheet, x: float, foot: float, half: float, tall: float, roof: Tone | None) -> None:
    top = foot - tall
    s.box(x - half, top, x + half, foot + 0.3, s.tones[1])
    s.box(x - half, top, x - half * 0.55, foot + 0.3, s.tones[2])
    s.box(x + half * 0.5, top, x + half, foot + 0.3, s.tones[0])
    s.box(x - half * 1.22, top, x + half * 1.22, top + half * 0.45, s.tones[0])
    for k in range(4):
        left = x + half * 1.22 * (-1 + k * 0.571)
        s.box(left, top - half * 0.42, left + half * 0.34, top + half * 0.05, s.tones[1 if k else 2])
    if roof is not None:
        s.shape([(x - half * 1.05, top), (x, top - half * 3.0), (x + half * 1.05, top)], roof[1])
        s.shape([(x - half * 1.05, top), (x, top - half * 3.0), (x - half * 0.35, top)], roof[2])
        s.line([(x, top - half * 2.9), (x, top - half * 4.0)], half * 0.12, s.tones[0])
        s.shape([(x, top - half * 4.0), (x + half * 0.95, top - half * 3.7), (x, top - half * 3.35)],
                roof[3])
    slit = top + half * 1.3
    while slit < foot - half * 0.4:
        s.box(x - half * 0.14, slit, x + half * 0.14, slit + half * 0.55, tone("#ffd98a"))
        slit += half * 2.2


def _castle(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        s.ground(0.70, 0.30, 5)
    elif i == 1:
        s.ground(0.82, 0.05, 4)
        roof = _shades("#a8404c")
        for x in s.spread(1.5, 1):
            for dx, half, tall in ((-0.40, 0.055, 0.26), (0.40, 0.055, 0.26)):
                _tower(s, x + dx, 0.82, half, tall, roof)
            s.box(x - 0.40, 0.66, x + 0.40, 0.9, s.tones[1])
            for k in range(16):
                s.box(x - 0.40 + 0.05 * k, 0.635, x - 0.375 + 0.05 * k, 0.665, s.tones[2])
            for dx, half, tall in ((-0.20, 0.060, 0.38), (0.20, 0.060, 0.34), (0.0, 0.088, 0.44)):
                _tower(s, x + dx, 0.82, half, tall, roof)
            s.disc(x, 0.77, 0.052, s.tones[0])
            s.box(x - 0.052, 0.77, x + 0.052, 0.9, s.tones[0])
    else:  # the wall that one walks on, of stone blocks
        top = 0.86
        s.box(0, top, s.wide, 1.0, s.tones[1])
        count = max(4, round(s.wide / 0.16))
        step = s.wide / count
        for k in range(count):
            s.box(k * step, top - 0.07, (k + 0.56) * step, top, s.tones[1])
            s.box(k * step, top - 0.07, (k + 0.56) * step, top - 0.056, s.tones[2])
            s.box((k + 0.48) * step, top - 0.056, (k + 0.56) * step, top, s.tones[0])
        for row in range(3):
            y = top + 0.012 + 0.048 * row
            s.box(0, y - 0.008, s.wide, y, s.tones[0])
            for k in range(count):
                x = (k + 0.5 * (row % 2)) * step
                s.box(x, y, x + 0.010, y + 0.04, s.tones[0])
                s.box(x + 0.016, y + 0.004, x + step * 0.5, y + 0.012, s.tones[2])


def _farm(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        s.ground(0.66, 0.20, 4)
    elif i == 1:
        top = s.ground(0.76, 0.10, 3)
        rows, cols = np.mgrid[0:s.h, 0:s.w]
        deep = rows / s.h - top[None, :]
        lines = (np.floor(cols / s.w * max(2, round(s.wide * 1.2)) * 2) % 2 == 0) & (
            (deep * s.h).astype(int) % max(3, s.h // 40) == 0) & (deep > 0.03)
        s.px[lines, :3] = s.tones[0]  # furrows in every other field
        for x in s.spread(1.5, 1):
            y = s.height(top, x) + 0.02
            red, cream = _shades("#b8443c"), tone("#f4ead4")
            s.box(x - 0.13, y - 0.15, x + 0.13, y + 0.05, red[1])
            s.box(x - 0.13, y - 0.15, x - 0.10, y + 0.05, red[2])
            s.shape([(x - 0.155, y - 0.145), (x - 0.105, y - 0.235), (x, y - 0.285),
                     (x + 0.105, y - 0.235), (x + 0.155, y - 0.145)], red[0])
            s.shape([(x - 0.115, y - 0.145), (x - 0.080, y - 0.215), (x, y - 0.255),
                     (x + 0.080, y - 0.215), (x + 0.115, y - 0.145)], red[1])
            s.box(x - 0.052, y - 0.10, x + 0.052, y + 0.05, cream)
            s.box(x - 0.042, y - 0.09, x + 0.042, y + 0.05, red[0])
            s.line([(x - 0.042, y - 0.09), (x + 0.042, y + 0.02)], 0.012, cream)
            s.box(x - 0.022, y - 0.20, x + 0.022, y - 0.16, cream)
            mill = x + s.wide / max(1, round(s.wide / 1.5)) * 0.5
            y = s.height(top, mill) + 0.02
            s.shape([(mill - 0.055, y), (mill - 0.032, y - 0.27), (mill + 0.032, y - 0.27),
                     (mill + 0.055, y)], tone("#e8dcc4"))
            s.shape([(mill + 0.014, y), (mill + 0.012, y - 0.27), (mill + 0.032, y - 0.27),
                     (mill + 0.055, y)], tone("#c4b094"))
            s.shape([(mill - 0.042, y - 0.265), (mill, y - 0.33), (mill + 0.042, y - 0.265)],
                    tone("#8a5038"))
            for a in (28, 118, 208, 298):
                c, d = np.cos(np.radians(a)), np.sin(np.radians(a))
                hub = (mill, y - 0.275)
                s.line([hub, (hub[0] + 0.15 * c, hub[1] + 0.15 * d)], 0.012, tone("#6a4a38"))
                s.shape([(hub[0] + 0.04 * c, hub[1] + 0.04 * d), (hub[0] + 0.15 * c, hub[1] + 0.15 * d),
                         (hub[0] + 0.15 * c - 0.036 * d, hub[1] + 0.15 * d + 0.036 * c),
                         (hub[0] + 0.04 * c - 0.036 * d, hub[1] + 0.04 * d + 0.036 * c)], cream)
    else:  # maize behind a fence
        corn = _shades("#5f9a3c")
        for x in s.spread(0.055):
            tall = s.pick(0.18, 0.26)
            s.line([(x, 0.92), (x, 0.92 - tall)], 0.014, corn[0])
            for t, sign in ((0.35, -1), (0.50, 1), (0.66, -1), (0.80, 1)):
                y = 0.92 - tall * t
                s.line([(x, y), (x + sign * 0.030, y - 0.030), (x + sign * 0.052, y - 0.010)], 0.014,
                       corn[1 if sign > 0 else 2], 0.006)
            s.line([(x + 0.010, 0.92 - tall * 0.62), (x + 0.012, 0.92 - tall * 0.42)], 0.022,
                   tone("#f0c24a"))
        top = s.ground(0.90, 0.03, 4)
        _fence(s, lambda x: s.height(top, x) + 0.03, 0.13, _shades("#a8784e"))


def _jungle(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        s.ground(0.56, 0.16, 5, False)
        for x in s.spread(0.20):
            y, r = s.pick(0.42, 0.58), s.pick(0.10, 0.16)
            s.disc(x, y, r, s.tones[1])
            s.disc(x - r * 0.25, y - r * 0.30, r * 0.60, s.tones[2])
    elif i == 1:
        top = s.ground(0.80, 0.08, 5)
        bark = _shades("#6a5240")
        for x in s.spread(0.62):  # trunks that go up out of the picture
            foot, half = s.height(top, x) + 0.03, s.pick(0.035, 0.055)
            s.shape([(x - half * 2.4, foot), (x - half, foot - 0.16), (x - half * 0.9, -0.02),
                     (x + half * 0.9, -0.02), (x + half, foot - 0.16), (x + half * 2.4, foot)], bark[1])
            s.line([(x - half * 0.7, foot - 0.14), (x - half * 0.62, 0)], half * 0.4, bark[2])
            s.line([(x + half * 0.7, foot - 0.14), (x + half * 0.62, 0)], half * 0.5, bark[0])
        for x in s.spread(0.13):  # the roof of leaves
            r = s.pick(0.09, 0.15)
            s.disc(x, 0.02, r, s.tones[0])
            s.disc(x - 0.015, -0.005, r * 0.86, s.tones[1])
            s.disc(x - 0.03, -0.02, r * 0.55, s.tones[2])
        for x in s.spread(0.34):  # lianas
            low, end = s.pick(0.22, 0.44), x + s.pick(0.16, 0.30)
            path = [(float(x + (end - x) * t), float(0.04 + low * (1 - (2 * t - 1) ** 2)))
                    for t in np.linspace(0, 1, 11)]
            s.line(path, 0.012, s.tones[0])
            for px, py in path[2:-2:2]:
                s.line([(px, py), (px + 0.008, py + 0.040)], 0.020, s.tones[2], 0.006)
        for x in s.spread(0.8):
            _palm(s, x, s.height(top, x) + 0.03, s.pick(0.26, 0.36), bark)
    else:
        s.ground(0.94, 0.03, 4)
        for x in s.spread(0.17):  # ferns and big leaves
            tall = s.pick(0.14, 0.24)
            for a in (-150, -122, -90, -58, -30):
                c, d = np.cos(np.radians(a)), np.sin(np.radians(a))
                tip = (x + tall * c, 0.97 + tall * d)
                mid = (x + tall * 0.5 * c, 0.97 + tall * 0.66 * d)
                s.line([(x, 0.98), mid], 0.016, s.tones[1], 0.050)
                s.line([mid, tip], 0.050, s.tones[1 if a > -90 else 2], 0.006)
                s.line([(x, 0.98), mid, tip], 0.008, s.tones[0])


def _graves(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:  # a manor on a hill
        top = s.ground(0.68, 0.24, 3)
        for x in [float(np.argmin(top)) / s.h]:
            y, lit = s.height(top, x) + 0.02, tone("#f2c85a")
            for dx, half, tall in ((-0.10, 0.034, 0.18), (0.0, 0.085, 0.12), (0.095, 0.030, 0.23)):
                s.box(x + dx - half, y - tall, x + dx + half, y + 0.05, s.tones[0])
                s.shape([(x + dx - half * 1.25, y - tall), (x + dx, y - tall - 0.10),
                         (x + dx + half * 1.25, y - tall)], s.tones[0])
                s.box(x + dx - 0.009, y - tall + 0.03, x + dx + 0.009, y - tall + 0.056, lit)
            for dx in (-0.045, 0.045):
                s.box(x + dx - 0.009, y - 0.08, x + dx + 0.009, y - 0.052, lit)
    elif i == 1:
        top = s.ground(0.80, 0.08, 4)
        for x in s.spread(0.50):
            _bare_tree(s, x, s.height(top, x) + 0.03, s.pick(0.36, 0.52))
        _mist(s, s.tones[2], 0.84, 6)
    else:
        top = s.ground(0.90, 0.04, 4)
        iron = tone("#241f33")
        count = max(8, round(s.wide / 0.055))
        for k in range(count):  # railings behind the graves
            x = k * s.wide / count
            s.box(x - 0.005, 0.76, x + 0.005, 0.92, iron)
            s.shape([(x - 0.013, 0.765), (x, 0.735), (x + 0.013, 0.765)], iron)
        for y in (0.785, 0.875):
            s.box(0, y, s.wide, y + 0.010, iron)
        rock = _shades("#8c8aa0")
        for k, x in enumerate(s.spread(0.30)):
            y, r = s.height(top, x) + 0.035, s.pick(0.040, 0.052)
            if k % 3 == 1:  # a cross
                for a, b, c, d in ((-0.014, 0.17, 0.014, 0), (-0.046, 0.135, 0.046, 0.107)):
                    s.box(x + a, y - b, x + c, y - d, rock[1])
                    s.box(x + a, y - b, x + a + 0.010, y - d, rock[2])
            else:
                for size, off, level in ((1.0, 0.0, 0), (0.88, -0.005, 1)):
                    s.disc(x + off, y - 0.085, r * size, rock[level])
                    s.box(x + off - r * size, y - 0.085, x + off + r * size, y, rock[level])
                s.box(x - r * 0.85, y - 0.09, x - r * 0.62, y, rock[2])
                for up in (0.088, 0.066):
                    s.box(x - r * 0.42, y - up, x + r * 0.42, y - up + 0.009, rock[0])
            s.disc(x, y + 0.006, r * 1.5, s.tones[1], 0.26)


def _village(s: Sheet, i: int, sky: Tone) -> None:
    lit = tone("#ffdf8c")
    if i == 0:
        s.ground(0.62, 0.26, 5)
    elif i == 1:
        top = s.ground(0.76, 0.07, 4)
        walls = ("#e4d0a8", "#d8b08c", "#e8dcc8")
        roofs = ("#b8543c", "#4f6f9c", "#8a5a3c", "#5f8a5a")
        for k, x in enumerate(s.spread(0.34)):
            _house(s, x, s.height(top, x) + 0.03, s.pick(0.24, 0.32), _shades(walls[k % 3]),
                   _shades(roofs[k % 4]), lit)
    else:
        top = s.ground(0.90, 0.03, 4)
        leaf = _shades("#4f8f45")
        for x in s.spread(0.26):
            y = s.height(top, x) + 0.02
            for dx, r in ((-0.045, 0.045), (0.045, 0.042), (0.0, 0.058)):
                s.disc(x + dx, y - r * 0.5, r, leaf[0])
                s.disc(x + dx - 0.007, y - r * 0.5 - 0.009, r * 0.82, leaf[1])
                s.disc(x + dx - 0.015, y - r * 0.5 - 0.020, r * 0.42, leaf[2])
        _fence(s, lambda x: s.height(top, x) + 0.03, 0.11, _shades("#e6dcc8"))
        for x in s.spread(0.95, 1):  # street lamps
            y = s.height(top, x) + 0.03
            s.line([(x, y), (x, y - 0.30)], 0.018, tone("#3a3448"))
            s.shape([(x - 0.032, y - 0.36), (x + 0.032, y - 0.36), (x + 0.020, y - 0.295),
                     (x - 0.020, y - 0.295)], lit)
            s.shape([(x - 0.044, y - 0.355), (x, y - 0.40), (x + 0.044, y - 0.355)], tone("#3a3448"))


def _factory(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        s.box(0, 0.70, s.wide, 1.0, s.tones[1])
        for x in s.spread(0.32):
            half, top = s.pick(0.026, 0.042), s.pick(0.30, 0.46)
            for k in range(6):
                s.disc(x + 0.040 * k, top - 0.030 - 0.028 * k, 0.026 + 0.010 * k, s.tones[2])
            s.shape([(x - half * 1.3, 0.72), (x - half, top), (x + half, top), (x + half * 1.3, 0.72)],
                    s.tones[1])
            for y in (top + 0.03, top + 0.10):
                s.box(x - half * 1.05, y, x + half * 1.05, y + 0.024, s.tones[0])
    elif i == 1:
        s.box(0, 0.80, s.wide, 1.0, s.tones[1])
        count = max(2, round(s.wide / 0.62))
        step = s.wide / count
        for k in range(count):  # halls with a saw roof, and a tank beside each
            x = k * step
            s.box(x, 0.62, x + step * 0.62, 0.9, s.tones[1])
            for j in range(3):
                left = x + step * 0.2067 * j
                s.shape([(left, 0.625), (left, 0.52), (left + step * 0.2067, 0.625)], s.tones[0])
                s.shape([(left + 0.008, 0.61), (left + 0.008, 0.545), (left + step * 0.12, 0.61)],
                        tone("#f2b85a"))
                s.box(left + step * 0.05, 0.68, left + step * 0.15, 0.725, tone("#f2b85a"))
            middle = x + step * 0.81
            s.box(middle - 0.082, 0.60, middle + 0.082, 0.9, s.tones[1])
            s.disc(middle, 0.60, 0.082, s.tones[1], 0.55)
            s.box(middle - 0.070, 0.60, middle - 0.044, 0.9, s.tones[2])
            for y in (0.64, 0.74):
                s.box(middle - 0.082, y, middle + 0.082, y + 0.010, s.tones[0])
        s.line([(0, 0.795), (s.wide, 0.795)], 0.028, s.tones[0])
        s.line([(0, 0.789), (s.wide, 0.789)], 0.009, s.tones[3])
    else:  # a girder with rivets and warning stripes
        s.box(0, 0.88, s.wide, 1.0, s.tones[1])
        count = max(8, 2 * round(s.wide / 0.09))
        step = s.wide / count
        for k in range(count):
            x = k * step
            s.shape([(x, 0.905), (x + step * 0.5, 0.88), (x + step * 1.5, 0.88), (x + step, 0.905)],
                    tone("#e8b43a" if k % 2 else "#2f2b38"))
            s.disc(x + step * 0.5, 0.93, 0.008, s.tones[3])
        s.box(0, 0.905, s.wide, 0.913, s.tones[0])
        half = max(3, round(s.wide / 0.26))
        for k in range(half):
            x = k * s.wide / half
            s.box(x - 0.010, 0.76, x + 0.010, 0.88, s.tones[0])
        s.box(0, 0.755, s.wide, 0.775, s.tones[2])
        s.box(0, 0.815, s.wide, 0.827, s.tones[0])


def _candy(s: Sheet, i: int, sky: Tone) -> None:
    top = s.ground((0.62, 0.76, 0.90)[i], (0.26, 0.12, 0.05)[i], 4)
    rows, cols = np.mgrid[0:s.h, 0:s.w]
    drip = top + 0.045 + 0.026 * np.sin(np.arange(s.w) / s.w * 2 * np.pi * max(4, round(s.wide * 7)))
    on = (rows / s.h >= top[None, :]) & (rows / s.h < drip[None, :])
    s.px[on, :3] = s.tones[3]  # icing that runs down
    if i:
        sweets = ("#f05a7a", "#f2b43c", "#5fb8d8", "#9a6ad0")
        for k, x in enumerate(s.spread(0.32)):
            y, tall = s.height(top, x) + 0.02, s.pick(0.18, 0.30) * (1 if i == 1 else 0.8)
            if k % 2:  # a lollipop with a swirl
                r, sweet = tall * 0.36, _shades(sweets[(k + i) % 4])
                s.line([(x, y), (x, y - tall)], 0.014, tone("#ffffff"))
                s.disc(x, y - tall, r, sweet[1])
                turn = [(x + r * 0.86 * t * np.cos(11 * t), y - tall + r * 0.86 * t * np.sin(11 * t))
                        for t in np.linspace(0, 1, 26)]
                s.line(turn, r * 0.20, tone("#fff4f6"))
            else:  # a cane
                path = [(x, y), (x, y - tall)] + [(x + tall * 0.17 * (1 - np.cos(a)),
                                                  y - tall - tall * 0.19 * np.sin(a))
                                                 for a in np.linspace(0.2, np.pi, 9)]
                s.line(path, 0.034, tone("#fff6f4"))
                along = np.linspace(0, 1, 7)[:-1]
                for t in along:
                    s.line([(x - 0.016, y - tall * t - 0.02), (x + 0.016, y - tall * t - 0.045)], 0.018,
                           tone("#e0405a"))
                s.line(path[5:8], 0.034, tone("#e0405a"))
        speck = (rows / s.h > drip[None, :] + 0.02) & ((rows * 13 + cols * 7) % 71 < 2)
        for k, colour in enumerate(sweets):
            s.px[speck & ((rows // 3 + cols // 3) % 4 == k), :3] = tone(colour)


Draw = Callable[[Sheet, int, Tone], None]
VISTAS: dict[str, Draw] = {
    "beach": _beach, "sea": _sea, "swamp": _swamp, "heights": _heights, "castle": _castle, "farm": _farm,
    "jungle": _jungle, "graves": _graves, "village": _village, "factory": _factory, "candy": _candy,
}
# name, words, sky from top to horizon, colours of the layers from far to near, and what stands on them
PLACES: list[tuple[str, str, tuple[list[str], list[str], str]]] = [
    ("sea", r"fundo do mar|submers|subaquatic|submarin|debaixo d.?agua|recife|atlantida|"
     r"underwater|sea ?bed",
     (["#5fc0dc", "#3a9cc8", "#2a78b0", "#1f5892"], ["#23649c", "#2a7a94", "#d8c08c"], "sea")),
    ("beach", r"\bpraia|litoral|\bilha\b(?! voador| flutuant)|beach|seaside|tropical island",
     (["#3f9fe0", "#74c0ea", "#aadcf0", "#e2f2e6"], ["#7fb0a8", "#f0d8a0", "#e8c484"], "beach")),
    ("swamp", r"pantano|brejo|mangue|swamp|marsh|\bbog\b",
     (["#4a5f5c", "#66806c", "#8a9f78", "#b4bc8a"], ["#6f8a72", "#4a5c44", "#4f6f3f"], "swamp")),
    ("heights", r"nas nuvens|\bnuvens|ilhas? (?:voador|flutuant)|reino do ceu|\bceu\b|\bsky\b|clouds|"
     r"floating island",
     (["#3f8fe0", "#6fb4f0", "#a4d4f8", "#dcf0fc"], ["#b8d4ee", "#cfe2f4", "#d4e4f6"], "heights")),
    ("graves", r"cemiterio|tumulo|assombrad|halloween|graveyard|cemetery|haunted",
     (["#1a1436", "#33245a", "#5a3a7a", "#8a5a8c"], ["#4a3a6c", "#332a4e", "#2f3a44"], "graves")),
    ("castle", r"^(?!.*(?:caverna|masmorra|dungeon|\bcave)).*"  # inside, it is a cave
     r"(?:castelo|\breino|medieval|muralha|castle|kingdom|fortaleza)",
     (["#4f8fd0", "#84b8e0", "#bcdcec", "#f2ead0"], ["#8ab0b4", "#a8a4b4", "#7f7c90"], "castle")),
    ("farm", r"fazenda|\bsitio\b|lavoura|\broca\b|plantacao|celeiro|\bfarm|countryside",
     (["#4fa4e0", "#84c4ea", "#bce2ee", "#f4eed0"], ["#8cbc84", "#a4b84e", "#7f9a3f"], "farm")),
    ("jungle", r"selva|\bmata\b|amazonia|jungle|rainforest|floresta tropical",
     (["#6fc0a8", "#94d4a8", "#bce4ac", "#e4f2b4"], ["#6fae7c", "#3f8a50", "#2f7a42"], "jungle")),
    ("factory", r"fabrica|industri|usina|refinaria|factory|power plant|steampunk",
     (["#4a4458", "#7a5c62", "#b88468", "#e8b880"], ["#8a7078", "#5f5668", "#4a4656"], "factory")),
    ("candy", r"\bdoces?\b|guloseima|chocolate|algodao doce|candy|sweets",
     (["#8ac4f0", "#b8d4f6", "#f0cce8", "#fde4ec"], ["#f0b8d0", "#e494b8", "#a8694a"], "candy")),
    ("village", r"\bvila\b|vilarejo|aldeia|cidadezinha|povoado|village|\btown\b",
     (["#4f9fdc", "#84c0e6", "#b8def0", "#f0f0dc"], ["#84b09a", "#7fae5a", "#6a9a48"], "village")),
    ("autumn", r"outono|autumn|\bfall forest",
     (["#7fb0cc", "#b0ccd0", "#e4dcbc", "#f8e4b4"], ["#b49a90", "#c8763c", "#b0502f"], "maples")),
    ("blossom", r"cerejeira|sakura|primavera|cherry blossom|spring",
     (["#7fbce6", "#acd4f0", "#d8e6f4", "#fbe8ee"], ["#b8b4d0", "#eca4c0", "#e07ea4"], "cherries")),
]


LAND = {"maples": "#b08a4a", "cherries": "#86b05e"}  # the ground under trees of another colour
LAMPS = [tone(c) for c in ("#ffd98a", "#ffdf8c", "#f2b85a", "#f2c85a")]  # these shine in the dark


def draw_layer(kind: str, layer: Rgba, tones: Tone, i: int, sky: list[str], rng: np.random.Generator,
               light: tuple[tuple[int, int, int], float] | None = None) -> None:
    """Draw one layer. ``light`` is a colour, and how much of it falls on everything but the lamps."""
    glow = np.array([parse_hex(c) for c in sky[:2]], np.uint8)
    VISTAS[kind](Sheet(layer, tones, rng), i, glow)
    if light:
        tint, much = light
        lamp = np.any([(layer[..., :3] == c).all(-1) for c in LAMPS], axis=0)
        dim = (layer[..., :3] * (1 - much) + np.array(tint) * much).astype(np.uint8)
        layer[~lamp & (layer[..., 3] > 0), :3] = dim[~lamp & (layer[..., 3] > 0)]
