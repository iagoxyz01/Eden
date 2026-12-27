"""More places for the backgrounds: countries, ruins, cities of tomorrow, other worlds and rooms.

The same rules as ``vistas``: three layers from far to near, and every piece wraps at the border.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from spriteforge.render.vistas import (
    LAMPS,
    VISTAS,
    Draw,
    Floats,
    Sheet,
    Tone,
    _bare_tree,
    _fence,
    _house,
    _mist,
    _palm,
    _shades,
    tone,
)

LAMP = LAMPS[0]
WHITE = tone("#fbfaf2")


# --- pieces -----------------------------------------------------------------------------------------
def _slab(s: Sheet, x0: float, y0: float, x1: float, y1: float, tones: Tone, rim: float = 0.12) -> None:
    """A box lit from the left."""
    side = min((x1 - x0) * rim, 0.02)
    s.box(x0, y0, x1, y1, tones[1])
    s.box(x0, y0, x0 + side, y1, tones[2])
    s.box(x1 - side * 1.6, y0, x1, y1, tones[0])


def _column(s: Sheet, x: float, foot: float, tall: float, tones: Tone, whole: bool = True) -> None:
    half = min(tall * 0.10, 0.045)
    _slab(s, x - half, foot - tall, x + half, foot, tones, 0.25)
    for dx in (-0.2, 0.25):
        s.box(x + dx * half, foot - tall, x + dx * half + 0.006, foot, tones[0])
    _slab(s, x - half * 1.5, foot - 0.025, x + half * 1.5, foot + 0.02, tones)
    if whole:
        _slab(s, x - half * 1.5, foot - tall - 0.03, x + half * 1.5, foot - tall, tones)
    else:  # it broke long ago
        s.shape(
            [
                (x - half, foot - tall),
                (x - half * 0.3, foot - tall - 0.05),
                (x + half * 0.3, foot - tall - 0.015),
                (x + half, foot - tall - 0.035),
                (x + half, foot - tall + 0.01),
                (x - half, foot - tall + 0.01),
            ],
            tones[1],
        )


def _arch(s: Sheet, x: float, foot: float, half: float, tall: float, colour: Tone) -> None:
    """The dark opening of a door, a window or a tunnel."""
    s.box(x - half, foot - tall + half, x + half, foot, colour)
    s.disc(x, foot - tall + half, half, colour, 1.0, foot - tall + half + 0.005)


def _cactus(s: Sheet, x: float, foot: float, tall: float, tones: Tone) -> None:
    wide = tall * 0.20
    for path in (
        [(x, foot), (x, foot - tall)],
        [
            (x, foot - tall * 0.38),
            (x - tall * 0.27, foot - tall * 0.42),
            (x - tall * 0.27, foot - tall * 0.72),
        ],
        [
            (x, foot - tall * 0.52),
            (x + tall * 0.27, foot - tall * 0.56),
            (x + tall * 0.27, foot - tall * 0.90),
        ],
    ):
        thick = wide if len(path) == 2 else wide * 0.66
        s.line(path, thick, tones[0])
        s.line([(a - thick * 0.14, b) for a, b in path], thick * 0.62, tones[1])
        s.line([(a - thick * 0.26, b) for a, b in path], thick * 0.16, tones[3])


def _gem(s: Sheet, x: float, foot: float, tall: float, tones: Tone) -> None:
    for lean, high in ((-0.45, 0.62), (0.42, 0.70), (0.0, 1.0)):
        tip = (x + lean * tall, foot - high * tall)
        half = tall * 0.13
        neck = (x + lean * tall * 0.72, foot - high * tall * 0.74)
        s.shape(
            [
                (x - half, foot),
                (neck[0] - half, neck[1]),
                tip,
                (neck[0] + half, neck[1]),
                (x + half, foot),
            ],
            tones[1],
        )
        s.shape([(x - half, foot), (neck[0] - half, neck[1]), tip, (neck[0] - half * 0.2, neck[1]),
                 (x - half * 0.2, foot)], tones[3])


def _mushroom(s: Sheet, x: float, foot: float, tall: float, cap: Tone) -> None:
    stem = _shades("#e4d4c4")
    bend = s.pick(-0.06, 0.06) * tall
    s.line([(x, foot), (x + bend * 0.4, foot - tall * 0.5), (x + bend, foot - tall * 0.8)], tall * 0.18,
           stem[0], tall * 0.12)
    s.line([(x - tall * 0.02, foot), (x + bend * 0.4 - tall * 0.02, foot - tall * 0.5),
            (x + bend - tall * 0.015, foot - tall * 0.8)], tall * 0.09, stem[2], tall * 0.06)
    x, y, r = x + bend, foot - tall * 0.68, tall * 0.40
    s.disc(x, y, r * 0.92, stem[0], 0.22)
    s.disc(x, y, r, cap[1], 0.80, y)
    s.disc(x - r * 0.10, y - r * 0.06, r * 0.80, cap[2], 0.78, y - r * 0.10)
    for dx, dy, size in (
        (-0.45, -0.26, 0.13),
        (0.05, -0.52, 0.16),
        (0.48, -0.25, 0.12),
        (-0.08, -0.16, 0.08),
    ):
        s.disc(x + dx * r, y + dy * r, size * r, WHITE, 0.75)


def _lantern(s: Sheet, x: float, y: float, size: float, colour: str = "#e0483f") -> None:
    tones = _shades(colour)
    s.line([(x, y - size * 1.6), (x, y)], 0.006, tone("#3a2a34"))
    s.disc(x, y, size, tones[1], 0.86)
    s.disc(x - size * 0.2, y, size * 0.55, LAMP, 1.0)
    for up in (-0.86, 0.72):
        s.box(x - size * 0.5, y + up * size, x + size * 0.5, y + (up + 0.18) * size, tone("#3a2a34"))


def _bunting(s: Sheet, y: float, sag: float, gap: float) -> None:
    """Small paper flags on a string, as in a June fair."""
    colours = [tone(c) for c in ("#e8483f", "#ffd34a", "#4a9ae8", "#5fbf5a", "#f08a3a", "#e06ab0")]
    count = max(2, round(s.wide / gap))
    flags = 7
    for k in range(count):
        x0 = k * s.wide / count
        path = [
            (x0 + t * s.wide / count, y + sag * 4 * t * (1 - t)) for t in np.linspace(0, 1, 12).tolist()
        ]
        s.line(path, 0.006, tone("#5a4038"))
        for f in range(flags):
            t = (f + 0.5) / flags
            x, top = x0 + t * s.wide / count, y + sag * 4 * t * (1 - t)
            half, long = 0.40 * s.wide / count / flags, 0.058
            s.shape([(x - half, top), (x + half, top), (x + half, top + long), (x, top + long * 0.66),
                     (x - half, top + long)], colours[(k * flags + f) % 6])


def _stall(s: Sheet, x: float, foot: float, size: float, colour: str, goods: tuple[str, ...]) -> None:
    wood, half = _shades("#8a5a3c"), size * 0.5
    for dx in (-0.92, 0.92):
        s.box(x + dx * half - 0.007, foot - size * 0.8, x + dx * half + 0.007, foot, wood[0])
    s.box(x - half * 0.9, foot - size * 0.72, x + half * 0.9, foot - size * 0.36, wood[0])
    for k in range(6):
        s.disc(x + (-0.75 + 0.30 * k) * half, foot - size * 0.40, size * 0.062,
               tone(goods[k % len(goods)]))
    _slab(s, x - half, foot - size * 0.36, x + half, foot, wood, 0.05)
    s.box(x - half, foot - size * 0.19, x + half, foot - size * 0.17, wood[0])
    cloth = _shades(colour)
    for k in range(6):
        a, b = x + (-1.12 + 0.373 * k) * half, x + (-1.12 + 0.373 * (k + 1)) * half
        shade = cloth[1] if k % 2 == 0 else WHITE
        s.shape(
            [
                (x + (a - x) * 0.78, foot - size),
                (x + (b - x) * 0.78, foot - size),
                (b, foot - size * 0.72),
                (a, foot - size * 0.72),
            ],
            shade,
        )
        s.disc((a + b) / 2, foot - size * 0.72, (b - a) / 2, shade, 0.7)


def _tower(s: Sheet, x: float, foot: float, wide: float, tall: float, tones: Tone, lit: tuple[Tone, ...],
           share: float) -> None:
    _slab(s, x, foot - tall, x + wide, foot, tones)
    step = 0.034
    for y in np.arange(foot - tall + 0.03, foot - 0.02, step).tolist():
        for a in np.arange(x + 0.022, x + wide - 0.028, 0.026).tolist():
            if s.rng.random() < share:
                s.box(a, y, a + 0.011, y + 0.013, lit[int(s.rng.integers(len(lit)))])


def _cliff(s: Sheet, x: float, top: float, half: float, tones: Tone, step: float = 0.075) -> None:
    """A table of rock in bands, with a lit face at the left."""
    y, k, reach = top, 0, half
    while y < 1.0:
        grow = reach * (1.10 if k % 2 else 1.02)
        band = tones[1] if k % 2 else tones[2]
        s.shape([(x - reach, y), (x + reach, y), (x + grow, y + step), (x - grow, y + step)], band)
        s.shape(
            [(x + reach * 0.45, y), (x + reach, y), (x + grow, y + step), (x + grow * 0.35, y + step)],
            tones[0],
        )
        s.shape(
            [(x - reach, y), (x - reach * 0.90, y), (x - grow * 0.92, y + step), (x - grow, y + step)],
            tones[3],
        )
        y, reach, k = y + step, grow, k + 1


def _waves(s: Sheet, level: float, colour: str, rows: int = 7) -> None:
    sea = _shades(colour)
    s.box(0, level, s.wide, 1.0, sea[1])
    s.box(0, level, s.wide, level + 0.012, sea[3])
    for row in np.linspace(level + 0.035, 0.98, rows).tolist():
        for x in s.spread(0.24):
            s.box(x, row, x + s.pick(0.04, 0.11), row + 0.009, sea[2 if s.rng.random() < 0.7 else 0])


def _pine_shape(s: Sheet, x: float, foot: float, tall: float, tones: Tone, snow: bool = False) -> None:
    s.box(x - tall * 0.035, foot - tall * 0.12, x + tall * 0.035, foot, _shades("#6a4636")[1])
    for low, half in ((0.08, 0.30), (0.32, 0.24), (0.55, 0.17)):
        y0, y1 = foot - tall * low, foot - tall * (low + 0.44)
        s.shape([(x - tall * half, y0), (x, y1), (x + tall * half, y0)], tones[1])
        s.shape([(x + tall * 0.03, y0), (x, y1), (x + tall * half, y0)], tones[0])
        if snow:
            s.shape(
                [
                    (x - tall * half * 0.52, y0 - tall * 0.21),
                    (x, y1),
                    (x + tall * half * 0.52, y0 - tall * 0.21),
                    (x + tall * 0.03, y0 - tall * 0.15),
                    (x - tall * 0.05, y0 - tall * 0.23),
                ],
                WHITE,
            )


def _range(s: Sheet, base: float, tall: float, gap: float, snow: bool) -> None:
    """Pointed mountains with one lit face."""
    for x in s.spread(gap):
        high, half = tall * s.pick(0.6, 1.0), gap * s.pick(0.60, 0.85)
        peak = (x + s.pick(-0.05, 0.05), base - high)
        fold = [(peak[0] + (0.05 if k % 2 else -0.035) * high + half * 0.18 * k / 5,
                 peak[1] + (base - peak[1]) * k / 5) for k in range(1, 6)]
        s.shape([(x - half, base), peak, (x + half, base)], s.tones[1])
        s.shape([peak, *fold, (x + half, base)], s.tones[0])
        s.shape([(x - half * 0.62, base - high * 0.38), peak, (x - half * 0.30, base - high * 0.45)],
                s.tones[2])
        if snow:
            s.shape([(x - half * 0.30, base - high * 0.70), peak, (x + half * 0.30, base - high * 0.70),
                     (x + half * 0.14, base - high * 0.62), (x + half * 0.03, base - high * 0.72),
                     (x - half * 0.10, base - high * 0.60)], WHITE)
    s.box(0, base - 0.002, s.wide, 1.0, s.tones[1])


# --- countries --------------------------------------------------------------------------------------
def _egypt(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for k, x in enumerate(s.spread(0.62)):
            tall = (0.40, 0.26, 0.33)[k % 3]
            foot, half = 0.72, tall * 0.86
            s.shape([(x - half, foot), (x, foot - tall), (x + half, foot)], s.tones[2])
            s.shape([(x + half * 0.16, foot), (x, foot - tall), (x + half, foot)], s.tones[0])
            for t in np.linspace(0.12, 0.92, max(4, int(tall * 26))).tolist():
                y = foot - tall * (1 - t)
                s.box(x - half * t, y, x + half * 0.16 * t, y + 0.004, s.tones[1])
        s.ground(0.70, 0.05, 4)
    elif i == 1:
        top = s.ground(0.80, 0.07, 4)
        for k, x in enumerate(s.spread(0.55)):
            y = s.height(top, x) + 0.03
            if k % 2 == 0:  # an obelisk with signs on it
                _slab(s, x - 0.028, y - 0.36, x + 0.028, y, s.tones, 0.2)
                s.shape([(x - 0.028, y - 0.36), (x, y - 0.41), (x + 0.028, y - 0.36)], tone("#f2c84a"))
                for up in np.arange(0.06, 0.33, 0.045).tolist():
                    s.box(x - 0.012, y - up - 0.016, x + s.pick(-0.002, 0.014), y - up, s.tones[0])
            else:
                s.tones, keep = _shades("#5c9a4a"), s.tones
                _palm(s, x, y, s.pick(0.32, 0.42), _shades("#8a6040"))
                s.tones = keep
    else:
        top = s.ground(0.91, 0.05, 4)
        for k, x in enumerate(s.spread(0.50)):
            y = s.height(top, x) + 0.03
            _column(s, x, y, (0.30, 0.17, 0.24)[k % 3], _shades("#d8b070"), k % 3 == 0)
            if k % 3 == 0:
                for dy, colour in ((0.27, "#3f8fb0"), (0.24, "#d85a3f")):
                    s.box(x - 0.028, y - dy, x + 0.028, y - dy + 0.014, tone(colour))


def _west(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for x in s.spread(0.75):
            _cliff(s, x, s.pick(0.36, 0.50), s.pick(0.10, 0.22), s.tones, 0.05)
        s.ground(0.72, 0.03, 4)
    elif i == 1:  # the only street of the town
        s.box(0, 0.80, s.wide, 1.0, _shades("#d8a468")[1])
        s.box(0, 0.80, s.wide, 0.81, _shades("#d8a468")[2])
        for k, x in enumerate(s.spread(0.36)):
            wall = _shades(("#a8683f", "#8f7a5c", "#b8804a", "#8a5548")[k % 4])
            half, tall = 0.145, s.pick(0.26, 0.36)
            _slab(s, x - half, 0.80 - tall, x + half, 0.80, wall)
            for y in np.arange(0.80 - tall + 0.03, 0.79, 0.032).tolist():
                s.box(x - half, y, x + half, y + 0.004, wall[0])
            _slab(s, x - half * 0.66, 0.80 - tall - 0.055, x + half * 0.66, 0.80 - tall, wall)
            s.box(x - half * 0.55, 0.80 - tall + 0.012, x + half * 0.55, 0.80 - tall + 0.055,
                  tone("#f0dcb0"))
            for dx in (-0.4, -0.15, 0.1, 0.35):
                s.box(x + dx * half, 0.80 - tall + 0.026, x + (dx + 0.12) * half, 0.80 - tall + 0.042,
                      wall[0])
            s.box(x - half * 1.1, 0.655, x + half * 1.1, 0.675, wall[0])
            for dx in (-0.62, 0.62):
                s.box(x + dx * half - 0.025, 0.60 if tall > 0.3 else 0.695, x + dx * half + 0.025,
                      0.64 if tall > 0.3 else 0.745, LAMP)
                s.box(x + dx * 1.6 * half - 0.005, 0.67, x + dx * 1.6 * half + 0.005, 0.80, wall[0])
            s.box(x - 0.032, 0.70, x + 0.032, 0.80, wall[0])
            s.box(x - 0.026, 0.72, x - 0.003, 0.775, wall[2])
            s.box(x + 0.003, 0.72, x + 0.026, 0.775, wall[2])
    else:
        top = s.ground(0.91, 0.05, 4)
        green = _shades("#5f8f4a")
        for k, x in enumerate(s.spread(0.44)):
            y = s.height(top, x) + 0.03
            if k % 3 < 2:
                _cactus(s, x, y, (0.30, 0.17)[k % 3], green)
            else:  # a wagon wheel
                for thick, shade in ((0.075, 0), (0.060, 2)):
                    s.disc(x, y - 0.06, thick, _shades("#7a4c34")[shade])
                s.disc(x, y - 0.06, 0.050, s.tones[1])
                for a in np.arange(0, np.pi, np.pi / 4).tolist():
                    dx, dy = 0.055 * np.cos(a), 0.055 * np.sin(a)
                    s.line([(x - dx, y - 0.06 - dy), (x + dx, y - 0.06 + dy)], 0.010,
                           _shades("#7a4c34")[0])


def _pagoda(s: Sheet, x: float, foot: float, tall: float, floors: int) -> None:
    red, roof = _shades("#c8443a"), _shades("#3f5a6c")
    step = tall / (floors + 0.5)
    for k in range(floors):
        half = tall * (0.21 - 0.030 * k)
        y = foot - k * step
        _slab(s, x - half, y - step, x + half, y, _shades("#f0dcc0"))
        for dx in np.linspace(-1, 1, 5).tolist():
            s.box(x + dx * half - 0.006, y - step, x + dx * half + 0.006, y, red[1])
        for dx in (-0.5, 0.5):
            s.box(x + dx * half - half * 0.14, y - step * 0.52, x + dx * half + half * 0.14,
                  y - step * 0.18, LAMP)
        eave, lift = half * 1.72, step * 0.20
        s.shape([(x - eave, y - step * 0.80 - lift), (x - eave * 0.72, y - step * 0.86),
                 (x + eave * 0.72, y - step * 0.86), (x + eave, y - step * 0.80 - lift),
                 (x + half * 0.95, y - step * 1.22), (x - half * 0.95, y - step * 1.22)], roof[1])
        s.shape(
            [
                (x - eave, y - step * 0.80 - lift),
                (x - half * 0.95, y - step * 1.22),
                (x - half * 0.3, y - step * 1.22),
                (x - eave * 0.66, y - step * 0.90),
            ],
            roof[2],
        )
        s.box(x - eave * 0.72, y - step * 0.87, x + eave * 0.72, y - step * 0.80, roof[0])
    s.line([(x, foot - tall), (x, foot - tall * 1.14)], 0.010, tone("#e8b84a"))


def _torii(s: Sheet, x: float, foot: float, tall: float) -> None:
    red = _shades("#d8483a")
    half = tall * 0.46
    for dx in (-0.72, 0.72):
        _slab(s, x + dx * half - tall * 0.05, foot - tall * 0.86, x + dx * half + tall * 0.05, foot, red,
              0.3)
        s.box(x + dx * half - tall * 0.06, foot - tall * 0.08, x + dx * half + tall * 0.06, foot,
              tone("#33303c"))
    s.box(x - half * 0.95, foot - tall * 0.70, x + half * 0.95, foot - tall * 0.60, red[1])
    s.shape(
        [
            (x - half * 1.25, foot - tall * 1.02),
            (x, foot - tall * 0.95),
            (x + half * 1.25, foot - tall * 1.02),
            (x + half * 1.12, foot - tall * 0.84),
            (x - half * 1.12, foot - tall * 0.84),
        ],
        red[1],
    )
    s.line(
        [
            (x - half * 1.25, foot - tall * 1.02),
            (x, foot - tall * 0.95),
            (x + half * 1.25, foot - tall * 1.02),
        ],
        tall * 0.06,
        tone("#33303c"),
    )


def _japan(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:  # the great mountain, once in a while
        for x in s.spread(1.9, 1):
            s.shape(
                [
                    (x - 0.62, 0.74),
                    (x - 0.24, 0.48),
                    (x - 0.075, 0.27),
                    (x + 0.075, 0.27),
                    (x + 0.24, 0.48),
                    (x + 0.62, 0.74),
                ],
                s.tones[1],
            )
            s.shape(
                [
                    (x + 0.02, 0.27),
                    (x + 0.075, 0.27),
                    (x + 0.24, 0.48),
                    (x + 0.62, 0.74),
                    (x + 0.16, 0.74),
                ],
                s.tones[0],
            )
            s.shape([(x - 0.165, 0.38), (x - 0.075, 0.27), (x + 0.075, 0.27), (x + 0.165, 0.38),
                     (x + 0.10, 0.36), (x + 0.06, 0.41), (x, 0.36), (x - 0.06, 0.42), (x - 0.10, 0.37)],
                    WHITE)
        _mist(s, s.tones[2], 0.64)
    elif i == 1:
        top = s.ground(0.79, 0.07, 4)
        for k, x in enumerate(s.spread(0.62)):
            y = s.height(top, x) + 0.03
            if k % 2 == 0:
                _pagoda(s, x, y, s.pick(0.38, 0.48), 4)
            else:
                pink = _shades("#eca4c0")
                s.line([(x, y), (x + 0.02, y - 0.16)], 0.026, _shades("#5a3f3c")[1])
                for dx, dy, r in ((-0.07, 0.19, 0.075), (0.09, 0.20, 0.08), (0.01, 0.27, 0.09)):
                    s.disc(x + dx, y - dy, r, pink[0], 0.8)
                    s.disc(x + dx - 0.012, y - dy - 0.014, r * 0.84, pink[1], 0.8)
                    s.disc(x + dx - 0.024, y - dy - 0.028, r * 0.45, pink[3], 0.8)
    else:
        top = s.ground(0.91, 0.04, 4)
        for k, x in enumerate(s.spread(0.60)):
            y = s.height(top, x) + 0.03
            if k % 2 == 0:
                _torii(s, x, y, 0.36)
            else:  # a stone lamp
                stone = _shades("#8f94a0")
                _slab(s, x - 0.035, y - 0.03, x + 0.035, y, stone)
                _slab(s, x - 0.014, y - 0.12, x + 0.014, y - 0.03, stone, 0.3)
                _slab(s, x - 0.036, y - 0.175, x + 0.036, y - 0.12, stone)
                s.box(x - 0.018, y - 0.165, x + 0.018, y - 0.13, LAMP)
                s.shape([(x - 0.066, y - 0.17), (x, y - 0.225), (x + 0.066, y - 0.17)], stone[1])


def _acacia(s: Sheet, x: float, foot: float, tall: float) -> None:
    trunk = _shades("#6a4434")
    lean = s.pick(-0.08, 0.08) * tall
    fork = (x + lean, foot - tall * 0.5)
    s.line([(x, foot), fork], tall * 0.075, trunk[1], tall * 0.05)
    for dx in (-0.36, -0.10, 0.16, 0.40):
        s.line([fork, (x + lean + dx * tall, foot - tall * 0.86)], tall * 0.042, trunk[1], tall * 0.018)
    for dx, up, r in ((-0.30, 0.84, 0.30), (0.32, 0.88, 0.32), (0.0, 0.96, 0.36)):
        at = (x + lean + dx * tall, foot - up * tall)
        s.disc(*at, r * tall, s.tones[0], 0.26)
        s.disc(at[0], at[1] - 0.02 * tall, r * tall * 0.94, s.tones[1], 0.22)
        s.disc(at[0] - 0.05 * tall, at[1] - 0.045 * tall, r * tall * 0.70, s.tones[3], 0.12)


def _tall_grass(s: Sheet, top: Floats, colours: Tone, high: float) -> None:
    for x in s.spread(0.022):
        y, tall = s.height(top, x) + 0.02, s.pick(0.4, 1.0) * high
        s.line([(x, y), (x + s.pick(-0.02, 0.02), y - tall)], 0.012, colours[int(s.rng.integers(1, 4))],
               0.005)


def _savanna(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        s.ground(0.64, 0.10, 3)
        for x in s.spread(0.20):
            s.disc(x, 0.665, s.pick(0.02, 0.05), s.tones[0], 0.6)
    elif i == 1:
        top = s.ground(0.79, 0.05, 4)
        keep, s.tones = s.tones, _shades("#7a8f3c")
        for x in s.spread(0.62):
            _acacia(s, x, s.height(top, x) + 0.02, s.pick(0.36, 0.48))
        s.tones = keep
    else:
        top = s.ground(0.92, 0.05, 4)
        _tall_grass(s, top, s.tones, 0.12)


def _favela(s: Sheet, i: int, sky: Tone) -> None:
    paint = ("#e0705a", "#f0b04a", "#5aa8c0", "#7ab870", "#d890a8", "#c88a5c", "#e8dcc0", "#8a7ac0")
    if i == 0:  # the bay, with its loaf of rock
        for x in s.spread(1.25, 1):
            s.shape(
                [
                    (x - 0.30, 0.68),
                    (x - 0.17, 0.46),
                    (x - 0.08, 0.31),
                    (x + 0.02, 0.27),
                    (x + 0.10, 0.34),
                    (x + 0.16, 0.52),
                    (x + 0.34, 0.60),
                    (x + 0.52, 0.68),
                ],
                s.tones[1],
            )
            s.shape(
                [
                    (x + 0.02, 0.27),
                    (x + 0.10, 0.34),
                    (x + 0.16, 0.52),
                    (x + 0.34, 0.60),
                    (x + 0.52, 0.68),
                    (x + 0.10, 0.68),
                ],
                s.tones[0],
            )
        _waves(s, 0.66, "#3f9cc4")
    elif i == 1:  # houses that climb the hill, the highest first
        hill = s.ground(0.62, 0.34, 3)
        for row in range(8):
            for k, x in enumerate(s.spread(0.125)):
                y = s.height(hill, x) + 0.06 + row * 0.062
                if y > 1.05:
                    continue
                wall = _shades(paint[(k * 3 + row * 5) % 8])
                wide, tall = s.pick(0.075, 0.11), s.pick(0.075, 0.12)
                _slab(s, x - wide / 2, y - tall, x + wide / 2, y + 0.02, wall)
                s.box(x - wide / 2 - 0.006, y - tall - 0.010, x + wide / 2 + 0.006, y - tall, wall[0])
                s.box(x - wide * 0.28, y - tall * 0.68, x - wide * 0.04, y - tall * 0.34,
                      LAMP if s.rng.random() < 0.35 else tone("#4a5a74"))
                if k % 3 == 0:
                    s.disc(x + wide * 0.20, y - tall - 0.022, 0.018, tone("#3f7fc0"), 0.8)
                    s.box(x + wide * 0.20 - 0.018, y - tall - 0.022, x + wide * 0.20 + 0.018,
                          y - tall - 0.008, tone("#3f7fc0"))
    else:  # the flat roof next to us
        wall = _shades("#b8684c")
        s.box(0, 0.88, s.wide, 1.0, wall[1])
        for row, y in enumerate((0.905, 0.93, 0.955, 0.98)):
            s.box(0, y, s.wide, y + 0.004, wall[0])
            count = round(s.wide / 0.06)
            for k in range(count):
                x = (k + 0.5 * (row % 2)) * s.wide / count
                s.box(x, y - 0.022, x + 0.004, y, wall[0])
        s.box(0, 0.865, s.wide, 0.885, _shades("#a8a4a0")[2])
        for k, x in enumerate(s.spread(0.55)):
            if k % 2 == 0:
                blue = _shades("#3f7fc0")
                _slab(s, x - 0.075, 0.765, x + 0.075, 0.87, blue)
                s.box(x - 0.085, 0.75, x + 0.085, 0.77, blue[2])
                s.disc(x, 0.75, 0.05, blue[1], 0.4, 0.752)
            else:
                s.line([(x, 0.87), (x, 0.79)], 0.012, tone("#5c606c"))
                s.disc(x - 0.01, 0.77, 0.052, tone("#c8ccd4"), 0.85)
                s.disc(x + 0.004, 0.764, 0.040, tone("#8f95a2"), 0.85)
        for x in s.spread(0.9, 1):  # a kite
            s.shape([(x, 0.16), (x + 0.045, 0.22), (x, 0.28), (x - 0.045, 0.22)], tone("#e8483f"))
            s.shape([(x, 0.16), (x + 0.045, 0.22), (x, 0.22)], tone("#ffd34a"))
            s.line([(x, 0.28), (x - 0.03, 0.33), (x + 0.01, 0.38), (x - 0.02, 0.44)], 0.007,
                   tone("#ffd34a"))


def _sertao(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for x in s.spread(0.9):
            _cliff(s, x, s.pick(0.50, 0.58), s.pick(0.16, 0.30), s.tones, 0.045)
        s.ground(0.71, 0.03, 4)
    elif i == 1:
        top = s.ground(0.80, 0.05, 4)
        keep = s.tones
        for k, x in enumerate(s.spread(0.42)):
            y = s.height(top, x) + 0.02
            if k % 4 == 0:  # a house of clay
                _house(s, x, y, 0.24, _shades("#d89a68"), _shades("#b05a3c"), LAMP)
            elif k % 4 == 2:
                _cactus(s, x, y, s.pick(0.30, 0.38), _shades("#5c8a50"))
            else:
                s.tones = _shades("#8a6450")
                _bare_tree(s, x, y, s.pick(0.26, 0.36))
                s.tones = keep
    else:  # cracked ground
        top = s.ground(0.89, 0.03, 4)
        for x in s.spread(0.10):
            y = s.height(top, x) + s.pick(0.02, 0.07)
            path = [(x, y), (x + 0.04, y + s.pick(-0.015, 0.015)), (x + 0.075, y + s.pick(-0.015, 0.02))]
            s.line(path, 0.007, s.tones[0])
            s.line([path[1], (x + 0.045, y + 0.04)], 0.007, s.tones[0])
        for k, x in enumerate(s.spread(0.52)):
            y = s.height(top, x) + 0.03
            if k % 2:  # the skull of an ox
                s.disc(x, y - 0.035, 0.030, WHITE, 0.9)
                s.box(x - 0.016, y - 0.03, x + 0.016, y + 0.012, WHITE)
                for sign in (-1, 1):
                    s.line(
                        [
                            (x + sign * 0.02, y - 0.05),
                            (x + sign * 0.06, y - 0.06),
                            (x + sign * 0.07, y - 0.10),
                        ],
                        0.013,
                        tone("#d8c8a8"),
                        0.005,
                    )
                    s.disc(x + sign * 0.012, y - 0.035, 0.008, tone("#4a3a3a"))
            else:
                green = _shades("#5c8a50")
                for dx, up in ((0, 0.04), (-0.05, 0.09), (0.045, 0.10), (-0.02, 0.15), (0.075, 0.16)):
                    s.disc(x + dx, y - up, 0.034, green[0], 1.25)
                    s.disc(x + dx - 0.006, y - up - 0.005, 0.026, green[1], 1.25)
                    s.disc(x + dx, y - up - 0.045, 0.009, tone("#e85a5a"))


# --- old stones -------------------------------------------------------------------------------------
def _ruins(s: Sheet, i: int, sky: Tone) -> None:
    ivy = _shades("#5a9a4c")
    if i == 0:
        s.ground(0.68, 0.10, 4)
        for k, x in enumerate(s.spread(0.30)):
            _column(s, x, 0.72, s.pick(0.14, 0.32), s.tones, k % 2 == 0)
    elif i == 1:
        top = s.ground(0.80, 0.05, 4)
        for x in s.spread(0.85, 1):  # a temple without its roof
            y = s.height(top, x) + 0.02
            for step in range(3):
                _slab(s, x - 0.36 + 0.02 * step, y - 0.025 * (step + 1), x + 0.36 - 0.02 * step,
                      y + 0.03, s.tones, 0.03)
            for k, dx in enumerate((-0.26, -0.13, 0.0, 0.13, 0.26)):
                _column(s, x + dx, y - 0.07, 0.30 if k < 3 else (0.21, 0.12)[k - 3], s.tones, k < 3)
            _slab(s, x - 0.32, y - 0.455, x + 0.05, y - 0.40, s.tones, 0.05)
            for dx in (-0.29, -0.14, 0.02):
                s.line([(x + dx, y - 0.40), (x + dx + 0.012, y - 0.33), (x + dx - 0.006, y - 0.25)],
                       0.024, ivy[1], 0.008)
                s.disc(x + dx, y - 0.41, 0.032, ivy[2], 0.6)
    else:
        top = s.ground(0.91, 0.05, 4)
        stone = _shades("#a8a08c")
        for k, x in enumerate(s.spread(0.36)):
            y = s.height(top, x) + 0.03
            if k % 3 == 0:  # a drum of a column that fell
                s.disc(x, y - 0.035, 0.048, stone[0])
                s.box(x - 0.13, y - 0.082, x, y + 0.012, stone[1])
                s.box(x - 0.13, y - 0.082, x, y - 0.066, stone[2])
                s.disc(x, y - 0.035, 0.036, stone[2])
            elif k % 3 == 1:
                _column(s, x, y, 0.14, stone, False)
                s.disc(x - 0.04, y - 0.01, 0.035, ivy[1], 0.7)
            else:
                _slab(s, x - 0.05, y - 0.06, x + 0.04, y, stone)
                _slab(s, x + 0.01, y - 0.035, x + 0.09, y + 0.01, stone)


def _coliseum(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:  # tiers of arches, broken at one side
        for y, high in ((0.30, 0.13), (0.43, 0.13), (0.56, 0.16)):
            s.box(0, y, s.wide, y + high, s.tones[1])
            s.box(0, y, s.wide, y + 0.016, s.tones[3])
            count = max(4, round(s.wide / 0.105))
            for k in range(count):
                x = (k + 0.5) * s.wide / count
                _arch(s, x, y + high, 0.030, high * 0.74, s.tones[0])
                s.box(x - s.wide / count / 2, y + 0.016, x - s.wide / count / 2 + 0.008, y + high,
                      s.tones[2])
    elif i == 1:  # the crowd
        s.box(0, 0.66, s.wide, 1.0, s.tones[0])
        skins = [tone(c) for c in ("#f0c8a0", "#c88a5c", "#8a5a40", "#e0a880")]
        cloth = [tone(c) for c in ("#d8604a", "#e8d8b8", "#5a88b8", "#d8a84a", "#7a9a5c", "#a86aa0")]
        for row in range(4):
            y = 0.69 + row * 0.036
            for x in s.spread(0.036):
                s.disc(x, y + 0.012, 0.014, cloth[int(s.rng.integers(6))])
                s.disc(x, y - 0.006, 0.010, skins[int(s.rng.integers(4))])
        for x in s.spread(0.5):
            red = _shades("#b8343a")
            s.box(x - 0.05, 0.82, x + 0.05, 0.93, red[1])
            s.box(x - 0.05, 0.82, x - 0.035, 0.93, red[2])
            s.disc(x, 0.87, 0.020, tone("#f0c04a"))
    else:
        wall = _shades("#c09060")
        s.box(0, 0.82, s.wide, 0.93, wall[1])
        s.box(0, 0.82, s.wide, 0.834, wall[3])
        s.box(0, 0.92, s.wide, 1.0, s.tones[1])
        s.box(0, 0.92, s.wide, 0.93, s.tones[0])
        for k, x in enumerate(s.spread(0.46)):
            if k % 2:
                _arch(s, x, 0.93, 0.045, 0.095, wall[0])
                for dx in (-0.024, 0.0, 0.024):
                    s.box(x + dx - 0.003, 0.85, x + dx + 0.003, 0.93, tone("#3a3440"))
            else:
                s.line([(x, 0.93), (x, 0.80)], 0.016, _shades("#6a4434")[1])
                s.disc(x, 0.785, 0.022, tone("#f08a2c"), 1.4)
                s.disc(x, 0.79, 0.011, LAMP, 1.5)


def _wasteland(s: Sheet, i: int, sky: Tone) -> None:
    if i < 2:
        base = 0.74 + 0.10 * i
        for x in s.spread(0.17 + 0.08 * i):
            wide, tall = s.pick(0.09, 0.15) * (1 + 0.4 * i), s.pick(0.16, 0.46) * (1 + 0.12 * i)
            y = base - tall
            jag = [(x, base), (x, y + s.pick(0, 0.05))]
            for t in (0.2, 0.4, 0.55, 0.8):
                jag.append((x + wide * t, y + s.pick(0.0, 0.14)))
            s.shape([*jag, (x + wide, y + s.pick(0.10, 0.20)), (x + wide, base)], s.tones[1])
            for b in np.arange(y + 0.16, base - 0.02, 0.045).tolist():
                for a in np.arange(x + 0.018, x + wide - 0.025, 0.034).tolist():
                    if s.rng.random() < 0.75:
                        s.box(a, b, a + 0.015, b + 0.022, s.tones[0])
            for t in (0.3, 0.7):  # bent steel at the top
                s.line([(x + wide * t, y + 0.14), (x + wide * t + 0.012, y + 0.02)], 0.006, s.tones[0])
        s.ground(base - 0.01, 0.05, 6)
    else:
        top = s.ground(0.90, 0.07, 5)
        for k, x in enumerate(s.spread(0.62)):
            y = s.height(top, x) + 0.03
            if k % 2 == 0:  # the shell of a car
                rust = _shades("#a85a3a")
                s.box(x - 0.13, y - 0.075, x + 0.13, y - 0.018, rust[1])
                s.box(x - 0.13, y - 0.075, x + 0.13, y - 0.065, rust[2])
                s.shape([(x - 0.075, y - 0.075), (x - 0.045, y - 0.125), (x + 0.045, y - 0.125),
                         (x + 0.085, y - 0.075)], rust[0])
                s.shape([(x - 0.052, y - 0.075), (x - 0.034, y - 0.112), (x + 0.034, y - 0.112),
                         (x + 0.058, y - 0.075)], tone("#4a4a58"))
                for dx in (-0.08, 0.08):
                    s.disc(x + dx, y - 0.018, 0.026, tone("#2a2830"))
            else:
                s.line([(x, y), (x + 0.03, y - 0.22)], 0.012, tone("#4a4650"))
                s.shape(
                    [
                        (x + 0.03, y - 0.27),
                        (x + 0.075, y - 0.235),
                        (x + 0.03, y - 0.19),
                        (x - 0.02, y - 0.225),
                    ],
                    tone("#d8a43a"),
                )
                s.line([(x + 0.03, y - 0.25), (x + 0.026, y - 0.222)], 0.010, tone("#2a2830"))


# --- cities of tomorrow -----------------------------------------------------------------------------
NEON = tuple(tone(c) for c in ("#ff4aa8", "#3ae0f0", "#ffd84a", "#9a6aff"))


def _cyber(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for x in s.spread(0.10):
            _tower(s, x, 1.0, s.pick(0.07, 0.13), s.pick(0.42, 0.78), s.tones, NEON[1:], 0.10)
    elif i == 1:
        for k, x in enumerate(s.spread(0.24)):
            wide, tall = s.pick(0.15, 0.21), s.pick(0.38, 0.66)
            _tower(s, x, 1.0, wide, tall, s.tones, (NEON[0], NEON[1], LAMP), 0.26)
            colour = NEON[k % 4]
            y = 1.0 - tall
            if k % 2 == 0:  # an upright sign, lit by itself
                s.box(x + wide * 0.62, y + 0.05, x + wide * 0.62 + 0.050, y + 0.27, tone("#120c24"))
                for t in range(5):
                    s.box(
                        x + wide * 0.62 + 0.011,
                        y + 0.066 + 0.04 * t,
                        x + wide * 0.62 + s.pick(0.026, 0.040),
                        y + 0.085 + 0.04 * t,
                        colour,
                    )
            else:
                s.box(x + 0.015, y + 0.03, x + wide - 0.02, y + 0.13, colour)
                s.box(x + 0.024, y + 0.041, x + wide - 0.029, y + 0.119, tone("#1a1030"))
                s.disc(x + wide * 0.35, y + 0.08, 0.022, NEON[(k + 1) % 4])
                for t in range(3):
                    s.box(x + wide * 0.52, y + 0.055 + 0.02 * t, x + wide * s.pick(0.68, 0.82),
                          y + 0.064 + 0.02 * t, NEON[(k + 2) % 4])
            s.box(x, y - 0.006, x + wide, y + 0.004, colour)
    else:  # an elevated street with lamps
        s.box(0, 0.88, s.wide, 1.0, s.tones[1])
        s.box(0, 0.88, s.wide, 0.889, NEON[1])
        s.box(0, 0.925, s.wide, 0.931, NEON[0])
        for x in s.spread(0.55):
            s.line([(x, 0.88), (x, 0.66), (x + 0.03, 0.63), (x + 0.10, 0.63)], 0.012, s.tones[0])
            s.box(x + 0.05, 0.633, x + 0.11, 0.645, LAMP)
        for x in s.spread(0.10):
            s.box(x, 0.955, x + s.pick(0.03, 0.08), 0.962, NEON[int(s.rng.integers(4))])


def _synth(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:  # a sun in stripes
        for x in s.spread(3.0, 1):
            for t in np.linspace(-1, 1, max(20, int(0.6 * s.h))).tolist():
                y, half = 0.44 + 0.27 * t, 0.27 * float(np.sqrt(max(0.0, 1 - t * t)))
                if t > 0 and (t * 6.5) % 1 < 0.16 + 0.34 * t:
                    continue
                mix = (t + 1) / 2
                colour = np.array([255, 226 - 150 * mix, 90 + 80 * mix]).astype(np.uint8)
                s.box(x - half, y, x + half, y + 0.55 / max(20, int(0.6 * s.h)), colour)
    elif i == 1:
        for x in s.spread(0.30):
            tall, half = s.pick(0.10, 0.22), s.pick(0.14, 0.22)
            s.shape([(x - half, 0.73), (x, 0.73 - tall), (x + half, 0.73)], s.tones[0])
            for a, b in pairwise([(x - half, 0.73), (x, 0.73 - tall), (x + half, 0.73)]):
                s.line([a, b], 0.007, NEON[3])
            s.line([(x, 0.73 - tall), (x + half * 0.15, 0.73)], 0.007, NEON[3])
        s.box(0, 0.72, s.wide, 1.0, s.tones[0])
    else:  # the grid runs to the horizon
        s.box(0, 0.72, s.wide, 1.0, s.tones[1])
        s.box(0, 0.717, s.wide, 0.727, NEON[1])
        for t in (0.05, 0.13, 0.25, 0.42, 0.66, 0.95):
            s.box(0, 0.72 + 0.28 * t, s.wide, 0.72 + 0.28 * t + 0.007, NEON[0])
        count = max(6, 2 * round(s.wide / 0.18))
        for k in range(count):  # straight down, since lines that spread would not wrap
            x = (k + 0.5) * s.wide / count
            s.box(x, 0.725, x + 0.006, 1.0, NEON[0])
        for x in s.spread(0.8):
            keep, s.tones = s.tones, _shades("#2a1450")
            _palm(s, x, 0.98, s.pick(0.42, 0.54), _shades("#2a1450"))
            s.tones = keep


# --- by the water -----------------------------------------------------------------------------------
def _ship(s: Sheet, x: float, y: float, size: float) -> None:
    """A sailing ship; its flag says whose it is."""
    hull, sail = _shades("#7a4a34"), _shades("#e8dcc0")
    s.shape(
        [
            (x - size * 0.52, y - size * 0.24),
            (x - size * 0.30, y - size * 0.16),
            (x + size * 0.26, y - size * 0.16),
            (x + size * 0.44, y - size * 0.28),
            (x + size * 0.36, y),
            (x - size * 0.34, y),
        ],
        hull[1],
    )
    s.line([(x - size * 0.45, y - size * 0.15), (x + size * 0.40, y - size * 0.13)], size * 0.028,
           tone("#e0b04a"))
    for dx in (-0.2, 0.0, 0.2):
        s.disc(x + dx * size, y - size * 0.07, size * 0.026, hull[0])
    for dx, tall in ((-0.22, 0.66), (0.12, 0.84)):
        mast = x + dx * size
        s.line([(mast, y - size * 0.16), (mast, y - size * tall)], size * 0.026, hull[0])
        for low, high, half in ((0.24, 0.50, 0.17), (0.52, 0.70, 0.12)):
            if high < tall:
                s.shape(
                    [
                        (mast - half * size, y - high * size),
                        (mast + half * size, y - high * size),
                        (mast + half * size * 1.12, y - low * size),
                        (mast - half * size * 0.88, y - low * size),
                    ],
                    sail[1],
                )
                s.shape(
                    [
                        (mast + half * size * 0.4, y - high * size),
                        (mast + half * size, y - high * size),
                        (mast + half * size * 1.12, y - low * size),
                        (mast + half * size * 0.4, y - low * size),
                    ],
                    sail[0],
                )
    top = y - size * 0.84
    s.box(x + size * 0.12, top - 0.01, x + size * 0.30, top + size * 0.09, tone("#2a2834"))
    s.disc(x + size * 0.21, top + size * 0.035, size * 0.024, WHITE)


def _ocean(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for x in s.spread(1.3, 1):
            s.disc(x, 0.66, 0.16, _shades("#7fb0a8")[1], 0.42, 0.66)
        _waves(s, 0.64, "#3a94c4", 9)
    elif i == 1:
        for x in s.spread(1.2, 1):
            _ship(s, x, 0.80, 0.46)
        s.box(0, 0.775, s.wide, 1.0, s.tones[1])
        for k in range(max(6, round(s.wide / 0.16))):
            x = (k + 0.5) * s.wide / max(6, round(s.wide / 0.16))
            s.disc(x, 0.785, 0.062, s.tones[1], 0.42)
            s.line([(x - 0.045, 0.772), (x, 0.758), (x + 0.045, 0.772)], 0.009, s.tones[3])
    else:
        count = max(4, round(s.wide / 0.26))
        s.box(0, 0.915, s.wide, 1.0, s.tones[1])
        for k in range(count):
            x = (k + 0.5) * s.wide / count
            s.disc(x, 0.93, 0.105, s.tones[1], 0.55)
            s.line([(x - 0.085, 0.905), (x - 0.02, 0.874), (x + 0.045, 0.885), (x + 0.085, 0.91)], 0.018,
                   WHITE, 0.008)
            s.line([(x - 0.05, 0.935), (x + 0.03, 0.925)], 0.009, s.tones[2])


def _harbour(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for k, x in enumerate(s.spread(0.62)):  # cranes at the other side
            steel = s.tones
            if k % 2 == 0:
                s.line([(x, 0.70), (x, 0.32)], 0.024, steel[1])
                s.line([(x + 0.10, 0.70), (x + 0.10, 0.36)], 0.018, steel[1])
                s.line([(x - 0.22, 0.36), (x + 0.20, 0.36)], 0.022, steel[1])
                s.line([(x - 0.20, 0.36), (x, 0.28), (x + 0.18, 0.36)], 0.009, steel[0])
                s.line([(x - 0.14, 0.36), (x - 0.14, 0.50)], 0.006, steel[0])
            else:
                _slab(s, x - 0.12, 0.56, x + 0.14, 0.70, steel)
                for a in (-0.08, -0.02, 0.04, 0.10):
                    s.box(x + a - 0.01, 0.60, x + a + 0.012, 0.625, steel[0])
        _waves(s, 0.68, "#3a86a8")
    elif i == 1:  # a cargo ship with its boxes
        for x in s.spread(1.35, 1):
            hull = _shades("#a83c3a")
            y = 0.84
            for row in range(3):
                for k in range(7 - row):
                    box = _shades(("#e08a3a", "#4a8ac0", "#5fa868", "#d8c050",
                                   "#b85a8a")[(k * 2 + row * 3) % 5])
                    a = x - 0.36 + k * 0.078
                    _slab(s, a, y - 0.20 - 0.052 * row, a + 0.074, y - 0.15 - 0.052 * row, box, 0.05)
                    s.box(a + 0.034, y - 0.20 - 0.052 * row, a + 0.038, y - 0.15 - 0.052 * row, box[0])
            _slab(s, x + 0.24, y - 0.36, x + 0.38, y - 0.13, _shades("#e8e4dc"))
            for up in (0.33, 0.28, 0.23):
                s.box(x + 0.255, y - up, x + 0.355, y - up + 0.018, tone("#4a5a74"))
            s.shape(
                [(x - 0.50, y - 0.17), (x + 0.45, y - 0.15), (x + 0.41, y + 0.02), (x - 0.42, y + 0.02)],
                hull[1],
            )
            s.shape(
                [
                    (x - 0.50, y - 0.17),
                    (x + 0.45, y - 0.15),
                    (x + 0.448, y - 0.13),
                    (x - 0.49, y - 0.15),
                ],
                WHITE,
            )
        _waves(s, 0.83, "#2f7898", 4)
    else:  # the pier
        wood = _shades("#8a6248")
        s.box(0, 0.89, s.wide, 0.94, wood[1])
        s.box(0, 0.89, s.wide, 0.903, wood[3])
        count = round(s.wide / 0.07)
        for k in range(count):
            s.box(k * s.wide / count, 0.903, k * s.wide / count + 0.006, 0.94, wood[0])
        for x in s.spread(0.33):
            _slab(s, x - 0.022, 0.80, x + 0.022, 1.0, wood, 0.3)
            s.disc(x, 0.80, 0.022, wood[3], 0.4)
            s.line([(x - 0.025, 0.845), (x + 0.025, 0.850)], 0.012, tone("#e8dcb8"))


def _falls(s: Sheet, i: int, sky: Tone) -> None:
    white, blue = tone("#eefafc"), _shades("#6cc0e0")
    if i == 0:
        s.ground(0.56, 0.24, 5)
        for x in s.spread(0.13):
            s.disc(x, 0.60 + s.pick(-0.05, 0.08), s.pick(0.05, 0.09), s.tones[int(s.rng.integers(0, 2))],
                   0.8)
    elif i == 1:
        rock = _shades("#7a8088")
        for x in s.spread(1.15, 1):
            top = 0.30
            s.shape([(x - 0.52, 0.90), (x - 0.42, 0.50), (x - 0.30, top + 0.02), (x - 0.10, top),
                     (x + 0.12, top), (x + 0.34, top + 0.05), (x + 0.44, 0.52), (x + 0.56, 0.90)],
                    rock[1])
            for k in range(26):  # blocks of rock at both sides of the water
                side = -1 if k % 2 else 1
                a, b = x + side * s.pick(0.15, 0.40), s.pick(top + 0.10, 0.80)
                s.shape([(a - 0.035, b - 0.028), (a + 0.030, b - 0.036), (a + 0.038, b + 0.020),
                         (a - 0.028, b + 0.03)], rock[2 if side < 0 else 0])
            s.box(x - 0.11, top - 0.004, x + 0.11, 0.86, blue[1])
            for _ in range(17):
                a, b = x + s.pick(-0.105, 0.10), s.pick(top, 0.72)
                s.box(a, b, a + 0.010, b + s.pick(0.06, 0.20),
                      white if s.rng.random() < 0.6 else blue[2])
            for k in range(-4, 5):
                s.disc(x + k * 0.036, 0.86 - 0.012 * (k % 2), 0.040, white, 0.8)
            for dx in (-0.36, -0.25, -0.15, 0.16, 0.27, 0.38):
                s.disc(x + dx, top + 0.02 + 0.05 * (abs(dx) > 0.3), 0.075, s.tones[1], 0.62)
                s.disc(x + dx - 0.012, top + 0.03 * (abs(dx) > 0.3), 0.050, s.tones[2], 0.55)
        _waves(s, 0.86, "#4aa4cc", 4)
    else:
        water = _shades("#4aa4cc")
        s.box(0, 0.93, s.wide, 1.0, water[1])
        s.box(0, 0.93, s.wide, 0.938, water[3])
        for k, x in enumerate(s.spread(0.30)):
            stone = _shades("#7f8790")
            for size, shade in ((0.068, 0), (0.056, 1), (0.030, 2)):
                s.disc(x - (0.068 - size) * 0.5, 0.945 - (0.068 - size) * 0.5, size, stone[shade], 0.70)
            if k % 2:
                for dx, tall in ((0.07, 0.13), (0.09, 0.18), (0.115, 0.11)):
                    s.line([(x + dx, 0.95), (x + dx * 1.15, 0.95 - tall)], 0.013, s.tones[1], 0.005)


def _canyon(s: Sheet, i: int, sky: Tone) -> None:
    if i < 2:
        for x in s.spread(0.55 + 0.30 * i):
            _cliff(s, x, s.pick(0.34, 0.50) + 0.10 * i, s.pick(0.13, 0.22) * (1 + 0.3 * i), s.tones,
                   0.045 + 0.012 * i)
        if i == 1:
            _waves(s, 0.90, "#4a9ab8", 3)
        else:
            _mist(s, s.tones[2], 0.72)
    else:
        top = s.ground(0.92, 0.06, 5)
        for k, x in enumerate(s.spread(0.40)):
            y = s.height(top, x) + 0.03
            if k % 2:
                for size, shade in ((0.075, 0), (0.062, 1), (0.034, 2)):
                    s.disc(x - (0.075 - size) * 0.5, y - (0.075 - size) * 0.5, size, s.tones[shade],
                           0.72)
            else:
                for a in (-0.06, -0.03, 0.0, 0.03, 0.06):
                    s.line([(x + a * 0.3, y), (x + a, y - 0.09 + abs(a) * 0.5)], 0.014,
                           _shades("#8a9a50")[1 + (a < 0)], 0.005)


def _glacier(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for band in range(2):  # lights in the sky
            low = 0.30 - 0.10 * band
            for px in range(s.w):
                x = px / s.w * 2 * np.pi
                y = low + 0.05 * np.sin(2 * x + band) + 0.03 * np.sin(5 * x)
                tall = 0.13 + 0.035 * np.sin(11 * x) + 0.02 * np.sin(23 * x)
                for t, colour in ((0.0, "#a4f8c8"), (0.18, "#4ae0a0"), (0.5, "#2f9a9c")):
                    a, b = int((y - tall * (t + 0.5)) * s.h), int((y - tall * t) * s.h)
                    rows = np.arange(a, b)
                    rows = rows[(rows + px) % 2 == 0] if t == 0.5 else rows
                    s.put(rows, np.full(len(rows), px), tone(colour))
        _range(s, 0.72, 0.26, 0.42, True)
    elif i == 1:
        _waves(s, 0.76, "#3a78a8", 5)
        ice = _shades("#a4d4ec")
        for x in s.spread(0.50):
            tall, half = s.pick(0.16, 0.34), s.pick(0.12, 0.20)
            peak = (x - half * 0.2, 0.80 - tall)
            s.shape(
                [
                    (x - half, 0.82),
                    (x - half * 0.8, 0.80 - tall * 0.5),
                    peak,
                    (x + half * 0.5, 0.80 - tall * 0.62),
                    (x + half, 0.82),
                ],
                ice[1],
            )
            s.shape(
                [peak, (x + half * 0.5, 0.80 - tall * 0.62), (x + half, 0.82), (x + half * 0.05, 0.82)],
                ice[0],
            )
            s.shape([(x - half * 0.8, 0.80 - tall * 0.5), peak, (x - half * 0.15, 0.80 - tall * 0.6)],
                    WHITE)
            s.box(x - half * 1.05, 0.815, x + half * 1.05, 0.826, WHITE)
    else:
        top = s.ground(0.91, 0.05, 4)
        for x in s.spread(0.5):  # penguins
            for dx, size in ((0, 1.0), (0.09, 0.72)):
                y = s.height(top, x + dx) + 0.02
                s.disc(x + dx, y - 0.055 * size, 0.034 * size, tone("#2c3448"), 1.55)
                s.disc(x + dx - 0.005 * size, y - 0.045 * size, 0.022 * size, WHITE, 1.6)
                s.disc(x + dx, y - 0.112 * size, 0.024 * size, tone("#2c3448"))
                s.box(x + dx - 0.040 * size, y - 0.112 * size, x + dx - 0.020 * size, y - 0.102 * size,
                      tone("#f0a03a"))
                s.box(x + dx - 0.022 * size, y - 0.008, x + dx + 0.018 * size, y + 0.004,
                      tone("#f0a03a"))


# --- under the ground -------------------------------------------------------------------------------
def _mine(s: Sheet, i: int, sky: Tone) -> None:
    wood = _shades("#8a5c3c")
    gems = (_shades("#4fc0e8"), _shades("#c06ae8"), _shades("#6ae08a"))
    if i == 0:
        s.box(0, 0, s.wide, 1.0, s.tones[1])
        for _ in range(round(70 * s.wide)):
            x, y, r = s.pick(0, s.wide), s.pick(0, 1), s.pick(0.02, 0.055)
            s.disc(x, y, r, s.tones[0], 0.7)
            s.disc(x - r * 0.25, y - r * 0.25, r * 0.62, s.tones[1], 0.7)
        for k, x in enumerate(s.spread(0.42)):
            _gem(s, x, s.pick(0.45, 0.72), s.pick(0.06, 0.11), gems[k % 3])
    elif i == 1:  # props, beams and lamps
        count = max(2, round(s.wide / 0.62))
        s.box(0, 0.84, s.wide, 1.0, s.tones[1])
        s.box(0, 0.84, s.wide, 0.852, s.tones[2])
        s.box(0, 0, s.wide, 0.10, s.tones[1])
        for k in range(count):
            x = (k + 0.5) * s.wide / count
            for dx in (-0.21, 0.21):
                _slab(s, x + dx - 0.024, 0.16, x + dx + 0.024, 0.86, wood, 0.25)
                s.line([(x + dx, 0.32), (x + dx * 0.55, 0.17)], 0.028, wood[0])
            _slab(s, x - 0.27, 0.10, x + 0.27, 0.165, wood, 0.03)
            s.line([(x, 0.165), (x, 0.23)], 0.007, wood[0])
            s.disc(x, 0.255, 0.030, LAMP)
            s.box(x - 0.022, 0.222, x + 0.022, 0.234, tone("#3a3440"))
    else:
        s.box(0, 0.94, s.wide, 1.0, s.tones[1])
        for k in range(round(s.wide / 0.08)):
            x = k * s.wide / round(s.wide / 0.08)
            s.box(x, 0.93, x + 0.038, 0.95, wood[0])
        s.box(0, 0.915, s.wide, 0.930, tone("#8a93a4"))
        s.box(0, 0.915, s.wide, 0.920, tone("#c8d0dc"))
        for k, x in enumerate(s.spread(0.72)):
            if k % 2 == 0:  # a cart full of ore
                steel = _shades("#6a7284")
                for dx in (-0.055, -0.018, 0.02, 0.056):
                    _gem(s, x + dx, 0.80, 0.05, gems[int(s.rng.integers(3))])
                s.shape([(x - 0.105, 0.79), (x + 0.105, 0.79), (x + 0.078, 0.89), (x - 0.078, 0.89)],
                        steel[1])
                s.box(x - 0.112, 0.785, x + 0.112, 0.803, steel[2])
                for dx in (-0.05, 0.05):
                    s.disc(x + dx, 0.898, 0.024, steel[0])
                    s.disc(x + dx, 0.898, 0.010, steel[3])
            else:
                _gem(s, x, 0.955, 0.12, gems[k % 3])


def _tunnel(s: Sheet, i: int, sky: Tone) -> None:
    """Bricks, pipes and dirty water."""
    if i == 0:
        s.box(0, 0, s.wide, 1.0, s.tones[1])
        for row, y in enumerate(np.arange(0.0, 1.0, 0.045).tolist()):
            s.box(0, y, s.wide, y + 0.006, s.tones[0])
            count = round(s.wide / 0.10)
            for k in range(count):
                x = (k + 0.5 * (row % 2)) * s.wide / count
                s.box(x, y, x + 0.006, y + 0.045, s.tones[0])
                if s.rng.random() < 0.14:
                    s.box(x + 0.008, y + 0.007, x + s.wide / count, y + 0.043, s.tones[2])
        count = max(2, round(s.wide / 0.7))
        for k in range(count):
            x = (k + 0.5) * s.wide / count
            s.disc(x, 0.58, 0.215, s.tones[2])
            s.disc(x, 0.58, 0.185, tone("#0e1218"))
            for dx in (-0.12, -0.06, 0.0, 0.06, 0.12):
                s.box(x + dx - 0.006, 0.40, x + dx + 0.006, 0.77, s.tones[0])
    elif i == 1:
        for y, colour, thick in ((0.10, "#6a8a7a", 0.050), (0.185, "#a8684a", 0.034)):
            pipe = _shades(colour)
            s.box(0, y, s.wide, y + thick, pipe[1])
            s.box(0, y + thick * 0.15, s.wide, y + thick * 0.32, pipe[3])
            s.box(0, y + thick * 0.8, s.wide, y + thick, pipe[0])
            for x in s.spread(0.40):
                _slab(s, x, y - 0.010, x + 0.03, y + thick + 0.010, pipe, 0.2)
        for x in s.spread(0.75):
            s.line([(x, 0.225), (x, 0.29)], 0.008, s.tones[0])
            s.disc(x, 0.305, 0.034, tone("#4a5058"), 0.6, 0.31)
            s.disc(x, 0.315, 0.020, LAMP, 0.8)
        s.box(0, 0.80, s.wide, 1.0, s.tones[1])
        s.box(0, 0.80, s.wide, 0.812, s.tones[3])
        for x in s.spread(0.18):
            s.box(x, 0.83, x + 0.006, 0.88, s.tones[0])
    else:
        slime = _shades("#6f9a3c")
        s.box(0, 0.90, s.wide, 1.0, slime[1])
        s.box(0, 0.90, s.wide, 0.910, slime[3])
        for x in s.spread(0.18):
            s.box(x, 0.94, x + s.pick(0.04, 0.10), 0.948, slime[2])
        for k, x in enumerate(s.spread(0.5)):
            if k % 2:
                drum = _shades("#c8a03a")
                _slab(s, x - 0.045, 0.80, x + 0.045, 0.93, drum, 0.2)
                for y in (0.835, 0.885):
                    s.box(x - 0.048, y, x + 0.048, y + 0.008, drum[0])
            else:
                s.disc(x, 0.955, 0.022, slime[3])
                s.disc(x + 0.05, 0.965, 0.014, slime[3])


def _fungi(s: Sheet, i: int, sky: Tone) -> None:
    caps = ("#d8485a", "#8a5ad0", "#3f9ac0", "#e08a3a")
    top = s.ground((0.68, 0.80, 0.91)[i], 0.06, 4)
    if i == 0:
        for x in s.spread(0.34):
            y, tall = s.height(top, x) + 0.03, s.pick(0.26, 0.46)
            s.line([(x, y), (x, y - tall * 0.75)], tall * 0.13, s.tones[1], tall * 0.10)
            s.disc(x, y - tall * 0.65, tall * 0.40, s.tones[0], 0.72, y - tall * 0.65)
            s.disc(x - tall * 0.05, y - tall * 0.67, tall * 0.32, s.tones[1], 0.72, y - tall * 0.70)
    else:
        for k, x in enumerate(s.spread(0.44 if i == 1 else 0.36)):
            y = s.height(top, x) + 0.03
            _mushroom(s, x, y, (s.pick(0.32, 0.50) if i == 1 else s.pick(0.12, 0.20)),
                      _shades(caps[(k + i) % 4]))
        for _ in range(round(12 * s.wide)):  # spores that shine
            s.disc(s.pick(0, s.wide), s.pick(0.15, 0.85), 0.007, LAMP)


def _witchwood(s: Sheet, i: int, sky: Tone) -> None:
    """A wood of thick crooked trunks, with eyes among them."""
    if i < 2:
        for x in s.spread(0.20 + 0.14 * i):
            wide = s.pick(0.030, 0.050) * (1 + 0.9 * i)
            bend = s.pick(-0.07, 0.07)
            path = [(x, 1.0), (x + bend, 0.62), (x + bend * 0.3, 0.30), (x + bend * 1.4, -0.03)]
            s.line(path, wide * 2.0, s.tones[1], wide * 1.1)
            s.line([(a - wide * 0.5, b) for a, b in path], wide * 0.35, s.tones[2], wide * 0.2)
            for up, sign in ((0.34, -1), (0.22, 1), (0.46, 1)):
                s.line([(x + bend * 0.4, up), (x + bend + sign * 0.10, up - 0.09),
                        (x + bend + sign * 0.17, up - 0.05)], wide * 0.6, s.tones[1], 0.008)
        if i == 0:
            _mist(s, s.tones[2], 0.78)
        else:
            s.ground(0.86, 0.05, 5)
            for x in s.spread(0.55):
                y = s.pick(0.50, 0.74)
                for dx in (-0.018, 0.018):
                    s.disc(x + dx, y, 0.012, LAMPS[2])
    else:
        top = s.ground(0.91, 0.05, 5)
        for k, x in enumerate(s.spread(0.30)):
            y = s.height(top, x) + 0.03
            if k % 3 == 0:
                _mushroom(s, x, y, 0.13, _shades("#6ac0c8"))
            else:  # brambles
                for sign in (-1, 1):
                    s.line([(x, y), (x + sign * 0.06, y - 0.09), (x + sign * 0.13, y - 0.05)], 0.018,
                           s.tones[0], 0.006)


# --- other worlds -----------------------------------------------------------------------------------
def _crater_land(s: Sheet, i: int, sky: Tone, low: float) -> Floats:
    top = s.ground(low, 0.08 - 0.02 * i, 4 + i)
    for x in s.spread(0.20 + 0.10 * i):
        size = s.pick(0.03, 0.065) * (1 + 0.3 * i)
        y = s.height(top, x) + size * 0.5 + s.pick(0.01, 0.05)
        s.disc(x, y, size, s.tones[3], 0.34)
        s.disc(x + size * 0.06, y + size * 0.05, size * 0.88, s.tones[0], 0.32)
        s.disc(x + size * 0.14, y + size * 0.10, size * 0.62, s.tones[1], 0.22)
    return top


def _moonland(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for x in s.spread(2.5, 1):  # the earth
            sea, land = _shades("#3f8ad8"), _shades("#5fb060")
            s.disc(x, 0.24, 0.125, sea[0])
            s.disc(x - 0.012, 0.23, 0.108, sea[1])
            for dx, dy, r in ((-0.04, -0.04, 0.042), (0.03, 0.01, 0.036), (-0.02, 0.055, 0.03)):
                s.disc(x + dx, 0.24 + dy, r, land[1], 0.75)
            s.line([(x - 0.09, 0.20), (x - 0.01, 0.185), (x + 0.06, 0.205)], 0.013, WHITE, 0.006)
        for x in s.spread(0.36):
            s.disc(x, 0.72, s.pick(0.10, 0.20), s.tones[1], 0.72, 0.72)
        s.ground(0.68, 0.06, 5)
    elif i == 1:
        top = _crater_land(s, i, sky, 0.78)
        for x in s.spread(1.5, 1):  # the lander and its flag
            y = s.height(top, x) + 0.03
            for sign in (-1, 1):
                s.line([(x + sign * 0.03, y - 0.09), (x + sign * 0.09, y)], 0.010, tone("#8a90a0"))
                s.box(x + sign * 0.09 - 0.018, y - 0.006, x + sign * 0.09 + 0.018, y + 0.006,
                      tone("#8a90a0"))
            _slab(s, x - 0.065, y - 0.12, x + 0.065, y - 0.05, _shades("#d8a43a"))
            s.shape(
                [
                    (x - 0.045, y - 0.12),
                    (x - 0.055, y - 0.17),
                    (x - 0.025, y - 0.21),
                    (x + 0.03, y - 0.21),
                    (x + 0.055, y - 0.17),
                    (x + 0.045, y - 0.12),
                ],
                _shades("#c8ccd8")[1],
            )
            s.disc(x - 0.012, y - 0.165, 0.017, tone("#3a4a6c"))
            s.line([(x + 0.20, y), (x + 0.20, y - 0.17)], 0.008, WHITE)
            s.box(x + 0.20, y - 0.17, x + 0.29, y - 0.115, tone("#4fae5c"))
            s.disc(x + 0.245, y - 0.142, 0.018, tone("#ffd84a"))
    else:
        _crater_land(s, i, sky, 0.90)


def _mars(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for x in s.spread(0.70):
            _cliff(s, x, s.pick(0.44, 0.56), s.pick(0.12, 0.24), s.tones, 0.05)
        s.ground(0.71, 0.05, 4)
    elif i == 1:
        top = s.ground(0.80, 0.06, 4)
        for x in s.spread(0.95, 1):  # a base under glass
            y = s.height(top, x) + 0.03
            glass = _shades("#7ac8d8")
            s.disc(x, y, 0.165, tone("#e4e8ee"), 0.92, y)
            s.disc(x, y, 0.150, glass[1], 0.92, y)
            for dx, tall in ((-0.07, 0.07), (0.0, 0.10), (0.06, 0.06)):
                s.disc(x + dx, y - tall, 0.035, _shades("#4a9a5a")[1], 0.9)
                s.box(x + dx - 0.005, y - tall, x + dx + 0.005, y, tone("#6a4a3a"))
            for dx in (-0.075, 0.075):
                s.line([(x + dx * 0.5, y - 0.145), (x + dx, y)], 0.007, tone("#e4e8ee"))
            _slab(s, x + 0.15, y - 0.06, x + 0.30, y, _shades("#d8dce4"))
            s.box(x + 0.19, y - 0.042, x + 0.22, y - 0.02, LAMP)
            s.line([(x + 0.27, y - 0.06), (x + 0.27, y - 0.17)], 0.008, tone("#d8dce4"))
            s.disc(x + 0.265, y - 0.18, 0.022, tone("#e8483f"))
    else:
        _crater_land(s, i, sky, 0.90)


def _alien(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for x in s.spread(2.4, 1):
            ring = _shades("#e8b86a")
            s.disc(x, 0.24, 0.115, ring[0])
            s.disc(x - 0.014, 0.228, 0.095, ring[1])
            s.line([(x - 0.21, 0.285), (x - 0.10, 0.275), (x + 0.10, 0.225), (x + 0.21, 0.185)], 0.014,
                   ring[3])
        for x in s.spread(0.32):  # thin needles of rock
            tall = s.pick(0.18, 0.44)
            s.shape([(x - 0.055, 0.74), (x - 0.012, 0.74 - tall), (x + 0.018, 0.74 - tall * 0.94),
                     (x + 0.075, 0.74)], s.tones[1])
            s.shape([(x + 0.01, 0.74), (x + 0.004, 0.74 - tall * 0.96), (x + 0.018, 0.74 - tall * 0.94),
                     (x + 0.075, 0.74)], s.tones[0])
        s.ground(0.71, 0.05, 4)
    else:
        top = s.ground((0, 0.80, 0.91)[i], 0.06, 4)
        for k, x in enumerate(s.spread(0.30)):
            y, tall = s.height(top, x) + 0.03, s.pick(0.18, 0.36) * (1 if i == 1 else 0.5)
            stem, glow = _shades(("#4ab8a0", "#d85aa8")[k % 2]), _shades(("#d8f86a", "#7af0e8")[k % 2])
            if k % 3 == 2:  # a pod with a glowing mouth
                s.line([(x, y), (x + tall * 0.06, y - tall * 0.55)], tall * 0.12, stem[0], tall * 0.08)
                s.disc(x + tall * 0.06, y - tall * 0.66, tall * 0.19, stem[1], 1.25)
                s.disc(x + tall * 0.02, y - tall * 0.70, tall * 0.11, stem[2], 1.25)
                s.disc(x + tall * 0.06, y - tall * 0.86, tall * 0.12, glow[1], 0.40)
            else:
                for dx, up in ((-0.20, 0.72), (0.22, 0.80), (0.0, 1.0)):
                    tip = (x + dx * tall, y - up * tall)
                    s.line([(x, y), (x + dx * tall * 0.4, y - up * tall * 0.5), tip], tall * 0.075,
                           stem[1], tall * 0.045)
                    s.disc(*tip, tall * 0.10, glow[1])
                    s.disc(tip[0] - tall * 0.03, tip[1] - tall * 0.03, tall * 0.05, glow[3])


# --- feasts and shows -------------------------------------------------------------------------------
def _tent(s: Sheet, x: float, foot: float, size: float, colour: str) -> None:
    cloth, half = _shades(colour), size * 0.62
    for k in range(8):
        a, b = -1 + k * 0.25, -1 + (k + 1) * 0.25
        shade = cloth[1] if k % 2 == 0 else WHITE
        s.shape([(x + a * half * 0.86, foot - size * 0.46), (x + b * half * 0.86, foot - size * 0.46),
                 (x + b * half * 0.86, foot), (x + a * half * 0.86, foot)], shade)
        s.shape(
            [(x, foot - size), (x + a * half, foot - size * 0.44), (x + b * half, foot - size * 0.44)],
            shade,
        )
        s.disc(x + (a + b) / 2 * half, foot - size * 0.44, half * 0.125, shade, 0.8)
    s.shape([(x - half * 0.20, foot), (x, foot - size * 0.34), (x + half * 0.20, foot)], cloth[0])
    s.line([(x, foot - size), (x, foot - size * 1.14)], 0.008, tone("#5a4a5c"))
    s.shape([(x, foot - size * 1.14), (x + size * 0.13, foot - size * 1.09), (x, foot - size * 1.04)],
            tone("#ffd34a"))


def _wheel(s: Sheet, x: float, y: float, r: float, tones: Tone) -> None:
    colours = [tone(c) for c in ("#e8584a", "#ffd34a", "#4a9ae8", "#5fbf5a", "#e06ab0", "#f08a3a")]
    for sign in (-1, 1):
        s.line([(x, y), (x + sign * r * 0.55, y + r * 1.42)], 0.018, tones[0])
    ring = [
        (x + r * float(np.cos(a)), y + r * float(np.sin(a)))
        for a in np.linspace(0, 2 * np.pi, 25).tolist()
    ]
    s.line(ring, 0.013, tones[2])
    s.line([(x + (a - x) * 0.72, y + (b - y) * 0.72) for a, b in ring], 0.008, tones[2])
    for k in range(12):
        a = np.pi * k / 6
        rim = (x + r * float(np.cos(a)), y + r * float(np.sin(a)))
        s.line([(x, y), rim], 0.006, tones[1])
        s.disc(rim[0], rim[1] + 0.018, 0.026, colours[k % 6])
        s.box(rim[0] - 0.026, rim[1] + 0.004, rim[0] + 0.026, rim[1] + 0.012, tones[0])
    s.disc(x, y, 0.024, tones[0])


def _fair(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for x in s.spread(1.4, 1):
            _wheel(s, x, 0.40, 0.23, s.tones)
            track = [(x + 0.42 + 0.09 * k, 0.72 - (0.30, 0.10, 0.24, 0.06, 0.17,
                                                   0.03)[k]) for k in range(6)]
            for a, b in track:
                s.line([(a, b), (a, 0.74)], 0.009, s.tones[0])
            s.line(track, 0.018, s.tones[1])
        s.ground(0.70, 0.04, 4)
    elif i == 1:
        s.ground(0.82, 0.03, 4)
        for k, x in enumerate(s.spread(0.60)):
            _tent(s, x, 0.84, (0.42, 0.28)[k % 2], ("#e0483f", "#4a8ad8", "#e0a03a")[k % 3])
    else:
        top = s.ground(0.91, 0.02, 4)
        _fence(s, lambda x: s.height(top, x) + 0.03, 0.09, _shades("#e8e0d0"))
        for x in s.spread(0.72):
            for dx, up, colour in (
                (-0.05, 0.27, "#e8483f"),
                (0.0, 0.33, "#ffd34a"),
                (0.05, 0.28, "#4a9ae8"),
            ):
                s.line([(x, 0.93), (x + dx, 0.93 - up)], 0.005, tone("#5a4a5c"))
                s.disc(x + dx, 0.93 - up, 0.036, tone(colour), 1.15)
                s.disc(x + dx - 0.011, 0.93 - up - 0.012, 0.010, WHITE)


def _june(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        s.ground(0.68, 0.10, 4)
        for k, x in enumerate(s.spread(0.55)):  # paper balloons
            y, r = s.pick(0.16, 0.38), s.pick(0.030, 0.05)
            paper = _shades(("#e8584a", "#f0a83a", "#5a9ae0")[k % 3])
            s.shape([(x - r, y), (x, y - r * 1.5), (x + r, y), (x + r * 0.35, y + r * 1.2),
                     (x - r * 0.35, y + r * 1.2)], paper[1])
            s.shape([(x - r * 0.35, y), (x, y - r * 1.5), (x + r * 0.35, y), (x + r * 0.15, y + r * 1.2),
                     (x - r * 0.15, y + r * 1.2)], paper[3])
            s.disc(x, y + r * 1.3, r * 0.24, LAMP)
        s.tones, keep = _shades("#3a4a5c"), s.tones
        for x in s.spread(0.30):
            _pine_shape(s, x, 0.74, s.pick(0.14, 0.22), s.tones)
        s.tones = keep
    elif i == 1:
        s.ground(0.82, 0.03, 4)
        for k, x in enumerate(s.spread(0.62)):
            if k % 2 == 0:
                _stall(
                    s,
                    x,
                    0.85,
                    0.30,
                    ("#d8483f", "#4a8ac8", "#5fa850")[k % 3],
                    ("#f0c04a", "#e8584a", "#c88a4a", "#f0e0b0"),
                )
            else:
                _church(s, x, 0.84, 0.40)
        _bunting(s, 0.36, 0.09, 0.62)
    else:
        top = s.ground(0.92, 0.03, 4)
        for x in s.spread(0.95, 1):  # the bonfire
            y, wood = s.height(top, x) + 0.03, _shades("#7a4a34")
            for r, colour in ((0.088, "#e8582c"), (0.064, "#f6a03a"), (0.036, "#ffdf8c")):
                s.disc(x, y - 0.07 - r * 0.2, r, tone(colour), 1.1)
                s.shape(
                    [
                        (x - r * 0.96, y - 0.09),
                        (x - r * 0.15, y - 0.09 - r * 2.1),
                        (x + r * 0.30, y - 0.09 - r * 1.4),
                        (x + r * 0.96, y - 0.09),
                    ],
                    tone(colour),
                )
            for k in range(4):
                a = 0.018 * k
                s.box(x - 0.115 + a, y - 0.026 - 0.026 * k, x + 0.115 - a, y - 0.004 - 0.026 * k,
                      wood[1 + k % 2])
                for sign in (-1, 1):
                    s.disc(x + sign * (0.10 - a), y - 0.015 - 0.026 * k, 0.013, wood[3])
        _bunting(s, 0.07, 0.10, 0.75)


def _church(s: Sheet, x: float, foot: float, size: float) -> None:
    wall, trim = _shades("#f0e8d8"), _shades("#4a80b8")
    half = size * 0.25
    _slab(s, x - half, foot - size * 0.52, x + half, foot, wall, 0.08)
    s.shape(
        [
            (x - half * 1.1, foot - size * 0.52),
            (x, foot - size * 0.78),
            (x + half * 1.1, foot - size * 0.52),
        ],
        wall[1],
    )
    s.line(
        [
            (x - half * 1.1, foot - size * 0.52),
            (x, foot - size * 0.78),
            (x + half * 1.1, foot - size * 0.52),
        ],
        size * 0.03,
        trim[1],
    )
    s.line([(x, foot - size * 0.78), (x, foot - size * 0.94)], size * 0.024, trim[0])
    s.line([(x - size * 0.045, foot - size * 0.89), (x + size * 0.045, foot - size * 0.89)],
           size * 0.024, trim[0])
    _arch(s, x, foot, size * 0.066, size * 0.24, trim[1])
    s.disc(x, foot - size * 0.60, size * 0.045, trim[1])
    for dx in (-0.6, 0.6):
        _arch(s, x + dx * half, foot - size * 0.28, size * 0.036, size * 0.12, LAMP)


def _xmas(s: Sheet, i: int, sky: Tone) -> None:
    lights = [tone(c) for c in ("#f0483f", "#ffd34a", "#4ab0f0", "#6ad86a")]
    if i == 0:
        _range(s, 0.70, 0.24, 0.40, True)
        for x in s.spread(0.13):
            _pine_shape(s, x, 0.76, s.pick(0.13, 0.21), s.tones, True)
        s.box(0, 0.75, s.wide, 1.0, s.tones[2])
    elif i == 1:
        top = s.ground(0.80, 0.06, 4)
        for k, x in enumerate(s.spread(0.44)):
            y = s.height(top, x) + 0.02
            _house(s, x, y, s.pick(0.27, 0.33), _shades(("#b86a4a", "#8a5a48", "#c8925a")[k % 3]),
                   _shades("#f0f6fa"), LAMP)
            for t in np.linspace(-0.13, 0.13, 8).tolist():
                s.disc(x + t, y - 0.128 - 0.010 * np.cos(t * 40), 0.008, lights[int(s.rng.integers(4))])
    else:
        top = s.ground(0.91, 0.05, 4)
        for k, x in enumerate(s.spread(0.70)):
            y = s.height(top, x) + 0.03
            if k % 2 == 0:
                green, tall = _shades("#2f7f50"), 0.40
                _pine_shape(s, x, y, tall, green)
                for t in np.linspace(0.12, 0.88, 7).tolist():
                    half = 0.24 * tall * (1.05 - t)
                    for dx in (-0.75, -0.1, 0.55):
                        s.disc(x + dx * half, y - tall * t, 0.011, lights[int(s.rng.integers(4))])
                for a in np.arange(0, np.pi, np.pi / 4).tolist():
                    dx, dy = 0.032 * np.cos(a), 0.032 * np.sin(a)
                    s.line([(x - dx, y - tall - dy), (x + dx, y - tall + dy)], 0.010, LAMP)
                for dx, colour in ((-0.09, "#d8483f"), (0.08, "#4a8ad8"), (0.0, "#e8b83a")):
                    box = _shades(colour)
                    _slab(s, x + dx - 0.032, y - 0.045, x + dx + 0.032, y + 0.012, box)
                    s.box(x + dx - 0.005, y - 0.045, x + dx + 0.005, y + 0.012, WHITE)
            else:
                for dy, r in ((0.045, 0.058), (0.125, 0.042), (0.185, 0.030)):
                    s.disc(x, y - dy, r, _shades("#dce8f2")[0])
                    s.disc(x - r * 0.12, y - dy - r * 0.10, r * 0.85, WHITE)
                s.box(x - 0.036, y - 0.158, x + 0.036, y - 0.145, tone("#d8483f"))
                s.box(x - 0.020, y - 0.250, x + 0.020, y - 0.205, tone("#33303c"))
                s.box(x - 0.034, y - 0.210, x + 0.034, y - 0.200, tone("#33303c"))
                for dx in (-0.010, 0.010):
                    s.disc(x + dx, y - 0.190, 0.005, tone("#33303c"))


def _stadium(s: Sheet, i: int, sky: Tone) -> None:
    cloth = [tone(c) for c in ("#e8584a", "#f4f0e4", "#4a88d8", "#ffd34a", "#5fae5c", "#e88a3a",
                               "#8a6ac8")]
    if i == 0:
        s.box(0, 0.40, s.wide, 0.86, s.tones[1])
        for row in range(11):
            y = 0.44 + 0.034 * row
            s.box(0, y + 0.016, s.wide, y + 0.024, s.tones[0])
            for x in s.spread(0.026):
                if s.rng.random() < 0.9:
                    s.disc(x, y + 0.008, 0.011, cloth[int(s.rng.integers(7))])
        roof = _shades("#c8ccd8")
        s.box(0, 0.36, s.wide, 0.405, roof[1])
        s.box(0, 0.36, s.wide, 0.370, roof[3])
        for x in s.spread(0.95):  # floodlights
            s.line([(x, 0.40), (x, 0.13)], 0.018, roof[0])
            _slab(s, x - 0.085, 0.07, x + 0.085, 0.155, _shades("#5c6478"))
            for a in (-0.056, 0.0, 0.056):
                for b in (0.092, 0.132):
                    s.disc(x + a, b, 0.017, tone("#fff6d0"))
    elif i == 1:  # boards round the pitch
        s.box(0, 0.80, s.wide, 0.88, tone("#2f3a54"))
        count = max(3, round(s.wide / 0.30))
        for k in range(count):
            x, wide = k * s.wide / count, s.wide / count
            board = _shades(("#d8483f", "#3f7fd0", "#e0a83a", "#4a9a5c")[k % 4])
            s.box(x + 0.006, 0.80, x + wide - 0.006, 0.875, board[1])
            s.box(x + 0.006, 0.80, x + wide - 0.006, 0.810, board[3])
            s.disc(x + wide * 0.22, 0.842, 0.018, WHITE)
            for t in (0.40, 0.55, 0.70):
                s.box(x + wide * t, 0.832, x + wide * (t + 0.10), 0.852, WHITE)
        s.box(0, 0.875, s.wide, 1.0, s.tones[1])
    else:
        count = 2 * max(2, round(s.wide / 0.36))
        for k in range(count):
            s.box(k * s.wide / count, 0.88, (k + 1) * s.wide / count, 1.0, s.tones[1 + k % 2])
        s.box(0, 0.90, s.wide, 0.912, WHITE)


# --- rooms ------------------------------------------------------------------------------------------
def _room(s: Sheet, floor: float, boards: bool) -> None:
    """A wall with its skirting, and the floor in front of it."""
    s.box(0, 0, s.wide, floor, s.tones[1])
    s.box(0, floor, s.wide, 1.0, s.tones[0])
    if boards:
        count = round(s.wide / 0.10)
        for k in range(count):
            s.box(k * s.wide / count, 0, k * s.wide / count + 0.006, floor, s.tones[0])
    s.box(0, floor - 0.035, s.wide, floor, s.tones[2])
    s.box(0, floor - 0.004, s.wide, floor + 0.004, s.tones[0])


def _window(s: Sheet, x: float, y: float, half: float, tall: float, sky: Tone, frame: Tone) -> None:
    s.box(x - half - 0.014, y - 0.014, x + half + 0.014, y + tall + 0.014, frame[1])
    s.box(x - half, y, x + half, y + tall, sky[1])
    s.box(x - half, y, x + half, y + tall * 0.45, sky[0])
    s.box(x - 0.006, y, x + 0.006, y + tall, frame[1])
    s.box(x - half, y + tall * 0.5 - 0.006, x + half, y + tall * 0.5 + 0.006, frame[1])
    s.box(x - half - 0.024, y + tall + 0.012, x + half + 0.024, y + tall + 0.030, frame[2])


def _school(s: Sheet, i: int, sky: Tone) -> None:
    wood = _shades("#b07a4a")
    if i == 0:
        _room(s, 0.76, False)
        count = max(2, 2 * round(s.wide / 1.5))
        for k in range(count):
            x = (k + 0.5) * s.wide / count
            if k % 2 == 0:  # the blackboard
                s.box(x - 0.31, 0.24, x + 0.31, 0.57, wood[1])
                s.box(x - 0.29, 0.26, x + 0.29, 0.55, tone("#2f5a4a"))
                for row, long in ((0.31, 0.32), (0.37, 0.42), (0.43, 0.24)):
                    for a in np.arange(x - 0.25, x - 0.25 + long, 0.052).tolist():
                        s.box(a, row, a + s.pick(0.02, 0.042), row + 0.010, tone("#d8e8dc"))
                s.disc(x + 0.20, 0.47, 0.040, tone("#d8e8dc"))
                s.disc(x + 0.20, 0.47, 0.029, tone("#2f5a4a"))
                s.box(x - 0.31, 0.57, x + 0.31, 0.585, wood[3])
            else:
                _window(s, x - 0.13, 0.22, 0.10, 0.30, sky, _shades("#e8e4d8"))
                _window(s, x + 0.13, 0.22, 0.10, 0.30, sky, _shades("#e8e4d8"))
    elif i == 1:
        for x in s.spread(0.36):  # desks
            _slab(s, x - 0.10, 0.76, x + 0.10, 0.785, wood, 0.05)
            for dx in (-0.085, 0.085):
                s.line([(x + dx, 0.785), (x + dx, 0.90)], 0.012, tone("#5c6474"))
            s.box(x - 0.03, 0.742, x + 0.045, 0.76, tone(("#d8584a", "#4a88c8",
                                                          "#5fa860")[int(s.rng.integers(3))]))
            s.box(x + 0.12, 0.72, x + 0.135, 0.90, tone("#5c6474"))
            s.box(x + 0.06, 0.82, x + 0.135, 0.835, wood[0])
    else:
        s.box(0, 0.92, s.wide, 1.0, s.tones[1])
        s.box(0, 0.92, s.wide, 0.930, s.tones[2])


def _shelves(s: Sheet, x: float, y0: float, y1: float, half: float, rows: int, wood: Tone) -> None:
    books = [_shades(c) for c in ("#b84a3f", "#4a7ab0", "#5f9058", "#c8963a", "#8a5a98", "#d8c8a0")]
    _slab(s, x - half, y0, x + half, y1, wood, 0.06)
    step = (y1 - y0 - 0.02) / rows
    for r in range(rows):
        top, low = y0 + 0.02 + r * step, y0 + (r + 1) * step + 0.006
        s.box(x - half + 0.016, top, x + half - 0.016, low, wood[0])
        a = x - half + 0.022
        while a < x + half - 0.04:
            thick, tall = s.pick(0.013, 0.026), s.pick(0.62, 0.90) * (low - top)
            book = books[int(s.rng.integers(6))]
            if s.rng.random() < 0.93:
                s.box(a, low - tall, a + thick, low, book[1])
                s.box(a, low - tall, a + 0.006, low, book[2])
                s.box(a, low - tall * 0.75, a + thick, low - tall * 0.66, tone("#e8d08a"))
            a += thick + 0.003


def _library(s: Sheet, i: int, sky: Tone) -> None:
    wood = _shades("#8a5638")
    if i == 0:
        _room(s, 0.80, False)
        count = max(3, round(s.wide / 0.36))
        for k in range(count):
            _shelves(s, (k + 0.5) * s.wide / count, 0.08, 0.80, s.wide / count * 0.47, 7, wood)
    elif i == 1:
        for x in s.spread(0.75):  # a table with a green lamp and open books
            _slab(s, x - 0.18, 0.78, x + 0.18, 0.81, wood, 0.03)
            for dx in (-0.15, 0.15):
                _slab(s, x + dx - 0.014, 0.81, x + dx + 0.014, 0.94, wood, 0.3)
            s.line([(x - 0.08, 0.78), (x - 0.08, 0.69)], 0.012, tone("#d8a84a"))
            s.shape([(x - 0.13, 0.70), (x - 0.10, 0.655), (x - 0.06, 0.655), (x - 0.03, 0.70)],
                    tone("#3f9a60"))
            s.box(x - 0.115, 0.70, x - 0.045, 0.71, LAMP)
            s.shape(
                [(x + 0.0, 0.765), (x + 0.05, 0.775), (x + 0.10, 0.765), (x + 0.10, 0.782), (x, 0.782)],
                WHITE,
            )
            for dy, colour in ((0.0, "#b84a3f"), (0.022, "#4a7ab0")):
                s.box(x + 0.115, 0.758 - dy, x + 0.17, 0.778 - dy, tone(colour))
    else:
        s.box(0, 0.93, s.wide, 1.0, _shades("#8a3a40")[1])
        s.box(0, 0.93, s.wide, 0.940, tone("#e0b85a"))
        s.box(0, 0.965, s.wide, 0.971, tone("#e0b85a"))


def _tavern(s: Sheet, i: int, sky: Tone) -> None:
    wood = _shades("#7a4a30")
    if i == 0:
        _room(s, 0.78, True)
        s.box(0, 0.06, s.wide, 0.115, wood[0])
        count = max(2, 2 * round(s.wide / 1.4))
        for k in range(count):
            x = (k + 0.5) * s.wide / count
            if k % 2 == 0:  # the fireplace
                stone = _shades("#8a8690")
                _slab(s, x - 0.19, 0.34, x + 0.19, 0.78, stone, 0.08)
                _slab(s, x - 0.13, 0.06, x + 0.13, 0.34, stone, 0.08)
                for _ in range(22):
                    a, b = x + s.pick(-0.17, 0.14), s.pick(0.10, 0.74)
                    if b > 0.36 or abs(a - x) < 0.10:
                        s.box(a, b, a + 0.035, b + 0.020, stone[int(s.rng.integers(0, 3))])
                _slab(s, x - 0.22, 0.42, x + 0.22, 0.455, wood, 0.03)
                _arch(s, x, 0.78, 0.11, 0.24, tone("#241a22"))
                for r, colour in ((0.070, "#e8582c"), (0.050, "#f6a03a"), (0.028, "#ffdf8c")):
                    s.disc(x, 0.755, r, tone(colour), 1.25, 0.78)
            else:  # shelves with bottles
                for y in (0.36, 0.50):
                    _slab(s, x - 0.22, y, x + 0.22, y + 0.020, wood, 0.03)
                    for a in np.arange(x - 0.19, x + 0.19, 0.056).tolist():
                        glass = _shades(("#5f9a5a", "#b8583a", "#4a80a8",
                                         "#d0a040")[int(s.rng.integers(4))])
                        tall = s.pick(0.045, 0.070)
                        s.box(a, y - tall, a + 0.028, y, glass[1])
                        s.box(a, y - tall, a + 0.008, y, glass[3])
                        s.box(a + 0.009, y - tall - 0.022, a + 0.019, y - tall, glass[1])
    elif i == 1:
        for k, x in enumerate(s.spread(0.52)):
            if k % 2 == 0:
                _slab(s, x - 0.14, 0.78, x + 0.14, 0.806, wood, 0.05)
                s.line([(x, 0.806), (x, 0.92)], 0.030, wood[0])
                s.box(x - 0.07, 0.905, x + 0.07, 0.925, wood[0])
                for dx in (-0.06, 0.07):
                    s.box(x + dx, 0.735, x + dx + 0.036, 0.78, tone("#d8a040"))
                    s.box(x + dx - 0.003, 0.726, x + dx + 0.039, 0.742, WHITE)
                s.box(x - 0.004, 0.735, x + 0.012, 0.78, WHITE)
                s.disc(x + 0.004, 0.722, 0.012, LAMP, 1.5)
            else:
                for dx, dy in ((-0.075, 0.0), (0.075, 0.0), (0.0, 0.125)):  # casks
                    s.disc(x + dx, 0.86 - dy, 0.072, wood[0])
                    s.disc(x + dx, 0.86 - dy, 0.060, wood[2])
                    s.disc(x + dx, 0.86 - dy, 0.016, wood[0])
                    s.box(x + dx - 0.058, 0.857 - dy, x + dx + 0.058, 0.863 - dy, wood[1])
        for x in s.spread(0.85):
            s.line([(x, 0.0), (x, 0.17)], 0.008, tone("#3a3038"))
            _slab(s, x - 0.09, 0.17, x + 0.09, 0.188, wood)
            for dx in (-0.075, 0.0, 0.075):
                s.box(x + dx - 0.008, 0.135, x + dx + 0.008, 0.17, WHITE)
                s.disc(x + dx, 0.124, 0.012, LAMP, 1.4)
    else:
        s.box(0, 0.93, s.wide, 1.0, wood[1])
        s.box(0, 0.93, s.wide, 0.940, wood[3])
        for x in s.spread(0.30):
            s.box(x, 0.94, x + 0.006, 1.0, wood[0])


def _throne(s: Sheet, i: int, sky: Tone) -> None:
    gold, red = _shades("#e0b04a"), _shades("#a8283a")
    if i == 0:
        _room(s, 0.80, False)
        for row, y in enumerate(np.arange(0.04, 0.76, 0.075).tolist()):
            s.box(0, y, s.wide, y + 0.006, s.tones[0])
            count = round(s.wide / 0.17)
            for k in range(count):
                x = (k + 0.5 * (row % 2)) * s.wide / count
                s.box(x, y, x + 0.006, y + 0.075, s.tones[0])
        for k, x in enumerate(np.linspace(0, s.wide, max(3, round(s.wide / 0.44)),
                                          endpoint=False).tolist()):
            x += 0.35
            half, glass = 0.066, ("#e8584a", "#4a90e0", "#f0c04a", "#5fb868")
            _arch(s, x, 0.575, half + 0.016, 0.42, s.tones[2])
            _arch(s, x, 0.565, half, 0.40, sky[1])
            for a in range(3):  # stained glass
                for b in range(6):
                    s.box(x - half + a * 0.046 + 0.004, 0.24 + b * 0.054, x - half + a * 0.046 + 0.038,
                          0.24 + b * 0.054 + 0.044, tone(glass[(a + 2 * b + k) % 4]))
    elif i == 1:
        for x in s.spread(1.5, 1):  # the throne on its steps
            for k in range(3):
                _slab(s, x - 0.24 + 0.045 * k, 0.86 - 0.035 * k, x + 0.24 - 0.045 * k, 0.92,
                      _shades("#a8a0b0"), 0.03)
            _slab(s, x - 0.085, 0.42, x + 0.085, 0.79, gold, 0.08)
            s.box(x - 0.062, 0.46, x + 0.062, 0.70, red[1])
            for dx in (-0.075, 0.0, 0.075):
                s.shape(
                    [
                        (x + dx - 0.022, 0.425),
                        (x + dx, 0.365 - 0.02 * (dx == 0)),
                        (x + dx + 0.022, 0.425),
                    ],
                    gold[2],
                )
                s.disc(x + dx, 0.41, 0.010, tone("#d8384a"))
            _slab(s, x - 0.115, 0.64, x - 0.075, 0.79, gold, 0.2)
            _slab(s, x + 0.075, 0.64, x + 0.115, 0.79, gold, 0.2)
            s.box(x - 0.076, 0.69, x + 0.076, 0.725, red[2])
        for x in np.linspace(0, s.wide, max(2, 2 * round(s.wide / 0.9)), endpoint=False).tolist():
            _column(s, x + 0.05, 0.92, 0.84, _shades("#b8b0c0"))
            s.box(x + 0.10, 0.12, x + 0.20, 0.44, red[1])
            s.shape([(x + 0.10, 0.44), (x + 0.15, 0.50), (x + 0.20, 0.44)], red[1])
            s.box(x + 0.10, 0.12, x + 0.20, 0.135, gold[1])
            s.disc(x + 0.15, 0.27, 0.027, gold[2])
        s.box(0, 0.915, s.wide, 1.0, _shades("#a8a0b0")[1])
    else:
        s.box(0, 0.93, s.wide, 1.0, red[1])
        s.box(0, 0.93, s.wide, 0.944, gold[2])


def _lab(s: Sheet, i: int, sky: Tone) -> None:
    glow = _shades("#5ae0a0")
    if i == 0:
        _room(s, 0.80, False)
        count = max(3, round(s.wide / 0.42))
        for k in range(count):
            x, wide = k * s.wide / count, s.wide / count
            s.box(x, 0, x + 0.008, 0.77, s.tones[0])
            s.box(x + 0.008, 0, x + 0.016, 0.77, s.tones[2])
            if k % 2 == 0:  # screens
                s.box(x + 0.06, 0.20, x + wide - 0.05, 0.44, tone("#26303c"))
                s.box(x + 0.075, 0.215, x + wide - 0.065, 0.425, tone("#173a40"))
                beat = [0, 0, 0.03, -0.06, 0.05, 0, 0, -0.03, 0]
                s.line([(x + 0.09 + (wide - 0.17) * j / 8, 0.32 + b) for j, b in enumerate(beat)], 0.008,
                       glow[2])
            else:
                for r in range(3):
                    for j in range(5):
                        s.disc(
                            x + 0.09 + j * 0.05,
                            0.26 + r * 0.06,
                            0.012,
                            tone(("#e8584a", "#ffd34a", "#5ae0a0", "#4a5a6a")[int(s.rng.integers(4))]),
                        )
        s.box(0, 0.08, s.wide, 0.105, LAMP)
    elif i == 1:
        for k, x in enumerate(s.spread(0.44)):
            if k % 2 == 0:  # a creature asleep in a tank
                steel = _shades("#6a7888")
                s.box(x - 0.085, 0.36, x + 0.085, 0.84, glow[1])
                s.box(x - 0.085, 0.36, x - 0.060, 0.84, glow[3])
                s.box(x + 0.060, 0.36, x + 0.085, 0.84, glow[0])
                s.disc(x, 0.55, 0.036, glow[0])
                s.disc(x + 0.004, 0.65, 0.030, glow[0], 1.9)
                s.line([(x - 0.01, 0.62), (x - 0.045, 0.69)], 0.018, glow[0], 0.010)
                for dy in (0.42, 0.47, 0.76):
                    s.disc(x + s.pick(-0.05, 0.05), dy, 0.009, glow[3])
                _slab(s, x - 0.11, 0.30, x + 0.11, 0.37, steel, 0.08)
                _slab(s, x - 0.12, 0.83, x + 0.12, 0.92, steel, 0.08)
                s.disc(x + 0.06, 0.875, 0.012, tone("#e8584a"))
            else:  # a bench with flasks
                _slab(s, x - 0.19, 0.76, x + 0.19, 0.785, _shades("#e0e6ec"), 0.03)
                _slab(s, x - 0.17, 0.785, x + 0.17, 0.92, _shades("#8a98a8"), 0.04)
                for dx, colour in ((-0.12, "#e86ab0"), (-0.03, "#5ab0f0"), (0.11, "#f0c04a")):
                    s.shape([(x + dx - 0.036, 0.76), (x + dx - 0.010, 0.70), (x + dx + 0.010, 0.70),
                             (x + dx + 0.036, 0.76)], tone(colour))
                    s.box(x + dx - 0.010, 0.665, x + dx + 0.010, 0.71, tone("#d8ecf4"))
        s.box(0, 0.915, s.wide, 1.0, s.tones[1])
    else:
        s.box(0, 0.93, s.wide, 1.0, tone("#3a4450"))
        count = 2 * round(s.wide / 0.12)
        for k in range(count):
            x, w = k * s.wide / count, s.wide / count
            s.shape([(x + 0.02, 0.93), (x + w + 0.02, 0.93), (x + w, 0.955), (x, 0.955)],
                    tone("#f0c03a" if k % 2 else "#2a3038"))


def _bridge(s: Sheet, i: int, sky: Tone) -> None:
    """Inside a spaceship: stars through the windows, and lit panels."""
    if i == 0:
        s.box(0, 0, s.wide, 1.0, s.tones[1])
        count = max(2, round(s.wide / 0.62))
        for k in range(count):
            x, wide = (k + 0.5) * s.wide / count, s.wide / count
            half = wide * 0.40
            s.shape(
                [(x - half, 0.18), (x + half, 0.18), (x + half * 0.86, 0.60), (x - half * 0.86, 0.60)],
                s.tones[3],
            )
            glass = [(x - half * 0.93, 0.20), (x + half * 0.93, 0.20), (x + half * 0.80, 0.58),
                     (x - half * 0.80, 0.58)]
            s.shape(glass, tone("#0c0e24"))
            for _ in range(26):
                s.disc(x + s.pick(-0.74, 0.74) * half, s.pick(0.22, 0.56), 0.004, WHITE)
            if k % 2 == 0:
                s.disc(x + half * 0.22, 0.40, 0.095, _shades("#d8784a")[0])
                s.disc(x + half * 0.22 - 0.014, 0.386, 0.078, _shades("#d8784a")[1])
                s.line([(x + half * 0.22 - 0.075, 0.40), (x + half * 0.22 + 0.055, 0.375)], 0.014,
                       _shades("#d8784a")[3])
            _slab(s, x + wide / 2 - 0.03, 0.0, x + wide / 2 + 0.03, 1.0, s.tones, 0.25)
        s.box(0, 0.08, s.wide, 0.098, NEON[1])
    elif i == 1:
        steel = _shades("#5a6880")
        for x in s.spread(0.72):  # consoles
            s.shape([(x - 0.21, 0.74), (x + 0.21, 0.74), (x + 0.25, 0.84), (x - 0.25, 0.84)], steel[2])
            _slab(s, x - 0.21, 0.84, x + 0.21, 0.96, steel, 0.05)
            for a in range(3):
                s.shape(
                    [
                        (x - 0.18 + a * 0.13, 0.755),
                        (x - 0.08 + a * 0.13, 0.755),
                        (x - 0.078 + a * 0.13, 0.805),
                        (x - 0.19 + a * 0.13, 0.805),
                    ],
                    NEON[(1, 3, 0)[a]],
                )
            for a in np.arange(-0.19, 0.20, 0.042).tolist():
                s.disc(x + a, 0.824, 0.008, tone(("#e8584a", "#ffd34a",
                                                  "#5ae0a0")[int(s.rng.integers(3))]))
        s.box(0, 0.92, s.wide, 1.0, s.tones[1])
    else:
        s.box(0, 0.93, s.wide, 1.0, s.tones[1])
        s.box(0, 0.93, s.wide, 0.942, NEON[1])
        count = round(s.wide / 0.16)
        for k in range(count):
            s.box(k * s.wide / count, 0.945, k * s.wide / count + 0.007, 1.0, s.tones[0])


# --- roads, markets and open land -------------------------------------------------------------------
def _road(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        _range(s, 0.70, 0.20, 0.45, False)
    elif i == 1:
        top = s.ground(0.76, 0.07, 4)
        for k, x in enumerate(s.spread(0.42)):
            y = s.height(top, x) + 0.03
            if k % 3 == 0:  # a billboard
                for dx in (-0.09, 0.09):
                    s.line([(x + dx, y), (x + dx, y - 0.22)], 0.014, tone("#5c6474"))
                paint = _shades(("#e0584a", "#4a88d0", "#e0a83a")[int(s.rng.integers(3))])
                _slab(s, x - 0.16, y - 0.36, x + 0.16, y - 0.18, _shades("#e8e8ec"), 0.03)
                s.box(x - 0.148, y - 0.348, x + 0.148, y - 0.192, paint[1])
                s.disc(x - 0.08, y - 0.27, 0.042, paint[3])
                for up in (0.31, 0.27, 0.23):
                    s.box(x - 0.01, y - up, x + s.pick(0.06, 0.13), y - up + 0.017, WHITE)
            else:
                s.line([(x, y), (x, y - 0.12)], 0.022, _shades("#6a4a38")[1])
                for dx, dy, r in ((-0.05, 0.14, 0.062), (0.05, 0.15, 0.062), (0.0, 0.20, 0.072)):
                    s.disc(x + dx, y - dy, r, s.tones[0])
                    s.disc(x + dx - 0.012, y - dy - 0.012, r * 0.78, s.tones[2])
    else:
        s.box(0, 0.84, s.wide, 1.0, s.tones[1])
        s.box(0, 0.905, s.wide, 1.0, _shades("#4a4e5c")[1])
        s.box(0, 0.905, s.wide, 0.915, WHITE)
        count = round(s.wide / 0.24)
        for k in range(count):
            s.box(k * s.wide / count, 0.955, (k + 0.55) * s.wide / count, 0.966, tone("#f0c84a"))
        posts = round(s.wide / 0.20)
        for k in range(posts):
            s.box(k * s.wide / posts, 0.83, k * s.wide / posts + 0.018, 0.905, tone("#7a8294"))
        steel = _shades("#c0c8d4")
        s.box(0, 0.835, s.wide, 0.870, steel[1])
        s.box(0, 0.835, s.wide, 0.843, steel[3])
        s.box(0, 0.852, s.wide, 0.857, steel[0])


def _market(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        for k, x in enumerate(s.spread(0.30)):
            _house(s, x, 0.76, s.pick(0.40, 0.52), _shades(("#d8b48a", "#c89a7a", "#d0c0a0")[k % 3]),
                   _shades(("#a85a48", "#8a6a5a")[k % 2]), LAMP)
        s.box(0, 0.76, s.wide, 1.0, s.tones[0])
    elif i == 1:
        s.box(0, 0.83, s.wide, 1.0, s.tones[1])
        goods = (
            ("#e8483f", "#f08a3a", "#e8c04a"),
            ("#6ab850", "#8a5ac0", "#e8483f"),
            ("#c88a4a", "#e8c890", "#a8683a"),
        )
        for k, x in enumerate(s.spread(0.46)):
            _stall(s, x, 0.86, 0.34, ("#d8483f", "#4a88c8", "#5fa850", "#e0a03a")[k % 4], goods[k % 3])
    else:
        s.box(0, 0.92, s.wide, 1.0, s.tones[1])
        s.box(0, 0.92, s.wide, 0.930, s.tones[3])
        wood = _shades("#8a5c3c")
        for k, x in enumerate(s.spread(0.55)):
            if k % 2:
                _slab(s, x - 0.07, 0.84, x + 0.07, 0.95, wood)
                for y in (0.87, 0.905):
                    s.box(x - 0.07, y, x + 0.07, y + 0.007, wood[0])
                for dx in (-0.045, 0.0, 0.045):
                    s.disc(x + dx, 0.835, 0.026, tone("#e8583f"))
                    s.disc(x + dx - 0.007, 0.828, 0.008, WHITE)
            else:
                for dx in (-0.045, 0.045):
                    s.disc(x + dx, 0.905, 0.048, _shades("#c8a878")[0], 1.05)
                    s.disc(x + dx - 0.007, 0.898, 0.038, _shades("#c8a878")[1], 1.05)
                    s.disc(x + dx, 0.862, 0.022, _shades("#c8a878")[2], 0.6)
        for x in s.spread(0.6):
            s.line([(x, 0), (x, 0.12)], 0.006, tone("#3a2a34"))
            _lantern(s, x, 0.12, 0.036)


def _alps(s: Sheet, i: int, sky: Tone) -> None:
    if i == 0:
        _range(s, 0.78, 0.50, 0.55, True)
    elif i == 1:
        _range(s, 0.84, 0.30, 0.42, False)
        for x in s.spread(0.075):
            _pine_shape(s, x, s.pick(0.82, 0.88), s.pick(0.09, 0.15), _shades("#3f7460"))
        s.box(0, 0.87, s.wide, 1.0, _shades("#3f7460")[1])
    else:
        top = s.ground(0.89, 0.06, 4)
        for k, x in enumerate(s.spread(0.32)):
            y = s.height(top, x) + 0.03
            if k % 2:
                _pine_shape(s, x, y, s.pick(0.24, 0.36), _shades("#2f6a50"))
            else:
                rock = _shades("#8a92a0")
                for size, shade in ((0.055, 0), (0.045, 1), (0.024, 2)):
                    s.disc(x - (0.055 - size) * 0.5, y - (0.055 - size) * 0.5, size, rock[shade], 0.75)


def _meadow(s: Sheet, i: int, sky: Tone) -> None:
    petals = [tone(c) for c in ("#f06a7a", "#ffd34a", "#f8f4f0", "#b07ae8", "#f0964a")]
    if i == 0:
        s.ground(0.62, 0.16, 3)
        for x in s.spread(0.24):
            s.disc(x, 0.66 + s.pick(-0.02, 0.03), s.pick(0.02, 0.045), s.tones[0], 0.8)
    elif i == 1:  # a mill, and beds of flowers in rows
        top = s.ground(0.74, 0.08, 4)
        for x in s.spread(1.5, 1):
            y = s.height(top, x) + 0.03
            wall, red = _shades("#f0e6d4"), _shades("#c8584a")
            s.shape([(x - 0.075, y), (x - 0.052, y - 0.25), (x + 0.052, y - 0.25), (x + 0.075, y)],
                    wall[1])
            s.shape([(x + 0.03, y), (x + 0.02, y - 0.25), (x + 0.052, y - 0.25), (x + 0.075, y)],
                    wall[0])
            s.shape([(x - 0.065, y - 0.245), (x, y - 0.325), (x + 0.065, y - 0.245)], red[1])
            _arch(s, x, y, 0.022, 0.075, red[0])
            for a in (0.35, 0.35 + np.pi / 2, 0.35 + np.pi, 0.35 + 3 * np.pi / 2):
                dx, dy = float(np.cos(a)), float(np.sin(a))
                hub = (x, y - 0.235)
                s.line([hub, (hub[0] + 0.19 * dx, hub[1] + 0.19 * dy)], 0.010, _shades("#7a5240")[1])
                s.shape([(hub[0] + 0.05 * dx, hub[1] + 0.05 * dy), (hub[0] + 0.19 * dx,
                                                                    hub[1] + 0.19 * dy),
                         (hub[0] + 0.19 * dx - 0.045 * dy, hub[1] + 0.19 * dy + 0.045 * dx),
                         (hub[0] + 0.05 * dx - 0.045 * dy, hub[1] + 0.05 * dy + 0.045 * dx)], WHITE)
        for row in range(4):
            for x in s.spread(0.030):
                s.disc(x, s.height(top, x) + 0.045 + 0.040 * row, 0.012, petals[row])
    else:
        top = s.ground(0.90, 0.05, 4)
        _tall_grass(s, top, s.tones, 0.07)
        for x in s.spread(0.085):
            y = s.height(top, x) + s.pick(0.0, 0.05)
            tall, petal = s.pick(0.05, 0.12), petals[int(s.rng.integers(5))]
            s.line([(x, y), (x + 0.005, y - tall)], 0.009, s.tones[0])
            for a in range(5):
                s.disc(x + 0.005 + 0.016 * float(np.cos(1.257 * a)),
                       y - tall + 0.016 * float(np.sin(1.257 * a)), 0.011, petal)
            s.disc(x + 0.005, y - tall, 0.008, tone("#e89a3a"))


SCAPES: dict[str, Draw] = {"egypt": _egypt, "west": _west, "japan": _japan, "savanna": _savanna,
                           "favela": _favela, "sertao": _sertao, "ruins": _ruins, "coliseum": _coliseum,
                           "wasteland": _wasteland, "cyber": _cyber, "synth": _synth, "ocean": _ocean,
                           "harbour": _harbour, "falls": _falls, "canyon": _canyon, "glacier": _glacier,
                           "mine": _mine, "tunnel": _tunnel, "fungi": _fungi, "witchwood": _witchwood,
                           "moonland": _moonland, "mars": _mars, "alien": _alien, "fair": _fair,
                           "june": _june, "xmas": _xmas, "stadium": _stadium, "school": _school,
                           "library": _library, "tavern": _tavern, "throne": _throne, "lab": _lab,
                           "bridge": _bridge, "road": _road, "market": _market, "alps": _alps,
                           "meadow": _meadow}
VISTAS.update(SCAPES)

NIGHT = ["#120f34", "#241c54", "#3f2f72", "#6a4a8a"]
DAY = ["#4a9ee0", "#7fc0ea", "#b4def0", "#e8f2e4"]
DUSK = ["#5a6aa8", "#b87a8c", "#f0a878", "#f8d89c"]
# These have no sky of their own, or bring their own light; "à noite" does not change them.
CLOSED = frozenset({"mine", "tunnel", "school", "library", "tavern", "throne", "lab", "bridge",
                    "moonland", "alien", "cyber", "synth", "glacier", "june", "witchwood"})
# Worlds that draw what hangs in their sky.
OWN_SKY = frozenset({"moonland", "alien", "synth"})
# Read before the older places, since these words say more ("templo japonês", "cidade cyberpunk").
FIRST: list[tuple[str, str, tuple[list[str], list[str], str]]] = [
    (
        "lab",
        r"laboratorio|\blab\b|laboratory|cientista",
        (DAY, ["#9ab0bc", "#7a90a0", "#5a6a78"], "lab"),
    ),
    (
        "bridge",
        r"(?:interior|dentro|corredor|cabine|"
        r"ponte) d[aeo] (?:uma )?(?:nave|estacao espacial)|estacao espacial|"
        r"spaceship interior|space station",
        (NIGHT, ["#5a6a88", "#4a5870", "#3a4458"], "bridge"),
    ),
    (
        "moonland",
        r"(?:na|da|solo da|superficie da|base na) lua\b|\blunar|^lua$|on the moon",
        (["#05060f", "#0b0d1e", "#12152c", "#1a1e3a"], ["#7a8094", "#969cac", "#b0b4c0"], "moonland"),
    ),
    (
        "mars",
        r"\bmarte\b|marcian\w+|\bmars\b|martian",
        (["#8a4a44", "#c07a58", "#e0a878", "#f0cc9c"], ["#b8684a", "#c8704a", "#b85a3c"], "mars"),
    ),
    (
        "alien",
        r"alienigena|outro (?:planeta|mundo)|planeta (?:estranho|desconhecido)|extraterrestre|alien",
        (["#1c1040", "#3f1f6a", "#7a3a8a", "#c86a9a"], ["#5a3a80", "#4a3f8a", "#3a2f6a"], "alien"),
    ),
    (
        "cyber",
        r"cyberpunk|ciberpunk|neon|cidade (?:do futuro|futurista)|futurist\w+|cyber",
        (["#120a2c", "#2a1250", "#5a1f70", "#a83a80"], ["#33205c", "#241848", "#1a1236"], "cyber"),
    ),
    (
        "synth",
        r"synthwave|vaporwave|retrowave|anos 80|\bmatrix|mundo digital|realidade virtual|outrun",
        (["#14082e", "#34105a", "#7a1f7a", "#e0508a"], ["#3a1660", "#241046", "#1a0c38"], "synth"),
    ),
    (
        "egypt",
        r"egito|egipci\w+|piramide|farao|esfinge|egypt|pyramid",
        (["#4f9fd8", "#8cc6e4", "#d8e0c4", "#f8e0a8"], ["#d8a868", "#e0b878", "#e0b06c"], "egypt"),
    ),
    (
        "west",
        r"velho oeste|\boeste\b|faroeste|bangue.?bangue|saloon|cowboy|wild west|western",
        (["#5a9ed0", "#a0c8d8", "#f0d8b0", "#f8c888"], ["#c87a58", "#b8845c", "#d09a60"], "west"),
    ),
    (
        "japan",
        r"\bjapao|japones\w*|\bjapan\w*|\btorii|pagode|\bdojo|"
        r"\bsamurai|templo oriental|\bkyoto|toquio antiga",
        (["#7fb4e0", "#b0d4ee", "#f0dce0", "#fbe8dc"], ["#8a9ec0", "#8aa878", "#7a9a68"], "japan"),
    ),
    (
        "savanna",
        r"savana|africa\w*|\bsafari|savanna\w*",
        (["#e08a4a", "#f0ac5a", "#f8cc78", "#fce8a8"], ["#c88a58", "#c89a4a", "#b88a3c"], "savanna"),
    ),
    (
        "favela",
        r"favela|comunidade|\bmorro\b|rio de janeiro|\bcarioca|pao de acucar",
        (DAY, ["#6a9a94", "#6a9a60", "#b8684c"], "favela"),
    ),
    (
        "sertao",
        r"sertao|sertanej\w+|caatinga|nordest\w+|terra seca",
        (["#5aa4dc", "#9ccce4", "#f0e4c0", "#f8d89c"], ["#b8907a", "#d8a068", "#cc8a54"], "sertao"),
    ),
    (
        "coliseum",
        r"coliseu|\barena\b|gladiador\w*|anfiteatro|colosseum|amphitheat\w+",
        (DAY, ["#d8b48a", "#b08a68", "#e0c08a"], "coliseum"),
    ),
    (
        "wasteland",
        r"apocalip\w+|apocalypse|post.?apocalyptic|"
        r"cidade (?:destruida|abandonada|em ruinas|bombardeada)|"
        r"(?:campo de batalha|trincheira|\bguerra\b)|wasteland|battlefield|destroyed city",
        (["#6a5a5c", "#98806c", "#c8a880", "#e0c89c"], ["#9a8478", "#6a5c5c", "#7a6654"], "wasteland"),
    ),
    (
        "ruins",
        r"ruina|\bgrecia|\bgreg[ao]\b|\bolimpo|templo|\bruins?\b|\btemple|\bgreek",
        (DAY, ["#a8bcb8", "#c0b8a0", "#7aa05a"], "ruins"),
    ),
    (
        "ocean",
        r"navio|pirata|alto.?mar|\boceano|\bno mar\b|^mar$|\bocean|open sea|pirate",
        (DAY, ["#6aa8c0", "#3a88b8", "#2a70a0"], "ocean"),
    ),
    (
        "harbour",
        r"\bporto\b|\bcais\b|\bdocas?\b|\bpier\b|harbou?r|\bdocks?\b",
        (["#5a94c0", "#90bcd0", "#d0dcd4", "#f4e0b8"], ["#7a8ca0", "#5a7488", "#8a6248"], "harbour"),
    ),
    (
        "falls",
        r"cachoeira|cascata|queda d.?agua|\blago\b|\blagoa|\brio\b|waterfall|\blake|\briver",
        (DAY, ["#7ab8a0", "#4f9a5c", "#3f8a50"], "falls"),
    ),
    (
        "canyon",
        r"canion|canyon|desfiladeiro|penhasco|\bgorge\b|\bcliffs?\b",
        (["#5aa0d4", "#94c8e0", "#e0dcc8", "#f8d8a8"], ["#d89878", "#c06a48", "#a85a40"], "canyon"),
    ),
    (
        "glacier",
        r"aurora|geleira|iceberg|\bartic[oa]|antartid\w+|"
        r"polo (?:norte|sul)|glacier|\barctic|antarctic\w*",
        (["#0c1838", "#16305a", "#28507c", "#4a7ca0"], ["#6a94b8", "#4a80a8", "#c8dcea"], "glacier"),
    ),
    (
        "mine",
        r"\bminas?\b(?! gerais)|mineracao|garimpo|cristais|"
        r"caverna de cristal|\bmine\b|\bmining|crystals?",
        (["#14121f", "#1b1830", "#252140", "#2e294e"], ["#4a3f54", "#3f3448", "#33293c"], "mine"),
    ),
    (
        "tunnel",
        r"esgoto|\bmetro\b|\btunel|subterraneo|\bsewer|\bsubway|\btunnel",
        (["#14181c", "#1c2228", "#262e34", "#303a40"], ["#4a5a58", "#5a6664", "#4a5450"], "tunnel"),
    ),
    (
        "fungi",
        r"cogumelo|floresta (?:encantad|magic)\w*|\bfada|mushroom|enchanted|fairy",
        (["#2a3f74", "#4a6aa0", "#7fa8c0", "#c0e0c8"], ["#5a80a0", "#4a8a80", "#3a7a5c"], "fungi"),
    ),
    (
        "witchwood",
        r"(?:floresta|bosque|mata) (?:sombri|escur|negr|assombrad|"
        r"maldit)\w*|dark forest|(?:spooky|haunted) "
        r"(?:forest|woods)",
        (["#101a24", "#1a2c34", "#2a4444", "#466458"], ["#30504c", "#1f383a", "#18282e"], "witchwood"),
    ),
    (
        "fair",
        r"\bcirco|parque de diversoes|roda gigante|montanha.?russa|"
        r"\bcircus|amusement park|carnival|carnaval",
        (["#5a9ae0", "#94c0ec", "#d0dcf0", "#f8e4e8"], ["#a0a8c8", "#7ab070", "#6aa05c"], "fair"),
    ),
    ("june", r"junin[ao]|sao joao|arraia|quermesse", (NIGHT, ["#33305c", "#8a6a50", "#a07a54"], "june")),
    (
        "xmas",
        r"\bnatal\b|natalin\w+|papai noel|christmas|\bxmas",
        (["#14224a", "#24407a", "#4a70a4", "#8aa8cc"], ["#6a90b8", "#d0e0ee", "#e4eef6"], "xmas"),
    ),
    (
        "stadium",
        r"estadio|ginasio|campo de futebol|quadra|arquibancada|stadium|football field|soccer",
        (DAY, ["#5c6884", "#4a9a54", "#4fa058"], "stadium"),
    ),
    (
        "school",
        r"\bescola|sala de aula|\bcolegio|\bschool|classroom",
        (DAY, ["#e0cc9c", "#c8a878", "#b08a60"], "school"),
    ),
    (
        "library",
        r"biblioteca|livraria|\blibrary|bookshop",
        (DAY, ["#7a5a48", "#6a4a3c", "#5a3a34"], "library"),
    ),
    (
        "tavern",
        r"taverna|estalagem|\bbar\b|\btavern|\binn\b",
        (NIGHT, ["#a87a50", "#7a5238", "#5a3a2c"], "tavern"),
    ),
    (
        "throne",
        r"sala do trono|\btrono|salao (?:real|do rei)|throne",
        (DAY, ["#8a84a0", "#a8a0b0", "#8a3040"], "throne"),
    ),
    (
        "road",
        r"rodovia|\bestrada|\bpista\b|autoestrada|highway|\broad\b|race ?track",
        (DAY, ["#8ab0b0", "#6aa85c", "#7ab060"], "road"),
    ),
    (
        "market",
        r"\bmercado|\bfeira\b|\bbazar|\bmarket|\bbazaar",
        (DAY, ["#c8b090", "#c0a480", "#a88a68"], "market"),
    ),
]
# Read after them: words that often come with a better one ("montanha com neve", "campo de flores").
LAST: list[tuple[str, str, tuple[list[str], list[str], str]]] = [
    (
        "alps",
        r"montanha|\bserra\b|cordilheira|\balpes|mountain|\balps",
        (DAY, ["#7a94b8", "#6a8a94", "#5a9a58"], "alps"),
    ),
    (
        "meadow",
        r"campo (?:florid\w+|de (?:flor|girass|lavanda|tulipa)\w*)|"
        r"\bflor(?:es|ido)\b|\bprado|\bjardim|paraiso|"
        r"meadow|flower|garden",
        (DAY, ["#8ac49a", "#6ab45c", "#5aa84c"], "meadow"),
    ),
]
