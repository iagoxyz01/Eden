"""A bow whose limbs bend and whose string follows the hand, and its arrow.

It is drawn for every hold and not turned from one picture, because a bow changes its shape while it
is drawn. All lengths are in body heights; ``x`` runs along the arrow and starts at the string hand.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

ARROW = 0.43
BRACE = 0.085  # from the string at rest to the handle
HALF = 0.31  # from the handle to a tip
_FINE = 4  # drawn larger and then shrunk, for clean edges
_LINE = "#1d1210"
_WOOD, _DARK, _LIGHT = "#8c4f26", "#5f3118", "#c98a4c"
_GOLD, _GRIP, _STRING = "#e0ae45", "#3a2430", "#f2ead8"
Spot = tuple[float, float]


def _limb(pull: float) -> list[Spot]:
    """The middle line of the upper limb, from the handle to the tip. The handle is at 0, 0."""
    strain = max(pull - BRACE, 0) / (ARROW - BRACE)
    high = HALF * (1 - 0.13 * strain)
    back = BRACE + 0.075 * strain
    out = []
    for i in range(17):
        t = i / 16
        curl = max(t - 0.78, 0) / 0.22
        x = 0.022 * math.sin(math.pi * min(t * 1.6, 1)) - back * t ** 2.1 + 0.05 * curl ** 1.5
        out.append((x, high * t))
    return out


def _ribbon(line: Sequence[Spot], widths: Sequence[float]) -> list[Spot]:
    """A line with a width at each of its points, as an outline."""
    points = np.array(line)
    way = np.gradient(points, axis=0)
    way /= np.maximum(np.hypot(way[:, 0], way[:, 1]), 1e-9)[:, None]
    side = np.stack([-way[:, 1], way[:, 0]], 1) * np.array(widths)[:, None]
    return [(float(x), float(y)) for x, y in np.vstack([points + side, (points - side)[::-1]])]


class _Pen:
    """Draws in body heights on a canvas that is turned to an angle."""

    def __init__(self, size: tuple[int, int], at: Spot, angle: float, scale: float) -> None:
        self.size, self.at, self.scale = size, at, scale * _FINE
        self.cos, self.sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        self.image = Image.new("RGBA", (size[0] * _FINE, size[1] * _FINE))
        self.pen = ImageDraw.Draw(self.image)

    def spot(self, point: Spot) -> Spot:
        x, y = point
        return (self.at[0] * _FINE + (x * self.cos - y * self.sin) * self.scale,
                self.at[1] * _FINE - (x * self.sin + y * self.cos) * self.scale)

    def shape(self, points: Sequence[Spot], tone: str) -> None:
        self.pen.polygon([self.spot(p) for p in points], fill=tone)

    def line(self, points: Sequence[Spot], width: float, tone: str) -> None:
        self.pen.line([self.spot(p) for p in points], fill=tone, joint="curve",
                      width=max(round(width * self.scale), _FINE))

    def done(self) -> Image.Image:
        return self.image.resize(self.size, Image.Resampling.BOX)


def _arrow(pen: _Pen, x: float) -> None:
    """An arrow with its end at ``x``."""
    tip = x + ARROW
    for extra, tones in ((0.0045, (_LINE,) * 3), (0, ("#d9b27a", "#d8dee8", "#c8293a"))):
        shaft, steel, feather = tones
        pen.shape(_ribbon([(x, 0), (tip - 0.04, 0)], [0.004 + extra] * 2), shaft)
        e = extra
        pen.shape([(tip + 1.6 * e, 0), (tip - 0.05 - e, 0.016 + e), (tip - 0.038 - e, 0),
                   (tip - 0.05 - e, -0.016 - e)], steel)
        for up in (1, -1):
            pen.shape([(x + 0.012 - e, 0), (x - 0.006 - e, up * (0.02 + e)),
                       (x + 0.052, up * (0.02 + e)), (x + 0.075 + e, 0)], feather)
    pen.shape([(tip - 0.004, 0.0015), (tip - 0.047, 0.013), (tip - 0.038, 0.0015)], "#ffffff")


def draw(size: tuple[int, int], at: Spot, angle: float, scale: float, pull: float,
         nocked: bool) -> Image.Image:
    """The bow with its handle ``pull`` ahead of the string hand at ``at``."""
    pen = _Pen(size, at, angle, scale)
    upper = _limb(pull if nocked else BRACE)
    tips = []
    for up in (1, -1):
        line = [(pull + x, up * y) for x, y in upper]
        tips.append(line[-2])
        widths = [0.0135 - 0.0075 * i / 16 for i in range(17)]
        pen.shape(_ribbon(line, [w + 0.0055 for w in widths]), _LINE)
        pen.shape(_ribbon(line, widths), _WOOD)
        inner = [(x - 0.4 * w, y) for (x, y), w in zip(line, widths, strict=True)]
        pen.shape(_ribbon(inner, [w * 0.5 for w in widths]), _DARK)
        outer = [(x + 0.55 * w, y) for (x, y), w in zip(line[2:13], widths[2:13], strict=True)]
        pen.shape(_ribbon(outer, [w * 0.22 for w in widths[2:13]]), _LIGHT)
        for a, b in ((4, 5), (12, 13), (15, 16)):
            pen.shape(_ribbon(line[a:b + 1], [widths[a] + 0.0035] * 2), _GOLD)
    grip = [(pull + x, y) for x, y in ((0.004, -0.05), (0.0, 0), (0.004, 0.05))]
    pen.shape(_ribbon(grip, [0.022] * 3), _LINE)
    pen.shape(_ribbon(grip, [0.0165] * 3), _GRIP)
    string = [tips[0], (0.0, 0.0), tips[1]] if nocked else tips
    pen.line(string, 0.0085, _LINE)
    pen.line(string, 0.0045, _STRING)
    if nocked:
        _arrow(pen, 0)
    return pen.done()


def flying(size: tuple[int, int], at: Spot, way: Spot, scale: float, tones: tuple[str, str],
           strong: float) -> Image.Image:
    """An arrow that has just left the bow, with the wind it cuts. ``at`` is the handle."""
    angle = math.degrees(math.atan2(-way[1], way[0]))
    pen = _Pen(size, at, angle, scale)
    for y, start, long, tone in ((0, -0.1, 0.32, tones[1]), (0.03, 0.02, 0.17, tones[0]),
                                 (-0.034, -0.03, 0.2, tones[0])):
        end = start + long * strong
        pen.shape(_ribbon([(start, y), ((start + end) / 2, y), (end, y)],
                          [0.0005, 0.007 * strong, 0.001]), tone)
    _arrow(pen, 0.16)
    return pen.done()
