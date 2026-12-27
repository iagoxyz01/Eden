"""What painted people work with: tools, a crate, a mug, and the water, chips and line that go along.

Every thing is drawn once, with the ink line of the painted figures, in body heights around the hand:
+x goes along the handle and +y is up.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

Point = tuple[float, float]
INK = "#1d1613"
_WOOD, _WOOD_DARK, _WOOD_LIGHT = "#8a5a34", "#6b4226", "#b17c4c"
_METAL, _METAL_DARK, _METAL_LIGHT = "#9aa6bd", "#66718b", "#e3e9f4"
UNIT = 420  # pixels of the picture for one body height
_FINE = 3  # drawn larger, then made smaller


@dataclass(frozen=True)
class Tool:
    image: Image.Image  # premultiplied
    grip: Point  # in its pixels
    reach: tuple[float, float]  # how far it goes behind and ahead of the hand
    end: Point  # the blade, the rose of the can or the top of the rod, in body heights


class _Pen:
    def __init__(self, left: float, low: float, right: float, high: float) -> None:
        self.left, self.high, self.k = left, high, UNIT * _FINE
        self.image = Image.new("RGBA", (round((right - left) * self.k), round((high - low) * self.k)))
        self.pen = ImageDraw.Draw(self.image)

    def spot(self, p: Point) -> Point:
        return (p[0] - self.left) * self.k, (self.high - p[1]) * self.k

    def line(self, points: Sequence[Point], width: float, colour: str) -> None:
        spots = [self.spot(p) for p in points]
        self.pen.line(spots, fill=colour, width=round(width * self.k), joint="curve")
        r = width * self.k / 2
        for x, y in (spots[0], spots[-1]):
            self.pen.ellipse((x - r, y - r, x + r, y + r), fill=colour)

    def rod(self, points: Sequence[Point], width: float, colour: str, light: str | None = None) -> None:
        self.line(points, width + .016, INK)
        self.line(points, width, colour)
        if light:
            self.line([(x, y + width * .2) for x, y in points], width * .3, light)

    def shape(self, points: Sequence[Point], colour: str, ink: float = .009) -> None:
        self.pen.polygon([self.spot(p) for p in points], fill=colour)
        if ink:
            self.line([*points, points[0]], ink, INK)

    def oval(self, at: Point, rx: float, ry: float, colour: str, ink: float = .009) -> None:
        self.shape([(at[0] + rx * math.cos(a), at[1] + ry * math.sin(a))
                    for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)], colour, ink)

    def done(self, reach: tuple[float, float], end: Point) -> Tool:
        small = self.image.convert("RGBa").resize(
            (self.image.width // _FINE, self.image.height // _FINE), Image.Resampling.LANCZOS)
        x, y = self.spot((0, 0))
        return Tool(small, (x / _FINE, y / _FINE), reach, end)


def _hoe() -> Tool:
    p = _Pen(-.22, -.20, .56, .08)
    p.rod([(-.18, 0), (.46, 0)], .022, _WOOD, _WOOD_LIGHT)
    p.shape([(.43, .028), (.49, .028), (.525, -.06), (.52, -.155), (.44, -.155), (.455, -.06)], _METAL)
    p.shape([(.445, -.125), (.52, -.125), (.52, -.155), (.44, -.155)], _METAL_LIGHT, 0)
    p.line([(.43, .028), (.49, .028)], .012, INK)
    return p.done((-.2, .54), (.48, -.14))


def _pickaxe() -> Tool:
    p = _Pen(-.20, -.26, .52, .26)
    p.rod([(-.16, 0), (.42, 0)], .026, _WOOD, _WOOD_LIGHT)
    outer = [(.40 + .075 * math.cos(a * math.pi / 2), .22 * a) for a in np.linspace(-1, 1, 25)]
    inner = [(.385 + .025 * math.cos(a * math.pi / 2), .22 * a) for a in np.linspace(1, -1, 25)]
    p.shape([*outer, *inner], _METAL)
    p.line([(x - .012, y) for x, y in outer[3:-3]], .010, _METAL_LIGHT)
    p.shape([(.385, -.032), (.46, -.032), (.46, .032), (.385, .032)], _METAL_DARK)
    return p.done((-.18, .48), (.40, -.2))


def _hammer() -> Tool:
    p = _Pen(-.12, -.14, .36, .14)
    p.rod([(-.08, 0), (.26, 0)], .026, _WOOD, _WOOD_LIGHT)
    p.shape([(.225, -.085), (.315, -.085), (.315, .06), (.30, .10), (.24, .10), (.225, .06)], _METAL)
    p.shape([(.222, -.10), (.318, -.10), (.318, -.07), (.222, -.07)], _METAL_DARK)
    p.line([(.245, -.05), (.245, .07)], .012, _METAL_LIGHT)
    return p.done((-.1, .33), (.27, -.1))


def _rod() -> Tool:
    p = _Pen(-.20, -.08, .74, .05)
    p.line([(.10, 0), (.40, .004), (.70, .018)], .018, INK)
    p.line([(.10, 0), (.40, .004), (.70, .018)], .008, _WOOD_LIGHT)
    p.rod([(-.16, 0), (.12, 0)], .024, _WOOD_DARK, _WOOD)
    p.oval((.055, -.036), .026, .026, _METAL)
    p.oval((.055, -.036), .010, .010, _METAL_DARK, .004)
    return p.done((-.18, .72), (.70, .018))


def _can() -> Tool:
    """It hangs from its handle, so the hand is above it."""
    p = _Pen(-.17, -.29, .33, .06)
    p.rod([(-.075, -.085), (-.06, -.015), (0, .005), (.06, -.015), (.075, -.085)], .014, "#4d7f9c")
    p.line([(.07, -.20), (.24, -.075)], .046, INK)
    p.line([(.07, -.20), (.24, -.075)], .030, "#6fa8c7")
    p.shape([(.215, -.035), (.285, -.095), (.30, -.075), (.235, -.015)], "#4d7f9c")
    p.shape([(-.105, -.085), (.105, -.085), (.12, -.25), (-.12, -.25)], "#6fa8c7")
    p.shape([(-.095, -.10), (-.055, -.10), (-.065, -.235), (-.107, -.235)], "#a9d3e8", 0)
    p.shape([(-.12, -.235), (.12, -.235), (.12, -.262), (-.12, -.262)], "#4d7f9c")
    p.oval((0, -.085), .105, .016, "#35607a")
    return p.done((-.14, .30), (.28, -.05))


def _crate() -> Tool:
    p = _Pen(-.20, -.17, .20, .17)
    p.shape([(-.165, -.13), (.165, -.13), (.165, .13), (-.165, .13)], _WOOD_LIGHT, .012)
    for y in (-.045, .045):
        p.line([(-.16, y), (.16, y)], .007, _WOOD_DARK)
    p.shape([(-.14, -.13), (-.10, -.13), (.14, .13), (.10, .13)], _WOOD, .006)
    for low in (-.13, .095):
        p.shape([(-.18, low), (.18, low), (.18, low + .035), (-.18, low + .035)], _WOOD)
    for x in (-.155, .155):
        for y in (-.112, .112):
            p.oval((x, y), .006, .006, _METAL_LIGHT, .003)
    return p.done((-.18, .18), (0, 0))


def _mug() -> Tool:
    p = _Pen(-.08, -.09, .12, .09)
    p.rod([(.045, .035), (.085, .03), (.085, -.03), (.045, -.04)], .010, _WOOD)
    p.shape([(-.05, -.06), (.05, -.06), (.055, .05), (-.055, .05)], _WOOD_LIGHT)
    for y in (-.035, .022):
        p.line([(-.05, y), (.05, y)], .010, _METAL_DARK)
    p.oval((0, .052), .055, .013, "#f5edd8")
    return p.done((-.06, .1), (0, .05))


_MAKERS: dict[str, Callable[[], Tool]] = {
    "hoe": _hoe, "pickaxe": _pickaxe, "hammer": _hammer, "fishing_rod": _rod, "watering_can": _can,
    "crate": _crate, "mug": _mug}
# The clips whose tool is drawn here. A fighter keeps the weapon that was painted.
OF_CLIP = {"till": "hoe", "mine": "pickaxe", "build": "hammer", "fish_cast": "fishing_rod",
           "fish_wait": "fishing_rod", "water": "watering_can", "carry_walk": "crate", "drink": "mug"}
CARRIED = ("hoe", "pickaxe", "fishing_rod")  # tools that somebody can hold all the time
CHIPS = {"till": ("#7a5233", "#5b3a22"), "mine": ("#c9d0dd", "#7d8596"), "chop": ("#d9b078", "#a87942"),
         "build": ("#ffe9a8", "#ffb84a")}


@lru_cache(maxsize=16)
def tool(name: str) -> Tool:
    return _MAKERS[name]()


def chips(at: Point, age: int, unit: float, size: tuple[int, int],
          colours: Sequence[str]) -> Image.Image:
    """Earth, stone or wood that flies from where the tool hits. ``age`` counts the frames since."""
    image = Image.new("RGBA", size)
    pen = ImageDraw.Draw(image)
    for i in range(9):
        way = math.radians(20 + 140 * i / 8)
        far = (.07 + .035 * (i * 5 % 4)) * (1 + age * .7) * unit
        x = at[0] + math.cos(way) * far
        y = at[1] - math.sin(way) * far + (.05 * age * age) * unit
        r = (.017 - .003 * age + .004 * (i % 3)) * unit
        turn = i * 40 + age * 50
        spots = [(x + r * math.cos(a), y + r * math.sin(a) * .8)
                 for a in np.radians([turn, turn + 80, turn + 170, turn + 260])]
        pen.polygon(spots, fill=colours[i % len(colours)], outline=INK)
    return image.convert("RGBa")


def shower(at: Point, ground: float, way: float, step: int, unit: float,
           size: tuple[int, int]) -> Image.Image:
    """Drops from the rose of the can to the ground, and the small splashes there."""
    image = Image.new("RGBA", size)
    pen = ImageDraw.Draw(image)
    for i in range(12):
        t = (i / 12 + step * .29) % 1
        spread = (i * 7 % 5 - 2) * .024
        x = at[0] + (way * (.03 + .10 * t) + spread * (.4 + t)) * unit
        y = at[1] + (ground - at[1]) * t ** 1.4
        r = .010 * unit
        pen.ellipse((x - r * .8, y - r * 1.9, x + r * .8, y + r * 1.1), fill="#8fd6ff",
                    outline="#3f8fc4")
    for i in range(3):
        x = at[0] + (way * .12 + (i - 1) * .055) * unit
        r = (.022 + .010 * ((i + step) % 3)) * unit
        pen.arc((x - r, ground - r * .35, x + r, ground + r * .35), 0, 360, fill="#bfe9ff",
                width=max(1, round(.006 * unit)))
    return image.convert("RGBa")


def notes(at: Point, way: Point, t: float, unit: float, size: tuple[int, int],
          colour: str) -> Image.Image:
    """Music that flies from an instrument to where ``way`` points. ``t`` goes from 0 to 1."""
    image = Image.new("RGBA", size)
    pen = ImageDraw.Draw(image)
    for i in range(3):
        far = (.10 + .13 * i + .20 * t) * unit
        side = (.07 * (i - 1) + .03 * math.sin(5 * t + 2 * i)) * unit
        x, y = at[0] + way[0] * far + way[1] * side, at[1] + way[1] * far - way[0] * side
        r = (.030 + .006 * (i % 2)) * unit
        for grown, tone in ((.010 * unit, INK), (0, colour)):
            wide = max(1, round(.012 * unit + 2 * grown))
            stem = x + r * .8, y - r * 3.4
            pen.line([(x + r * .8, y), stem], fill=tone, width=wide)
            pen.line([stem, (stem[0] + r * 1.1, stem[1] + r * 1.1)], fill=tone, width=wide)
            wide_r, high_r = r + grown, r * .75 + grown
            pen.ellipse((x - wide_r, y - high_r, x + wide_r, y + high_r), fill=tone)
    return image.convert("RGBa")


def seeds(at: Point, ground: float, t: float, unit: float, size: tuple[int, int]) -> Image.Image:
    """Seeds that fall from the hand."""
    image = Image.new("RGBA", size)
    pen = ImageDraw.Draw(image)
    for i in range(7):
        fall = min(1.0, max(0.0, t * 1.8 - i * .1))
        if not fall:
            continue
        x = at[0] + ((i * 3 % 7) - 3) * .018 * unit * (.5 + fall)
        y = at[1] + (ground + (i % 3) * .012 * unit - at[1]) * fall ** 1.6
        r = .011 * unit
        pen.ellipse((x - r * .75, y - r, x + r * .75, y + r), fill="#f0d27a", outline=INK)
    return image.convert("RGBa")


def line(top: Point, float_at: Point, unit: float, size: tuple[int, int], slack: float) -> Image.Image:
    """The fishing line, its float and the ring that it makes in the water."""
    image = Image.new("RGBA", size)
    pen = ImageDraw.Draw(image)
    spots = []
    for t in np.linspace(0, 1, 20):
        sag = math.sin(math.pi * t) * slack * unit
        spots.append((top[0] + (float_at[0] - top[0]) * t, top[1] + (float_at[1] - top[1]) * t + sag))
    pen.line(spots, fill="#eef4ff", width=max(1, round(.006 * unit)), joint="curve")
    x, y = float_at
    r = .055 * unit
    pen.arc((x - r, y - r * .3 + .01 * unit, x + r, y + r * .3 + .01 * unit), 0, 360, fill="#cfeeff",
            width=max(1, round(.007 * unit)))
    r = .018 * unit
    pen.ellipse((x - r, y - r, x + r, y + r), fill="#f5f5f5", outline=INK)
    pen.pieslice((x - r, y - r, x + r, y + r), 180, 360, fill="#d8323a", outline=INK)
    return image.convert("RGBa")
