"""Draw the weapons, wings and tails that painted fighters use: `python scripts/draw_gear.py [names]`.

Everything lies along the x axis: the handle or root on the left, the tip on the right, and the
cutting edge at the bottom. Flat colours, one shadow, one light and a dark outline, as in the bodies.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from spriteforge.fighter.gear import FOLDER, GEAR

Point = tuple[float, float]
WIDTH, SCALE = 700, 3
INK = (22, 18, 30)
STEEL, GOLD, WOOD, LEATHER = (206, 216, 230), (236, 176, 62), (150, 92, 48), (74, 48, 52)


def curve(points: Sequence[Point], closed: bool = True, n: int = 14) -> list[Point]:
    """A smooth line through the points (Catmull-Rom)."""
    p = [np.array(q, float) for q in points]
    p = [p[-1], *p, p[0], p[1]] if closed else [p[0], *p, p[-1]]
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:], strict=False):
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(tuple(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t
                                    + (3 * b - a - 3 * c + d) * t**3)))
    if not closed:
        out.append(tuple(p[-1]))
    return out  # type: ignore[return-value]


def ribbon(spine: Sequence[Point], widths: Sequence[float]) -> list[Point]:
    """A band around a line, with its own width at every point."""
    line = np.array(curve(spine, closed=False))
    wide = np.interp(np.linspace(0, 1, len(line)), np.linspace(0, 1, len(widths)), widths)
    way = np.gradient(line, axis=0)
    side = np.stack([-way[:, 1], way[:, 0]], 1) / np.maximum(np.hypot(*way.T), 1e-6)[:, None]
    up, down = line + side * wide[:, None], line - side * wide[:, None]
    return [tuple(q) for q in np.concatenate([up, down[::-1]])]


class Sheet:
    def __init__(self, height: int, ink: float) -> None:
        self.size = (WIDTH * SCALE, height * SCALE)
        self.image = Image.new("RGBA", self.size)
        self.ink = ink

    def _mask(self, points: Sequence[Point]) -> Image.Image:
        mask = Image.new("L", self.size)
        ImageDraw.Draw(mask).polygon([(x * SCALE, y * SCALE) for x, y in points], fill=255)
        return mask

    def shape(
        self, points: Sequence[Point], colour: tuple[int, int, int], shadow: float = 6,
        light: float = 0, marks: Sequence[tuple[Sequence[Point], tuple[int, int, int]]] = (),
        lines: Sequence[Sequence[Point]] = (),
    ) -> None:
        """A closed shape. ``shadow`` is the depth of the shade along its lower side."""
        mask = self._mask(points)
        paint = Image.new("RGB", self.size, colour)
        dark = tuple(round(c * f) for c, f in zip(colour, (0.55, 0.52, 0.68), strict=True))
        pale = tuple(round(c + (255 - c) * 0.6) for c in colour)
        if shadow:
            up = ImageChops.offset(mask, 0, -round(shadow * SCALE))
            paint.paste(dark, (0, 0), ImageChops.subtract(mask, up))
        if light:
            down = ImageChops.offset(mask, 0, round(light * SCALE))
            paint.paste(pale, (0, 0), ImageChops.subtract(mask, down))
        for area, tone in marks:
            paint.paste(tone, (0, 0), self._mask(area))
        pen = ImageDraw.Draw(paint)
        for line in lines:
            pen.line([(x * SCALE, y * SCALE) for x, y in line], fill=INK,
                     width=round(self.ink * 0.6 * SCALE), joint="curve")
        # The blurred shape passes 26 of 255 at 1.28 radii from its edge: a quick, even outline.
        outline = mask.filter(ImageFilter.GaussianBlur(self.ink * SCALE / 1.28))
        outline = outline.point(lambda a: 255 * (a > 26))
        self.image.paste(INK, (0, 0), outline)
        self.image.paste(paint, (0, 0), mask)

    def bar(
        self, x0: float, x1: float, y: float, r: float, colour: tuple[int, int, int], wraps: int = 0
    ) -> None:
        turns = [[(x, y - r), (x + r * 0.9, y + r)] for x in np.linspace(x0 + r, x1 - r * 2, wraps)]
        self.shape([(x0, y - r), (x1, y - r), (x1, y + r), (x0, y + r)], colour, r * 0.8, r * 0.35,
                   lines=turns)

    def ball(self, x: float, y: float, r: float, colour: tuple[int, int, int]) -> None:
        self.shape([(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 6.28, 40)],
                   colour, r * 0.6, r * 0.25)


def katana() -> Sheet:
    s = Sheet(90, 6)
    s.bar(14, 168, 44, 11, (150, 34, 44), 9)
    s.ball(14, 44, 11, GOLD)
    spine = [(180, 40), (340, 33), (520, 33), (672, 46)]
    top = curve([(180, 31), (340, 22), (520, 21), (690, 38)], False)
    low = curve([(690, 38), (660, 52), (520, 47), (340, 47), (180, 53)], False)
    temper = curve([(690, 38), (650, 43), (520, 37), (340, 37), (180, 43)], False)
    s.shape([*top, *low], (150, 164, 188), 0, marks=[([*temper, *low[::-1]], (240, 246, 252))],
            lines=[curve(spine, False)])
    s.shape([(166, 20), (184, 20), (184, 66), (166, 66)], GOLD, 10, 5)
    return s


def espada() -> Sheet:
    s = Sheet(130, 6)
    s.bar(24, 140, 65, 11, (60, 74, 140), 7)
    s.ball(20, 65, 17, GOLD)
    s.shape([(160, 38), (640, 42), (692, 65), (640, 88), (160, 92)], STEEL, 0,
            marks=[([(160, 65), (692, 65), (640, 88), (160, 92)], (142, 156, 186)),
                   ([(160, 58), (600, 60), (600, 70), (160, 72)], (104, 118, 156))])
    s.shape(curve([(140, 12), (160, 10), (170, 40), (170, 90), (160, 120), (140, 118), (146, 88),
                   (146, 42)]), GOLD, 9, 5)
    s.ball(156, 65, 13, (210, 40, 60))
    return s


def espadao() -> Sheet:
    """A sword for two hands: a long grip and a blade as wide as a hand."""
    s = Sheet(190, 6)
    s.bar(22, 152, 95, 11, LEATHER, 9)
    s.ball(18, 95, 16, GOLD)
    s.shape([(176, 46), (610, 50), (692, 95), (610, 140), (176, 144)], STEEL, 0,
            marks=[([(176, 95), (692, 95), (610, 140), (176, 144)], (142, 156, 186)),
                   ([(176, 84), (520, 87), (540, 95), (520, 103), (176, 106)], (104, 118, 156))])
    s.shape(curve([(148, 14), (168, 10), (184, 52), (184, 138), (168, 180), (148, 176), (158, 136),
                   (158, 54)]), GOLD, 10, 5)
    s.ball(170, 95, 14, (210, 40, 60))
    return s


def leque() -> Sheet:
    """An open war fan: red paper between ribs of steel, with a gold hem."""
    s = Sheet(920, 13)
    root, turn = (44.0, 460.0), math.radians(43)

    def at(far: float, angle: float) -> Point:
        return root[0] + far * math.cos(angle), root[1] + far * math.sin(angle)

    steps = np.linspace(-turn, turn, 15)
    for start, stop, tone in ((250, 600, (196, 44, 52)), (560, 632, GOLD)):
        s.shape([at(stop - 14 * (i % 2), a) for i, a in enumerate(steps)]
                + [at(start, a) for a in steps[::-1]], tone, 16, 0)
    for a in steps[::2]:
        s.shape(ribbon([at(0, a), at(300, a), at(616, a)], [13, 9, 5]), STEEL, 5, 0)
    s.ball(root[0] + 6, root[1], 26, GOLD)
    return s


def frasco() -> Sheet:
    """A round flask with a red potion."""
    s = Sheet(960, 22)
    glass = (214, 232, 240)
    s.shape([(270, 150), (430, 150), (430, 400), (270, 400)], glass, 0, 24)
    s.shape(oval(350, 620, 310, 310, 0), glass, 30, 24)
    s.shape([(350 + 262 * math.cos(a), 620 + 262 * math.sin(a)) for a in np.linspace(-0.28, 3.42, 40)],
            (214, 48, 62), 46, 14)
    for x, y, r in ((260, 640, 26), (400, 720, 34), (450, 610, 20)):
        s.shape(oval(x, y, r, r, 0), (246, 150, 150), 0, 0)
    s.shape([(232, 130), (468, 130), (468, 186), (232, 186)], glass, 14, 10)
    s.shape([(284, 30), (416, 30), (404, 132), (296, 132)], (168, 138, 98), 18, 8)
    return s


def rede() -> Sheet:
    """A gathered net that hangs from the hand, with leads along its hem."""
    s = Sheet(1000, 14)
    rope = (196, 168, 116)

    def at(along: float, across: float) -> Point:
        """``along`` runs down the net and ``across`` from its left edge, -1, to its right one."""
        wide = 26 + 250 * math.sin(along * math.pi / 2) ** 1.3
        return 350 + across * wide, 40 + 820 * along - 60 * along * across * across

    for turn in (-1, 1):
        for start in np.linspace(-2.6, 1.0, 10):
            line = [(t, turn * (start + 1.6 * t)) for t in np.linspace(0, 1, 40)]
            inside = [at(t, a) for t, a in line if abs(a) <= 1]
            if len(inside) > 3:
                s.shape(ribbon(inside, [9, 9]), rope, 5, 0)
    for side in (-1, 1):
        s.shape(ribbon([at(t, side) for t in np.linspace(0, 1, 12)], [12, 12]), rope, 6, 0)
    s.shape(ribbon([at(1, a) for a in np.linspace(-1, 1, 12)], [13, 13]), rope, 6, 0)
    for a in np.linspace(-1, 1, 6):
        x, y = at(1, float(a))
        s.ball(x, y + 14, 30, (112, 118, 136))
    s.shape(oval(350, 46, 46, 30, 0), rope, 14, 6)
    return s


def bomba() -> Sheet:
    """A round black bomb with a burning fuse."""
    s = Sheet(960, 22)
    s.shape(ribbon([(420, 330), (470, 220), (560, 190), (600, 110)], [16, 14, 13, 11]),
            (206, 178, 128), 8, 4)
    s.shape(oval(338, 620, 296, 296, 0), (58, 60, 78), 60, 26)
    s.shape([(330, 292), (440, 330), (412, 404), (300, 366)], (112, 118, 140), 16, 8)
    s.shape(oval(214, 510, 66, 40, -0.8), (176, 186, 210), 0, 0)
    star = [(600 + r * math.cos(k * math.pi / 8), 104 + r * math.sin(k * math.pi / 8))
            for k, r in enumerate([96, 44] * 8)]
    s.shape(star, (246, 158, 44), 0, 0)
    s.shape(oval(600, 104, 34, 34, 0), (255, 240, 170), 0, 0)
    return s


def machado() -> Sheet:
    s = Sheet(300, 6)
    s.bar(12, 672, 120, 11, WOOD)
    s.bar(30, 150, 120, 12, LEATHER, 7)
    blade = [*curve([(520, 112), (505, 170), (450, 225), (440, 270)], False),
             *curve([(440, 270), (545, 292), (660, 285), (692, 250)], False),
             *curve([(692, 250), (640, 205), (612, 165), (610, 112)], False)]
    edge = [*curve([(440, 270), (545, 292), (660, 285), (692, 250)], False),
            *curve([(692, 250), (645, 258), (545, 264), (440, 270)], False)]
    s.shape(blade, (126, 138, 164), 0, marks=[(edge, (240, 246, 252))],
            lines=[curve([(500, 235), (560, 244), (640, 232)], False)])
    s.shape([*curve([(530, 128), (540, 80), (520, 34)], False), (600, 22),
             *curve([(604, 40), (590, 80), (600, 128)], False)], (126, 138, 164), 12, 6)
    s.shape([(512, 98), (620, 98), (620, 144), (512, 144)], GOLD, 12, 6)
    return s


def martelo() -> Sheet:
    s = Sheet(300, 6)
    s.bar(12, 600, 150, 13, WOOD)
    s.bar(30, 170, 150, 15, LEATHER, 7)
    s.ball(16, 150, 18, GOLD)
    s.shape([(512, 60), (662, 60), (662, 240), (512, 240)], (112, 122, 148), 34, 14)
    for y in (18, 226):
        s.shape([(500, y), (674, y), (688, y + 14), (688, y + 42), (674, y + 56), (500, y + 56),
                 (486, y + 42), (486, y + 14)], STEEL, 16, 8)
    s.shape([(560, 118), (614, 118), (630, 150), (614, 182), (560, 182), (544, 150)], GOLD, 12, 6)
    return s


def lanca() -> Sheet:
    s = Sheet(80, 3.6)
    s.bar(8, 570, 40, 7, (150, 40, 44))
    s.bar(190, 300, 40, 8, LEATHER, 9)
    s.shape(curve([(548, 46), (536, 66), (512, 76), (526, 56), (520, 48)]), (226, 60, 54), 6)
    s.shape([*curve([(566, 34), (590, 20), (640, 22), (694, 40)], False),
             *curve([(694, 40), (640, 58), (590, 60), (566, 46)], False)], (232, 238, 248), 0,
            marks=[([(566, 40), (694, 40), (640, 60), (580, 62)], (146, 160, 190))])
    s.bar(546, 578, 40, 10, GOLD)
    s.ball(10, 40, 9, GOLD)
    return s


def foice() -> Sheet:
    s = Sheet(330, 4.4)
    s.bar(8, 668, 40, 9, (62, 50, 74))
    s.bar(120, 220, 40, 10, LEATHER, 8)
    outer = curve([(640, 30), (690, 90), (676, 190), (590, 282), (470, 318)], False)
    inner = curve([(470, 318), (560, 244), (610, 170), (614, 100), (590, 48)], False)
    edge = curve([(470, 318), (578, 256), (632, 176), (636, 96), (606, 44)], False)
    s.shape([*outer, *inner], (118, 126, 160), 0, marks=[([*edge, *inner[::-1]], (240, 246, 252))])
    s.shape([(580, 22), (656, 18), (668, 40), (656, 62), (580, 58)], (170, 60, 190), 12, 5)
    s.ball(10, 40, 11, (170, 60, 190))
    return s


def bastao() -> Sheet:
    s = Sheet(50, 3.8)
    s.bar(8, 692, 25, 8, (176, 116, 58))
    for x in (8, 612):
        s.bar(x, x + 80, 25, 10, GOLD)
    s.bar(230, 320, 25, 9, (170, 40, 46), 7)
    return s


def adaga() -> Sheet:
    s = Sheet(190, 10)
    s.bar(24, 220, 95, 20, LEATHER, 6)
    s.ball(26, 95, 26, GOLD)
    s.shape([*curve([(250, 60), (420, 52), (690, 78)], False),
             *curve([(690, 78), (560, 128), (400, 142), (250, 130)], False)], STEEL, 0,
            marks=[([(250, 98), (690, 78), (560, 128), (400, 142), (250, 130)], (244, 248, 253))])
    s.shape(curve([(218, 24), (250, 20), (262, 95), (250, 170), (218, 166), (232, 95)]), GOLD, 14, 8)
    return s


def tridente() -> Sheet:
    s = Sheet(170, 3.8)
    s.bar(8, 540, 85, 7, (38, 96, 128))
    s.bar(190, 300, 85, 8, GOLD, 9)
    for sign in (1, -1):
        s.shape([(x, 85 + sign * y) for x, y in [
            *curve([(530, 6), (528, 44), (560, 66), (650, 58)], False), (640, 74), (694, 54),
            (640, 34), (650, 44), *curve([(650, 44), (580, 48), (556, 34), (556, 6)], False)]],
                GOLD, 6, 3)
    s.shape([(540, 76), (636, 78), (628, 64), (696, 85), (628, 106), (636, 92), (540, 94)], GOLD, 7, 3)
    s.bar(520, 562, 85, 12, (222, 70, 60))
    s.ball(10, 85, 10, GOLD)
    return s


def clava() -> Sheet:
    s = Sheet(170, 6)
    spikes = [(x, y) for x in (380, 460, 540, 620) for y in (-1, 1)]
    for x, sign in spikes:
        s.shape([(x - 17, 85 + sign * 40), (x + 6, 85 + sign * 78), (x + 19, 85 + sign * 40)], STEEL, 5)
    s.shape([*curve([(30, 74), (200, 68), (360, 46), (560, 34), (672, 44), (694, 85)], False),
             *curve([(694, 85), (672, 126), (560, 136), (360, 124), (200, 102), (30, 96)], False)],
            (92, 74, 88), 26, 10)
    for x in (410, 490, 570, 650):
        s.shape([(x - 14, 98), (x, 66), (x + 14, 98)], STEEL, 7)
    s.bar(30, 170, 85, 14, (150, 34, 44), 8)
    s.ball(22, 85, 18, (92, 74, 88))
    return s


def taco() -> Sheet:
    s = Sheet(110, 6)
    s.shape([*curve([(30, 46), (180, 44), (360, 32), (560, 18), (668, 22), (692, 55)], False),
             *curve([(692, 55), (668, 88), (560, 92), (360, 78), (180, 66), (30, 64)], False)],
            (206, 148, 82), 17, 8, lines=[
                curve([(330, 58), (450, 54), (560, 60)], False), curve([(430, 70), (540, 74)], False)])
    s.shape([(420, 30), (446, 27), (446, 83), (420, 80)], (190, 44, 52), 14, 6)
    s.bar(30, 190, 55, 12, (44, 42, 56), 9)
    s.ball(22, 55, 17, (150, 92, 48))
    return s


def cano() -> Sheet:
    """A water pipe with its elbow still on."""
    s = Sheet(150, 6)
    iron = (134, 146, 166)
    s.bar(10, 598, 55, 15, iron, 0)
    s.shape([*curve([(576, 38), (636, 38), (676, 72), (678, 118)], False),
             *curve([(636, 118), (632, 92), (614, 73), (576, 72)], False)], iron, 9, 6)
    s.shape([(626, 106), (688, 106), (688, 136), (626, 136)], (110, 120, 142), 10, 5)
    s.shape([(552, 30), (584, 30), (584, 80), (552, 80)], (110, 120, 142), 14, 7)
    s.bar(10, 44, 55, 20, (110, 120, 142))
    s.shape(curve([(300, 42), (340, 41), (352, 52), (330, 60), (306, 56)]), (164, 92, 58), 4)
    s.shape(curve([(462, 52), (500, 50), (516, 60), (486, 68)]), (164, 92, 58), 4)
    return s


def chave() -> Sheet:
    """A pipe wrench: red handle, steel jaws."""
    s = Sheet(210, 6)
    red = (204, 48, 46)
    s.shape([(20, 88), (520, 78), (520, 126), (20, 116), (8, 102)], red, 13, 6,
            marks=[([(70, 98), (440, 94), (440, 108), (70, 106)], (134, 28, 40))])
    s.shape([(500, 70), (610, 62), (640, 96), (692, 104), (680, 142), (560, 150), (500, 130)],
            (128, 140, 162), 16, 8)
    s.shape([(556, 74), (560, 14), (690, 12), (694, 48), (612, 52), (608, 76)], STEEL, 12, 7)
    s.shape([(540, 60), (626, 56), (626, 82), (540, 86)], (92, 102, 126), 8, 4,
            lines=[[(x, 58), (x, 84)] for x in (558, 576, 594, 612)])
    return s


def pe_de_cabra() -> Sheet:
    s = Sheet(160, 6)
    s.shape(ribbon([(40, 100), (300, 98), (560, 96), (640, 80), (668, 40), (630, 18), (584, 34)],
                   [12, 12, 12, 12, 11, 10, 3]), (58, 96, 156), 9, 5)
    s.shape([(8, 104), (24, 90), (70, 86), (70, 114), (24, 114)], STEEL, 7, 4)
    s.shape(curve([(640, 12), (596, 20), (572, 44), (596, 40), (634, 32)]), STEEL, 6)
    return s


def garrafa() -> Sheet:
    """A bottle that broke: the neck is the handle."""
    s = Sheet(220, 9)
    s.shape([*curve([(40, 82), (220, 80), (320, 48), (400, 28), (520, 26)], False), (694, 40), (600, 74),
             (668, 104), (584, 126), (690, 168), (540, 194),
             *curve([(520, 194), (400, 192), (320, 172), (220, 140), (40, 138)], False)],
            (54, 142, 88), 26, 12,
            marks=[([(360, 62), (560, 56), (560, 74), (360, 82)], (178, 236, 194))])
    s.shape([(360, 98), (520, 96), (520, 164), (360, 160)], (238, 226, 188), 12, 0,
            lines=[[(384, 118), (496, 117)], [(384, 138), (470, 138)]])
    s.shape([(14, 72), (62, 72), (62, 148), (14, 148)], (40, 112, 72), 22, 10)
    return s


def cassetete() -> Sheet:
    """A police baton with its side handle."""
    s = Sheet(210, 9)
    black = (62, 62, 80)
    s.shape([(196, 116), (232, 116), (236, 170), (192, 170)], black, 10, 5)
    s.ball(214, 168, 17, black)
    s.shape([*curve([(30, 62), (300, 60), (640, 58), (688, 68), (696, 90)], False),
             *curve([(696, 90), (688, 112), (640, 122), (300, 120), (30, 118)], False)], black, 20, 9)
    s.bar(30, 176, 90, 30, (40, 38, 52), 6)
    s.shape([(238, 58), (258, 58), (258, 122), (238, 122)], STEEL, 16, 8)
    return s


def cutelo() -> Sheet:
    """A butcher's cleaver. The edge is at the bottom."""
    s = Sheet(290, 11)
    s.bar(20, 262, 84, 27, WOOD)
    for x in (80, 150, 220):
        s.ball(x, 84, 8, STEEL)
    blade = [(270, 40), (668, 30), (694, 60), (690, 268), (300, 262), (272, 224)]
    s.shape(blade, (150, 162, 188), 0, marks=[
        ([(690, 222), (690, 268), (300, 262), (276, 230)], (242, 247, 252))])
    s.ball(640, 76, 17, INK)
    return s


def oval(x: float, y: float, wide: float, high: float, turn: float) -> list[Point]:
    c, s = math.cos(turn), math.sin(turn)
    return [(x + wide * math.cos(k) * c - high * math.sin(k) * s,
             y + wide * math.cos(k) * s + high * math.sin(k) * c)
            for k in np.linspace(0, 2 * math.pi, 32, endpoint=False)]


def corrente() -> Sheet:
    """A chain that is swung: every other link is seen from the side."""
    s = Sheet(170, 7)
    line = np.array(curve([(46, 96), (170, 74), (330, 92), (500, 72), (652, 96)], False))
    spots = np.linspace(0, len(line) - 1, 15).astype(int)
    for i, t in enumerate(spots):
        x, y = line[t]
        a, b = line[max(t - 2, 0)], line[min(t + 2, len(line) - 1)]
        turn = math.atan2(b[1] - a[1], b[0] - a[0])
        wide, high = (31, 19) if i % 2 == 0 else (27, 7)

        hole = [(oval(x, y, wide - 12, high - 11, turn), INK)] if i % 2 == 0 else []
        s.shape(oval(x, y, wide, high, turn), (168, 178, 200), 7, 4, marks=hole)
    return s


def chicote() -> Sheet:
    """A whip with its end rolled up, for the lists. In the hand `links.whip` draws it."""
    s = Sheet(330, 7)
    s.shape(ribbon([(170, 190), (300, 232), (430, 214), (560, 130), (640, 180), (600, 270), (500, 250),
                    (520, 170), (590, 190)], [13, 12, 11, 10, 9, 8, 7, 5, 3]), (122, 72, 44), 6, 4)
    s.shape(ribbon([(20, 120), (100, 158), (180, 194)], [20, 18, 18]), (92, 54, 40), 10, 5)
    s.ball(24, 122, 24, GOLD)
    s.ball(180, 194, 22, GOLD)
    return s


def livro() -> Sheet:
    """A thick book of spells, seen from its cover."""
    s = Sheet(860, 14)
    s.shape([(96, 60), (640, 36), (664, 800), (120, 828)], (240, 228, 196), 20, 12,
            lines=[[(650, 60 + 24 * i), (664, 780)] for i in range(3)])
    s.shape([(40, 60), (70, 36), (570, 20), (600, 44), (612, 780), (588, 810), (80, 836), (54, 812)],
            (92, 62, 150), 34, 14)
    s.shape([(48, 60), (124, 48), (138, 826), (66, 822)], (66, 42, 112), 14, 6)
    for x, y in ((560, 74), (566, 756)):
        s.shape(oval(x, y, 46, 46, 0), GOLD, 10, 6)
    s.shape(oval(350, 420, 150, 170, 0), GOLD, 22, 12)
    s.shape([(350, 300), (440, 420), (350, 540), (260, 420)], (86, 196, 232), 20, 16)
    return s


def bandeja() -> Sheet:
    """A round silver tray, seen from below."""
    s = Sheet(720, 14)
    s.shape(oval(350, 360, 330, 330, 0), STEEL, 26, 16)
    s.shape(oval(350, 360, 262, 262, 0), (206, 212, 226), 0, 0)
    s.shape(oval(350, 360, 236, 236, 0), (176, 184, 204), 18, 0,
            marks=[([(210, 470), (460, 220), (500, 262), (252, 510)], (226, 232, 242))])
    return s


def seringa() -> Sheet:
    """A syringe as large as a sword, full of a green liquid."""
    s = Sheet(190, 6)
    s.bar(26, 190, 95, 11, STEEL)
    s.shape([(14, 52), (34, 52), (34, 138), (14, 138)], STEEL, 8, 4)
    s.shape([(172, 40), (194, 40), (194, 150), (172, 150)], (226, 232, 240), 8, 4)
    s.shape([(194, 58), (500, 58), (520, 80), (520, 110), (500, 132), (194, 132)], (222, 236, 244),
            12, 8)
    s.shape([(290, 68), (494, 68), (508, 84), (508, 106), (494, 122), (290, 122)], (92, 206, 120),
            12, 10)
    s.shape([(274, 62), (292, 62), (292, 128), (274, 128)], (60, 58, 72), 4)
    pen = ImageDraw.Draw(s.image)
    for i, x in enumerate(range(320, 490, 28)):
        pen.line([(x * SCALE, 60 * SCALE), (x * SCALE, (84 if i % 2 else 96) * SCALE)], fill=INK,
                 width=3 * SCALE)
    s.shape([(520, 82), (552, 88), (552, 102), (520, 108)], (226, 232, 240), 6, 3)
    s.shape([(552, 92), (690, 94), (692, 97), (552, 99)], STEEL, 2)
    return s


def cajado_caveira() -> Sheet:
    """A staff of dark wood with a skull at its end."""
    s = Sheet(190, 6)
    wood = (84, 66, 84)
    s.shape(ribbon([(10, 98), (150, 90), (300, 100), (450, 90), (590, 95)], [7, 8, 9, 9, 11]),
            wood, 6, 3)
    s.bar(226, 262, 95, 13, GOLD)
    bone = (232, 222, 196)
    s.shape(curve([(548, 95), (560, 60), (600, 44), (612, 58), (584, 74), (574, 95), (584, 116),
                   (612, 132), (600, 146), (560, 130)]), wood, 6, 4)
    s.shape(curve([(592, 95), (600, 58), (636, 34), (674, 44), (692, 80), (688, 118), (672, 130),
                   (640, 128), (602, 122)]), bone, 16, 7)
    s.shape(curve([(598, 124), (630, 122), (668, 128), (664, 144), (628, 150), (600, 142)]), bone, 8, 4)
    s.ball(664, 88, 12, (96, 226, 120))
    s.shape([(684, 98), (690, 112), (680, 112)], (52, 40, 58), 2)
    pen = ImageDraw.Draw(s.image)
    for x in (626, 640, 654):
        pen.line([(x * SCALE, 122 * SCALE), (x * SCALE, 138 * SCALE)], fill=(44, 34, 50),
                 width=3 * SCALE)
    return s


def bengala() -> Sheet:
    """A cane of dark wood, held near its golden crook."""
    s = Sheet(150, 6)
    s.shape(ribbon([(96, 96), (52, 100), (22, 78), (26, 42), (62, 32), (110, 44), (150, 48)],
                   [9, 11, 12, 12, 12, 11, 10]), GOLD, 8, 4)
    s.bar(140, 668, 48, 9, (92, 54, 40))
    s.bar(134, 164, 48, 13, GOLD)
    s.bar(656, 692, 48, 11, STEEL)
    return s


def maca() -> Sheet:
    """A mace with flanges of steel."""
    s = Sheet(230, 7)
    s.bar(14, 520, 115, 13, WOOD)
    s.bar(30, 170, 115, 16, LEATHER, 7)
    s.ball(28, 115, 19, GOLD)
    for sign, tone in ((1, (128, 140, 166)), (-1, STEEL)):
        s.shape([(490, 115 + sign * 20), (530, 115 + sign * 78), (572, 115 + sign * 96),
                 (636, 115 + sign * 84), (672, 115 + sign * 22)], tone, 14, 7)
    s.shape(curve([(486, 98), (590, 88), (684, 104), (690, 115), (684, 126), (590, 142), (486, 132)]),
            STEEL, 20, 8)
    s.bar(474, 506, 115, 25, GOLD)
    return s


def cetro() -> Sheet:
    """The golden sceptre of a king: a slim rod with a red gem between two leaves."""
    s = Sheet(220, 6)
    s.bar(40, 520, 110, 11, GOLD)
    s.ball(34, 110, 20, GOLD)
    for x in (70, 210, 500):
        s.shape([(x, 92), (x + 18, 92), (x + 18, 128), (x, 128)], GOLD, 8, 4)
    for turn in (-1, 1):
        s.shape(curve([(516, 110), (548, 110 + turn * 52), (610, 110 + turn * 66),
                       (668, 110 + turn * 34),
                       (624, 110 + turn * 42), (570, 110 + turn * 30)]), GOLD, 8, 5)
    s.ball(600, 110, 34, (204, 40, 58))
    s.shape(oval(590, 98, 12, 8, -0.5), (255, 190, 190), 0, 0)
    s.shape([(630, 96), (690, 110), (630, 124)], GOLD, 5, 3)
    return s


def alaude() -> Sheet:
    """A lute held by its neck, so its body is the far end."""
    s = Sheet(330, 8)
    s.shape([(28, 128), (64, 122), (64, 176), (16, 214)], (92, 54, 36), 12, 5)
    for x in (34, 54):
        s.ball(x, 114, 8, (238, 226, 188))
    body = curve([(330, 150), (410, 84), (520, 32), (630, 50), (690, 150), (630, 250), (520, 268),
                  (410, 216)])
    s.shape(body, (206, 138, 72), 34, 12)
    s.shape([(56, 128), (440, 126), (440, 174), (56, 172)], (110, 66, 40), 14, 6,
            lines=[[(x, 128), (x, 172)] for x in range(110, 400, 48)])
    s.ball(530, 150, 34, (70, 40, 36))
    s.shape([(620, 116), (640, 116), (640, 184), (620, 184)], (92, 54, 36), 8)
    pen = ImageDraw.Draw(s.image)
    for y in (138, 150, 162):
        pen.line([(60 * SCALE, y * SCALE), (630 * SCALE, y * SCALE)], fill=(246, 238, 214),
                 width=2 * SCALE)
    return s


def guitarra() -> Sheet:
    """An electric guitar, held by its neck like the lute."""
    s = Sheet(330, 8)
    s.shape(curve([(14, 122), (44, 96), (92, 118), (98, 168), (60, 188), (20, 176)]), (214, 164, 102),
            12, 5)
    for x in (32, 54, 76):
        s.ball(x, 100, 7, STEEL)
    body = curve([(420, 176), (356, 98), (388, 62), (470, 82), (540, 48), (640, 44), (690, 120),
                  (684, 210), (620, 272), (530, 252), (462, 252), (380, 282), (352, 240)])
    s.shape(body, (204, 44, 52), 34, 12)
    s.shape(curve([(446, 178), (452, 218), (520, 226), (590, 236), (606, 196), (560, 172)]),
            (240, 238, 232), 8, 0)
    s.shape([(84, 130), (470, 128), (470, 172), (84, 170)], (92, 58, 44), 10, 5,
            lines=[[(x, 130), (x, 170)] for x in range(120, 440, 40)])
    for x in (496, 546):
        s.shape([(x, 122), (x + 18, 122), (x + 18, 178), (x, 178)], (44, 42, 54), 6)
    s.shape([(600, 118), (620, 118), (620, 182), (600, 182)], STEEL, 6)
    for x, y in ((572, 214), (604, 222)):
        s.ball(x, y, 9, GOLD)
    pen = ImageDraw.Draw(s.image)
    for y in (139, 150, 161):
        pen.line([(60 * SCALE, y * SCALE), (608 * SCALE, y * SCALE)], fill=(244, 242, 236),
                 width=2 * SCALE)
    return s


def skate() -> Sheet:
    """A skateboard held by its tail, with the painted underside towards the viewer."""
    s = Sheet(210, 8)
    for x in (178, 520):  # the far wheels
        s.ball(x, 40, 21, (214, 206, 186))
    deck = [(14, 104), (24, 66), (70, 46), (140, 48), (560, 48), (630, 46), (676, 66), (688, 104),
            (676, 142), (630, 162), (560, 160), (140, 160), (70, 162), (24, 142)]
    s.shape(curve(deck), (204, 44, 52), 22, 9)
    s.shape([(262, 58), (318, 58), (278, 150), (222, 150)], (244, 240, 230), 0)
    s.shape([(344, 58), (366, 58), (326, 150), (304, 150)], (244, 240, 230), 0)
    for x in (178, 520):
        s.shape([(x - 22, 78), (x + 22, 78), (x + 22, 130), (x - 22, 130)], STEEL, 8, 4)
        s.bar(x - 9, x + 9, 104, 62, (150, 160, 178))
        s.ball(x, 170, 24, (240, 234, 214))
        s.ball(x, 170, 9, STEEL)
    return s


def besta() -> Sheet:
    """A crossbow, loaded. Its bow is seen from the side, so it is short."""
    s = Sheet(300, 7)
    s.shape([(10, 128), (150, 122), (240, 134), (620, 134), (620, 168), (300, 172), (236, 190),
             (140, 200), (22, 214)], (150, 92, 48), 18, 7)
    s.shape(curve([(262, 170), (300, 170), (292, 232), (262, 244), (248, 230)]), (74, 48, 52), 8)
    s.shape(ribbon([(560, 20), (606, 62), (622, 150), (606, 238), (560, 280)], [6, 11, 15, 11, 6]),
            (118, 130, 156), 8, 5)
    pen = ImageDraw.Draw(s.image)
    for y in (22, 278):
        pen.line([(560 * SCALE, y * SCALE), (330 * SCALE, 130 * SCALE)], fill=(246, 238, 214),
                 width=5 * SCALE)
    s.bar(326, 640, 124, 6, (176, 116, 58))
    s.shape([(636, 110), (694, 124), (636, 138)], STEEL, 6)
    s.shape([(318, 112), (344, 112), (344, 140), (318, 140)], (92, 102, 126), 8, 4)
    return s


def asa_dragao() -> Sheet:
    """The root is on the left. The fingers of the wing open towards the bottom."""
    s = Sheet(560, 6)
    tips = [(690, 150), (610, 330), (470, 470), (300, 530)]
    wrist = (330, 60)
    web = [(20, 330), *curve([(20, 330), (120, 150), wrist], False)]
    previous = wrist
    edge: list[Point] = []
    for a, b in itertools.pairwise(tips):
        middle = ((a[0] + b[0]) / 2 * 0.86 + wrist[0] * 0.14, (a[1] + b[1]) / 2 * 0.86 + wrist[1] * 0.14)
        edge += curve([a, middle, b], False)
    edge += curve([tips[-1], (170, 440), (20, 350)], False)
    s.shape([*web, tips[0], *edge], (196, 60, 62), 34, 0,
            lines=[curve([previous, ((t[0] + wrist[0]) / 2 + 20, (t[1] + wrist[1]) / 2 - 18), t], False)
                   for t in tips])
    for t in reversed(tips):
        bow = ((t[0] + wrist[0]) / 2 + 22, (t[1] + wrist[1]) / 2 - 20)
        s.shape(ribbon([wrist, bow, t], [11, 9, 2]), (112, 30, 46), 5, 3)
    s.shape(ribbon([(14, 338), (120, 170), wrist], [20, 17, 14]), (112, 30, 46), 10, 5)
    s.shape([(318, 62), (340, 4), (352, 66)], (240, 226, 190), 6)
    return s


def asa_anjo() -> Sheet:
    s = Sheet(640, 5)
    white, blue = (246, 248, 253), (206, 216, 238)
    for row, (count, long, tone) in enumerate(((9, 1.0, white), (8, 0.68, blue), (7, 0.42, white))):
        for i in range(count):
            t = i / (count - 1)
            x, y = 60 + 330 * t, 330 - 250 * math.sin(t * 1.75) * 0.95
            angle = math.radians(88 - 78 * t**1.25)
            reach = (190 + 160 * math.sin(t * 2.2 + 0.35)) * long
            way = np.array([math.cos(angle), math.sin(angle)])
            side = np.array([-way[1], way[0]])
            wide = 30 - 4 * row
            root = np.array([x, y])
            leaf = [root - side * wide * 0.5, root + way * reach * 0.6 - side * wide, root + way * reach,
                    root + way * reach * 0.62 + side * wide * 0.8, root + side * wide * 0.5]
            quill = [tuple(root + way * reach * 0.35), tuple(root + way * reach * 0.9)]
            s.shape(curve([tuple(q) for q in leaf]), tone, 9, 0, lines=[quill] if row == 0 else [])
    s.shape(ribbon([(24, 350), (110, 190), (230, 92), (400, 70)], [20, 30, 28, 12]), white, 14, 0)
    return s


def tail(colour: tuple[int, int, int], spine: Sequence[Point], widths: Sequence[float],
         height: int = 330) -> Sheet:
    s = Sheet(height, 6)
    s.shape(ribbon(spine, widths), colour, max(widths) * 0.5, max(widths) * 0.18)
    return s


SWEEP: list[Point] = [(20, 130), (170, 210), (330, 250), (500, 210), (620, 90)]


def cauda_dragao() -> Sheet:
    s = Sheet(330, 6)
    line = np.array(curve(SWEEP, False))
    for i in np.linspace(6, len(line) - 12, 9).astype(int):  # spikes under the body of the tail
        a, b = line[i], line[min(i + 5, len(line) - 1)]
        size = 40 * (1 - 0.6 * i / len(line))
        way = (b - a) / max(float(np.hypot(*(b - a))), 1e-6)
        out = np.array([-way[1], way[0]])
        s.shape([tuple(a + out * size * 0.6 - way * size * 0.5), tuple(a + out * size * 1.7 + way * 8),
                 tuple(a + out * size * 0.6 + way * size * 0.5)], (236, 196, 92), 6)
    s.shape(ribbon(SWEEP, [44, 38, 30, 20, 6]), (92, 148, 62), 20, 7)
    s.shape([(598, 112), (590, 40), (690, 18), (668, 108), (630, 132)], (236, 196, 92), 14)
    return s


def cauda_leao() -> Sheet:
    s = tail((222, 164, 76), SWEEP, [17, 14, 12, 11, 9])
    s.shape(curve([(606, 118), (584, 70), (612, 30), (690, 8), (672, 60), (660, 104), (632, 132)]),
            (122, 62, 34), 18, 0)
    return s


def cauda_raposa() -> Sheet:
    s = Sheet(400, 6)
    body = ribbon([(20, 130), (170, 230), (360, 262), (550, 200), (676, 40)], [16, 52, 84, 66, 4])
    tip = curve([(500, 130), (540, 172), (560, 226), (600, 214), (640, 260), (720, 160), (720, 0),
                 (600, 20)])
    s.shape(body, (232, 124, 44), 40, 0, marks=[(tip, (250, 246, 238))],
            lines=[curve([(150, 250), (230, 268), (300, 256)], False),
                   curve([(300, 300), (380, 300), (440, 270)], False)])
    return s


def cauda_escorpiao() -> Sheet:
    s = Sheet(460, 6)
    line = np.array(curve([(20, 330), (180, 390), (350, 370), (480, 270), (540, 130)], False))
    for i, t in enumerate(np.linspace(0, len(line) - 1, 12).astype(int)):
        s.ball(float(line[t][0]) + 24, float(line[t][1]), 48 - 2 * i, (134, 50, 74))
    s.shape(curve([(520, 120), (520, 60), (580, 24), (694, 60), (610, 66), (590, 110), (556, 142)]),
            (236, 176, 62), 16, 6)
    return s


def main(wanted: Sequence[str]) -> None:
    """Draw the named things, or all of those that have a drawing here."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    book = FOLDER / "gear.json"
    notes = json.loads(book.read_text("utf-8")) if book.is_file() else {}
    for name in wanted or [n for n in GEAR if n in globals()]:
        art = globals()[name]().image
        left, top, right, bottom = art.getchannel("A").getbbox()
        art = art.crop((left, top, right, bottom))
        size = (WIDTH, max(1, round(art.height * WIDTH / art.width)))
        art = art.resize(size, Image.Resampling.LANCZOS)
        solid = np.asarray(art)[..., 3] > 128
        x = int(np.clip(GEAR[name].hold * WIDTH, 10, WIDTH - 10))
        rows = np.nonzero(solid[:, x - 8: x + 8].any(1))[0]
        art.save(FOLDER / f"{name}.webp", quality=92, method=6)
        notes[name] = {"y": round(float(rows.min() + rows.max()) / 2 / art.height, 3)}
    book.write_text(json.dumps(notes, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
