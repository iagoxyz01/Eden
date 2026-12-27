"""The moving parts of a level seen from the side: lifts, springs, surprise boxes and checkpoints."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from spriteforge.packing.atlas import SpriteFrame
from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import Rgba

LIFT = 3  # cells from one end of a lift to the other
RISE = 3  # cells that a lift goes up
PACE = 52  # pixels per second, on average
INK = "#2a1e30"
Draw = Callable[..., Any]

_MARK = (".####.", "##..##", "....##", "...##.", "..##..", "......", "..##..")


def lifts(rows: list[str], tile: int) -> list[dict[str, Any]]:
    """Where every lift goes: the middle of its top at both ends, and the seconds from one to the other.

    "m" goes from side to side of the hole it is in, "v" up and down.
    """
    out = []
    for x in range(len(rows[0])):
        for y, row in enumerate(rows):
            if row[x] not in "mv":
                continue
            a = b = x * tile + tile / 2
            top = end = (y + 1) * tile
            if row[x] == "m":
                floor = rows[min(y + 1, len(rows) - 1)]
                left = floor.rfind("#", 0, x) + 1
                right = floor.find("#", x)
                right = right if right > 0 else len(floor)
                room = (LIFT / 2 + 0.25) * tile  # a small step is left at the border
                a, b = left * tile + room, right * tile - room
            else:
                end = top - RISE * tile
            far = math.hypot(b - a, end - top)
            out.append({"x": round(a), "y": top, "to_x": round(b), "to_y": end,
                        "seconds": round(far / PACE, 2)})
    return out


def _paint(image: Rgba, x0: int, y0: int, x1: int, y1: int, colour: str) -> None:
    image[y0:y1, x0:x1] = (*parse_hex(colour), 255)


def _single(name: str, image: Rgba, foot: float) -> SpriteFrame:
    return SpriteFrame(name, image, (image.shape[1] / 2, foot), animation=name)


def lift(tile: int, steel: bool) -> list[SpriteFrame]:
    """A platform held by nothing. Its foot point is the middle of the top, where one stands."""
    wide, high = LIFT * tile, 14
    light, main, dark = ("#b9c4d6", "#7d8aa3", "#525c78") if steel else ("#e0a45c", "#b8743a", "#7c4a2c")
    image = np.zeros((high, wide, 4), dtype=np.uint8)
    _paint(image, 1, 0, wide - 1, high, INK)
    _paint(image, 0, 1, wide, high - 1, INK)
    _paint(image, 2, 1, wide - 2, high - 1, main)
    _paint(image, 2, 1, wide - 2, 4, light)
    _paint(image, 2, high - 4, wide - 2, high - 1, dark)
    for x in range(tile // 2 + 4, wide - 8, tile // 2):  # the joints between the planks
        _paint(image, x, 2, x + 1, high - 1, dark)
    for x in (1, wide - 9):  # iron at both ends
        _paint(image, x, 1, x + 8, high - 1, "#59617a")
        _paint(image, x, 1, x + 8, 3, "#a9b4cc")
        _paint(image, x + 3, 6, x + 5, 8, "#dfe6f2")
    return [_single("idle", image, 0)]


def box(tile: int) -> list[SpriteFrame]:
    """A box with a surprise, and how it looks once it is empty."""
    out = []
    for name, light, main, dark, mark in (("idle", "#ffe28a", "#f0a930", "#b86a22", "#fff6d8"),
                                          ("open", "#a98a78", "#85695f", "#5e4a4a", "")):
        image = np.zeros((tile, tile, 4), dtype=np.uint8)
        _paint(image, 1, 0, tile - 1, tile, INK)
        _paint(image, 0, 1, tile, tile - 1, INK)
        _paint(image, 1, 1, tile - 1, tile - 1, dark)
        _paint(image, 1, 1, tile - 3, tile - 3, light)
        _paint(image, 3, 3, tile - 3, tile - 3, main)
        for x in (5, tile - 7):
            for y in (5, tile - 7):
                _paint(image, x, y, x + 2, y + 2, dark)
        size = 2
        left, top = (tile - len(_MARK[0]) * size) // 2, (tile - len(_MARK) * size) // 2
        for shift, colour in ((2, dark), (0, mark)):
            for y, row in enumerate(_MARK):
                for x, sign in enumerate(row):
                    if sign == "#" and mark:
                        at = (left + x * size + shift // 2, top + y * size + shift)
                        _paint(image, at[0], at[1], at[0] + size, at[1] + size, colour)
        out.append(_single(name, image, tile))
    return out


def bubble(size: int) -> list[SpriteFrame]:
    """What a shield puts around its owner. The light on it goes round. Its point is its middle."""
    middle = (size - 1) / 2
    y, x = np.mgrid[0:size, 0:size] - middle
    far, angle = np.hypot(x, y), np.arctan2(y, x)
    out = []
    for i in range(6):
        image = np.zeros((size, size, 4), dtype=np.uint8)
        image[far < middle - 1] = (*parse_hex("#6fc8ff"), 46)
        rim = (far >= middle - 2.2) & (far < middle)
        image[rim] = (*parse_hex("#4a9cf0"), 210)
        turn = (angle - i * np.pi / 3 + np.pi) % (2 * np.pi)
        glint = (turn < 1.0) | ((turn > np.pi) & (turn < np.pi + 0.5))
        image[rim & glint] = (*parse_hex("#eaf8ff"), 255)
        out.append(SpriteFrame(f"idle_{i}", image, (middle, middle), animation="idle", index=i,
                               duration_ms=90))
    return out


def spring(draw: Draw) -> list[SpriteFrame]:
    """At rest, and pushed down before it throws whoever landed on it."""
    rest = draw("object", "mola", 32, 26).frames[0]
    out = [SpriteFrame("idle", rest.image, rest.pivot, animation="idle")]
    foot = round(rest.pivot[1])
    for i, (tall, ms) in enumerate(((0.55, 60), (0.8, 40), (1.0, 60), (0.85, 60))):
        image = np.zeros_like(rest.image)
        for y in range(foot + 1):  # every row of the new drawing comes from one of the old
            old = foot - round(y / tall)
            if old >= 0:
                image[foot - y] = rest.image[old]
        out.append(SpriteFrame(f"push_{i}", image, rest.pivot, animation="push", index=i, duration_ms=ms,
                               loop=False))
    return out


def checkpoint(draw: Draw) -> list[SpriteFrame]:
    """A grey flag that gets its colour from who passes."""
    out = []
    for name, colour in (("idle", "cinza"), ("on", "azul")):
        for f in draw("object", f"bandeira {colour} tremulando", 40, 56).frames:
            out.append(SpriteFrame(f"{name}_{f.index}", f.image, f.pivot, animation=name, index=f.index,
                                   duration_ms=f.duration_ms))
    return out
