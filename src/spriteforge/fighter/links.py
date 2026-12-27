"""A chain as a weapon: a row of links that hangs, trails behind the hand or flies out stretched.

A painted chain is stiff like a stick. This one follows the moment: folded double from the fist while
nothing happens, left behind when the arm draws back, and straight when it hits.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

from spriteforge.storage.images import Rgba

Spot = tuple[float, float]
TONES: Rgba = np.array([[[24, 24, 34, 255], [122, 128, 156, 255], [214, 220, 236, 255]]], np.uint8)
HANGS, TRAILS, FLIES = 0.0, 0.5, 1.0  # how far it is stretched
_FINE = 3  # drawn this many times larger, for smooth edges
_LINK = 0.040  # from one link to the next, in body heights


def path(hand: Spot, angle: float, long: float, taut: float, floor: float) -> np.ndarray:
    """The line of the links in pixels, from the hand to the last one. It never sinks into the floor."""
    t = np.linspace(0, 1, 60)
    if taut <= HANGS:  # both halves hang from the fist, and the end a little outside
        side = 1.0 if math.cos(math.radians(angle)) >= 0 else -1.0
        deep = long * 0.52
        x = side * long * (0.20 * np.sin(math.pi * t) ** 0.8 * np.sign(t - 0.5) * 0.5 + 0.10 * t)
        line = np.stack([x, deep * np.sin(math.pi * np.clip(t * 1.12, 0, 1)) ** 0.75], 1)
    else:
        fall = (-90 - angle + 180) % 360 - 180  # the shorter way down
        share = 0.10 * t**1.5 if taut >= FLIES else np.clip(t * 1.5, 0, 1) * 0.92
        way = np.radians(angle + fall * share)
        step = np.stack([np.cos(way), -np.sin(way)], 1) * long / (len(t) - 1)
        line = np.cumsum(step, 0) - step[0]
    x, y = line[:, 0] + hand[0], line[:, 1] + hand[1]
    return np.stack([x, np.minimum(y, max(floor, hand[1]))], 1)


def draw(size: tuple[int, int], line: np.ndarray, scale: float, tones: Rgba = TONES) -> Image.Image:
    """The links along a ``line``, by turns seen from the front and from the side."""
    dark, steel, light = ((int(r), int(g), int(b), 255) for r, g, b in tones[0, :, :3])
    walked = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    count = max(int(walked[-1] / (_LINK * scale)), 2)
    even = np.linspace(0, walked[-1], count + 1)
    at = np.stack([np.interp(even, walked, line[:, i]) for i in (0, 1)], 1)
    sheet = Image.new("RGBA", (size[0] * _FINE, size[1] * _FINE))
    pen = ImageDraw.Draw(sheet)
    rim = max(0.0055 * scale, 1.2)
    half = _LINK * scale * 0.5
    for i in (*range(1, count, 2), *range(0, count, 2)):  # those on edge pass through the rings
        middle, way = (at[i] + at[i + 1]) / 2, at[i + 1] - at[i]
        way = way / max(float(np.hypot(*way)), 1e-6)

        def oval(along: float, across: float, up: float = 0.0, middle: np.ndarray = middle,
                 way: np.ndarray = way) -> Sequence[Spot]:
            a = np.linspace(0, 2 * math.pi, 28, endpoint=False)
            spots = (middle + np.outer(np.cos(a) * along, way)
                     + np.outer(np.sin(a) * across, (-way[1], way[0])) - (0, up)) * _FINE
            return [(float(x), float(y)) for x, y in spots]

        ring = i % 2 == 0
        long, wide = half * 1.42, half * (0.88 if ring else 0.34)
        pen.polygon(oval(long + rim, wide + rim), fill=dark)
        pen.polygon(oval(long, wide), fill=steel)
        pen.polygon(oval(long * 0.86, wide * 0.62, wide * 0.26), fill=light)
        if ring:
            pen.polygon(oval(long * 0.74, wide * 0.52), fill=steel)
            pen.polygon(oval(long * 0.56, wide * 0.36), fill=dark)
            pen.polygon(oval(long * 0.40, wide * 0.10), fill=(0, 0, 0, 0))
    return sheet.reduce(_FINE)
