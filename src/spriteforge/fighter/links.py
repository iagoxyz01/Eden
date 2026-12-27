"""A chain or a whip as a weapon: it hangs, trails behind the hand or flies out stretched.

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
LEATHER: Rgba = np.array([[[30, 20, 26, 255], [122, 72, 44, 255], [186, 122, 74, 255]]], np.uint8)
HANGS, TRAILS, FLIES = 0.0, 0.5, 1.0  # how far it is stretched
_FINE = 3  # drawn this many times larger, for smooth edges
_GRIP = 0.17  # share of a whip that is its handle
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


def lash(hand: Spot, angle: float, long: float, taut: float, floor: float) -> np.ndarray:
    """The line of a whip: rolled up under the fist, or like that of a chain, but with a wave in it."""
    if taut <= HANGS:
        side = 1.0 if math.cos(math.radians(angle)) >= 0 else -1.0
        t = np.linspace(0, 1, 100)[:, None]
        grip = np.array([side * 0.07, -0.13]) * (1 - np.linspace(0, 1, 20)[:, None])
        round_ = np.pi * (4.6 * t - 0.5)
        r = 0.125 - 0.030 * t
        coil = np.hstack([side * r * 0.86 * np.cos(round_), 0.125 + r * np.sin(round_)])
        line = np.concatenate([grip, coil]) * long + hand
    else:
        line = path(hand, angle, long, taut, math.inf)
        t = np.linspace(0, 1, len(line))
        way = np.gradient(line, axis=0)
        way /= np.maximum(np.hypot(*way.T), 1e-6)[:, None]
        wave = 0.045 * long * np.sin(2.2 * math.pi * t) * t
        line = line + np.stack([-way[:, 1], way[:, 0]], 1) * wave[:, None]
    low = max(floor, hand[1])
    line[:, 1] = np.minimum(line[:, 1], low)
    soft = np.pad(line, ((4, 4), (0, 0)), "edge")  # it bends on the floor, and does not break
    kept = np.stack([np.convolve(soft[:, i], np.full(9, 1 / 9), "valid") for i in (0, 1)], 1)
    kept[0] = line[0]
    return kept


def whip(size: tuple[int, int], line: np.ndarray, scale: float, tones: Rgba = LEATHER) -> Image.Image:
    """Braided leather along a ``line``, thick at the handle and thin at the end."""
    dark, brown, light = ((int(r), int(g), int(b), 255) for r, g, b in tones[0, :, :3])
    sheet = Image.new("RGBA", (size[0] * _FINE, size[1] * _FINE))
    pen = ImageDraw.Draw(sheet)
    walked = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    even = np.linspace(0, walked[-1], 240)
    at = np.stack([np.interp(even, walked, line[:, i]) for i in (0, 1)], 1) * _FINE
    share = np.linspace(0, 1, len(at))
    grip = min(_GRIP, 0.15 * scale / max(float(walked[-1]), 1e-6))  # rolled up, the line is longer
    thick = np.where(share < grip, 0.0165, 0.0115 - 0.0085 * share) * scale * _FINE
    rim = max(0.0055 * scale, 1.2) * _FINE
    for grown, tone in ((rim, dark), (0.0, brown)):
        for (x, y), r in zip(at, thick + grown, strict=True):
            pen.ellipse((x - r, y - r, x + r, y + r), fill=tone)
    for i in range(4, len(at) - 30, 7):  # the braid
        (x, y), r = at[i], thick[i] * 0.45
        pen.ellipse((x - r, y - r * 1.5, x + r, y + r * 0.5), fill=light)
    for i in (1, round(grip * len(at))):  # a knob and a ring close the handle
        (x, y), r = at[i], thick[1] * 1.25
        pen.ellipse((x - r - rim, y - r - rim, x + r + rim, y + r + rim), fill=dark)
        pen.ellipse((x - r, y - r, x + r, y + r), fill=(232, 178, 72, 255))
    return sheet.reduce(_FINE)
