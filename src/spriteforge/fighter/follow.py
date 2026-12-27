"""Hair and the ends of a sash come after the body: they stay behind when it starts, and swing past it
when it stops.

A damped spring hangs from the head and another from the hips. The drawing is bent only where it has
the colour of the hair or the sash, and more the further away from the root.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from spriteforge.fighter.masks import grow, shrink
from spriteforge.render.raster import Vec

Line = tuple[tuple[float, float], tuple[float, float]]
_LESS = 4  # the field is smooth, so it is made at a quarter of the size
_SLICE = 1 / 240  # seconds of a step of the spring


@dataclass(frozen=True)
class Strand:
    """Something that hangs from the body. Lengths are in body heights."""

    root: str  # joint that it hangs from
    colour: tuple[int, int, int]
    beats: float  # swings per second
    damping: float  # below 1 it swings past
    most: float  # how far the end may be from where it was drawn
    still: float  # up to this distance from the root nothing moves
    long: float  # from here on it moves the whole way


def hair(colour: tuple[int, int, int]) -> Strand:
    return Strand("nose", colour, 3.2, 0.35, 0.045, 0.07, 0.24)


def sash(colour: tuple[int, int, int]) -> Strand:
    return Strand("hips", colour, 2.6, 0.32, 0.05, 0.07, 0.24)


def lags(path: Sequence[Vec], ms: Sequence[int], strand: Strand, loop: bool) -> list[Vec]:
    """How far the end lies from its place in every drawing of a clip, while the root follows a path."""
    if not path:
        return []
    pace = 2 * math.pi * strand.beats
    spot, speed = np.array(path[0], float), np.zeros(2)
    out: list[Vec] = []
    for _ in range(4 if loop else 1):  # a loop swings until its end fits its start
        out = []
        for goal, time in zip(path, ms, strict=True):
            count = max(1, round(time / 1000 / _SLICE))
            middle = spot
            for i in range(count):
                pull = pace * pace * (goal - spot) - 2 * strand.damping * pace * speed
                speed = speed + pull * _SLICE
                spot = spot + speed * _SLICE
                if i == count // 2:
                    middle = spot
            away = middle - goal
            far = float(np.hypot(*away))
            # soft limit: a long way becomes ``most`` and a short one hardly changes
            out.append(away * (strand.most * math.tanh(far / strand.most) / far) if far > 1e-6
                       else np.zeros(2))
    return out


def bend(
    image: Image.Image, root: tuple[float, float], unit: float, away: Vec, strand: Strand,
    stiff: Sequence[Line] = (),
) -> None:
    """Move the strand in a premultiplied picture, in place. ``unit`` is a body height in pixels.

    ``stiff`` are weapons, which may have the same colour as the strand and never bend.
    """
    shift = np.asarray(away) * unit
    if float(np.hypot(*shift)) < 0.8:
        return
    reach = (strand.long + 0.3) * unit
    # The coarse grid hangs on the root, not on the canvas, whose size depends on the other moves.
    # Outside the canvas the crop is empty.
    x0, y0 = (math.floor(v - reach) for v in root)
    side = math.ceil(2 * reach / _LESS) * _LESS
    x1, y1 = x0 + side, y0 + side
    part = image.crop((x0, y0, x1, y1))
    small = np.asarray(part.reduce(_LESS), np.float32)
    field = _field(small, ((root[0] - x0) / _LESS, (root[1] - y0) / _LESS), unit / _LESS, strand)
    if field is None:
        return
    for (ax, ay), (bx, by) in stiff:
        gy, gx = np.mgrid[: field.shape[0], : field.shape[1]] * _LESS
        gx, gy = gx + x0 - ax, gy + y0 - ay
        dx, dy = bx - ax, by - ay
        along = np.clip((gx * dx + gy * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
        off = np.hypot(gx - along * dx, gy - along * dy) / unit
        # Never further than the weapon is away, or its light would be smeared beside it.
        soft = max(0.03, float(np.hypot(*shift)) / unit)
        field = np.asarray(field * np.clip((off - 0.02) / soft, 0, 1), np.float32)
    if field.max() < 0.02:
        return
    h, w = part.height, part.width
    full = np.asarray(Image.fromarray(field).resize((w, h), Image.Resampling.BILINEAR))
    rows, cols = np.nonzero(full.max(1) > 0.004)[0], np.nonzero(full.max(0) > 0.004)[0]
    top, low, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    y, x = np.mgrid[top:low, left:right].astype(np.float32)
    move = full[top:low, left:right]
    art = np.asarray(part, np.float32)
    done = _sample(art, x - shift[0] * move, y - shift[1] * move)
    image.paste(Image.fromarray((done + 0.5).astype(np.uint8)), (x0 + int(left), y0 + int(top)))


def _field(
    small: np.ndarray, root: tuple[float, float], unit: float, strand: Strand,
) -> np.ndarray | None:
    """How much of the way every pixel goes, 0 to 1."""
    alpha = small[..., 3]
    rgb = small[..., :3] * (255 / np.maximum(alpha, 1))[..., None]
    base = np.array(strand.colour, np.float32)
    light = np.maximum(rgb @ np.array([0.299, 0.587, 0.114], np.float32), 1)
    own = max(float(base @ np.array([0.299, 0.587, 0.114])), 1.0)
    # the same hue at any light: shades of the base colour lie on the line from it to black
    off = np.abs(rgb - base * np.minimum(light / own, 1.15)[..., None]).max(-1)
    like = (alpha > 128) & (off < 26) & (light < own * 1.25 + 25) & (light > own * 0.3 - 8)
    side = max(1, round(0.006 * unit)) * 2 + 1
    like = grow(shrink(like, side), side)  # not the lines of ink
    y, x = np.mgrid[: small.shape[0], : small.shape[1]].astype(np.float32)
    far = np.hypot(x - root[0], y - root[1]) / unit
    like &= far < strand.long + 0.22
    held_on = like & (far < 0.8 * strand.long)
    while True:  # a crystal as pale as white hair is not hair: a strand begins near its root
        more = grow(held_on, 5) & like
        if more.sum() == held_on.sum():
            break
        held_on = more
    like = held_on
    if like.sum() < 12:
        return None
    ramp = np.clip((far - strand.still) / (strand.long - strand.still), 0, 1)
    wide = max(1, round(0.02 * unit))
    held = Image.fromarray(grow(like, 2 * wide + 1).astype(np.uint8) * 255)
    soft = np.asarray(held.filter(ImageFilter.GaussianBlur(wide)), np.float32) / 255
    out = np.asarray(soft * ramp * ramp * (3 - 2 * ramp), np.float32)
    edge = max(2, wide)
    out[:edge] = out[-edge:] = 0
    out[:, :edge] = out[:, -edge:] = 0
    return out if out.max() > 0.02 else None


def _sample(art: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = art.shape[:2]
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    ix, iy = x.astype(np.intp), y.astype(np.intp)
    tx, ty = (x - ix)[..., None], (y - iy)[..., None]
    flat = art.reshape(-1, 4)
    at = iy * w + ix
    return np.asarray((flat[at] * (1 - tx) + flat[at + 1] * tx) * (1 - ty)
                      + (flat[at + w] * (1 - tx) + flat[at + w + 1] * tx) * ty)
