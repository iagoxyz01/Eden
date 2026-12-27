"""The two loose ends of a sash, drawn the same in every pose.

The painter gave each pose its own ends: long ones, short ones or none, so they came and went while the
fighter moved. The ready bodies have only the band and the knot. The ends hang here from the knot, with
the same length and width everywhere, and stream behind a body that rushes forward. ``follow`` makes
them swing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import waist_of
from spriteforge.parallel import spread
from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import Rgba

_LONG, _WIDE = 0.17, 0.021  # in body heights
_FINE = 3  # drawn this many times larger, for smooth edges
# How far the ends stream back, in radians from hanging straight down.
_STREAMS = {"dash": 1.15, "lunge": 0.8, "run": 0.85, "strong_2": 0.35, "jab": 0.25, "backdash": -0.6,
            "jump_up": 0.25, "jump_down": 1.6, "air_kick": 0.9, "air_punch": 0.8, "dragon": 0.3,
            "spin_1": 0.7, "spin_2": 0.9, "spin_3": 0.9, "spin_4": 0.7, "grap_shoot": 0.9, "walk": 0.12}
_TURNED = {"spin_3", "spin_4"}  # these face the other way


@dataclass(frozen=True)
class _Knot:
    spot: tuple[float, float]  # in pixels of the drawing
    back: float  # -1 where the back is on the left


def wear(drawings: Mapping[str, Drawing], colour: str) -> dict[str, Drawing]:
    """Every pose with the loose ends of its sash in this ``colour``."""
    return dict(zip(drawings, spread(
        lambda pose: _tied(drawings[pose], pose, colour), drawings), strict=True))


def _knot(drawing: Drawing, pose: str) -> _Knot:
    """In front of the belly, on the band where it shows."""
    assert drawing.stuff is not None
    at, scale = drawing.joints, drawing.scale
    hips = (at["hip_r"] + at["hip_l"])[:2] / 2
    spine = at["neck"][:2] - hips
    spine = spine / max(float(np.hypot(*spine)), 1e-6)
    y, x = np.mgrid[: drawing.stuff.shape[0], : drawing.stuff.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / scale, (drawing.ground[1] - y) / scale
    up = (x - hips[0]) * spine[0] + (y - hips[1]) * spine[1]
    ahead = (x - hips[0]) * spine[1] - (y - hips[1]) * spine[0]
    if pose in _TURNED:
        ahead = -ahead
    sash = drawing.stuff == MADE_OF.index("belt")
    belt = sash & (np.abs(up) < 0.16) & (np.abs(ahead) < 0.22)
    if belt.sum() <= 40:  # who leans back in a kick has it higher
        belt = sash & (np.abs(up) < 0.3) & (np.abs(ahead) < 0.3)
    high, front = 0.045, 0.04
    found = waist_of(up, ahead, belt)
    if found is not None and found[1] > 0.05:
        line, wide = found
        front = float(np.quantile(ahead[belt], 0.97)) - 0.22 * wide
        row = np.abs(ahead - front) < 0.01
        high = float(np.median(line[row])) - 0.018 if row.any() else high
    elif belt.sum() > 40:
        high, front = float(np.median(up[belt])), float(np.median(ahead[belt]))
    turn = -1 if pose in _TURNED else 1
    side = np.array([spine[1], -spine[0]]) * turn
    point = hips + spine * high + side * front
    return _Knot((drawing.ground[0] + float(point[0]) * scale,
                  drawing.ground[1] - float(point[1]) * scale), -turn)


def _end(
    knot: _Knot, lean: float, long: float, wide: float, wave: float, floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The left and the right edge of one end, from the knot to its tip."""
    t = np.linspace(0, 1, 14)
    angle = lean * np.clip(t * 2.2, 0.35, 1) + wave * np.sin(t * 5.2)
    way = np.stack([np.sin(angle) * knot.back, np.cos(angle)], 1)
    path = np.array(knot.spot) + np.cumsum(way, 0) * long / len(t)
    over = np.maximum(path[:, 1] - floor, 0)  # it lies down on the floor
    path[:, 1] -= over
    path[:, 0] += over * knot.back * 0.8
    step = np.gradient(path, axis=0)
    step /= np.maximum(np.hypot(*step.T), 1e-6)[:, None]
    half = (wide * (0.62 + 0.5 * t) / 2)[:, None] * np.stack([-step[:, 1], step[:, 0]], 1)
    left, right = path + half, path - half
    left[-1] += step[-1] * wide * 0.55  # cut at a slant
    return left, right


def _picture(knot: _Knot, pose: str, scale: float, floor: float, tone: np.ndarray) -> tuple[
        Rgba, tuple[int, int]]:
    """Both ends and the knot on a clear picture, and where its corner goes."""
    lean = _STREAMS.get(pose, _STREAMS.get(pose.rstrip("0123456789"), 0.0))
    long, wide = _LONG * scale, _WIDE * scale
    reach = int(long * 1.3 + wide * 3)
    corner = (int(knot.spot[0]) - reach, int(knot.spot[1]) - reach)
    sheet = Image.new("RGBA", (2 * reach * _FINE,) * 2)
    pen = ImageDraw.Draw(sheet)

    def put(points: np.ndarray) -> list[tuple[float, float]]:
        return [(float(px - corner[0]) * _FINE, float(py - corner[1]) * _FINE) for px, py in points]

    def shade(share: float) -> tuple[int, int, int, int]:
        red, green, blue = (int(v) for v in np.clip(tone * share, 0, 255))
        return red, green, blue, 255

    line = max(0.0045 * scale, 1.2) * _FINE
    for leans, length, wave, light in ((lean + 0.24, 0.80, -0.22, 0.74), (lean - 0.06, 1.0, 0.20, 1.0)):
        left, right = _end(knot, leans, long * length, wide, wave, floor)
        rim = put(np.concatenate([left, right[::-1]]))
        pen.line([*rim, rim[0]], fill=shade(0.16), width=round(2 * line), joint="curve")
        pen.polygon(rim, fill=shade(light))
        fold = left * 0.38 + right * 0.62  # one side turns away from the light
        pen.polygon(put(np.concatenate([fold, right[::-1]])), fill=shade(light * 0.80))
        pen.line(put(fold[1:-3]), fill=shade(light * 0.55), width=max(1, round(line * 0.5)))
    x, y = put(np.array([knot.spot]))[0]
    r = wide * 0.62 * _FINE
    pen.rounded_rectangle([x - r - line, y - r * 0.95 - line, x + r + line, y + r * 0.95 + line],
                          r * 0.6, fill=shade(0.16))
    pen.rounded_rectangle([x - r, y - r * 0.95, x + r, y + r * 0.95], r * 0.5, fill=shade(1.0))
    pen.line([(x - r * 0.5, y + r * 0.5), (x + r * 0.7, y + r * 0.35)], fill=shade(0.6),
             width=max(1, round(line * 0.6)))
    return np.asarray(sheet.reduce(_FINE)), corner


def _tied(drawing: Drawing, pose: str, colour: str) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    band = int((drawing.stuff == MADE_OF.index("belt")).sum())
    if band < 4e-4 * drawing.scale**2 and drawing.joints["hip_r"][1] < 0.33:
        return drawing  # who squats behind a knee hides the whole sash, so nothing would hold the ends
    knot = _knot(drawing, pose)
    tone = np.array(parse_hex(colour), np.float32)
    ends, corner = _picture(knot, pose, drawing.scale, drawing.ground[1] - 2, tone)
    h, w = drawing.stuff.shape
    layer = Image.new("RGBA", (w, h))
    layer.paste(Image.fromarray(ends), corner)
    laid = np.asarray(layer)
    arms = np.isin(drawing.limbs, [PARTS.index(p) + 1 for p in ("arm_near", "arm_far")])
    arms &= drawing.image[..., 3] > 0

    def over(image: Rgba, clear: np.ndarray | None = None) -> Rgba:
        top = laid if clear is None else np.where(clear[..., None], 0, laid).astype(np.uint8)
        return np.array(Image.alpha_composite(Image.fromarray(image), Image.fromarray(top)))

    before, lay = drawing.front or (drawing.image, _same)
    return replace(drawing, image=over(drawing.image, arms), front=(
        before, lambda image, whole: over(lay(image, whole))))


def _same(image: Rgba, whole: np.ndarray) -> Rgba:
    return image


