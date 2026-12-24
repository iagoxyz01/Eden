"""Plate armour over the painted body: a breastplate, shoulders, forearms and shins.

The body under it stays the painted one. The cloth of the chest and of the shins turns to metal, with
the light of a hard surface, and the shoulder plates and knee caps are shapes tied to the joints.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import waist_of
from spriteforge.fighter.physique import plain

_WORDS = r"armaduras?|armou?r(?:ed)?|cavaleir[oa]s?|knights?|paladin[oa]?s?|gladiador\w*"
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_CLOTH, _WRAPS, _SKIN = (MADE_OF.index(n) for n in ("cloth", "wraps", "skin"))
_NEAR, _FAR, _LEGS = (PARTS.index(n) + 1 for n in ("arm_near", "arm_far", "legs"))
_WIDE = {"feminino": 0.05, "gigante": 0.084, "pesado": 0.085}  # half a shoulder plate, in body heights
_FINE = 3


def asked(prompt: str) -> bool:
    text = plain(prompt)
    return bool(re.search(rf"\b(?:{_WORDS})\b", text)) and not re.search(rf"{_NO}(?:{_WORDS})\b", text)


def wear(drawings: Mapping[str, Drawing], colour: str, body: str = "") -> dict[str, Drawing]:
    """Every pose in plates of one colour."""
    base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    return {pose: _plated(d, base, _WIDE.get(body, 0.066)) for pose, d in drawings.items()}


def _plated(drawing: Drawing, base: np.ndarray, wide: float) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    stuff, limbs, at = drawing.stuff, drawing.limbs, drawing.joints
    image = drawing.image.copy()
    h, w = stuff.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    up, side, long = chest_frame(drawing)
    thighs = _thighs(at, x, y)
    chest = chest_of(drawing, reach=0.04)
    if chest.sum() > 200:
        _metal(image, chest, base, drawing.scale, _edges(up, side, long))
        round_ = (side - np.median(side[chest])) * (1 if at["nose"][0] >= at["neck"][0] else -1)
        ends = np.quantile(side[chest], (0.05, 0.95))
        dark = chest & (round_ < -0.35 * (ends[1] - ends[0]))
        image[dark, :3] = (image[dark, :3] * 0.8).astype(np.uint8)  # the chest turns away at the back
    near = "r" if at["shoulder_r"][2] > at["shoulder_l"][2] else "l"
    for leg in "rl":
        knee, ankle = at[f"knee_{leg}"][:2], at[f"ankle_{leg}"][:2]
        shin = ankle - knee
        size = max(float(np.hypot(*shin)), 0.04)
        along = ((x - knee[0]) * shin[0] + (y - knee[1]) * shin[1]) / size ** 2
        own = _from(knee, ankle, x, y)
        mine = (stuff == _CLOTH) & (limbs == _LEGS) & (along > 0.12) & (along < 1.7) & (own < 0.12) & (
            own < thighs + 0.01)
        if mine.sum() > 150:
            _metal(image, mine, base * (1 if leg == near else 0.8), drawing.scale,
                   [(along - 0.12) * size, (along - 0.55) * size])
    wraps = stuff == _WRAPS
    if wraps.sum() > 60:
        _metal(image, wraps, base, drawing.scale, [])
    margin = round(0.1 * drawing.scale)
    pad = ((margin, margin), (margin, margin))
    image, limbs, stuff = (np.pad(image, (*pad, (0, 0))), np.pad(limbs, pad), np.pad(stuff, pad))
    out = replace(drawing, image=image, limbs=limbs, stuff=stuff, relief=seam_light,
                  ground=(drawing.ground[0] + margin, drawing.ground[1] + margin))
    for which in ("l" if near == "r" else "r", near):
        _shoulder(out, which, which == near, base, wide)
    rows, cols = (np.nonzero((out.image[..., 3] > 0).any(axis))[0] for axis in (1, 0))
    top, left, low, right = int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1
    assert out.limbs is not None and out.stuff is not None
    return replace(out, image=out.image[top:low, left:right], limbs=out.limbs[top:low, left:right],
                   stuff=out.stuff[top:low, left:right],
                   ground=(out.ground[0] - left, out.ground[1] - top))


def _metal(
    image: np.ndarray, where: np.ndarray, base: np.ndarray, scale: float, seams: list[np.ndarray],
) -> None:
    """Cloth into metal: broad planes of light, a sharp shine, and the edges of the plates."""
    light = image[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    weight = np.maximum(_blur(where * 1.0, 7), 0.02)
    smooth = _blur(np.where(where, light, 0), 7) / weight
    level = smooth / max(float(np.quantile(smooth[where], 0.85)), 1.0)
    tone = np.select([level > 1.04, level > 0.84, level > 0.6], [1.12, 1.0, 0.78], 0.56)
    ink = light < 0.34 * smooth  # the strong lines of the drawing stay
    line = np.zeros(where.shape, bool)
    for seam in seams:
        tone, line = _lit(tone, line, seam, scale)
    tone = np.where(ink | line, 0.2, tone)
    made = np.clip(tone[..., None] * base, 0, 255)
    image[where, :3] = made[where].astype(np.uint8)


def _lit(
    tone: np.ndarray, line: np.ndarray, seam: np.ndarray, scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The edge of a plate: a dark gap with a bright lip under it."""
    tone = np.where((seam < 0) & (seam > -4.5 / scale), 1.18, tone)
    tone = np.where((seam >= 0) & (seam < 9 / scale), tone * 0.72, tone)
    return tone, line | (seam >= 0) & (seam < 2.2 / scale)


def _edges(up: np.ndarray, side: np.ndarray, long: float) -> list[np.ndarray]:
    """How far each pixel is above the three edges of a breastplate, in body heights."""
    return [(up - share + 1.6 * side ** 2) * long for share in (0.62, 0.46, 0.31)]


def chest_frame(drawing: Drawing) -> tuple[np.ndarray, np.ndarray, float]:
    """For each pixel its share of the way from the hips to the neck, and its distance from that line."""
    at = drawing.joints
    y, x = np.mgrid[:drawing.image.shape[0], :drawing.image.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    hips = (at["hip_r"][:2] + at["hip_l"][:2]) / 2
    back = at["neck"][:2] - hips
    long = max(float(np.hypot(*back)), 1e-6)
    spine = back / long
    up = ((x - hips[0]) * spine[0] + (y - hips[1]) * spine[1]) / long
    return up, (x - hips[0]) * spine[1] - (y - hips[1]) * spine[0], long


def _thighs(at: Mapping[str, np.ndarray], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.asarray(np.minimum(
        *(_from(at[f"hip_{s}"][:2], at[f"knee_{s}"][:2], x, y) for s in "rl")))


def waist_line(drawing: Drawing) -> np.ndarray | float:
    """The share of the way to the neck where the sash ends."""
    up, side, _ = chest_frame(drawing)
    found = waist_of(up, side, (drawing.stuff == MADE_OF.index("belt")) & (np.abs(up) < 0.5))
    return 0.12 if found is None else found[0] - 0.03


def chest_of(drawing: Drawing, reach: float) -> np.ndarray:
    """The jacket above the sash."""
    assert drawing.stuff is not None and drawing.limbs is not None
    at = drawing.joints
    up, side, _ = chest_frame(drawing)
    y, x = np.mgrid[:up.shape[0], :up.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    hips = (at["hip_r"][:2] + at["hip_l"][:2]) / 2
    back = at["neck"][:2] - hips
    belt = (drawing.stuff == MADE_OF.index("belt")) & (np.abs(up) < 0.5)
    found = waist_of(up, side, belt)
    waist, wide = (0.12, 0.0) if found is None else (found[0] - 0.03, max(found[1] - 0.2, 0) / 2)
    jacket = (drawing.stuff == _CLOTH) & (drawing.limbs != _LEGS) & (up > waist)
    if drawing.belly:
        return np.asarray(jacket)
    return np.asarray(jacket & (
        _from(hips + back * 0.2, at["neck"][:2], x, y) < _thighs(at, x, y) + reach + wide))


def seam_light(drawing: Drawing) -> np.ndarray:
    """How the edges of the breastplate change a plain surface, for the chest behind an arm."""
    up, side, long = chest_frame(drawing)
    tone, line = np.ones(up.shape), np.zeros(up.shape, bool)
    for seam in _edges(up, side, long):
        tone, line = _lit(tone, line, seam, drawing.scale)
    out: np.ndarray = np.where(line, 0.2, tone)
    return out


def _shoulder(drawing: Drawing, side: str, near: bool, base: np.ndarray, wide: float) -> None:
    """Three plates over a shoulder, the lower ones under the upper."""
    at = drawing.joints
    shoulder, elbow = at[f"shoulder_{side}"][:2], at[f"elbow_{side}"][:2]
    arm = elbow - shoulder
    size = float(np.hypot(*arm))
    down = arm / size if size > 0.03 else np.array([0.0, -1.0])
    out = np.array([down[1], -down[0]])
    limbs, stuff, image = drawing.limbs, drawing.stuff, drawing.image
    assert limbs is not None and stuff is not None
    limb = _NEAR if near else _FAR
    h, w = limbs.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    along = (x - shoulder[0]) * down[0] + (y - shoulder[1]) * down[1]
    apart = (x - shoulder[0]) * out[0] + (y - shoulder[1]) * out[1]
    ring = (limbs == limb) & (along > 0.01) & (along < 0.05) & (image[..., 3] > 128)
    if ring.sum() < 25:
        return  # out of sight
    middle, half = float(np.median(apart[ring])), wide
    centre = shoulder + out * middle
    picture = Image.new("RGBA", (w * _FINE, h * _FINE))
    pen = ImageDraw.Draw(picture)
    dim = 1.0 if near else 0.7
    turn = np.linspace(0, np.pi, 24)

    def spots(points: np.ndarray) -> list[tuple[float, float]]:
        world = centre + points[:, :1] * down + points[:, 1:] * out
        return [(float((drawing.ground[0] + p[0] * drawing.scale) * _FINE),
                 float((drawing.ground[1] - p[1] * drawing.scale) * _FINE)) for p in world]

    def ink(light: float) -> tuple[int, int, int, int]:
        red, green, blue = (int(v) for v in np.clip(base * light * dim, 0, 255))
        return red, green, blue, 255

    stroke = max(3, round(0.0045 * drawing.scale * _FINE))
    for start, spread, light in ((half * 0.95, 0.86, 0.74), (half * 0.55, 0.96, 0.88), (0.0, 1.06, 1.0)):
        r = half * spread
        dome = np.stack([start + r * (0.62 - 1.22 * np.sin(turn) ** 0.8), r * np.cos(turn)], 1)
        rim = np.stack([start + r * (0.62 + 0.34 * np.sin(turn[::-1])), r * np.cos(turn[::-1])], 1)
        plate = np.concatenate([dome, rim])
        pen.polygon(spots(plate), fill=ink(light))
        lower = np.stack([start + r * (0.24 + 0.2 * np.sin(turn)), r * np.cos(turn)], 1)
        shade = np.concatenate([rim, lower])
        pen.polygon(spots(shade), fill=ink(light * 0.74))
        if start == 0.0:
            glint = np.array([[-0.34, 0.1], [-0.3, 0.42], [-0.08, 0.6], [-0.12, 0.42], [-0.2, 0.12]]) * r
            pen.polygon(spots(glint), fill=ink(1.32))
        pen.line([*spots(plate), *spots(plate[:2])], fill=ink(0.18), width=stroke, joint="curve")
    art = np.asarray(picture.resize((w, h), Image.Resampling.BOX)).astype(np.float32)
    cover = art[..., 3] / 255
    head = limbs == PARTS.index("head") + 1
    other = limbs == (_FAR if near else _NEAR)
    if near:
        fore = (limbs == limb) & (_from(elbow, at[f"wrist_{side}"][:2], x, y) < 0.045) & (along < half)
        cover = np.where(head | fore & (np.abs(apart - middle) > half * 1.1), 0, cover)
    else:  # it is behind the chest
        cover = np.where((limbs == limb) & (stuff != _CLOTH) | (image[..., 3] < 128), cover, 0)
    cover = np.where(other & near & (stuff == _SKIN) & (cover < 1), 0, cover)[..., None]
    solid = image[..., 3:].astype(np.float32) / 255
    whole = cover + solid * (1 - cover)
    mixed = (art[..., :3] * cover + image[..., :3] * solid * (1 - cover)) / np.maximum(whole, 1e-6)
    new = cover[..., 0] > 0
    image[new, :3] = mixed[new].clip(0, 255).astype(np.uint8)
    image[new, 3] = (whole[new, 0] * 255).astype(np.uint8)
    solid_new = cover[..., 0] > 0.5
    limbs[solid_new], stuff[solid_new] = limb, 0


def _from(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    way = b - a
    share = np.clip(((x - a[0]) * way[0] + (y - a[1]) * way[1]) / max(float(way @ way), 1e-6), 0, 1)
    out: np.ndarray = np.hypot(x - a[0] - share * way[0], y - a[1] - share * way[1])
    return out


def _blur(values: np.ndarray, radius: float) -> np.ndarray:
    top = max(float(values.max()), 1e-6)
    picture = Image.fromarray((values / top * 255).astype(np.uint8))
    return np.asarray(picture.filter(ImageFilter.GaussianBlur(radius))).astype(np.float32) / 255 * top
