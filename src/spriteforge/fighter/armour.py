"""Plate armour over the painted body: a breastplate, shoulders, forearms and shins.

The body under it stays the painted one. The cloth of the chest and of the shins turns to metal, with
the light of a hard surface, and the shoulder plates and knee caps are shapes tied to the joints.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from functools import partial

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.finish import LIGHT
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import grow, odd, shrink, waist_of
from spriteforge.fighter.physique import plain
from spriteforge.storage.images import Rgba
from spriteforge.validation.defects import pieces

_WORDS = r"armaduras?|armou?r(?:ed)?|cavaleir[oa]s?|knights?|paladin[oa]?s?|gladiador\w*"
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_CLOTH, _WRAPS, _SKIN = (MADE_OF.index(n) for n in ("cloth", "wraps", "skin"))
_NEAR, _FAR, _LEGS = (PARTS.index(n) + 1 for n in ("arm_near", "arm_far", "legs"))
_WIDE = {"feminino": 0.05, "gigante": 0.084, "pesado": 0.085}  # half a shoulder plate, in body heights
_FINE = 3
# The light on a tube of polished metal, from its dark side to the side of the light.
_ROUND = ((-1, -0.6, -0.55, 0.0, 0.05, 0.3, 0.36, 0.56, 0.62, 0.88, 0.94, 1),
          (0.5, 0.56, 0.74, 0.82, 1.0, 1.02, 1.62, 1.62, 1.02, 0.94, 0.7, 0.66))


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
    free = limbs != PARTS.index("head") + 1
    thighs = _thighs(at, x, y)
    chest, relief = chest_of(drawing, reach=0.04), None
    if chest.sum() > 200:
        back = at["neck"][:2] - (at["hip_r"][:2] + at["hip_l"][:2]) / 2
        sunny = _sunny(-back)
        _metal(image, chest, base, drawing.scale, _edges(up, side, long), side, sunny, free)
        low, high = np.quantile(side[chest], (0.03, 0.97))
        relief = partial(_breastplate, base=base, low=float(low), high=float(high), sunny=sunny)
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
                   [(along - 0.12) * size, (along - 0.55) * size],
                   _beside(knee, shin / size, x, y), _sunny(shin), free)
    wraps = stuff == _WRAPS
    for arm, limb in (("r", _NEAR if near == "r" else _FAR), ("l", _NEAR if near == "l" else _FAR)):
        mine = wraps & (limbs == limb)
        if mine.sum() < 60:
            continue
        elbow, wrist = at[f"elbow_{arm}"][:2], at[f"wrist_{arm}"][:2]
        fore = wrist - elbow
        size = max(float(np.hypot(*fore)), 0.04)
        along = ((x - elbow[0]) * fore[0] + (y - elbow[1]) * fore[1]) / size
        first, last = (float(v) for v in np.quantile(along[mine], (0.05, 0.95)))
        _metal(image, mine, base * (1 if arm == near else 0.8), drawing.scale,
               [along - first - 0.012, along - last + 0.022] if last - first > 0.06 else [],
               _beside(elbow, fore / size, x, y), _sunny(fore), free)
    margin = round(0.1 * drawing.scale)
    pad = ((margin, margin), (margin, margin))
    image, limbs, stuff = (np.pad(image, (*pad, (0, 0))), np.pad(limbs, pad), np.pad(stuff, pad))
    out = replace(drawing, image=image, limbs=limbs, stuff=stuff, relief=relief,
                  ground=(drawing.ground[0] + margin, drawing.ground[1] + margin))
    for which in ("l" if near == "r" else "r", near):
        _shoulder(out, which, which == near, base, wide)
    rows, cols = (np.nonzero((out.image[..., 3] > 0).any(axis))[0] for axis in (1, 0))
    top, left, low, right = int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1
    assert out.limbs is not None and out.stuff is not None
    return replace(out, image=out.image[top:low, left:right], limbs=out.limbs[top:low, left:right],
                   stuff=out.stuff[top:low, left:right],
                   ground=(out.ground[0] - left, out.ground[1] - top))


def _beside(root: np.ndarray, way: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How far every pixel is to the side of a limb."""
    return np.asarray((x - root[0]) * way[1] - (y - root[1]) * way[0])


def _sunny(way: np.ndarray) -> int:
    """The side of a limb, as the sign of ``_beside``, that looks to the light above and behind."""
    return 1 if way[1] * LIGHT[0] + way[0] * LIGHT[1] >= 0 else -1


def _whole(where: np.ndarray, opaque: np.ndarray, scale: float) -> np.ndarray:
    """The plate without its frayed edge and without drops of colour beside it."""
    even = (_blur(where * 1.0, 0.006 * scale) > 0.5) & opaque
    marks, sizes = pieces(even)
    return np.isin(marks, 1 + np.nonzero(sizes > 0.12 * sizes.max(initial=0))[0])


def _blend_in(image: Rgba, drops: np.ndarray, metal: np.ndarray, scale: float) -> None:
    """What fell beside a plate becomes part of the clothes around it."""
    around = (image[..., 3] > 128) & ~grow(metal, 3)
    near = _blur(around * 1.0, 0.012 * scale)
    drops = drops & (image[..., 3] > 0) & (near > 0.02)
    for c in range(3):
        tint = _blur(np.where(around, image[..., c], 0).astype(np.float32), 0.012 * scale)
        image[drops, c] = np.minimum(tint[drops] / near[drops], 255)


def _metal(
    image: np.ndarray, where: np.ndarray, base: np.ndarray, scale: float, seams: list[np.ndarray],
    across: np.ndarray, sunny: int, free: np.ndarray,
) -> None:
    """Cloth into metal: a round surface with a sharp shine, and the edges of the plates.

    ``free`` is where a plate may even out its edge, which is not on a face.
    """
    light = image[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    weight = np.maximum(_blur(where * 1.0, 7), 0.02)
    smooth = _blur(np.where(where, light, 0), 7) / weight
    level = smooth / max(float(np.quantile(smooth[where], 0.85)), 1.0)
    ink = where & (light < 0.34 * smooth)  # the strong lines of the drawing stay
    plate = _whole(where, free & (image[..., 3] > 128), scale)
    if not plate.any():
        return
    low, high = np.quantile(across[plate], (0.03, 0.97))
    tone = _tube(across, float(low), float(high), sunny) * np.interp(level, (0.55, 0.9), (0.8, 1.0))
    line = plate & ~shrink(plate, odd(0.006 * scale))
    for seam in seams:
        tone, line = _lit(tone, line, seam, scale)
    made = _dyed(np.where(ink | line, 0.2, tone), base)
    _blend_in(image, where & ~plate, where, scale)
    image[plate, :3] = made[plate].astype(np.uint8)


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


def _breastplate(drawing: Drawing, base: np.ndarray, low: float, high: float, sunny: int) -> Rgba:
    """The plate as it goes on behind an arm. It is clear below the waist."""
    up, side, long = chest_frame(drawing)
    tone, line = _tube(side, low, high, sunny), np.zeros(up.shape, bool)
    for seam in _edges(up, side, long):
        tone, line = _lit(tone, line, seam, drawing.scale)
    shown = up > waist_line(drawing)
    return np.dstack((_dyed(np.where(line, 0.2, tone), base), shown * 255)).astype(np.uint8)


def _tube(across: np.ndarray, low: float, high: float, sunny: int) -> np.ndarray:
    turn = sunny * (2 * (across - low) / max(high - low, 1e-6) - 1)
    return np.asarray(np.interp(turn, *_ROUND))


def _dyed(tone: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Above 1 the metal turns white instead of a brighter hue."""
    tone = tone[..., None]
    made = base * np.minimum(tone, 1) + (255 - base) * np.maximum(tone - 1, 0)
    return np.asarray(made.clip(0, 255))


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
