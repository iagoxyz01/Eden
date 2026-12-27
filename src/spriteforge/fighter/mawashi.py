"""The mawashi of a sumo wrestler: bare thighs, a thick belt, the cloth between the legs and its cords.

It goes over the shorts of ``shorts``, whose cloth has the colour of the skin already. The folds of that
cloth give way to the plain light and shade of a thigh.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.fighter.armour import chest_frame
from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import grow, odd, shrink, waist_of
from spriteforge.fighter.physique import plain
from spriteforge.validation.defects import pieces

WORDS = r"sumo|sumotoris?|sumo wrestlers?|mawashis?|rikishis?"
_DRESSED = (r"calcas?|shorts?|bermudas?|calcao|saias?|vestidos?|quimonos?|kimonos?|ternos?|roupas?|"
            r"uniformes?|armaduras?|pants|trousers|robe|suit|armou?r")
COLOUR = "#2b3a78"
_LEGS = PARTS.index("legs") + 1
_SKIN, _CLOTH, _BELT = (MADE_OF.index(m) for m in ("skin", "cloth", "belt"))
_FINE = 3
_HIGH = 0.24  # the belt, as a share of the way from the hips to the neck


def asked(prompt: str) -> bool:
    text = plain(prompt)
    return bool(re.search(rf"\b(?:{WORDS})\b", text)) and not re.search(rf"\b(?:{_DRESSED})\b", text)


def wear(drawings: Mapping[str, Drawing], colour: str, skin: str) -> dict[str, Drawing]:
    dye, tone = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], np.float32) for c in (colour, skin))
    return {pose: _belted(_bare_thighs(d, tone), dye, tone) for pose, d in drawings.items()}


def _spots(drawing: Drawing) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[:drawing.image.shape[0], :drawing.image.shape[1]].astype(np.float32)
    return (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale


def _bare_thighs(drawing: Drawing, tone: np.ndarray) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    solid = drawing.image[..., 3] > 128
    legs = drawing.limbs == _LEGS
    cloth = legs & (drawing.stuff == _CLOTH)
    wide = odd(0.03 * drawing.scale)
    where = legs & solid & (cloth | (drawing.stuff == 0) & shrink(grow(cloth, wide), wide))
    if where.sum() < 200:
        return drawing
    x, y = _spots(drawing)
    at = drawing.joints

    def along(side: str, top: str = "hip", end: str = "knee") -> tuple[np.ndarray, np.ndarray]:
        a, b = at[f"{top}_{side}"][:2], at[f"{end}_{side}"][:2]
        way = b - a
        share = np.clip(((x - a[0]) * way[0] + (y - a[1]) * way[1]) / max(float(way @ way), 1e-6), 0, 1)
        return share, np.hypot(x - a[0] - share * way[0], y - a[1] - share * way[1])

    near = max("rl", key=lambda s: sum(
        float(at[f"{j}_{s}"][2]) if len(at[f"{j}_{s}"]) > 2 else 0.0 for j in ("knee", "ankle")))
    first, other = along(near), along("l" if near == "r" else "r")
    # Trousers are wide at the knee, where a leg is slim.
    loose = np.minimum(*(off / np.interp(share, (0.0, 0.2, 0.45, 1.0), (0.2, 0.125, 0.105, 0.058))
                         for share, off in (first, other))) > 1
    # The shin of somebody who kneels is cloth still.
    loose &= np.minimum(*(along(s, "knee", "ankle")[1] for s in "rl")) > 0.05
    image, stuff, limbs = drawing.image.copy(), drawing.stuff.copy(), drawing.limbs.copy()
    gone = loose & legs & (cloth | (drawing.stuff == 0) & grow(where & loose, odd(0.02 * drawing.scale)))
    if _scraps(solid & ~gone) > _scraps(solid):  # it would cut off a foot
        gone &= False
    fringe = (image[..., 3] > 0) & ~solid & (drawing.stuff == 0) & grow(gone, 9)
    gone |= fringe
    image[gone], stuff[gone], limbs[gone] = 0, 0, 0
    where &= ~gone
    solid &= ~gone
    cloth &= ~gone
    if not cloth.any():
        return drawing
    # The step from the thigh to the shin is rounded off.
    leg = (limbs == _LEGS) & solid
    round_ = _blur(leg * 255.0, 0.014 * drawing.scale) > 127
    knees = np.minimum(*(np.hypot(x - at[f"knee_{s}"][0], y - at[f"knee_{s}"][1]) for s in "rl")) < 0.1
    corner, notch = knees & leg & ~round_, knees & round_ & ~solid
    image[corner], stuff[corner], limbs[corner] = 0, 0, 0
    image[notch, 3], limbs[notch] = 255, _LEGS
    solid = solid & ~corner | notch
    where = where & ~corner | notch
    mine = first[1] < np.maximum(other[1], np.interp(first[0], (0.4, 1.0), (0.085, 0.055)))
    light = drawing.image[..., :3].astype(np.float32).max(-1)
    soft = _blur(np.where(cloth, light, 0), 0.02 * drawing.scale) / np.maximum(
        _blur(cloth * 255.0, 0.02 * drawing.scale) / 255, 0.02)
    lit = float(np.quantile(soft[cloth], 0.7))
    shade = np.where(soft < 0.8 * lit, 0.8, 1.0) * np.where(mine, 1.0, 0.8)
    line = odd(0.006 * drawing.scale)
    between = where & grow(mine & where, line) & grow(~mine & where, line)
    rim = where & ~shrink(solid, odd(0.009 * drawing.scale))
    shade = np.where(between | rim, 0.22, shade)
    image[where, :3] = np.clip(tone * shade[..., None], 0, 255)[where].astype(np.uint8)
    stuff[where & ~rim] = _CLOTH
    return replace(drawing, image=image, stuff=stuff, limbs=limbs)


def _scraps(solid: np.ndarray) -> int:
    return int((pieces(solid)[1] > 400).sum())


def _belted(drawing: Drawing, dye: np.ndarray, skin: np.ndarray) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    up, side, long = chest_frame(drawing)
    solid = drawing.image[..., 3] > 128
    at = drawing.joints
    ahead = 1.0 if at["nose"][0] >= at["neck"][0] else -1.0
    side = side * ahead
    arms = np.isin(drawing.limbs, [i + 1 for i, p in enumerate(PARTS) if "arm" in p])
    old = drawing.stuff == _BELT
    found = waist_of(up, side, old & (np.abs(up) < 0.5) & (np.abs(side) < 0.25))
    line = 0.12 if found is None else found[0] + 0.03
    share = (up - line) / _HIGH + 1
    body = solid & ~arms & (np.abs(side) < 0.3) & (share > 0) & (share < 1)
    if body.sum() < 200:
        return drawing
    # Straight ends from its lower to its upper edge, whatever the jacket did there.
    upper, lower = body & (share > 0.6), body & (share < 0.4)
    if min(upper.sum(), lower.sum()) < 60:
        upper = lower = body
    ends = []  # a lifted foot beside the belt does not count
    for q in (0.004, 0.996):
        high = float(np.quantile(side[upper], q))
        below = float(np.clip(np.quantile(side[lower], q), high - 0.03, high + 0.03))
        ends.append(np.interp(share, (0.2, 0.8), (below, high)))
    rear, edge = ends
    band = ~arms & (share > 0) & (share < 1) & (side > rear) & (side < edge)
    scraps = body & ~band & (drawing.limbs != _LEGS)
    h, w = solid.shape
    hips = (at["hip_r"][:2] + at["hip_l"][:2]) / 2
    spine = (at["neck"][:2] - hips) / long
    front = np.array([spine[1], -spine[0]]) * ahead
    foot = band & (share < 0.15)
    if not foot.any():
        return drawing
    reach, low = float(side[foot].max()), float(np.median(up[foot])) * long
    down = np.array([0.0, -1.0]) - 0.6 * spine  # cords hang, whichever way the body leans
    down = down / max(float(np.hypot(*down)), 1e-6)

    def spot(off: float, fall: float) -> tuple[float, float]:
        point = hips + front * off + spine * low + down * fall
        return ((drawing.ground[0] + float(point[0]) * drawing.scale) * _FINE,
                (drawing.ground[1] - float(point[1]) * drawing.scale) * _FINE)

    layer = Image.new("RGBA", (w * _FINE, h * _FINE))
    pen = ImageDraw.Draw(layer)

    def ink(light: float) -> tuple[int, int, int, int]:
        r, g, b = (int(v) for v in np.clip(dye * light, 0, 255))
        return r, g, b, 255

    # The cloth that comes up from between the legs.
    flap = [spot(reach * 0.08, -0.015), spot(reach * 0.98, -0.015), spot(reach * 0.72, 0.055),
            spot(reach * 0.42, 0.12), spot(reach * 0.2, 0.095)]
    pen.polygon(flap, fill=ink(0.85))
    pen.line([*flap, flap[0]], fill=ink(0.25), width=round(0.006 * drawing.scale * _FINE), joint="curve")
    for k in range(5):
        root = reach * (0.14 + 0.19 * k)
        ends = [spot(root, -0.01), spot(root + 0.003 * (k - 2), 0.075 - 0.004 * abs(k - 2))]
        for wide, light in ((0.0165, 0.25), (0.0085, 1.2)):
            pen.line(ends, fill=ink(light), width=round(wide * drawing.scale * _FINE))
    drawn = np.asarray(layer.resize((w, h), Image.Resampling.BOX)).astype(np.float32)
    over = drawn[..., 3:] / 255 * (~arms)[..., None]
    image = drawing.image.astype(np.float32)
    image[scraps] = 0
    higher = old & (share >= 1) & ~arms  # the old sash
    image[higher & ((side > edge + 0.012) | (side < rear - 0.012))] = 0
    image[higher, :3] = skin
    shown = image[..., 3] > 128
    image[higher & shown & ~shrink(shown, odd(0.007 * drawing.scale)), :3] = skin * 0.22
    image[..., :3] = image[..., :3] * (1 - over) + drawn[..., :3] * over
    image[..., 3:] = np.maximum(image[..., 3:], over * 255)
    shade = np.where(side < 0.75 * rear + 0.25 * edge, 0.8, 1.0)
    for fold in (0.36, 0.68):  # it goes round more than once
        shade = np.where(np.abs(share - fold) < 0.022, 0.5, shade)
    shade = np.where(share < 0.12, 0.8, shade)
    shade = np.where(grow(~band, odd(0.007 * drawing.scale)), 0.24, shade)
    image[band, :3] = np.clip(dye * shade[..., None], 0, 255)[band]
    image[band, 3] = 255
    stuff, limbs = drawing.stuff.copy(), drawing.limbs.copy()
    scraps |= image[..., 3] == 0
    stuff[scraps], limbs[scraps] = 0, 0
    stuff[higher & ~scraps] = _CLOTH
    hung = (over[..., 0] > 0.5) & ~band
    stuff[band | hung] = _BELT
    limbs[hung] = _LEGS
    limbs[band & (limbs == 0)] = _LEGS
    return replace(drawing, image=image.round().clip(0, 255).astype(np.uint8), stuff=stuff, limbs=limbs)


def _blur(values: np.ndarray, radius: float) -> np.ndarray:
    picture = Image.fromarray(values.clip(0, 255).astype(np.uint8))
    return np.asarray(picture.filter(ImageFilter.GaussianBlur(radius))).astype(np.float32)
