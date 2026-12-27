"""A bare chest: the jacket of a painted fighter becomes skin with the muscles drawn on it.

The muscles are lines and planes in the frame of the trunk (up from the hips, ahead from the spine), so
they stay in the same place of the body in every pose.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from functools import partial

import numpy as np
from PIL import Image, ImageFilter

from spriteforge.fighter.armour import chest_frame, chest_of
from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import grow, shrink
from spriteforge.fighter.physique import plain
from spriteforge.validation.defects import pieces

_WORDS = (r"sem camisa|peito nu|peitoral nu|torso nu|descamisad[oa]|shirtless|topless|"
          r"bare.?chest(?:ed)?|sumo|barbaros?|barbarian")
_SKIN, _CLOTH, _WRAPS = (MADE_OF.index(m) for m in ("skin", "cloth", "wraps"))
BODIES = ("atletico", "gigante", "pesado", "baixinho", "crianca", "alto")


# They fight like this, unless they dress.
_RING = (r"boxeador|lutador de boxe|boxers?|pugilistas?|kickboxers?|muay ?thai|luchador|"
         r"lutador (?:mexicano|mascarado)|capoeiristas?|capoeira|gladiador(?:es)?")
_TOP = (r"camis\w*|regata|roupa|jaqueta|quimono|kimono|colete|uniforme|shirt|top|traje|casaco|"
        r"armaduras?|armou?r")


def asked(prompt: str) -> bool:
    text = plain(prompt)
    return bool(re.search(rf"\b(?:{_WORDS})\b", text) or (
        re.search(rf"\b(?:{_RING})\b", text) and not re.search(rf"\b(?:{_TOP})\b", text)))


def bare(drawings: Mapping[str, Drawing], body: str = "") -> dict[str, Drawing]:
    """Every pose without the jacket."""
    return {pose: _undressed(d, body, pose) for pose, d in drawings.items()}


def _undressed(drawing: Drawing, body: str, pose: str) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    where = chest_of(drawing, reach=0.02)
    where |= (drawing.stuff == _CLOTH) & (drawing.limbs == PARTS.index("head") + 1)  # the collar
    arms = (drawing.stuff == _SKIN) & (drawing.image[..., 3] > 200) & (drawing.limbs != 4)
    if where.sum() < 200 or arms.sum() < 200:
        return drawing
    near = _grow_into(where, drawing)
    image = drawing.image.copy()
    light = image[..., :3].astype(np.float32).max(-1)
    lit = float(np.quantile(light[arms], 0.7))
    tone = np.median(image[arms & (light > 0.9 * lit)][:, :3], 0).astype(np.float32)
    _, side, _ = chest_frame(drawing)
    front, rear = (float(v) for v in np.quantile(side[where], (0.97, 0.03)))
    if drawing.joints["nose"][0] < drawing.joints["neck"][0]:
        front, rear = rear, front
    relief = partial(_muscles, body=body, front=front, rear=rear, behind=pose in ("spin_2", "spin_3"))
    shade = relief(drawing)
    fold = _blur(np.where(where, light, 0), 6) / np.maximum(_blur(where * 1.0, 6), 0.02)
    dark = fold < 0.72 * float(np.quantile(fold[where], 0.8))
    shade = np.where(dark, np.minimum(shade, 0.78), shade)
    warm = np.where((shade < 0.95)[..., None], np.array([1.0, 0.93, 0.9]), 1.0)
    made = np.clip(tone * shade[..., None] * warm, 0, 255)
    edge = near & (drawing.image[..., 3] > 0) & _rim(drawing.image[..., 3] > 128)
    image[near, :3] = made[near].astype(np.uint8)
    image[edge, :3] = (tone * 0.2).astype(np.uint8)
    stuff, limbs = drawing.stuff.copy(), drawing.limbs.copy()
    stuff[near] = _CLOTH  # still told apart from the arms, which move on their own
    up = chest_frame(drawing)[0]  # a collar that stood up from the neck is no part of a back
    plain_light = image[..., :3].min(-1) > 0.8 * image[..., :3].max(-1)
    lining = (drawing.stuff == 0) & (image[..., 3] > 0) & plain_light & (light > 110) & (
        up > 0.45) & (up < 1.0) & grow(near, 41)
    lining = grow(lining, 5) & (drawing.stuff == 0) & (light > 60) & (up < 1.0)
    marks, sizes = pieces(drawing.stuff == _WRAPS)  # a corner of the collar passed for a bandage
    small = np.flatnonzero(sizes < 0.3 * max(sizes, default=0)) + 1
    lining |= (up > 0.45) & (up < 1.0) & grow(near, 15) & np.isin(marks, small)
    image[lining, :3] = (tone * 0.9).astype(np.uint8)
    flap = near & (up > 0.72) & ~grow(shrink(drawing.image[..., 3] > 128, 27), 31)
    image[flap], stuff[flap], limbs[flap] = 0, 0, 0
    return replace(drawing, image=image, stuff=stuff, limbs=limbs, relief=relief)


def _muscles(drawing: Drawing, body: str, front: float, rear: float, behind: bool) -> np.ndarray:
    up, side, _ = chest_frame(drawing)
    width = front - rear if abs(front - rear) > 1e-3 else 1e-3
    neck, hip = drawing.joints["neck"], drawing.joints["hip_r"]
    leans = abs(neck[0] - hip[0]) > 0.25 * abs(neck[1] - hip[1])  # an arm then lies along the side
    return _shade(up, (side - rear) / width, body, behind, not leans)


def _shade(up: np.ndarray, across: np.ndarray, body: str, behind: bool, ribs: bool = True) -> np.ndarray:
    """1 in the light, less in the shade, 0.3 on an ink line."""
    out = np.ones(up.shape, np.float32)
    soft = body == "pesado"

    def line(off: np.ndarray, wide: float, within: np.ndarray) -> None:
        nonlocal out
        out = np.where((np.abs(off) < wide) & within, 0.36, out)

    out = np.where(across < 0.2 + 0.05 * np.sin(up * 9), 0.8, out)
    if behind:
        line(across - 0.55 - 0.03 * np.sin(up * 5), 0.012, (up > 0.2) & (up < 0.95))
        blade = up - 0.72 + 0.9 * (across - 0.32) ** 2
        line(blade, 0.008, (across > 0.18) & (across < 0.46))
        return out
    middle = 0.7 - 0.06 * np.sin(up * 3)  # the line between the two halves, seen from three quarters
    chest = 0.6 - 0.5 * np.abs(across - 0.45) ** 2 - 0.16 * np.maximum(across - middle, 0)
    under = up - chest
    if soft:
        belly = up - 0.36 + 0.55 * (across - 0.62) ** 2
        line(under, 0.008, (across > 0.26) & (across < 0.66))
        out = np.where((under < 0) & (under > -0.05) & (across > 0.24) & (across < 0.7), 0.82, out)
        line(np.hypot(across - 0.78, (up - 0.27) * 1.4) - 0.0, 0.016, up > 0)
        return np.where((belly < -0.22) & (across > 0.2), 0.84, out)
    out = np.where((under < 0) & (under > -0.055) & (across > 0.2) & (across < 0.95), 0.8, out)
    line(under, 0.0085, (across > 0.22) & (across < 0.94))
    line(across - middle, 0.012, (up > chest) & (up < 0.8))
    line(across - middle, 0.01, (up > 0.1) & (up < chest - 0.02))
    for k, level in enumerate((0.46, 0.33, 0.21)):
        row = up - level + 0.5 * (across - middle) ** 2
        belt = (across > middle - 0.24 + 0.02 * k) & (across < middle + 0.18)
        line(row, 0.0075, belt)
        out = np.where((row < 0) & (row > -0.028) & belt & (out > 0.5), 0.84, out)
    if not ribs:
        return out
    side = across - (middle - 0.27 + 0.05 * np.sin(up * 7))
    line(side, 0.009, (up > 0.12) & (up < 0.5))
    for level in (0.52, 0.44):  # ribs
        rib = up - level - 0.5 * (across - 0.3)
        line(rib, 0.0065, (across > 0.22) & (across < 0.36))
    return out


def _grow_into(where: np.ndarray, drawing: Drawing) -> np.ndarray:
    """The jacket with the ink lines inside it."""
    assert drawing.stuff is not None and drawing.limbs is not None
    ink = (drawing.stuff == 0) & (drawing.limbs != PARTS.index("legs") + 1) & (
        drawing.limbs != PARTS.index("head") + 1)
    wide = shrink(grow(np.pad(where, 21), 21), 21)[21:-21, 21:-21]
    return np.asarray(where | (ink & wide))


def _rim(solid: np.ndarray) -> np.ndarray:
    return np.asarray(solid & ~shrink(np.pad(solid, 5), 5)[5:-5, 5:-5])


def _blur(values: np.ndarray, radius: float) -> np.ndarray:
    top = max(float(values.max()), 1e-6)
    picture = Image.fromarray((values / top * 255).astype(np.uint8))
    return np.asarray(picture.filter(ImageFilter.GaussianBlur(radius))).astype(np.float32) / 255 * top
