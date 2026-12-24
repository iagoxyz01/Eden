"""A backpack on a painted fighter. It lies behind the body, against the back, and bends with it."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from spriteforge.fighter.armour import chest_frame
from spriteforge.fighter.assemble import MADE_OF, Drawing, Pack, layered
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import grow, odd, shrink
from spriteforge.fighter.physique import plain
from spriteforge.parallel import spread

_CLOTH = MADE_OF.index("cloth")
_HEAD = PARTS.index("head") + 1
_WORDS = r"mochilas?|backpack|rucksack"
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_DEEP = 0.085  # from the back outwards, in body heights
_LOW, _HIGH = 0.2, 0.9  # along the spine, from the hips to the neck
_STRAP = 0.009


def asked(prompt: str) -> bool:
    text = plain(prompt)
    return bool(re.search(rf"\b(?:{_WORDS})\b", text)) and not re.search(rf"{_NO}(?:{_WORDS})\b", text)


def wear(drawings: Mapping[str, Drawing], colour: str, body: str = "") -> dict[str, Drawing]:
    """Every pose with the pack on."""
    def behind(pose: str) -> bool:  # one sees the back of the fighter
        return pose == "spin_3" or (pose == "spin_2" and body != "feminino")

    return dict(zip(drawings, spread(
        lambda pose: _packed(drawings[pose], colour, behind(pose)), drawings), strict=True))


def _box(across: np.ndarray, up: np.ndarray, wide: float, tall: float, round_: float) -> np.ndarray:
    """How far each point is outside of a rounded box around 0, 0. Inside it is negative."""
    x, y = np.abs(across) - wide / 2 + round_, np.abs(up) - tall / 2 + round_
    outside = np.hypot(np.maximum(x, 0), np.maximum(y, 0))
    return np.asarray(outside + np.minimum(np.maximum(x, y), 0) - round_)


def _packed(drawing: Drawing, colour: str, behind: bool) -> Drawing:
    if drawing.limbs is None or drawing.stuff is None:
        return drawing
    pad = round((_DEEP + 0.03) * drawing.scale)
    drawing = replace(
        drawing, image=np.pad(drawing.image, ((pad, pad), (pad, pad), (0, 0))),
        ground=(drawing.ground[0] + pad, drawing.ground[1] + pad),
        limbs=np.pad(drawing.limbs, pad), stuff=np.pad(drawing.stuff, pad))
    assert drawing.limbs is not None and drawing.stuff is not None
    share, side, long = chest_frame(drawing)
    solid = drawing.image[..., 3] > 128
    trunk = solid & (drawing.limbs == 0) & (share > 0.35) & (share < 0.85)
    if trunk.sum() < 60:
        return drawing
    at = drawing.joints
    spine, face = at["neck"] - (at["hip_r"] + at["hip_l"]) / 2, at["nose"] - at["neck"]
    if face[0] * spine[1] < face[1] * spine[0]:
        side = -side  # it faces the other way
    rear, front = (float(v) for v in np.quantile(side[trunk], (0.02, 0.98)))
    up = (share - (_LOW + _HIGH) / 2) * long
    tall = (_HIGH - _LOW) * long
    if behind:
        middle, wide = (rear + front) / 2, min((front - rear) * 0.9, 0.15)
        across = side - middle
    else:
        wide = 2 * _DEEP
        across = side - rear
    bag = _box(across, up, wide, tall, 0.035)
    aside = 0 if behind else _DEEP * 0.55
    pocket = _box(across + aside, up + tall * 0.24, wide * 0.62, tall * 0.4, 0.02)
    lid = up > tall * 0.22 + 0.15 * np.abs(across)
    base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], float)
    ink = 1.1 / drawing.scale
    tone = np.where(lid, 1.12, 0.92)
    tone = np.where((up < -tall * 0.38) | (across > wide * 0.2), tone * 0.8, tone)
    tone = np.where(pocket < 0, 1.0, tone)
    for edge in (pocket, up - tall * 0.22 - 0.15 * np.abs(across)):
        tone = np.where(np.abs(edge) < ink, 0.45, tone)
    tone = np.where(bag > -2.4 * ink, 0.16, tone)
    paint = np.clip(base * tone[..., None], 0, 255)
    alpha = np.clip(0.5 - bag * drawing.scale, 0, 1)[..., None]

    limbs, stuff = drawing.limbs, drawing.stuff
    under = np.dstack([paint, alpha * 255]).round().astype(np.uint8)
    over = np.zeros_like(under)
    if behind:  # one sees the pack and not the back, below the hair and the arms
        under, over = over, under
        over[solid & (limbs == _HEAD)] = 0
    else:
        line = _strap(share, side, rear, front, long)
        chest = solid & (limbs == 0) & (stuff == _CLOTH) & (share > 0.3) & (share < 0.97)
        band = chest & (np.abs(line) < _STRAP)
        thick = odd(0.004 * drawing.scale)
        over[band] = (*(base * 0.85).round(), 255)
        over[grow(band, thick) & chest & ~shrink(band, thick)] = (*(base * 0.2).round(), 255)
    seen = over.copy()
    seen[solid & (limbs != 0) & (stuff != _CLOTH)] = 0  # an arm is above it
    image = layered(under, drawing.image, seen)
    new = (image[..., 3] > 128) & ~solid
    return replace(
        drawing, image=image, limbs=np.where(new, 0, limbs).astype(np.uint8),
        stuff=np.where(new, MADE_OF.index("other"), stuff).astype(np.uint8),
        pack=Pack(drawing, under, over))


def _strap(share: np.ndarray, side: np.ndarray, rear: float, front: float, long: float) -> np.ndarray:
    """How far each point is from the strap: over the shoulder, down the chest, back under the arm."""
    middle = rear + (front - rear) * 0.42
    radius = (front - rear) * 0.36
    up = (share - 0.72) * long
    tall = 0.34 * long
    ring = np.hypot((side - middle) / radius, up / tall)
    steep = np.hypot((side - middle) / radius**2, up / tall**2) / np.maximum(ring, 1e-6)
    return np.asarray((ring - 1) / np.maximum(steep, 1e-6))
