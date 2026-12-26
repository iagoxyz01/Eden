"""A body wrapped in bandages from head to foot, as a mummy is.

The strips go around each bone, so an arm or a leg that turns takes them along and every frame has them
at the same places of the body.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from spriteforge.fighter.armour import chest_frame
from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.headgear import eye_of, looks_away, up_of
from spriteforge.fighter.hybrid import PARTS, near_side
from spriteforge.fighter.physique import plain
from spriteforge.parallel import spread
from spriteforge.pixel.cleanup import Rgba

LINEN = "#d9cba4"
WORDS = r"mumias?|mumm(?:y|ies)|enfaixad[oa]s?|bandaged"
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_HEAD, _NEAR, _FAR, _LEGS = (PARTS.index(p) + 1 for p in ("head", "arm_near", "arm_far", "legs"))
_BONES = {"arm": (("shoulder", "elbow"), ("elbow", "wrist")),
          "leg": (("hip", "knee"), ("knee", "ankle"))}
# The height of a strip, and how much it slants, by part of the body.
_STRIPS = {"head": (0.022, 0.25), "arm": (0.028, 0.35), "leg": (0.036, 0.30), "chest": (0.038, 0.28)}


def asked(prompt: str) -> bool:
    text = plain(prompt)
    return bool(re.search(rf"\b(?:{WORDS})\b", text)) and not re.search(rf"{_NO}(?:{WORDS})\b", text)


def wear(drawings: Mapping[str, Drawing], eye: str, body: str = "") -> dict[str, Drawing]:
    """Every pose with strips over skin and clothes. ``eye`` shines through a gap of them."""
    return dict(zip(drawings, spread(
        lambda pose: _wrapped(drawings[pose], eye, body, pose), drawings), strict=True))


def _strips(along: np.ndarray, across: np.ndarray, kind: str, pixel: float) -> np.ndarray:
    """How much light each pixel keeps: dark at the edge of a strip and lit just below it."""
    high, slant = _STRIPS[kind]
    lean = slant * across + 0.0015 * np.sin(across * 60)
    place = (along + lean) / high
    number = np.floor(place)
    place = place + 0.12 * np.sin(number * 2.4) * across / 0.05  # no two strips lie quite the same
    inside = (place - np.floor(place)) * high * pixel
    line = np.clip(2.1 - inside, 0, 1)
    lip = np.clip(1 - np.abs(inside - 4.5) / 3, 0, 1)
    under = np.clip(inside / (high * pixel) - 0.6, 0, 1) * 0.5
    return np.asarray((1 + 0.10 * lip - under * 0.45) * (1 - 0.62 * line)
                      * (1 + 0.05 * np.sin(np.floor(place) * 4.1)))


def _wrapped(drawing: Drawing, eye: str, body: str, pose: str) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    at, pixel = drawing.joints, drawing.scale
    y, x = np.mgrid[: drawing.image.shape[0], : drawing.image.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / pixel, (drawing.ground[1] - y) / pixel
    up, side, long = chest_frame(drawing)
    chest = _strips(up * long, side, "chest", pixel)
    light = np.where(drawing.stuff == MADE_OF.index("belt"), 1.0, chest)
    near = near_side(at)
    for limb, label in (("arm", _NEAR), ("arm", _FAR), ("leg", _LEGS)):
        best = np.full(x.shape, np.inf, np.float32)
        tone = np.ones(x.shape, np.float32)
        sides = "rl" if limb == "leg" else [near if label == _NEAR else "rl".replace(near, "")]
        for s in sides:
            for i, (a, b) in enumerate(_BONES[limb]):
                start, end = at[f"{a}_{s}"][:2], at[f"{b}_{s}"][:2]
                size = max(float(np.hypot(*(end - start))), 1e-6)
                way = (end - start) / size
                along = (x - start[0]) * way[0] + (y - start[1]) * way[1]
                across = (y - start[1]) * way[0] - (x - start[0]) * way[1]
                away = np.hypot(along - np.clip(along, 0, size), across)
                mine = away < best
                best = np.where(mine, away, best)
                strips = _strips(along + 0.013 * i, across * (1 - 2 * (i % 2)), limb, pixel)
                if limb == "arm" and i:  # the fingers are bare
                    strips = np.where(along > size + 0.03, 1.0, strips)
                tone = np.where(mine, strips, tone)
        light = np.where(drawing.limbs == label, tone, light)
    gap = glow = None
    seen = eye_of(drawing, body, pose)
    if seen is not None:
        middle, ahead = seen
        above = up_of(ahead)
        front = (x - middle[0]) * ahead[0] + (y - middle[1]) * ahead[1]
        height = (x - middle[0]) * above[0] + (y - middle[1]) * above[1]
        head = drawing.limbs == _HEAD
        light = np.where(head, _strips(height, front * (1 + 4 * height), "head", pixel), light)
        if not looks_away(drawing, body, pose):
            gap = head & (np.abs(height - 0.10 * front) < 0.0125 - 0.12 * np.abs(front + 0.008)) & (
                front > -0.055)
            glow = head & (np.hypot(front, height * 1.5) < 0.0085)
    solid = drawing.image[..., 3] > 0

    def lay(image: Rgba, where: np.ndarray, share: np.ndarray) -> Rgba:
        out = image.copy()
        out[where, :3] = np.clip(image[where, :3] * share[where][:, None], 0, 255).astype(np.uint8)
        return out

    image = lay(drawing.image, solid, light)
    if gap is not None and glow is not None:
        image[gap & solid, :3] = (34, 24, 26)
        colour = np.array([int(eye[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        image[glow & solid, :3] = np.clip(colour * 1.1, 0, 255).astype(np.uint8)
    done = np.isin(drawing.limbs, (_HEAD, _LEGS))  # only the chest goes on behind an arm
    before = np.where(done[..., None], image, drawing.image)
    return replace(drawing, image=image, front=(
        before, lambda body, whole: lay(body, whole & ~done, chest)))
