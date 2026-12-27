"""Camouflage on trousers and jackets. The patches keep their place on each bone, so they do not swim."""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import replace

import numpy as np

from spriteforge.fighter.armour import chest_frame
from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.physique import plain
from spriteforge.parallel import spread

_WORDS = r"camuflad[oa]s?|camuflagem|camo(?:uflaged?)?"
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_LEGS_ONLY = r"calcas?|shorts?|bermudas?|calcao|pants|trousers"
_CHEST_ONLY = r"jaquetas?|casacos?|camisas?|camisetas?|coletes?|regatas?|moletom|jackets?|shirts?|vests?"
_LEGS = PARTS.index("legs") + 1
# How much darker or lighter than the cloth each patch is, by channel, and from where on it shows.
_TONES = (((0.58, 0.60, 0.62), 0.35), ((1.30, 0.92, 0.80), 0.45), ((1.45, 1.38, 1.40), 0.8))


def asked(prompt: str) -> tuple[str, ...]:
    """Which clothes have the pattern: the chest, the legs or both."""
    text = plain(prompt)
    if not re.search(rf"\b(?:{_WORDS})\b", text) or re.search(rf"{_NO}(?:{_WORDS})\b", text):
        return ()
    legs, chest = (re.search(rf"\b(?:{kind})(?: \w+){{0,3}}? (?:{_WORDS})\b|\b(?:{_WORDS}) (?:{kind})\b",
                             text) for kind in (_LEGS_ONLY, _CHEST_ONLY))
    if bool(legs) == bool(chest):
        return ("chest", "legs")
    return ("legs",) if legs else ("chest",)


def wear(drawings: Mapping[str, Drawing], where: Collection[str]) -> dict[str, Drawing]:
    if not where:
        return dict(drawings)
    return dict(zip(drawings, spread(lambda pose: _with(drawings[pose], where), drawings), strict=True))


def _patches(along: np.ndarray, across: np.ndarray, turn: float) -> np.ndarray:
    """Soft hills from -1 to 1, a few to a thigh."""
    a, b = along * 40 + turn, across * 52
    return np.asarray(np.sin(a + 1.3 * np.sin(b * 0.9 + turn)) * np.cos(b + 1.1 * np.sin(a * 0.7 + 2)))


def _with(drawing: Drawing, where: Collection[str]) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    y, x = np.mgrid[: drawing.image.shape[0], : drawing.image.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    cloth, at = drawing.stuff == MADE_OF.index("cloth"), drawing.joints
    image = drawing.image.astype(np.float32)

    def lay(on: np.ndarray, along: np.ndarray, across: np.ndarray, turn: float) -> None:
        for i, (tone, start) in enumerate(_TONES):
            here = on & (_patches(along, across, turn + 2.1 * i) > start)
            image[here, :3] = np.clip(image[here, :3] * np.array(tone, np.float32), 0, 255)

    if "legs" in where:
        best = np.full(cloth.shape, np.inf, np.float32)
        bones = []
        for i, (a, b) in enumerate((f"{top}_{side}", f"{end}_{side}") for side in "rl"
                                   for top, end in (("hip", "knee"), ("knee", "ankle"))):
            start, bone = at[a][:2], at[b][:2] - at[a][:2]
            long = max(float(np.hypot(*bone)), 0.04)
            way = bone / long
            along = (x - start[0]) * way[0] + (y - start[1]) * way[1]
            across = (x - start[0]) * -way[1] + (y - start[1]) * way[0]
            away = np.hypot(along - np.clip(along, 0, long), across)
            bones.append((away, along, across, 1.7 * i))
            best = np.minimum(best, away)
        for away, along, across, turn in bones:
            lay(cloth & (drawing.limbs == _LEGS) & (away <= best), along, across, turn)
    if "chest" in where:
        up, side_, long = chest_frame(drawing)
        lay(cloth & (drawing.limbs == 0), up * long, side_, 0.6)
    return replace(drawing, image=image.round().astype(np.uint8))
