"""Torn clothes: rips that show the skin, at the same places of the body in every pose."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from spriteforge.fighter.armour import chest_frame
from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS, near_side
from spriteforge.fighter.jewels import _lay
from spriteforge.fighter.masks import grow, shrink
from spriteforge.fighter.physique import plain
from spriteforge.fighter.shorts import feet_tone
from spriteforge.parallel import spread

WORDS = (r"rasgad[oa]s?|esfarrapad[oa]s?|em farrapos|maltrapilh[oa]s?|ragged|tattered|torn|"
         r"ripped (?:clothes|jeans|pants|shirt)")
_NO = r"\b(?:sem|without|no|nao|not) (?:\w+ )?"
_LEGS_ONLY = r"(?:calcas?|calcao|shorts?|bermudas?|jeans|pants|trousers)"
_CHEST_ONLY = r"(?:camisas?|camisetas?|jaquetas?|quimonos?|coletes?|shirts?|jackets?)"
# Along the bone from hip to knee or from knee to ankle, off its line, half width, half height and slant.
_THIGH = ((0.45, 0.012, 0.050, 0.010, 0.5), (0.96, 0.006, 0.040, 0.026, -0.1))
_SHIN = ((0.45, -0.004, 0.036, 0.009, -0.5),)
_CHEST = ((0.42, 0.030, 0.060, 0.013, 0.7), (0.62, 0.045, 0.045, 0.010, 0.7),
          (0.45, -0.055, 0.036, 0.012, -0.4))
_TEETH = 0.030  # the width of a tooth of the frayed hem, and how far it goes up
_LEGS = PARTS.index("legs") + 1


def asked(prompt: str) -> tuple[str, ...]:
    """Which clothes are torn: the chest, the legs or both."""
    text = plain(prompt)
    if not re.search(rf"\b(?:{WORDS})\b", text) or re.search(rf"{_NO}(?:{WORDS})\b", text):
        return ()
    legs, chest = (re.search(rf"\b{kind}(?: \w+){{0,3}}? (?:{WORDS})\b|"
                             rf"\b(?:torn|ripped|ragged) {kind}\b", text)
                   for kind in (_LEGS_ONLY, _CHEST_ONLY))
    if bool(legs) == bool(chest):
        return ("chest", "legs")
    return ("legs",) if legs else ("chest",)


def wear(
    drawings: Mapping[str, Drawing], where: tuple[str, ...], skin: str | None,
) -> dict[str, Drawing]:
    """Every pose with rips. Without ``skin`` they show the hide of a creature."""
    if not where or not drawings:
        return dict(drawings)
    tone = skin or feet_tone(drawings)
    return dict(zip(drawings, spread(
        lambda pose: _torn(drawings[pose], where, tone), drawings), strict=True))


def _torn(drawing: Drawing, where: tuple[str, ...], skin: str) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    y, x = np.mgrid[: drawing.image.shape[0], : drawing.image.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    cloth = (drawing.stuff == MADE_OF.index("cloth")) & (drawing.image[..., 3] > 200)
    folds = (drawing.stuff == 0) & grow(cloth, 5)  # the ink of the folds goes with the cloth
    # The map still says cloth, because bare skin on the clothes counts as a scrap of an arm.
    image, stuff = drawing.image.copy(), drawing.stuff.copy()
    near, at = near_side(drawing.joints), drawing.joints

    def rip(along: np.ndarray, across: np.ndarray, size: tuple[float, float, float], on: np.ndarray,
            light: float) -> None:
        wide, high, slant = size
        along = along - slant * across
        place = across / wide
        frayed = 0.35 * high * np.abs((place * 3.7 + np.sign(along) * 0.3) % 2 - 1)
        inside = high * (1 - np.abs(place * (1.12 - 0.12 * np.sign(place))) ** 2.2) - frayed
        inside -= np.abs(along)
        pixel = drawing.scale
        if ((inside > 0) & on).sum() < 0.35 * (inside > 0).sum():
            return  # nearly all of it lies behind something
        soft = on.astype(np.float32)
        _lay(image, soft * ((inside + 0.0028) * pixel + 0.5), "#1d1418")
        shade = light * np.where(along < -0.3 * high, 0.74, 1.0)  # the cloth above throws a shadow
        thread = (np.abs(place + 0.25 - 0.25 * along / high) < 0.05) & (high > 0.02)
        _lay(image, soft * ~thread * (inside * pixel + 0.5), skin, shade)

    def fray(along: np.ndarray, across: np.ndarray, long: float, on: np.ndarray, light: float) -> None:
        """The hem ends in teeth, with the ankle between them."""
        here = on & (along > 0.5 * long)
        if here.sum() < 60:
            return
        end = float(np.quantile(along[here], 0.98))
        tooth = np.abs((across / _TEETH + 0.3) % 2 - 1) * (0.8 + 0.5 * np.sin(across * 90))
        over = along - (end - _TEETH * 1.6 * tooth)
        gone, edge = here & (over > 0), here & (over > -0.0045)
        shin = np.abs(across) < 0.022
        image[edge, :3] = (29, 20, 24)
        _lay(image, (gone & shin).astype(np.float32), skin, light * 0.8)
        image[gone & ~shin & (over > 0.0045)] = 0
        stuff[gone & ~shin] = 0

    if "legs" in where:
        on = shrink((cloth | folds) & np.isin(drawing.limbs, (0, _LEGS)), 3)
        reach = {}
        for side in "rl":
            hip, knee, ankle = (at[f"{j}_{side}"][:2] for j in ("hip", "knee", "ankle"))
            for part, a, b in (("thigh", hip, knee), ("shin", knee, ankle)):
                way = (b - a) / max(float(np.hypot(*(b - a))), 1e-6)
                along = (x - a[0]) * way[0] + (y - a[1]) * way[1]
                across = (x - a[0]) * -way[1] + (y - a[1]) * way[0]
                reach[part, side] = (along, across, float(np.hypot(*(b - a))))
        mine = np.minimum(*(np.minimum(*(_away(*reach[p, s]) for p in ("thigh", "shin")))
                            for s in "rl"))
        for side in sorted("rl", key=lambda s: s == near):
            for part, rips in (("thigh", _THIGH), ("shin", _SHIN)):
                along, across, long = reach[part, side]
                if long < 0.08:  # it points at the viewer
                    continue
                own = on & (_away(along, across, long) < mine + 0.012)
                light = 1.0 if side == near else 0.8
                for share, off, *size in rips if side == near else rips[1:]:
                    rip(along - share * long, across - off, (size[0], size[1], size[2]), own, light)
                if part == "shin":
                    fray(along, across, long, cloth & (drawing.limbs == _LEGS) & (
                        _away(along, across, long) < mine + 0.012), light)
    if "chest" in where:
        up, side_, long = chest_frame(drawing)
        on = shrink((cloth | folds) & (drawing.limbs == 0), 3)
        for share, off, *size in _CHEST:
            rip((share - up) * long, side_ - off, (size[0], size[1], size[2]), on, 1.0)
    return replace(drawing, image=image, stuff=stuff)


def _away(along: np.ndarray, across: np.ndarray, long: float) -> np.ndarray:
    return np.asarray(np.hypot(along - np.clip(along, 0, long), across))
