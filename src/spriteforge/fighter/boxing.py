"""Boxing gloves: a padded fist, a thumb and a laced cuff, drawn over the painted hands."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.physique import plain

WORDS = (r"luvas? de boxe|boxing gloves?|boxeador[ae]?s?|boxers?|pugilistas?|"
         r"(?:lutador\w*|mestre) de boxe")
WRAPPED = (r"(?:faixas?|bandagens?|bandagem|ataduras?) (?:n[oa]s? )?(?:maos?|punhos?)|"
           r"(?:maos?|punhos?) (?:enfaixad[oa]s?|com (?:faixas?|bandagens?|ataduras?))|"
           r"(?:hand|fist) ?wraps?|(?:wrapped|bandaged) (?:hands?|fists?)")
LINEN = "#e9e4d8"
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
RED = "#c4262b"
_FINE = 3
_BULK = {"gigante": 1.2, "pesado": 1.12, "feminino": 0.92}


def asked(prompt: str) -> bool:
    text = plain(prompt)
    if wrapped(prompt) and not re.search(r"\b(?:luvas?|gloves?)\b", text):
        return False
    return bool(re.search(rf"\b(?:{WORDS})\b(?! tailandes)", text)) and not re.search(
        rf"{_NO}(?:{WORDS}|luvas?|gloves?)\b", text)


def wrapped(prompt: str) -> bool:
    """Bandaged hands, as in training and in street fights, take the place of the gloves."""
    return bool(re.search(rf"\b(?:{WRAPPED})\b", plain(prompt)))


def wear(drawings: Mapping[str, Drawing], colour: str, body: str = "") -> dict[str, Drawing]:
    base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    return {pose: _gloved(d, base, 0.057 * _BULK.get(body, 1.0)) for pose, d in drawings.items()}


def _gloved(drawing: Drawing, base: np.ndarray, size: float) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    margin = round(0.12 * drawing.scale)
    pad = ((margin, margin), (margin, margin))
    out = replace(
        drawing, image=np.pad(drawing.image, (*pad, (0, 0))), limbs=np.pad(drawing.limbs, pad),
        stuff=np.pad(drawing.stuff, pad),
        ground=(drawing.ground[0] + margin, drawing.ground[1] + margin))
    at = drawing.joints
    near = "r" if at["shoulder_r"][2] > at["shoulder_l"][2] else "l"
    for side in ("l" if near == "r" else "r", near):
        _glove(out, side, side == near, base * (1.0 if side == near else 0.82), size)
    assert out.limbs is not None and out.stuff is not None
    rows, cols = (np.nonzero((out.image[..., 3] > 0).any(axis))[0] for axis in (1, 0))
    cut = np.s_[int(rows[0]):int(rows[-1]) + 1, int(cols[0]):int(cols[-1]) + 1]
    return replace(out, image=out.image[cut], limbs=out.limbs[cut], stuff=out.stuff[cut],
                   ground=(out.ground[0] - int(cols[0]), out.ground[1] - int(rows[0])))


def _glove(drawing: Drawing, side: str, near: bool, base: np.ndarray, size: float) -> None:
    limbs, stuff, image, at = drawing.limbs, drawing.stuff, drawing.image, drawing.joints
    assert limbs is not None and stuff is not None
    elbow, wrist = at[f"elbow_{side}"][:2], at[f"wrist_{side}"][:2]
    fore = wrist - elbow
    long = float(np.hypot(*fore))
    way = fore / long if long > 0.03 else np.array([1.0, 0.0])
    up = np.array([-way[1], way[0]])  # the thumb is above, or before the face when the fist is raised
    ahead = 1.0 if at["nose"][0] >= at["neck"][0] else -1.0
    if up[1] < -0.2 or (abs(up[1]) <= 0.2 and up[0] * ahead < 0):
        up = -up
    middle = wrist + way * 0.034
    h, w = limbs.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    own = limbs == PARTS.index("arm_near" if near else "arm_far") + 1
    hand = own & (np.hypot(x - middle[0], y - middle[1]) < 0.05)
    if hand.sum() < 0.0022 * drawing.scale ** 2:
        return  # behind the body

    def spots(points: np.ndarray) -> list[tuple[float, float]]:
        world = middle + size * (points[:, :1] * way + points[:, 1:] * up)
        return [(float((drawing.ground[0] + p[0] * drawing.scale) * _FINE),
                 float((drawing.ground[1] - p[1] * drawing.scale) * _FINE)) for p in world]

    def tone(light: float) -> tuple[int, int, int, int]:
        made = base * min(light, 1) + (255 - base) * max(light - 1, 0)
        return int(made[0]), int(made[1]), int(made[2]), 255

    def oval(centre: tuple[float, float], reach: tuple[float, float], lean: float = 0) -> np.ndarray:
        turn = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        a, b = reach[0] * np.cos(turn), reach[1] * np.sin(turn)
        c, s = np.cos(lean), np.sin(lean)
        return np.stack([centre[0] + a * c - b * s, centre[1] + a * s + b * c], 1)

    stroke = max(3, round(0.0048 * drawing.scale * _FINE))
    # Light falls from above, so the shade lies on the lower side of the fist, whatever way it points.
    low = -1.0 if up[1] >= 0 else 1.0
    picture = Image.new("RGBA", (w * _FINE, h * _FINE))
    cuff = np.array([[-1.75, -0.62], [-0.55, -0.72], [-0.55, 0.72], [-1.75, 0.62]])
    fist = oval((0.12, 0.0), (1.12, 0.98))
    thumb = oval((0.2, 0.62), (0.68, 0.34), -0.18)
    pen = ImageDraw.Draw(picture)

    def shape(points: np.ndarray, light: float, inside: list[tuple[np.ndarray, float]]) -> None:
        layer, mask = Image.new("RGBA", picture.size), Image.new("L", picture.size)
        ImageDraw.Draw(mask).polygon(spots(points), fill=255)
        inner = ImageDraw.Draw(layer)
        inner.polygon(spots(points), fill=tone(light))
        for part, bright in inside:
            inner.polygon(spots(part), fill=tone(bright))
        picture.paste(layer, (0, 0), mask)
        pen.line([*spots(points), *spots(points[:2])], fill=tone(0.16), width=stroke, joint="curve")

    shape(cuff, 0.9, [(cuff * (1, 0.36) + (0, 0.45 * low), 0.62)])
    pen.line(spots(np.array([[-1.42, -0.6], [-1.42, 0.6]])), fill=tone(1.75), width=stroke * 2)
    shape(fist, 0.72, [(oval((0.12, -0.24 * low), (1.06, 0.86)), 1.0),
                       (oval((0.42, -0.52 * low), (0.42, 0.17), 0.12), 1.55)])
    shape(thumb, 0.8, [(oval((0.24, 0.7), (0.58, 0.24), -0.18), 1.08)])

    art = np.asarray(picture.resize((w, h), Image.Resampling.BOX)).astype(np.float32)
    cover = art[..., 3] / 255
    if not near:  # the other arm is in front of it
        cover = np.where(limbs == PARTS.index("arm_near") + 1, 0, cover)
    cover = cover[..., None]
    solid = image[..., 3:].astype(np.float32) / 255
    whole = cover + solid * (1 - cover)
    colour = np.where(art[..., 3:] > 0, art[..., :3], 0)
    mixed = (colour * cover + image[..., :3] * solid * (1 - cover)) / np.maximum(whole, 1e-6)
    new = cover[..., 0] > 0
    image[new, :3] = mixed[new].clip(0, 255).astype(np.uint8)
    image[new, 3] = (whole[new, 0] * 255).astype(np.uint8)
    there = cover[..., 0] > 0.5
    limbs[there] = PARTS.index("arm_near" if near else "arm_far") + 1
    stuff[there] = MADE_OF.index("wraps")
