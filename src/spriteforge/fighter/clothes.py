"""Clothes that follow the painted body: gloves, long sleeves, a full mask and shoes.

Only boots are drawn. The bare skin of a hand, an arm, a face or a foot takes the colour of the piece and
keeps the painted light, muscles and ink, so the piece stays the same in every frame.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import Literal

import numpy as np

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.footwear import boots
from spriteforge.fighter.headgear import eye_of, looks_away
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.physique import plain

Piece = Literal["gloves", "sleeves", "mask", "eyemask", "shoes"]
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_HERO = r"super.?hero(?:i|ina|is)?|superhero(?:ine)?"
_SUIT = rf"traje colado|collant|{_HERO}|bodysuit|roupa colada|segunda pele"
PIECES: dict[Piece, tuple[str, str]] = {  # its name and the words that ask for it
    "gloves": ("Luvas", rf"luvas?|gloves?|boxeador[ae]?s?|boxe|boxer|pugilistas?|{_SUIT}"),
    "sleeves": ("Mangas compridas", rf"mangas? (?:comprida|longa)s?|long sleeves?|{_SUIT}"),
    "mask": ("Máscara inteira", r"mascara (?:de )?(?:luta|lucha|luchador|mexican\w)|luchador\w*|"
             r"mascara (?:inteira|completa)|(?:lutador\w*|heroi|heroina|mexican[oa]) (?:\w+ )?"
             r"mascarad[oa]|"
             r"rosto coberto|full mask|masked (?:wrestler|hero|fighter)"),
    "eyemask": ("Máscara nos olhos", r"(?:ladrao|ladra|bandid[oa]|assaltante|bandoleir[oa]) (?:de|com) "
                r"(?:uma )?mascara(?! de gas)|"
                r"(?:ladrao|ladra|bandid[oa]|assaltante|bandoleir[oa]|espadachim|vigilante) "
                r"mascarad[oa]|"
                r"mascara (?:n[oa]s? olhos?|de (?:bandido|ladrao|zorro|heroi\w*))|"
                r"eye ?mask|domino mask"),
    "shoes": ("Calçado", r"botas?|sapat\w+|tenis|chuteiras?|coturnos?|boots?|shoes?|sneakers|"
              rf"{_HERO}"),
}
_SLOT: dict[Piece, str] = {"gloves": "gloves", "sleeves": "cloth", "mask": "mask", "eyemask": "mask",
                           "shoes": "boots"}

# What a text can ask for and the ready-made bodies cannot wear yet.
_NOT_DRAWN = {
    "sandálias": r"sandalias?|chinelos?|sandals?",
    "tornozeleiras": r"tornozeleiras?|anklets?",
}


def pieces_of(
    prompt: str, materials: Mapping[str, str], colours: Collection[str] = (),
) -> dict[Piece, str]:
    """The pieces that a text asks for, each with its colour. ``colours`` are the slots it named."""
    text = plain(prompt)
    out: dict[Piece, str] = {}
    for piece, (_, words) in PIECES.items():
        if not re.search(rf"\b(?:{words})\b", text) or re.search(rf"{_NO}(?:{words})\b", text):
            continue
        slot = _SLOT[piece]
        if piece == "eyemask" and slot not in colours and "eye" in colours:
            slot = "eye"  # "a mask on the eyes, black": the colour is the mask's
        suit = piece in ("gloves", "shoes") and slot not in colours and re.search(
            rf"\b(?:{_SUIT})\b", text)
        if piece == "eyemask" and "mask" in out:
            continue
        out[piece] = materials["cape"] if suit else materials.get(slot, materials["cape"])
    return out


def not_drawn(prompt: str) -> list[str]:
    """What the text asks for that no drawing shows, so that nobody has to find out alone."""
    text = plain(prompt)
    return [name for name, words in _NOT_DRAWN.items()
            if re.search(rf"\b(?:{words})\b", text)
            and not re.search(rf"{_NO}(?:{words})\b", text)]


def wear(
    drawings: Mapping[str, Drawing], pieces: Mapping[Piece, str], trim: str | None = None,
    body: str = "", rubber: bool = False,
) -> dict[str, Drawing]:
    """Every pose with the pieces on. ``trim`` is the colour around the eyes of a mask, and ``rubber``
    gives the shoes a white sole."""
    from spriteforge.fighter.kit import dye

    out = dict(drawings)
    for pose, drawing in drawings.items() if pieces else ():
        if drawing.stuff is None or drawing.limbs is None:
            continue
        image, bare = drawing.image, _bare(drawing, body, pose)
        for piece, colour in pieces.items():
            here = np.where(bare[piece], MADE_OF.index("skin"), 0)
            if piece == "gloves":  # the bandage of the forearm is the cuff
                here[drawing.stuff == MADE_OF.index("wraps")] = MADE_OF.index("wraps")
            if piece == "sleeves" and "gloves" not in pieces:  # and of a sleeve, if the hand is bare
                here[drawing.stuff == MADE_OF.index("wraps")] = MADE_OF.index("wraps")
            image = dye(image, here, {"skin": colour, "wraps": colour})
            if piece == "mask" and trim:
                around = np.where(bare[piece] & _eyes(drawing, body, pose), here, 0)
                image = dye(image, around, {"skin": trim})
        stuff, limbs = drawing.stuff, drawing.limbs
        if "shoes" in pieces:
            image, stuff, limbs = boots(drawing, image, pieces["shoes"], rubber)
        out[pose] = replace(drawing, image=image, stuff=stuff, limbs=limbs)
    return out


def _eyes(drawing: Drawing, body: str, pose: str) -> np.ndarray:
    """A drop-shaped patch around the eye that is seen, with its tip towards the ear."""
    assert drawing.limbs is not None
    seen = eye_of(drawing, body, pose)
    if seen is None or looks_away(drawing, body, pose):
        return np.zeros(drawing.limbs.shape, bool)
    eye, ahead = seen
    y, x = np.mgrid[: drawing.limbs.shape[0], : drawing.limbs.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    back = -((x - eye[0]) * ahead[0] + (y - eye[1]) * ahead[1])
    aside = np.abs((x - eye[0]) * ahead[1] - (y - eye[1]) * ahead[0])
    wide = 0.019 * np.clip(1 - np.maximum(back - 0.01, 0) / 0.045, 0, 1)
    return np.asarray((aside < wide) & (back > -0.03))


def _bare(drawing: Drawing, body: str, pose: str) -> dict[Piece, np.ndarray]:
    """The skin that each piece covers."""
    assert drawing.stuff is not None and drawing.limbs is not None
    skin = drawing.stuff == MADE_OF.index("skin")
    limb = {name: skin & (drawing.limbs == PARTS.index(name) + 1) for name in PARTS}
    arms = limb["arm_near"] | limb["arm_far"]
    h, w = skin.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    hand = np.zeros(skin.shape, bool)
    for side in "rl":
        shoulder, elbow, wrist = (
            drawing.joints[f"{j}_{side}"][:2] for j in ("shoulder", "elbow", "wrist"))
        fore = wrist - elbow
        fore = fore / max(float(np.hypot(*fore)), 0.05)  # an arm that points at the viewer is short
        middle = wrist + fore * 0.035
        upper = elbow - shoulder
        share = np.clip(((x - shoulder[0]) * upper[0] + (y - shoulder[1]) * upper[1])
                        / max(float(upper @ upper), 1e-6), 0, 1)
        from_arm = np.hypot(x - shoulder[0] - share * upper[0], y - shoulder[1] - share * upper[1])
        from_hand = np.hypot(x - middle[0], y - middle[1])
        own = np.bincount(drawing.limbs[arms & (from_hand < 0.05)], minlength=1)
        if own.any():  # the other arm may pass behind this hand
            mine = drawing.limbs == own.argmax()
            along = (x - elbow[0]) * fore[0] + (y - elbow[1]) * fore[1]
            wraps = along[mine & (drawing.stuff == MADE_OF.index("wraps")) & (from_hand < 0.2)]
            cuff = float(np.median(wraps)) if len(wraps) > 60 else -1.0  # the hand lies past it
            hand |= mine & (from_hand < 0.095) & (from_hand < from_arm) & (along > cuff)
    chest = skin & (drawing.limbs == 0)  # an armpit or an open collar would show through
    return {"gloves": arms & hand, "sleeves": (arms & ~hand) | chest,
            "mask": limb["head"], "eyemask": limb["head"] & _eyes(drawing, body, pose),
            "shoes": limb["legs"]}
