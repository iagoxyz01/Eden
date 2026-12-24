"""Clothes that follow the painted body: gloves, long sleeves, a full mask and shoes.

Nothing is drawn. The bare skin of a hand, an arm, a face or a foot takes the colour of the piece and
keeps the painted light, muscles and ink, so the piece stays the same in every frame.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import Literal

import numpy as np

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.physique import plain

Piece = Literal["gloves", "sleeves", "mask", "shoes"]
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_SUIT = (r"traje colado|macacao|collant|super.?hero(?:i|ina|is)?|superhero(?:ine)?|bodysuit|"
         r"roupa colada|segunda pele")
PIECES: dict[Piece, tuple[str, str]] = {  # its name and the words that ask for it
    "gloves": ("Luvas", rf"luvas?|gloves?|boxeador[ae]?s?|boxe|boxer|pugilistas?|{_SUIT}"),
    "sleeves": ("Mangas compridas", rf"mangas? (?:comprida|longa)s?|long sleeves?|{_SUIT}"),
    "mask": ("Máscara inteira", r"mascara (?:de )?(?:luta|lucha|luchador|mexican\w)|luchador\w*|"
             r"mascara (?:inteira|completa)|(?:lutador\w*|heroi|heroina|mexican[oa]) (?:\w+ )?"
             r"mascarad[oa]|"
             r"rosto coberto|full mask|masked (?:wrestler|hero|fighter)"),
    "shoes": ("Calçado", r"botas?|sapat\w+|tenis|coturnos?|boots?|shoes?|sneakers"),
}
_SLOT: dict[Piece, str] = {"gloves": "gloves", "sleeves": "cloth", "mask": "mask", "shoes": "boots"}

HORNED = ("demonio", "touro", "dragao")
# What a text can ask for and the ready-made bodies cannot wear yet.
_NOT_DRAWN = {
    "capa": r"capas?|capes?|cloak|manto", "vestido ou saia": r"vestidos?|saias?|dress|skirt",
    "armadura": r"armaduras?|armou?r", "óculos": r"oculos|glasses|goggles",
    "elmo ou capacete": r"elmos?|capacetes?|helmets?", "coroa": r"coroas?|crown",
    "tapa-olho": r"tapa.olho|eye ?patch", "cicatriz": r"cicatriz(?:es)?|scars?",
    "tatuagem": r"tatua\w+|tattoos?", "peito nu": r"sem camisa|peito nu|shirtless|topless",
    "mochila": r"mochilas?|backpack", "cachecol": r"cachecol|scarf",
    "chifres": r"chifres?|horns?", "orelhas pontudas": r"orelhas? (?:pontudas?|de \w+)|pointy ears",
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
        suit = piece == "gloves" and slot not in colours and re.search(rf"\b(?:{_SUIT})\b", text)
        out[piece] = materials["cape"] if suit else materials.get(slot, materials["cape"])
    return out


def not_drawn(prompt: str, but: Collection[str] = ()) -> list[str]:
    """What the text asks for that no drawing shows, so that nobody has to find out alone."""
    text = plain(prompt)
    return [name for name, words in _NOT_DRAWN.items()
            if name not in but and re.search(rf"\b(?:{words})\b", text)
            and not (name != "peito nu" and re.search(rf"{_NO}(?:{words})\b", text))]


def wear(drawings: Mapping[str, Drawing], pieces: Mapping[Piece, str]) -> dict[str, Drawing]:
    """Every pose with the pieces on."""
    from spriteforge.fighter.kit import dye

    out = dict(drawings)
    for pose, drawing in drawings.items() if pieces else ():
        if drawing.stuff is None or drawing.limbs is None:
            continue
        image, bare = drawing.image, _bare(drawing)
        for piece, colour in pieces.items():
            here = np.where(bare[piece], MADE_OF.index("skin"), 0)
            if piece == "gloves":  # the bandage of the forearm is the cuff
                here[drawing.stuff == MADE_OF.index("wraps")] = MADE_OF.index("wraps")
            image = dye(image, here, {"skin": colour, "wraps": colour})
        out[pose] = replace(drawing, image=image)
    return out


def _bare(drawing: Drawing) -> dict[Piece, np.ndarray]:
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
            "mask": limb["head"], "shoes": limb["legs"]}
