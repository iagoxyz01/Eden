"""The hide of a painted creature in the colour that the text asks for, such as a green dragon.

The red scales of a demon or a dragon turn to the new colour. Horns, claws, eyes, teeth, the belly and
the clothes stay as they were painted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from spriteforge.domain.prompt import read_colors
from spriteforge.fighter.assemble import Drawing
from spriteforge.fighter.hybrid import PARTS, Part
from spriteforge.fighter.physique import Physique, plain
from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import Rgba

BODIES = ("demonio", "dragao")  # painted in one strong red


def asked(prompt: str, physique: Physique) -> str | None:
    """The colour named for the skin or the scales, or right after the creature: "dragão verde"."""
    if physique.name not in BODIES:
        return None
    text = plain(prompt)
    named = read_colors(text)[0].get("skin")
    after = re.search(rf"\b(?:{physique.asked_by}|escamas?)(?: de cor)? (\w+?)s?\b", text)
    found = named or (read_colors(f"pele {after[1]}")[0].get("skin") if after else None)
    if found is None:
        return None
    red, green, blue = parse_hex(found)
    return None if red > 1.8 * max(green, blue) else found  # it is red as it was painted


def dyed(image: Rgba, colour: str, stuff: np.ndarray | None = None) -> Rgba:
    """The red parts of a picture in another colour, with their light and shadow."""
    rgb = image[..., :3].astype(np.float32)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    top = np.maximum(green, blue)
    # Orange and gold keep their colour; what is almost as grey as ink changes only a little.
    share = np.clip((red - 1.35 * top) / np.maximum(0.25 * red, 1), 0, 1)
    share *= np.clip((red - 14) / 20, 0, 1)
    share *= np.clip((0.3 * red + blue - green) / (0.12 * red + 1), 0, 1)
    if stuff is not None:
        share = np.where(stuff == 0, share, 0)
    here = share > 0
    if not here.any():
        return image
    level = red[here] / 200.0  # the lit side of the painted red
    base = np.array(parse_hex(colour), np.float32)
    shine = np.clip((top[here] / np.maximum(red[here], 1) - 0.3) * 0.9, 0, 0.6)[:, None]
    made = base * np.minimum(level, 1.25)[:, None]
    made = made * (1 - shine) + (made + (255 - made) * 0.5) * shine
    mix = share[here][:, None]
    out = image.copy()
    out[here, :3] = (rgb[here] * (1 - mix) + made * mix).clip(0, 255).round()
    return out


def wear(
    drawings: Mapping[str, Drawing], colour: str | None, parts: Mapping[Part, str] | None = None,
) -> dict[str, Drawing]:
    """Every drawing, and the chest behind its arms, with the hide dyed.

    Parts borrowed from other bodies keep their colours.
    """
    if colour is None:
        return dict(drawings)
    others = [i for i, name in enumerate(PARTS, 1) if name in (parts or {})]
    out = {}
    for pose, d in drawings.items():
        image = dyed(d.image, colour, d.stuff)
        if others and d.limbs is not None:
            theirs = np.isin(d.limbs, others)
            image = np.where(theirs[..., None], d.image, image)
        chest = (dyed(d.chest[0], colour), d.chest[1]) if d.chest else None
        out[pose] = replace(d, image=image, chest=chest)
    return out
