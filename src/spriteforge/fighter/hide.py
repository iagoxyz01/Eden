"""The hide of a painted creature in the colour that the text asks for, such as a green dragon.

The red scales of a demon or a dragon, the fur of a wolf or the plates of a robot turn to the new colour.
Horns, claws, eyes, teeth, the belly and the clothes stay as they were painted.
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
# The others: how bright their lit side is, the tint of the hide with its strongest channel at 1, and how
# far from that tint a colour may be and still be hide. Eyes, teeth, a visor or a pale belly are farther.
_HIDES: dict[str, tuple[float, tuple[float, float, float], float, float]] = {
    "leao": (225, (1.0, 0.77, 0.42), 0.34, 0.46),
    "gorila": (84, (0.81, 0.83, 1.0), 0.36, 0.55),
    "crocodilo": (185, (0.76, 1.0, 0.41), 0.26, 0.4),
    "lobo": (176, (0.87, 0.93, 1.0), 0.3, 0.45),
    "robo": (238, (0.89, 0.95, 1.0), 0.36, 0.6),
    "esqueleto": (242, (1.0, 0.97, 0.9), 0.4, 0.6),
    "golem": (176, (1.0, 0.97, 0.92), 0.22, 0.36),
}
# What comes after one of these is no longer about the creature itself.
_ELSE = {"com", "usando", "vestindo", "segurando", "que", "with", "wearing", "sem", "contra", "e", "and"}


def asked(prompt: str, physique: Physique) -> str | None:
    """The colour named for the skin or the scales, or after the creature: "robô de batalha azul"."""
    if physique.name not in BODIES and physique.name not in _HIDES:
        return None
    text = plain(prompt)
    found = read_colors(text)[0].get("skin") or _after(text, physique)
    if found is None:
        return None
    red, green, blue = parse_hex(found)
    as_painted = physique.name in BODIES and red > 1.8 * max(green, blue)
    return None if as_painted else found


def _after(text: str, physique: Physique) -> str | None:
    """The first colour among the words after the creature, if no piece of clothing comes before it."""
    for match in re.finditer(rf"\b(?:{physique.asked_by}|escamas?|pel[oa]s?|fur)\b([^,.;]*)", text):
        words: list[str] = []
        for word in match[1].split()[:4]:
            if word in _ELSE:
                break
            words.append(word)
            slots, colour = read_colors(" ".join(words))
            if slots:
                break
            if colour:
                return colour
    return None


def second(prompt: str, physique: Physique) -> str | None:
    """The other colour of a robot, "azul e prata", which goes on its arms."""
    if physique.name != "robo":
        return None
    for match in re.finditer(rf"\b(?:{physique.asked_by})\b([^,.;]*)", plain(prompt)):
        both = re.match(r"(.*?\w+) e (\w+)", match[1])
        if both and _after(f"robo {both[1]}", physique) and not read_colors(both[0])[0]:
            return read_colors(both[2])[1]
    return None


def _tinted(image: Rgba, colour: str, body: str, stuff: np.ndarray | None) -> Rgba:
    """The hide of a creature that was not painted red in another colour."""
    lit, tint, near, far = _HIDES[body]
    rgb = image[..., :3].astype(np.float32)
    top = rgb.max(-1)
    away = np.abs(rgb / np.maximum(top, 1)[..., None] - np.array(tint, np.float32)).max(-1)
    share = np.where(top < 50, 1, np.clip((far - away) / (far - near), 0, 1))
    if body == "crocodilo":  # its shade is a purer green
        share = np.where((rgb[..., 1] >= top) & (rgb[..., 0] < 0.8 * top), 1, share)
    if stuff is not None:
        share = np.where(stuff == 0, share, 0)
    level = (top / lit)[..., None]
    base = np.array(parse_hex(colour), np.float32)
    made = base * np.minimum(level, 1) + (255 - base) * np.clip(level - 1, 0, 1) * 0.6
    out = image.copy()
    out[..., :3] = (rgb + (made - rgb) * share[..., None]).clip(0, 255).round()
    return out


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
    body: str = "", arms: str | None = None,
) -> dict[str, Drawing]:
    """Every drawing, and the chest behind its arms, with the hide dyed.

    Parts borrowed from other bodies keep their colours. ``arms`` is a colour of their own for the arms.
    """
    if colour is None:
        return dict(drawings)
    def dye(image: Rgba, stuff: np.ndarray | None = None) -> Rgba:
        return _tinted(image, colour, body, stuff) if body in _HIDES else dyed(image, colour, stuff)

    others = [i for i, name in enumerate(PARTS, 1) if name in (parts or {})]
    out = {}
    for pose, d in drawings.items():
        image = dye(d.image, d.stuff)
        if arms and body in _HIDES and d.limbs is not None:
            own = np.isin(d.limbs, [PARTS.index("arm_near") + 1, PARTS.index("arm_far") + 1])
            image = np.where(own[..., None], _tinted(d.image, arms, body, d.stuff), image)
        if others and d.limbs is not None:
            theirs = np.isin(d.limbs, others)
            image = np.where(theirs[..., None], d.image, image)
        chest = (dye(d.chest[0]), d.chest[1]) if d.chest else None
        bare = (dye(d.bare[0]), d.bare[1]) if d.bare else None
        out[pose] = replace(d, image=image, chest=chest, bare=bare)
    return out
