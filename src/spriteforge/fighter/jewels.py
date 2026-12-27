"""Earrings, bracelets and rings, drawn on every pose where the ear, the wrist and the hand are seen."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS, near_side
from spriteforge.fighter.physique import plain
from spriteforge.parallel import spread

JEWELS = {  # its name in the studio and the words that ask for it
    "earrings": ("brincos", r"brincos?|argolas?|earrings?"),
    "bracelets": ("pulseiras", r"pulseiras?|braceletes?|bracelets?"),
    "knuckles": ("soco inglês", r"soco.?ingles|brass knuckles?|knuckle.?dusters?"),
    "rings": ("anéis", r"aneis|anel|rings?|joias?|jewel(?:s|le?ry)"),
}
GOLD = "#e8b838"
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_ARMS = [PARTS.index(p) + 1 for p in ("arm_near", "arm_far")]
# From the ear joint to the lobe, in body heights: down and towards the back of the head.
_LOBE = {"": (0.017, 0.0), "baixinho": (0.03, 0.0), "crianca": (0.026, 0.0), "alto": (0.013, -0.006)}


def asked(prompt: str, named: Mapping[str, str]) -> dict[str, str]:
    """The jewels of a text, each with its colour. ``named`` are the colours that it bound to a thing."""
    text = plain(prompt)
    return {name: named.get(name, GOLD) for name, (_, words) in JEWELS.items()
            if re.search(rf"\b(?:{words})\b", text) and not re.search(rf"{_NO}(?:{words})\b", text)}


def wear(
    drawings: Mapping[str, Drawing], jewels: Mapping[str, str], body: str = "",
) -> dict[str, Drawing]:
    if not jewels:
        return dict(drawings)
    return dict(zip(drawings, spread(
        lambda pose: _with(drawings[pose], jewels, body), drawings), strict=True))


def _with(drawing: Drawing, jewels: Mapping[str, str], body: str) -> Drawing:
    if drawing.limbs is None or drawing.stuff is None:
        return drawing
    image = drawing.image.copy()
    y, x = np.mgrid[: image.shape[0], : image.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    if "earrings" in jewels:
        _earring(drawing, image, x, y, jewels["earrings"], body)
    if "bracelets" in jewels:
        for side in "rl":
            _bracelet(drawing, image, x, y, jewels["bracelets"], side)
    if "knuckles" in jewels:
        for side in "rl":
            _knuckles(drawing, image, x, y, jewels["knuckles"], side)
    if "rings" in jewels:
        for side in "rl":
            _ring(drawing, image, x, y, jewels["rings"], side)
    return replace(drawing, image=image)


def _lay(image: np.ndarray, cover: np.ndarray, colour: str, light: np.ndarray | float = 1.0) -> None:
    """Colour goes on softly at the edge, and only where there already is a drawing."""
    base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    tone = np.clip(base * np.asarray(light, np.float32)[..., None], 0, 255)
    share = (np.clip(cover, 0, 1) * (image[..., 3] > 0))[..., None]
    image[..., :3] = (image[..., :3] * (1 - share) + tone * share).round().astype(np.uint8)


def _earring(drawing: Drawing, image: np.ndarray, x: np.ndarray, y: np.ndarray, colour: str,
             body: str) -> None:
    at = drawing.joints
    ears = [at[k][:2] for k in ("ear_r", "ear_l") if k in at]
    if len(ears) != 1:  # with two of them the head shows its back or its front
        return
    ear, nose = ears[0], at["nose"][:2]
    ahead = (nose - ear) / max(float(np.hypot(*(nose - ear))), 1e-6)
    down = np.array([ahead[1], -ahead[0]])
    if down[1] > 0 and ahead[0] < 0:
        down = -down
    drop, back = _LOBE.get(body, _LOBE[""])
    lobe = ear + down * drop - ahead * back
    assert drawing.limbs is not None and drawing.stuff is not None
    here = np.hypot(x - lobe[0], y - lobe[1]) < 0.008
    hidden = np.isin(drawing.limbs, _ARMS) | (image[..., 3] < 128)
    if not here.any() or hidden[here].mean() > 0.55:  # behind an arm
        return
    middle = lobe + np.array([0, -0.008])  # it hangs, however the head is turned
    away = np.hypot(x - middle[0], y - middle[1])
    pixel = drawing.scale
    ring = np.abs(away - 0.0085)
    _lay(image, (0.0046 - ring) * pixel + 0.5, "#2a1a12")
    _lay(image, (0.0025 - ring) * pixel + 0.5, colour, np.where(x < middle[0], 1.25, 0.95))


def _bracelet(drawing: Drawing, image: np.ndarray, x: np.ndarray, y: np.ndarray, colour: str,
              side: str) -> None:
    assert drawing.limbs is not None and drawing.stuff is not None
    elbow, wrist = (drawing.joints[f"{j}_{side}"][:2] for j in ("elbow", "wrist"))
    long = float(np.hypot(*(wrist - elbow)))
    if long < 0.05:  # it points at the viewer
        return
    way = (wrist - elbow) / long
    label = PARTS.index("arm_near" if side == near_side(drawing.joints) else "arm_far") + 1
    along = (x - wrist[0]) * way[0] + (y - wrist[1]) * way[1]
    across = (x - wrist[0]) * -way[1] + (y - wrist[1]) * way[0]
    arm = (drawing.limbs == label) & (image[..., 3] > 128) & (np.abs(across) < 0.05)
    arm &= drawing.stuff != MADE_OF.index("cloth")
    band = np.where(arm, 1.0, 0.0)
    bow = 0.25 * np.abs(across)  # it goes around the arm
    off = np.abs(along + 0.024 + bow)
    pixel = drawing.scale
    if (arm & (off < 0.008)).sum() < 0.00005 * pixel * pixel:
        return
    width = max(float(np.quantile(np.abs(across[arm & (off < 0.01)]), 0.95)), 0.01)
    round_ = 1.2 - 0.6 * np.clip(across / width * np.sign(way[0] or 1.0) * -1 * 0.5 + 0.5, 0, 1)
    round_ = np.where(np.abs(across / width - 0.35 * np.sign(way[0] or 1.0)) < 0.16, 1.45, round_)
    _lay(image, band * ((0.0105 - off) * pixel + 0.5), "#2a1a12")
    _lay(image, band * ((0.0078 - off) * pixel + 0.5), colour, round_)


def _knuckles(drawing: Drawing, image: np.ndarray, x: np.ndarray, y: np.ndarray, colour: str,
              side: str) -> None:
    """A bar of brass across the front of the fist, with a stud on each finger."""
    assert drawing.limbs is not None and drawing.stuff is not None
    elbow, wrist = (drawing.joints[f"{j}_{side}"][:2] for j in ("elbow", "wrist"))
    way = (wrist - elbow) / max(float(np.hypot(*(wrist - elbow))), 0.05)
    label = PARTS.index("arm_near" if side == near_side(drawing.joints) else "arm_far") + 1
    middle = wrist + way * 0.035
    along = (x - wrist[0]) * way[0] + (y - wrist[1]) * way[1]
    across = (x - wrist[0]) * -way[1] + (y - wrist[1]) * way[0]
    hand = (drawing.limbs == label) & (drawing.stuff == MADE_OF.index("skin")) & (image[..., 3] > 128)
    hand &= (np.hypot(x - middle[0], y - middle[1]) < 0.055) & (along > 0.005)
    if hand.sum() < 0.0006 * drawing.scale**2:  # hidden, or in a glove
        return
    end = float(np.quantile(along[hand], 0.8))
    slice_ = hand & (np.abs(along - end) < 0.008)
    if not slice_.any():
        return
    low, high = (float(v) for v in np.quantile(across[slice_], (0.03, 0.97)))
    stud = np.abs((across - low) / max(high - low, 0.01) * 3.6 % 1 - 0.5)
    cover, pixel = hand.astype(np.float32), drawing.scale
    half = 0.0075 + 0.003 * np.clip(1 - stud * 3, 0, 1)
    off = np.abs(along - end)
    _lay(image, cover * ((half + 0.0028 - off) * pixel + 0.5), "#2a1a12")
    _lay(image, cover * ((half - off) * pixel + 0.5), colour, np.where(stud < 0.22, 1.3, 0.85))


def _ring(drawing: Drawing, image: np.ndarray, x: np.ndarray, y: np.ndarray, colour: str,
          side: str) -> None:
    """A band around one finger with a stone on it, large enough to be seen in a game."""
    assert drawing.limbs is not None and drawing.stuff is not None
    elbow, wrist = (drawing.joints[f"{j}_{side}"][:2] for j in ("elbow", "wrist"))
    way = (wrist - elbow) / max(float(np.hypot(*(wrist - elbow))), 0.05)
    label = PARTS.index("arm_near" if side == near_side(drawing.joints) else "arm_far") + 1
    middle = wrist + way * 0.035
    along = (x - wrist[0]) * way[0] + (y - wrist[1]) * way[1]
    hand = (drawing.limbs == label) & (drawing.stuff == MADE_OF.index("skin")) & (image[..., 3] > 128)
    hand &= (np.hypot(x - middle[0], y - middle[1]) < 0.055) & (along > 0.005)
    if hand.sum() < 0.0006 * drawing.scale**2:  # hidden, or in a glove
        return
    across = (x - wrist[0]) * -way[1] + (y - wrist[1]) * way[0]
    end = float(np.quantile(along[hand], 0.72))
    slice_ = hand & (np.abs(along - end) < 0.006)
    if not slice_.any():
        return
    low, high = (float(v) for v in np.quantile(across[slice_], (0.05, 0.95)))
    top = high if way[0] >= 0 else low  # the back of the hand looks up
    centre = top + (low + high - 2 * top) * 0.28
    half = max(0.16 * (high - low), 0.0065)
    cover = hand.astype(np.float32)
    beside = np.abs(across - centre) - half
    pixel = drawing.scale
    _lay(image, cover * ((0.0056 - np.maximum(np.abs(along - end), beside + 0.0056)) * pixel + 0.5),
         "#2a1a12")
    _lay(image, cover * ((0.0034 - np.maximum(np.abs(along - end), beside + 0.0056)) * pixel + 0.5),
         colour, 1.1)
    stone = np.hypot(along - end, across - centre)
    _lay(image, cover * ((0.0058 - stone) * pixel + 0.5), "#2a1a12")
    _lay(image, cover * ((0.0040 - stone) * pixel + 0.5), "#e0405a", np.where(along < end, 1.0, 1.35))
