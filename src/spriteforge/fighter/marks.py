"""What is drawn on the skin of a painted fighter: a beard, a moustache, a scar over the eye, tattoos.

A beard follows the drawn jaw, so it fits every face. A tattoo is a pattern in the frame of the upper
arm: it turns with the arm and an arm that a clip bends takes it along.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import replace

import numpy as np

from spriteforge.domain.prompt import read_colors
from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.headgear import eye_of, looks_away, up_of
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import odd, shrink
from spriteforge.fighter.physique import plain
from spriteforge.pixel.color import parse_hex

MARKS: dict[str, tuple[str, str]] = {
    "barba": ("Barba", r"barba|barbud[oa]s?|barbas|beard(?:ed)?"),
    "bigode": ("Bigode", r"bigodes?|bigodud[oa]|mou?stache"),
    "cicatriz": ("Cicatriz no rosto", r"cicatriz(?:es)?|scars?|scarred"),
    "tatuagem": ("Tatuagem nos braços", r"tatua\w+|tattoos?|tattooed"),
}
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_SKIN, _HAIR = MADE_OF.index("skin"), MADE_OF.index("hair")
_HEAD, _NEAR, _FAR = (PARTS.index(p) + 1 for p in ("head", "arm_near", "arm_far"))
_INK = np.array([24, 20, 30], np.float32)
# Ahead of the eye and up from it, in body heights: where the skin ends and the beard begins.
_CHEEK = ((-0.080, 0.012), (-0.062, 0.0), (-0.050, -0.026), (-0.030, -0.040), (-0.014, -0.034),
          (-0.002, -0.026), (0.03, -0.024))
_BEARDED = {"baixinho", "gigante"}  # painted with one; the other heads of baixinho have none


def asked(prompt: str, body: str = "", head: str | None = None) -> list[str]:
    bearded = body in _BEARDED and not (head and body == "baixinho")
    text = plain(prompt)
    return [name for name, (_, words) in MARKS.items()
            if re.search(rf"\b(?:{words})\b", text) and not re.search(rf"{_NO}(?:{words})\b", text)
            and not (name in ("barba", "bigode") and bearded)]


def eyes(drawings: Mapping[str, Drawing], colour: str, body: str = "") -> dict[str, Drawing]:
    """Every pose with an iris of this colour. The white behind it and the lashes stay."""
    base = np.array(parse_hex(colour), np.float32)
    return {pose: drawing if looks_away(drawing, body, pose) else _eyed(drawing, base)
            for pose, drawing in drawings.items()}


def _eyed(drawing: Drawing, base: np.ndarray) -> Drawing:
    image, at = drawing.image.copy(), drawing.joints
    y, x = np.mgrid[: image.shape[0], : image.shape[1]]
    ahead = 1 if at["nose"][0] > at["neck"][0] else -1
    rgb = image[..., :3].astype(np.float32)
    # the white of an eye and its iris are paler or colder than any skin
    cold = (image[..., 3] > 200) & (rgb[..., 2] > 0.88 * rgb[..., 0]) & (rgb.max(-1) > 90)
    for name in ("eye_r", "eye_l"):
        if name not in at:
            continue
        cx = drawing.ground[0] + at[name][0] * drawing.scale
        cy = drawing.ground[1] - at[name][1] * drawing.scale
        eye = cold & (np.hypot(x - cx, (y - cy) * 1.3) < 0.026 * drawing.scale)
        if eye.sum() < 6:
            continue
        way = x * ahead
        iris = eye & (way > np.quantile(way[eye], 0.42))
        light = np.clip(rgb[iris].max(-1, keepdims=True) / 215, 0.45, 1.1)
        image[iris, :3] = (base * light).clip(0, 255).round()
        break  # the nearer one; the other is hardly seen from the side
    return replace(drawing, image=image)


def beard_colour(prompt: str, hair: str) -> str:
    """The colour that the text gives to the beard, or the one of the hair."""
    text = re.sub(r"\b(?:cabelos?|hair)\b", "escudo", plain(prompt))
    words = "|".join(MARKS[name][1] for name in ("barba", "bigode"))
    return read_colors(re.sub(rf"\b(?:{words})\b", "cabelo", text))[0].get("hair") or hair


def wear(drawings: Mapping[str, Drawing], names: Collection[str], hair: str,
         body: str = "") -> dict[str, Drawing]:
    """Every pose with these marks. ``hair`` is the colour of the beard."""
    out = {}
    for pose, drawing in drawings.items():
        if drawing.stuff is not None and drawing.limbs is not None:
            if "tatuagem" in names:
                drawing = _tattooed(drawing)
            if {"barba", "bigode", "cicatriz"} & set(names) and not looks_away(
                    drawing, body, pose):
                drawing = _faced(drawing, names, hair, body, pose)
        out[pose] = drawing
    return out


def _tone(colour: str) -> np.ndarray:
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def _faced(drawing: Drawing, names: Collection[str], hair: str, body: str, pose: str) -> Drawing:
    seen = eye_of(drawing, body, pose)
    if seen is None:
        return drawing
    assert drawing.stuff is not None and drawing.limbs is not None
    eye, ahead = seen
    up = up_of(ahead)
    y, x = np.mgrid[: drawing.limbs.shape[0], : drawing.limbs.shape[1]].astype(np.float32)
    x = (x - drawing.ground[0]) / drawing.scale - float(eye[0])
    y = (drawing.ground[1] - y) / drawing.scale - float(eye[1])
    on, over = x * ahead[0] + y * ahead[1], x * up[0] + y * up[1]
    image, stuff = drawing.image.astype(np.float32), drawing.stuff.copy()
    face = (drawing.limbs == _HEAD) & (drawing.image[..., 3] > 128)
    skin = face & (stuff == _SKIN)
    if "cicatriz" in names:
        middle = -0.004 - 0.16 * over
        cut = skin & (np.abs(on - middle) < 0.0030) & (over > -0.034) & (over < 0.034)
        aside = on - middle
        for at in (-0.022, 0.024):
            cut |= skin & (np.abs(over - at - 0.4 * aside) < 0.0018) & (np.abs(aside) < 0.008)
        image[cut, :3] = image[cut, :3] * np.array([0.72, 0.42, 0.40], np.float32)
    if {"barba", "bigode"} & set(names):
        edge = np.interp(on, *np.array(_CHEEK, np.float32).T)
        below = (over < edge) & (on > -0.066) & (np.hypot(on, over) < 0.12)
        lips = np.abs(over + 0.047 - 0.1 * on)
        mouth = (lips < 0.0017) & (on > -0.008) & skin
        if "barba" in names:
            hairy = below & face & (over > -0.105)
        else:
            hairy = face & (over < edge) & (over > -0.043 - 0.35 * np.abs(on)) & (on > -0.030)
        hairy &= (stuff == _SKIN) | (stuff == 0)
        if hairy.sum() >= 30:
            wave = 0.0035 * np.sin(on * 420) + 0.0025 * np.sin(on * 910 + 1)
            tone = _tone(hair)
            bright = np.where(over < edge - 0.030 + 2 * wave, 0.62, 0.86) if "barba" in names else 0.8
            strand = np.abs(np.sin(on * 260 + over * 120)) < 0.10
            shade = np.where(strand, 0.7, 1.0) * bright
            inner = shrink(np.pad(hairy, 4), odd(0.007 * drawing.scale))[4:-4, 4:-4]
            image[hairy, :3] = (tone * np.broadcast_to(shade, hairy.shape)[..., None])[hairy]
            rim = hairy & ~inner & (over < edge - 0.004)
            image[rim, :3] = image[rim, :3] * 0.3 + _INK * 0.7
            stuff[hairy] = _HAIR
            image[mouth, :3] = image[mouth, :3] * 0.25 + _INK * 0.5
    return replace(drawing, image=image.round().clip(0, 255).astype(np.uint8), stuff=stuff)


def _tattooed(drawing: Drawing) -> Drawing:
    """Two rings with thorns around the upper arm and a mark that comes down from the shoulder."""
    assert drawing.stuff is not None and drawing.limbs is not None
    y, x = np.mgrid[: drawing.limbs.shape[0], : drawing.limbs.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    image = drawing.image.astype(np.float32)
    for limb in (_NEAR, _FAR):
        skin = (drawing.limbs == limb) & (drawing.stuff == _SKIN) & (drawing.image[..., 3] > 128)
        if skin.sum() < 60:
            continue
        side = min("rl", key=lambda s: _far_from(drawing, skin, x, y, s))
        shoulder, elbow = (drawing.joints[f"{n}_{side}"][:2] for n in ("shoulder", "elbow"))
        bone = elbow - shoulder
        long = float(np.hypot(*bone))
        if long < 0.05:  # it points at the viewer
            continue
        along = ((x - shoulder[0]) * bone[0] + (y - shoulder[1]) * bone[1]) / long**2
        beside = ((x - shoulder[0]) * bone[1] - (y - shoulder[1]) * bone[0]) / long
        wrist = drawing.joints[f"wrist_{side}"][:2]
        near = skin & (along > -0.3) & (along < 1.0) & (  # a fist before the shoulder has none
            _way(x, y, shoulder, elbow) < _way(x, y, elbow, wrist))
        if near.sum() < 40:
            continue
        belly = near & (along > 0.25) & (along < 0.75)
        left, right = np.quantile(beside[belly if belly.sum() > 20 else near], (0.03, 0.97))
        half = max(float(right - left) / 2, 0.01)
        turn = (beside - float(left + right) / 2) / half  # -1 to 1 from one edge of the arm to the other
        bow = along + 0.07 * turn**2  # a ring around a round arm
        tooth = np.abs((turn * 2.5) % 1 - 0.5) * 2
        inked = (np.abs(bow - 0.66) < 0.035) | ((bow <= 0.60) & (bow > 0.60 - 0.15 * tooth))
        blade = np.abs(turn - 0.55 * np.sin(bow * 9)) < 0.30 * np.clip((bow + 0.12) * 2.2, 0, 1)
        inked |= blade & (bow > -0.12) & (bow < 0.36)
        inked &= near & (np.abs(turn) < 1.05)
        image[inked, :3] = image[inked, :3] * np.array([0.27, 0.30, 0.40], np.float32)
    return replace(drawing, image=image.round().clip(0, 255).astype(np.uint8))


def _way(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How far each point is from the line between two joints."""
    d = b - a
    t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / max(float(d @ d), 1e-9), 0, 1)
    return np.asarray(np.hypot(x - a[0] - t * d[0], y - a[1] - t * d[1]))


def _far_from(drawing: Drawing, skin: np.ndarray, x: np.ndarray, y: np.ndarray, side: str) -> float:
    a, b, c = (drawing.joints[f"{n}_{side}"][:2] for n in ("shoulder", "elbow", "wrist"))
    return float(np.minimum(_way(x[skin], y[skin], a, b), _way(x[skin], y[skin], b, c)).mean())
