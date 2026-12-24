"""Things on a head that are drawn as shapes: horns, long ears, a crown, glasses, an eye patch, a halo.

Each one is laid on the key poses, turned with the face, so the in-between frames carry it along.
Lengths are in body heights, measured from the eye: ``ahead`` runs towards the nose, ``up`` to the crown.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.physique import plain

Point = tuple[float, float]
_HEAD = PARTS.index("head") + 1
_ARMS = [PARTS.index("arm_near") + 1, PARTS.index("arm_far") + 1]
_INK = (24, 20, 30)
_FINE = 4  # drawn this much larger, then reduced


@dataclass(frozen=True)
class Shape:
    outline: tuple[Point, ...]
    colour: str  # a colour, or "skin", "metal" or "trim" of the character
    light: float = 1.0
    behind: bool = False
    line: bool = False  # an open stroke of ink colour, such as the frame of glasses
    ink: bool = True


def _horn(at: Point, light: float, behind: bool) -> list[Shape]:
    """A horn that rises from the hairline and bends back over the head."""
    front = [(0.0, 0.0), (0.012, 0.02), (0.016, 0.042), (0.008, 0.066), (-0.012, 0.088)]
    back = [(-0.008, 0.064), (-0.008, 0.044), (-0.014, 0.026), (-0.022, 0.012)]
    move = [(x + at[0], y + at[1]) for x, y in [*front, *back]]
    dark = [(x + at[0], y + at[1]) for x, y in [
        (-0.022, 0.012), (-0.014, 0.026), (-0.008, 0.044), (-0.008, 0.064), (-0.012, 0.088),
        (-0.002, 0.064), (0.0, 0.042), (-0.004, 0.022), (-0.012, 0.004)]]
    rings = [Shape(tuple((x + at[0], y + at[1]) for x, y in ring), "bone", 0.45 * light, behind, True)
             for ring in ([(-0.013, 0.024), (0.0, 0.019), (0.0115, 0.0235)],
                          [(-0.008, 0.042), (0.003, 0.038), (0.0145, 0.041)])]
    return [Shape(tuple(move), "bone", light, behind),
            Shape(tuple(dark), "bone", 0.62 * light, behind, ink=False), *rings]


GEAR: dict[str, tuple[str, str, list[Shape]]] = {
    "chifres": ("Chifres", r"chifres?|chifrud[oa]|horns?|horned", [
        *_horn((0.022, 0.034), 0.72, True), *_horn((-0.014, 0.036), 1.0, False)]),
    "orelhas": ("Orelhas pontudas", r"orelhas? (?:pontudas?|de elfo|compridas?)|pointy ears|elf[oa]?s?|"
                r"elven|goblins?|duendes?", [
        Shape(((-0.036, 0.010), (-0.05, 0.030), (-0.108, 0.052), (-0.074, 0.004),
               (-0.048, -0.022)), "skin"),
        Shape(((-0.048, 0.008), (-0.06, 0.022), (-0.094, 0.043), (-0.068, 0.006)), "skin", 0.72,
              ink=False)]),
    "coroa": ("Coroa", r"coroas?|crown|reis?|rainhas?|king|queen", [
        Shape(((-0.082, 0.052), (-0.092, 0.108), (-0.068, 0.084), (-0.054, 0.122), (-0.036, 0.088),
               (-0.014, 0.122), (-0.002, 0.084), (0.022, 0.104), (0.020, 0.050),
               (-0.03, 0.042)), "gold"),
        Shape(((-0.082, 0.052), (-0.084, 0.064), (-0.03, 0.054), (0.021, 0.062), (0.020, 0.050),
               (-0.03, 0.042)), "gold", 0.68, ink=False)]),
    "elmo": ("Elmo", r"elmos?|capacetes?|helmets?|cavaleir[oa]s?|knights?|viking\w*|gladiador\w*", [
        Shape(((-0.04, 0.112), (-0.072, 0.142), (-0.118, 0.138), (-0.15, 0.1), (-0.165, 0.04),
               (-0.142, 0.012), (-0.128, 0.05), (-0.1, 0.09)), "trim"),
        Shape(((-0.118, 0.138), (-0.15, 0.1), (-0.165, 0.04), (-0.142, 0.012), (-0.14, 0.05),
               (-0.122, 0.095)), "trim", 0.7, ink=False),
        Shape(((0.036, 0.02), (0.034, 0.052), (0.012, 0.088), (-0.026, 0.108), (-0.066, 0.108),
               (-0.102, 0.086), (-0.122, 0.044), (-0.122, -0.012), (-0.108, -0.056), (-0.07, -0.062),
               (-0.03, -0.054), (-0.014, -0.034), (-0.034, -0.022), (-0.042, 0.006), (-0.036, 0.022)),
              "metal"),
        Shape(((-0.066, 0.108), (-0.102, 0.086), (-0.122, 0.044), (-0.122, -0.012), (-0.108, -0.056),
               (-0.078, -0.06), (-0.088, -0.01), (-0.088, 0.05)), "metal", 0.72, ink=False),
        Shape(((0.0, 0.082), (-0.026, 0.098), (-0.042, 0.096), (-0.016, 0.07), (-0.004, 0.05),
               (0.012, 0.05)), "metal", 1.2, ink=False),
        Shape(((0.038, 0.02), (0.038, 0.038), (-0.036, 0.042), (-0.12, 0.034), (-0.121, 0.016),
               (-0.036, 0.022)), "metal", 0.84),
        Shape(((0.038, 0.03), (0.026, 0.02), (0.028, -0.008), (0.038, -0.012)), "metal", 0.9)]),
    "oculos": ("Óculos", r"oculos|glasses|goggles|sunglasses", [
        Shape(((-0.02, 0.011), (0.017, 0.011), (0.013, -0.013), (-0.013, -0.013)), "glass"),
        Shape(((-0.012, 0.007), (-0.002, 0.007), (-0.008, -0.007), (-0.013, -0.004)), "glass", 2.2,
              ink=False),
        Shape(((-0.02, 0.008), (-0.062, 0.006)), "ink", line=True)]),
    "tapa_olho": ("Tapa-olho", r"tapa.olho|eye ?patch|pirat[ae]s?", [
        Shape(((-0.017, 0.012), (0.012, 0.012), (0.012, -0.004), (-0.002, -0.017),
               (-0.015, -0.006)), "ink"),
        Shape(((0.012, 0.012), (0.026, 0.024)), "ink", line=True),
        Shape(((-0.017, 0.010), (-0.066, 0.024)), "ink", line=True)]),
}
# From the nose joint to the painted eye of each body, ahead and up, in body heights.
_EYES = {"": (-0.029, 0.0155), "feminino": (-0.035, 0.015), "gigante": (-0.011, 0.0225)}
_ON_THE_FACE = {"oculos", "tapa_olho"}
_BACKS = {"spin_2", "spin_4"}  # a face that is not found there is on the other side
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_COLOURS = {"bone": "#e8dcc0", "gold": "#e6b43c", "glass": "#2c3a4e", "ink": "#22202a"}


def gear_of(prompt: str, but: Collection[str] = ()) -> list[str]:
    """The pieces that a text asks for. An elf has long ears and a king has a crown."""
    text = plain(prompt)
    return [name for name, (_, words, _) in GEAR.items()
            if name not in but and re.search(rf"\b(?:{words})\b", text)
            and not re.search(rf"{_NO}(?:{words})\b", text)]


def wear(
    drawings: Mapping[str, Drawing], names: Collection[str], materials: Mapping[str, str],
    body: str = "",
) -> dict[str, Drawing]:
    """Every pose with these pieces on its head. ``body`` tells where the eye of that face is."""
    shapes = [s for name in names for s in GEAR[name][2]]
    if not shapes:
        return dict(drawings)
    colours = {**_COLOURS, "skin": materials["skin"], "metal": materials.get("armor", "#a9b4c6"),
               "trim": materials["cape"]}
    round_the_head = [s for name in names if name not in _ON_THE_FACE for s in GEAR[name][2]]
    return {pose: _with(drawing, round_the_head if looks_away(drawing) else shapes, colours, body,
                        pose) for pose, drawing in drawings.items()}


def looks_away(drawing: Drawing) -> bool:
    """Only hair where the face would be."""
    if drawing.stuff is None or drawing.limbs is None:
        return False
    y, x = np.mgrid[: drawing.limbs.shape[0], : drawing.limbs.shape[1]]
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    nose = drawing.joints["nose"]
    face = (drawing.limbs == _HEAD) & (np.hypot(x - nose[0], y - nose[1]) < 0.03)
    return bool(face.any()) and float((drawing.stuff[face] == MADE_OF.index("hair")).mean()) > 0.8


def eye_of(drawing: Drawing, body: str = "", pose: str = "") -> tuple[np.ndarray, np.ndarray] | None:
    """Where the eye is painted, in body heights, and the way that the face looks."""
    if drawing.stuff is None or drawing.limbs is None:
        return None
    at = drawing.joints
    ears = [at[k][:2] for k in ("ear_r", "ear_l") if k in at]
    if not ears:
        return None
    nose, ear = at["nose"][:2], np.asarray(sum(ears) / len(ears))
    ahead = (nose - ear) / max(float(np.hypot(*(nose - ear))), 1e-6)
    away = _EYES.get(body, _EYES[""])
    guess = nose + ahead * away[0] + up_of(ahead) * away[1]
    y, x = np.mgrid[: drawing.limbs.shape[0], : drawing.limbs.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / drawing.scale, (drawing.ground[1] - y) / drawing.scale
    white = (drawing.limbs == _HEAD) & (drawing.stuff == 0) & (
        drawing.image[..., :3].min(-1) > 165) & (drawing.image[..., 3] > 200)
    around = [(guess, 0.018), (guess, 0.05), (nose, 0.07)]
    for spot, reach in around[:1] if body == "gigante" else around:  # his brows are white too
        near = white & (np.hypot(x - spot[0], y - spot[1]) < reach)
        if near.sum() >= 6:
            return np.array([np.median(x[near]), np.median(y[near])]), ahead
    return None if pose in _BACKS else (guess, ahead)


def up_of(ahead: np.ndarray) -> np.ndarray:
    sign = 1.0 if ahead[0] >= 0 else -1.0
    return np.array([-sign * float(ahead[1]), sign * float(ahead[0])])


def _with(
    drawing: Drawing, shapes: list[Shape], colours: Mapping[str, str], body: str, pose: str,
) -> Drawing:
    seen = eye_of(drawing, body, pose) if shapes else None
    if seen is None:  # the back of a head
        return drawing
    eye, ahead = seen
    assert drawing.limbs is not None and drawing.stuff is not None
    up = up_of(ahead)
    margin = round(0.2 * drawing.scale)
    pad = ((margin, margin), (margin, margin))
    image, limbs, stuff = (np.pad(drawing.image, (*pad, (0, 0))), np.pad(drawing.limbs, pad),
                           np.pad(drawing.stuff, pad))
    ground = (drawing.ground[0] + margin, drawing.ground[1] + margin)
    middle = (ground[0] + eye[0] * drawing.scale, ground[1] - eye[1] * drawing.scale)
    reach = round(0.2 * drawing.scale)
    x0, y0 = max(int(middle[0]) - reach, 0), max(int(middle[1]) - reach, 0)
    x1, y1 = min(x0 + 2 * reach, image.shape[1]), min(y0 + 2 * reach, image.shape[0])

    def spot(point: Point) -> Point:
        at = eye + ahead * point[0] + up * point[1]
        return ((ground[0] + float(at[0]) * drawing.scale - x0) * _FINE,
                (ground[1] - float(at[1]) * drawing.scale - y0) * _FINE)

    window = image[y0:y1, x0:x1].astype(np.float32)
    arms = np.isin(limbs[y0:y1, x0:x1], _ARMS) & (window[..., 3] > 0)
    new = np.zeros(arms.shape, bool)
    for behind in (True, False):
        layer = Image.new("RGBA", ((x1 - x0) * _FINE, (y1 - y0) * _FINE))
        pen = ImageDraw.Draw(layer)
        width = max(2, round(0.0042 * drawing.scale * _FINE))
        for shape in shapes:
            if shape.behind is not behind:
                continue
            base = colours[shape.colour]
            tone = tuple(min(255, round(int(base[i:i + 2], 16) * shape.light)) for i in (1, 3, 5))
            points = [spot(p) for p in shape.outline]
            if shape.line:
                pen.line(points, fill=(*tone, 255), width=width, joint="curve")
                continue
            pen.polygon(points, fill=(*tone, 255))
            if shape.ink:
                pen.line([*points, points[0], points[1]], fill=(*_INK, 255), width=width, joint="curve")
        art = np.asarray(layer.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)).astype(np.float32)
        over = art[..., 3:] / 255 * ~arms[..., None]
        under = window[..., 3:] / 255
        if behind:
            over = over * (1 - under)
        total = over + under * (1 - over)
        rgb = (art[..., :3] * over + window[..., :3] * under * (1 - over)) / np.maximum(total, 1e-6)
        window = np.dstack([rgb, total * 255])
        new |= over[..., 0] > 0.5
    image[y0:y1, x0:x1] = window.round().clip(0, 255).astype(np.uint8)
    limbs[y0:y1, x0:x1][new], stuff[y0:y1, x0:x1][new] = _HEAD, 0
    ys, xs = np.nonzero(image[..., 3])
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return replace(drawing, image=image[top:bottom, left:right], limbs=limbs[top:bottom, left:right],
                   stuff=stuff[top:bottom, left:right], ground=(ground[0] - left, ground[1] - top))
