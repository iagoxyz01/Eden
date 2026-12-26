"""Shorts: the trousers end above the knee and the lower legs are drawn bare.

Every painted fighter wears wide trousers, so the shin and the calf are drawn along the line from the
knee to the ankle of each pose, in the light of the skin of that drawing. The foot stays the painted one.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS, largest
from spriteforge.fighter.masks import grow, odd, shrink
from spriteforge.fighter.physique import PHYSIQUES, plain
from spriteforge.validation.defects import pieces

WORDS = (r"shorts?|bermudas?|calcao|calcoes|boxeador[ae]?s?|boxers?|pugilistas?|kickboxers?|muay ?thai|"
         r"lutador\w* de boxe|jogador[ae]?s? de (?:futebol|basquete|volei)|surfistas?|"
         r"(?:soccer|basketball) players?")
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_LEGS = PARTS.index("legs") + 1
_FINE = 4
_WIDE = {"feminino": 0.88, "gigante": 1.3, "pesado": 1.36, "baixinho": 1.0, "crianca": 1.0, "alto": 0.92,
         "robo": 1.0, "esqueleto": 0.45, "golem": 1.4, "gorila": 1.15, "leao": 1.1, "crocodilo": 1.1,
         "demonio": 1.1, "dragao": 1.1, "lobo": 0.9}
_BEASTS = frozenset(n for n, p in PHYSIQUES.items() if p.creature)
_ROLLED = {"gorila": ("tuck", "crouch")}
# From the knee to the ankle: the shin in front and the calf behind, in body heights.
_SHARE = (-0.2, -0.17, -0.12, 0.0, 0.12, 0.3, 0.5, 0.72, 0.9, 1.0, 1.1)
_SHIN = (0.0, 0.02, 0.031, 0.035, 0.033, 0.032, 0.029, 0.024, 0.021, 0.021, 0.021)
_CALF = (0.0, 0.018, 0.028, 0.031, 0.038, 0.048, 0.044, 0.030, 0.022, 0.023, 0.023)
_CUT = 0.06  # the hem, as a share of the shin
_SHAFT = 0.4  # and the top of a tall boot
_FOLD = 0.6  # the distance from hip to ankle under which a leg kneels, as a share of its length


def asked(prompt: str) -> bool:
    text = plain(prompt)
    return bool(re.search(rf"\b(?:{WORDS})\b", text)) and not re.search(
        rf"{_NO}(?:{WORDS})\b", text) and not long_trousers(prompt)


def long_trousers(prompt: str) -> bool:
    return bool(re.search(r"\bcalcas?\b|\b(?:pants|trousers)\b", plain(prompt)))


def wear(drawings: Mapping[str, Drawing], skin: str | None, body: str = "") -> dict[str, Drawing]:
    """Every pose with bare shins. Shoes, if any, are already on.

    Without ``skin`` the shins of a creature or a robot take the colour of its feet.
    """
    if skin is None:
        drawings = {pose: _with_feet(d) for pose, d in drawings.items()}
        skin = _tone_of_feet(drawings.get("idle") or next(iter(drawings.values())))
        rolled = _ROLLED.get(body, ("tuck",))  # the knees lie before the chest, where no shin shows
        return {pose: d if pose in rolled else _cut(d, skin, body) for pose, d in drawings.items()}
    return {pose: _cut(d, skin, body) for pose, d in drawings.items()}


def _has_foot(drawing: Drawing, side: str) -> bool:
    assert drawing.stuff is not None
    x, y = drawing.joints[f"ankle_{side}"][:2]
    feet = np.argwhere((drawing.limbs == _LEGS) & (drawing.stuff == MADE_OF.index("skin")))
    away = np.hypot(feet[:, 1] - drawing.ground[0] - x * drawing.scale,
                    feet[:, 0] - drawing.ground[1] + y * drawing.scale)
    return bool((away < 0.2 * drawing.scale).sum() > 60)


def _with_feet(drawing: Drawing) -> Drawing:
    """Paws and metal feet marked as skin, which the maps of creatures do not do."""
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    feet = (drawing.limbs == _LEGS) & (drawing.image[..., 3] > 128) & np.isin(
        drawing.stuff, [MADE_OF.index(m) for m in ("other", "hair", "wraps")])
    feet &= ~grow(drawing.stuff == MADE_OF.index("cloth"), 3)
    if not feet.any():
        return drawing
    light = drawing.image[..., :3].max(-1)
    dark = min(34.0, 0.55 * float(np.median(light[feet])))  # the foot of a gorilla is nearly ink
    feet = shrink(grow(feet & (light > dark), 5), 5) & feet
    stuff = drawing.stuff.copy()
    stuff[feet & largest(feet, 0.06)] = MADE_OF.index("skin")
    return replace(drawing, stuff=stuff)


def feet_tone(drawings: Mapping[str, Drawing]) -> str:
    """The colour of the hide of a creature, or of a metal foot."""
    return _tone_of_feet(_with_feet(drawings.get("idle") or next(iter(drawings.values()))))


def _tone_of_feet(drawing: Drawing) -> str:
    if drawing.stuff is None or drawing.limbs is None:
        return "#808080"
    tones = drawing.image[(drawing.limbs == _LEGS) & (drawing.stuff == MADE_OF.index("skin"))][:, :3]
    if not len(tones):
        return "#808080"
    light = tones.max(-1)
    r, g, b = np.median(tones[light >= np.quantile(light, 0.5)], 0).round().astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def tall_boots(drawings: Mapping[str, Drawing], colour: str, body: str = "") -> dict[str, Drawing]:
    """Every pose with the trousers tucked into the shaft of the boots, which are already on the feet."""
    return {pose: _cut(d, colour, body, _SHAFT, 1.12) for pose, d in drawings.items()}


def _cut(drawing: Drawing, skin: str, body: str, start: float = _CUT, fit: float = 1.0) -> Drawing:
    if drawing.stuff is None or drawing.limbs is None:
        return drawing
    # the trousers of a kneeling leg cover its boot down to the foot
    folded = {s for s in "rl" if start == _SHAFT and _folded(drawing, s)}
    if body in _BEASTS:  # a leg whose foot nobody drew goes away from the viewer
        folded |= {s for s in "rl" if not _has_foot(drawing, s)}
    if len(folded) == 2:
        return drawing
    scale, at = drawing.scale, drawing.joints
    h, w = drawing.limbs.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y = (x - drawing.ground[0]) / scale, (drawing.ground[1] - y) / scale

    def along(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        way = b - a
        share = ((x - a[0]) * way[0] + (y - a[1]) * way[1]) / max(float(way @ way), 1e-6)
        near = np.clip(share, 0, 1)
        return share, np.hypot(x - a[0] - near * way[0], y - a[1] - near * way[1])

    spots = {s: [at[f"{j}_{s}"][:2] for j in ("hip", "knee", "ankle")] for s in "rl"}
    shins = {s: along(k, a) for s, (_, k, a) in spots.items()}
    thighs = [along(hip, k)[1] for hip, k, _ in spots.values()]
    first = np.minimum(shins["r"][1], shins["l"][1])
    belt = drawing.stuff == MADE_OF.index("belt")
    cloth = drawing.stuff == MADE_OF.index("cloth")
    ink = (drawing.stuff == 0) & ~grow(belt, 9)
    share = np.where(shins["r"][1] <= shins["l"][1], shins["r"][0], shins["l"][0])
    gone = (drawing.limbs == _LEGS) & (cloth | ink) & (share > start) & (
        first < np.minimum(*thighs) * 1.05)
    gone |= (cloth | ink & np.isin(drawing.limbs, (0, _LEGS))) & (
        share > 0.45) & (first < 0.12) & (np.minimum(*thighs) > 0.12)  # the wide end of a trouser leg
    nearest = np.minimum(shins["r"][1] / 0.05 + 9 * (shins["r"][0] < 0.55),
                         shins["l"][1] / 0.05 + 9 * (shins["l"][0] < 0.55))
    gone |= (drawing.limbs == _LEGS) & (cloth | ink) & (nearest < 1)  # the hem of a bent leg
    feet = (drawing.limbs == _LEGS) & (drawing.stuff == MADE_OF.index("skin"))
    gone &= ~(ink & grow(feet, 7) & ~grow(cloth, 5))  # the outline of the foot
    # The cuff of a shoe followed the wide trousers: what stands off the ankle goes with them.
    thin = feet & ~grow(shrink(feet, 11), 11)
    gone |= thin & (share > 0.3) & (share < 0.96) & (first > 0.02) & (first < 0.09)
    for side in folded:
        gone &= shins[side][1] > shins["l" if side == "r" else "r"][1]
        foot = spots[side][2]
        gone &= np.hypot(x - foot[0], y - foot[1]) > 0.11
    if body not in _BEASTS and start == _CUT and any(_folded(drawing, s) for s in "rl"):
        for side in "rl":  # the thighs of someone who kneels lie close to the shins, and stay
            part, off = along(*spots[side][:2])
            gone &= ~(cloth & (off < 0.055) & (part < 0.92) & (part > -0.1))
    if gone.sum() < 60:
        return drawing
    rest = (cloth | ink & ~grow(feet, 9)) & (drawing.limbs == _LEGS) & ~gone & (
        drawing.image[..., 3] > 0)
    wide = odd(max(25, 0.05 * scale))
    whole = largest(_round(grow(shrink(rest, wide), wide)), 0.25)  # no strip that hangs over a bent leg
    gone |= rest & ~whole & (np.maximum(shins["r"][0], shins["l"][0]) > 0.3) & (first < 0.12)
    if body in _BEASTS:
        left = cloth & (drawing.limbs == _LEGS) & ~gone & (drawing.image[..., 3] > 0)
        gone |= grow(_discs(left), 7) & (cloth | ink) & (drawing.limbs == _LEGS)
    image = drawing.image.copy()
    image[gone] = 0
    kept = cloth & (drawing.limbs == _LEGS) & ~gone & (image[..., 3] > 0)
    hem = kept & grow(gone, 5)
    image[hem, :3] = (image[hem, :3] * 0.3).astype(np.uint8)
    base = np.array([int(skin[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    behind = np.zeros((h, w, 4), np.float32)
    depth = {s: float(at[f"knee_{s}"][2] + at[f"ankle_{s}"][2]) if len(at[f"knee_{s}"]) > 2 else 0.0
             for s in "rl"}
    free = feet.copy()  # each leg ends in a foot of its own
    for side in sorted("rl", key=lambda s: float(
            np.where(feet, np.hypot(x - spots[s][2][0], y - spots[s][2][1]), 9.0).min())):
        ankle = _top_of_foot(free, spots[side][2], x, y)
        free &= np.hypot(x - ankle[0], y - ankle[1]) > 0.13
        spots[side][2] = ankle
    order = sorted("rl", key=lambda s: depth[s])
    hidden = _hidden_foot(drawing, feet, x, y) if body not in _BEASTS and start == _CUT else None
    if hidden:
        image[feet & (np.hypot(x - at[f"ankle_{hidden}"][0], y - at[f"ankle_{hidden}"][1]) < 0.2)
              & ~_near(feet, at[f"ankle_{'l' if hidden == 'r' else 'r'}"][:2], x, y)] = 0
        spots[hidden][2] = at[f"ankle_{hidden}"][:2].copy()
        spots[hidden][2][1] = -(drawing.image.shape[0] - drawing.ground[1]) / scale + 0.05
    for side in order:
        if side in folded:
            continue
        _, knee, ankle = spots[side]
        tone = 1.0 if side == order[1] else 0.8
        leg = _shin(drawing, knee, ankle, base * tone, _WIDE.get(body, 1.0) * fit,
                    body == "robo")
        bare = _off_the_hem(image[..., 3] > 128, spots[side][0], knee, scale, drawing.ground)
        if bare is not None:  # the trousers end before the knee, so some of the thigh shows
            thigh = _shin(drawing, bare, knee, base * tone, _WIDE.get(body, 1.0) * fit * 1.15)
            leg = np.where(thigh[..., 3:] > leg[..., 3:], thigh, leg)
        if side == hidden:
            other = _tone_of_feet(drawing)  # it may wear a shoe
            sole = np.array([int(other[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
            foot = _foot(drawing, ankle, sole * tone, _WIDE.get(body, 1.0) * fit)
            leg = np.where(foot[..., 3:] > 0, foot, leg)
        over = leg[..., 3:] / 255
        behind = np.dstack([leg[..., :3] * over + behind[..., :3] * (1 - over),
                            np.maximum(leg[..., 3], behind[..., 3])])
    top = image[..., 3:].astype(np.float32) / 255
    alpha = top[..., 0] * 255 + behind[..., 3] * (1 - top[..., 0])
    rgb = image[..., :3] * top + behind[..., :3] * (1 - top)
    made = np.dstack([rgb, alpha]).round().clip(0, 255).astype(np.uint8)
    new = (behind[..., 3] > 128) & (image[..., 3] < 128)
    stuff, limbs = drawing.stuff.copy(), drawing.limbs.copy()
    stuff[gone], limbs[gone] = 0, 0
    stuff[new], limbs[new] = MADE_OF.index("skin"), _LEGS
    made[~largest(made[..., 3] > 0, 0.01)] = 0  # scraps of cloth that hung from nothing
    return replace(drawing, image=made, stuff=stuff, limbs=limbs)


def _near(feet: np.ndarray, ankle: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.asarray(feet & (np.hypot(x - ankle[0], y - ankle[1]) < 0.13))


def _hidden_foot(
    drawing: Drawing, feet: np.ndarray, x: np.ndarray, y: np.ndarray,
) -> str | None:
    """The side of the foot on the floor that wide trousers hid, when the other one is there."""
    at = drawing.joints
    near = {s: _near(feet, at[f"ankle_{s}"][:2], x, y) for s in "rl"}
    size = {s: int(m.sum()) for s, m in near.items()}
    side, other = sorted("rl", key=lambda s: size[s])
    down = at[f"knee_{side}"][:2] - at[f"ankle_{side}"][:2]
    stands = down[1] > 0.8 * float(np.hypot(*down)) and _folded(drawing, other)
    flat = size[side] > 0 and float(np.ptp(y[near[side]])) < 0.05  # only its toes look out
    return side if stands and (flat or size[side] < 0.45 * size[other]) else None


def _discs(cloth: np.ndarray) -> np.ndarray:
    """Small round pieces of cloth: the end of a thigh whose rest lies behind the other leg."""
    marks, sizes = pieces(cloth)
    out = np.zeros_like(cloth)
    for i, size in enumerate(sizes, 1):
        if not 100 < size < 0.7 * sizes.max():
            continue
        ys, xs = np.nonzero(marks == i)
        wide, high = np.ptp(xs) + 1, np.ptp(ys) + 1
        if size > 0.74 * wide * high and 0.75 < wide / high < 1.33:
            out |= marks == i
    return out


def _off_the_hem(
    solid: np.ndarray, hip: np.ndarray, knee: np.ndarray, scale: float, ground: tuple[float, float],
) -> np.ndarray | None:
    """Where the cloth ends on the way from the knee to the hip, if a gap lies between them."""
    for share in np.arange(0, 0.8, 0.05):
        point = knee + (hip - knee) * share
        x, y = round(ground[0] + point[0] * scale), round(ground[1] - point[1] * scale)
        r = round(0.02 * scale)
        if solid[max(y - r, 0):y + r, max(x - r, 0):x + r].any():
            return None if share < 0.1 else np.asarray(point)
    return None


def _folded(drawing: Drawing, side: str) -> bool:
    """A knee so bent that the foot is close to the hip, of someone who kneels, squats or rolls up."""
    hip, knee, ankle = (drawing.joints[f"{j}_{side}"][:2] for j in ("hip", "knee", "ankle"))
    whole = float(np.hypot(*(knee - hip)) + np.hypot(*(ankle - knee)))
    low = min(float(drawing.joints[f"ankle_{s}"][1]) for s in "rl")
    return float(np.hypot(*(ankle - hip))) < _FOLD * whole and float(hip[1]) - low < 0.28


def _round(mask: np.ndarray) -> np.ndarray:
    """The mask without its square corners."""
    soft = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(7))
    return np.asarray(soft) > 118


def _top_of_foot(feet: np.ndarray, ankle: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Where the painted foot begins, because the joint may miss it a little."""
    away = np.where(feet, np.hypot(x - ankle[0], y - ankle[1]), 9.0)
    nearest = float(away.min())
    if nearest > 0.38:
        return ankle
    close = away < nearest + 0.025
    top = np.array([float(x[close].mean()), float(y[close].mean())])
    if nearest < 0.03:
        return top
    # the joint lies short of the foot, so the leg goes a little way into it
    foot = feet & (np.hypot(x - top[0], y - top[1]) < 0.12)
    if not foot.any():
        return top
    into = np.array([float(x[foot].mean()), float(y[foot].mean())]) - top
    far = min(max(0.03, nearest), 0.09)
    return np.asarray(top + into * min(1.0, far / max(float(np.hypot(*into)), 1e-6)))


def _shin(
    drawing: Drawing, knee: np.ndarray, ankle: np.ndarray, base: np.ndarray, wide: float,
    metal: bool = False,
) -> np.ndarray:
    """One lower leg on an empty picture: the lit shin, the shade of the calf, and the ink around."""
    h, w = drawing.image.shape[:2]
    way = ankle - knee
    long = max(float(np.hypot(*way)), 1e-6)
    down = way / long
    ahead = np.array([-down[1], down[0]])  # to the right of a leg that points down
    if drawing.joints["nose"][0] < drawing.joints["neck"][0]:
        ahead = -ahead

    def spot(share: float, off: float) -> tuple[float, float]:
        point = knee + way * share + ahead * off * wide
        return ((drawing.ground[0] + float(point[0]) * drawing.scale) * _FINE,
                (drawing.ground[1] - float(point[1]) * drawing.scale) * _FINE)

    steps = np.linspace(_SHARE[0], _SHARE[-1], 28)
    front = [spot(s, float(np.interp(s, _SHARE, _SHIN))) for s in steps]
    back = [spot(s, -float(np.interp(s, _SHARE, _CALF))) for s in steps]
    dark = [spot(s, -float(np.interp(s, _SHARE, _CALF)) * 0.35) for s in steps]
    muscle = [spot(s, -float(np.interp(s, (0.12, 0.35, 0.62), (0.012, 0.004, 0.016))))
              for s in np.linspace(0.12, 0.62, 12)]
    layer = Image.new("RGBA", (w * _FINE, h * _FINE))
    pen = ImageDraw.Draw(layer)
    line = max(2, round(0.0052 * drawing.scale * _FINE))

    def tone(light: float) -> tuple[int, int, int, int]:
        r, g, b = (int(v) for v in np.clip(base * light, 0, 255))
        return r, g, b, 255

    pen.polygon([*front, *back[::-1]], fill=tone(1.0))
    pen.polygon([*dark, *back[::-1]], fill=tone(0.8))
    if metal:  # the plates of the shin and the calf, with a dark joint under the knee and at the ankle
        for a, b in ((0.02, 0.12), (0.8, 0.9)):
            ring = [spot(t, off) for t, off in ((a, 0.024), (b, 0.024), (b, -0.026), (a, -0.026))]
            pen.polygon(ring, fill=tone(0.22))
        shine = [spot(t, float(np.interp(t, _SHARE, _SHIN)) * 0.45) for t in np.linspace(0.2, 0.7, 10)]
        pen.line(shine, fill=tone(1.2), width=line * 2, joint="curve")
    pen.line(muscle, fill=tone(0.55), width=max(2, line // 2), joint="curve")
    for edge in (front, back):
        pen.line(edge, fill=tone(0.2), width=line, joint="curve")
    return np.asarray(layer.resize((w, h), Image.Resampling.BOX)).astype(np.float32)


def _foot(drawing: Drawing, ankle: np.ndarray, base: np.ndarray, wide: float) -> np.ndarray:
    """A bare foot flat on the floor below ``ankle``, seen from the side."""
    h, w = drawing.image.shape[:2]
    ahead = -1 if drawing.joints["nose"][0] < drawing.joints["neck"][0] else 1

    def spots(*points: tuple[float, float]) -> list[tuple[float, float]]:
        return [((drawing.ground[0] + float(ankle[0] + ahead * a * wide) * drawing.scale) * _FINE,
                 (drawing.ground[1] - float(ankle[1] + b) * drawing.scale) * _FINE) for a, b in points]

    layer = Image.new("RGBA", (w * _FINE, h * _FINE))
    pen = ImageDraw.Draw(layer)
    line = max(2, round(0.0052 * drawing.scale * _FINE))
    tones = [(*(int(v) for v in np.clip(base * light, 0, 255)), 255) for light in (1.0, 0.8, 0.2)]
    edge = spots((-0.022, 0.03), (-0.026, 0.0), (-0.034, -0.022), (-0.034, -0.04), (-0.024, -0.047),
                 (0.02, -0.044), (0.05, -0.047), (0.108, -0.047), (0.118, -0.04), (0.114, -0.029),
                 (0.09, -0.02), (0.055, -0.006), (0.03, 0.012), (0.022, 0.03))
    pen.polygon(edge, fill=tones[0])
    pen.polygon(spots((-0.026, 0.0), (-0.034, -0.022), (-0.034, -0.04), (-0.024, -0.047),
                      (0.02, -0.044), (0.05, -0.047), (0.108, -0.047), (0.06, -0.036), (0.0, -0.028)),
                fill=tones[1])
    pen.line(edge, fill=tones[2], width=line, joint="curve")
    pen.line(spots((0.088, -0.034), (0.098, -0.029), (0.1, -0.024)), fill=tones[2],
             width=max(2, line // 2))
    return np.asarray(layer.resize((w, h), Image.Resampling.BOX)).astype(np.float32)
