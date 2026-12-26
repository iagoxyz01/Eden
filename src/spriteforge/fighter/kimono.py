"""The wide sleeves of a kimono, down to the middle of the forearm.

The bodies are painted with a jacket without sleeves. The sleeve is drawn over the arm of each pose
and becomes a part of it, so it also follows an arm that is lent to a weapon.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from spriteforge.fighter.assemble import MADE_OF, Drawing, layered
from spriteforge.fighter.hybrid import PARTS, near_side
from spriteforge.fighter.kit import dye
from spriteforge.fighter.masks import grow, odd, shrink
from spriteforge.fighter.physique import plain
from spriteforge.fighter.skirt import _hull
from spriteforge.parallel import spread

_WORDS = r"quimonos?|kimonos?|yukatas?|haoris?|gueixas?|geishas?"
_BARE = r"\b(?:sem|without|no) (?:as )?(?:mangas?|sleeves?)\b|\bregata\b|\bsleeveless\b|\bmangas? rasgad"
_SCALE = 2  # drawn larger, then shrunk
_USUAL = 0.04
# Half the width of the upper arm, in body heights: the median of all painted poses. It is fixed here
# and not measured on the poses at hand, so that a move drawn alone equals the same move in the full set.
_WIDTH = {"atletico": 0.042, "feminino": 0.0313, "gigante": 0.0606, "pesado": 0.061, "baixinho": 0.0431,
          "crianca": 0.0431, "alto": 0.0298}
_REACH = 0.42  # where the cuff is, as a share of the forearm


def asked(prompt: str) -> bool:
    text = plain(prompt)
    return bool(re.search(rf"\b(?:{_WORDS})\b", text)) and not re.search(
        rf"{_BARE}|\b(?:sem|without|no) (?:\w+ )?(?:{_WORDS})\b", text)


def wear(drawings: Mapping[str, Drawing], colour: str, body: str) -> dict[str, Drawing]:
    """Every pose with both sleeves on."""
    thick = _WIDTH.get(body, _USUAL)
    return dict(zip(drawings, spread(
        lambda pose: _sleeved(drawings[pose], colour, thick), drawings), strict=True))


def _sleeved(drawing: Drawing, colour: str, thick: float) -> Drawing:
    if drawing.limbs is None or drawing.stuff is None:
        return drawing
    pad = round(0.06 * drawing.scale)
    drawing = replace(
        drawing, image=np.pad(drawing.image, ((pad, pad), (pad, pad), (0, 0))),
        ground=(drawing.ground[0] + pad, drawing.ground[1] + pad),
        limbs=np.pad(drawing.limbs, pad), stuff=np.pad(drawing.stuff, pad),
        front=drawing.front and (
            np.pad(drawing.front[0], ((pad, pad), (pad, pad), (0, 0))), drawing.front[1]))
    near = near_side(drawing.joints)
    for side in ("l" if near == "r" else "r", near):
        drawing = _one(drawing, side, side == near, colour, thick * drawing.scale)
    return drawing


def _one(drawing: Drawing, side: str, near: bool, colour: str, thick: float) -> Drawing:
    limbs, stuff, scale = drawing.limbs, drawing.stuff, drawing.scale
    assert limbs is not None and stuff is not None
    label = PARTS.index("arm_near" if near else "arm_far") + 1
    solid = drawing.image[..., 3] > 128
    arm = solid & (limbs == label)
    if arm.sum() < 0.0004 * scale * scale:  # it is behind the body
        return drawing
    shoulder, elbow, wrist = _joints(drawing, side)
    h, w = arm.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    cuff = elbow + (wrist - elbow) * _REACH
    fore = wrist - elbow
    fore = fore / max(float(np.hypot(*fore)), 1.0)
    across = np.array([-fore[1], fore[0]])
    if across[1] < 0:  # the side that hangs
        across = -across
    hang = 1.25 + 0.75 * abs(float(fore[0]))  # cloth falls from a level arm and not from an upright one
    points = [*_disc(shoulder, 1.12 * thick), *_disc(elbow, 1.18 * thick)]
    first = _hull(np.array(points))
    mouth = np.array([cuff - across * 1.12 * thick, cuff + across * hang * thick])
    second = _hull(np.array([*_disc(elbow, 1.18 * thick), *mouth]))

    upper = elbow - shoulder
    folded = not near and fore @ upper < -0.6 * float(np.hypot(*upper))  # the forearm hides the rest
    big = Image.new("L", (w * _SCALE, h * _SCALE))
    pen = ImageDraw.Draw(big)
    for shape in ((second,) if folded else (first, second)):
        pen.polygon([(px * _SCALE, py * _SCALE) for px, py in shape], fill=255)
    cloth = np.asarray(big) > 0
    yy, xx = np.mgrid[:h * _SCALE, :w * _SCALE].astype(np.float32) / _SCALE
    tone = _tone(cloth, xx, yy, shoulder, elbow, cuff, across, thick)
    line = odd(0.0045 * scale * _SCALE)
    tone[cloth & ~shrink(np.pad(cloth, 9), line + 2)[9:-9, 9:-9]] = 0.16
    base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], float) * (1.0 if near else 0.82)
    rgb = np.clip(base * tone[..., None], 0, 255).astype(np.uint8)
    picture = Image.fromarray(np.dstack([rgb, np.where(grow(cloth, 3), 255, 0).astype(np.uint8)]))
    sleeve = np.asarray(picture.resize((w, h), Image.Resampling.BOX)).copy()

    # The hand and what is left of the forearm come out of the sleeve, also when the arm is folded.
    way = wrist + fore * 0.05 * scale - cuff
    share = ((x - cuff[0]) * way[0] + (y - cuff[1]) * way[1]) / max(float(way @ way), 1.0)
    along = np.clip(share, 0, 1)
    off = np.hypot(x - cuff[0] - along * way[0], y - cuff[1] - along * way[1])
    hand = arm & (share > 0.02) & (off < 1.3 * thick)
    sleeve[hand] = 0
    if near:
        if elbow[1] >= shoulder[1]:  # a raised arm passes before the face, a hanging one does not
            other = solid & (limbs == PARTS.index("head") + 1) & ~arm
            sleeve[other & (np.hypot(x - shoulder[0], y - shoulder[1]) < 1.6 * thick)] = 0
    else:  # what lies before the far arm also lies before its sleeve
        sleeve[solid & ~arm] = 0
    shown = sleeve[..., 3] > 128
    # Skin that still shows at the armpit lies under the jacket.
    along = np.clip(((x - shoulder[0]) * upper[0] + (y - shoulder[1]) * upper[1])
                    / max(float(upper @ upper), 1.0), 0, 1)
    from_arm = np.hypot(x - shoulder[0] - along * upper[0], y - shoulder[1] - along * upper[1])
    neck = drawing.ground[0] + drawing.joints["neck"][0] * scale, (
        drawing.ground[1] - drawing.joints["neck"][1] * scale)
    from_shoulder = np.hypot(x - shoulder[0], y - shoulder[1])
    bare = arm & ~hand & (share < 0.02) & (from_arm < 2.2 * thick)
    bare |= solid & (limbs == 0) & (from_shoulder < 2 * thick) & (
        from_shoulder < np.hypot(x - neck[0], y - neck[1]))
    bare &= ~shown & (stuff == MADE_OF.index("skin"))
    under = dye(drawing.image, np.where(bare, MADE_OF.index("skin"), 0), {"skin": colour})
    return replace(
        drawing, image=layered(under, sleeve),
        limbs=np.where(shown, label, limbs).astype(np.uint8),
        # As with every sleeve the arm stays marked as skin: a jacket would stay behind when it moves.
        stuff=np.where(shown, MADE_OF.index("skin"), stuff).astype(np.uint8))


def _disc(at: np.ndarray, radius: float) -> list[tuple[float, float]]:
    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return [(float(at[0] + radius * np.cos(t)), float(at[1] + radius * np.sin(t))) for t in turn]


def _joints(drawing: Drawing, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The shoulder, the elbow and the wrist in pixels."""
    a, b, c = (np.array([drawing.ground[0] + drawing.joints[f"{j}_{side}"][0] * drawing.scale,
                         drawing.ground[1] - drawing.joints[f"{j}_{side}"][1] * drawing.scale])
               for j in ("shoulder", "elbow", "wrist"))
    return a, b, c


def _tone(cloth: np.ndarray, x: np.ndarray, y: np.ndarray, shoulder: np.ndarray, elbow: np.ndarray,
          cuff: np.ndarray, across: np.ndarray, thick: float) -> np.ndarray:
    """How much light each point of the sleeve gets: folds that start at the elbow and the shoulder."""
    tone = np.ones(cloth.shape, np.float32)

    def along(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        way = b - a
        long = max(float(np.hypot(*way)), 1.0)
        way = way / long
        low = np.array([-way[1], way[0]])
        low = low if low[1] >= 0 else -low
        return ((x - a[0]) * way[0] + (y - a[1]) * way[1]) / long, (
            (x - a[0]) * low[0] + (y - a[1]) * low[1]) / thick

    up, up_low = along(shoulder, elbow)
    out, out_low = along(elbow, cuff)
    upper = np.hypot(x - shoulder[0], y - shoulder[1]) + thick < np.hypot(x - cuff[0], y - cuff[1])
    upper |= (up < 0.8) & (out < 0)
    tone[upper & (up_low > 0.45 + 0.12 * np.sin(up * 9))] = 0.74
    tone[~upper & (out_low > 0.5 + 0.16 * np.sin(out * 7 + 1))] = 0.74
    tone[upper & (up_low < -0.45) & (up_low > -0.8) & (up > 0.1) & (up < 0.75)] = 1.1
    tone[~upper & (out_low < -0.4) & (out_low > -0.75) & (out > 0.15) & (out < 0.8)] = 1.1
    # Three creases run out from the bend of the elbow.
    from_bend = np.hypot(x - elbow[0], y - elbow[1]) / thick
    turn = np.arctan2(y - elbow[1], x - elbow[0])
    middle = (shoulder + cuff) / 2 - elbow
    inward = np.arctan2(middle[1], middle[0])
    apart = np.angle(np.exp(1j * (turn - inward)))
    for at, far in ((-0.7, 1.35), (0.05, 1.0), (0.75, 1.5)):
        tone[(np.abs(apart - at) < 0.13 * np.clip(1 - from_bend / far, 0, 1) + 0.0) &
             (from_bend > 0.12) & (from_bend < far)] = 0.5
    # The mouth of the sleeve shows its dark inside, and a hem runs beside it.
    way = np.array([across[1], -across[0]])
    if way @ (cuff - elbow) < 0:
        way = -way
    ahead = ((x - cuff[0]) * way[0] + (y - cuff[1]) * way[1]) / thick
    drop = ((x - cuff[0]) * across[0] + (y - cuff[1]) * across[1]) / thick
    bow = 0.2 * np.clip(1 - ((drop - 0.2) / 1.5) ** 2, 0, 1)
    by_mouth = ~upper & (out > 0.5) & (drop > -1.4)
    tone[by_mouth & (ahead > -bow)] = 0.3
    tone[by_mouth & (np.abs(ahead + bow + 0.32) < 0.035)] = 0.55
    return tone
