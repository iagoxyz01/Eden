"""Boots drawn over the bare feet of the ready drawings.

The painted fighters are barefoot. A foot in another colour still shows its toes, so the boot is drawn
from the outline of the foot: the gaps between the toes close, the lines inside go away, and it gets a
cuff where the trousers end and a sole on the side away from the leg.
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image, ImageFilter

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import closed, grow, odd, shrink
from spriteforge.fighter.physique import plain
from spriteforge.validation.defects import pieces

_GAP, _CUFF, _SOLE, _TOE = 17, 9, 6, 7  # pixels of a drawing at scale 512
_BOOTED = {"farda", "colete e camisa", "uniforme de polícia", "roupa de pirata", "roupa de bombeiro",
           "roupa de aventura", "roupa real"}
_FINE = 3  # drawn this many times larger, for smooth lines
_LACE = np.array([196, 184, 166], np.float32)


def tall(text: str, outfit: str) -> bool:
    """Whether the trousers go into the boots: the text says boots, or the ``outfit`` has them."""
    said = plain(text)
    if re.search(r"\b(?:sapat\w+|tenis|shoes?|sneakers|botas? (?:curtas?|baixas?))\b", said):
        return False
    return outfit in _BOOTED or bool(re.search(r"\b(?:botas?|coturnos?|boots?)\b", said))


def sporty(text: str) -> bool:
    """Trainers have a white rubber sole and white laces."""
    return bool(re.search(r"\b(?:tenis|sneakers?|trainers)\b", plain(text)))


def boots(
    drawing: Drawing, image: np.ndarray, colour: str, rubber: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``image`` (the drawing, already dressed) with boots, and the new maps of stuff and limbs.

    ``rubber`` gives them the white sole and the white laces of a trainer.
    """
    assert drawing.stuff is not None and drawing.limbs is not None
    legs = drawing.limbs == PARTS.index("legs") + 1
    bare = legs & (drawing.stuff == MADE_OF.index("skin"))
    if bare.sum() < 40:
        return image, drawing.stuff, drawing.limbs
    scale = drawing.scale / 512
    skin = bare.copy()
    ink = legs & (drawing.stuff == MADE_OF.index("other"))
    bare |= ink & _grow(bare, 7 * scale)
    cloth = legs & (drawing.stuff == MADE_OF.index("cloth"))
    belt = drawing.stuff == MADE_OF.index("belt")
    core = _shrink(skin & ~_grow(belt, 27 * scale), 9 * scale)
    base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    light = drawing.image[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    lit = max(float(np.quantile(light[skin], 0.8)), 1.0)
    out, stuff, limbs = image.copy(), drawing.stuff.copy(), drawing.limbs.copy()
    h, w = bare.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    ankles = [(drawing.ground[0] + drawing.joints[f"ankle_{s}"][0] * drawing.scale,
               drawing.ground[1] - drawing.joints[f"ankle_{s}"][1] * drawing.scale) for s in "rl"]
    away = [np.hypot(x - left, y - top) for left, top in ankles]
    first = away[0] <= away[1]
    for near in (first, ~first):
        foot = bare & near & _grow(core, 45 * scale)  # not a scrap by the sash
        foot &= np.minimum(*away) < 0.26 * drawing.scale
        if foot.sum() < 40:
            continue
        rows, cols = np.nonzero(foot)
        more = round(24 * scale)
        part = (slice(max(int(rows.min()) - more, 0), int(rows.max()) + more),
                slice(max(int(cols.min()) - more, 0), int(cols.max()) + more))
        solid = image[..., 3] >= 128
        made, whole = _shoe(_larger(foot[part]), _larger((foot & skin)[part]), _larger(ink[part]),
                            _larger(cloth[part]), _larger(solid[part]), _enlarged(light[part] / lit),
                            base, scale * _FINE, rubber)
        share = _smaller(whole.astype(np.float32))
        # A speck that is left out goes away, if it stood beside the body.
        speck = foot[part] & (share < 0.05) & ~_grow(solid[part] & ~foot[part], 5 * scale)
        rgb = _smaller(made * whole[..., None]) / np.maximum(share, 1e-3)[..., None]
        # The rim of the old foot goes under the shoe, and the new one ends softly.
        under = out[part]
        alpha = np.maximum(share, under[..., 3] / 255 * (~foot[part] | (share > 0.5)))
        mixed = (np.where(foot[part] | (under[..., 3] < 128), 1.0, share) * (share > 0))[..., None]
        under[..., :3] = np.clip(under[..., :3] * (1 - mixed) + rgb * mixed, 0, 255).round()
        under[..., 3] = np.where(share > 0, np.clip(alpha * 255, 0, 255), under[..., 3])
        under[speck] = 0
        here = share > 0.5
        stuff[part][here] = MADE_OF.index("skin")
        limbs[part][here] = PARTS.index("legs") + 1
    return out, stuff, limbs


def _larger(mask: np.ndarray) -> np.ndarray:
    return np.asarray(_enlarged(mask.astype(np.float32)) > 0.5)


def _enlarged(values: np.ndarray) -> np.ndarray:
    h, w = values.shape
    return np.asarray(Image.fromarray(values.astype(np.float32)).resize(
        (w * _FINE, h * _FINE), Image.Resampling.BICUBIC))


def _smaller(values: np.ndarray) -> np.ndarray:
    h, w = values.shape[0] // _FINE, values.shape[1] // _FINE
    return np.asarray(values.reshape(h, _FINE, w, _FINE, *values.shape[2:]).mean((1, 3)))


def _shoe(
    foot: np.ndarray, skin: np.ndarray, ink: np.ndarray, cloth: np.ndarray, solid: np.ndarray,
    light: np.ndarray, base: np.ndarray, scale: float, rubber: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """The colours of one shoe and where it is, some times larger than it will be shown."""
    whole = closed(foot, odd(_GAP * scale)) & (foot | ~solid)
    whole = _even(whole, 2.2 * scale) & (foot | ~solid)
    marks, sizes = pieces(whole)  # not the specks beside the hem
    if len(sizes):
        whole = np.isin(marks, np.flatnonzero(sizes > 0.1 * sizes.max()) + 1)
    y, x = np.mgrid[: foot.shape[0], : foot.shape[1]].astype(np.float32)
    weight = np.maximum(_blur(skin * 1.0, 5 * scale), 0.02)
    level = np.clip(_blur(np.where(skin, light, 0), 5 * scale) / weight, 0.35, 1.08)
    level = np.where(level > 0.8, 0.96 + (level - 0.8) * 0.3, level * 0.9)  # flat light, flat shade
    ankle = _round(cloth, _CUFF * scale) & whole
    rows, cols = np.nonzero(whole)
    middle = np.array([cols.mean(), rows.mean()])
    ahead = np.linalg.eigh(np.cov(np.stack([cols, rows])))[1][:, 1]
    down = np.array([-ahead[1], ahead[0]])
    top = np.array([x[ankle].mean(), y[ankle].mean()]) if ankle.any() else middle - (0, 1)
    if (middle - top) @ down < 0:
        down = -down
    if (middle - top) @ ahead < 0:  # the toes are the end far from the ankle
        ahead = -ahead
    along = (x - middle[0]) * ahead[0] + (y - middle[1]) * ahead[1]
    heel, toe = (float(v) for v in np.quantile(along[whole], (0.02, 0.98)))
    length = max(toe - heel, 1.0)
    part = (along - heel) / length  # 0 at the heel, 1 at the tip
    tip = whole & (part > 0.7)
    whole |= _round(tip, _TOE * scale) & (~solid | ink) & (part > 0.62) & ~_round(cloth, 21 * scale)
    whole = _even(whole, 1.2 * scale)
    sole = whole & ~_moved(whole, -down * _SOLE * scale) & ~ankle
    sole |= whole & ~_moved(whole, -down * _SOLE * 1.7 * scale) & ~ankle & (part < 0.3)  # the heel
    sole = _even(sole, 1.2 * scale) & whole
    rim = whole & ~_shrink(whole | solid, 3.4 * scale)
    band = ankle & ~_shrink(ankle | ~whole, 3 * scale)
    made = np.clip(level[..., None] * base, 0, 255)
    made[ankle] *= 0.8
    deep = _depths(whole, down, scale)
    bow = part + 0.1 * np.clip(deep / (12 * scale), 0, 1)
    cap = bow > 0.8
    made[cap & ~sole] *= 1.12
    made[cap & (deep > 3 * scale) & (deep < 7 * scale) & (part < 0.95)] += 38
    made[whole & ~sole & (np.abs((bow - 0.8) * length) < 1.1 * scale)] = base * 0.3
    slant = (part - 0.02 * deep / scale) * length / scale  # laces cross the instep
    lace = (deep > 1.5 * scale) & (deep < 9 * scale) & (part > 0.4) & (part < 0.74)
    lace &= (np.mod(slant, 8) < 3) & ~ankle & ~sole
    white = rubber and base.mean() < 215
    made[lace] = (238, 236, 232) if white else _LACE if base.mean() < 150 else base * 0.4
    made[sole] = np.array([232, 230, 226]) * level[sole][:, None] if white else base * 0.3 + 14
    if white:  # a line parts the rubber from the shoe
        made[whole & ~sole & _grow(sole, 2.4 * scale)] = base * 0.35
    made[band] = base * 0.3
    made[rim] = base * 0.14
    return np.clip(made, 0, 255), whole


def _even(mask: np.ndarray, radius: float) -> np.ndarray:
    """The same mask with a smooth outline."""
    return np.asarray(_blur(mask * 1.0, radius) > 0.5)


def _round(mask: np.ndarray, size: float) -> np.ndarray:
    """The mask and all within half of ``size``, with round corners."""
    return np.asarray(mask | (_blur(mask * 1.0, size / 2.56) > 0.1))


def _depths(mask: np.ndarray, down: np.ndarray, scale: float) -> np.ndarray:
    """How far each pixel lies under the upper edge of the foot, up to 14 pixels."""
    deep = np.zeros(mask.shape, np.float32)
    here = mask.copy()
    for step in range(1, round(14 * scale) + 1):
        here = here & _moved(mask, down * step)
        deep += here
    return np.where(mask, deep, 0)


def _grow(mask: np.ndarray, size: float) -> np.ndarray:
    return grow(mask, odd(size))


def _shrink(mask: np.ndarray, size: float) -> np.ndarray:
    side = odd(size)  # the edge of the picture is an edge of the foot
    return shrink(np.pad(mask, side), side)[side:-side, side:-side]


def _blur(values: np.ndarray, radius: float) -> np.ndarray:
    top = max(float(values.max()), 1e-6)
    picture = Image.fromarray((values / top * 255).astype(np.uint8))
    return np.asarray(picture.filter(ImageFilter.GaussianBlur(radius))).astype(np.float32) / 255 * top


def _moved(mask: np.ndarray, by: np.ndarray) -> np.ndarray:
    dx, dy = round(float(by[0])), round(float(by[1]))
    size = max(abs(dx), abs(dy), 1)
    wide = np.pad(mask, size)
    return np.roll(wide, (dy, dx), (0, 1))[size:-size, size:-size]
