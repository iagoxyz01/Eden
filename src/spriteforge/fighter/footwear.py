"""Boots drawn over the bare feet of the ready drawings.

The painted fighters are barefoot. A foot in another colour still shows its toes, so the boot is drawn
from the outline of the foot: the gaps between the toes close, the lines inside go away, and it gets a
cuff where the trousers end and a sole on the side away from the leg.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS

_GAP, _CUFF, _SOLE = 17, 9, 6  # pixels of a drawing at scale 512


def boots(
    drawing: Drawing, image: np.ndarray, colour: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``image`` (the drawing, already dressed) with boots, and the new maps of stuff and limbs."""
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
        foot = bare & near & _grow(_shrink(bare, 7 * scale), 45 * scale)  # not a scrap by the sash
        if foot.sum() < 40:
            continue
        whole = _closed(foot, _GAP * scale) & (foot | (image[..., 3] < 128))
        weight = np.maximum(_blur((foot & skin) * 1.0, 5 * scale), 0.02)
        smooth = _blur(np.where(foot & skin, light, 0), 5 * scale) / weight
        level = np.clip(smooth / lit, 0.35, 1.08)
        level = np.where(level > 0.8, 0.96 + (level - 0.8) * 0.3, level * 0.9)  # flat light, flat shade
        ankle = _grow(cloth, _CUFF * scale) & whole
        rows, cols = np.nonzero(whole)
        middle = np.array([cols.mean(), rows.mean()])
        spread = np.cov(np.stack([cols, rows]))
        ahead = np.linalg.eigh(spread)[1][:, 1]
        down = np.array([-ahead[1], ahead[0]])
        top = np.array([x[ankle].mean(), y[ankle].mean()]) if ankle.any() else middle - (0, 1)
        if (middle - top) @ down < 0:
            down = -down
        sole = whole & ~_moved(whole, -down * _SOLE * scale) & ~ankle
        edge = whole & ~_shrink(whole, 3)
        rim = whole & ~_shrink(whole | (image[..., 3] >= 128), 3)
        band = ankle & ~_shrink(ankle | ~whole, 3)
        made = np.clip(level[..., None] * base, 0, 255)
        made[ankle] *= 0.8
        made[sole] = base * 0.3 + 14
        made[band | (edge & ankle)] = base * 0.3
        made[rim] = base * 0.14
        out[whole, :3] = made[whole].astype(np.uint8)
        out[whole, 3] = np.maximum(out[whole, 3], 255)
        stuff[whole] = MADE_OF.index("skin")
        limbs[whole] = PARTS.index("legs") + 1
    return out, stuff, limbs


def _grow(mask: np.ndarray, size: float) -> np.ndarray:
    side = max(3, int(size) | 1)
    picture = Image.fromarray(np.pad(mask, side).astype(np.uint8) * 255)
    return np.asarray(picture.filter(ImageFilter.MaxFilter(side)))[side:-side, side:-side] > 0


def _shrink(mask: np.ndarray, size: float) -> np.ndarray:
    side = max(3, int(size) | 1)
    picture = Image.fromarray(np.pad(mask, side).astype(np.uint8) * 255)
    return np.asarray(picture.filter(ImageFilter.MinFilter(side)))[side:-side, side:-side] > 0


def _closed(mask: np.ndarray, size: float) -> np.ndarray:
    side = max(3, int(size) | 1)
    picture = Image.fromarray(np.pad(mask, 2 * side).astype(np.uint8) * 255)
    picture = picture.filter(ImageFilter.MaxFilter(side)).filter(ImageFilter.MinFilter(side))
    return np.asarray(picture)[2 * side:-2 * side, 2 * side:-2 * side] > 0


def _blur(values: np.ndarray, radius: float) -> np.ndarray:
    top = max(float(values.max()), 1e-6)
    picture = Image.fromarray((values / top * 255).astype(np.uint8))
    return np.asarray(picture.filter(ImageFilter.GaussianBlur(radius))).astype(np.float32) / 255 * top


def _moved(mask: np.ndarray, by: np.ndarray) -> np.ndarray:
    dx, dy = round(float(by[0])), round(float(by[1]))
    size = max(abs(dx), abs(dy), 1)
    wide = np.pad(mask, size)
    return np.roll(wide, (dy, dx), (0, 1))[size:-size, size:-size]
