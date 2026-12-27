"""A skirt or a dress on a painted fighter.

The cloth falls from the sash over both thighs, so its outline is stretched around them and opens at the
hem. It becomes part of the drawing of each pose and bends with the legs in the frames between two poses.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.domain.prompt import read_colors
from spriteforge.fighter.armour import chest_frame
from spriteforge.fighter.assemble import MADE_OF, Drawing, layered
from spriteforge.fighter.hybrid import PARTS
from spriteforge.fighter.masks import grow, odd, shrink, waist_of
from spriteforge.fighter.physique import plain
from spriteforge.parallel import spread

HEAD, LEGS = PARTS.index("head") + 1, PARTS.index("legs") + 1
ARMS = (PARTS.index("arm_near") + 1, PARTS.index("arm_far") + 1)
_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_LONG = r"long[ao]s?|compridos?|compridas?|long"
_SHORT = r"curt[ao]s?|mini|short"
LEGGINGS = "#2a2a34"  # what one sees of the legs below it, when the text names no trousers
APRON = r"avental|aventais|aprons?|acougueir[oa]s?|butchers?"
LINEN = "#e9e6df"
_FOLDS = np.array([0, 0.1, 0.31, 0.42, 0.67, 0.79, 1.0])  # where each fold begins, as a share of the hem
_STARTS = np.array([0.56, 0.3, 0.64, 0.4, 0.6, 0.34])
_LIT = np.array([0.0, 0.92, 0.0, 1.0, 0.0, 0.78])  # how far down its light goes: broad folds only
_SCALE = 2  # drawn larger, then shrunk


@dataclass(frozen=True)
class Skirt:
    label: str
    colour: str
    long: float  # 1 ends at the knees and 2 at the ankles


def asked(prompt: str, usual: str) -> Skirt | None:
    """The skirt of a text. ``usual`` is the colour of the clothes, for one without its own."""
    text = plain(prompt)
    kinds = (("saia", r"minissaias?|saias?|skirt", 0.75), ("vestido", r"vestidos?|dress", 0.95),
             ("avental", APRON, 0.9),
             ("túnica longa", r"tunicas? longas?|vestes? longas?|robes?|batinas?|sotainas?", 1.7))
    for label, words, long in kinds:
        found = re.search(rf"\b({words})\b", text)
        if not found or re.search(rf"{_NO}(?:{words})\b", text):
            continue
        near = text[found.start():found.end() + 24]
        if re.search(rf"\b(?:{_LONG})\b", near):
            long = 1.65
        elif found[1].startswith("mini") or re.search(rf"\b(?:{_SHORT})\b", near):
            long = 0.45
        own = read_colors(text.replace("minissaia", "saia"))[0].get("skirt") if label == "saia" else None
        if label == "avental":
            own = read_colors(text)[0].get("apron", LINEN)
        return Skirt(label, own or usual, long)
    return None


def shows_legs(prompt: str) -> bool:
    """Nothing in the text covers the legs below the hem."""
    text = plain(prompt)
    return not re.search(r"\b(?:calcas?|leggings?|meias?|meia.calca|pants|trousers|stockings|tights|"
                         rf"{APRON}|"
                         r"tunicas? longas?|vestes? longas?|robes?|batinas?|sotainas?)\b", text)


def wear(drawings: Mapping[str, Drawing], skirt: Skirt | None,
         painted: Mapping[str, Drawing] | None = None) -> dict[str, Drawing]:
    """Every pose with the skirt on.

    ``painted`` are the poses before anything else was put on, when the arms are not in sleeves yet.
    """
    if skirt is None:
        return dict(drawings)
    before = painted or drawings
    return dict(zip(drawings, spread(
        lambda pose: _dressed(drawings[pose], skirt, before[pose].stuff), drawings), strict=True))


def _padded(drawing: Drawing, pad: int) -> Drawing:
    assert drawing.limbs is not None and drawing.stuff is not None
    return replace(drawing, image=np.pad(drawing.image, ((pad, pad), (pad, pad), (0, 0))),
                   ground=(drawing.ground[0] + pad, drawing.ground[1] + pad),
                   limbs=np.pad(drawing.limbs, pad), stuff=np.pad(drawing.stuff, pad))


def _dressed(drawing: Drawing, skirt: Skirt, stuff: np.ndarray | None) -> Drawing:
    if drawing.limbs is None or drawing.stuff is None or stuff is None:
        return drawing
    pad = round(0.12 * drawing.scale)
    # Trousers that a hand rests on are marked as part of the arm in some drawings.
    fabric = np.pad(stuff == MADE_OF.index("cloth"), pad)
    drawing = _padded(drawing, pad)
    assert drawing.limbs is not None and drawing.stuff is not None
    arms = np.isin(drawing.limbs, ARMS) & ~fabric & (drawing.image[..., 3] > 0)
    arms &= grow(shrink(arms, 5), 9)  # without the outlines of the trousers
    cloth = _cloth(drawing, skirt, fabric)
    belt = drawing.stuff == MADE_OF.index("belt")
    at = drawing.joints
    if belt.sum() < 0.0085 * drawing.scale**2 and max(
            at["ankle_r"][1], at["ankle_l"][1]) > at["hip_r"][1]:
        drawing = _without(drawing, belt | grow(belt, 5) & (drawing.limbs == 0), belt)
        assert drawing.limbs is not None and drawing.stuff is not None
        belt[:] = False  # the shreds of a sash behind a kicking leg are no sash
    cloth[(belt | (drawing.limbs == HEAD)) & (drawing.image[..., 3] > 0)] = 0
    up, _, _ = chest_frame(drawing)
    waist = up[belt & (np.abs(up) < 0.4)]
    if len(waist) > 60:  # the sash goes on under an arm
        cloth[arms & (up > np.median(waist) - 0.08)] = 0
    shown = cloth.copy()
    shown[arms] = 0
    solid = shown[..., 3] > 128
    return replace(
        drawing, image=layered(drawing.image, shown), under_arms=(cloth, drawing.ground),
        limbs=np.where(solid, LEGS, drawing.limbs).astype(np.uint8),
        stuff=np.where(solid, MADE_OF.index("cloth"), drawing.stuff).astype(np.uint8))


def _without(drawing: Drawing, stain: np.ndarray, belt: np.ndarray) -> Drawing:
    """The jacket goes on where the shreds of a sash were."""
    assert drawing.stuff is not None and drawing.limbs is not None
    image, stuff = drawing.image.copy(), drawing.stuff.copy()
    known = (image[..., 3] > 200) & ~stain & (drawing.limbs == 0) & (stuff == MADE_OF.index("cloth"))
    if known.sum() < 60:
        return drawing
    stain = stain & (image[..., 3] > 0)
    ys, xs = np.nonzero(stain)
    where = np.argwhere(known)
    for part in range(0, len(ys), 512):
        y, x = ys[part:part + 512], xs[part:part + 512]
        close = ((where[:, 0][None] - y[:, None])**2 + (where[:, 1][None] - x[:, None])**2).argmin(1)
        image[y, x, :3] = image[where[close, 0], where[close, 1], :3]
    stuff[belt] = MADE_OF.index("cloth")
    limbs = np.where(belt, 0, drawing.limbs).astype(np.uint8)
    return replace(drawing, image=image, stuff=stuff, limbs=limbs)


def _hull(points: np.ndarray) -> np.ndarray:
    """The rubber band around some points."""
    ordered = sorted({(float(x), float(y)) for x, y in points})

    def half(way: list[tuple[float, float]]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for p in way:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(ordered) + half(ordered[::-1]))


def _covered(drawing: Drawing, skirt: Skirt, fabric: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The thighs down to the hem, and the middle of the waist in pixels."""
    assert drawing.limbs is not None and drawing.stuff is not None
    at, scale = drawing.joints, drawing.scale
    up, side, long = chest_frame(drawing)
    belt = (drawing.stuff == MADE_OF.index("belt")) & (np.abs(up) < 0.5)
    found = waist_of(up, side, belt)
    line = found[0] if found else np.full_like(up, 0.1)
    y, x = np.mgrid[:up.shape[0], :up.shape[1]].astype(np.float32)
    x, y = (x - drawing.ground[0]) / scale, (drawing.ground[1] - y) / scale
    near, lifted = np.zeros(up.shape, bool), np.zeros(up.shape, bool)
    for s in "rl":
        for i, (a, b) in enumerate((("hip", "knee"), ("knee", "ankle"))):
            start, way = at[f"{a}_{s}"][:2], at[f"{b}_{s}"][:2] - at[f"{a}_{s}"][:2]
            share = ((x - start[0]) * way[0] + (y - start[1]) * way[1]) / max(float(way @ way), 1e-6)
            off = np.hypot(x - start[0] - np.clip(share, 0, 1) * way[0],
                           y - start[1] - np.clip(share, 0, 1) * way[1])
            if skirt.long > i:
                end = min(skirt.long - i, 1)
                if not i and skirt.long > 0.9 and way[1] > -0.12:  # over the knee of a lifted leg
                    end = 1.4
                near |= (off < (0.13 if i else 0.2)) & (share < end) & (share > -0.6)
                lifted |= (off < 0.1) & (share > 0.25)
    low = up < line + 0.02
    # Cloth marked as part of an arm at the height of the sash is a cuff and not the trousers.
    beside = np.isin(drawing.limbs, ARMS) & (up > line - 0.2)
    bare = drawing.stuff == MADE_OF.index("skin")
    if skirt.long > 1:  # a long one also covers shins without trousers
        bare &= drawing.limbs != LEGS
    legs = near & (drawing.image[..., 3] > 128) & ~bare & (
        ((drawing.limbs == LEGS) & (low | lifted)) | (fabric & low & ~beside))
    chest = side[fabric & (up > line + 0.05) & (up < line + 0.35) & (drawing.limbs == 0)]
    if len(chest) > 60 and belt.sum() > 60:  # and up to the sash, but not to its loose ends
        first, last = np.quantile(chest, (0.02, 0.98))
        band = belt & (side > first) & (side < last)
        if band.sum() > 30:
            legs |= band & (up < np.median(up[band]))
    hips = (at["hip_r"][:2] + at["hip_l"][:2]) / 2
    spine = (at["neck"][:2] - hips) / max(long, 1e-6)
    rise = float(np.median(line)) * long
    middle = hips + spine * rise
    return legs, np.array([drawing.ground[0] + middle[0] * scale, drawing.ground[1] - middle[1] * scale])


def _cloth(drawing: Drawing, skirt: Skirt, fabric: np.ndarray) -> np.ndarray:
    """The skirt alone, on the canvas of the drawing."""
    legs, waist = _covered(drawing, skirt, fabric)
    h, w = legs.shape
    empty = np.zeros((h, w, 4), np.uint8)
    rows = np.nonzero(legs.sum(1) > 2)[0]
    if len(rows) < 8:
        return empty
    scale = drawing.scale
    ends = [(x, y) for y in rows[::2] for x in np.nonzero(legs[y])[0][[0, -1]]]
    edge = _hull(np.array(ends, float))
    # It opens towards the hem, and its weight pulls the hem down.
    way = edge - waist
    far = np.hypot(*way.T)[:, None]
    share = np.clip(far / (0.16 * scale), 0, 1) ** 1.5
    edge = edge + way / np.maximum(far, 1) * share * 0.022 * scale + share * np.array([0, 0.012 * scale])
    edge[:, 1] = np.minimum(edge[:, 1], drawing.ground[1] - 1)

    big = Image.new("L", (w * _SCALE, h * _SCALE))
    ImageDraw.Draw(big).polygon([(x * _SCALE, y * _SCALE) for x, y in edge], fill=1)
    # Cloth has no corners: the band around the legs is rounded off.
    big = big.point([0, 255] + [0] * 254).filter(ImageFilter.GaussianBlur(0.014 * scale * _SCALE))
    solid = np.asarray(big) > 118
    y, x = np.mgrid[:h * _SCALE, :w * _SCALE].astype(np.float32) / _SCALE
    down = -_spine(drawing) * np.array([1, -1])  # in pixels, away from the head
    top = waist - down * 0.05 * scale
    dx, dy = x - top[0], y - top[1]
    turn = np.arctan2(dx * -down[1] + dy * down[0], dx * down[0] + dy * down[1])  # 0 is straight down
    reach = np.hypot(dx, dy)
    bins = 180
    slot = np.clip(((turn + math.pi) / (2 * math.pi) * bins).astype(int), 0, bins - 1)
    longest = np.zeros(bins)
    np.maximum.at(longest, slot[solid], reach[solid])
    kernel = np.ones(5) / 5
    longest = np.maximum(np.convolve(np.pad(longest, 2, mode="edge"), kernel, "valid"), 1)
    part = reach / np.interp((turn + math.pi) / (2 * math.pi) * bins - 0.5, np.arange(bins), longest)
    below = solid & (part > 0.35)
    if below.sum() < 50:
        return empty
    first, last = (float(v) for v in np.quantile(turn[below], (0.01, 0.99)))
    u = np.clip((turn - first) / max(last - first, 1e-3), 0, 1)
    # The folds are the same in every frame, but no two of them are alike, as in cloth that hangs.
    hang = u + 0.022 * np.sin(part * 5.2 + u * 9) * np.clip(part - 0.3, 0, 1) * (1 - np.abs(2 * u - 1))
    fold = np.clip(np.searchsorted(_FOLDS, hang, "right") - 1, 0, len(_FOLDS) - 2)
    first_, wide = _FOLDS[fold], np.diff(_FOLDS)[fold]
    across = (hang - first_) / wide
    solid &= (part < 0.97 + 0.03 * np.sin(across * math.pi)) | (np.abs(u - 0.5) > 0.4)

    base = np.array([int(skirt.colour[i:i + 2], 16) for i in (1, 3, 5)], float)
    tone = np.ones(solid.shape, np.float32)
    start = _STARTS[fold]  # how far below the sash a fold begins
    open_ = np.clip((part - start) / (1 - start), 0, 1)
    lit = _LIT[fold]
    crest = np.clip((part - start) / 0.12, 0, 1) * np.clip((lit - part) / 0.16, 0, 1)
    tone[(np.abs(across - 0.62) < 0.15 * crest)] = 1.14
    tone[(across < 0.4 * open_ ** 0.8) & (part > start)] = 0.76
    tone[(across < 0.2 * open_ ** 1.3) & (part > start + 0.1)] = 0.58
    # The ink of a fold: thin where the cloth begins to give, thicker towards the hem.
    line = (0.0016 + 0.0052 * open_) * scale / np.maximum(reach * max(last - first, 0.3) * wide, 1)
    tone[(across < line) & (part > start - 0.04) & (fold > 0)] = 0.24
    if last - first < 2.2:  # below the sash lies its shade, but not on a lifted leg
        hem = float(np.median(longest[np.unique(slot[below])]))
        tone[(reach < hem * (0.36 + 0.015 * np.sin(u * 23))) & (u > 0.02)] *= 0.86
    thick = odd(0.0034 * scale * _SCALE)
    tone[solid & ~shrink(np.pad(solid, 9), 2 * thick + 1)[9:-9, 9:-9]] = 0.16
    # Shade leans to blue and light to yellow, as in the painted clothes.
    lean = np.clip(1 - tone, -0.2, 0.5)[..., None] * np.array([-0.16, -0.06, 0.2])
    rgb = np.clip(base * tone[..., None] * (1 + lean), 0, 255).astype(np.uint8)
    picture = Image.fromarray(np.dstack([rgb, np.where(grow(solid, 3), 255, 0).astype(np.uint8)]))
    return np.asarray(picture.resize((w, h), Image.Resampling.BOX)).copy()


def _spine(drawing: Drawing) -> np.ndarray:
    """Which way the chest points, with y up."""
    at = drawing.joints
    way = at["neck"][:2] - (at["hip_r"][:2] + at["hip_l"][:2]) / 2
    return np.asarray(way / max(float(np.hypot(*way)), 1e-6))
