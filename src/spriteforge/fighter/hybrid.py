"""Bodies made of parts from several painted fighters, such as a lion with one gorilla arm.

Every fighter is painted in the same key poses, over the same kind of skeleton. So a part cut from
one drawing fits the same part of another drawing once their joints are lined up.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal, get_args

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.keyposes import LEGS_ONLY, TURNED
from spriteforge.fighter.masks import closed, grow, shrink, waist_of
from spriteforge.fighter.physique import PHYSIQUES, Physique, plain
from spriteforge.pixel.color import parse_hex
from spriteforge.render.raster import Vec
from spriteforge.storage.images import Rgba
from spriteforge.validation.defects import pieces

Part = Literal["head", "arm_near", "arm_far", "legs"]
PARTS: tuple[Part, ...] = get_args(Part)
STANDING = {"idle", *LEGS_ONLY}
TORSO = "torso"
# Where a part hangs, and the joint that shows how large the body around it is.
_HUNG = {"head": "neck", "arm_near": "shoulder", "arm_far": "shoulder", "legs": "hip_r"}


# --- which pixel belongs to which part --------------------------------------------------------
def _capsules(joints: Mapping[str, Vec], physique: Physique) -> list[tuple[float, str, Vec, Vec, float]]:
    """Depth, part, both ends and radius of every piece of the body, as in the mannequin."""
    bulk, size = physique.body.bulk, physique.body.head / 0.135
    at = {k: np.asarray(v[:2]) for k, v in joints.items()}
    depth = {k: float(v[2]) for k, v in joints.items()}
    hip = (at["hip_r"] + at["hip_l"]) / 2
    middle = (depth["hip_r"] + depth["hip_l"]) / 2 + 0.02
    out = []
    near = near_side(joints)
    for side in "rl":
        a, b, c = (at[f"{j}_{side}"] for j in ("hip", "knee", "ankle"))
        z = (depth[f"knee_{side}"] + depth[f"hip_{side}"]) / 2
        toes = c + _unit(c - b) * 0.05
        out += [(z, "legs", a, b, .066 * bulk), (z + .001, "legs", b, toes, .056 * bulk)]
        a, b, c = (at[f"{j}_{side}"] for j in ("shoulder", "elbow", "wrist"))
        part = "arm_near" if side == near else "arm_far"
        z = (depth[f"elbow_{side}"] + depth[f"shoulder_{side}"]) / 2 + (.05 if side == near else -.05)
        fist = c + _unit(c - b) * 0.055
        out += [(z, part, a, b, .046 * bulk), (z + .01, part, b, fist, .044 * bulk)]
    neck = at["neck"]
    chest = neck + (hip - neck) * 0.2
    out.append((middle, TORSO, chest, hip, .088 * bulk + physique.belly * 0.4))
    ears = [at[k] for k in ("ear_r", "ear_l") if k in at]
    head = np.asarray(sum(ears) / len(ears)) if ears else at["nose"]
    out.append((middle + .02, "head", head, at["nose"], .062 * size))
    if physique.neck:
        back = head - _unit(at["nose"] - head) * 0.01
        out += [(middle + .001, TORSO, neck + (hip - neck) * 0.12, (neck + back) / 2, physique.neck),
                (middle + .002, TORSO, (neck + back) / 2, back, (physique.neck + .035) / 2)]
    if physique.snout:
        tip = at["nose"] + _unit(at["nose"] - head) * physique.snout
        out.append((middle + .021, "head", at["nose"], tip, .036 * size))
    return sorted(out, key=lambda c: c[0])


def near_side(joints: Mapping[str, Vec]) -> str:
    """The side of the body that faces the viewer."""
    return "r" if joints["shoulder_r"][2] > joints["shoulder_l"][2] else "l"


def _unit(v: Vec) -> Vec:
    return np.asarray(v / max(float(np.linalg.norm(v)), 1e-6))


def rough_parts(
    drawing: Drawing, physique: Physique, without: Collection[str] = (), grow: float = 1.0,
) -> np.ndarray:
    """The body pieces as flat shapes: 0 is empty, 1 the torso, then PARTS. Front pieces win."""
    h, w = drawing.image.shape[:2]
    out = Image.new("L", (w, h))
    pen = ImageDraw.Draw(out)
    names = [TORSO, *PARTS]
    for _, part, a, b, radius in _capsules(drawing.joints, physique):  # from the back to the front
        if part in without:
            continue
        r, value = radius * drawing.scale * grow, names.index(part) + 1
        ends = [_spot(drawing, a), _spot(drawing, b)]
        pen.line(ends, fill=value, width=max(1, round(r * 2)))
        for x, y in ends:
            pen.ellipse([x - r, y - r, x + r, y + r], fill=value)
    return np.asarray(out)


def part_map(drawing: Drawing, physique: Physique) -> np.ndarray:
    """The part of every pixel. 0 is the torso, then PARTS. Kits bring a careful map with them."""
    if drawing.limbs is not None:
        return drawing.limbs
    rough = rough_parts(drawing, physique)
    labels, known = rough.copy(), rough > 0
    for _ in range(max(rough.shape)):  # the nearest piece takes what lies outside of all of them
        if known.all():
            break
        for axis, move in ((0, 2), (0, -2), (1, 2), (1, -2)):
            near, sure = np.roll(labels, move, axis), np.roll(known, move, axis)
            take = ~known & sure
            labels = np.where(take, near, labels)
            known |= take
    return np.asarray(np.maximum(labels, 1) - 1)


def trace_parts(drawing: Drawing, physique: Physique) -> np.ndarray:
    """A careful part map that follows the drawn outlines. Needs scipy, so kits store the result.

    Every pixel goes to the piece of the body that it reaches most cheaply from the middle of that
    piece, and crossing an outline costs a lot.
    """
    from scipy import ndimage, sparse
    from scipy.sparse.csgraph import dijkstra

    step = 2
    image = drawing.image[::step, ::step].astype(np.float32)
    solid = image[..., 3] > 40
    h, w = solid.shape
    soft = ndimage.gaussian_filter(image[..., :3], (0.7, 0.7, 0))
    edge = sum(np.hypot(ndimage.sobel(soft[..., c], 0), ndimage.sobel(soft[..., c], 1))
               for c in range(3))
    cost = 1 + 25 * np.clip(np.asarray(edge) / 900, 0, 1)
    thin, wide = (rough_parts(drawing, physique, grow=g)[::step, ::step] for g in (0.45, 0.8))
    arms = [PARTS.index(p) + 2 for p in ("arm_near", "arm_far")]
    seeds = np.where((wide == arms[0]) | ((thin == 0) & (wide == arms[1])), wide, thin) * solid
    index = np.arange(h * w).reshape(h, w)
    rows, cols, prices = [], [], []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        ok = solid[a] & solid[b]
        rows.append(index[a][ok])
        cols.append(index[b][ok])
        prices.append(((cost[a] + cost[b]) / 2)[ok])
    graph = sparse.coo_matrix(
        (np.concatenate(prices), (np.concatenate(rows), np.concatenate(cols))), (h * w, h * w)).tocsr()
    labels = np.zeros(h * w, np.uint8)
    best = np.full(h * w, np.inf)
    for value in np.unique(seeds[seeds > 0]):
        reach = dijkstra(graph, directed=False, indices=index[seeds == value], min_only=True)
        reach *= 1.7 if value == 1 else 1  # an arm in front of the chest is the rule
        take = reach < best
        labels[take], best[take] = value, reach[take]
    small = np.maximum(labels, 1).reshape(h, w)
    reach_of_arm = 1.8 if physique.body.bulk < 1.2 else 1.12
    around = rough_parts(drawing, physique, grow=reach_of_arm)[::step, ::step] == arms[0]
    behind = rough_parts(drawing, physique, without=("arm_near",), grow=1.3)[::step, ::step]
    stray = (small == arms[0]) & ~around & (behind > 0)  # an arm does not spread over the belly
    small[stray] = behind[stray]
    far = {"r": "l", "l": "r"}[near_side(drawing.joints)]
    elbow, shoulder = (drawing.joints[f"{k}_{far}"][0] for k in ("elbow", "shoulder"))
    if physique.creature and elbow < shoulder - 0.05:  # drawn back, it does not take the back along
        others = [n for n in (TORSO, *PARTS) if n != "arm_far"]
        around = rough_parts(drawing, physique, others, grow=1.3)[::step, ::step] > 0
        behind = rough_parts(drawing, physique, ("arm_near", "arm_far"), grow=1.3)[::step, ::step]
        stray = (small == arms[1]) & (~around | (behind == 1) & (thin != arms[1]))
        small[stray] = np.maximum(behind[stray], 1)
    if physique.creature:  # its arms are bare, so blue trousers and an orange belt are not arms
        red, green, blue = (image[..., c] / 255 for c in range(3))
        vivid = 1 - image[..., :3].min(-1) / np.maximum(image[..., :3].max(-1), 1)
        y, x = np.mgrid[0:h, 0:w] * step
        waist = np.mean([_spot(drawing, drawing.joints[k]) for k in ("hip_r", "hip_l")], 0)
        near = np.hypot(x - waist[0], y - waist[1]) < 0.2 * drawing.scale
        coat = parse_hex(physique.hide)
        cloth = (blue > red + 0.04) & (blue > green) & (vivid > 0.42)
        if coat[2] >= coat[0]:  # the shadows of black fur are blue too
            cloth &= (vivid > 0.62) & (blue > 0.25) & (rough_parts(
                drawing, physique, without=("arm_near",), grow=1.4)[::step, ::step]
                == PARTS.index("legs") + 2)
        belt = (red > green * 1.35) & (vivid > 0.62) & (red > 0.3) & near
        if physique.red:  # its sash is orange, and nothing else is
            belt &= green - blue > 0.18 * red
        small[np.isin(small, arms) & (cloth | belt) & solid] = PARTS.index("legs") + 2
    small = ndimage.median_filter(small, 5)
    for value in np.unique(small):  # a part is one piece, so a tooth far from an arm is not arm
        pieces, count = ndimage.label((small == value) & solid)
        if count > 1:
            sizes = np.asarray(ndimage.sum_labels(solid, pieces, range(count + 1)))
            sizes[0] = 0
            least = 0.2 * sizes.max() if value in arms else 60
            loose = (sizes[pieces] < least) & (pieces > 0)
            others = (small != value) & solid
            near_by = ndimage.distance_transform_edt(
                ~others, return_distances=False, return_indices=True)
            small[loose] = small[tuple(near_by)][loose]
    where = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    small = small[tuple(where)] - 1  # the soft rim belongs to what it surrounds
    full = drawing.image.shape[:2]
    return np.asarray(np.repeat(np.repeat(small, step, 0), step, 1)[: full[0], : full[1]], np.uint8)


def _spot(drawing: Drawing, point: Vec) -> tuple[float, float]:
    return (drawing.ground[0] + float(point[0]) * drawing.scale,
            drawing.ground[1] - float(point[1]) * drawing.scale)


# --- putting a body together ------------------------------------------------------------------
def graft(
    base: Drawing, physique: Physique, donors: Mapping[Part, tuple[Drawing, Physique]],
    face: Rgba | None = None,
) -> Drawing:
    """Replace parts of a drawing by the same parts of other drawings in the same pose.

    ``face`` is the head without an arm before it, on a picture of the same size.
    """
    names = [TORSO, *PARTS]
    labels = _with_whole_hands(base, part_map(base, physique))
    margin = 160  # a donor's part can be longer than the original
    h, w = base.image.shape[:2]
    size = (w + 2 * margin, h + 2 * margin)
    ground = (base.ground[0] + margin, base.ground[1] + margin)
    order = _order(base, physique)
    layers: dict[str, Image.Image] = {}
    joints = dict(base.joints)
    bare = None  # what the lent arms leave free, painted while its own arms and maps are known
    if all(part.startswith("arm") for part in donors):
        bare = without_arms(base, physique, face)
    for part in order:
        if part in donors:
            donor, other = donors[part]  # type: ignore[index]
            layers[part] = _donated(donor, other, part, base, ground, size, joints)
            continue
        own = base.image.copy()
        own[labels != names.index(part)] = 0
        if part == TORSO and "legs" in donors and not physique.creature:
            own[_down_a_leg(base, own.shape[:2])] = 0
        for gone in donors:  # what the removed part was hiding
            hidden = (labels == names.index(gone)) & (
                rough_parts(base, physique, without=(gone,)) == names.index(part) + 1)
            if gone == "legs" and not physique.creature:
                continue  # the lent legs begin right under the jacket and hide the same
            if part != gone and bare is not None:
                own[hidden] = bare[hidden]
            elif part != gone and hidden.any():
                hidden &= base.image[..., 3] > 0
                if gone == "legs" and part == TORSO and physique.creature and base.stuff is not None:
                    hips = hidden & (base.stuff != MADE_OF.index("skin"))  # its own trousers stay
                    own[hips] = base.image[hips]
                    hidden &= ~hips
                source = own.copy()
                if part == "legs" and base.stuff is not None:  # trousers, not feet
                    source[base.stuff != MADE_OF.index("cloth")] = 0
                made = _fill(source, hidden, base)
                if part == TORSO and physique.creature:  # plain hide, without smears of ink and sash
                    made[hidden, :3] = _calm(made[hidden, :3], own[labels == 0])
                own[hidden] = made[hidden]
        layer = Image.new("RGBA", size)
        layer.paste(Image.fromarray(own), (margin, margin))
        layers[part] = layer
    if "arm_far" in donors:
        far = {"r": "l", "l": "r"}[near_side(base.joints)]
        points = [np.array(ground) + joints[f"{n}_{far}"][:2] * (base.scale, -base.scale)
                  for n in ("shoulder", "elbow", "wrist")]
        front = np.zeros((size[1], size[0]), bool)
        for part in order[order.index("arm_far") + 1:]:
            front |= np.asarray(layers[part].getchannel("A")) > 128
        layers["arm_far"] = _hung(layers["arm_far"], points, base.scale, front)
    canvas = Image.new("RGBA", size)
    map_ = np.zeros((size[1], size[0]), np.uint8)
    stuff = None
    if base.stuff is not None and not physique.creature:  # so that it can still wear a backpack
        stuff, own_stuff = np.zeros_like(map_), np.pad(base.stuff, margin)
    for part in order:
        canvas.alpha_composite(layers[part])
        there = np.asarray(layers[part].getchannel("A")) > 128
        map_[there] = names.index(part)
        if stuff is not None:
            stuff[there] = own_stuff[there] if part not in donors else MADE_OF.index(
                "cloth" if part == "legs" else "other")
    if "legs" in donors and not physique.creature:
        canvas = _hip_gaps(canvas, map_, joints, ground, base.scale)
    box = canvas.getchannel("A").getbbox() or (0, 0, *size)
    return Drawing(np.asarray(canvas.crop(box)), (ground[0] - box[0], ground[1] - box[1]),
                   base.scale, joints, map_[box[1]:box[3], box[0]:box[2]],
                   stuff=None if stuff is None else stuff[box[1]:box[3], box[0]:box[2]],
                   bare=None if bare is None else (bare, base.ground),
                   unmixed=base if "arm_near" in donors and "arm_far" not in donors else None)


def _down_a_leg(drawing: Drawing, shape: tuple[int, ...]) -> np.ndarray:
    """Where a tail of the jacket lies along a leg, which is lost when the leg is another one."""
    y, x = np.mgrid[: shape[0], : shape[1]]
    out = np.zeros(shape, bool)
    neck = np.array(_spot(drawing, drawing.joints["neck"]))
    for side in "rl":
        hip, knee = (np.array(_spot(drawing, drawing.joints[f"{n}_{side}"])) for n in ("hip", "knee"))
        thigh, trunk = knee - hip, neck - hip
        along, up = ((x - hip[0]) * way[0] + (y - hip[1]) * way[1] for way in (thigh, trunk))
        long, tall = np.linalg.norm(thigh) + 1, np.linalg.norm(trunk) + 1
        out |= (along / long > 0.1 * drawing.scale) & (along / long > up / tall)
    if drawing.stuff is not None:
        out &= drawing.stuff != MADE_OF.index("belt")
    return out


def _hip_gaps(
    canvas: Image.Image, map_: np.ndarray, joints: Mapping[str, Vec], ground: tuple[float, float],
    scale: float,
) -> Image.Image:
    """What is left open between a jacket and lent legs becomes trousers, here and in the map."""
    from scipy import ndimage

    image, legs = np.array(canvas), PARTS.index("legs") + 1
    hips = (joints["hip_r"] + joints["hip_l"]) / 2
    y, x = np.mgrid[: image.shape[0], : image.shape[1]]
    about = np.hypot(x - ground[0] - hips[0] * scale, y - ground[1] + hips[1] * scale)
    solid = image[..., 3] > 200
    ways = []
    for part in (0, legs):  # a gap has the jacket on one side and the trousers on the other
        there = ndimage.distance_transform_edt(
            ~(solid & (map_ == part)), return_distances=False, return_indices=True)
        ways.append((there[1] - x, there[0] - y))
    (ax, ay), (bx, by) = ways
    far_a, far_b = np.hypot(ax, ay), np.hypot(bx, by)
    gaps = ~solid & (about < 0.2 * scale) & (np.maximum(far_a, far_b) < 0.05 * scale) & (
        ax * bx + ay * by < -0.5 * far_a * far_b)
    holes, count = ndimage.label(~solid)
    sizes = np.bincount(holes.ravel(), minlength=count + 1)
    small = sizes < (0.05 * scale) ** 2
    small[0] = False
    gaps |= small[holes] & (about < 0.25 * scale)
    cloth = solid & (map_ == legs) & (about < 0.25 * scale)
    if gaps.any() and cloth.any():
        image[gaps] = (*np.median(image[cloth][:, :3], axis=0).round().astype(np.uint8), 255)
        map_[gaps] = legs
    image[~largest(image[..., 3] > 0, 0.015)] = 0  # ends of a jacket tail that lost its middle
    return Image.fromarray(image)


def _calm(made: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Colours for a stretch that nobody drew: mostly the usual lit tone of the body around it."""
    tones = body[body[:, 3] > 200][:, :3]
    tones = tones[tones.max(-1) > 40]
    if len(tones) < 100:
        return made
    light = tones.max(-1)
    plain = np.median(tones[light >= np.quantile(light, 0.6)], 0)
    return np.asarray((made * 0.25 + plain * 0.75).astype(np.uint8))


def _left(mask: np.ndarray) -> np.ndarray:
    """Where the row has a pixel of the mask at this place or before it."""
    out: np.ndarray = np.maximum.accumulate(mask, 1)
    return out


def _trousers_below(
    drawing: Drawing, out: Rgba, made: np.ndarray, sash: _Sash | None, jacket: np.ndarray,
    legs: np.ndarray, darkest: float = 0.1,
) -> None:
    """What was made under the sash in the colour of the jacket turns into trousers, in place."""
    if legs.sum() < 200:
        return
    seen = drawing.image[legs][:, :3].astype(np.float32)
    level = seen.max(-1)
    trousers = np.median(seen[level >= np.median(level)], 0)
    if np.abs(trousers - jacket).max() < 25:
        return
    below = made & (out[..., 3] > 0)
    if sash is not None:
        below &= ~sash.above & ~sash.band
    else:  # a hand hides it: what hangs below the hips is no jacket
        y, x = np.mgrid[: below.shape[0], : below.shape[1]]
        neck, right, left = (np.array(_spot(drawing, drawing.joints[n]))
                             for n in ("neck", "hip_r", "hip_l"))
        hips = (right + left) / 2
        way = (neck - hips) / max(float(np.hypot(*(neck - hips))), 1.0)
        below &= (x - hips[0]) * way[0] + (y - hips[1]) * way[1] < 0
    rgb = out[..., :3].astype(np.float32)
    light = rgb.max(-1, keepdims=True) / 255

    def off(tone: np.ndarray) -> np.ndarray:
        return np.asarray(np.abs(rgb - tone / max(float(tone.max()), 1.0) * light * 255).sum(-1))

    if np.abs(trousers / max(trousers.max(), 1) - jacket / max(jacket.max(), 1)).max() > 0.12:
        below &= off(jacket) < off(trousers)
    else:  # the same hue, only darker or paler
        below &= np.abs(rgb.max(-1) - jacket.max()) < np.abs(rgb.max(-1) - trousers.max())
    share = (rgb.max(-1) / max(float(jacket.max()), 1.0)).clip(darkest, 1.15)
    out[below, :3] = (trousers * share[below][:, None]).clip(0, 255).astype(np.uint8)


def without_arms(drawing: Drawing, physique: Physique, face: Rgba | None = None) -> Rgba:
    """The body with what its arms were hiding painted in, so that an arm can move away.

    ``face`` is the same head, uncovered, on a picture of the same size.
    """
    names = [TORSO, *PARTS]
    if drawing.front:  # the shirt is laid on once the jacket is whole
        before, lay = drawing.front
        plain_ = without_arms(replace(drawing, image=before, front=None), physique, face)
        worn = lay(plain_, plain_[..., 3] > 200)
        if face is not None:  # but it does not go over a chin that an arm was hiding
            chin = (face[..., 3] > 200) & (plain_ == face).all(-1) & np.isin(
                part_map(drawing, physique), [names.index("arm_near"), names.index("arm_far")])
            worn[chin] = plain_[chin]
        return worn
    labels = part_map(drawing, physique)
    arms = (labels == names.index("arm_near")) | (labels == names.index("arm_far"))
    y, x = np.mgrid[: arms.shape[0], : arms.shape[1]]
    for side in "rl":  # a foot kicked as high as the hands is still a foot
        knee, ankle = (np.array(_spot(drawing, drawing.joints[f"{n}_{side}"]))
                       for n in ("knee", "ankle"))
        if drawing.limbs is not None and ankle[1] > drawing.ground[1] - 0.25 * drawing.scale:
            continue  # a hand that hangs beside a foot on the floor is a hand
        toes = ankle + (ankle - knee) * 0.2
        hands = [_spot(drawing, drawing.joints[f"wrist_{s}"]) for s in "rl"]
        foot = np.hypot(x - toes[0], y - toes[1])
        arms &= (foot > 0.09 * drawing.scale) | (
            np.minimum(*(np.hypot(x - h[0], y - h[1]) for h in hands)) < foot)
    arms |= bare_scraps(drawing, physique, labels)
    if drawing.bare is not None and drawing.relief is None:
        body = _laid(drawing.bare, drawing)
        gone = grow(arms, 5)
        out = np.where(gone[..., None], body, drawing.image)
        if face is not None:
            seen = gone & (face[..., 3] > 0)
            out[seen] = face[seen]
            out[_ahead_of(face, drawing, gone | (labels == names.index("head")))] = 0
        out[~largest(out[..., 3] > 0, 0.06)] = 0
        return out
    if drawing.stuff is not None and not physique.creature:  # sleeveless: the jacket stays
        jacket = arms & (drawing.stuff == MADE_OF.index("cloth"))
        arms &= ~grow(shrink(jacket, 15), 15)
    spread = Image.fromarray(arms.astype(np.uint8) * 255)
    wide, unsure = (np.asarray(spread.filter(ImageFilter.BoxBlur(r))) > 0 for r in (2, 7))
    under = rough_parts(drawing, physique, without=("arm_near", "arm_far"),
                        grow=1.12 if physique.creature else 0.86)
    solid = drawing.image[..., 3] > 0
    lap_, about_hips, sash = np.zeros_like(solid), np.zeros_like(solid), None
    if physique.creature and drawing.stuff is not None:  # a fist on the hip hides trousers, not hide
        under, size = under.copy(), ImageFilter.BoxBlur(round(0.05 * drawing.scale))

        def about(stuff: str) -> np.ndarray:
            there = solid & ~wide & (drawing.stuff == MADE_OF.index(stuff))
            return np.asarray(Image.fromarray(there.astype(np.uint8) * 255).filter(size))

        hips = [_spot(drawing, drawing.joints[f"hip_{s}"]) for s in "rl"]
        about_hips = np.hypot(x - hips[0][0], y - hips[0][1]) < 0.25 * drawing.scale
        lap_ = np.minimum(*(np.hypot(x - h[0], y - h[1]) for h in hips)) < 0.16 * drawing.scale
        lap_ &= wide & (about("cloth") > about("skin")) & (under == names.index(TORSO) + 1)
        under[lap_] = names.index("legs") + 1
        sash = _sash(drawing, solid & ~wide)
        if sash is not None:  # over it is hide, unless a lifted thigh is there
            above = wide & sash.above & ~_thighs(drawing) & (under == names.index("legs") + 1)
            under[above] = names.index(TORSO) + 1
            lap_ &= ~above
    elif drawing.stuff is not None and _stands(drawing):  # the jacket ends at the sash behind an arm too
        level = _sash(drawing, solid & ~wide)
        if level is not None:
            legs, trunk = names.index("legs") + 1, names.index(TORSO) + 1
            jacket = shrink((labels == names.index(TORSO)) & solid & ~wide & level.above
                            & (drawing.stuff == MADE_OF.index("cloth")), 5)
            behind = _left(jacket)  # no thigh is before a chest that shows on both sides, nor below it
            between = behind & _left((behind & _left(jacket[:, ::-1])[:, ::-1]).T).T
            close = wide & grow(level.band, 2 * round(0.05 * drawing.scale) + 1) & ~_thighs(drawing)
            under = under.copy()
            under[wide & level.above & (between | close) & (under == legs)] = trunk
            under[close & ~level.above & (under == trunk)] = legs
    light = drawing.image[..., :3].max(-1)
    out = drawing.image.copy()
    out[arms] = 0
    made = np.zeros_like(solid)
    jacket_tone: np.ndarray | None = None
    for part in ("legs", TORSO, "head") if face is None else ("legs", TORSO):
        value = names.index(part)
        hidden = wide & solid & (under == value + 1)
        if part == TORSO and not physique.creature:  # an arm before a bent back has jacket on both sides
            back, lap = (shrink((labels == names.index(n)) & ~arms & solid, 5) for n in (TORSO, "legs"))
            hidden |= (wide & solid & (under != names.index("legs") + 1)
                       & _left(back | lap) & _left(back[:, ::-1])[:, ::-1])
            hidden |= closed(hidden, 15) & wide & solid
        source = (labels == value) & ~unsure & (drawing.image[..., 3] > 200)
        if part != TORSO and physique.creature:  # only what the seen part goes around
            across = 2 * round(0.04 * drawing.scale) + 1
            hidden &= shrink(grow(labels == value, across), across) | lap_
        if part == "head" and physique.creature:  # a neck wears the hide of the nape, not the bare face
            nose = _spot(drawing, drawing.joints["nose"])
            nape = source & (np.hypot(x - nose[0], y - nose[1]) > 0.11 * drawing.scale)
            source = nape if nape.sum() >= 200 else source
        if part == TORSO and physique.creature:  # bare above the sash, and the pale rim is no hide
            bare = source & (light > 40)
            if drawing.stuff is not None:
                bare &= drawing.stuff != MADE_OF.index("cloth")
            if bare.sum() >= 200:
                source = bare & (light < 1.6 * float(np.median(light[bare])))
        if drawing.stuff is not None and part != "head":  # skin and sashes do not spread over a jacket
            source &= drawing.stuff == _mostly(drawing.stuff[source])
        if part != "legs" and physique.red:  # nor do teeth, a throat or orange lights
            scales = source & (drawing.image[..., 0] > 2.2 * drawing.image[..., 1])
            source = scales if scales.sum() >= 200 else source
        if part == TORSO and sash is not None:  # nor does the glow of the sash on the hide beside it
            assert drawing.stuff is not None
            clear = source & ~grow(drawing.stuff == MADE_OF.index("belt"), 11)
            source = clear if clear.sum() >= 200 else source
        if part == TORSO and drawing.relief:
            source &= _above_waist(drawing)
        if not hidden.any() or source.sum() < 200:
            continue
        usual: np.ndarray | float = float(np.median(light[source]))
        if part == "legs":  # dark trousers below a white apron are no ink
            around = box_mean(np.dstack([light * source, source]).astype(np.float32),
                              round(0.02 * drawing.scale))
            usual = np.minimum(usual, around[..., 0] / np.maximum(around[..., 1], 1e-3))
        source &= light > 0.7 * usual  # nor does ink
        own = drawing.image.copy()
        own[~source] = 0
        filled = _fill(own, hidden, drawing)
        if part == TORSO and drawing.stuff is not None and not physique.creature:
            same = (drawing.stuff == _mostly(drawing.stuff[source])) & (labels != names.index("legs"))
            if drawing.relief:
                same &= _above_waist(drawing)
            cloth = drawing.image[same & (light > 40)][:, :3]
            if len(cloth):
                tone = cloth.max(-1)
                plain = np.median(cloth[tone >= np.median(tone)], 0)  # cloth without smears of shadow
                filled[hidden, :3] = (filled[hidden, :3] * 0.3 + plain * 0.7).astype(np.uint8)
                jacket_tone = plain
        out[hidden] = filled[hidden]
        made |= hidden
    made |= _close_shoulders(drawing, physique, labels, out)
    tilted = _tilted_sash(drawing, solid & ~wide) if not physique.creature else None
    if drawing.chest is not None and physique.creature:
        painted = _painted_chest(drawing)
        painted[under == names.index("legs") + 1] = 0  # trousers take the colours of the character
        if sash is not None:  # over the sash he painted some trousers, or the backdrop
            bare = solid & ~wide & (labels == names.index(TORSO)) & (light > 60)
            if drawing.stuff is not None:
                bare &= np.isin(drawing.stuff, [MADE_OF.index(m) for m in ("other", "skin")])
            if bare.sum() >= 200:
                most = np.quantile(_hue(drawing.image)[bare], 0.95, axis=0) + np.array((0.1, 1, 0.04))
                odd = (_hue(painted) > most).any(-1)
                painted[sash.above & about_hips & grow(odd, 5)] = 0
        # The painter also closed the gap between a bent arm and the back, which was backdrop before.
        there = out[..., 3] > 0
        gap = closed(there, 2 * round(0.04 * drawing.scale) + 1) & ~there & ~arms & ~solid
        shown = (made | gap) & (painted[..., 3] > 200)
        out[shown] = painted[shown]
        made |= shown
    elif drawing.chest is not None and jacket_tone is not None and not drawing.relief:
        folds = _painted_chest(drawing)
        shown = made & (folds[..., 3] > 200) & (under != names.index("legs") + 1)
        if tilted is not None:
            shown &= tilted.above
        if shown.sum() >= 200:  # only its folds: the jacket may have been dyed
            level = folds[shown][:, :3].max(-1).astype(np.float32)
            level = (level / max(float(np.quantile(level, 0.7)), 1.0)).clip(0.1, 1.2) ** 0.8
            # On white, the deep shade of a dark uniform looks like dirt.
            pale = float(np.clip((jacket_tone @ (0.299, 0.587, 0.114) / 255 - 0.5) / 0.3, 0, 1))
            soft = np.interp(level, (0.1, 0.3, 0.6, 0.85, 1.2), (0.25, 0.7, 0.86, 0.96, 1.05))
            level = level * (1 - pale) + soft * pale
            out[shown, :3] = (jacket_tone * level[:, None]).clip(0, 255).astype(np.uint8)
    if physique.creature:
        pin = _pinholes(out[..., 3] > 0, 2 * round(0.02 * drawing.scale) + 1)
        hips = [_spot(drawing, drawing.joints[f"hip_{side}"]) for side in "rl"]
        near_hips = np.minimum(*(np.hypot(x - h[0], y - h[1]) for h in hips)) < 0.15 * drawing.scale
        full = out[..., 3] > 0
        pin |= closed(full, 2 * round(0.05 * drawing.scale) + 1) & ~full & arms & near_hips
        if pin.any():  # at the hip, where the hand hid both the sash and the trousers
            out[pin] = _fill(out, pin, drawing)[pin]
            made |= pin
        full, thick = out[..., 3] > 0, 2 * round(0.035 * drawing.scale) + 1
        shard = made & full & about_hips & ~grow(shrink(full, thick), thick)
        out[shard] = 0  # a splinter of trousers beside the hip, where the hand was before the backdrop
        made &= ~shard
        if sash is not None:  # it goes on where the hand or the arm was
            band = wide & (out[..., 3] > 0) & sash.band & ~_thighs(drawing)
            if band.sum() >= 30:
                out[band] = sash.colour[band]
                made |= band
            scrap = wide & about_hips & ~sash.above & ~sash.band
            scrap &= _hide_on_cloth(drawing, out, solid & ~wide)
            if scrap.any():
                own = out.copy()
                own[grow(scrap, 3) | ~solid | sash.above | sash.band] = 0
                out[scrap] = _fill(own, scrap, drawing)[scrap]
                made |= scrap
    else:  # a jacket has no window where an arm was, nor a step in its side
        full = out[..., 3] > 0
        open_ = ~full
        pin = arms & enclosed(full)
        notch = closed(full, 2 * round(0.025 * drawing.scale) + 1) & open_ & arms
        pin |= notch & (under == names.index(TORSO) + 1)
        if drawing.stuff is not None:
            pin |= _hollow_back(drawing, full & np.isin(drawing.stuff, [
                MADE_OF.index(m) for m in ("other", "skin", "cloth", "belt")]) & (
                    labels != names.index("head"))) & grow(arms, 9) & open_
        if pin.any():
            out[pin] = _fill(out, pin, drawing)[pin]
            made |= pin
        nose = _spot(drawing, drawing.joints["nose"])
        kicks = max(drawing.joints[f"ankle_{s}"][1] for s in "rl") > drawing.joints["nose"][1] - 0.12
        kicks &= drawing.joints["neck"][1] - drawing.joints["hip_r"][1] > 0.3  # and does not lie down
        hump = kicks & made & (under != names.index("legs") + 1) & (
            y < nose[1] + 0.055 * drawing.scale) & (
            np.hypot(x - nose[0], y - nose[1]) < 0.12 * drawing.scale)
        if hump.sum() > 0.0015 * drawing.scale**2:  # the shoulder at the mouth goes with its arm
            out[hump] = 0
            made &= ~hump
        belt = _sash(drawing, solid & ~wide) if drawing.stuff is not None and _stands(drawing) else None
        belt = belt or tilted
        if belt is not None:  # the sash goes on where the arm was, between the parts that show
            band = wide & made & (out[..., 3] > 0) & belt.band
            seen = solid & ~wide & (drawing.stuff == MADE_OF.index("belt")) & belt.band
            wide_ = np.nonzero(seen.any(0))[0]
            if not kicks and belt is not tilted:  # who leans back shows the front of it alone
                band &= (x > wide_[0]) & (x < wide_[-1]) if len(wide_) else False
            if band.sum() >= 30:
                out[band] = belt.colour[band]
        if jacket_tone is not None and drawing.stuff is not None and not drawing.belly:
            _trousers_below(drawing, out, made, (
                tilted or _sash(drawing, solid & ~wide)), jacket_tone, (
                solid & ~wide & (labels == names.index("legs"))
                & (drawing.stuff == MADE_OF.index("cloth"))), 0.1 if tilted is None else 1.0)
        full, thick = out[..., 3] > 0, 2 * round(0.014 * drawing.scale) + 1
        fin = made & full & ~grow(shrink(full, thick), thick + 2)
        fin &= largest(fin, 0.2) & (under == names.index("legs") + 1)
        if fin.sum() > 0.0004 * drawing.scale**2:  # the rim of a knee that is not there
            out[fin] = 0
            made &= ~fin
    if drawing.chest is not None and physique.creature:
        # Half clear marks where the painter saw nothing, but an arm needs its shoulder to hang from.
        empty = made & (painted[..., 3] > 60) & (painted[..., 3] < 140)
        for side in "rl":
            joint = _spot(drawing, drawing.joints[f"shoulder_{side}"])
            empty &= np.hypot(x - joint[0], y - joint[1]) > 0.05 * drawing.scale
        out[empty] = 0
    if sash is not None:
        full = out[..., 3] > 0
        near = wide & sash.above & about_hips
        slit = closed(full, 2 * round(0.03 * drawing.scale) + 1) & ~full & near
        if slit.any():  # between the sash and the hide
            out[slit] = _fill(out, slit, drawing)[slit]
            made |= slit
        thin = full & near & ~grow(shrink(full, 2 * round(0.008 * drawing.scale) + 1),
                                   2 * round(0.011 * drawing.scale) + 1)
        out[thin] = 0  # ink that stands alone where the arm was
    if drawing.relief:  # the edges of the plates, or the muscles, go on under the arm
        light = drawing.relief(drawing)
        chest = made & (under == names.index(TORSO) + 1)
        if light.ndim == 3:  # a plate has its own colour
            below, chest = chest & (light[..., 3] == 0), chest & (light[..., 3] > 0)
            pants = (labels == names.index("legs")) & ~unsure & (drawing.image[..., 3] > 200)
            if drawing.stuff is not None:
                pants &= drawing.stuff == MADE_OF.index("cloth")
            if below.any() and pants.sum() >= 200:
                own = drawing.image.copy()
                own[~pants] = 0
                out[below] = _fill(own, below, drawing)[below]
            out[chest, :3] = light[chest, :3]
        else:
            out[chest, :3] = (out[chest, :3] * light[chest, None]).clip(0, 255).astype(np.uint8)
    if face is not None:
        clear = drawing.image[..., 3] < 100
        slit = closed(~clear, 2 * round(0.02 * drawing.scale) + 1) & clear  # between chin and shoulder
        seen = (wide & (arms | (labels == names.index("head"))) | slit) & (face[..., 3] > 0)
        out[seen] = face[seen]
        made &= ~seen
        extra = _ahead_of(face, drawing, wide | clear | (labels == names.index("head")))
        out[extra] = 0
        made &= ~extra
    out[~largest(out[..., 3] > 0, 0.06)] = 0  # what is left of an arm behind the back
    if not physique.creature:  # nor lines of ink that stick out where it was
        trunk, loose = made & (under != names.index("legs") + 1), np.zeros_like(solid)
        if drawing.stuff is not None:
            loose = solid & (drawing.stuff == MADE_OF.index("hair"))
        for _ in range(4):  # a shoulder that nobody drew is round, not a corner
            around = np.asarray(Image.fromarray(np.uint8((out[..., 3] > 0) & ~loose) * 255).filter(
                ImageFilter.BoxBlur(round(0.05 * drawing.scale))))
            out[trunk & (around < 0.42 * 255)] = 0
        full = out[..., 3] > 0
        thin = wide & full & ~grow(shrink(full, 5), 7)
        if drawing.stuff is not None:  # the loose end of a sash is thin too
            thin &= drawing.stuff != MADE_OF.index("belt")
        out[thin] = 0
    inside = np.asarray(Image.fromarray(out[..., 3]).filter(ImageFilter.BoxBlur(2))) > 245
    out[made & ~inside, :3] = (out[made & ~inside, :3] * 0.25).astype(np.uint8)  # its new outline
    return out


def _hollow_back(drawing: Drawing, trunk: np.ndarray) -> np.ndarray:
    """What is missing behind an arm to a back that goes in one bow from the shoulder to the waist."""
    out = np.zeros_like(trunk)
    neck, hip = (_spot(drawing, drawing.joints[n]) for n in ("neck", "hip_r"))
    rows = np.arange(max(round(neck[1] + 0.05 * drawing.scale), 0), min(round(hip[1]), len(trunk)))
    rows = rows[trunk[rows].any(1)]
    if len(rows) < 3 or abs(neck[0] - hip[0]) > 0.9 * abs(neck[1] - hip[1]):
        return out
    edge = trunk[rows].argmax(1)
    bow: list[int] = []  # the rows that a thread round the back would touch
    for i in range(len(rows)):
        while len(bow) > 1 and ((edge[bow[-1]] - edge[bow[-2]]) * (rows[i] - rows[bow[-2]])
                                >= (edge[i] - edge[bow[-2]]) * (rows[bow[-1]] - rows[bow[-2]])):
            bow.pop()
        bow.append(i)
    thread = np.interp(rows, rows[bow], edge[bow])
    x = np.arange(trunk.shape[1])
    deep = 0.08 * drawing.scale
    out[rows] = (x >= thread[:, None]) & (x < thread[:, None] + deep) & (edge - thread < deep)[:, None]
    return out


def _ahead_of(face: Rgba, drawing: Drawing, loose: np.ndarray) -> np.ndarray:
    """What is left before the nose of an arm that was raised beside the face."""
    y, x = np.mgrid[: loose.shape[0], : loose.shape[1]]
    nose = _spot(drawing, drawing.joints["nose"])
    near = (x > nose[0]) & (y < nose[1] + 0.03 * drawing.scale)
    near &= np.hypot(x - nose[0], y - nose[1]) < 0.16 * drawing.scale
    return np.asarray(loose & near & (face[..., 3] == 0))


@dataclass(frozen=True)
class _Sash:
    """Where the sash goes round the waist, also where nobody drew it."""

    band: np.ndarray
    above: np.ndarray
    colour: Rgba


def _stands(drawing: Drawing) -> bool:
    """On one straight leg at least: folded thighs would lie before the sash."""
    at = drawing.joints
    return bool(at["hip_r"][1] - min(at["ankle_r"][1], at["ankle_l"][1]) > 0.33)


def _thighs(drawing: Drawing) -> np.ndarray:
    """The thighs without the hips: a lifted one hides the sash."""
    y, x = np.mgrid[: drawing.image.shape[0], : drawing.image.shape[1]]
    out = np.zeros(x.shape, bool)
    for side in "rl":
        hip, knee = (np.array(_spot(drawing, drawing.joints[f"{n}_{side}"])) for n in ("hip", "knee"))
        start = hip + (knee - hip) * 0.35
        way = knee - start
        share = np.clip(((x - start[0]) * way[0] + (y - start[1]) * way[1]) / max(way @ way, 1.0), 0, 1)
        far = np.hypot(x - start[0] - share * way[0], y - start[1] - share * way[1])
        out |= far < 0.1 * drawing.scale
    return out


def _sash(drawing: Drawing, seen: np.ndarray, level: bool = False) -> _Sash | None:
    """The sash of a creature, from the part of it that is ``seen``.

    With ``level`` a scrap of it is enough: the rest goes straight across the back from there.
    """
    assert drawing.stuff is not None
    y, x = np.mgrid[: seen.shape[0], : seen.shape[1]]
    neck, right, left = (np.array(_spot(drawing, drawing.joints[n])) for n in ("neck", "hip_r", "hip_l"))
    hips = (right + left) / 2
    way = (neck - hips) / max(float(np.hypot(*(neck - hips))), 1.0)
    up = (x - hips[0]) * way[0] + (y - hips[1]) * way[1]
    side = (x - hips[0]) * way[1] - (y - hips[1]) * way[0]
    belt = seen & (drawing.stuff == MADE_OF.index("belt")) & (np.hypot(up, side) < 0.3 * drawing.scale)
    if level:
        if belt.sum() < 0.0004 * drawing.scale**2:
            return None
        low, top = (float(v) for v in np.quantile(up[belt], (0.1, 0.9)))
        deep = float(np.clip(top - low, 0.03 * drawing.scale, 0.05 * drawing.scale))
        return _band(drawing, belt, (low + top + deep) / 2 - up, deep)
    found = waist_of(up, side, belt, beyond=0.12 * drawing.scale)
    if found is None or found[1] < 0.07 * drawing.scale:
        return None
    if np.ptp(found[0]) > 0.45 * (found[1] + 0.24 * drawing.scale):  # a loose end, not the waist
        return None
    depth = found[0] - up
    # Its hanging ends are narrow: the band is as deep as most of its width is filled.
    columns = max(int(found[1]), 1)
    filled = [(belt & (depth >= d) & (depth < d + 1)).sum() > 0.5 * columns
              for d in range(round(0.09 * drawing.scale))]
    deep = float(max((d for d, full in enumerate(filled) if full), default=0) + 1)
    if deep < 0.02 * drawing.scale:  # thin, or full of folds: as deep as it would be without them
        area = (belt & (np.abs(depth) < 0.04 * drawing.scale)).sum() / columns
        deep = float(np.clip(area, 0.02 * drawing.scale, 0.04 * drawing.scale))
    return _band(drawing, belt, depth, deep)


def _tilted_sash(drawing: Drawing, seen: np.ndarray) -> _Sash | None:
    """The sash of somebody who leans back in a kick with an arm across the hip."""
    at = drawing.joints
    hip, neck = (at["hip_r"] + at["hip_l"])[:2] / 2, at["neck"][:2]
    leans = abs(neck[0] - hip[0]) > 0.5 * abs(neck[1] - hip[1]) and neck[1] - hip[1] > 0.15
    kicks = max(at[f"ankle_{s}"][1] for s in "rl") > hip[1] - 0.05
    if drawing.stuff is None or drawing.belly or not (leans and kicks):
        return None
    return None if _sash(drawing, seen) else _sash(drawing, seen, level=True)


def _band(drawing: Drawing, belt: np.ndarray, depth: np.ndarray, deep: float) -> _Sash:
    """A sash as ``deep`` as this, in the colour of the seen ``belt``."""
    tones = drawing.image[belt][:, :3]
    tone = np.median(tones[tones.max(-1) >= np.median(tones.max(-1))], 0)
    line = max(0.004 * drawing.scale, 1.0)
    high = 0.15 * deep  # the line runs a little under the upper edge
    shade = np.where(depth > deep * 0.7, 0.8, 1.0)
    shade[(depth < line - high) | (depth > deep - line)] = 0.25
    colour = np.zeros_like(drawing.image)
    colour[..., :3] = (tone * shade[..., None]).astype(np.uint8)
    colour[..., 3] = 255
    return _Sash((depth >= -high) & (depth <= deep), depth < -high, colour)


def _hue(image: Rgba) -> np.ndarray:
    """The share of red, green and blue in each pixel, however bright it is."""
    colour = image[..., :3].astype(np.float32) + 4
    return np.asarray(colour / colour.sum(-1, keepdims=True))


def _hide_on_cloth(drawing: Drawing, image: Rgba, seen: np.ndarray) -> np.ndarray:
    """Where ``image`` has the colour of the hide rather than that of the trousers."""
    assert drawing.stuff is not None
    light = drawing.image[..., :3].max(-1)
    tones = []
    for made in ("cloth", "other"):
        there = seen & (light > 40) & (drawing.stuff == MADE_OF.index(made))
        if there.sum() < 200:
            return np.zeros(seen.shape, bool)
        tones.append(np.median(_hue(drawing.image)[there], 0))
    cloth, hide = tones
    if np.abs(cloth - hide).sum() < 0.15:  # grey on grey: nothing to tell them apart
        return np.zeros(seen.shape, bool)
    far = [np.abs(_hue(image) - tone).sum(-1) for tone in (cloth, hide)]
    odd = (image[..., 3] > 0) & (image[..., :3].max(-1) > 60) & (far[1] < far[0])
    return np.asarray(grow(shrink(odd, 3), 7) & (image[..., 3] > 0))


def _painted_chest(drawing: Drawing) -> Rgba:
    """The chest that was painted without the arms, laid out on a picture of the size of the pose."""
    assert drawing.chest is not None
    return _laid(drawing.chest, drawing)


def _laid(picture: tuple[Rgba, tuple[float, float]], drawing: Drawing) -> Rgba:
    """A picture of the same fighter, with its own ground point, on one of the size of the pose."""
    chest, out = picture[0], np.zeros_like(drawing.image)
    dx, dy = (round(g - c) for g, c in zip(drawing.ground, picture[1], strict=True))
    top, left = max(dy, 0), max(dx, 0)
    part = chest[max(-dy, 0):, max(-dx, 0):][: out.shape[0] - top, : out.shape[1] - left]
    out[top: top + part.shape[0], left: left + part.shape[1]] = part
    return out


def _above_waist(drawing: Drawing) -> np.ndarray:
    """A bare or plated chest has another colour than the trousers, though both are marked as cloth."""
    y, x = np.mgrid[: drawing.image.shape[0], : drawing.image.shape[1]]
    neck, right, left = (np.array(_spot(drawing, drawing.joints[n])) for n in ("neck", "hip_r", "hip_l"))
    hips = (right + left) / 2
    way = neck - hips
    share = ((x - hips[0]) * way[0] + (y - hips[1]) * way[1]) / max(float(way @ way), 1.0)
    return np.asarray(share > 0.28)


def _mostly(stuff: np.ndarray) -> int:
    """What most of a part is made of, however wide its sash is."""
    counts = np.bincount(stuff, minlength=len(MADE_OF))
    counts[MADE_OF.index("belt")] = 0
    return int(np.argmax(counts))


def _close_shoulders(drawing: Drawing, physique: Physique, labels: np.ndarray, body: Rgba) -> np.ndarray:
    """Paint the neck and the jacket (or hide) up to both shoulders, where there is nothing yet.

    An arm that moves away uncovers them, and no drawing shows them. Returns what is new.
    """
    size, scale = (labels.shape[1], labels.shape[0]), drawing.scale
    at = {k: np.array(_spot(drawing, v)) for k, v in drawing.joints.items()}
    neck, hip = at["neck"], (at["hip_r"] + at["hip_l"]) / 2
    ears = [at[k] for k in ("ear_r", "ear_l") if k in at]
    head = np.asarray(sum(ears) / len(ears)) if ears else at["nose"]
    up = (neck - hip) / max(float(np.hypot(*(neck - hip))), 1e-6) * scale
    ball = 0.036 * physique.body.bulk
    top = neck + up * 0.06
    trunk, throat = Image.new("L", size), Image.new("L", size)
    pen = ImageDraw.Draw(trunk)

    def stroke(on: ImageDraw.ImageDraw, a: np.ndarray, b: np.ndarray, radius: float) -> None:
        r = radius * scale
        on.line([*a, *b], fill=255, width=max(1, round(2 * r)))
        for x, y in (a, b):
            on.ellipse([x - r, y - r, x + r, y + r], fill=255)

    waist = neck + (hip - neck) * 0.75
    near = near_side(drawing.joints)
    for side in "rl":
        joint, r, low = at[f"shoulder_{side}"], ball, waist
        if side != near:  # only as far as the arm behind it begins
            out = joint - neck
            reach = max(float(np.hypot(*out)), 1e-6)
            joint = neck + out / reach * max(reach - 0.022 * physique.body.bulk * scale, reach * 0.5)
            r, low = ball * 0.7, neck + (waist - neck) * 0.4
        pen.polygon([*map(tuple, (top, joint + up * r, joint, low, neck))], fill=255)
        stroke(pen, neck, joint, r)
        stroke(pen, joint, joint + (low - joint) * 0.45, r * 0.8)
    stroke(ImageDraw.Draw(throat), neck, head + (neck - head) * 0.3, 0.034 * physique.body.bulk ** 0.5)

    empty = body[..., 3] < 128
    notch = round(0.012 * scale) * 2 + 1
    whole = shrink(grow(~empty, notch), notch)  # notches in its sides are closed too
    y, x = np.mgrid[: labels.shape[0], : labels.shape[1]]
    below = (x - neck[0]) * up[0] + (y - neck[1]) * up[1] < -0.02 * scale ** 2
    closed = whole & below & (labels != PARTS.index("head") + 1) & (
        _along(x, y, neck, hip) < 0.13 * physique.body.bulk ** 0.5 * scale)
    done = np.zeros(labels.shape, bool)
    solid = drawing.image[..., 3] > 200
    light = drawing.image[..., :3].max(-1)
    chest = (labels == 0) & solid
    if drawing.relief:
        chest &= _above_waist(drawing)
    parts = [((np.asarray(trunk) > 0) | closed, chest, "most")]
    if drawing.stuff is not None and not physique.creature:
        skin = drawing.stuff == MADE_OF.index("skin")
        parts.insert(0, ((np.asarray(throat) > 0) & (np.asarray(trunk) == 0), skin & solid, "skin"))
    for shape, source, kind in parts:
        hole = shape & empty & ~done
        if kind == "most" and drawing.stuff is not None and source.any():
            source &= drawing.stuff == _mostly(drawing.stuff[source])
        if hole.sum() < 4 or source.sum() < 100:
            continue
        usual = float(np.median(light[source]))
        source &= (light > 0.75 * usual) & (light < 1.25 * usual)
        own = drawing.image.copy()
        own[~source] = 0
        shade = 0.82 if kind == "skin" else 0.94  # it lies behind
        colour = _fill(own, hole, drawing, solid=True)[hole]
        body[hole, :3] = (colour[:, :3] * shade).astype(np.uint8)
        body[hole, 3] = 255
        done |= hole
    return done


def _throat(drawing: Drawing, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Where a jacket shows skin: the neck, and the opening below it."""
    neck, nose = (np.array(_spot(drawing, drawing.joints[n])) for n in ("neck", "nose"))
    ahead = 1.0 if nose[0] >= neck[0] else -1.0
    below = neck + np.array([0.025 * ahead, 0.07]) * drawing.scale
    chin = neck + (nose - neck) * 0.4
    return np.asarray((_along(x, y, chin, nose) < 0.045 * drawing.scale)
                      | (_along(x, y, neck, below) < 0.03 * drawing.scale))


def _along(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How far every pixel is from a line between two points."""
    way = b - a
    share = np.clip(((x - a[0]) * way[0] + (y - a[1]) * way[1]) / max(float(way @ way), 1.0), 0, 1)
    return np.asarray(np.hypot(x - a[0] - share * way[0], y - a[1] - share * way[1]))


def bare_scraps(drawing: Drawing, physique: Physique, labels: np.ndarray) -> np.ndarray:
    """Bits of an arm that were taken for a jacket: bare skin or bandage away from neck and feet."""
    none = np.zeros(labels.shape, bool)
    torso = (labels == 0) & (drawing.image[..., 3] > 0)
    if drawing.stuff is None or physique.creature or not torso.any():
        return none
    skin, cloth, wraps = (MADE_OF.index(m) for m in ("skin", "cloth", "wraps"))
    if (drawing.stuff[torso] == cloth).mean() < 0.5:  # a bare chest
        return none
    y, x = np.mgrid[: labels.shape[0], : labels.shape[1]]

    def away(joint: str, least: float) -> np.ndarray:
        at = _spot(drawing, drawing.joints[joint])
        return np.asarray(np.hypot(x - at[0], y - at[1]) > least * drawing.scale)

    legs = labels == PARTS.index("legs") + 1
    throat = _throat(drawing, x, y)
    flesh = drawing.stuff == skin
    chest = flesh & torso & throat
    head, arms = (flesh & np.isin(labels, [PARTS.index(p) + 1 for p in parts])
                  for parts in (("head",), ("arm_near", "arm_far")))
    throat &= ~(_spread(arms, chest) & ~_spread(head, chest))  # the top of a shoulder beside the collar
    bare = np.isin(drawing.stuff, [skin, wraps]) & (torso | legs) & ~throat
    limbs = np.isin(labels, [PARTS.index(p) + 1 for p in ("arm_near", "arm_far")])
    bare &= grow(shrink(bare, 3), 5) | grow(limbs, 7)  # the skin-coloured rim of a sash is no arm
    bare &= ~_bare_shins(drawing, legs & flesh, x, y)
    return np.asarray(bare & away("ankle_r", 0.16) & away("ankle_l", 0.16))


def _bare_shins(drawing: Drawing, skin: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The legs below shorts, a skirt or a pair of torn trousers, where the skin follows the bone."""
    out = np.zeros_like(skin)
    for side in "rl":
        hip, knee, ankle = (np.array(_spot(drawing, drawing.joints[f"{n}_{side}"]))
                            for n in ("hip", "knee", "ankle"))
        far = _along(x, y, knee, ankle)
        bone = far < 0.012 * drawing.scale
        if (skin & bone).sum() > 0.5 * bone.sum():
            out |= np.minimum(far, _along(x, y, knee + (hip - knee) * 0.4, knee)) < 0.075 * drawing.scale
    return np.asarray(out & skin)


def _spread(start: np.ndarray, into: np.ndarray) -> np.ndarray:
    """The pixels of ``into`` that ``start`` touches, straight or through others."""
    out = np.zeros_like(into)
    if not into.any():
        return out
    y, x = np.nonzero(into)
    box = slice(max(y.min() - 1, 0), y.max() + 2), slice(max(x.min() - 1, 0), x.max() + 2)
    found, area = start[box], into[box]
    while True:
        wide = np.asarray(Image.fromarray(found).convert("L").filter(ImageFilter.MaxFilter(3))) > 0
        more = found | (wide & area)
        if (more == found).all():
            break
        found = more
    out[box] = found & area
    return out


def _order(drawing: Drawing, physique: Physique) -> list[str]:
    """Parts from the back to the front."""
    depth: dict[str, list[float]] = {}
    for z, part, *_ in _capsules(drawing.joints, physique):
        depth.setdefault(part, []).append(z)
    depth["arm_far"] = [-9.0]
    depth["arm_near"] = [9.0]
    return sorted(depth, key=lambda part: sum(depth[part]) / len(depth[part]))


def _donated(
    donor: Drawing, physique: Physique, part: str, base: Drawing, ground: tuple[float, float],
    size: tuple[int, int], joints: dict[str, Vec],
) -> Image.Image:
    """One part of another fighter, moved so that it hangs from the same joint."""
    labels = part_map(donor, physique)
    mask = labels == [TORSO, *PARTS].index(part)
    if part == "head" and physique.neck and physique.snout:  # it sits ahead of the neck, not on it
        mask |= (labels == 0) & _nape(donor, physique, mask.shape)
    if physique.creature and part.startswith("arm") and donor.stuff is not None:
        mask &= ~np.isin(donor.stuff, [MADE_OF.index(m) for m in ("cloth", "belt")])  # a sash beside it
    image = cut_part(donor.image, mask)
    if part == "arm_far":
        image = _behind_the_near_arm(donor, physique, labels, image)
    elif part == "arm_near":
        image[~largest(image[..., 3] > 0, 0.4)] = 0
    hung = _HUNG[part]
    here = there = hung
    if part.startswith("arm"):
        near = part == "arm_near"
        side, other = near_side(base.joints), near_side(donor.joints)
        flip = {"r": "l", "l": "r"}
        here = f"shoulder_{side if near else flip[side]}"
        there = f"shoulder_{other if near else flip[other]}"
        for joint in ("elbow", "wrist"):
            joints[here.replace("shoulder", joint)] = (
                donor.joints[there.replace("shoulder", joint)] - donor.joints[there]
                + base.joints[here])
    zoom = base.scale / donor.scale
    ax, ay = _spot(donor, donor.joints[there])
    bx = ground[0] + float(base.joints[here][0]) * base.scale
    by = ground[1] - float(base.joints[here][1]) * base.scale
    pre = image.astype(np.float32)
    pre[..., :3] *= pre[..., 3:] / 255
    moved = Image.fromarray(pre.round().astype(np.uint8)).transform(
        size, Image.Transform.AFFINE,
        (1 / zoom, 0, ax - bx / zoom, 0, 1 / zoom, ay - by / zoom), Image.Resampling.BICUBIC)
    a = np.asarray(moved, np.float32)
    a = np.dstack([np.where(a[..., 3:] > 0, a[..., :3] * 255 / np.maximum(a[..., 3:], 1), 0), a[..., 3]])
    return Image.fromarray(a.clip(0, 255).round().astype(np.uint8))


def _hung(arm: Image.Image, points: list[np.ndarray], scale: float, front: np.ndarray) -> Image.Image:
    """The far arm with its upper half, which the wider chest of its owner was hiding.

    ``front`` is what goes before it. An arm that comes out from there needs nothing.
    """
    art = np.array(arm)
    art[~largest(art[..., 3] > 0, 0.1)] = 0
    shoulder, elbow, wrist = points
    there = art[..., 3] > 128
    y, x = np.mgrid[: there.shape[0], : there.shape[1]]

    def at(point: np.ndarray, reach: float) -> bool:
        return bool((there & (np.hypot(x - point[0], y - point[1]) < reach)).any())

    bare = [t for t in np.linspace(0.1, 1, 10)
            if not at(shoulder + (elbow - shoulder) * t, 0.012 * scale)]
    tucked = (there & front).sum() > (0.05 * scale) ** 2
    if not bare or not at(wrist, 0.05 * scale) or tucked:
        return Image.fromarray(art)
    # It goes only to where the drawn part begins.
    start = np.where(there, np.hypot(x - shoulder[0], y - shoulder[1]), np.inf)
    first = np.unravel_index(int(start.argmin()), start.shape)
    begin = there & (np.hypot(x - first[1], y - first[0]) < 0.06 * scale)
    end = np.array([x[begin].mean(), y[begin].mean()])
    lower = there & (_along(x, y, elbow, wrist) < 0.12 * scale)
    length = max(float(np.hypot(*(wrist - elbow))), 1.0)
    thick = float(np.clip(lower.sum() / length / 2, 0.03 * scale, 0.055 * scale))
    tones = art[there][:, :3]
    light = tones.max(-1)
    tone = np.median(tones[light >= np.quantile(light, 0.4)], 0)
    away = _along(x, y, shoulder, end)
    ink = max(0.005 * scale, 1.5)
    new = (away < thick * 1.05) & (art[..., 3] < 128)
    art[new, :3] = tone * 0.9
    art[new & (away > thick * 1.05 - ink), :3] = tone * 0.2
    art[new, 3] = 255
    return Image.fromarray(art)


def _nape(donor: Drawing, physique: Physique, size: tuple[int, int]) -> np.ndarray:
    """The long neck of a dragon or a crocodile, from its base to the back of the head."""
    at = {k: np.array(_spot(donor, v)) for k, v in donor.joints.items()}
    ears = [at[k] for k in ("ear_r", "ear_l") if k in at]
    back = np.asarray(sum(ears) / len(ears)) if ears else at["nose"]
    y, x = np.mgrid[:size[0], :size[1]]
    return np.asarray(_along(x, y, at["neck"], back) < 1.2 * physique.neck * donor.scale)


def _with_whole_hands(drawing: Drawing, labels: np.ndarray) -> np.ndarray:
    """The part map with bare forearms that were taken for a trouser leg given back to their arms."""
    if drawing.stuff is None:
        return labels
    y, x = np.mgrid[: labels.shape[0], : labels.shape[1]]
    at = {k: np.array(_spot(drawing, v)) for k, v in drawing.joints.items()}
    bare = np.isin(drawing.stuff, [MADE_OF.index(m) for m in ("skin", "wraps", "other")])
    bare &= labels == PARTS.index("legs") + 1
    for side in "rl":
        bare &= np.hypot(x - at[f"ankle_{side}"][0], y - at[f"ankle_{side}"][1]) > 0.2 * drawing.scale
    out, near = labels.copy(), near_side(drawing.joints)
    # the ends of a sash and the hide around them are no hands, even with an arm beside them
    sash = drawing.stuff == MADE_OF.index("belt")
    bare &= ~grow(sash, 2 * round(0.012 * drawing.scale) + 1)
    away = {side: _along(x, y, at[f"elbow_{side}"], at[f"wrist_{side}"]) for side in "rl"}
    bare &= np.minimum(away["r"], away["l"]) < 0.12 * drawing.scale
    if bare.sum() < 0.0004 * drawing.scale ** 2:
        return labels
    wide = np.asarray(Image.fromarray(bare).convert("L").filter(ImageFilter.MaxFilter(7))) > 0
    wide &= labels == PARTS.index("legs") + 1
    far = {"r": "l", "l": "r"}[near]
    out[wide] = np.where(away[near] <= away[far], PARTS.index("arm_near") + 1,
                         PARTS.index("arm_far") + 1)[wide]
    return out


def _behind_the_near_arm(
    donor: Drawing, physique: Physique, labels: np.ndarray, image: Rgba,
) -> Rgba:
    """The far arm with the stretch that the near arm or a long snout was hiding, which may show now."""
    far = {"r": "l", "l": "r"}[near_side(donor.joints)]
    ends = [_spot(donor, donor.joints[f"{j}_{far}"]) for j in ("shoulder", "elbow", "wrist")]
    own = (labels == PARTS.index("arm_far") + 1) & (donor.image[..., 3] > 200)
    if own.sum() < 200:
        return image
    size, r = (labels.shape[1], labels.shape[0]), 0.04 * physique.body.bulk * donor.scale
    ink = max(2.0, 0.006 * donor.scale)

    def arm(radius: float) -> np.ndarray:
        flat = Image.new("L", size)
        pen = ImageDraw.Draw(flat)
        for a, b in pairwise(ends):
            pen.line([*a, *b], fill=255, width=max(1, round(2 * radius)))
        for x, y in ends:
            pen.ellipse([x - radius, y - radius, x + radius, y + radius], fill=255)
        return np.asarray(flat) > 0

    before = [PARTS.index("arm_near") + 1, PARTS.index("head") + 1]
    hidden = arm(r) & (image[..., 3] < 255) & grow(np.isin(labels, before), round(ink) * 4 + 1)
    tone = donor.image[own][:, :3]
    light = tone.max(-1)
    colour = np.median(tone[light >= np.median(light)], 0) * 0.85  # it lies in the shade
    under = np.zeros_like(image)
    under[hidden, :3] = colour
    under[hidden & ~arm(r - ink), :3] = colour * 0.2
    under[hidden, 3] = 255
    out = Image.fromarray(under)
    seams = image.copy()  # the cut is no outline here, as the arm goes on
    cut = hidden & (image[..., 3] > 0) & arm(r - ink)
    seams[cut, :3] = colour
    out.alpha_composite(Image.fromarray(seams))
    whole = np.asarray(out).copy()
    whole[~largest(whole[..., 3] > 0, 0.4)] = 0  # no shreds beside it
    return whole


def cut_part(image: Rgba, mask: np.ndarray) -> Rgba:
    """Take a part out with a smooth edge, and ink the cut as if it had been drawn that way."""
    soft = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(3))
    share = np.asarray(soft, np.float32) / 255
    inner = np.asarray(Image.fromarray(image[..., 3]).filter(ImageFilter.BoxBlur(4))) > 250
    out = image.astype(np.float32)
    ink = np.clip((0.78 - share) / 0.12, 0, 1) * inner  # only where the drawing goes on
    out[..., :3] *= 1 - 0.85 * ink[..., None]
    out[..., 3] *= np.clip((share - 0.45) / 0.2, 0, 1)
    return np.asarray(out.round(), dtype=np.uint8)


def _pinholes(mask: np.ndarray, side: int) -> np.ndarray:
    """The holes with the body all around them that are narrower than ``side``."""
    return np.asarray(closed(mask, side) & enclosed(mask))


def enclosed(mask: np.ndarray) -> np.ndarray:
    """What the mask goes all the way around."""
    marks, _ = pieces(~np.pad(mask, 1))
    return np.asarray((marks > 0) & (marks != marks[0, 0]))[1:-1, 1:-1]


def largest(mask: np.ndarray, least: float = 1.0) -> np.ndarray:
    """The biggest piece of a mask, or all that have at least a share of its size. Needs no scipy."""
    small = Image.fromarray(mask.astype(np.uint8) * 255).reduce(3).point(lambda a: 255 if a > 60 else 0)
    marks, sizes = pieces(np.asarray(small) == 255)
    if not len(sizes):
        return mask
    kept = np.concatenate([[False], sizes >= least * sizes.max()])
    keep = Image.fromarray(kept[marks].astype(np.uint8) * 255).resize(
        (small.width * 3, small.height * 3), Image.Resampling.NEAREST)
    wide = np.asarray(keep.filter(ImageFilter.BoxBlur(1)))[: mask.shape[0], : mask.shape[1]] > 0
    return np.asarray(mask & wide)


def _fill(own: Rgba, holes: np.ndarray, base: Drawing, solid: bool = False) -> Rgba:
    """Paint what a removed part was hiding with the colours around it."""
    out = own.copy()
    known = own[..., 3] > 200
    if not known.any():
        return out
    colour = np.where(known[..., None], own[..., :3], 0).astype(np.float32)
    weight = known.astype(np.float32)
    for reach in (4, 12, 36, 108):  # grow the known colours outwards, closest first
        if not (holes & (weight == 0)).any():
            break
        blurred = box_mean(np.dstack([colour, weight]), reach)
        new = (weight == 0) & (blurred[..., 3] > 1e-4)
        colour[new] = blurred[new, :3] / blurred[new, 3:]
        weight[new] = 1
    done = holes & (weight > 0)
    out[done, :3] = colour[done].clip(0, 255).round()
    out[done, 3] = 255 if solid else base.image[done, 3]
    return out


def box_mean(a: np.ndarray, reach: int) -> np.ndarray:
    """A box blur of every channel."""
    for axis in (0, 1):
        total = np.cumsum(a, axis, dtype=np.float64)
        n = a.shape[axis]
        high, low = np.minimum(np.arange(n) + reach, n - 1), np.arange(n) - reach - 1
        a = np.take(total, high, axis) - np.where(
            (low >= 0).reshape([-1 if i == axis else 1 for i in range(3)]),
            np.take(total, np.maximum(low, 0), axis), 0)
    return np.asarray(a, dtype=np.float32)


def combine(
    body: Physique, parts: Mapping[Part, str], load: Callable[[str], dict[str, Drawing]]
) -> dict[str, Drawing]:
    """Every pose of a body with some of its parts taken from other painted fighters."""
    base = load(body.name)
    donors = {part: (load(name), PHYSIQUES[name]) for part, name in parts.items() if name != body.name}
    if not donors:
        return base

    def lender(pose: str, part: Part, who: Physique) -> str:
        return who.arm_from if part.startswith("arm") and who.arm_from and pose in STANDING else pose

    arms_only = all(part.startswith("arm") for part in donors)
    whole = base.get("idle") if arms_only and not body.creature else None

    def face(pose: str, drawing: Drawing) -> Rgba | None:
        if whole is None or pose in TURNED:
            return None
        h, w = drawing.image.shape[:2]
        return turned_head(whole, body, drawing.joints, drawing.ground, drawing.scale, (w, h))

    # A pose that a donor lacks is left out, and the moves use its stand-in for the whole body.
    return {pose: graft(drawing, body, {part: (kit[lender(pose, part, who)], who)
                                        for part, (kit, who) in donors.items()}, face(pose, drawing))
            for pose, drawing in base.items()
            if all(lender(pose, part, who) in kit for part, (kit, who) in donors.items())}


# --- reading the text -------------------------------------------------------------------------
_NOUNS: tuple[tuple[str, str], ...] = (
    ("arms", r"bracos|arms"), ("arm", r"braco|arm"), ("head", r"cabeca|rosto|head"),
    ("legs", r"pernas?|legs?"), ("body", r"corpo|tronco|body|torso"))
_METAL = (r"de (?:metal|aco|ferro)|mecanic[oa]s?|bionic[oa]s?|robotic[oa]s?|cibernetic[oa]s?|"
          r"metalic[oa]s?|metal|mechanical|bionic|robotic|cybernetic")
_CYBORG = r"ciborgues?|cyborgs?"
_ENDS = r"[,;.]|\b(?:e|and|com|with|" + "|".join(p for _, p in _NOUNS) + r")\b"


def parts_of(prompt: str) -> tuple[str | None, dict[Part, str], str]:
    """The body and the parts that a text such as "corpo de leão e um braço de gorila" asks for.

    The last value is the text without them, so that a gorilla arm does not make a gorilla.
    """
    text = plain(prompt)
    text = re.sub(rf"\b(bracos?|pernas?|arms?|legs?) (?:{_METAL})\b", r"\1 de robo", text)
    text = re.sub(rf"\b(?:{_METAL}) (?=(?:arms?|legs?)\b)", "robot ", text)
    # "um braço de gorila e o outro de crocodilo": say the second arm in full
    text = re.sub(r"\b(braco|arm)\b(.*?)\b((?:o )?outro|the other)(?= (?:e )?(?:d[eo]|of|is)\b)",
                  r"\1\2\3 \1", text, count=1)
    rest = text
    body: str | None = None
    found: dict[Part, str] = {}
    known = {p.name: p.asked_by or "atletic[oa]" for p in PHYSIQUES.values()}
    for match in re.finditer(r"\b(?:" + "|".join(p for _, p in _NOUNS) + r")\b", text):
        noun = next(n for n, p in _NOUNS if re.fullmatch(p, match.group()))
        after = re.split(_ENDS, re.sub(r"^\s*,\s*(?=d[eoa]\b)", " ", text[match.end():]))[0]
        before = " ".join(re.split(r"[,;.]", text[:match.start()])[-1].split()[-2:])
        name, words = next(
            ((n, m.group()) for n, w in known.items()  # all of "golem de pedra"
             if (m := re.search(rf"\b(?:{w})(?: d[eo] (?:{w}))*\b", after))),
            (None, ""))
        if not name:  # "gorilla arm"
            name, words = next(
                ((n, m.group()) for n, w in known.items() if PHYSIQUES[n].creature
                 and (m := re.search(rf"\b(?:{w})$", before))), (None, ""))
        if not name:
            continue
        rest = rest.replace(words, " ", 1)
        if noun == "body":
            body = name
        elif noun == "head":
            found["head"] = name
        elif noun == "legs":
            found["legs"] = name
        elif noun == "arms":
            found["arm_near"] = found["arm_far"] = name
        elif "arm_near" in found or "esquerdo" in after or "left" in before:
            found["arm_far"] = name
        else:
            found["arm_near"] = name
    if re.search(rf"\b(?:{_CYBORG})\b", rest):  # a person with something of a machine
        rest = re.sub(rf"\b(?:{_CYBORG})\b", " ", rest)
        found = found or {"arm_near": "robo"}
    return body, found, rest


def draw_parts(drawing: Drawing, physique: Physique) -> Image.Image:
    """A picture of the part map, to check a drawing by eye."""
    colours = np.array([[70, 90, 200], [240, 200, 60], [230, 80, 60], [150, 60, 180], [60, 170, 90]],
                       np.uint8)
    shown = colours[part_map(drawing, physique)] // 2 + drawing.image[..., :3] // 2
    out = Image.fromarray(np.dstack([shown, drawing.image[..., 3]]))
    pen = ImageDraw.Draw(out)
    for _, _, a, b, _ in _capsules(drawing.joints, physique):
        pen.line([_spot(drawing, a), _spot(drawing, b)], fill="white", width=3)
    return out


def turned_head(
    reference: Drawing, physique: Physique, joints: Mapping[str, Vec], ground: tuple[float, float],
    scale: float, size: tuple[int, int],
) -> Rgba:
    """The head of the reference on an empty picture, where another pose has its head.

    A head that never changes is what makes a character recognisable.
    """
    def look(at: Mapping[str, Vec]) -> float:
        ears = [at[k][:2] for k in ("ear_r", "ear_l") if k in at]
        way = at["nose"][:2] - sum(ears) / len(ears)
        return math.atan2(float(way[1]), float(way[0]))

    def middle(at: Mapping[str, Vec]) -> Vec:
        return np.asarray(at["neck"][:2] * 0.35 + at["nose"][:2] * 0.65)

    turn = look(joints) - look(reference.joints)
    head = part_map(reference, physique) == PARTS.index("head") + 1
    if physique.creature and not physique.mane:  # a thick neck stays with the body
        neck, nose = (np.array(_spot(reference, reference.joints[k])) for k in ("neck", "nose"))
        y, x = np.mgrid[0:head.shape[0], 0:head.shape[1]]
        head = head & ((x - neck[0]) * (nose - neck)[0] + (y - neck[1]) * (nose - neck)[1]
                       > 0.015 * reference.scale * float(np.hypot(*(nose - neck))))
    art = cut_part(reference.image, head).astype(np.float32)
    art[..., :3] *= art[..., 3:] / 255
    spot = middle(joints)
    to = np.array([ground[0] + spot[0] * scale, ground[1] - spot[1] * scale])
    at = np.array(_spot(reference, middle(reference.joints)))
    zoom = scale / reference.scale
    c, s = math.cos(turn) / zoom, math.sin(turn) / zoom
    inverse = np.array([[c, -s], [s, c]])
    start = at - inverse @ to
    moved = np.asarray(Image.fromarray(art.round().astype(np.uint8)).transform(
        size, Image.Transform.AFFINE,
        (inverse[0, 0], inverse[0, 1], start[0], inverse[1, 0], inverse[1, 1], start[1]),
        Image.Resampling.BICUBIC), np.float32)
    alpha = moved[..., 3:]
    rgb = np.where(alpha > 0, moved[..., :3] * 255 / np.maximum(alpha, 1), 0)
    return np.asarray(np.concatenate([rgb, alpha], -1).clip(0, 255).round(), dtype=np.uint8)


def covered(
    joints: Mapping[str, Vec], ground: tuple[float, float], scale: float, size: tuple[int, int],
    physique: Physique,
) -> tuple[np.ndarray, np.ndarray]:
    """Where the arms of a pose cover its head, and where any part of the body but the head is."""
    empty = Drawing(np.zeros((size[1], size[0], 4), np.uint8), ground, scale, dict(joints))
    front = np.isin(rough_parts(empty, physique, grow=1.15),
                    [PARTS.index(p) + 2 for p in ("arm_near", "arm_far")])
    return np.asarray(front), np.asarray(rough_parts(empty, physique, without="head", grow=1.2) > 0)


def snapped(drawing: Drawing, physique: Physique) -> Drawing:
    """Move the joints onto the drawn body, because a model may place a pose beside its skeleton."""
    step = 8
    solid = drawing.image[::step, ::step, 3] > 128
    shape = rough_parts(drawing, physique)[::step, ::step] > 0
    reach = round(0.24 * drawing.scale / step)
    pad = np.pad(solid, reach)
    h, w = shape.shape
    best, found = -1.0, (0, 0)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            here = pad[reach + dy: reach + dy + h, reach + dx: reach + dx + w]
            score = float((here & shape).sum()) - 0.4 * math.hypot(dx, dy)
            if score > best:
                best, found = score, (dx, dy)
    move = np.array([found[0], -found[1], 0]) * step / drawing.scale
    return replace(drawing, joints={k: v + move[: len(v)] for k, v in drawing.joints.items()})
