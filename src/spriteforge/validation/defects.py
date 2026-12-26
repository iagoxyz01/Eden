"""Find frames of a painted fighter that look broken, and clean what is safe to clean.

These checks need no model. They notice a loose piece, a colour that no other drawing has and a
silhouette that pops for a single frame. Where the skeleton is known, they also notice a hand that
should be there and is not. They can not tell whether a face is well drawn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from spriteforge.validation.metrics import solid

Mask = NDArray[np.bool_]
Rgba = NDArray[np.uint8]
LOOSE = 0.012  # share of the body that may float beside it: hair, a drop of an effect
STRANGE = 0.02  # share of the body in a colour that the other drawings do not have
POP = 0.3  # how much larger or smaller one frame may be than both neighbours; a turn makes 0.25

LABELS = {"loose": "pedaço solto", "colour": "mancha de cor", "pop": "tamanho pula",
          "limb": "mão ausente"}
METRICS = {"loose": "loose_part", "colour": "strange_colour", "pop": "size_pop",
           "limb": "missing_limb"}
REACH = 0.07  # how far from its joint a hand may be drawn, as a share of the tallest silhouette

Spots = list[tuple[float, float]]  # where the skeleton has the hands


@dataclass(frozen=True)
class Defect:
    frame: str
    kind: str
    amount: float


def pieces(mask: Mask) -> tuple[NDArray[np.int32], NDArray[np.int64]]:
    """Label the connected pieces of a mask (8 neighbours) from its runs, and count their pixels."""
    h, w = mask.shape
    edge = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(edge == 1)
    ends = np.nonzero(edge == -1)[1]
    parent = list(range(len(rows)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(rows, np.arange(h + 1))
    begin, stop = starts.tolist(), ends.tolist()
    for y in range(1, h):
        i, j = int(first[y - 1]), int(first[y])
        above, here = j, int(first[y + 1])
        while i < above and j < here:
            if begin[i] <= stop[j] and begin[j] <= stop[i]:
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)
            if stop[i] < stop[j]:
                i += 1
            else:
                j += 1
    tops = np.array([root(i) for i in range(len(parent))], dtype=np.int64)
    names, tags = np.unique(tops, return_inverse=True)
    sizes = np.bincount(tags.reshape(-1), ends - starts, minlength=len(names)).astype(np.int64)
    marks = np.zeros((h, w + 1), np.int32)
    np.add.at(marks, (rows, starts), tags.reshape(-1) + 1)
    np.add.at(marks, (rows, ends), -(tags.reshape(-1) + 1))
    return np.cumsum(marks, axis=1, dtype=np.int32)[:, :w], sizes


def loose_share(image: Rgba) -> float:
    """Share of the visible pixels that do not touch the largest piece."""
    small = solid(image[::2, ::2])
    _, sizes = pieces(small)
    return float(1 - sizes.max() / sizes.sum()) if len(sizes) else 0.0


def sweep_crumbs(image: Rgba, most: float = LOOSE) -> Rgba:
    """Remove small pieces that float beside the body. A large one stays, for a person to judge."""
    box = Image.fromarray(image[..., 3]).getbbox()
    if box is None:
        return image
    seen = np.s_[box[1]:box[3], box[0]:box[2]]  # the grid hangs on the body, not on the canvas
    kept = _swept(image[seen], most)
    if kept is None:
        return image
    out = image.copy()
    out[seen] = kept
    return out


def _swept(image: Rgba, most: float) -> Rgba | None:
    zoom = 3
    alpha = Image.fromarray(image[..., 3])
    small = np.asarray(alpha.reduce(zoom)) > 40
    marks, sizes = pieces(small)
    if len(sizes) < 2:
        return None
    main = int(sizes.argmax())
    crumbs = [i + 1 for i, n in enumerate(sizes) if i != main and n < most * sizes[main]]
    if not crumbs:
        return None
    wide = np.isin(marks, crumbs).repeat(zoom, 0).repeat(zoom, 1)[: image.shape[0], : image.shape[1]]
    grown = wide.copy()  # the soft edge goes along
    for axis in (0, 1):
        for step in (-2, 2):
            grown |= np.roll(wide, step, axis)
    body = (marks == main + 1).repeat(zoom, 0).repeat(zoom, 1)[: image.shape[0], : image.shape[1]]
    out = image.copy()
    out[grown & ~body] = 0
    return out


def _colours(image: Rgba) -> NDArray[np.float64]:
    """Share of the body in each of 6 hues, for lively and dark colours apart, and in greys."""
    rgb = image[solid(image)][:, :3].astype(np.float32)[::3] / 255
    if not len(rgb):
        return np.zeros(25)
    top, low = rgb.max(1), rgb.min(1)
    span = np.maximum(top - low, 1e-6)
    red, green, blue = rgb.T
    hue = np.where(top == red, (green - blue) / span % 6,
                   np.where(top == green, (blue - red) / span + 2, (red - green) / span + 4))
    kind = (hue * 2).astype(int) % 12 + 12 * (top < 0.45)
    kind = np.where(span < 0.28 * np.maximum(top, 1e-6), 24, kind)
    return np.asarray(np.bincount(kind, minlength=25) / len(kind))


def missing_limb(mask: Mask, spots: Spots, reach: float) -> float:
    """How far beyond ``reach`` the nearest drawn pixel of the worst hand is, in shares of ``reach``."""
    worst = 0.0
    size = int(3 * reach)
    for x, y in spots:
        left, top = max(0, int(x) - size), max(0, int(y) - size)
        ys, xs = np.nonzero(mask[top:int(y) + size + 1, left:int(x) + size + 1])
        apart = float(np.hypot(xs + left - x, ys + top - y).min()) if len(xs) else 3 * reach
        worst = max(worst, apart / reach - 1)
    return worst


def find_defects(
    clips: dict[str, list[tuple[str, Rgba]]], hands: dict[str, Spots] | None = None
) -> list[Defect]:
    """Defects of every frame, worst first. ``hands`` has the joints of a frame, by its name."""
    out: list[Defect] = []
    frames = [f for clip in clips.values() for f in clip]
    shares = {name: _colours(image) for name, image in frames}
    usual = np.percentile(np.array(list(shares.values())), 92, axis=0) if shares else np.zeros(25)
    for name, image in frames:
        loose = loose_share(image)
        if loose > LOOSE:
            out.append(Defect(name, "loose", round(loose, 4)))
        odd = shares[name] - usual * 1.6
        odd[24] = 0  # white and grey come and go with the light
        extra = float(odd.max())
        if extra > STRANGE:
            out.append(Defect(name, "colour", round(extra, 4)))
    if hands:
        rows = [np.nonzero(solid(image).any(1))[0] for _, image in frames]
        tall = max((int(r[-1] - r[0]) for r in rows if len(r)), default=0)
        for name, image in frames:
            gone = missing_limb(solid(image), hands.get(name, []), REACH * max(tall, 1))
            if gone > 0:
                out.append(Defect(name, "limb", round(gone, 4)))
    for clip in clips.values():
        area = [float(solid(image[::2, ::2]).sum()) for _, image in clip]
        for i in range(1, len(area) - 1):
            before, now, after = area[i - 1:i + 2]
            if before and after and now and abs(before - after) < 0.05 * before:
                change = min(abs(now / before - 1), abs(now / after - 1))
                if change > POP:
                    out.append(Defect(clip[i][0], "pop", round(change, 4)))
    return sorted(out, key=lambda d: -d.amount)
