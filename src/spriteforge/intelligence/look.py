"""What a drawing on a card shows: the colours of skin, hair and clothes around the face it finds.

This is no vision model. It looks for the patch of skin nearest to the top of the picture and reads
the colours above it, on it and below it. Everything it says is a guess for the person to confirm,
and it says nothing when the picture has no clear face (a creature, a helmet, a page of text).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from PIL import Image

from spriteforge.storage.images import Rgba

_SIDE = 220  # pixels of the longer side: enough for colours, and quick
_NAMES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("vermelho", (190, 45, 45)), ("vermelho escuro", (110, 25, 35)), ("azul", (55, 100, 195)),
    ("azul escuro", (30, 45, 105)), ("azul claro", (130, 180, 230)), ("verde", (60, 150, 75)),
    ("verde escuro", (30, 80, 45)), ("amarelo", (228, 192, 60)), ("roxo", (125, 72, 180)),
    ("rosa", (224, 122, 168)), ("laranja", (226, 128, 45)), ("preto", (34, 32, 40)),
    ("branco", (232, 232, 238)), ("cinza", (134, 138, 150)), ("marrom", (112, 70, 42)),
    ("ciano", (63, 185, 198)), ("bege", (207, 180, 138)),
)
_HAIR_NAMES = {"amarelo": "loiro", "bege": "loiro", "laranja": "ruivo", "marrom": "castanho"}
_FEMININE = {"vermelho": "vermelha", "amarelo": "amarela", "roxo": "roxa", "preto": "preta",
             "branco": "branca"}
_GINGER = ("ruivo", (194, 86, 42))


@dataclass(frozen=True)
class Look:
    skin: str | None = None
    hair: str | None = None
    outfit: str | None = None

    def items(self) -> list[tuple[str, str]]:
        found = (("skin", self.skin), ("hair", self.hair), ("outfit", self.outfit))
        return [(key, value) for key, value in found if value]


def look_of(image: Rgba) -> Look:
    small = Image.fromarray(image)
    small.thumbnail((_SIDE, _SIDE), Image.Resampling.BOX)
    pixels = np.asarray(small)
    rgb = pixels[..., :3].astype(np.float32)
    ground = _ground(pixels)
    skin = _skin(rgb) & ~ground
    y, x = np.mgrid[: skin.shape[0], : skin.shape[1]]
    best: tuple[np.ndarray, tuple[int, int, int, int]] | None = None
    for box in _faces(skin):  # a raised fist also is a patch of skin, but it has no hair
        x0, y0, x1, y1 = box
        wide, high = x1 - x0, y1 - y0
        hair = ((x >= x0 - 0.45 * wide) & (x < x1 + 0.45 * wide) & (y >= y0 - 0.6 * high)
                & (y < y0 + 0.45 * high) & ~skin & ~ground)
        crown = hair & (y < y0) & (x >= x0) & (x < x1)
        if best is None:
            best = hair, box
        if crown.sum() > 0.12 * wide * high:
            best = hair, box
            break
    if best is None:
        return Look()
    hair, (x0, y0, x1, y1) = best
    wide, high = x1 - x0, y1 - y0
    flesh = rgb[y0:y1, x0:x1][skin[y0:y1, x0:x1]]
    tone = float(np.percentile(flesh @ np.array([0.299, 0.587, 0.114], np.float32), 65))
    body = ((np.abs(x - (x0 + x1) / 2) < 1.3 * wide) & (y > y1 + 0.3 * high)
            & (y < y1 + 3.6 * high) & ~skin & ~ground)
    least = 0.12 * wide * high
    hair_name = _main_colour(rgb[hair], least, (*_NAMES, _GINGER))
    cloth = _main_colour(rgb[body], least)
    return Look(
        "pele clara" if tone > 165 else "pele morena" if tone > 108 else "pele negra",
        f"cabelo {_HAIR_NAMES.get(hair_name, hair_name)}" if hair_name else None,
        f"roupa {_FEMININE.get(cloth, cloth)}" if cloth else None)


def _ground(pixels: Rgba) -> np.ndarray:
    """See-through pixels, and what has the colour of the border and is joined to it."""
    rgb = pixels[..., :3].astype(np.int32)
    clear = pixels[..., 3] < 128
    edge = np.zeros(clear.shape, bool)
    edge[[0, -1]] = edge[:, [0, -1]] = True
    border = rgb[edge & ~clear]
    if len(border) < 20:
        return np.asarray(clear)
    near = np.abs(rgb - np.median(border, 0)).max(-1) < 26
    return np.asarray(clear | _joined((near | clear) & edge, near | clear))


def _joined(start: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """The pixels of ``inside`` that touch ``start`` through others."""
    seen = start & inside
    while True:
        wide = seen.copy()
        wide[1:] |= seen[:-1]
        wide[:-1] |= seen[1:]
        wide[:, 1:] |= seen[:, :-1]
        wide[:, :-1] |= seen[:, 1:]
        wide &= inside
        if (wide == seen).all():
            return np.asarray(seen)
        seen = wide


def _skin(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    top = rgb.max(-1)
    grey = (top - rgb.min(-1)) / np.maximum(top, 1)
    warm = (g - b) / np.maximum(r - b, 1)  # 0 is red, 1 is yellow
    return np.asarray((r >= g) & (g >= b) & (top > 70) & (grey > 0.1) & (grey < 0.62)
                      & (warm > 0.18) & (warm < 0.72))


def _faces(skin: np.ndarray) -> Iterator[tuple[int, int, int, int]]:
    """The boxes of the patches of skin with the shape and the size of a face, from the top down."""
    left = skin.copy()
    total = skin.sum()
    if total < 60 or total > 0.4 * skin.size:  # none, or a page the colour of parchment
        return
    for _ in range(60):
        spots = np.argwhere(left)
        if not len(spots):
            return
        start = np.zeros_like(left)
        start[tuple(spots[0])] = True
        patch = _joined(start, left)
        left &= ~patch
        if patch.sum() < max(0.03 * total, 30):
            continue
        rows = np.flatnonzero(patch.any(1))
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        x0 = x1 = 0
        for _ in range(3):  # a neck and arms may hang from it: keep a box as high as it is wide
            columns = np.flatnonzero(patch[y0:y1].sum(0) >= 2)
            if len(columns) < 5:
                break
            x0, x1 = int(columns[0]), int(columns[-1]) + 1
            y1 = min(y1, y0 + max(6, round(1.35 * (x1 - x0))))
        if len(columns) < 5 or not 0.6 <= (y1 - y0) / (x1 - x0) <= 2.2:
            continue
        if patch[y0:y1, x0:x1].mean() >= 0.4 and (x1 - x0) <= 0.7 * skin.shape[1]:
            yield x0, y0, x1, y1


def _main_colour(
    colours: np.ndarray, least: float, names: tuple[tuple[str, tuple[int, int, int]], ...] = _NAMES,
) -> str | None:
    """The name that most pixels get. Ink counts only when there is little else."""
    if len(colours) < max(least, 12):
        return None
    table = np.array([c for _, c in names], np.float32)
    weight = np.array([0.8, 1.0, 0.7], np.float32)
    apart = (colours[:, None, :] - table[None]) * weight
    # a shade is the same colour in the dark: hue counts for more than light
    light = apart.mean(-1, keepdims=True)
    distance = ((apart - light) ** 2).sum(-1) + 0.45 * 3 * light[..., 0] ** 2
    count = np.bincount(distance.argmin(1), minlength=len(names)).astype(float)
    black = [n for n, _ in names].index("preto")
    if count[black] < 0.6 * count.sum():
        count[black] *= 0.4
    best = int(count.argmax())
    return names[best][0] if count[best] >= 0.28 * count.sum() else None
