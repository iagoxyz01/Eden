"""Painted figures for games seen from above: the layers of one body from the front, side and back.

``scripts/cut_figures.py`` makes the files. The colours follow the character, as with the fighters.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import Rgba

FOLDER = Path(__file__).parent.parent / "data" / "overworld"
STUFF = ("other", "skin", "hair", "cloth", "accent", "leather", "grey")
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


@dataclass(frozen=True)
class Layer:
    pixels: np.ndarray  # premultiplied
    at: tuple[float, float]  # the top left corner in the picture of the view
    rim: tuple[tuple[float, float], ...]  # its outermost points in eight directions


@dataclass(frozen=True)
class View:
    layers: dict[str, Layer]
    joints: dict[str, tuple[float, float]]
    foot: tuple[float, float]  # the point between the feet


@dataclass(frozen=True)
class Skin:
    views: dict[str, View]
    scale: float  # pixels per body height
    robe: bool


def ready(name: str) -> bool:
    return (FOLDER / f"{name}.json").is_file()


def names() -> list[str]:
    return sorted(p.stem for p in FOLDER.glob("*.json"))


def dye(image: Rgba, stuff: np.ndarray, colours: Mapping[str, str]) -> Rgba:
    """New base colours under the painted light and shadow."""
    out = image.copy()
    light = image[..., :3].astype(np.float32) @ _LUMA / 255
    for index, name in enumerate(STUFF):
        if name not in colours:
            continue
        mask = stuff == index
        if mask.sum() < 20:
            continue
        base = np.array(parse_hex(colours[name]), np.float32) / 255
        level = light[mask] / max(float(np.percentile(light[mask], 72)), .05)
        # White and other pale colours need softer shadows than the drawing has, black needs more light.
        pale = float(base @ _LUMA)
        level = np.where(level < 1, level ** (1.05 - .45 * pale), level)[:, None]
        shine = np.clip(level - 1, 0, 1) * .55
        # Shadows lean towards blue, as painters do.
        cool = np.array([-.03, -.01, .035], np.float32) * np.clip(1 - level, 0, .6)
        made = np.minimum(level, 1) * base * (1 - shine) + shine + cool
        out[mask, :3] = np.clip(made * 255 + .5, 0, 255).astype(np.uint8)
    return out


def _rim(alpha: np.ndarray) -> tuple[tuple[float, float], ...]:
    ys, xs = np.nonzero(alpha > 60)
    ends = [int(way.argmax()) for way in (xs, -xs, ys, -ys, xs + ys, xs - ys, ys - xs, -xs - ys)]
    return tuple((float(xs[i]), float(ys[i])) for i in ends) if len(xs) else ((0.0, 0.0),)


@lru_cache(maxsize=8)
def load(name: str, colours: tuple[tuple[str, str], ...]) -> Skin:
    note = json.loads((FOLDER / f"{name}.json").read_text("utf-8"))
    with Image.open(FOLDER / f"{name}.webp") as image, Image.open(FOLDER / f"{name}.png") as map_:
        painted, stuff, wanted = np.asarray(image.convert("RGBA")), np.asarray(map_), dict(colours)
        sheet = dye(painted, stuff, wanted)
    if "hat" in wanted:  # the cloth on the head has a colour of its own
        for view in note["views"].values():
            x, y, w, h = view["layers"]["head"]["box"]
            there = slice(y, y + h), slice(x, x + w)
            sheet[there] = dye(painted[there], stuff[there], {**wanted, "cloth": wanted["hat"]})
    sheet = np.asarray(Image.fromarray(sheet).convert("RGBa"))
    views = {}
    for key, view in note["views"].items():
        layers = {}
        for part, spot in view["layers"].items():
            x, y, w, h = spot["box"]
            pixels = np.pad(sheet[y:y + h, x:x + w], ((2, 2), (2, 2), (0, 0)))
            layers[part] = Layer(pixels, (spot["at"][0] - 2, spot["at"][1] - 2), _rim(pixels[..., 3]))
        views[key] = View(layers, {k: tuple(v) for k, v in view["joints"].items()},
                          tuple(view["foot"]))
    return Skin(views, note["scale"], note["robe"])
