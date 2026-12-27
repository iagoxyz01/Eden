"""Painted figures for games seen from above: the layers of one body from the front, side and back.

``scripts/cut_figures.py`` makes the files. The colours follow the character, as with the fighters.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import Rgba

FOLDER = Path(__file__).parent.parent / "data" / "overworld"
_SHOE = 40  # a lower leg that is not longer than this was painted as a shoe under a robe
OVERLAP = 12.0  # how far a borrowed head reaches over the body, in pixels of the layers
BODIES = {"barbaro": "orc"}  # figures that are the body of another, with a head of their own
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
    return (FOLDER / f"{BODIES.get(name, name)}.json").is_file()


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


@lru_cache(maxsize=16)
def wear(name: str, colours: tuple[tuple[str, str], ...], head: str,
         head_colours: tuple[tuple[str, str], ...]) -> Skin:
    """The body of one figure with the head of another. All were painted over the same mannequin."""
    body, other = _headless(name, colours), load(head, head_colours)
    views = {}
    for key, view in body.views.items():
        donor = other.views[key]
        (x, y), (x0, y0) = view.joints["neck"], donor.joints["neck"]
        layers = dict(view.layers)
        # A collar that was cut away with the old head leaves the body lower: the new head sinks.
        gap = _ends(layers["body"], x)[0] - y - (_ends(donor.layers["head"], x0)[1] - y0)
        shift = x - x0, y - y0 + max(0.0, gap + OVERLAP)
        for part in ("head", "mane"):
            if part in donor.layers:
                taken = donor.layers[part]
                layers[part] = replace(taken, at=(taken.at[0] + shift[0], taken.at[1] + shift[1]))
        views[key] = replace(view, layers=layers)
    return replace(body, views=views)


@lru_cache(maxsize=8)
def _headless(name: str, colours: tuple[tuple[str, str], ...]) -> Skin:
    body = load(name, colours)
    views = {}
    for key, view in body.views.items():
        layers = {}
        for part, layer in view.layers.items():
            if part in ("head", "mane"):
                continue
            if key == "E" and part == "body" and name in BODIES:
                layer = _chinless(layer, view.joints["neck"])
            torn = part in ("body", "back") or (part.startswith("arm") and part.endswith("_1"))
            kept = _whole(layer, part != "back") if torn else layer
            if kept:
                layers[part] = kept
        views[key] = replace(view, layers=layers)
    return replace(body, views=views)


def _boot(pixels: np.ndarray, at: tuple[float, float], ankle: float) -> tuple[
        np.ndarray, tuple[float, float]]:
    """A shaft over a shoe, up into the robe, so that a step does not leave the shoe alone."""
    tall, wide = 48, 15
    columns = np.arange(pixels.shape[1])
    shaft = (np.abs(columns + at[0] - ankle) < wide) & (pixels[5, :, 3] > 200)
    if not shaft.any():
        return pixels, at
    tone = np.median(pixels[5, shaft], axis=0) * (.82, .82, .82, 1)
    left, right = np.flatnonzero(shaft)[[0, -1]]
    out = np.pad(pixels, ((tall, 0), (0, 0), (0, 0)))
    out[:tall + 4, left:right + 1] = tone.astype(np.uint8)
    for edge in (left, left + 1, right - 1, right):
        out[:tall + 4, edge] = (27, 21, 38, 255)
    out[tall + 4:] = pixels[4:]
    return out, (at[0], at[1] - tall)


def _chinless(layer: Layer, neck: tuple[float, float]) -> Layer:
    """Without the piece of a big jaw that stays on the chest, ahead of the neck."""
    pixels = layer.pixels.copy()
    pixels[:max(0, round(neck[1] - layer.at[1])), round(neck[0] - layer.at[0]) + 12:] = 0
    return replace(layer, pixels=pixels)


def _ends(layer: Layer, x: float) -> tuple[float, float]:
    """The top and the bottom of the drawing in the columns around the neck."""
    middle = round(x - layer.at[0])
    rows = np.nonzero((layer.pixels[:, max(0, middle - 12):middle + 13, 3] > 128).mean(axis=1) > .6)[0]
    if not len(rows):
        return layer.at[1], layer.at[1] + len(layer.pixels)
    return float(rows[0]) + layer.at[1], float(rows[-1]) + layer.at[1]


def _whole(layer: Layer, one: bool = True) -> Layer | None:
    """Without the tips and outlines of the old hair; ``one`` keeps the largest piece alone."""
    mask = Image.fromarray(np.where(layer.pixels[..., 3] > 60, 255, 0).astype(np.uint8))
    solid = mask.filter(ImageFilter.MinFilter(7))
    ys, xs = np.nonzero(np.asarray(solid))
    if not len(ys):
        return None
    if one:
        seed = int(np.argmin((ys - np.median(ys)) ** 2 + (xs - np.median(xs)) ** 2))
        ImageDraw.floodfill(solid, (int(xs[seed]), int(ys[seed])), 128)
        solid = solid.point(lambda v: 255 if v == 128 else 0)
    kept = np.asarray(solid.filter(ImageFilter.MaxFilter(11))) > 0
    pixels = np.where(kept[..., None], layer.pixels, 0).astype(np.uint8)
    return Layer(pixels, layer.at, _rim(pixels[..., 3]))


def _rim(alpha: np.ndarray) -> tuple[tuple[float, float], ...]:
    ys, xs = np.nonzero(alpha > 60)
    ends = [int(way.argmax()) for way in (xs, -xs, ys, -ys, xs + ys, xs - ys, ys - xs, -xs - ys)]
    return tuple((float(xs[i]), float(ys[i])) for i in ends) if len(xs) else ((0.0, 0.0),)


@lru_cache(maxsize=8)
def load(name: str, colours: tuple[tuple[str, str], ...]) -> Skin:
    name = BODIES.get(name, name)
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
    hair = np.isin(np.asarray(stuff), [STUFF.index("hair"), STUFF.index("skin")])
    views = {}
    for key, view in note["views"].items():
        layers = {}
        for part, spot in view["layers"].items():
            x, y, w, h = spot["box"]
            pixels = np.pad(sheet[y:y + h, x:x + w], ((2, 2), (2, 2), (0, 0)))
            at = (spot["at"][0] - 2, spot["at"][1] - 2)
            if note["robe"] and part.startswith("leg") and part.endswith("_2") and h < _SHOE:
                pixels, at = _boot(pixels, at, view["joints"][f"ankle_{part[4]}"][0])
            if part != "back":
                layers[part] = Layer(pixels, at, _rim(pixels[..., 3]))
                continue
            # Behind the body hang a cape, which belongs to it, and hair, which goes with the head.
            locks = Image.fromarray(np.pad(hair[y:y + h, x:x + w], 2).astype(np.uint8))
            mane = np.asarray(locks.filter(ImageFilter.ModeFilter(7))) > 0
            for name_, mine in (("mane", mane), ("back", ~mane)):
                kept = np.where(mine[..., None], pixels, 0).astype(np.uint8)
                if (kept[..., 3] > 60).sum() > 40:
                    layers[name_] = Layer(kept, at, _rim(kept[..., 3]))
        views[key] = View(layers, {k: tuple(v) for k, v in view["joints"].items()},
                          tuple(view["foot"]))
    return Skin(views, note["scale"], note["robe"])
