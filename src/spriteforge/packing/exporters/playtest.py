"""A self-contained web page in which a character is played with the keyboard."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np

from spriteforge.animation.poses import BUILTIN, describe
from spriteforge.domain.base import canonical_json
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.metadata import AssetMetadata
from spriteforge.render.background import background_layers, find_theme
from spriteforge.storage.images import Rgba, png_bytes
from spriteforge.tiles.seamless import material_texture

TEMPLATE = Path(__file__).parents[2] / "api" / "static" / "arena.html"
SCENES = {"luta": ("por do sol", "wood"), "tiro": ("deserto", "sand"),
          "briga_de_rua": ("noite", "stone"), "acao": ("caverna", "stone")}


def _data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _label(name: str) -> list[str]:
    if name not in BUILTIN:
        return [name.replace("_", " "), "Próprias"]
    info = describe(name)
    return [info["label"], info["category"]]


def playtest_page(items: list[tuple[AssetMetadata, CharacterSpec, bytes]]) -> str:
    """One page for one or more ``(metadata, spec, sheet PNG)``, with every image inside."""
    images: dict[str, str] = {}
    characters: list[dict[str, Any]] = []
    for n, (meta, spec, sheet) in enumerate(items):
        if meta.task != "character_animation":
            raise ValueError("only a character animation can be played")
        side = spec.view.kind == "side"
        theme, floor = SCENES.get(spec.genre or "", ("floresta", "grass"))
        images[f"sheet{n}"] = _data_url(sheet)
        if f"floor_{floor}" not in images:
            tile = material_texture(floor, 32, 1)
            opaque = np.full((*tile.shape[:2], 1), 255, dtype=np.uint8)
            images[f"floor_{floor}"] = _data_url(png_bytes(np.concatenate([tile, opaque], -1)))
        layers = []
        if side:
            layers = _scene(images, theme, spec.height)
        characters.append({
            "title": meta.prompt or spec.id, "sheet": f"sheet{n}", "floor": f"floor_{floor}",
            "layers": layers, "side": side, "size": spec.height,
            "labels": {f.animation: _label(f.animation) for f in meta.frames},
            "frames": [{
                "a": f.animation, "d": f.direction, "i": f.index, "x": f.x, "y": f.y, "w": f.w,
                "h": f.h, "px": f.pivot[0], "py": f.pivot[1], "ms": f.duration_ms, "loop": f.loop,
                "s": f.phase, "hurt": f.hurtbox or f.bbox, "hit": f.hitbox,
                "p": {k: [round(a.x), round(a.y)] for k, a in f.anchors.items()
                      if k in ("hand_r", "hand_l", "weapon_tip")},
            } for f in meta.frames]})
    data = canonical_json({"characters": characters, "images": images}).replace("<", "\\u003c")
    return TEMPLATE.read_text("utf-8").replace("/*DATA*/", data, 1)


def _scene(images: dict[str, str], theme: str, size: int) -> list[str]:
    height = round(size * 1.55)
    names = []
    name, values, _ = find_theme(theme)
    layer: Rgba
    for label, layer in background_layers(values, height * 2, height, 3, name == "night"):
        key = f"scene_{name}_{height}_{label}"
        images[key] = _data_url(png_bytes(layer))
        names.append(key)
    return names
