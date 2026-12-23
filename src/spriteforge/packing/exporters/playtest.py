"""A self-contained web page in which a character is played with the keyboard."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngImageFile

from spriteforge.animation.poses import BUILTIN, describe
from spriteforge.domain.base import canonical_json
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.metadata import AssetMetadata, FrameMetadata
from spriteforge.render.background import background_layers, find_theme
from spriteforge.storage.images import Rgba, png_bytes
from spriteforge.tiles.seamless import material_texture

SHEET_WIDTH = 3072
STAGES = Path(__file__).parents[2] / "api" / "static" / "stages"
Place = tuple[int, int, int, int, int, int]  # x, y, w, h on the image; trimmed left and top
TEMPLATE = Path(__file__).parents[2] / "api" / "static" / "arena.html"
SCENES = {"luta": ("por do sol", "wood"), "tiro": ("deserto", "sand"),
          "briga_de_rua": ("noite", "stone"), "acao": ("caverna", "stone")}


def _data_url(data: bytes, kind: str = "png") -> str:
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii")


def _compact(
    sheet: bytes, frames: list[FrameMetadata], effects: dict[str, bytes]
) -> tuple[str, list[Place], dict[str, Place]]:
    """Repack a smooth sheet without its empty margins and repeated drawings, as WebP.

    Returns the image and the places of every frame and every effect on it.
    """
    full = PngImageFile(io.BytesIO(sheet)).convert("RGBA")  # our own file: a giant's is very large
    cuts: list[tuple[int, Image.Image, int, int]] = []
    owner: dict[bytes, int] = {}
    same = []
    cells = [full.crop((f.x, f.y, f.x + f.w, f.y + f.h)) for f in frames]
    cells += [Image.open(io.BytesIO(data)).convert("RGBA") for data in effects.values()]
    for cell in cells:
        left, top, right, bottom = cell.getchannel("A").getbbox() or (0, 0, 1, 1)
        cell = cell.crop((left, top, right, bottom))
        key = cell.tobytes() + bytes(str((left, top, cell.size)), "ascii")
        if key not in owner:
            owner[key] = len(cuts)
            cuts.append((len(cuts), cell, left, top))
        same.append(owner[key])
    places: dict[int, Place] = {}
    x = y = row = 0
    for i, cell, left, top in sorted(cuts, key=lambda c: -c[1].height):
        if x + cell.width > SHEET_WIDTH:
            x, y, row = 0, y + row + 2, 0
        places[i] = (x, y, cell.width, cell.height, left, top)
        x, row = x + cell.width + 2, max(row, cell.height)
    packed = Image.new("RGBA", (SHEET_WIDTH, y + row))
    for i, cell, _, _ in cuts:
        packed.paste(cell, places[i][:2])
    out = io.BytesIO()
    packed.save(out, "WEBP", quality=90, method=4)
    return _data_url(out.getvalue(), "webp"), [places[i] for i in same[:len(frames)]], {
        name: places[i] for name, i in zip(effects, same[len(frames):], strict=True)}


def _label(name: str) -> list[str]:
    if name not in BUILTIN:
        return [name.replace("_", " "), "Próprias"]
    info = describe(name)
    return [info["label"], info["category"]]


def playtest_page(items: list[tuple[AssetMetadata, CharacterSpec, bytes, dict[str, bytes]]]) -> str:
    """One page for one or more ``(metadata, spec, sheet PNG, effect PNGs)``, with every image inside."""
    images: dict[str, str] = {}
    characters: list[dict[str, Any]] = []
    for n, (meta, spec, sheet, effects) in enumerate(items):
        if meta.task != "character_animation":
            raise ValueError("only a character animation can be played")
        side = spec.view.kind == "side"
        theme, floor = SCENES.get(spec.genre or "", ("floresta", "grass"))
        if spec.style == "pixel_art":
            images[f"sheet{n}"] = _data_url(sheet)
            places = [(f.x, f.y, f.w, f.h, 0, 0) for f in meta.frames]
            extra: dict[str, Place] = {}
        else:
            images[f"sheet{n}"], places, extra = _compact(sheet, meta.frames, effects)
        if f"floor_{floor}" not in images:
            tile = material_texture(floor, 32, 1)
            opaque = np.full((*tile.shape[:2], 1), 255, dtype=np.uint8)
            images[f"floor_{floor}"] = _data_url(png_bytes(np.concatenate([tile, opaque], -1)))
        # Painted canvases have room for the longest kick, so the scale comes from the body.
        size = round(spec.height * spec.body_scale * 1.3) if spec.style == "anime" else spec.height
        layers = []
        if side:
            layers = _scene(images, theme, size)
        stage = STAGES / f"{spec.genre}.webp"
        painted = side and spec.style == "anime" and stage.exists()
        if painted:
            images["stage"] = _data_url(stage.read_bytes(), "webp")
            layers = ["stage"]
        characters.append({
            "title": meta.prompt or spec.id, "sheet": f"sheet{n}", "floor": f"floor_{floor}",
            "layers": layers, "painted": painted, "side": side, "size": size,
            "smooth": spec.style != "pixel_art",
            "labels": {f.animation: _label(f.animation) for f in meta.frames},
            "frames": [{
                "a": f.animation, "d": f.direction, "i": f.index, "at": at, "w": f.w,
                "h": f.h, "px": f.pivot[0], "py": f.pivot[1], "ms": f.duration_ms, "loop": f.loop,
                "s": f.phase, "hurt": f.hurtbox or f.bbox, "hit": f.hitbox,
                "fx": [[*extra[e.image], e.x, e.y, e.behind] for e in f.effects if e.image in extra],
                "p": {k: [round(a.x), round(a.y)] for k, a in f.anchors.items()
                      if k in ("hand_r", "hand_l", "weapon_tip")},
            } for f, at in zip(meta.frames, places, strict=True)]})
    data = canonical_json({"characters": characters, "images": images}).replace("<", "\\u003c")
    return TEMPLATE.read_text("utf-8").replace("/*DATA*/", data, 1)


def _scene(images: dict[str, str], theme: str, size: int) -> list[str]:
    height = min(round(size * 1.55), 198)
    names = []
    name, values, _ = find_theme(theme)
    layer: Rgba
    for label, layer in background_layers(values, height * 2, height, 3, name == "night"):
        key = f"scene_{name}_{height}_{label}"
        images[key] = _data_url(png_bytes(layer))
        names.append(key)
    return names
