"""Engine-neutral atlas JSON and GIF previews."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from spriteforge.domain.metadata import AssetMetadata, Box
from spriteforge.packing.atlas import SpriteFrame


def _box(box: Box | None, left: int, top: int) -> dict[str, int] | None:
    """Same form as the frame rectangle, relative to the frame's own corner."""
    return box and {"x": box[0] - left, "y": box[1] - top, "w": box[2] - box[0], "h": box[3] - box[1]}


def atlas_json(meta: AssetMetadata, image_name: str, size: tuple[int, int]) -> dict[str, Any]:
    clips: dict[str, dict[str, Any]] = {}
    for f in meta.frames:
        key = f"{f.animation}_{f.direction}" if f.direction else f.animation
        clip = clips.setdefault(key, {
            "animation": f.animation, "direction": f.direction, "loop": f.loop, "frames": []})
        clip["frames"].append(f.name)
    return {
        "schema": "spriteforge.atlas.v1", "image": image_name,
        "size": {"w": size[0], "h": size[1]}, "asset_id": meta.asset_id,
        "pixel_art": meta.style == "pixel_art",
        "frames": [{
            "name": f.name, "x": f.x, "y": f.y, "w": x1 - x0, "h": y1 - y0, "rotated": False,
            "pivot": {"x": f.pivot[0] - x0, "y": f.pivot[1] - y0}, "duration": f.duration_ms,
            "animation": f.animation, "direction": f.direction, "index": f.index,
            "anchors": {k: {"x": a.x - x0, "y": a.y - y0} for k, a in f.anchors.items()},
            "phase": f.phase, "hurtbox": _box(f.hurtbox, x0, y0), "hitbox": _box(f.hitbox, x0, y0),
            "effects": [{**e.model_dump(), "x": e.x - x0, "y": e.y - y0} for e in f.effects],
        } for f in meta.frames for x0, y0, x1, y1 in [f.cut or (0, 0, f.w, f.h)]],
        "clips": clips, "tileset": meta.tileset, "scene": meta.scene,
    }


def write_previews(folder: Path, frames: list[SpriteFrame]) -> list[str]:
    """One GIF per animation, with its directions side by side."""
    groups: dict[str, dict[str | None, list[SpriteFrame]]] = defaultdict(dict)
    for f in frames:
        if f.animation != "static":
            groups[f.animation].setdefault(f.direction, []).append(f)
    names = []
    for animation, by_direction in groups.items():
        clips = list(by_direction.values())
        count = min(len(c) for c in clips)
        if count < 2:
            continue
        zoom = max(1, min(4, 1024 // (clips[0][0].image.shape[1] * len(clips))))
        images = []
        for i in range(count):
            row = np.concatenate([c[i].composed() for c in clips], axis=1)
            row = np.repeat(np.repeat(row, zoom, 0), zoom, 1)
            images.append(Image.fromarray(row))
        name = f"preview_{animation}.gif"
        images[0].save(
            folder / name, save_all=True, append_images=images[1:], loop=0, disposal=2,
            duration=[f.duration_ms for f in clips[0][:count]])
        names.append(name)
    return names
