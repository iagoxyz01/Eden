"""JSON for the Unity 6 importer in examples/unity (rects and pivots are bottom-up)."""

from __future__ import annotations

from typing import Any

from spriteforge.domain.metadata import AssetMetadata


def unity_json(meta: AssetMetadata, image_name: str, height: int) -> dict[str, Any]:
    clips: dict[str, dict[str, Any]] = {}
    sprites = []
    for f in meta.frames:
        key = f"{f.animation}_{f.direction}" if f.direction else f.animation
        clip = clips.setdefault(key, {"name": key, "loop": f.loop, "sprites": [], "durations": []})
        clip["sprites"].append(f.name)
        clip["durations"].append(f.duration_ms)
        sprites.append({
            "name": f.name, "x": f.x, "y": height - f.y - f.h, "w": f.w, "h": f.h,
            "pivotX": round(f.pivot[0] / f.w, 6), "pivotY": round(1 - f.pivot[1] / f.h, 6)})
    return {
        "schema": "spriteforge.unity.v1", "image": image_name, "assetId": meta.asset_id,
        "pixelArt": meta.style == "pixel_art",
        "pixelsPerUnit": meta.tileset["tile_size"] if meta.tileset else meta.height,
        "sprites": sprites, "clips": list(clips.values())}
