"""Native Godot 4 resources: SpriteFrames, a ready scene, and TileSet with terrains."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spriteforge.domain.metadata import AssetMetadata
from spriteforge.pixel.color import parse_hex
from spriteforge.tiles.seamless import MATERIAL_COLORS

_SIDES = {
    "N": "top_side", "NE": "top_right_corner", "E": "right_side", "SE": "bottom_right_corner",
    "S": "bottom_side", "SW": "bottom_left_corner", "W": "left_side", "NW": "top_left_corner",
}


def _number(value: float) -> str:
    return f"{value:.6g}"


def sprite_frames(meta: AssetMetadata, image_name: str) -> str:
    """Paths are relative, so the folder can live anywhere in the project."""
    lines = [
        f'[gd_resource type="SpriteFrames" load_steps={len(meta.frames) + 2} format=3]', "",
        f'[ext_resource type="Texture2D" path="{image_name}" id="1"]', ""]
    clips: dict[str, list[int]] = {}
    for i, f in enumerate(meta.frames):
        x0, y0, x1, y1 = f.cut or (0, 0, f.w, f.h)
        lines += [f'[sub_resource type="AtlasTexture" id="a{i}"]', 'atlas = ExtResource("1")',
                  f"region = Rect2({f.x}, {f.y}, {x1 - x0}, {y1 - y0})"]
        if f.cut:  # Godot puts the empty margins back
            lines.append(f"margin = Rect2({x0}, {y0}, {f.w - x1 + x0}, {f.h - y1 + y0})")
        lines.append("")
        key = f"{f.animation}_{f.direction}" if f.direction else f.animation
        clips.setdefault(key, []).append(i)
    blocks = []
    for key, indexes in clips.items():
        # Godot multiplies each frame's relative duration by 1 / speed.
        base = min(meta.frames[i].duration_ms for i in indexes)
        items = ", ".join(
            f'{{\n"duration": {_number(meta.frames[i].duration_ms / base)},\n'
            f'"texture": SubResource("a{i}")\n}}' for i in indexes)
        loop = str(meta.frames[indexes[0]].loop).lower()
        blocks.append(f'{{\n"frames": [{items}],\n"loop": {loop},\n"name": &"{key}",\n'
                      f'"speed": {_number(1000 / base)}\n}}')
    lines += ["[resource]", f"animations = [{', '.join(blocks)}]", ""]
    return "\n".join(lines)


def scene(meta: AssetMetadata, resource_name: str) -> str:
    """A scene whose origin is the sprite's pivot, for example the feet."""
    first = meta.frames[0]
    clip = f"{first.animation}_{first.direction}" if first.direction else first.animation
    texture_filter = "texture_filter = 1\n" if meta.style == "pixel_art" else ""
    return (
        "[gd_scene load_steps=2 format=3]\n\n"
        f'[ext_resource type="SpriteFrames" path="{resource_name}" id="1"]\n\n'
        f'[node name="Sprite" type="AnimatedSprite2D"]\n{texture_filter}'
        f'sprite_frames = ExtResource("1")\nanimation = &"{clip}"\nautoplay = "{clip}"\n'
        f"centered = false\noffset = Vector2({_number(-first.pivot[0])}, "
        f"{_number(-first.pivot[1])})\n")


def tileset(meta: AssetMetadata, image_name: str) -> str:
    info: dict[str, Any] = meta.tileset or {}
    size = info["tile_size"]
    layout = info["layout"]
    lines = [
        '[gd_resource type="TileSet" load_steps=3 format=3]', "",
        f'[ext_resource type="Texture2D" path="{image_name}" id="1"]', "",
        '[sub_resource type="TileSetAtlasSource" id="atlas"]', 'texture = ExtResource("1")',
        f"texture_region_size = Vector2i({size}, {size})"]
    for tile, frame in zip(info["tiles"], meta.frames, strict=True):
        at = f"{frame.x // size}:{frame.y // size}/0"
        lines.append(f"{at} = 0")
        if "variant_of" in tile:  # loose tiles of the same ground, placed by hand
            continue
        if layout == "blob47":
            lines += [f"{at}/terrain_set = 0", f"{at}/terrain = 0"]
            lines += [f"{at}/terrains_peering_bit/{_SIDES[n]} = 0" for n in tile["neighbours"]]
        elif layout == "wang16":
            corners = tile["corners"]
            lines += [f"{at}/terrain_set = 0", f"{at}/terrain = {0 if len(corners) >= 2 else 1}"]
            lines += [f"{at}/terrains_peering_bit/{_SIDES[c]} = {0 if c in corners else 1}"
                      for c in ("NE", "SE", "SW", "NW")]
    lines += ["", "[resource]", f"tile_size = Vector2i({size}, {size})"]
    if layout != "seamless":
        names = [info["terrain"]]
        if layout == "wang16":
            names.append(info["base"] or "empty")
        lines.append(f"terrain_set_0/mode = {0 if layout == 'blob47' else 1}")
        for i, name in enumerate(names):
            r, g, b = parse_hex(MATERIAL_COLORS.get(name, "#808080"))
            lines += [f'terrain_set_0/terrain_{i}/name = "{name}"',
                      f"terrain_set_0/terrain_{i}/color = "
                      f"Color({r / 255:.4f}, {g / 255:.4f}, {b / 255:.4f}, 1)"]
    lines += ['sources/0 = SubResource("atlas")', ""]
    return "\n".join(lines)


def export(folder: Path, name: str, meta: AssetMetadata, image_name: str) -> list[str]:
    if meta.tileset:
        path = f"{name}_tileset.tres"
        (folder / path).write_text(tileset(meta, image_name), "utf-8")
        return [path]
    frames, scene_name = f"{name}_frames.tres", f"{name}.tscn"
    (folder / frames).write_text(sprite_frames(meta, image_name), "utf-8")
    (folder / scene_name).write_text(scene(meta, frames), "utf-8")
    return [frames, scene_name]
