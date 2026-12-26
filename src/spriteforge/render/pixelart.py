"""The pixel-art finish: trace large, vote one owner per pixel, then shade in clean clusters.

Sprite artists work with whole shapes, not with samples. So each pixel first gets one owner (a
material and a group), light is smoothed inside the group, neighbours that stand in front cast a
soft shadow, single stray pixels join the cluster around them, and eyes are stamped whole.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import parse_hex
from spriteforge.render.raster import (
    FLAT_MATERIALS,
    LINE,
    METALS,
    NEIGHBOURS,
    OUTLINE,
    Camera,
    Prim,
    Rendered,
    Scene,
    _extent,
    _shift,
    material_ramps,
    trace,
)

ZOOM = 3
STEPS = (-0.12, 0.38, 0.86)  # light needed for the shade, base and highlight tones
# These have their own light: no shadow, no dark outline.
GLOWING = frozenset({"glow", "flame", "flame_core", "slash", "slash_edge"})
Ints = NDArray[np.int64]
Floats = NDArray[np.float64]
Mask = NDArray[np.bool_]


def draw(
    scene: Scene, camera: Camera, materials: dict[str, str],
    light: tuple[float, float, float], outline: bool,
) -> Rendered:
    h, w = camera.height, camera.width
    eyes = [p for p in scene.prims if p.layer == "face" and p.material == "eye"]
    whites = [p for p in scene.prims if p.layer == "face" and p.material == "eye_white"
              and any(np.linalg.norm(p.center - e.center) < max(p.radii) for e in eyes)]
    stamped = {id(p) for p in (*eyes, *whites)}
    prims = [p for p in scene.prims if id(p) not in stamped]
    if not prims:
        return Rendered(np.zeros((h, w, 4), np.uint8), {})
    ramps = material_ramps(materials)
    names = list(ramps)
    table = np.array([[parse_hex(c) for c in ramps[n]] for n in names], dtype=np.int64)
    groups = sorted({p.group for p in prims})
    layers = sorted({p.layer for p in scene.prims})
    mat_of = np.array([names.index(p.material) for p in prims])
    group_of = np.array([groups.index(p.group) for p in prims])
    layer_of = np.array([layers.index(p.layer) for p in prims])

    buf = trace(Scene(prims), camera.scaled(ZOOM), min_radius=0.62 / camera.scale)
    owner = buf.prim.reshape(h, ZOOM, w, ZOOM).swapaxes(1, 2).reshape(h, w, -1)
    normal = buf.normal.reshape(h, ZOOM, w, ZOOM, 3).swapaxes(1, 2).reshape(h, w, -1, 3)
    deep = buf.depth.reshape(h, ZOOM, w, ZOOM).swapaxes(1, 2).reshape(h, w, -1)

    # One vote per sample for a (group, material) pair; nearer parts win a tie.
    pair_of = group_of * len(names) + mat_of
    pair = np.where(owner >= 0, pair_of[owner], -1)
    same = (pair[..., :, None] == pair[..., None, :]) & (pair[..., :, None] >= 0)
    near = np.where(np.isfinite(deep), deep, 0)
    best = (same.sum(-1) + near * 0.01).argmax(-1)
    solid = (owner >= 0).sum(-1) >= ZOOM * ZOOM * 0.45
    chosen = np.take_along_axis(pair, best[..., None], -1)[..., 0]
    solid &= chosen >= 0
    mine = (pair == chosen[..., None]) & solid[..., None]
    count = np.maximum(mine.sum(-1), 1)
    normals = (normal * mine[..., None]).sum(2) / count[..., None]
    depth = np.where(solid, (near * mine).sum(-1) / count, -np.inf)
    front = np.take_along_axis(owner, best[..., None], -1)[..., 0]
    mat = np.where(solid, mat_of[front], -1)
    group = np.where(solid, group_of[front], -1)
    layer = np.where(solid, layer_of[front], -1)

    def among(*wanted: str) -> Mask:
        return np.isin(mat, [i for i, n in enumerate(names) if n in wanted])

    towards = np.array(light) / np.linalg.norm(light)
    lum = _soften(normals, group * len(names) + mat, solid) @ towards
    metal = among(*METALS)
    lum = np.where(metal, lum * 1.2 - 0.04, lum)
    glowing = among(*GLOWING)
    level = np.digitize(lum, STEPS)
    level[glowing] = np.maximum(level[glowing], 1)
    shadow = _cast(depth, group, solid, light, camera.scale) & ~glowing
    level = np.where(shadow, np.minimum(level, 1), level)
    level = _tidy(level, mat, group, solid)

    rgb = table[np.maximum(mat, 0), level]
    plain = among(*FLAT_MATERIALS)
    if outline:
        crease = np.zeros_like(solid)
        for dy, dx in NEIGHBOURS:
            other = _shift(group, dy, dx, -1)
            ahead = _shift(depth, dy, dx, -np.inf) > depth + 0.03
            crease |= solid & (other != group) & (other >= 0) & ahead
        rgb = np.where((crease & ~plain & ~glowing)[..., None], table[np.maximum(mat, 0), 0], rgb)

    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[solid, :3] = rgb[solid]
    rgba[solid, 3] = 255

    def stamp(ys: slice, xs: slice, colour: str) -> None:
        inside = solid[ys, xs]
        rgba[ys, xs, :3][inside] = parse_hex(colour)
        layer[ys, xs][inside] = layers.index("face")

    _eyes(eyes, whites, camera, depth, stamp, materials)

    if outline:
        ring = np.zeros_like(solid)
        ink = np.zeros((h, w, 3), np.int64)
        lit = np.full((h, w), -np.inf)
        ring_layer = layer.copy()
        tones = table[:, LINE]
        for dy, dx in NEIGHBOURS:
            touch = ~solid & (_shift(solid, dy, dx, 0) > 0)
            at = _shift(depth, dy, dx, -np.inf)
            take = touch & (at > lit)  # the nearest part owns the line between two parts
            source = _shift(mat, dy, dx, 0)
            ink[take] = tones[source[take]]
            ring_layer[take] = _shift(layer, dy, dx, -1)[take]
            lit[take] = at[take]
            ring |= touch
        rgba[ring, :3] = ink[ring]
        rgba[ring, 3] = 255
        layer = ring_layer
    return Rendered(rgba, {name: layer == i for i, name in enumerate(layers)})


def _soften(normals: Floats, key: Ints, solid: Mask) -> Floats:
    """Average each normal with the neighbours of the same part, so tone borders run smooth."""
    total, weight = normals * 2, np.full(solid.shape, 2.0)
    for dy, dx in (*NEIGHBOURS, (1, 1), (1, -1), (-1, 1), (-1, -1)):
        same = solid & (_shift(key, dy, dx, -9) == key)
        for axis in range(3):
            total[..., axis] += np.where(same, _shift(normals[..., axis], dy, dx, 0.0), 0)
        weight += same
    total /= weight[..., None]
    return np.asarray(total / (np.linalg.norm(total, axis=-1, keepdims=True) + 1e-9))


def _cast(
    depth: Floats, group: Ints, solid: Mask, light: tuple[float, float, float], scale: float,
) -> Mask:
    """Pixels just below something that stands in front of them: chin on chest, arm on body."""
    out = np.zeros_like(solid)
    side = int(np.sign(light[0]))
    for step in range(1, max(1, round(scale * 0.035)) + 1):
        for dx in {0, -side * (step // 2)}:
            above = _shift(depth, step, dx, -np.inf)
            other = _shift(group, step, dx, -1)
            out |= solid & (other >= 0) & (other != group) & (above > depth + 0.035)
    return out


def _tidy(level: Ints, mat: Ints, group: Ints, solid: Mask) -> Ints:
    """A pixel that no neighbour shares its tone with takes the tone around it."""
    out = level.copy()
    key = group * 64 + mat
    for _ in range(2):
        alike = np.zeros(level.shape, int)
        votes = np.zeros((*level.shape, 4), int)
        for dy, dx in NEIGHBOURS:
            same = solid & (_shift(key, dy, dx, -9) == key)
            tone = _shift(out, dy, dx, 0)
            alike += same & (tone == out)
            np.put_along_axis(votes, tone[..., None], np.take_along_axis(
                votes, tone[..., None], -1) + same[..., None], -1)
        lonely = solid & (alike == 0) & (votes.sum(-1) >= 2)
        out[lonely] = votes[lonely].argmax(-1)
    return out


def _eyes(
    eyes: list[Prim], whites: list[Prim], camera: Camera, depth: Floats,
    stamp: Callable[[slice, slice, str], Any], materials: dict[str, str],
) -> None:
    """Whole-pixel eyes: the same size in every frame, with a spark when there is room."""
    view = camera.view_matrix()
    ink = materials.get(OUTLINE, "#1a1423")
    dark, white = materials.get("eye", "#241c33"), materials.get("eye_white", "#f4f1ea")

    bright = max(parse_hex(dark)) > 0x90

    def place(p: Prim) -> tuple[int, int, int, int] | None:
        rot = view @ p.rot
        x, y = camera.project(p.center)
        wide = max(1, round(float(max(p.radii[0], 1e-6)) * 2 * camera.scale))
        tall = max(1, round(float(p.radii[1]) * 2 * camera.scale))
        turned = abs(float(rot[0][0]))  # seen from the side, an eye gets narrower
        wide = max(1, round(wide * max(turned, 0.72)))
        if abs(float(rot[1][1])) < 0.6:  # lying down
            wide, tall = tall, wide
        x0, y0 = round(x - wide / 2), round(y - tall / 2)
        if not (x0 >= 0 and x0 + wide <= camera.width and y0 >= 0 and y0 + tall <= camera.height):
            return None
        behind = depth[y0:y0 + tall, x0:x0 + wide].max()
        reach = float((view @ p.center)[2]) + _extent(rot[2], p.radii, p.kind)
        return None if behind > reach + 0.02 else (x0, y0, wide, tall)

    for p in whites:
        spot = place(p)
        if spot:
            x, y, a, b = spot
            stamp(slice(y, y + b), slice(x, x + a), white)
    for p in eyes:
        spot = place(p)
        if spot is None:
            continue
        x, y, a, b = spot
        stamp(slice(y, y + b), slice(x, x + a), dark)
        if bright and b >= 3 and p.kind == "ellipsoid":  # a brow makes a coloured eye readable
            stamp(slice(y, y + 1), slice(x, x + a), ink)
        elif b >= 3 and a >= 2 and p.kind == "ellipsoid":
            stamp(slice(y, y + max(1, b // 4)), slice(x, x + max(1, a // 3)), white)


__all__ = ["OUTLINE", "draw"]
