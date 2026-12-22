"""Render a character frame from its spec, at native size or as a large guide."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from spriteforge.animation.poses import BUILTIN, sample_pose
from spriteforge.animation.rig import Posed, pose_character
from spriteforge.domain.animation_spec import AnimationSpec
from spriteforge.domain.character_spec import Anchor, CharacterSpec, Style
from spriteforge.domain.view_spec import Direction
from spriteforge.pixel.color import ramp
from spriteforge.pixel.palette import reduce_palette
from spriteforge.render.raster import Camera, Rendered, Scene, _extent, material_ramps, render


@dataclass
class CharacterFrame:
    rendered: Rendered
    anchors: dict[str, Anchor]
    joints: dict[str, tuple[float, float]]


def character_materials(spec: CharacterSpec) -> dict[str, str]:
    m = dict(spec.appearance.materials)
    skin = ramp(m["skin"])
    m.setdefault("belly", skin[3])
    m.setdefault("wing", skin[1])
    m.setdefault("flame", "#e8702a")
    m.setdefault("flame_core", "#ffd75a")
    return m


def camera_for(spec: CharacterSpec) -> Camera:
    x, y = spec.pivot_point
    return Camera(spec.width, spec.height, (float(x), float(y)),
                  spec.body_scale * spec.height, spec.view.camera_pitch)


def posed(spec: CharacterSpec, animation: AnimationSpec, index: int, direction: Direction) -> Posed:
    return pose_character(spec, sample_pose(animation, animation.time(index)), direction.yaw)


def render_character(
    spec: CharacterSpec, animation: AnimationSpec, index: int, direction: Direction,
    zoom: int = 1, style: Style | None = None,
) -> CharacterFrame:
    figure = posed(spec, animation, index, direction)
    camera = camera_for(spec)
    big = camera.scaled(zoom)
    image = render(figure.scene, big, character_materials(spec), style or spec.style,
                   light=spec.view.light)
    anchors = {}
    for name, point in figure.anchors.items():
        x, y = camera.project(point)
        anchors[name] = Anchor(x=round(x, 2), y=round(y, 2))
    joints = {k: big.project(v) for k, v in figure.joints.items()}
    return CharacterFrame(image, anchors, joints)


def palette_for(spec: CharacterSpec) -> list[str]:
    """Colours of the materials that the character really uses."""
    figure = posed(spec, BUILTIN["idle"], 0, Direction.S)
    used = {p.material for p in figure.scene.prims}
    ramps = material_ramps({
        k: v for k, v in character_materials(spec).items() if k in used or k == "outline"})
    colors = [c for name in sorted(ramps, key=lambda n: (n != "outline", n)) for c in ramps[name]]
    return reduce_palette(colors, spec.palette.max_colors)


def scene_extents(scene: Scene, camera: Camera) -> tuple[float, float, float, float]:
    """Left, right, down and up reach from the origin, in body units."""
    view = camera.view_matrix()
    left = right = down = up = 0.0
    for p in scene.prims:
        c, r = view @ p.center, view @ p.rot
        ex, ey = _extent(r[0], p.radii, p.kind), _extent(r[1], p.radii, p.kind)
        left, right = max(left, ex - c[0]), max(right, c[0] + ex)
        down, up = max(down, ey - c[1]), max(up, c[1] + ey)
    return left, right, down, up


def fit_body_scale(spec: CharacterSpec, animations: list[AnimationSpec] | None = None) -> float:
    """Largest scale, up to the spec's own, at which no built-in pose leaves the canvas.

    The scale is fixed when the character is created, so it never changes between animations.
    """
    camera = replace(camera_for(spec), scale=1.0)
    px, py = camera.pivot
    room = (px - 2.5, spec.width - px - 2.5, spec.height - py - 2.5, py - 2.5)
    scale = spec.body_scale * spec.height
    for animation in animations or list(BUILTIN.values()):
        for direction in spec.view.directions:
            for i in range(animation.frames):
                reach = scene_extents(posed(spec, animation, i, direction).scene, camera)
                for space, need in zip(room, reach, strict=True):
                    if need > 0:
                        scale = min(scale, space / need)
    return float(np.clip(np.floor(scale / spec.height * 1000) / 1000, 0.11, 0.95))
