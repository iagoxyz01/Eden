"""Render a character frame from its spec, at native size or as a large guide."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from spriteforge.animation.poses import ATTACKS, BUILTIN, CORE, STAB, fluid, sample_pose
from spriteforge.animation.rig import Posed, pose_character
from spriteforge.domain.animation_spec import AnimationSpec
from spriteforge.domain.character_spec import Anchor, CharacterSpec, Style, Weapon
from spriteforge.domain.genres import get_genre
from spriteforge.domain.metadata import Box
from spriteforge.domain.view_spec import Direction
from spriteforge.packing.atlas import Overlay
from spriteforge.pixel.color import ramp
from spriteforge.pixel.palette import reduce_palette
from spriteforge.render.equipment import GUNS
from spriteforge.render.raster import Camera, Rendered, Scene, _extent, material_ramps, render
from spriteforge.render.slash import add_slash, leaves_trail


@dataclass
class CharacterFrame:
    rendered: Rendered
    anchors: dict[str, Anchor]
    joints: dict[str, tuple[float, float]]
    effects: list[Overlay] = field(default_factory=list)  # apart from the body


def character_materials(spec: CharacterSpec) -> dict[str, str]:
    m = dict(spec.appearance.materials)
    skin = ramp(m["skin"])
    m.setdefault("belly", skin[3])
    m.setdefault("trim", ramp(m["cloth"])[3] if "cloth" in m else "#e4e4ea")
    m.setdefault("wing", skin[1])
    m.setdefault("inner", "#e9e4d8")
    m.setdefault("scarf", m.get("cape", "#b23a3a"))
    m.setdefault("mask", m.get("cloth", "#3c3a4c"))
    m.setdefault("visor", "#4aa8dc")
    m.setdefault("stripe", "#f0eef4")
    m.setdefault("tie", "#b23a3a")
    m.setdefault("straw", "#d9b45c")
    m.setdefault("leaf", "#5f9e45")
    m.setdefault("water", "#6cc3ee")
    m.setdefault("mount", "#6c7080" if spec.equipment.mount == "wolf" else "#8f5a36")
    m.setdefault("mane", "#4b4d60" if spec.equipment.mount == "wolf" else "#3f2a2a")
    m.setdefault("mount_belly", ramp(m["mount"])[3])
    m.setdefault("hoof", "#33262a")
    m.setdefault("parrot", "#d8403a")
    m.setdefault("parrot_wing", "#3a78c8")
    m.setdefault("teddy", "#a9713f")
    m.setdefault("ball", "#f0eee8")
    m.setdefault("basketball", "#d9702e")
    m.setdefault("case", "#8a5a34")
    m.setdefault("potion", "#d8487a")
    m.setdefault("toy", "#d8403a")  # an umbrella, a kite, a flag: what has a colour of its own
    m.setdefault("water", "#5ab4e8")
    m.setdefault("crust", "#c98a4a")
    m.setdefault("tyre", "#34323f")
    m.setdefault("frame", m.get("cape", "#c23b33"))
    m.setdefault("armyware", "#5d6b45")
    m.setdefault("fuel", "#c23b33")
    m.setdefault("comb", "#7fa6c4" if spec.appearance.rig == "turkey" else "#d8413f")
    m.setdefault("board", "#f2e6c8")
    m.setdefault("venom", "#7fae2f")
    m.setdefault("venom_core", "#e4ff8a")
    m.setdefault("gape", "#7a2438")
    m.setdefault("blush", "#e8909c")
    m.setdefault("flame", "#e8702a")
    m.setdefault("flame_core", "#ffd75a")
    m.setdefault("slash", "#bfe6ff")
    m.setdefault("slash_edge", "#ffffff")
    return m


def camera_for(spec: CharacterSpec) -> Camera:
    if spec.painted:
        from spriteforge.overworld.draw import camera_for as flat
        return flat(spec)
    x, y = spec.pivot_point
    return Camera(spec.width, spec.height, (float(x), float(y)),
                  spec.body_scale * spec.height, spec.view.camera_pitch)


# What the hands hold while somebody works, whatever they fight with.
TOOLS: dict[str, Weapon] = {
    "till": "hoe", "water": "watering_can", "fish_cast": "fishing_rod", "fish_wait": "fishing_rod",
    "chop": "axe", "mine": "pickaxe", "build": "hammer", "plant": "none",
}


def with_tool(spec: CharacterSpec, clip: str) -> CharacterSpec:
    tool = TOOLS.get(clip)
    if tool is None or spec.appearance.rig != "humanoid":
        return spec
    held = spec.equipment.model_copy(update={"weapon": tool, "off_hand": "none"})
    return spec.model_copy(update={"equipment": held})


_BARE_HANDS = {"attack": "heavy_punch", "combo_1": "medium_punch", "combo_2": "hook_punch",
               "combo_3": "heavy_punch"}


def _in_hand(spec: CharacterSpec, clip: AnimationSpec) -> AnimationSpec:
    """The same attack as somebody with this weapon would do it, or with none: a punch."""
    if spec.appearance.rig != "humanoid":
        return clip
    weapon = spec.equipment.weapon
    if weapon == "none":
        return BUILTIN[_BARE_HANDS[clip.name]] if clip.name in _BARE_HANDS else clip
    if clip.name == "attack" and weapon in GUNS:
        return BUILTIN["shoot"]  # nobody swings a rifle like a sword
    if clip.name != "attack" or (ATTACKS.get(weapon) is STAB and spec.equipment.mount != "none"):
        return clip  # from the saddle a spear would go into the neck of the horse
    return ATTACKS.get(weapon, clip)


def posed(spec: CharacterSpec, animation: AnimationSpec, index: int, direction: Direction) -> Posed:
    spec = with_tool(spec, animation.name)
    t = animation.time(index)
    animation = _in_hand(spec, animation)
    return pose_character(spec, sample_pose(animation, t), spec.view.yaw(direction))


def render_character(
    spec: CharacterSpec, animation: AnimationSpec, index: int, direction: Direction,
    zoom: int = 1, style: Style | None = None,
) -> CharacterFrame:
    if spec.painted:
        from spriteforge.overworld.draw import draw
        made = draw(spec, animation, index, direction)
        return CharacterFrame(made.rendered, made.anchors, made.joints, made.effects)
    figure = posed(spec, animation, index, direction)
    camera = camera_for(spec)
    if (style or spec.style) == "pixel_art" and animation.name not in TOOLS:
        add_slash(figure, spec, animation, index, direction, camera, _in_hand(spec, animation))
    big = camera.scaled(zoom)
    image = render(figure.scene, big, character_materials(spec), style or spec.style,
                   light=spec.view.light)
    anchors = {}
    for name, point in figure.anchors.items():
        x, y = camera.project(point)
        anchors[name] = Anchor(x=round(x, 2), y=round(y, 2))
    joints = {k: big.project(v) for k, v in figure.joints.items()}
    return CharacterFrame(image, anchors, joints)


CARRIED = frozenset({"weapon", "off_hand", "cape", "backpack", "energy", "flash", "trail"})
LIMB_START = {"wrist": "elbow", "elbow": "shoulder", "ankle": "knee", "knee": "hip"}


def strike_boxes(
    spec: CharacterSpec, clip: AnimationSpec, drawn: CharacterFrame, active: bool
) -> tuple[Box | None, Box | None]:
    """Hurtbox of the body and, in active frames, the box of whatever strikes.

    They are starting points for a game's collision, measured from the pose itself.
    """
    masks = drawn.rendered.masks
    body = np.zeros((spec.height, spec.width), dtype=bool)
    for layer, mask in masks.items():
        if layer not in CARRIED:
            body |= mask
    hurt = _mask_box(body)
    if not active or clip.strike is None:
        return hurt, None
    parts: list[Box] = []
    held = masks.get("weapon")
    if held is not None and held.any() and clip.strike in ("weapon", "wrist_r"):
        box = _mask_box(held)
        parts += [box] if box else []
    if clip.strike != "weapon" or not parts:
        joint = "wrist_r" if clip.strike == "weapon" else clip.strike
        if joint == "hands" and "wrist_r" in drawn.joints:  # whichever arm is stretched further
            joint = max(("wrist_r", "wrist_l"), key=lambda j: math.dist(
                drawn.joints[j], drawn.joints[j.replace("wrist", "shoulder")]))
        if joint not in drawn.joints:  # creatures strike with their whole body
            return hurt, hurt
        kind, _, side = joint.partition("_")
        start = f"{LIMB_START[kind]}_{side}" if kind in LIMB_START else joint
        (ax, ay), (bx, by) = drawn.joints[start], drawn.joints[joint]
        ax, ay = (ax + bx) / 2, (ay + by) / 2  # only the striking half of the limb
        pad = 0.075 * spec.body_scale * spec.height
        parts.append((
            max(0, int(min(ax, bx) - pad)), max(0, int(min(ay, by) - pad)),
            min(spec.width, int(np.ceil(max(ax, bx) + pad))),
            min(spec.height, int(np.ceil(max(ay, by) + pad)))))
    return hurt, (min(p[0] for p in parts), min(p[1] for p in parts),
                  max(p[2] for p in parts), max(p[3] for p in parts))


def _mask_box(mask: NDArray[np.bool_]) -> Box | None:
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def palette_for(spec: CharacterSpec) -> list[str]:
    """Colours of the materials that the character really uses."""
    pose = sample_pose(BUILTIN["idle"], 0)
    if spec.genre:  # special moves and shots add colours that the idle pose does not show
        pose = {**pose, "charge": 1.0, "flash": 1.0}
    elif spec.equipment.weapon in ("staff", "scepter"):  # its attack is a spell
        pose = {**pose, "charge": 1.0}
    used = {p.material for p in pose_character(spec, pose, 0).scene.prims}
    if spec.appearance.rig != "humanoid":  # an open mouth, a tongue, a breath of fire
        used |= {p.material for p in pose_character(spec, {**pose, "draw": 1.0}, 0).scene.prims}
    for clip in genre_clips(spec, spec.genre) if spec.genre else ():
        if clip in TOOLS:
            tooled = pose_character(with_tool(spec, clip), {**pose, "lean": 14.0}, 0)
            used |= {p.material for p in tooled.scene.prims}
    if spec.style == "pixel_art" and leaves_trail(spec):
        used |= {"slash", "slash_edge"}
    if spec.style == "pixel_art" and "eye" in used:
        used.add("eye_white")  # the spark in an eye that is large enough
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


ON_FOOT = frozenset({
    *TOOLS, "carry_walk", "roll", "crouch", "crawl", "sneak", "slide", "sit", "sleep", "push", "pick_up",
    "prone_shoot", "crouch_shoot", "spin_attack", "dance", "jump_shoot"})


def genre_clips(spec: CharacterSpec, genre: str) -> list[str]:
    """What this body can do in that kind of game. A cow walks and falls, but it does not fish."""
    names = get_genre(genre).animations
    if spec.equipment.mount != "none":
        names = tuple(n for n in names if n not in ON_FOOT)
    return [n for n in names if spec.appearance.rig == "humanoid" or n in CORE]


def fit_body_scale(spec: CharacterSpec, animations: list[AnimationSpec] | None = None) -> float:
    """Largest scale, up to the spec's own, at which no built-in pose leaves the canvas.

    The scale is fixed when the character is created, so it never changes between animations.
    A genre also fits its own clips, for example lying down and jumping kicks.
    """
    return _clean(spec, min(_limits(spec, animations).values()))


def fit_character(spec: CharacterSpec, animations: list[AnimationSpec] | None = None) -> None:
    """Set the scale, and shorten a long weapon that would make the whole body small.

    Side views keep the full length: their canvases are made for it.
    """
    limits = _limits(spec, animations)
    enough = ENOUGH * spec.height
    if spec.view.kind != "side" and spec.appearance.rig == "humanoid" and not spec.painted:
        for length in (0.88, 0.76, 0.66, 0.58):
            tight = {k for k, v in limits.items() if v < enough}
            before = min(limits.values())
            spec.body.weapon_length = length
            shorter = {**limits, **(_limits(spec, animations, tight) if tight else {})}
            if min(shorter.values()) < before * 1.01:  # something else is in the way
                spec.body.weapon_length = min(1.0, round(length + 0.12, 2)) if length < 0.88 else 1.0
                break
            limits = shorter
    spec.body_scale = _clean(spec, min(limits.values()))


ENOUGH = 0.66  # of the canvas height: a body this large reads well


def _clean(spec: CharacterSpec, scale: float) -> float:
    return float(np.clip(np.floor(scale / spec.height * 1000) / 1000, 0.11, 0.95))


def _limits(
    spec: CharacterSpec, animations: list[AnimationSpec] | None,
    only: set[tuple[str, Direction, int]] | None = None,
) -> dict[tuple[str, Direction, int], float]:
    """The largest scale of every frame."""
    camera = replace(camera_for(spec), scale=1.0)
    px, py = camera.pivot
    room = (px - 2.5, spec.width - px - 2.5, spec.height - py - 2.5, py - 2.5)
    most = (get_genre(spec.genre).body if spec.genre else spec.body_scale) * spec.height
    clips = animations or list(CORE.values())
    if spec.genre and not animations:
        clips = clips + [BUILTIN[n] for n in genre_clips(spec, spec.genre) if n not in CORE]
        if get_genre(spec.genre).fluid and spec.style == "pixel_art":
            clips = [fluid(c) for c in clips]  # the drawings in between have to fit as well
    limits = {}
    for animation in clips:
        for direction in spec.view.directions:
            for i in range(animation.frames):
                key = (animation.name, direction, i)
                if only is not None and key not in only:
                    continue
                if spec.painted:
                    from spriteforge.overworld.draw import extents
                    reach = extents(spec, animation, i, direction)
                else:
                    reach = scene_extents(posed(spec, animation, i, direction).scene, camera)
                limits[key] = min([most, *(space / need for space, need in zip(room, reach, strict=True)
                                           if need > 0)])
    return limits
