"""Put a painted figure on the skeleton of any animation, in the four directions of an overworld.

The skeleton is the three-dimensional one that every clip already moves, so timing, hit boxes and
anchors stay the same. Each painted limb follows its projected bone: it turns with it and gets shorter
when it points at the viewer.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from spriteforge.animation.poses import REST, sample_pose
from spriteforge.animation.rig import Posed, pose_character
from spriteforge.domain.animation_spec import AnimationSpec
from spriteforge.domain.character_spec import Anchor, CharacterSpec
from spriteforge.domain.prompt import read_colors
from spriteforge.domain.view_spec import Direction
from spriteforge.fighter import headgear, links
from spriteforge.fighter.gear import FOLDER as GEAR_FOLDER
from spriteforge.fighter.gear import GEAR, HANGS, Gear, colours_of, gear_of
from spriteforge.fighter.gear import art_of as gear_art
from spriteforge.overworld import cast, skin, tools
from spriteforge.packing.atlas import Overlay
from spriteforge.pixel.color import parse_hex
from spriteforge.render.raster import Camera, Prim, Rendered, Scene, Vec, render

SOFT = 2  # frames are composed at twice the final size
_STRIDE = .55  # of the steps of somebody in a robe
_SHORTEST = 0.42  # of a limb that points at the viewer
# Weapons that have a painted picture; the others are modelled.
PAINTED = {"sword": "espada", "axe": "machado", "hammer": "martelo", "dagger": "adaga",
           "spear": "lanca", "staff": "cajado", "pistol": "pistola", "rifle": "fuzil",
           "katana": "katana", "greatsword": "espadao", "scythe": "foice", "trident": "tridente",
           "mace": "maca", "scepter": "cetro",
           "club": "clava", "bat": "taco", "pipe": "cano", "wrench": "chave",
           "crowbar": "pe_de_cabra", "bottle": "garrafa", "lute": "alaude", "chainsaw": "motosserra"}
# Flat things that lie in the other hand.
_IN_HAND = {"book": "livro", "tray": "bandeja", "potion": "frasco", "grenade": "bomba", "net": "rede"}
_OTHERS = {"staff": ("cajado_caveira",), "rifle": ("besta", "escopeta"), "lute": ("guitarra",),
           "club": ("chicote", "cassetete"), "axe": ("cutelo",),
           "dagger": ("leque", "leques", "kunai")}  # the text tells which
# How a weapon points when nobody fights: 0 is straight down, 90 ahead and 180 up.
_CARRIED = {"scepter": 60, "sword": 38, "katana": 38, "mace": 60, "club": 60, "bat": 60,
            "scythe": 172, "trident": 172, "dagger": 40, "spear": 172, "staff": 172,
            "pickaxe": 40, "axe": 150, "hammer": 150, "greatsword": 150}
_LONG = ("spear", "staff", "trident", "scythe")  # they stand beside whoever carries them
_SPAN, _HALO = .56, .13  # a wing and half of the ring over an angel, in body heights
_SHOULDERED = ("axe", "hammer", "greatsword")
Matrix = np.ndarray


class Flat(Camera):
    """Heights keep their length and only depth moves a point down, as painted figures need."""

    def view_matrix(self) -> Vec:
        c, s = math.cos(math.radians(self.pitch)), math.sin(math.radians(self.pitch))
        return np.asarray([[1, 0, 0], [0, 1, -s], [0, s, c]], dtype=np.float64)


def _shift(x: float, y: float) -> Matrix:
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], float)


def _spin(degrees: float) -> Matrix:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def _apply(m: Matrix, p: np.ndarray) -> np.ndarray:
    return np.asarray(m[:2, :2] @ p + m[:2, 2])


def _bone(a: np.ndarray, b: np.ndarray, to_a: np.ndarray, to_b: np.ndarray) -> Matrix:
    """Moves the painted bone a-b onto another one. Only its length changes, not its thickness."""
    old, new = b - a, to_b - to_a
    along = math.hypot(*new) / math.hypot(*old)
    before, after = (math.degrees(math.atan2(v[1], v[0])) for v in (old, new))
    moved: Matrix = _shift(*to_a) @ _spin(after) @ np.diag([along, 1, 1]) @ _spin(-before) @ _shift(*-a)
    return moved


@dataclass
class _Item:
    name: str  # layer of the mask
    order: float
    image: Image.Image  # premultiplied, on the whole canvas


def _view_of(yaw: float) -> str:
    return "SENW"[round(yaw / 90) % 4]


class _Figure:
    def __init__(self, spec: CharacterSpec, animation: AnimationSpec, t: float, direction: Direction):
        pose = sample_pose(animation, t)
        base = spec.view.yaw(direction)
        self.view = _view_of(base + pose["turn"])
        self.roll = 0.0
        if self.view in "SN" and abs(pose["fall"]) > 1:  # it falls to the side, where it can be seen
            self.roll = pose["fall"] * (1 if self.view == "S" else -1)
            pose = {**pose, "fall": 0.0}
        if animation.strike is None:  # nobody walks through a village with a blade before the face
            rest = _CARRIED.get(spec.equipment.weapon)
            if rest is not None:
                pose = {**pose, "wrist": rest - pose["arm_r"] * .5 - pose["elbow_r"]}
        elif self.view in "SN" and animation.strike == "weapon" and pose["arm_r"] > 40:
            # A blow straight ahead would hide behind the body, so it comes from the side.
            pose = {**pose, "arm_r_out": pose["arm_r_out"] + 38 * min(1.0, (pose["arm_r"] - 40) / 60)}
        if animation.name == "carry_walk":  # short arms do not reach over the head, so it goes in front
            pose = {**pose, **dict.fromkeys(("arm_r", "arm_l"), 52.0),
                    **dict.fromkeys(("elbow_r", "elbow_l"), 34.0)}
        self.upright = animation.strike is None and spec.equipment.weapon in (*_LONG, *_SHOULDERED)
        self.spec, self.pose = spec, pose
        self.posed = pose_character(spec, pose, base)
        self.rest = pose_character(spec, {**REST, "arm_r_out": 0, "arm_l_out": 0}, "SENW".index(
            self.view) * 90)
        self.size = spec.body.height
        self.slope = math.sin(math.radians(spec.view.camera_pitch))

    def flat(self, posed: Posed, name: str) -> np.ndarray:
        """A joint as the viewer sees it: right and up, in body heights."""
        if name == "hips":
            return np.asarray((self.flat(posed, "hip_r") + self.flat(posed, "hip_l")) / 2)
        x, y, z = posed.joints[name] if name in posed.joints else posed.anchors[name]
        return np.asarray(np.array([x, y - z * self.slope]) / self.size)

    def along(self) -> np.ndarray:
        """The weapon as the viewer sees it, as a share of its length."""
        tip, hand = self.posed.anchors["weapon_tip"], self.posed.joints["wrist_r"]
        way = (self.flat(self.posed, "weapon_tip") - self.flat(self.posed, "wrist_r")) * self.size
        way = way / max(float(np.linalg.norm(tip - hand)), 1e-6)
        if self.upright and self.view in "SN":  # carried beside the body, not across it
            out = -1 if self.view == "S" else 1
            if self.spec.equipment.weapon in _LONG:
                way[0] = .06 * out
            else:  # over the shoulder
                way = np.array([.55 * out, .75])
        return np.asarray(way)

    def depth(self, name: str) -> float:
        """How much nearer to the viewer than the middle of the body."""
        found = self.posed.joints[name] if name in self.posed.joints else self.posed.anchors[name]
        return float(found[2]) / self.size


def _colours(spec: CharacterSpec, figure: str) -> tuple[tuple[str, str], ...]:
    m = spec.appearance.materials
    grey = "armor" if spec.appearance.outfit == "armor" else "pants"
    if cast.robed(spec.painted, spec.prompt):
        plume = "cape" if "cavaleir" in str(spec.painted) else "cloth"  # it goes with the cape
        m = {**m, "cloth": m.get("cape", m["cloth"]), "cape": m.get(plume, m["cloth"])}
    wanted = {"skin": "skin", "hair": "hair", "cloth": "cloth", "accent": "cape",
              "leather": "leather", "grey": grey}
    if cast.is_creature(figure):  # it keeps the hide that it was painted with
        hide = cast.hide_of(figure, spec.prompt)
        return (*((stuff, m[name]) for stuff, name in wanted.items() if name in m and stuff != "skin"),
                *((("skin", hide),) if hide else ()))
    hat = cast.hat_of(figure, spec.prompt)
    return (*((stuff, m[name]) for stuff, name in wanted.items() if name in m),
            *((("hat", hat),) if hat else ()))


def place(spec: CharacterSpec, animation: AnimationSpec, t: float, direction: Direction) -> tuple[
        _Figure, dict[str, Matrix], dict[str, np.ndarray], skin.View, bool]:
    """Where every layer goes (from its picture to body heights) and where the hands end up."""
    from spriteforge.render.character import with_tool

    spec = with_tool(spec, animation.name)
    assert spec.painted
    colours, head = _colours(spec, spec.painted), spec.painted_head
    body = skin.wear(spec.painted, colours, head, _colours(spec, head)) if head else skin.load(
        spec.painted, colours)
    who = _Figure(spec, animation, t, direction)
    flip = who.view == "W"
    view = body.views["E" if flip else who.view]
    sign = -1 if flip else 1
    unit = np.diag([sign / body.scale, -1 / body.scale, 1]) @ _shift(-view.foot[0], -view.foot[1])
    near = "l" if flip else "r"

    def drawn(name: str) -> np.ndarray:
        """A joint of the painting. The side view has one arm and one leg, which serve for both."""
        kind, _, side = name.partition("_")
        if name not in view.joints and side:
            name = f"{kind}_r"
        return _apply(unit, np.array(view.joints[name]))

    def moved(name: str, share: float = 1) -> np.ndarray:
        return np.asarray(
            drawn(name) + (who.flat(who.posed, name) - who.flat(who.rest, name)) * share)

    out: dict[str, Matrix] = {}
    hips = drawn("hips") + (who.flat(who.posed, "hips") - who.flat(who.rest, "hips"))
    neck = who.flat(who.posed, "neck") - who.flat(who.rest, "neck") + drawn("neck")
    spine, old = neck - hips, drawn("neck") - drawn("hips")
    tall = float(np.clip(math.hypot(*spine) / math.hypot(*old), .8, 1.1))
    lean = math.degrees(math.atan2(spine[1], spine[0]) - math.atan2(old[1], old[0]))
    trunk = _shift(*hips) @ _spin(lean) @ np.diag([1, tall, 1]) @ _shift(*-drawn("hips"))
    out["body"] = trunk @ unit
    neck = _apply(trunk, drawn("neck"))
    up = who.flat(who.posed, "head") - who.flat(who.posed, "neck")
    up0 = who.flat(who.rest, "head") - who.flat(who.rest, "neck")
    nod = math.degrees(math.atan2(up[1], up[0]) - math.atan2(up0[1], up0[0]))
    drop = up - up0 if who.view in "SN" else np.zeros(2)
    tilt = _shift(*(neck + drop * .7)) @ _spin(nod) @ _shift(*-drawn("neck"))
    out["head"] = tilt @ unit
    out["back"] = out["mane"] = tilt @ unit
    hands: dict[str, np.ndarray] = {}
    for kind, first, middle, last in (("arm", "shoulder", "elbow", "wrist"), ("leg", "hip", "knee",
                                                                            "ankle")):
        for side in "rl":
            names = [f"{j}_{side}" for j in (first, middle, last)]
            painted = [drawn(n) for n in names]
            if who.view in "EW" and side != near and kind == "leg":
                painted = [p.copy() for p in painted]
            real = [who.flat(who.posed, n) for n in names]
            if kind == "leg" and body.robe and abs(who.pose["fall"]) < 5:
                # A robe hides the stride: feet that went far would come loose from its hem.
                real = [real[0] + (p - real[0]) * (_STRIDE, 1) for p in real]
            full = (spec.body.arm_length if kind == "arm" else spec.body.legs * .86) / 2
            at = moved(names[0], .75 if kind == "arm" else 1)
            for half in (0, 1):
                bone = real[half + 1] - real[half]
                long = math.hypot(*(painted[half + 1] - painted[half]))
                share = float(np.clip(math.hypot(*bone) / full, _SHORTEST, 1.08))
                way = bone / max(math.hypot(*bone), 1e-6)
                end = at + way * long * share
                out[f"{kind}_{side}_{half + 1}"] = _bone(
                    painted[half], painted[half + 1], at, end) @ unit
                at = end
            hands[f"{last}_{side}"] = at
    return who, out, hands, view, flip


def _paste(layer: skin.Layer, matrix: Matrix, size: tuple[int, int], dark: float = 1) -> Image.Image:
    """The layer on an empty canvas. ``matrix`` goes from its picture to pixels of the canvas."""
    back = np.linalg.inv(matrix @ _shift(layer.at[0], layer.at[1]))
    picture = Image.fromarray(layer.pixels, "RGBa")
    if dark < 1:
        picture = Image.fromarray(np.dstack([
            (layer.pixels[..., :3] * np.array([dark, dark, min(1, dark * 1.06)])).astype(np.uint8),
            layer.pixels[..., 3]]), "RGBa")
    return picture.transform(size, Image.Transform.AFFINE, tuple(back[:2].ravel()),
                             Image.Resampling.BICUBIC)


@lru_cache(maxsize=64)
def _gear(kind: str, prompt: str) -> tuple[Gear, float]:
    """The painted weapon and its length in body heights."""
    asked = gear_of(prompt) if kind in _OTHERS else []
    gear = GEAR[next((name for name in _OTHERS.get(kind, ()) if name in asked), PAINTED[kind])]
    return gear, gear.length * (.72 if gear.name == "chicote" else .9)


@lru_cache(maxsize=64)
def _winged(prompt: str, name: str) -> tuple[str, bool]:
    """The wings that a text gives to a painted person and whether a halo floats over the head."""
    if cast.is_creature(name):  # these have the wings that they were painted with
        return "", False
    wings = next((g for g in gear_of(prompt) if GEAR[g].kind == "wing"), "")
    return wings, "aureola" in headgear.gear_of(prompt)


def _wings(who: _Figure, places: dict[str, Matrix], view: skin.View, art: tuple[int, int],
           t: float) -> list[Matrix]:
    """Where each wing goes, from its picture to body heights: the far one first."""
    root = _apply(places["body"], np.array(view.joints["neck"])) - (0, .05)
    beat = 7 * math.sin(2 * math.pi * t)
    side_on = who.view in "EW"
    out = []
    for i, way in enumerate((-1, -1) if side_on else (-1, 1)):
        turn = (30 + 16 * (1 - i) if side_on else 4) + beat
        if who.view == "W":
            way = 1
        zoom = _SPAN / art[0]
        shape = np.diag([way, 1, 1]) @ _spin(turn) @ np.diag([zoom * (.8 if side_on else 1), -zoom, 1])
        out.append(_shift(root[0] + (0 if side_on else way * .02), root[1]) @ shape @ _shift(
            -.04 * art[0], -.5 * art[1]))
    return out


def _halo(places: dict[str, Matrix], view: skin.View) -> np.ndarray:
    """The middle of the ring over the head, in body heights."""
    layer = view.layers["head"]
    rim = (np.array(layer.rim) + layer.at) @ places["head"][:2, :2].T + places["head"][:2, 2]
    return np.array([(rim[:, 0].min() + rim[:, 0].max()) / 2, rim[:, 1].max() + .045])


def _ring(at: np.ndarray, canvas: Matrix, size: tuple[int, int]) -> Image.Image:
    x, y = _apply(canvas, at)
    unit = math.hypot(*canvas[:2, 0])
    whole = Image.new("RGBA", size)
    pen = ImageDraw.Draw(whole)
    for grow, colour, width in (
            (.0, "#1a1420", .034), (-.007, "#f4c64a", .020), (-.009, "#fff0b0", .006)):
        a, b = (_HALO + grow) * unit, (_HALO * .34 + grow) * unit
        pen.ellipse((x - a, y - b, x + a, y + b), outline=colour, width=max(1, round(width * unit)))
    return whole.convert("RGBa")


def _taut(animation: AnimationSpec, t: float) -> float:
    """How far a whip is unrolled: in the blow, and after it."""
    return 1.0 if animation.strike and t > .3 else 0.0


def _strummed(who: _Figure, hands: dict[str, np.ndarray]) -> np.ndarray:
    """Where a lute points from the hand on its neck: at the hand that plays."""
    if who.view in "EW":
        return np.array([-.8 if who.view == "E" else .8, -.5])
    way = hands["wrist_r"] - hands["wrist_l"]
    return np.asarray(way / max(math.hypot(*way), 1e-6))


def _held(kind: str, hand: np.ndarray, way: np.ndarray, spec: CharacterSpec, canvas: Matrix,
          size: tuple[int, int], taut: float = 0) -> Image.Image:
    """A painted weapon in the hand. ``way`` points along it and is short when it comes at the viewer.

    ``taut`` is how far a whip is unrolled."""
    gear, reach = _gear(kind, spec.prompt)
    if gear.name == "chicote":
        spot, end = _apply(canvas, hand), _apply(canvas, hand + way)
        unit = math.hypot(*canvas[:2, 0])
        line = links.lash((float(spot[0]), float(spot[1])),
                          math.degrees(math.atan2(spot[1] - end[1], end[0] - spot[0])),
                          reach * unit * float(np.clip(math.hypot(*way), .6, 1)), taut,
                          float(_apply(canvas, np.zeros(2))[1]))
        return links.whip(size, line, unit * 1.15).convert("RGBa")
    named = read_colors(spec.prompt)[0].get("weapon", "")
    art = Image.fromarray(gear_art(gear.art, "", named)).convert("RGBa")
    axis = json.loads((GEAR_FOLDER / "gear.json").read_text("utf-8"))[gear.art]["y"]
    share = float(np.clip(math.hypot(*way), .4, 1))
    angle = math.degrees(math.atan2(way[1], way[0]))
    long = reach / art.width
    side = 1 if -90 <= angle <= 90 else -1  # the upper edge stays up
    matrix = canvas @ _shift(*hand) @ _spin(angle) @ np.diag([long * share, -long * side, 1]) @ _shift(
        -gear.hold * art.width, -axis * art.height)
    return art.transform(size, Image.Transform.AFFINE, tuple(np.linalg.inv(matrix)[:2].ravel()),
                         Image.Resampling.BICUBIC)


def _flat_thing(kind: str, hand: np.ndarray, spec: CharacterSpec, canvas: Matrix,
                size: tuple[int, int]) -> Image.Image:
    """A book or a tray, upright in the hand and in the colour that the text gives to it."""
    gear = GEAR[_IN_HAND[kind]]
    named = read_colors(spec.prompt)[0].get(kind if kind in ("book", "potion") else "shield", "")
    art = Image.fromarray(gear_art(gear.art, "", named)).convert("RGBa")
    small = gear.length * (1.5 if kind in ("potion", "grenade") else .95) / art.height
    matrix = canvas @ _shift(*hand) @ np.diag([small, -small, 1]) @ _shift(
        -art.width / 2, -art.height * HANGS.get(gear.name, .5))
    return art.transform(size, Image.Transform.AFFINE, tuple(np.linalg.inv(matrix)[:2].ravel()),
                         Image.Resampling.BICUBIC)


def _tool_way(who: _Figure, clip: str, t: float) -> np.ndarray:
    """Where a tool points. Seen from the front or the back it is turned aside, so that it shows."""
    name = tools.OF_CLIP[clip]
    ahead = -1 if who.view == "W" else 1
    if name in ("crate", "mug"):
        return np.array([1.0, 0.0])
    if name == "watering_can":
        tilt = math.radians(-14 - 16 * math.sin(math.pi * t))
        return np.array([ahead * math.cos(tilt), math.sin(tilt)])
    if name == "fishing_rod" and who.view in "SN":
        up = who.along()[1]
        return np.array([.34, float(np.clip(up, -.62, .9)) if who.view == "S" else max(.5, float(up))])
    if name == "fishing_rod" and (clip == "fish_wait" or t > .85):  # up, so that the line hangs free
        return np.array([ahead * .80, .52])
    return who.along()


def _worked(clip: str, hands: dict[str, np.ndarray], way: np.ndarray) -> tuple[np.ndarray, Matrix]:
    """The hand that a tool hangs from, and the turn and size that bring its picture there."""
    if clip == "carry_walk":
        at = (hands["wrist_l"] + hands["wrist_r"]) / 2 + (0, .03)
    else:
        at = hands["wrist_l" if clip == "drink" else "wrist_r"]
    angle = math.degrees(math.atan2(way[1], way[0]))
    side = 1 if -90 <= angle <= 90 else -1
    share = float(np.clip(math.hypot(*way), .55, 1))
    return at, _shift(*at) @ _spin(angle) @ np.diag([share, side, 1])


def _tool(name: str, matrix: Matrix, canvas: Matrix, size: tuple[int, int]) -> Image.Image:
    made = tools.tool(name)
    whole = canvas @ matrix @ np.diag([1 / tools.UNIT, -1 / tools.UNIT, 1]) @ _shift(
        -made.grip[0], -made.grip[1])
    return made.image.transform(size, Image.Transform.AFFINE, tuple(np.linalg.inv(whole)[:2].ravel()),
                                Image.Resampling.BICUBIC)


def _work(who: _Figure, animation: AnimationSpec, index: int, matrix: Matrix, canvas: Matrix,
          size: tuple[int, int]) -> list[Overlay]:
    """Water, chips and the fishing line, each one apart from the body."""
    clip, unit = animation.name, float(canvas[0, 0])
    end = _apply(canvas @ matrix, np.array(tools.tool(tools.OF_CLIP[clip]).end))
    spot = (float(end[0]), float(end[1]))
    foot = float(_apply(canvas, np.zeros(2))[1])
    ahead = -1 if who.view == "W" else 1
    if clip == "water":
        return [_effect("water", tools.shower(spot, foot + .03 * unit, ahead, index, unit, size), False)]
    if clip == "fish_wait" or (clip == "fish_cast" and animation.time(index) > .6):
        cast_out = 1.0 if clip == "fish_wait" else min(1.0, (animation.time(index) - .5) / .45)
        far = {"S": (.10, .10), "N": (.10, -.50)}.get(who.view, (ahead * .14, .02))
        goal = (spot[0] + far[0] * unit * cast_out, foot + far[1] * unit)
        goal = (goal[0], spot[1] + (goal[1] - spot[1]) * cast_out + (index % 2) * .006 * unit)
        return [_effect("line", tools.line(spot, goal, unit, size, .02), who.view == "N")]
    return []


def _chips(spec: CharacterSpec, animation: AnimationSpec, index: int, direction: Direction,
           canvas: Matrix, size: tuple[int, int]) -> Overlay | None:
    """They fly from where the tool struck, while the tool already goes back."""
    clip = animation.name
    struck = next(i for i in range(animation.frames) if animation.time(i) >= .56)
    age = index - struck
    if not 0 <= age < 3:
        return None
    who, _, hands, _, _ = place(spec, animation, animation.time(struck), direction)
    if clip in tools.OF_CLIP:
        way = _tool_way(who, clip, animation.time(struck))
        end = tools.tool(tools.OF_CLIP[clip]).reach[1]
    else:
        way, end = who.along(), .5
    tip = hands["wrist_r"] + way / max(math.hypot(*way), 1e-6) * end * float(
        np.clip(math.hypot(*way), .55, 1))
    x, y = _apply(canvas, tip)
    return _effect("chips", tools.chips(
        (float(x), float(y)), age, float(canvas[0, 0]), size, tools.CHIPS[clip]), False)


def _camera(spec: CharacterSpec, zoom: int = 1) -> Flat:
    x, y = spec.pivot_point
    return Flat(spec.width * zoom, spec.height * zoom, (float(x * zoom), float(y * zoom)),
                spec.body_scale * spec.height * zoom, spec.view.camera_pitch)


def camera_for(spec: CharacterSpec) -> Camera:
    return _camera(spec)


def _swing(spec: CharacterSpec, animation: AnimationSpec, index: int, direction: Direction,
           canvas: Matrix, size: tuple[int, int], colour: str) -> Image.Image | None:
    """The bright arc behind a weapon that strikes."""
    if index == 0 or animation.phase(index) != "active" or any(
            sample_pose(animation, animation.time(i))["charge"] > .02 for i in (index - 1, index)):
        return None
    start, end = animation.time(index - 1), animation.time(index)
    inner, outer = [], []
    for t in np.linspace(start, end, 13):
        who, _, hands, _, _ = place(spec, animation, float(t), direction)
        if "weapon_tip" in who.posed.anchors:
            hand, way = hands["wrist_r"], who.flat(who.posed, "weapon_tip") - who.flat(
                who.posed, "wrist_r")
            tip = hand + way / .4 * _gear(
                spec.equipment.weapon if spec.equipment.weapon in PAINTED else "sword",
                spec.prompt)[1] * .9
        else:
            joint = "wrist_r" if animation.strike in (None, "weapon", "hands") else animation.strike
            if joint not in hands:
                return None
            tip = hands[joint]
            hand = tip * .55 + who.flat(who.posed, "hips") * .45
        inner.append(_apply(canvas, hand + (tip - hand) * .45))
        outer.append(_apply(canvas, tip))
    if sum(math.dist(a, b) for a, b in itertools.pairwise(outer)) < .12 * canvas[0, 0]:
        return None
    mask = Image.new("L", size)
    pen = ImageDraw.Draw(mask)
    last = len(outer) - 1
    for i in range(last):
        fade = round(225 * ((i + 1) / last) ** 1.4)
        ends = [inner[j] + (outer[j] - inner[j]) * (1 - (j / last)) * .5 for j in (i, i + 1)]
        pen.polygon([tuple(p) for p in (ends[0], outer[i], outer[i + 1], ends[1])], fill=fade)
    mask = mask.filter(ImageFilter.GaussianBlur(float(.012 * canvas[0, 0])))
    tone = np.array(parse_hex(colour), np.float32) * .35 + 255 * .65
    alpha = np.asarray(mask, np.float32)[..., None] / 255
    return Image.fromarray(np.dstack([tone * alpha, alpha * 255]).astype(np.uint8), "RGBa")


def _orb(at: np.ndarray, radius: float, size: tuple[int, int], colour: str, turn: int) -> Image.Image:
    """Energy in a hand: a white heart, a coloured glow and sparks that go around."""
    ys, xs = np.mgrid[:size[1], :size[0]].astype(np.float32)
    far = np.hypot(xs - at[0], ys - at[1]) / radius
    tone = np.array(parse_hex(colour), np.float32)
    heart = np.clip(1.7 - far * 1.7, 0, 1)[..., None]
    alpha = np.clip(np.exp(-(far / 1.15) ** 2 * 1.6) * 1.15, 0, 1)
    for i in range(4):
        way = math.radians(90 * i + 37 * turn)
        x, y = at[0] + math.cos(way) * radius * 1.45, at[1] + math.sin(way) * radius * 1.1
        alpha = np.maximum(alpha, np.clip(1.4 - np.hypot(xs - x, ys - y) / (radius * .17), 0, 1))
    alpha[alpha < .02] = 0
    rgb = tone * (1 - heart) + 255 * heart
    return Image.fromarray(np.dstack([rgb * alpha[..., None], alpha * 255]).astype(np.uint8), "RGBa")


def _effect(kind: str, image: Image.Image, behind: bool) -> Overlay:
    """An effect at the final size, cut to what it covers."""
    small = image.resize(
        (image.width // SOFT, image.height // SOFT), Image.Resampling.BOX).convert("RGBA")
    box = small.getchannel("A").point(lambda a: 255 * (a > 4)).getbbox() or (0, 0, 1, 1)
    return Overlay(kind, np.asarray(small.crop(box)).copy(), box[0], box[1], behind)


def _fallen(who: _Figure) -> Matrix:
    """Seen from the front or the back a body turns around its hips and comes to lie on the ground."""
    if not who.roll:
        return np.eye(3)
    down = abs(math.sin(math.radians(who.roll)))
    legs = who.spec.body.legs
    fallen: Matrix = _shift(0, legs - down * (legs - .16)) @ _spin(who.roll) @ _shift(0, -legs)
    return fallen


def extents(spec: CharacterSpec, animation: AnimationSpec, index: int, direction: Direction) -> tuple[
        float, float, float, float]:
    """Left, right, down and up reach from the ground point, in heights of the canvas unit."""
    who, places, hands, view, _ = place(spec, animation, animation.time(index), direction)
    spec = who.spec
    fallen = _fallen(who)
    side_on = who.view in "EW"
    points = []
    for name, matrix in places.items():
        art = name.replace("_l_", "_r_") if side_on else name
        if art in view.layers:
            layer = view.layers[art]
            rim = np.array(layer.rim) + layer.at
            whole = fallen @ matrix
            points.append(rim @ whole[:2, :2].T + whole[:2, 2])
    wings, halo = _winged(spec.prompt, spec.painted or "")
    if wings:
        tall, wide = gear_art(wings).shape[:2]
        corners = np.array([(0, 0), (wide, 0), (wide, tall), (0, tall)], float)
        for matrix in _wings(who, places, view, (wide, tall), animation.time(index)):
            whole = fallen @ matrix
            points.append(corners @ whole[:2, :2].T + whole[:2, 2])
    if halo:
        points.append(np.array([_apply(fallen, _halo(places, view) + np.array([x, y]))
                                for x in (-_HALO, _HALO) for y in (-.06, .06)]))
    if animation.name in tools.OF_CLIP:
        _, matrix = _worked(animation.name, hands, _tool_way(who, animation.name, animation.time(index)))
        points.append(np.array([_apply(fallen @ matrix, np.array([x, 0.0]))
                                for x in tools.tool(tools.OF_CLIP[animation.name]).reach]))
    elif spec.equipment.weapon in tools.CARRIED and "weapon_tip" in who.posed.anchors:
        _, matrix = _worked("", hands, who.along())
        points.append(np.array([_apply(fallen @ matrix, np.array([x, 0.0]))
                                for x in tools.tool(spec.equipment.weapon).reach]))
    elif spec.equipment.weapon in PAINTED and "weapon_tip" in who.posed.anchors:
        way = who.along()
        gear, reach = _gear(spec.equipment.weapon, spec.prompt)
        way = way / max(math.hypot(*way), 1e-6) * reach
        with Image.open(GEAR_FOLDER / f"{gear.art}.webp") as picture:  # a scythe reaches far to its side
            wide = np.array([-way[1], way[0]]) * picture.height / picture.width * .8
        if gear.name == "chicote":  # only as long as it is at this moment
            way = way * (1 if _taut(animation, animation.time(index)) else .35)
            wide = np.array([-way[1], way[0]]) * .15
        points.append(np.array([_apply(fallen, hands["wrist_r"] + way * end + wide * edge)
                                for end in (1 - gear.hold, -gear.hold) for edge in (-1, 1)]))
    every = np.concatenate(points) * who.size
    (left, low), (right, high) = every.min(0), every.max(0)
    return -float(left), float(right), -float(low), float(high)


@dataclass
class Drawn:
    rendered: Rendered
    anchors: dict[str, Anchor]
    joints: dict[str, tuple[float, float]]
    effects: list[Overlay]


def draw(spec: CharacterSpec, animation: AnimationSpec, index: int, direction: Direction) -> Drawn:
    """One frame, its anchors and its joints, all in pixels of the canvas."""
    who, places, hands, view, flip = place(spec, animation, animation.time(index), direction)
    spec = who.spec
    camera = _camera(spec, SOFT)
    u = camera.scale * who.size
    canvas = _shift(*camera.pivot) @ np.diag([u, -u, 1]) @ _fallen(who)
    size = (camera.width, camera.height)
    far = "r" if flip else "l"
    side_on = who.view in "EW"
    away = who.view == "N"
    items: list[_Item] = []

    def add(name: str, order: float, part: str, art: str | None = None, dark: float = 1) -> None:
        layer = view.layers.get(art or part)
        if layer is not None:
            items.append(_Item(name, order, _paste(layer, canvas @ places[part], size, dark)))

    add("body", 6 if away else 0, "back")
    add("head", 6.1 if away else .1, "mane")
    add("body", 5, "body")
    add("head", 7, "head")
    order = {}
    for side in "rl":
        is_far = side_on and side == far
        art = "r" if side_on else side
        step = 1 if is_far else 3 if side_on else 2 + who.depth(f"ankle_{side}")
        for half in (1, 2):
            add(f"leg_{side}", step + half * .1, f"leg_{side}_{half}", f"leg_{art}_{half}",
                .78 if is_far else 1)
        wrist, high = who.depth(f"wrist_{side}"), hands[f"wrist_{side}"][1] > .56
        if side_on:
            level = .5 if is_far else 8.0
        elif wrist < -.03:
            level = 1.0 if not (away and high) else .4
        else:
            level = 8.0 if high else 5.5
        order[side] = level
        for half in (1, 2):
            add(f"arm_{side}", level + half * .1, f"arm_{side}_{half}", f"arm_{art}_{half}",
                .78 if is_far else 1)

    wings, halo = _winged(spec.prompt, spec.painted or "")
    if wings:
        plumes = Image.fromarray(gear_art(wings, "", colours_of(spec.prompt).get("wings", "")))
        for i, matrix in enumerate(_wings(who, places, view, plumes.size, animation.time(index))):
            wing = np.asarray(plumes.convert("RGBa")).copy()
            if side_on and i == 0:
                wing[..., :3] = (wing[..., :3] * .78).astype(np.uint8)
            items.append(_Item("cape", (6.05 if away else -1) + i * .01, Image.fromarray(
                wing, "RGBa").transform(size, Image.Transform.AFFINE, tuple(np.linalg.inv(
                    canvas @ matrix)[:2].ravel()), Image.Resampling.BICUBIC)))
    if halo:
        items.append(_Item("head", 9.5, _ring(_halo(places, view), canvas, size)))
    gear = spec.equipment
    bolt = gear.weapon in PAINTED and _gear(gear.weapon, spec.prompt)[0].bolt
    modelled = set() if bolt else {"flash"}  # a crossbow makes no fire
    clip = animation.name
    work = None
    if clip in tools.OF_CLIP:
        _, work = _worked(clip, hands, _tool_way(who, clip, animation.time(index)))
        side = "l" if clip == "drink" else "r"
        level = order[side] + .15
        if clip == "carry_walk":  # both arms go around it
            level = 1.6 if away else 7.9 if side_on else 5.4
        shown = clip != "drink" or .2 < animation.time(index) < .95
        if shown:
            items.append(_Item("weapon" if side == "r" else "off_hand", level,
                               _tool(tools.OF_CLIP[clip], work, canvas, size)))
    elif gear.weapon in tools.CARRIED and "weapon_tip" in who.posed.anchors:
        items.append(_Item("weapon", order["r"] + .15, _tool(
            gear.weapon, _worked("", hands, who.along())[1], canvas, size)))
    elif gear.weapon == "lute":
        items.append(_Item("weapon", 1.6 if away else max(order.values()) - .2, _held(
            "lute", hands["wrist_l"], _strummed(who, hands), spec, canvas, size)))
    elif gear.weapon in PAINTED and "weapon_tip" in who.posed.anchors:
        items.append(_Item("weapon", order["r"] + .15, _held(
            gear.weapon, hands["wrist_r"], who.along(), spec, canvas, size,
            _taut(animation, animation.time(index)))))
    elif gear.weapon != "none":
        modelled.add("weapon")
    if clip in tools.OF_CLIP:
        pass
    elif gear.off_hand in PAINTED:
        way = who.flat(who.posed, "wrist_l") - who.flat(who.posed, "elbow_l")
        items.append(_Item("off_hand", order["l"] + .15, _held(
            gear.off_hand, hands["wrist_l"], np.array([way[1], -way[0]]) / .12, spec, canvas, size)))
    elif gear.off_hand in _IN_HAND:
        items.append(_Item("off_hand", order["l"] - .05, _flat_thing(
            gear.off_hand, hands["wrist_l"], spec, canvas, size)))
    elif gear.off_hand != "none":
        modelled.add("off_hand")
    for name in sorted(modelled):
        prims = [p for p in who.posed.scene.prims if p.layer == name]
        if not prims:
            continue
        side = "l" if name == "off_hand" or gear.weapon == "bow" else "r"
        gap = (hands[f"wrist_{side}"] - who.flat(who.posed, f"wrist_{side}")) * u
        moved = replace(camera, pivot=(camera.pivot[0] + gap[0], camera.pivot[1] - gap[1]))
        made = _modelled(prims, moved, spec)
        items.append(_Item(name, 9 if name in ("energy", "flash") else order[side] + (
            .3 if name == "off_hand" else .15), made))
    effects: list[Overlay] = []
    glow = spec.appearance.materials.get("glow", "#8fd3ff")
    if who.pose["charge"] > .02:
        spot = (hands["wrist_l"] if gear.weapon != "none" else (hands["wrist_l"] + hands["wrist_r"]) / 2)
        effects.append(_effect("energy", _orb(
            _apply(canvas, spot), (.05 + .07 * who.pose["charge"]) * u, size, glow, index), away))
    if work is not None:
        effects += _work(who, animation, index, work, canvas, size)
    if clip in tools.CHIPS:
        flown = _chips(spec, animation, index, direction, canvas, size)
        effects += [flown] if flown else []
    if clip == "plant" and .2 < animation.time(index) < .8:
        x, y = _apply(canvas, hands["wrist_l"])
        effects.append(_effect("seeds", tools.seeds(
            (float(x), float(y)), float(_apply(canvas, np.zeros(2))[1]),
            (animation.time(index) - .2) / .6, float(canvas[0, 0]), size), False))
    arc = _swing(spec, animation, index, direction, canvas, size, glow) if (
        animation.strike and clip not in tools.CHIPS and gear.weapon != "lute") else None
    if gear.weapon == "lute" and animation.strike and animation.time(index) > .3:
        x, y = _apply(canvas, (hands["wrist_l"] + hands["wrist_r"]) / 2)
        effects.append(_effect("notes", tools.notes(
            (float(x), float(y)), {"S": (0, 1), "N": (0, -1), "E": (1, 0), "W": (-1, 0)}[who.view],
            (animation.time(index) - .3) / .7, float(canvas[0, 0]), size, glow), away))
    if arc:
        effects.append(_effect("trail", arc, away))
    joints = {**{name: who.flat(who.posed, name) for name in who.posed.joints}, **hands}
    return Drawn(_flatten(items, size), _anchors(who, hands, canvas),
                 {k: tuple(_apply(canvas, v) / SOFT) for k, v in joints.items()}, effects)


def _modelled(prims: list[Prim], camera: Flat, spec: CharacterSpec) -> Image.Image:
    """Things without a painting, such as a shield. Only what they cover is worked out."""
    from spriteforge.render.character import character_materials

    middle = [camera.project(p.center) for p in prims]
    room = [float(np.max(p.radii)) * 1.8 * camera.scale + 4 for p in prims]
    left = int(max(0, min(m[0] - r for m, r in zip(middle, room, strict=True))))
    top = int(max(0, min(m[1] - r for m, r in zip(middle, room, strict=True))))
    right = int(min(camera.width, max(m[0] + r for m, r in zip(middle, room, strict=True))))
    low = int(min(camera.height, max(m[1] + r for m, r in zip(middle, room, strict=True))))
    whole = Image.new("RGBa", (camera.width, camera.height))
    if right - left < 2 or low - top < 2:
        return whole
    window = Flat(right - left, low - top, (camera.pivot[0] - left, camera.pivot[1] - top),
                  camera.scale, camera.pitch)
    made = render(Scene(prims), window, character_materials(spec), "anime", spec.view.light).rgba
    whole.paste(Image.fromarray(made).convert("RGBa"), (left, top))
    return whole


def _flatten(items: Iterable[_Item], size: tuple[int, int]) -> Rendered:
    small = (size[0] // SOFT, size[1] // SOFT)
    whole = Image.new("RGBa", size)
    masks: dict[str, np.ndarray] = {}
    for item in sorted(items, key=lambda i: i.order):
        alpha = item.image.getchannel("a")
        cover = ImageChops.invert(alpha)
        below = Image.merge("RGBa", [ImageChops.multiply(c, cover) for c in whole.split()])
        whole = Image.merge("RGBa", [
            ImageChops.add(a, b) for a, b in zip(below.split(), item.image.split(), strict=True)])
        shape = np.asarray(alpha.resize(small, Image.Resampling.BOX)) > 127
        for other in masks.values():
            other &= ~shape
        masks[item.name] = masks.get(item.name, np.zeros_like(shape)) | shape
    made = np.asarray(whole.resize(small, Image.Resampling.LANCZOS).convert("RGBA")).copy()
    made[made[..., 3] < 8] = 0
    return Rendered(made, masks)


def _anchors(who: _Figure, hands: dict[str, np.ndarray], canvas: Matrix) -> dict[str, Anchor]:
    spots = {name: who.flat(who.posed, name) for name in who.posed.anchors}
    spots |= {"hand_r": hands["wrist_r"], "hand_l": hands["wrist_l"]}
    if "weapon_tip" in spots:
        spots["weapon_tip"] = spots["weapon_tip"] + hands["wrist_r"] - who.flat(who.posed, "wrist_r")
    out = {}
    for name, spot in spots.items():
        x, y = _apply(canvas, spot) / SOFT
        out[name] = Anchor(x=round(float(x), 2), y=round(float(y), 2))
    return out
