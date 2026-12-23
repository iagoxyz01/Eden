"""Weapons, wings and tails for painted fighters.

Each one is a single drawing that lies along the x axis. It is turned to fit the hand or the back in
every key pose, so it keeps its shape in all frames.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.fighter.assemble import AIRBORNE, Drawing
from spriteforge.fighter.clips import Clip, Step
from spriteforge.fighter.hybrid import PARTS, cut_part, near_side, part_map
from spriteforge.fighter.physique import Physique, plain
from spriteforge.storage.images import Rgba

FOLDER = Path(str(resources.files("spriteforge"))) / "data" / "fighter_gear"
Kind = Literal["slash", "thrust", "smash", "wing", "tail", "arms"]


@dataclass(frozen=True)
class Gear:
    name: str
    label: str
    kind: Kind
    length: float  # body heights
    hold: float  # where the hand holds it, as a share of the length
    asked_by: str

    @property
    def weapon(self) -> bool:
        return self.kind in ("slash", "thrust", "smash")

    @property
    def ready(self) -> bool:
        return self.kind == "arms" or (FOLDER / f"{self.name}.webp").is_file()


GEAR: dict[str, Gear] = {g.name: g for g in (
    Gear("katana", "Katana", "slash", .66, .13, r"katanas?|samurai|ninja\w*|ronin"),
    Gear("espada", "Espada", "slash", .66, .1, r"espad(?:a|as|ao|oes)|sword|sabre|cavaleir[oa]|knight"),
    Gear("machado", "Machado", "smash", .62, .16, r"machad(?:o|os|inho)|axe|viking|lenhador"),
    Gear("martelo", "Martelo", "smash", .7, .16, r"martelos?|marreta|hammer"),
    Gear("lanca", "Lança", "thrust", 1.15, .34, r"lancas?|spear|lanceir[oa]"),
    Gear("foice", "Foice", "slash", .95, .24, r"foices?|scythe|ceifador\w*"),
    Gear("bastao", "Bastão", "thrust", 1.05, .36, r"bast(?:ao|oes)|cajado|staff|bo"),
    Gear("adaga", "Adaga", "slash", .32, .16, r"adagas?|facas?|punhal|dagger|knife"),
    Gear("tridente", "Tridente", "thrust", 1.1, .34, r"tridentes?|trident"),
    Gear("clava", "Clava", "smash", .66, .14, r"clavas?|porretes?|tacape|club|kanabo|mace"),
    Gear("quatro_bracos", "Quatro braços", "arms", .4, 0,
         r"(?:quatro|4|varios|seis|6|muitos) bracos|(?:four|4) arms|bracos extras?"),
    Gear("asa_dragao", "Asas de dragão", "wing", .62, 0, r"asas? de (?:dragao|demonio|morcego)"),
    Gear("asa_anjo", "Asas de anjo", "wing", .62, 0, r"asas?|alad[oa]|anjo|angel|wings?|winged"),
    Gear("cauda_dragao", "Cauda de dragão", "tail", .6, 0,
         r"(?:cauda|rabo) de (?:dragao|crocodilo|jacare|lagarto|dinossauro)"),
    Gear("cauda_leao", "Cauda de leão", "tail", .5, 0, r"(?:cauda|rabo)(?: de (?:leao|touro))?|tail"),
    Gear("cauda_raposa", "Cauda de raposa", "tail", .5, 0, r"(?:cauda|rabo) de (?:raposa|lobo)|kitsune"),
    Gear("cauda_escorpiao", "Cauda de escorpião", "tail", .6, 0, r"(?:cauda|rabo) de escorpiao"),
)}

# The direction of a weapon in each pose: 0 points forwards and 90 points up.
_ANGLES = {
    "strong_1": 128, "strong_2": 6, "fierce_1": 165, "fierce_2": 4, "fierce_3": -48, "jab": 112,
    "upper_1": -62, "upper_2": 82, "dragon": 86, "crouch": 48, "low_jab": 100, "low_kick": 130,
    "sweep": 150, "air_punch": -42, "win": 86, "taunt": -65, "guard": 74, "guard_low": 70, "lying": 8,
    "fall_1": 120, "ball_1": 160, "ball_2": 8, "throw": 60, "short": 150, "chamber": 70,
    "chamber_2": 120, "kick_end": 100, "side_kick": 165, "high_kick": 170, "axe_1": 165, "axe_2": 160,
    "air_kick": 165, "dash": 150, "backdash": 60, "hit_high": 30, "hit_low": 40, "rise": 20,
    "spin_1": 10, "spin_2": 60, "spin_3": 170, "spin_4": 120, "tuck": 40}
_REST = 60
# A pole points at the opponent before the thrust, instead of going behind the shoulder.
_POLE = {"strong_1": 14, "fierce_1": 10, "jab": 60, "ball_1": 12, "dash": 8, "low_jab": 50,
         "fierce_3": -20, "crouch": 25}


def gear_of(prompt: str) -> list[str]:
    """At most one weapon, one pair of wings, one tail and more arms, as named in a text."""
    text = plain(prompt)
    if re.search(r"\b(?:sem armas?|desarmad[oa]|unarmed)\b", text):
        text = re.sub("|".join(g.asked_by for g in GEAR.values() if g.weapon), " ", text)
    found: dict[str, tuple[int, str]] = {}
    for gear in GEAR.values():
        slot = "weapon" if gear.weapon else gear.kind
        for match in re.finditer(rf"\b(?:{gear.asked_by})\b", text):
            if slot not in found or len(match.group()) > found[slot][0]:
                found[slot] = (len(match.group()), gear.name)
    return [name for _, name in found.values()]


@lru_cache(maxsize=32)
def _art(name: str) -> Rgba:
    with Image.open(FOLDER / f"{name}.webp") as image:
        return np.asarray(image.convert("RGBA"))


@lru_cache(maxsize=32)
def _note(name: str) -> dict[str, float]:
    """``y``: the height of the axis of the drawing, as a share of its image."""
    out: dict[str, float] = json.loads((FOLDER / "gear.json").read_text("utf-8"))[name]
    return out


def equip(
    drawings: dict[str, Drawing], clips: dict[str, Clip], names: Sequence[str], physique: Physique
) -> tuple[dict[str, Drawing], dict[str, Clip]]:
    """Put the gear on every pose, and fit the moves to it: reach, weight, and swaying tails."""
    gears = [GEAR[n] for n in names]
    if not gears:
        return drawings, clips
    weapon = next((g for g in gears if g.weapon), None)
    sways = any(g.kind in ("wing", "tail") for g in gears)
    made: dict[str, Drawing] = {}
    out = {}
    clock = 0.0
    for name, clip in clips.items():
        steps = []
        total = sum(s.ms for s in clip.steps)
        clock = 0.0
        for step in clip.steps:
            beat = round(4 * clock / total) % 4 if sways else 0
            clock += step.ms
            key = f"{step.pose}~{beat}"
            if key not in made:
                bare = drawings[step.pose].settled(step.pose in AIRBORNE)
                made[key] = _wear(bare, step.pose, beat, gears, physique)
            steps.append(replace(step, pose=key))
        out[name] = _armed(name, replace(clip, steps=steps), weapon) if weapon else replace(
            clip, steps=steps)
    return made, out


def _armed(name: str, clip: Clip, weapon: Gear) -> Clip:
    """The hand that holds a weapon hits with the weapon. A heavy one is slower."""
    if clip.strike != "wrist_r":
        return clip
    slow = 1.35 if weapon.kind == "smash" else 1.0

    def fit(step: Step) -> Step:
        late = step.phase in ("startup", "recovery")
        return replace(step, ms=round(step.ms * slow) if late else step.ms,
                       trail="blade_r" if step.trail == "wrist_r" else step.trail)

    return replace(clip, steps=[fit(s) for s in clip.steps], strike="blade_r")


def _wear(
    drawing: Drawing, pose: str, beat: int, gears: Sequence[Gear], physique: Physique
) -> Drawing:
    margin = round(max(g.length for g in gears) * drawing.scale * 1.1)
    h, w = drawing.image.shape[:2]
    size = (w + 2 * margin, h + 2 * margin)
    ground = (drawing.ground[0] + margin, drawing.ground[1] + margin)
    ys, xs = np.nonzero(drawing.image[::8, ::8, 3] > 128)
    centre = (float(xs.mean()) * 8 + margin, float(ys.mean()) * 8 + margin)
    joints = dict(drawing.joints)

    def spot(point: np.ndarray) -> tuple[float, float]:
        return (ground[0] + float(point[0]) * drawing.scale, ground[1] - float(point[1]) * drawing.scale)

    body = Image.new("RGBA", size)
    body.paste(Image.fromarray(drawing.image), (margin, margin))
    behind, front = Image.new("RGBA", size), Image.new("RGBA", size)
    hips = (joints["hip_r"] + joints["hip_l"]) / 2
    spine = joints["neck"] - hips
    lean = math.degrees(math.atan2(float(spine[1]), float(spine[0])))
    sway = math.sin(beat * math.pi / 2)
    flat = pose.startswith(("lying", "fall"))
    for gear in gears:
        reach = gear.length * drawing.scale
        if gear.kind == "wing":
            root = hips + spine * 0.86
            for share, turn, dark in ((0.92, -16, 0.72), (1.0, 0, 1.0)):
                angle = lean + (75 if flat else 48) + turn + 9 * sway * (1 if dark == 1 else 0.7)
                behind.alpha_composite(_put(gear, size, spot(root), angle, reach * share, dark))
        elif gear.kind == "arms":
            below = {k: joints[k] - spine * 0.24 for k in ("shoulder_r", "shoulder_l")}
            for part, turn, layer in (("arm_far", -30, behind), ("arm_near", -34, front)):
                limb = _limb(drawing, physique, part)
                side = near_side(joints)
                side = side if part == "arm_near" else "l" if side == "r" else "r"
                hang = np.array(spot(joints[f"shoulder_{side}"])) - margin
                layer.alpha_composite(_turned(
                    limb, (float(hang[0]), float(hang[1])), size, spot(below[f"shoulder_{side}"]),
                    turn, 0.94))
            top = Image.new("RGBA", size)
            top.paste(Image.fromarray(_limb(drawing, physique, "arm_near")), (margin, margin))
            front.alpha_composite(top)
        elif gear.kind == "tail":
            root = hips + spine * 0.02
            behind.alpha_composite(_put(gear, size, spot(root), lean + 104 + 8 * sway, reach))
        else:
            wrist, elbow = joints["wrist_r"], joints["elbow_r"]
            arm = wrist[:2] - elbow[:2]
            fist = wrist[:2] + arm / max(float(np.linalg.norm(arm)), 1e-6) * 0.035
            fist = fist + _miss(drawing, physique, fist, arm)
            angle = _ANGLES.get(pose, _REST)
            if gear.kind == "thrust":
                angle = _POLE.get(pose, angle)
            seen = near_side(joints) == "r"
            piece = _put(gear, size, spot(fist), angle, reach)
            (front if seen else behind).alpha_composite(piece)
            if seen:
                front.alpha_composite(_fist(drawing, physique, spot(fist), size, margin))
            way = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
            tip = fist + way * gear.length * (1 - gear.hold)
            joints["blade_r"] = np.array([*tip, wrist[2]])
    behind.alpha_composite(body)
    behind.alpha_composite(front)
    box = behind.getchannel("A").getbbox() or (0, 0, *size)
    return Drawing(
        np.asarray(behind.crop(box)), (ground[0] - box[0], ground[1] - box[1]), drawing.scale, joints,
        centre=(centre[0] - box[0], centre[1] - box[1]))


def _miss(drawing: Drawing, physique: Physique, fist: np.ndarray, arm: np.ndarray) -> np.ndarray:
    """How far the drawn fist lies beside the line of the arm, because the model is not exact."""
    y, x = np.mgrid[0:drawing.image.shape[0]:3, 0:drawing.image.shape[1]:3]
    dx = (x - drawing.ground[0]) / drawing.scale - fist[0]
    dy = (drawing.ground[1] - y) / drawing.scale - fist[1]
    near = part_map(drawing, physique)[::3, ::3] == PARTS.index("arm_near") + 1
    found = near & (np.hypot(dx, dy) < 0.075) & (drawing.image[::3, ::3, 3] > 128)
    if found.sum() < 30:
        return np.zeros(2)
    side = np.array([-arm[1], arm[0]]) / max(float(np.linalg.norm(arm)), 1e-6)
    return np.asarray(side * float(np.mean(dx[found] * side[0] + dy[found] * side[1])))


def _fist(
    drawing: Drawing, physique: Physique, at: tuple[float, float], size: tuple[int, int], margin: int
) -> Image.Image:
    """The fingers again, to lay them over the handle."""
    r = 0.043 * physique.body.bulk**0.5 * drawing.scale
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).ellipse([at[0] - r, at[1] - r, at[0] + r, at[1] + r], fill=255)
    near = part_map(drawing, physique) == PARTS.index("arm_near") + 1
    hand = drawing.image.copy()
    hand[..., 3] = np.where(near, hand[..., 3], 0)
    layer = Image.new("RGBA", size)
    layer.paste(Image.fromarray(hand), (margin, margin))
    soft = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.5)), np.float32) / 255
    a = np.asarray(layer).copy()
    a[..., 3] = (a[..., 3] * soft).round()
    return Image.fromarray(a)


def _put(
    gear: Gear, size: tuple[int, int], at: tuple[float, float], angle: float, reach: float,
    light: float = 1.0,
) -> Image.Image:
    """The drawing turned around its handle. It is mirrored when it points back, so its edge leads."""
    art = _art(gear.name)
    h, w = art.shape[:2]
    return _turned(art, (gear.hold * w, _note(gear.name)["y"] * h), size, at, angle, reach / w, light,
                   mirror=not gear.weapon)  # wings and tails are drawn for the back


def _limb(drawing: Drawing, physique: Physique, part: str) -> Rgba:
    names: list[str] = list(PARTS)
    alone = drawing.image.copy()
    alone[part_map(drawing, physique) != names.index(part) + 1] = 0
    alone = _largest(alone)
    return cut_part(drawing.image, alone[..., 3] > 0)


def _largest(image: Rgba) -> Rgba:
    """The biggest piece, found by flooding. Works without scipy, at a third of the size."""
    solid = Image.fromarray(image[..., 3]).reduce(3).point(lambda a: 255 if a > 60 else 0)
    best, size = 0, 0
    pixels = np.asarray(solid).copy()
    for tag in range(1, 9):  # the first few pieces are enough
        left = np.argwhere(pixels == 255)
        if not len(left):
            break
        y, x = left[len(left) // 2]
        ImageDraw.floodfill(solid, (int(x), int(y)), tag)
        pixels = np.asarray(solid).copy()
        count = int((pixels == tag).sum())
        if count > size:
            best, size = tag, count
    keep = Image.fromarray((pixels == best).astype(np.uint8) * 255).resize(
        (solid.width * 3, solid.height * 3), Image.Resampling.NEAREST)
    mask = np.asarray(keep.filter(ImageFilter.MaxFilter(3)))[: image.shape[0], : image.shape[1]]
    out = image.copy()
    out[mask == 0] = 0
    return out


def _turned(
    art: Rgba, hold: tuple[float, float], size: tuple[int, int], at: tuple[float, float], angle: float,
    zoom: float, light: float = 1.0, mirror: bool = False,
) -> Image.Image:
    """A picture turned and scaled around one of its points, which lands on ``at``."""
    h, w = art.shape[:2]
    a = math.radians(angle)
    back = -1.0 if mirror else 1.0
    turn = np.array([[math.cos(a), math.sin(a) * back], [-math.sin(a), math.cos(a) * back]]) * zoom
    inverse = np.linalg.inv(turn)
    start = np.array(hold) - inverse @ np.array(at)
    pre = art.astype(np.float32)
    pre[..., :3] *= pre[..., 3:] / 255 * light
    picture = Image.fromarray(pre.round().astype(np.uint8))
    if zoom < 0.7:  # shrink first, so that thin lines survive
        half = max(zoom * 1.3, 0.1)
        picture = picture.resize((max(1, round(w * half)), max(1, round(h * half))), 
                                 Image.Resampling.BOX)
        inverse = np.diag([picture.width / w, picture.height / h]) @ inverse
        start = np.array([picture.width / w, picture.height / h]) * start
    moved = np.asarray(picture.transform(
        size, Image.Transform.AFFINE,
        (inverse[0, 0], inverse[0, 1], start[0], inverse[1, 0], inverse[1, 1], start[1]),
        Image.Resampling.BICUBIC), np.float32)
    alpha = moved[..., 3:]
    rgb = np.where(alpha > 0, moved[..., :3] * 255 / np.maximum(alpha, 1), 0)
    return Image.fromarray(np.concatenate([rgb, alpha], -1).clip(0, 255).round().astype(np.uint8))
