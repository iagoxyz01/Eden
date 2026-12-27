"""Forward kinematics: CharacterSpec + pose -> 3D scene and named anchors."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from spriteforge.animation.kit import add_kit, crawling, enchant
from spriteforge.animation.wear import (
    add_belly,
    add_clothes,
    add_extras,
    add_face,
    add_hair,
    add_headgear,
    add_wings,
)
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.pixel.color import parse_hex
from spriteforge.render.equipment import (
    BOWS,
    GUNS,
    ONE_HANDED_GUNS,
    WEAPON_REACH,
    add_crown,
    add_off_hand,
    add_weapon,
)
from spriteforge.render.held import SHOWN
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Pose = dict[str, float]


@dataclass
class Posed:
    scene: Scene
    anchors: dict[str, Vec] = field(default_factory=dict)
    joints: dict[str, Vec] = field(default_factory=dict)

    def move(self, rot: Vec, offset: Vec) -> None:
        self.scene.transform(rot, offset)
        self.anchors = {k: rot @ v + offset for k, v in self.anchors.items()}
        self.joints = {k: rot @ v + offset for k, v in self.joints.items()}


# Degrees that these turn to the viewer in games seen from the side: a crab walks sideways, and the
# face of a round body would sit on its very edge. The wings of a bat need width in every view.
SHOWS_FACE = {"crab": 64, "scorpion": 24, "spider": 26, "slime": 48, "eye": 24, "mushroom": 26,
              "ghost": 38, "octopus": 34, "jellyfish": 26, "grimoire": 48, "living_blade": 48,
              "gel_cube": 38}


def pose_character(spec: CharacterSpec, pose: Pose, yaw: float) -> Posed:
    from spriteforge.animation.beasts import BEASTS
    from spriteforge.animation.bosses import BOSSES  # these build on this module
    from spriteforge.animation.creatures import CREATURES
    from spriteforge.animation.critters import CRITTERS
    from spriteforge.animation.fauna import FAUNA
    from spriteforge.animation.flock import FLOCK
    from spriteforge.animation.forest import FOREST
    from spriteforge.animation.garden import GARDEN
    from spriteforge.animation.giants import GIANTS
    from spriteforge.animation.haunts import HAUNTS
    from spriteforge.animation.machines import MACHINES
    from spriteforge.animation.mount import ride
    from spriteforge.animation.myths import MYTHS
    from spriteforge.animation.oddities import ODDITIES
    from spriteforge.animation.sea import SEA
    from spriteforge.animation.sidefoes import SIDE_FOES
    from spriteforge.animation.wild import WILD
    from spriteforge.animation.zoo import ZOO

    builder = {
        "humanoid": _humanoid, "slime": _slime, "ghost": _ghost, "bat": _bat,
        "quadruped": _quadruped, **CREATURES, **BEASTS, **CRITTERS, **FLOCK, **SIDE_FOES,
        **GARDEN, **WILD, **FOREST, **SEA, **MYTHS, **BOSSES, **GIANTS, **MACHINES,
        **HAUNTS, **FAUNA, **ZOO, **ODDITIES,
    }[spec.appearance.rig]
    toward = 38 if spec.appearance.rig == "bat" else (
        SHOWS_FACE.get(spec.appearance.rig, 0) if spec.view.kind == "side" else 0)
    yaw -= toward * float(np.sin(np.radians(yaw)))
    yaw += pose["turn"]
    if spec.appearance.rig == "humanoid" and spec.equipment.mount != "none":
        builder = ride
    posed = builder(spec, {**pose, "yaw": yaw})
    size = spec.body.height
    for p in posed.scene.prims:
        p.center = p.center * size
        p.radii = p.radii * size
    turn = rot_y(yaw)
    posed.anchors = {k: v * size for k, v in posed.anchors.items()}
    posed.joints = {k: v * size for k, v in posed.joints.items()}
    posed.move(turn, vec(0, 0, 0))
    return posed


def _ground(posed: Posed, lift: float, layers: set[str] | None = None) -> Posed:
    """Put the lowest body point on the floor, so feet never float or sink."""
    body = Scene([p for p in posed.scene.prims if layers is None or p.layer in layers])
    posed.move(np.eye(3), vec(0, lift - body.min_y(), 0))
    return posed


def _limb(
    scene: Scene, start: Vec, frame: Vec, bend1: float, bend2: float, out: float, length: float,
    radii: tuple[float, float, float], mats: tuple[str, str], layer: str,
) -> tuple[Vec, Vec, Vec]:
    """Draw a two-segment limb. Returns the middle joint, the end and the end frame."""
    upper = frame @ rot_z(out) @ rot_x(-bend1)
    mid = start + upper @ vec(0, -length / 2, 0)
    lower = upper @ rot_x(-bend2)
    end = mid + lower @ vec(0, -length / 2, 0)
    scene.tube(start, mid, radii[0], radii[1], mats[0], layer, layer)
    scene.tube(mid, end, radii[1], radii[2], mats[1], layer, layer)
    return mid, end, lower


def _humanoid(spec: CharacterSpec, p: Pose) -> Posed:
    b, look, gear = spec.body, spec.appearance, spec.equipment
    s = Scene()
    robe = look.outfit == "robe"
    armor = look.outfit == "armor"
    bare = look.outfit == "bare"
    bone = look.skeletal
    skin = "bone" if bone else "skin"
    leg_r = b.limb_radius * (0.62 if bone else 1.12) * (0.75 + 0.25 * b.bulk)
    arm_r = b.limb_radius * (0.6 if bone else 1.0) * (0.6 + 0.4 * b.bulk)
    head_r = b.head / 2
    torso_len = 1 - b.head - b.legs + head_r * 0.12

    if "one_leg" in look.extras:  # it hops on the one it has
        hop = abs(p["leg_r"] - p["leg_l"]) / 60
        p = {**p, "leg_r": 0.35 * p["leg_r"], "leg_out": 0.0, "lift": p["lift"] + 0.07 * hop,
             "knee_r": p["knee_r"] * 0.5 + 16 * hop}
    if "crawl" in look.extras and abs(p["fall"]) < 5:
        p = crawling(p)
    root = rot_x(-p["fall"])
    lean = root @ rot_x(p["lean"])
    hips = vec(0, b.legs + p["bob"], 0)
    chest_frame = lean @ rot_y(p["twist"])
    crouch = 1 - 0.10 * max(p["squash"], 0) if abs(p["fall"]) < 5 else 1.0
    neck = hips + lean @ vec(0, torso_len * crouch, 0)
    half_sh = b.shoulder_width / 2 * (0.7 + 0.3 * b.bulk)

    joints = {"neck": neck}

    # legs
    leg_mat = "bone" if bone else ("pants" if not armor else "armor")
    if look.outfit == "overalls":
        leg_mat = "cloth"
    elif look.outfit in ("dress", "skirt", "swimsuit"):
        leg_mat = skin
    boot = "bone" if bone else ("skin" if (bare and not look.beard) or look.outfit in ("gi", "swimsuit")
                                      else "boots")
    shin_mat = "pants" if look.outfit == "gi" else boot
    if "shorts" in look.extras and not bone:
        shin_mat = skin
    if "sandals" in look.extras:
        boot = "bone" if bone else skin
        shin_mat = boot if shin_mat == "boots" and "shorts" in look.extras else (
            "pants" if shin_mat == "boots" else shin_mat)
    for side, sign in (("r", -1), ("l", 1)):
        hip = hips + root @ vec(sign * half_sh * 0.50 * ("one_leg" not in look.extras), 0.0, 0)
        layer = f"leg_{side}"
        knee, foot, shin = _limb(
            s, hip, root, p[f"leg_{side}"], -p[f"knee_{side}"], sign * p["leg_out"],
            b.legs * 0.86, (leg_r * 1.1, leg_r, leg_r * 0.9), (leg_mat, shin_mat), layer)
        joints.update({f"hip_{side}": hip, f"knee_{side}": knee, f"ankle_{side}": foot})
        if side == "r" and "peg_leg" in look.extras:
            s.prims = [q for q in s.prims if q.layer != layer or q.material != shin_mat]
            s.tube(knee, foot - shin @ vec(0, leg_r * 0.8, 0), leg_r * 0.62, leg_r * 0.42, "wood", layer,
                   "peg")
            s.ellipsoid(knee, (leg_r * 1.15, leg_r * 0.6, leg_r * 1.15), "leather", layer, shin, "cup")
            continue
        if side == "l" and "one_leg" in look.extras:
            s.prims = [q for q in s.prims if q.layer != layer]
            continue
        toes = -0.9 if "back_feet" in look.extras else 0.6
        s.ellipsoid(foot + shin @ vec(0, -leg_r * 0.1, leg_r * toes),
                    (leg_r * 1.12, leg_r * 0.86, leg_r * 1.75), boot, layer, shin)
        if "fins" in look.extras:  # long and flat, wider at the end
            for t in np.linspace(0, 1, 4):
                s.ellipsoid(foot + shin @ vec(0, -leg_r * 0.55, leg_r * (1.7 + 2.2 * t)),
                            (leg_r * (0.9 + 0.7 * t), leg_r * 0.26, leg_r * 0.95), boot, layer, shin,
                            f"fin_{side}")
        if "sandals" in look.extras:
            sole = foot + shin @ vec(0, -leg_r * 0.72, leg_r * toes)
            s.ellipsoid(sole, (leg_r * 1.30, leg_r * 0.36, leg_r * 1.95), "boots", layer, shin, "sole")
            s.ellipsoid(foot + shin @ vec(0, leg_r * 0.22, leg_r * 1.15),
                        (leg_r * 1.20, leg_r * 0.62, leg_r * 0.42), "boots", layer, shin, "strap")
        if boot == "boots" and shin_mat == boot:
            s.ellipsoid(knee + (foot - knee) * 0.12, (leg_r * 1.22, leg_r * 0.42, leg_r * 1.22),
                        "metal" if armor else "leather", layer, shin, f"cuff_{side}")

    # torso
    body_mat = {"tunic": "cloth", "armor": "armor", "robe": "cloth", "bare": skin, "gi": "cloth",
                "shirt": "cloth", "dress": "cloth", "coat": "cloth", "overalls": "inner",
                "skirt": "cloth", "fishtail": skin, "swimsuit": "cloth",
                "tank_top": "cloth"}[look.outfit]
    wide = half_sh * 0.92
    deep = wide * 0.68
    if bone and not robe:
        s.tube(hips, neck, 0.026, 0.026, "bone", "body")
        for i, w in enumerate((0.72, 0.9, 0.8)):
            at = hips + (neck - hips) * (0.45 + 0.22 * i)
            s.ellipsoid(at, (wide * w, 0.017, deep * 0.8), "bone", "body", chest_frame, f"rib{i}")
        s.ellipsoid(hips, (wide * 0.72, 0.035, deep * 0.7), "bone", "body", root, "pelvis")
    else:
        for i, t in enumerate(np.linspace(0, 1, 6)):
            w = wide * (0.84 + 0.18 * t) if not robe else wide * (1.02 - 0.05 * t)
            frame = chest_frame if i > 2 else lean
            s.ellipsoid(hips + (neck - hips) * (0.06 + 0.76 * t), (w, torso_len * 0.27, deep),
                        body_mat, "body", frame, "torso", (1, 0.12, 1))
        if look.outfit in ("robe", "tunic", "gi"):
            depth = b.legs * {"robe": 0.86, "tunic": 0.36, "gi": 0.17}[look.outfit]
            flare = (1.42 if robe else 1.12) + 0.22 * p["gust"]
            depth *= 1 - 0.18 * p["gust"]
            sway = rot_x(-p["sway"] * 0.25)
            for t in np.linspace(0, 1, 8 if robe else 4):
                spread = 1 + (flare - 1) * t
                stride = abs(p["leg_r"] - p["leg_l"]) / 60 * t * (look.outfit != "gi")
                s.ellipsoid(hips + root @ sway @ vec(0, -depth * t, 0),
                            (wide * spread * 0.96, 0.045, deep * spread * (1 + stride * 0.6)),
                            "cloth", "body", root, "torso", (1, 0, 1))
        if look.outfit == "fishtail":
            s.prims = [prim for prim in s.prims if not prim.layer.startswith("leg_")]
            wave = rot_x(-p["sway"] * 0.35 - (p["leg_r"] - p["leg_l"]) * 0.10)
            for t in np.linspace(0, 1, 9):
                at = hips + root @ wave @ vec(0, -b.legs * 0.82 * t, -0.05 * np.sin(np.pi * t))
                s.ellipsoid(at, (wide * (1.0 - 0.52 * t), 0.045, deep * (1.05 - 0.45 * t)), "pants",
                            "body",
                            root, "fishtail", (1, 0, 1))
            end = hips + root @ wave @ vec(0, -b.legs * 0.86, 0)
            for sign in (-1, 1):
                s.tube(end, end + root @ wave @ vec(sign * 0.15, -0.035, 0.09), 0.045, 0.030, "pants",
                       "body", f"fin{sign}", flat=0.5, rot=root)
                s.ellipsoid(neck + chest_frame @ vec(sign * wide * 0.40, -torso_len * 0.42, deep * 0.55),
                            (wide * 0.42, 0.042, deep * 0.60), "cloth", "body", chest_frame,
                            f"top{sign}")
        if "one_leg" in look.extras:
            s.ellipsoid(hips - root @ vec(0, 0.012, 0), (wide * 0.92, 0.050, deep * 1.02), "pants",
                        "body", root, "shorts")
        if "top" in look.extras:
            for up in (0.50, 0.62, 0.74):
                s.ellipsoid(hips + (neck - hips) * up, (wide * 1.10, torso_len * 0.13, deep * 1.18),
                            "pants", "body", chest_frame, "top", (1, 0.12, 1))
        if look.outfit in ("tunic", "robe"):
            s.ellipsoid(hips + root @ sway @ vec(0, -depth, 0),
                        (wide * flare * 0.975, 0.022, deep * flare * (1 + stride * 0.6) * 1.02),
                        "trim", "body", root, "torso", (1, 0, 1))
        if look.outfit in ("tunic", "shirt", "robe") and not gear.cape:
            s.ellipsoid(neck - lean @ vec(0, torso_len * 0.05, 0),
                        (wide * 0.62, 0.026, deep * 0.8), "trim", "body", chest_frame, "collar")
        if b.bulk >= 1.4 and not b.belly and look.outfit in ("bare", "tank_top", "swimsuit"):
            for sign in (-1, 1):  # the chest of a strong body
                s.ellipsoid(neck + chest_frame @ vec(sign * wide * 0.42, -torso_len * 0.30, deep * 0.62),
                            (wide * 0.50, torso_len * 0.17, deep * 0.52), body_mat, "body", chest_frame,
                            f"chest{sign}")
            for i in range(2 if bare else 0):
                s.ellipsoid(hips + lean @ vec(0, torso_len * (0.30 + 0.17 * i), deep * 0.86),
                            (wide * 0.44, torso_len * 0.07, deep * 0.20), skin, "body", lean, f"abs{i}")
        if b.belly:
            add_belly(s, b.belly, hips + lean @ vec(0, torso_len * 0.28, 0), lean, wide, deep,
                      "cloth" if look.outfit == "overalls" else body_mat)
        if look.outfit in ("dress", "skirt", "coat", "overalls"):
            add_clothes(s, look.outfit, hips, neck, root, chest_frame, wide, deep, b.legs, p)
        if not armor and gear.weapon != "none" and look.outfit in ("tunic", "shirt"):
            for a in np.linspace(-1, 1, 13):  # the strap that holds the sheath
                at = hips + (neck - hips) * (0.50 + 0.34 * a)
                s.ellipsoid(at + chest_frame @ vec(-wide * 0.72 * a, 0, deep * (1 - 0.35 * a * a)),
                            (0.026, 0.026, 0.02), "leather", "body", chest_frame, "strap")
        if look.outfit in ("dress", "skirt", "overalls", "fishtail", "swimsuit"):
            pass
        elif not armor:
            belt = "cape" if look.outfit == "gi" else "leather"
            s.ellipsoid(hips + lean @ vec(0, torso_len * 0.13, 0),
                        (wide * 0.98, 0.026, deep * 1.08), belt, "body", lean, "belt")
            s.ellipsoid(hips + lean @ vec(0, torso_len * 0.13, deep * 1.05),
                        (0.028, 0.026, 0.016), belt if belt == "cape" else "gold", "body", lean,
                        "belt")
        else:
            s.ellipsoid(hips + lean @ vec(0, torso_len * 0.05, 0),
                        (wide * 0.99, 0.034, deep * 1.06), "leather", "body", lean, "belt")
            for i in range(2 if gear.headgear == "kabuto" else 0):  # plates over the thighs
                open_ = 1 + abs(p["leg_r"] - p["leg_l"]) / 60 * (0.25 + 0.25 * i)
                s.ellipsoid(hips - root @ vec(0, b.legs * (0.10 + 0.17 * i), 0),
                            (wide * (1.03 + 0.10 * i), b.legs * 0.12, deep * (1.10 + 0.12 * i) * open_),
                            "armor", "body", root, f"plates{i}", (1, 0.2, 1))

    # arms
    sleeve = {"tunic": "cloth", "armor": "armor", "robe": "cloth", "bare": skin, "gi": "cloth",
              "shirt": "cloth", "dress": "cloth", "coat": "cloth", "overalls": "inner",
              "skirt": "cloth", "fishtail": skin, "swimsuit": skin, "tank_top": skin}[look.outfit]
    fore = {"tunic": skin, "armor": "armor", "robe": "cloth", "bare": skin, "gi": skin,
            "shirt": skin, "dress": skin, "coat": "cloth", "overalls": "inner",
            "skirt": skin, "fishtail": skin, "swimsuit": skin, "tank_top": skin}[look.outfit]
    if p["stow"] > 0.5:
        pass
    elif gear.weapon in BOWS:
        aim = max(p["draw"], 0.0)
        p = {**p, "arm_l": max(p["arm_l"], 0) * (1 - aim) + 88 * aim,
             "elbow_l": p["elbow_l"] * (1 - aim),
             "arm_r": p["arm_r"] * (1 - aim) + 70 * aim,
             "elbow_r": p["elbow_r"] * (1 - aim) + 95 * aim,
             "twist": min(p["twist"], 0) * (1 - aim), "arm_r_out": 14 + 30 * aim}
    elif gear.weapon == "lute":
        strum = 0.4 * p["arm_r"]
        p = {**p, "arm_r": 14 + strum * 0.3, "elbow_r": 82 + strum * 0.4, "arm_r_out": 8,
             "arm_l": 34, "elbow_l": 70, "arm_l_out": 16}
    elif gear.weapon == "watering_can":
        p = {**p, "arm_r": 40 + 0.3 * p["arm_r"], "elbow_r": 30, "arm_l": 0.3 * p["arm_l"]}
    elif gear.weapon in GUNS:
        # A gun points along the forearm, so aiming means a straight arm at the target.
        aim = float(np.clip(p["draw"], 0, 1))
        p = {**p, "arm_r": p["arm_r"] * (1 - aim) + p["aim"] * aim,
             "elbow_r": p["elbow_r"] * (1 - aim), "arm_r_out": p["arm_r_out"] * (1 - aim)}
        if gear.weapon not in ONE_HANDED_GUNS:
            p = _low_ready(p, aim)
            p.update({"arm_l": p["arm_l"] * (1 - aim) + (p["aim"] - 14) * aim,
                      "elbow_l": p["elbow_l"] * (1 - aim) + 22 * aim,
                      "arm_l_out": p["arm_l_out"] * (1 - aim) - 34 * aim})
        elif gear.off_hand == "pistol":
            p.update({"arm_l": p["arm_l"] * (1 - aim) + p["aim"] * aim,
                      "elbow_l": p["elbow_l"] * (1 - aim), "arm_l_out": p["arm_l_out"] * (1 - aim)})
    upright = (gear.weapon == "halberd" or (gear.weapon == "spear" and spec.view.kind != "side")) and (
        abs(p["arm_r"]) < 55 and p["draw"] < 0.05)
    if upright and spec.view.kind != "side" and p["stow"] <= 0.5:
        # Seen sideways, a pole beside the hip is lost against the body: the hand goes in front of it.
        ahead = float(np.clip((55 - abs(p["arm_r"])) / 25, 0, 1))
        p = {**p, "arm_r": p["arm_r"] * (1 - 0.7 * ahead) + 62 * ahead,
             "elbow_r": p["elbow_r"] * (1 - ahead) + 26 * ahead,
             "arm_r_out": p["arm_r_out"] + 4 * ahead}
    if gear.off_hand in SHOWN and gear.weapon not in ("lute", *BOWS, *GUNS):
        up, bend, out = SHOWN[gear.off_hand]  # the arm that shows a thing hardly swings
        p = {**p, "arm_l": up + 0.12 * p["arm_l"], "elbow_l": bend, "arm_l_out": out}
    hands: dict[str, tuple[Vec, Vec]] = {}
    for side, sign in (("r", -1), ("l", 1)):
        sh = neck + chest_frame @ vec(sign * half_sh * 1.02, -torso_len * 0.20, 0)
        layer = f"arm_{side}"
        elbow, hand, frame = _limb(
            s, sh, chest_frame, p[f"arm_{side}"], p[f"elbow_{side}"],
            sign * p[f"arm_{side}_out"], b.arm_length,
            (arm_r * 1.12, arm_r * 0.95, arm_r * (1.25 if robe else 0.9)), (sleeve, fore), layer)
        if b.bulk >= 1.4 and not b.belly and sleeve == skin and not bone:  # shoulder and biceps
            for at, size, group in ((sh + (elbow - sh) * 0.12, (1.42, 1.30, 1.42), f"delt_{side}"),
                                    (sh + (elbow - sh) * 0.62, (1.26, 1.34, 1.34), layer),
                                    (elbow + (hand - elbow) * 0.30, (1.16, 1.22, 1.16), layer)):
                s.ellipsoid(at, (arm_r * size[0], arm_r * size[1], arm_r * size[2]), skin, layer,
                            group=group)
        joints.update({
            f"shoulder_{side}": sh, f"elbow_{side}": elbow, f"wrist_{side}": hand})
        gloves = "gloves" in look.materials
        if look.outfit in ("tunic", "shirt", "robe") and not gloves:
            cuff = hand - frame @ vec(0, -0.022, 0) if robe else elbow
            s.ellipsoid(cuff, (arm_r * (1.42 if robe else 1.2), 0.018, arm_r * (
                1.42 if robe else 1.2)), "trim", layer, frame, f"sleeve_{side}", (1, 0.3, 1))
        s.ellipsoid(hand, (arm_r * (1.7 if gloves else 1.22),) * 3,
                    "gloves" if gloves else skin if not armor else "leather", layer,
                    group=f"hand_{side}")
        if armor:
            s.ellipsoid(sh + chest_frame @ vec(sign * 0.012, 0.012, 0),
                        (arm_r * 1.75, arm_r * 1.45, arm_r * 1.6), "armor", layer, chest_frame,
                        f"pauldron_{side}")
        hands[side] = (hand, frame)

    hand_r, frame_r = hands["r"]
    hand_l, frame_l = hands["l"]
    held_from = len(s.prims)
    stowed = p["stow"] > 0.5 and gear.weapon not in ("none", "arm_cannon", "arm_blade")
    if stowed:
        back = neck + chest_frame @ vec(0.05, -torso_len * 0.30, -deep * 1.25)
        tilt = chest_frame @ rot_z(-38)
        add_weapon(s, gear.weapon, back + tilt @ vec(0, 0.16, 0), tilt)
    elif gear.weapon in BOWS:
        add_weapon(s, gear.weapon, hand_l, frame_l @ rot_x(-90), p["draw"], hand_r)
    elif gear.weapon in GUNS:
        add_weapon(s, gear.weapon, hand_r, frame_r, flash=p["flash"])
    elif gear.weapon == "lute":
        across = chest_frame @ rot_z(-68)
        add_weapon(s, "lute", neck + chest_frame @ vec(-0.05, -torso_len * 0.62, deep * 1.55), across)
    elif gear.weapon == "watering_can":
        add_weapon(s, gear.weapon, hand_r, chest_frame @ rot_x(max(p["lean"], 0) * 2.5), p["lean"] / 14)
    elif gear.weapon != "none":
        # The wrist tilts items outwards so that they stay readable from the front.
        grip = frame_r @ rot_z(-16) @ rot_x(-p["wrist"])
        if upright:
            grip = chest_frame @ rot_z(5) @ rot_x(184 if spec.view.kind == "side" else 199)  # at rest
        if gear.weapon in ("halberd", "axe", "hammer", "pickaxe", "scythe", "hoe", "racket"):
            grip = grip @ rot_y(55)  # turn wide heads so that no view sees them edge-on
        if gear.weapon == "arm_blade":
            grip = frame_r  # it goes on where the forearm ends
        low = 0.11 if upright and spec.view.kind != "side" else 0.0  # no taller than it was
        kind = "skull_staff" if gear.weapon == "staff" and "skull_staff" in look.extras else gear.weapon
        add_weapon(s, kind, hand_r - chest_frame @ vec(0, low, 0), grip, p["draw"])
    if "enchanted" in look.extras and gear.weapon != "none":
        enchant(s, p["sway"], look.materials.get("enchant") == "#ff8a2e")
    length = min(1.0, b.weapon_length * (1.25 if upright else 1))
    if length < 1 and not stowed and gear.weapon not in ("none", *BOWS, "watering_can",
                                                                 "lute"):
        # Shorter, but as thick as before.
        held = frame_r if gear.weapon in GUNS else grip
        along = held @ vec(0, 1, 0)
        for prim in s.prims[held_from:]:
            if prim.layer in ("weapon", "line", "flash"):
                prim.center = prim.center - along * float((prim.center - hand_r) @ along) * (
                    1 - length)
                if prim.layer != "flash" and abs(float(prim.rot[:, 1] @ along)) > 0.9:
                    prim.radii = prim.radii * vec(1, length, 1)
    if gear.off_hand in ("sword", "dagger"):  # the second blade stays parallel to the first
        level = p["arm_r"] + p["elbow_r"] + p["wrist"] - p["arm_l"] - p["elbow_l"]
        add_weapon(s, gear.off_hand, hand_l, frame_l @ rot_z(16) @ rot_x(-level), layer="off_hand")
    elif gear.off_hand == "pistol":
        add_weapon(s, "pistol", hand_l, frame_l, flash=p["flash"], layer="off_hand")
    elif gear.off_hand != "none":
        add_off_hand(s, gear.off_hand, hand_l, frame_l, chest_frame)

    if p["charge"] > 0.02:
        middle = hand_l if gear.weapon != "none" else (hand_r + hand_l) / 2
        reach = 0.045 + 0.06 * p["charge"]
        orb = middle + chest_frame @ vec(0, 0, reach * 0.9)
        if gear.weapon in ("staff", "scepter") and p["draw"] and not stowed:  # at the end of the staff
            orb = hand_r - grip @ vec(0, WEAPON_REACH.get(gear.weapon, 0.4) * b.weapon_length, 0)
        light = "enchant" if "enchanted" in look.extras and gear.weapon != "none" else "glow"
        s.ellipsoid(orb, (reach,) * 3, light, "energy")
        s.ellipsoid(orb, (reach * 1.25, reach * 0.3, reach * 1.25), light, "energy",
                    rot_x(p["charge"] * 300), "ring")

    # head
    head_frame = lean @ rot_x(p["head"]) @ rot_y(p["head_turn"] + p["twist"] * 0.25)
    head = neck + head_frame @ vec(0, head_r * 0.86, 0)
    s.tube(neck - lean @ vec(0, 0.03, 0), head, arm_r, arm_r, skin, "head", "neck")
    if "one_arm" in look.extras:  # the sleeve ends above the elbow
        end = joints["shoulder_l"] + (joints["elbow_l"] - joints["shoulder_l"]) * 0.75
        s.prims = [q for q in s.prims if q.layer not in ("arm_l", "off_hand")
                   or np.linalg.norm(q.center - joints["shoulder_l"]) < b.arm_length * 0.32]
        s.ellipsoid(end, (arm_r * 1.05,) * 3, "eye_white", "arm_l", group="bandage")
    _head(s, spec, head, head_frame, head_r, p, skin)
    if look.extras:
        add_extras(s, look.extras, lambda x, y, z: head + head_frame @ (vec(x, y, z) * head_r),
                   head_frame, head_r, p, neck, chest_frame, wide, deep, dish=look.face != "turtle")
        add_kit(s, [*look.extras], lambda x, y, z: head + head_frame @ (vec(x, y, z) * head_r),
                head_frame, head_r, p["sway"], neck, chest_frame, wide, deep)
    if look.wings != "none":
        add_wings(s, look.wings, neck, chest_frame, deep, p)
    joints["nose"] = head + head_frame @ vec(0, -0.1 * head_r, head_r)

    if gear.cape:
        _cape(s, neck, chest_frame, half_sh, deep, torso_len + b.legs * 0.72, p,
              "torn_cape" in look.extras)
    if gear.backpack:
        s.ellipsoid(hips + (neck - hips) * 0.55 + chest_frame @ vec(0, 0, -deep * 1.45),
                    (wide * 0.8, torso_len * 0.44, deep * 0.75), "leather", "backpack", chest_frame)
        s.tube(neck + chest_frame @ vec(-wide * 0.7, -0.01, -deep * 1.5),
               neck + chest_frame @ vec(wide * 0.7, -0.01, -deep * 1.5),
               0.03, 0.03, "cape", "backpack", "bedroll")
    if look.tail:
        base = hips + root @ vec(0, 0.02, -deep)
        for t in np.linspace(0, 1, 9):
            at = base + root @ vec(0.10 * t * np.sin(p["sway"] / 14 + 2 * t), -0.10 * t + 0.2 * t * t,
                                   -0.20 * t)
            r = 0.028 * (1 - 0.55 * t) if t < 1 else 0.036
            s.ellipsoid(at, (r, r, r), skin, "tail")

    anchors = {
        "hand_r": hand_r, "hand_l": hand_l, "head": head, "chest": (hips + neck) / 2,
        "feet": vec(0, 0, 0),
    }
    if gear.weapon not in ("none", *BOWS) and not stowed:
        held = frame_r if gear.weapon in GUNS else frame_r @ rot_z(-16) @ rot_x(-p["wrist"])
        far = WEAPON_REACH.get(gear.weapon, 0.4) * b.weapon_length
        anchors["weapon_tip"] = hand_r + held @ vec(0, -far, 0)
    posed = Posed(s, anchors, joints)
    body_layers = {"leg_r", "leg_l", "body"}
    if abs(p["fall"]) > 10:
        body_layers |= {"head", "arm_r", "arm_l"}
    _ground(posed, p["lift"], body_layers)
    posed.anchors["feet"] = vec(0, 0, 0)
    if "weapon_tip" in posed.anchors and not p["fall"]:
        # the blade of a scythe hangs below its tip
        _keep_above_floor(posed, 0.20 if gear.weapon == "scythe" else 0.05)
    if gear.off_hand in ("net", "riot_shield"):  # as tall as they are, they rest on the floor
        held_there = [prim for prim in posed.scene.prims if prim.layer == "off_hand"]
        sunk = Scene(held_there).min_y() if held_there else 0.0
        for prim in held_there:
            prim.center = prim.center - vec(0, min(sunk, 0.0), 0)
    if p["fall"]:  # keep the fallen or flipping body centred on the pivot
        shift = root @ vec(0, -0.24, 0) * abs(np.sin(np.radians(p["fall"])))
        posed.move(np.eye(3), vec(0, 0, shift[2]))
        posed.anchors["feet"] = vec(0, 0, 0)
        held_loose = gear.weapon not in ("none", "arm_cannon", "arm_blade") and not stowed
        if p["eyes"] < 0.1 and 70 < p["fall"] < 110 and held_loose:
            _drop_weapon(posed)
        for prim in posed.scene.prims:  # nothing may go below the floor
            low = Scene([prim]).min_y()
            if low < 0:
                prim.center = prim.center - vec(0, low, 0)
    return posed


def _drop_weapon(posed: Posed) -> None:
    """Whoever lies there lifeless no longer holds the weapon up: it lies along the body."""
    held = [prim for prim in posed.scene.prims if prim.layer == "weapon"]
    if not held:
        return
    centers = np.array([prim.center for prim in held])
    middle = centers.mean(axis=0)
    long = np.linalg.svd(centers - middle)[2][0]  # the way the weapon is longest
    if "weapon_tip" in posed.anchors:
        long = posed.anchors["weapon_tip"] - posed.anchors["hand_r"]
        long = long / np.linalg.norm(long)
        middle = posed.anchors["hand_r"]
    down = (posed.anchors["chest"] - posed.anchors["head"]) * vec(1, 0, 1)
    turn = _turn_onto(long, down / np.linalg.norm(down))
    for prim in held:
        prim.center = middle + turn @ (prim.center - middle)
        prim.rot = turn @ prim.rot
    fallen = vec(0, -Scene(held).min_y(), 0)
    for prim in held:
        prim.center = prim.center + fallen
    if "weapon_tip" in posed.anchors:
        posed.anchors["weapon_tip"] = middle + turn @ (posed.anchors["weapon_tip"] - middle) + fallen


def _turn_onto(a: Vec, b: Vec) -> Vec:
    """The shortest rotation that takes one unit vector to another."""
    axis, cos = np.cross(a, b), float(a @ b)
    if cos < -0.9999:  # half a turn about any axis across it
        side = np.cross(a, vec(0, 1, 0) if abs(a[1]) < 0.9 else vec(1, 0, 0))
        side = side / np.linalg.norm(side)
        half: Vec = 2 * np.outer(side, side) - np.eye(3)
        return half
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    turned: Vec = np.eye(3) + k + k @ k / (1 + cos)
    return turned


def _keep_above_floor(posed: Posed, low: float) -> None:
    """A long blade that would sink into the ground turns up at the hand and slides over it."""
    hand, tip = posed.anchors["hand_r"], posed.anchors["weapon_tip"]
    blade = tip - hand
    length = float(np.linalg.norm(blade))
    if tip[1] >= low or hand[1] <= low:
        return
    level = vec(float(blade[0]), 0, float(blade[2]))
    flat = float(np.linalg.norm(level))
    ahead = level / flat if flat > 1e-6 else vec(0, 0, 1)
    down = (hand[1] - low) / length
    wanted = ahead * float(np.sqrt(1 - down * down)) - vec(0, down, 0)
    side = np.cross(vec(0, 1, 0), ahead)  # turns the blade within its own upright plane
    old = np.column_stack([blade / length, side, np.cross(blade / length, side)])
    new = np.column_stack([wanted, side, np.cross(wanted, side)])
    turn = new @ old.T
    for prim in posed.scene.prims:
        if prim.layer == "weapon":
            prim.center = hand + turn @ (prim.center - hand)
            prim.rot = turn @ prim.rot
    posed.anchors["weapon_tip"] = hand + wanted * length


def _low_ready(p: Pose, aim: float) -> Pose:
    """Carry a rifle across the body with both hands while standing, walking and running."""
    calm = (1 - aim) * p["ready"]
    level = p["lean"] + 0.10 * p["arm_r"]  # a body that leans keeps the barrel level
    carry = {"arm_r": level - 32, "elbow_r": 108.0, "arm_r_out": 8.0,
             "arm_l": level + 3, "elbow_l": 72.0, "arm_l_out": -26.0}
    return {**p, **{joint: p[joint] + (angle - p[joint]) * calm for joint, angle in carry.items()}}


def _cape(
    s: Scene, neck: Vec, frame: Vec, half: float, deep: float, length: float, p: Pose,
    torn: bool = False,
) -> None:
    swing = np.radians(6 + max(p["sway"], -4) * 1.1 + 100 * p["gust"])
    top = neck + frame @ vec(0, -0.02, -deep * 0.95)
    for t in np.linspace(0, 1, 15):
        angle = swing * (0.35 + 0.65 * t)
        at = top + frame @ vec(0, -np.cos(angle) * length * t, -np.sin(angle) * length * t)
        if torn and t > 0.45:  # strips of different length, with gaps between them
            for i, end in enumerate((0.72, 1.0, 0.62, 0.90, 0.78)):
                if t <= end:
                    x = half * (0.95 + 0.42 * t) * (i - 2) * 0.42
                    thin = half * 0.25 * min(1.0, 0.35 + 3 * (end - t))
                    s.ellipsoid(at + frame @ vec(x, 0, 0), (thin, 0.045, 0.024), "cape", "cape",
                                frame @ rot_x(float(np.degrees(angle))), shade=(0.5, 0, 0.25))
            continue
        s.ellipsoid(at, (half * (0.95 + 0.42 * t), 0.045, 0.024), "cape", "cape",
                    frame @ rot_x(float(np.degrees(angle))),
                    shade=(0.5, 0, 0.25))
    s.ellipsoid(neck + frame @ vec(0, -0.015, 0), (half * 0.86, 0.036, deep * 1.12), "cape", "cape",
                frame, "collar")


def _profile(p: Pose) -> float:
    """Slide the eyes towards the ears in profile, as sprite artists do, so one stays visible."""
    side = abs(float(np.sin(np.radians(p["yaw"]))))
    return 20 * float(np.clip((side - 0.93) / 0.07, 0, 1))


def _visor_eye(c: Vec, f: Vec, r: float, side: float) -> Vec:
    a = np.radians(side)
    return c + f @ (vec(0.94 * np.sin(a), -0.14, 0.52 + 0.62 * np.cos(a)) * r)


def _face_point(center: Vec, frame: Vec, r: float, side: float, up: float) -> Vec:
    d = vec(np.sin(np.radians(side)) * np.cos(np.radians(up)), np.sin(np.radians(up)),
            np.cos(np.radians(side)) * np.cos(np.radians(up)))
    return center + frame @ (d * vec(r, r * 0.95, r * 0.94))


def _head(
    s: Scene, spec: CharacterSpec, c: Vec, f: Vec, r: float, p: Pose, skin: str
) -> None:
    look, gear = spec.appearance, spec.equipment
    if "headless" in look.extras:  # a cold flame burns where the head was
        for i in range(7):
            t = i / 6
            low = c + f @ vec(r * 0.22 * np.sin(p["sway"] / 4 + 3 * t), r * (-0.75 + 1.35 * t), 0)
            thick = r * (0.46 - 0.38 * t)
            s.ellipsoid(low, (thick, r * 0.26, thick), "glow", "head", f, "flame")
            s.ellipsoid(low + f @ vec(0, -0.1 * r, 0.6 * thick), (thick * 0.5,) * 3, "eye_white",
                        "head", f,
                        "flame")
        return
    skull = "armor" if look.face == "robot" else skin
    s.ellipsoid(c, (r, r * 0.95, r * 0.94), skull, "head", f, "skull")
    helmet = gear.headgear == "helmet"
    animal = look.face != "human"
    dark = max(parse_hex(look.materials.get("skin", "#ffffff"))) < 0x80 and not look.skeletal

    def at(x: float, y: float, z: float) -> Vec:
        return c + f @ (vec(x, y, z) * r)

    for sign in (-1, 1):
        eye = _face_point(c, f, r * 0.99, sign * (24 + _profile(p)), -9)
        if look.face in ("cyclops", "crocodile", "frog"):  # these have their own eyes
            break
        if p["eyes"] > 0.5 and dark:  # dark eyes need a white to show on dark skin
            s.ellipsoid(_face_point(c, f, r * 0.97, sign * (24 + _profile(p)), -8),
                        (r * 0.21, r * 0.25, r * 0.08), "eye_white", "face", f, "skull")
        if p["eyes"] > 0.5:
            size = (0.10, 0.10, 0.1) if look.skeletal else (0.15, 0.25, 0.09)
            s.ellipsoid(eye, (r * size[0], r * size[1], r * size[2]), "eye", "face", f, "skull")
        else:
            s.box(eye, (r * 0.15, r * 0.035, r * 0.08), "eye", "face", f, "skull")
        if animal:
            pass
        elif not look.skeletal and look.pointy_ears:
            s.tube(at(sign * 0.88, -0.02, 0), at(sign * 1.38, 0.34, -0.80), r * 0.24, r * 0.05,
                   skin, "head", f"ear{sign}")
        elif not look.skeletal and gear.headgear not in ("helmet", "hood", "space_helmet"):
            s.ellipsoid(at(sign * 0.98, -0.12, 0), (r * 0.13, r * 0.18, r * 0.12), skin, "head", f,
                        f"ear{sign}")
    if animal:
        add_face(s, look.face, at, f, r, p)
    elif look.skeletal:
        for sign in (-1, 1):
            s.ellipsoid(_face_point(c, f, r * 0.93, sign * 25, -8), (r * 0.27, r * 0.30, r * 0.16),
                        "outline", "head", f, "skull")
        s.ellipsoid(at(0, -0.44, 0.90), (r * 0.09, r * 0.13, r * 0.1), "outline", "head", f, "skull")
        s.box(at(0, -0.80, 0.34), (r * 0.52, r * 0.26, r * 0.48), "bone", "head", f, "jaw")
        for x in (-0.3, 0, 0.3):
            s.box(at(x, -0.74, 0.80), (r * 0.05, r * 0.15, r * 0.05), "outline", "head", f, "jaw")
    else:
        big = 1.9 if look.pointy_ears and look.hair == "none" else 1.0  # goblins and orcs
        s.ellipsoid(at(0, -0.30, 0.95), (r * 0.11 * big, r * 0.11 * big, r * 0.13 * big), skin,
                    "head", f, "skull")
        if big > 1:
            for sign in (-1, 1):
                s.tube(at(sign * 0.30, -0.66, 0.78), at(sign * 0.32, -0.44, 0.88), r * 0.09, r * 0.03,
                       "bone", "head", "tusk")
    if look.beard:
        for x, y, w in (
            (-0.42, -0.52, 0.34), (0, -0.66, 0.46), (0.42, -0.52, 0.34), (0, -0.98, 0.3),
        ):
            s.ellipsoid(at(x, y, 0.60), (r * w, r * 0.34, r * 0.36), "hair", "beard", f)

    covered = gear.headgear in ("helmet", "hood", "space_helmet")
    if look.hair == "mohawk" and not animal:
        add_hair(s, "mohawk", at, f, r, p, gear.headgear != "none")
    elif look.hair != "none" and not covered and not animal:
        add_hair(s, look.hair, at, f, r, p, gear.headgear not in ("none", "headband", "goggles",
                                                                  "nurse_cap", "antlers"))
        s.ellipsoid(at(0, 0.20, -0.16), (r * 1.09, r * 0.93, r * 1.0), "hair", "hair", f)
        for x in (-0.62, -0.2, 0.25, 0.66):
            s.ellipsoid(at(x, 0.50, 0.66 - 0.3 * abs(x)), (r * 0.32, r * 0.27, r * 0.24), "hair",
                        "hair", f @ rot_z(-24 * x))
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.93, 0.02, 0.18), (r * 0.17, r * 0.42, r * 0.26), "hair",
                        "hair", f)
    if look.hair == "spiky" and not covered and not animal and gear.headgear == "none":
        for x, y, z in ((-0.75, 0.9, 0), (-0.25, 1.32, 0.1), (0.35, 1.28, 0.05), (0.85, 0.8, 0),
                        (0, 1.0, -0.75), (-0.6, 0.55, -0.95), (0.6, 0.55, -0.95)):
            s.tube(at(x * 0.55, y * 0.5, z * 0.5), at(x * 1.12, y * 1.1, z * 1.1), r * 0.34,
                   r * 0.05, "hair", "hair", "hair")
    if look.hair == "long" and gear.headgear != "helmet" and not animal:
        drift, up = p["sway"] / 90, p["gust"]
        for t in np.linspace(0, 1, 7):
            s.ellipsoid(at(0, (1.75 * up - 1.15) * t, -0.62 - (drift + 0.95 * up) * t),
                        (r * (0.92 - (0.12 + 0.35 * up) * t), r * 0.3, r * (0.34 - 0.1 * up * t)),
                        "hair", "hair", f, shade=(1, 0, 1))
    if look.hair == "topknot" and gear.headgear in ("none", "headband") and not animal:
        s.tube(at(0, 0.95, -0.45), at(0, 1.42, -0.30), r * 0.24, r * 0.17, "hair", "hair", "topknot")
        s.ellipsoid(at(0, 1.10, -0.40), (r * 0.27, r * 0.09, r * 0.27), "cape", "hair", f, "tie")
    if look.hair == "ponytail" and not covered and gear.headgear != "kabuto" and not animal:
        drift, up = p["sway"] / 45, p["gust"]
        s.tube(at(0, 0.55, -0.95), at(0, 1.9 * up - 0.75, -1.35 - drift - 0.45 * up),
               r * 0.32, r * 0.12, "hair", "hair", "ponytail")

    head = gear.headgear
    if helmet and look.outfit != "armor":  # a soldier's or miner's helmet leaves the face open
        s.ellipsoid(at(0, 0.26, -0.08), (r * 1.15, r * 0.92, r * 1.14), "armor", "headgear", f,
                    "crown", (1, 0.8, 1))
        s.ellipsoid(at(0, 0.24, 0.14), (r * 1.20, r * 0.13, r * 1.22), "armor", "headgear", f, "brim")
        for sign in (-1, 1):
            s.tube(at(sign * 0.92, 0.1, 0.12), at(sign * 0.5, -0.82, 0.38), r * 0.08, r * 0.08,
                   "leather", "headgear", "strap")
        s.ellipsoid(at(0, 0.62, 1.0), (r * 0.17, r * 0.17, r * 0.1), "gold", "headgear", f, "badge")
    elif helmet:
        s.ellipsoid(at(0, 0.10, -0.05), (r * 1.13, r * 1.06, r * 1.08), "armor", "headgear", f)
        # The visor is an opening: a dark slot with the eyes in front of it.
        s.ellipsoid(at(0, -0.14, 0.52), (r * 0.94, r * 0.25, r * 0.62), "outline", "headgear", f,
                    "visor")
        for sign in (-1, 1):
            s.ellipsoid(_visor_eye(c, f, r, sign * (17 + _profile(p) * 1.3)),
                        (r * 0.11, r * 0.15, r * 0.09), "eye_white",
                        "headgear", f, "visor")
        s.box(at(0, -0.62, 0.98), (r * 0.07, r * 0.26, r * 0.13), "gold", "headgear", f, "trim")
        for a in np.linspace(-35, 118, 15):  # a crest from the brow down to the nape
            x, z = np.cos(np.radians(a)), -np.sin(np.radians(a))
            grow = 0.16 + 0.17 * np.sin(np.radians((a + 35) / 153 * 180))
            s.ellipsoid(at(0, 0.10 + 1.14 * x, -0.05 + 1.14 * z), (r * 0.15, r * grow, r * grow),
                        "cape", "headgear", f, "plume")
        s.ellipsoid(at(0, -0.62, 0.30), (r * 0.80, r * 0.44, r * 0.80), "armor", "headgear", f,
                    "guard")
    elif head == "wizard_hat":
        s.ellipsoid(at(0, 0.44, -0.02), (r * 1.52, r * 0.13, r * 1.42), "hat", "headgear", f)
        for t in np.linspace(0, 1, 13):
            w = 0.98 * (1 - t) ** 0.85 + 0.09
            s.ellipsoid(at(0.32 * t * t, 0.50 + 1.45 * t, -0.05 - 0.42 * t * t),
                        (r * w, r * 0.17, r * w), "hat", "headgear", f, "cone", (1, 0.15, 1))
        s.ellipsoid(at(0, 0.63, -0.03), (r * 1.0, r * 0.12, r * 0.99), "gold", "headgear", f, "band")
    elif head == "straw_hat":
        back = f @ rot_x(-16)  # worn a little back, so that the eyes show from above
        s.ellipsoid(at(0, 0.50, -0.12), (r * 1.50, r * 0.12, r * 1.36), "hat", "headgear", back)
        s.ellipsoid(at(0, 0.68, -0.12), (r * 0.95, r * 0.55, r * 0.93), "hat", "headgear", back, "crown")
        s.ellipsoid(at(0, 0.58, 0), (r * 0.99, r * 0.10, r * 0.97), "cape", "headgear", f, "band")
    elif head == "hood":
        s.ellipsoid(at(0, 0.14, -0.20), (r * 1.15, r * 1.06, r * 1.04), "hat", "headgear", f)
        s.tube(at(0, 0.7, -0.5), at(0, 0.45, -1.35), r * 0.5, r * 0.12, "hat", "headgear",
               "headgear")
        for angle in np.linspace(-150, 150, 17):
            x, y = np.sin(np.radians(angle)), np.cos(np.radians(angle))
            s.ellipsoid(at(0.86 * x, 0.10 + 0.88 * y, 0.52), (r * 0.21,) * 3, "hat", "headgear", f)
        s.ellipsoid(at(0, -0.86, 0), (r * 0.85, r * 0.24, r * 0.75), "hat", "headgear", f, "cowl")
    elif head == "crown":
        for i in range(15):
            turn = i * 24.0
            x, z = np.sin(np.radians(turn)), np.cos(np.radians(turn))
            tall = 0.28 if i % 3 == 0 else 0.14
            s.ellipsoid(at(0.80 * x, 0.80 + tall * 0.5, 0.78 * z), (r * 0.18, r * tall, r * 0.12),
                        "gold", "headgear", f @ rot_y(turn))
    elif head == "headband":
        s.ellipsoid(at(0, 0.34, 0), (r * 1.12, r * 0.13, r * 1.06), "cape", "headgear", f, "band")
        drift = p["sway"] / 60
        for sign in (-1, 1):
            s.tube(at(sign * 0.12, 0.30, -1.0),
                   at(sign * 0.35, 0.85 * p["gust"] - 0.25, -1.45 - drift), r * 0.13, r * 0.09,
                   "cape", "headgear", "tails")
    elif head == "cap":
        s.ellipsoid(at(0, 0.42, -0.04), (r * 1.08, r * 0.70, r * 1.04), "hat", "headgear", f, "crown")
        s.ellipsoid(at(0, 0.30, 0.95), (r * 0.70, r * 0.09, r * 0.62), "hat", "headgear", f, "brim")
    else:
        add_headgear(s, head, at, f, r, p)
    if head == "horns":
        for sign in (-1, 1):
            s.tube(at(sign * 0.55, 0.65, 0.2), at(sign * 1.0, 1.15, 0.2), r * 0.2, r * 0.14, "bone",
                   "headgear", f"horn{sign}")
            s.tube(at(sign * 1.0, 1.15, 0.2), at(sign * 0.92, 1.6, 0.3), r * 0.14, r * 0.04, "bone",
                   "headgear", f"horn{sign}")


def _slime(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    hop = abs(p["leg_r"] - p["leg_l"]) / 60
    sq = float(np.clip(p["squash"] - 0.32 * hop, -0.5, 1.4))
    dead = min(p["fall"] / 88, 1.0)
    h = 0.30 * (1 - 0.33 * sq) * (1 - 0.35 * dead)
    w = 0.38 * (1 + 0.24 * sq) * b_bulk(spec)
    reach = (p["lean"] / 100) if p["draw"] else 0
    c = vec(0, h * 0.8, reach)
    s.ellipsoid(c, (w, h, w * 0.92), "skin", "body")
    s.ellipsoid(c + vec(0, -h * 0.60, 0), (w * 1.06, h * 0.42, w * 0.98), "skin", "body")
    turn = rot_y(-p["yaw"])  # the shine belongs to the light, so it does not turn with the body
    for x, y, a in ((-0.46, 0.56, 0.13), (-0.62, 0.30, 0.06)):
        s.ellipsoid(c + turn @ vec(w * x, h * y, w * 0.62), (w * a, h * a * 1.1, 0.03), "eye_white",
                    "body", turn)
    s.ellipsoid(c + vec(0, -h * 0.05, 0), (w * 0.24,) * 3, "belly", "body")  # its core
    f = np.eye(3)
    _creature_eyes(s, c, f, (w * 0.99, h, w * 0.91), p, 0.060, 0.105, 24, 6)
    s.ellipsoid(c + vec(0, -h * 0.22, w * 0.93), (0.05, 0.016 + 0.03 * max(p["draw"], 0), 0.03),
                "eye", "face", group="body")
    if spec.equipment.headgear == "crown":
        add_crown(s, c + vec(0, h * 0.90, 0), f, 0.15)
    return _finish(Posed(s, {"head": c, "chest": c}), p["lift"] * 2.6 + hop * 0.05)


def b_bulk(spec: CharacterSpec) -> float:
    return 0.6 + 0.4 * spec.body.bulk


def _finish(posed: Posed, lift: float) -> Posed:
    _ground(posed, max(lift, 0))
    posed.anchors["feet"] = vec(0, 0, 0)
    return posed


def _creature_eyes(
    s: Scene, c: Vec, f: Vec, radii: tuple[float, float, float], p: Pose, w: float, h: float,
    side: float, up: float,
) -> None:
    for sign in (-1, 1):
        a, b = np.radians(sign * (side + _profile(p))), np.radians(up)
        d = vec(np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)) * np.array(radii)
        if p["eyes"] > 0.5:
            s.ellipsoid(c + f @ d, (w, h, 0.03), "eye", "face", f, "body")
        else:
            s.box(c + f @ d, (w * 1.2, 0.014, 0.03), "eye", "face", f, "body")


def _ghost(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    dead = min(p["fall"] / 88, 1.0)
    f = rot_x(p["lean"])
    base = vec(0, 0.16 + p["bob"] * 2.5 - 0.10 * dead, 0)
    top = base + f @ vec(0, 0.52 * (1 - 0.6 * dead), 0)
    s.ellipsoid(top, (0.28, 0.27, 0.26), "skin", "body", f)
    drift = p["sway"] / 100
    for t in np.linspace(0, 1, 10):
        at = top + (base - top) * t + vec(0, 0, -drift * t * t)
        s.ellipsoid(at, (0.28 + 0.03 * t, 0.09, 0.25), "skin", "body", f, shade=(1, 0, 1))
    for i in range(7):
        a = 2 * np.pi * i / 7
        wave = 0.03 * np.sin(p["sway"] / 5 + i * 2.2)
        s.tube(base + vec(0.21 * np.sin(a), 0, 0.17 * np.cos(a) - drift),
               base + vec(0.23 * np.sin(a), -0.13 + wave, 0.19 * np.cos(a) - drift * 1.5), 0.085,
               0.03, "skin", "body", "body")
    for sign in (-1, 1):
        start = top + f @ vec(sign * 0.25, -0.14, 0.06)
        end = start + f @ vec(sign * 0.10, -0.05 + 0.10 * p["draw"], 0.13 + 0.12 * p["draw"])
        s.tube(start, end, 0.07, 0.05, "skin", f"arm_{'l' if sign > 0 else 'r'}")
    _creature_eyes(s, top, f, (0.275, 0.265, 0.255), p, 0.045, 0.075, 24, 2)
    s.ellipsoid(top + f @ vec(0, -0.11, 0.235), (0.035, 0.03 + 0.03 * p["draw"], 0.03), "eye", "face",
                f, "body")
    return _finish(Posed(s, {"head": top, "chest": (top + base) / 2}),
                   (0.10 + p["bob"] * 2.5) * (1 - dead))


def _bat(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    dead = min(p["fall"] / 88, 1.0)
    f = rot_x(p["lean"])
    c = vec(0, 0.2, 0)
    s.ellipsoid(c, (0.17, 0.17, 0.16), "skin", "body", f)
    for sign in (-1, 1):
        s.tube(c + f @ vec(sign * 0.09, 0.11, 0), c + f @ vec(sign * 0.14, 0.28, 0), 0.055, 0.012,
               "skin", "body", f"ear{sign}")
        wing = f @ rot_z(sign * p["wing"])
        tip = rot_z(sign * p["wing"] * 0.7)
        root = c + f @ vec(sign * 0.13, 0.03, -0.03)
        elbow = root + wing @ vec(sign * 0.18, 0.05, 0)
        end = elbow + wing @ tip @ vec(sign * 0.22, -0.02, 0)
        layer = f"wing_{'l' if sign > 0 else 'r'}"
        s.tube(root, elbow, 0.028, 0.022, "skin", layer)
        s.tube(elbow, end, 0.022, 0.012, "skin", layer)
        for t in np.linspace(0.05, 1, 9):
            on = root + (elbow - root) * min(t * 2, 1) + (end - elbow) * max(t * 2 - 1, 0)
            drop = 0.15 * (1 - 0.55 * t) * (0.78 + 0.22 * abs(np.cos(t * 3 * np.pi)))
            s.ellipsoid(on + wing @ vec(0, -drop * 0.8, -0.01), (0.032, drop, 0.012), "wing", layer,
                        wing, layer + "_skin")
        s.tube(c + f @ vec(sign * 0.045, -0.04, 0.15), c + f @ vec(sign * 0.045, -0.095, 0.16),
               0.016, 0.006, "eye_white", "face", "fang")
        s.tube(c + f @ vec(sign * 0.06, -0.14, 0), c + f @ vec(sign * 0.06, -0.21, 0.02), 0.02, 0.014,
               "boots", "body", "foot")
    _creature_eyes(s, c, f, (0.168, 0.168, 0.158), p, 0.036, 0.042, 24, 10)
    return _finish(Posed(s, {"head": c, "chest": c}),
                   (0.34 + p["bob"] * 2 - p["wing"] / 1400) * (1 - dead))


def _quadruped(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    dead = min(p["fall"] / 88, 1.0)
    f = rot_z(-82 * dead) @ rot_x(p["lean"] * 0.35)
    hip, chest = vec(0, 0.36 + p["bob"], -0.21), vec(0, 0.38 + p["bob"], 0.17)
    lunge = 0.10 * p["draw"]
    s.tube(f @ hip, f @ chest, 0.115 * bulk, 0.145 * bulk, "skin", "body", "body")
    s.ellipsoid(f @ (chest + vec(0, 0.03, 0.02)), (0.15 * bulk, 0.16, 0.14), "skin", "body", f, "ruff")
    neck = chest + vec(0, 0.14, 0.12 + lunge)
    head = chest + vec(0, 0.23 - p["lean"] / 500, 0.20 + lunge)
    s.tube(f @ chest, f @ neck, 0.10, 0.09, "skin", "body", "body")
    hf = f @ rot_x(p["head"])
    s.ellipsoid(f @ head, (0.135, 0.125, 0.13), "skin", "head", hf)
    s.tube(f @ head + hf @ vec(0, -0.04, 0.08), f @ head + hf @ vec(0, -0.055, 0.20), 0.07, 0.052,
           "belly", "head", "muzzle")
    s.ellipsoid(f @ head + hf @ vec(0, -0.03, 0.25), (0.026, 0.02, 0.02), "eye", "face")
    for sign in (-1, 1):
        s.tube(f @ head + hf @ vec(sign * 0.075, 0.08, -0.02),
               f @ head + hf @ vec(sign * 0.11, 0.23, -0.02), 0.05, 0.012, "skin", "head",
               f"ear{sign}")
    _creature_eyes(s, f @ head, hf, (0.133, 0.123, 0.128), p, 0.022, 0.034, 32, 12)
    for index, (name, at, sign, phase) in enumerate((
        ("fr", chest, -1, "leg_r"), ("fl", chest, 1, "leg_l"),
        ("br", hip, -1, "leg_l"), ("bl", hip, 1, "leg_r"),
    )):
        knee = p["knee_" + phase[-1]] * 0.8
        swing = p[phase] * 0.85
        top = f @ (at + vec(sign * 0.08 * bulk, -0.05, 0))
        _, foot, shin = _limb(s, top, f, swing, -knee, 0, 0.27, (0.062, 0.046, 0.038),
                              ("skin", "skin"), f"leg_{name}")
        s.ellipsoid(foot + shin @ vec(0, 0, 0.02), (0.042, 0.032, 0.055), "belly", f"leg_{name}",
                    shin, f"paw{index}")
    wag = p["sway"] / 90
    s.tube(f @ (hip + vec(0, 0.05, -0.09)), f @ (hip + vec(wag * 0.2, 0.17, -0.27 - wag * 0.1)),
           0.05, 0.075, "skin", "tail", "tail")
    s.tube(f @ (hip + vec(wag * 0.2, 0.17, -0.27 - wag * 0.1)),
           f @ (hip + vec(wag * 0.3, 0.27, -0.36 - wag * 0.1)), 0.075, 0.02, "belly", "tail", "tail")
    return _finish(Posed(s, {"head": f @ head, "chest": f @ chest}), p["lift"])


