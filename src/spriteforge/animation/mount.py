"""A person on the back of an animal, both moved by one pose."""

from __future__ import annotations

import numpy as np

from spriteforge.animation.rig import Pose, Posed, _humanoid
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import rot_z, vec

# The animal's own colours, so that they do not mix with those of the rider.
MOUNT_MATERIALS = {"skin": "mount", "hair": "mane", "belly": "mount_belly", "boots": "hoof"}
SEAT = {"horse": 0.50, "wolf": 0.37, "centaur": 0.40}


def _fly(plain: CharacterSpec, p: Pose, dead: float) -> Posed:
    """Astride a broom that hovers and trails its brush behind."""
    air = 1 - dead
    rider = _humanoid(plain, {
        **p, "leg_r": p["leg_r"] * dead + 38 * air, "leg_l": p["leg_l"] * dead + 30 * air,
        "knee_r": p["knee_r"] * dead + 88 * air, "knee_l": p["knee_l"] * dead + 74 * air,
        "leg_out": p["leg_out"] * dead + 10 * air, "bob": 0.0, "lift": 0.0, "squash": 0.0,
        "arm_l": p["arm_l"] * dead + 42 * air, "elbow_l": p["elbow_l"] * dead + 18 * air,
        "arm_l_out": p["arm_l_out"] * dead - 12 * air})
    for prim in rider.scene.prims:
        prim.center, prim.radii = prim.center * 0.84, prim.radii * 0.84
    rider.anchors = {k: v * 0.84 for k, v in rider.anchors.items()}
    rider.joints = {k: v * 0.84 for k, v in rider.joints.items()}
    pace = abs(p["leg_r"] - p["leg_l"]) / 60
    up = 0.36 + 0.022 * np.sin(p["sway"] / 5) + 0.03 * pace + max(p["lift"], 0) + p["bob"]
    hips = float((rider.joints["hip_r"] + rider.joints["hip_l"])[1]) / 2
    rider.move(rot_z(0), vec(-0.24 * dead, (up - hips) * air, -0.04 * air + 0.06 * dead))
    s, low = rider.scene, (up - 0.055) * air + 0.05 * dead
    tilt = 0.05 * air
    front, back = vec(0, low + tilt, 0.40), vec(0, low - tilt * 0.5, -0.24)
    s.tube(back, front, 0.024, 0.020, "wood", "mount_broom", "stick")
    s.tube(back, back + vec(0, -0.02, -0.22), 0.040, 0.092, "straw", "mount_broom", "brush")
    s.tube(back + vec(0, 0, -0.01), back + vec(0, 0, -0.05), 0.052, 0.054, "cape", "mount_broom", "band")
    rider.anchors["feet"] = vec(0, 0, 0)
    return rider


def ride(spec: CharacterSpec, p: Pose) -> Posed:
    from spriteforge.animation.creatures import CREATURES  # builds on the rig, as this module does
    from spriteforge.animation.rig import _quadruped

    kind = spec.equipment.mount
    dead = min(abs(p["fall"]) / 88, 1.0)
    plain = spec.model_copy(update={
        "body": spec.body.model_copy(update={"bulk": 1.0, "belly": 0.0}),
        "equipment": spec.equipment.model_copy(update={"mount": "none"})})
    # A blow is the rider's: the animal only braces for it.
    under = {**p, "draw": 0.0, "lean": p["lean"] * 0.25, "twist": 0.0, "lift": max(p["lift"], 0)}
    animal = (_quadruped if kind == "wolf" else CREATURES["horse"])(plain, under)
    if kind == "broom":
        return _fly(plain, p, dead)
    centaur = kind == "centaur"
    if centaur:
        animal.scene.prims = [prim for prim in animal.scene.prims if prim.layer not in ("head", "mane",
                                                                                        "face")]
    for prim in animal.scene.prims:
        prim.material = MOUNT_MATERIALS.get(prim.material, prim.material)
        if kind == "wolf":
            prim.center, prim.radii = prim.center * 0.84, prim.radii * 0.84
        prim.layer = f"mount_{prim.layer}"
        prim.group = f"mount_{prim.group}"
    pace = abs(p["leg_r"] - p["leg_l"]) / 60
    sit = 1 - dead
    rider = _humanoid(plain, {
        **p, "leg_r": p["leg_r"] * dead + 52 * sit, "leg_l": p["leg_l"] * dead + 52 * sit,
        "knee_r": p["knee_r"] * dead + 62 * sit, "knee_l": p["knee_l"] * dead + 62 * sit,
        "leg_out": p["leg_out"] * dead + 34 * sit, "bob": 0.0, "lift": 0.0, "squash": 0.0})
    if centaur:
        rider.scene.prims = [prim for prim in rider.scene.prims if not prim.layer.startswith("leg_")]
    for prim in rider.scene.prims:
        prim.center, prim.radii = prim.center * 0.80, prim.radii * 0.80
    rider.anchors = {k: v * 0.80 for k, v in rider.anchors.items()}
    rider.joints = {k: v * 0.80 for k, v in rider.joints.items()}
    up = SEAT[kind] + 0.02 * np.sin(np.pi * pace) + max(p["lift"], 0) + p["bob"]
    # Seated, the hips are at the seat; fallen, the rider lies beside the animal.
    hips = float((rider.joints["hip_r"] + rider.joints["hip_l"])[1]) / 2
    rider.move(rot_z(0), vec(-0.30 * dead, (up - hips) * sit,
                             (0.20 if centaur else -0.05) * sit + 0.10 * dead))
    rider.scene.prims.extend(animal.scene.prims)
    rider.anchors["feet"] = vec(0, 0, 0)
    return rider
