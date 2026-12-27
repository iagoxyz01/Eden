"""A person on the back of an animal, both moved by one pose."""

from __future__ import annotations

import numpy as np

from spriteforge.animation.rig import Pose, Posed, _humanoid
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, rot_z, vec

# The animal's own colours, so that they do not mix with those of the rider.
MOUNT_MATERIALS = {"skin": "mount", "hair": "mane", "belly": "mount_belly", "boots": "hoof"}
WHEELS = {  # radius of the wheels, where they stand, height of the seat
    "bicycle": (0.150, (0.255, -0.255), 0.375), "motorcycle": (0.125, (0.270, -0.250), 0.330),
    "wheelchair": (0.175, (-0.03,), 0.245),
}
SEAT = {"horse": 0.50, "wolf": 0.37, "centaur": 0.40}


def _wheel(s: Scene, x: float, y: float, z: float, r: float, thick: float, spin: float) -> None:
    group = f"wheel{x:.2f}{z:.2f}"
    for a in np.linspace(0, 2 * np.pi, 26, endpoint=False):
        s.ellipsoid(vec(x, y + r * np.cos(a), z + r * np.sin(a)), (thick, thick * 1.1, thick * 1.1),
                    "tyre",
                    "mount_wheels", group=group)
    for i in range(3):  # spokes, which show that it turns
        turn = spin + np.pi * i / 3
        way = vec(0, np.cos(turn), np.sin(turn)) * r * 0.9
        s.tube(vec(x, y, z) - way, vec(x, y, z) + way, 0.007, 0.007, "metal", "mount_wheels",
               group + "s")
    s.ellipsoid(vec(x, y, z), (thick * 1.2, 0.026, 0.026), "metal", "mount_wheels", group=group + "h")


def _roll(plain: CharacterSpec, p: Pose, dead: float, kind: str) -> Posed:
    """On a bicycle, a motorcycle or in a wheelchair. The legs pedal with the steps of the walk."""
    r, places, seat = WHEELS[kind]
    on = 1 - dead
    chair, bike = kind == "wheelchair", kind == "bicycle"
    step = (p["leg_r"] - p["leg_l"]) / 60
    bend = {"bicycle": (48, 62), "motorcycle": (58, 78), "wheelchair": (74, 76)}[kind]
    pedal = 24 * step if bike else 0.0
    push = 16 * step if chair else 0.0
    # Hands on the bars or on the rims, but whoever strikes or aims lets go with the right one.
    free = min(1.0, max(p["draw"], 0) * 1.5)
    reach = (34 + push, 26) if chair else (62, 14)
    steer = free if plain.equipment.weapon != "none" else 0.0
    rider = _humanoid(plain, {
        **p, "leg_r": p["leg_r"] * dead + (bend[0] + pedal) * on,
        "leg_l": p["leg_l"] * dead + (bend[0] - pedal) * on,
        "knee_r": p["knee_r"] * dead + (bend[1] + pedal * 0.6) * on,
        "knee_l": p["knee_l"] * dead + (bend[1] - pedal * 0.6) * on,
        "leg_out": p["leg_out"] * dead + (4 if bike else 10) * on, "bob": 0.0, "lift": 0.0,
        "squash": 0.0,
        "lean": p["lean"] * (dead + 0.5 * on) + (0 if chair else 12) * on,
        "arm_r": p["arm_r"] * (dead + steer * on) + reach[0] * on * (1 - steer),
        "elbow_r": p["elbow_r"] * (dead + steer * on) + reach[1] * on * (1 - steer),
        "arm_l": p["arm_l"] * dead + reach[0] * on, "elbow_l": p["elbow_l"] * dead + reach[1] * on})
    size = 0.84
    for prim in rider.scene.prims:
        prim.center, prim.radii = prim.center * size, prim.radii * size
    rider.anchors = {k: v * size for k, v in rider.anchors.items()}
    rider.joints = {k: v * size for k, v in rider.joints.items()}
    hips = float((rider.joints["hip_r"] + rider.joints["hip_l"])[1]) / 2
    up = seat + 0.05 + max(p["lift"], 0) + 0.008 * np.sin(p["sway"] / 4)
    rider.move(rot_z(0), vec(-0.30 * dead, (up - hips) * on,
                             (-0.02 if chair else -0.09) * on + 0.1 * dead))
    s = Scene()
    spin = step * 1.4
    for z in places:
        for x in ((-0.165, 0.165) if chair else (0.0,)):
            _wheel(s, x, r + 0.02, z, r, 0.020 if bike or chair else 0.040, spin)
    if chair:
        for x in (-0.11, 0.11):
            s.ellipsoid(vec(x, 0.045, 0.20), (0.020, 0.045, 0.045), "tyre", "mount_wheels",
                        group=f"c{x}")
            s.tube(vec(x, 0.09, 0.20), vec(x, seat, 0.12), 0.014, 0.014, "metal", "mount_frame", f"f{x}")
            s.tube(vec(x, seat, -0.14), vec(x, seat + 0.30, -0.17), 0.015, 0.015, "metal", "mount_frame",
                   f"b{x}")
            s.tube(vec(x, seat + 0.30, -0.17), vec(x, seat + 0.30, -0.24), 0.018, 0.018, "tyre",
                   "mount_frame", f"g{x}")
        s.box(vec(0, seat - 0.02, 0.0), (0.125, 0.020, 0.135), "frame", "mount_frame", group="seat")
        s.box(vec(0, seat + 0.14, -0.155), (0.120, 0.120, 0.016), "frame", "mount_frame", group="back")
        s.box(vec(0, 0.050, 0.265), (0.090, 0.012, 0.050), "metal", "mount_frame", group="rest")
    else:
        front, rear = vec(0, r + 0.02, places[0]), vec(0, r + 0.02, places[1])
        saddle, crank = vec(0, seat, -0.11), vec(0, 0.13, -0.02)
        head = vec(0, seat + 0.045, 0.185)
        bar = head + vec(0, 0.080, -0.015)
        tube = 0.018 if bike else 0.032
        for a, b in ((saddle, crank), (crank, head), (saddle - vec(0, 0.05, 0), head), (rear, crank),
                     (rear, saddle - vec(0, 0.05, 0))):
            s.tube(a, b, tube, tube, "frame", "mount_frame", "frame")
        s.tube(front, bar, 0.018, 0.016, "metal", "mount_frame", "fork")
        s.tube(bar - vec(0.125, 0, 0), bar + vec(0.125, 0, 0), 0.016, 0.016, "tyre", "mount_frame",
               "bar")
        s.ellipsoid(saddle + vec(0, 0.012, -0.01), (0.050, 0.022, 0.085 if bike else 0.13), "tyre",
                    "mount_frame", group="saddle")
        if not bike:
            s.ellipsoid(vec(0, seat - 0.015, 0.075), (0.066, 0.056, 0.115), "frame", "mount_frame",
                        group="tank")
            s.box(vec(0, 0.165, 0.0), (0.060, 0.066, 0.085), "gunmetal", "mount_frame", group="engine")
            s.tube(vec(0.07, 0.11, 0.0), vec(0.075, 0.13, -0.33), 0.022, 0.028, "metal", "mount_frame",
                   "pipe")
            s.ellipsoid(head + vec(0, 0.030, 0.060), (0.046, 0.046, 0.036), "flame_core", "mount_frame",
                        group="light")
        else:
            for sign in (-1, 1):
                turn = spin * 2 + (np.pi if sign > 0 else 0)
                foot = crank + vec(sign * 0.050, 0.055 * np.cos(turn), 0.055 * np.sin(turn))
                s.tube(crank, foot, 0.010, 0.010, "metal", "mount_frame", f"crank{sign}")
    for prim in s.prims:
        if dead:  # it tips over beside its rider
            prim.center = rot_z(80 * dead) @ prim.center * vec(1, 1, 1) + vec(0.05 * dead, 0.03 * dead,
                                                                              0)
            prim.rot = rot_z(80 * dead) @ prim.rot
    rider.scene.prims.extend(s.prims)
    rider.anchors["feet"] = vec(0, 0, 0)
    return rider


def _skate(plain: CharacterSpec, p: Pose, dead: float) -> Posed:
    """Sideways on a board: the front leg stays on it while the other one pushes."""
    on = 1 - dead
    step = (p["leg_r"] - p["leg_l"]) / 60
    push = max(-step, 0.0)
    rider = _humanoid(plain, {
        **p, "leg_l": p["leg_l"] * dead + (22 + 6 * push) * on,
        "knee_l": p["knee_l"] * dead + (34 + 12 * push) * on,
        "leg_r": p["leg_r"] * dead + (-10 - 26 * push) * on,
        "knee_r": p["knee_r"] * dead + (30 - 14 * push) * on, "bob": 0.0,
        "lean": p["lean"] + 5 * on, "arm_r_out": p["arm_r_out"] + 26 * on,
        "arm_l_out": p["arm_l_out"] + 26 * on})
    rider.move(rot_z(0), vec(0, 0.095 * on, 0))
    s, up = Scene(), max(p["lift"], 0)
    side, tilt = vec(0.30 * dead, 0, 0), rot_z(70 * dead)
    for t in np.linspace(-1, 1, 19):
        curl = 0.055 * max(0.0, abs(t) - 0.70) / 0.30
        wide = 0.085 * (1 - abs(t) ** 6) ** 0.5 + 0.008
        at = tilt @ vec(0, 0.085 + curl, 0.30 * t) + side + vec(0, up, 0)
        s.box(at, (wide, 0.016, 0.024), "frame", "mount_board", tilt, "deck")
    for z in (-0.17, 0.17):
        for x in (-0.062, 0.062):
            at = tilt @ vec(x, 0.036, z) + side + vec(0, up, 0)
            s.ellipsoid(at, (0.022, 0.036, 0.036), "eye_white", "mount_board", tilt, f"w{x}{z}")
    rider.scene.prims.extend(s.prims)
    rider.anchors["feet"] = vec(0, 0, 0)
    return rider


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
    if kind == "skateboard":
        return _skate(plain, p, dead)
    if kind in WHEELS:
        return _roll(plain, p, dead, kind)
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
