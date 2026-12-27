"""Work vehicles, large and small rides and wrecks for the road.

Each builder points towards +z. ``TRAFFIC`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random
from itertools import pairwise

import numpy as np

from spriteforge.render.goods import loop
from spriteforge.render.landmarks import Builder, Colours
from spriteforge.render.machinery import cab, tracks
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec
from spriteforge.render.vehicles import COMMON, bodywork, cabin, lights, road_wheel

SIDES = (-1, 1)


def box(
    s: Scene,
    x: float,
    y: float,
    z: float,
    half: tuple[float, float, float],
    mat: str,
    group: str,
    rot: Vec | None = None,
) -> None:
    s.box(vec(x, y, z), half, mat, "body", rot, group)


def four(s: Scene, x: float, r: float, front: float, back: float, wide: float = 0.45) -> None:
    for sign in SIDES:
        for z in (front, back):
            road_wheel(s, sign * x, r, z, r, wide)


def lorry(s: Scene, rear: tuple[float, ...] = (-0.34, -0.17)) -> None:
    """The chassis and the cabin of a truck; the load goes behind z = 0.17."""
    for sign in SIDES:
        for z in (*rear, 0.31):
            road_wheel(s, sign * 0.19, 0.09, z, 0.09)
    box(s, 0, 0.125, -0.02, (0.155, 0.030, 0.44), "gunmetal", "frame")
    box(s, 0, 0.215, 0.31, (0.195, 0.100, 0.115), "main", "cab")
    box(s, 0, 0.345, 0.295, (0.182, 0.050, 0.090), "glass", "glass")
    box(s, 0, 0.405, 0.285, (0.180, 0.016, 0.082), "main", "roof")
    box(s, 0, 0.200, 0.430, (0.115, 0.040, 0.010), "gunmetal", "grille")
    box(s, 0, 0.110, 0.430, (0.200, 0.026, 0.020), "metal", "bumper")
    lights(s, 0.155, 0.165, 0.428, -0.462)


# --- lorries ----------------------------------------------------------------------------------------
def garbage_truck(s: Scene, r: random.Random) -> Colours:
    lorry(s)
    for t in np.linspace(-1, 1, 11):  # a rounded container
        w = 0.205 * (1 - abs(t) ** 4) ** 0.25 if abs(t) < 1 else 0.10
        box(s, 0, 0.345 + 0.165 * t, -0.10, (max(w, 0.13), 0.020, 0.255), "load", "tank")
    for z in (-0.30, -0.17, -0.04, 0.09):
        box(s, 0, 0.345, z, (0.212, 0.135, 0.010), "rib", f"rib{z}")
    box(s, 0, 0.300, -0.405, (0.190, 0.120, 0.055), "rib", "press", rot_x(-14))
    box(s, 0, 0.235, -0.462, (0.150, 0.045, 0.014), "outline", "mouth")
    for x, y, mat in ((-0.08, 0.27, "bag"), (0.05, 0.28, "bag"), (0.0, 0.25, "eye_white")):
        s.ellipsoid(vec(x, y, -0.470), (0.052, 0.046, 0.036), mat, "load", group=f"bag{x}")
    s.ellipsoid(vec(0, 0.432, 0.29), (0.034, 0.024, 0.034), "beacon", "lights", group="beacon")
    return {
        **COMMON,
        "main": "#e8e6ea",
        "load": "#3f9a4e",
        "rib": "#2f7a3e",
        "bag": "#3a3848",
        "beacon": "#ffa62e",
    }


def mixer_truck(s: Scene, r: random.Random) -> Colours:
    lorry(s)
    tilt = rot_x(-14)
    middle = vec(0, 0.365, -0.11)
    for t in np.linspace(-1, 1, 21):
        w = 0.185 * (1 - 0.46 * max(t * -1, 0) ** 1.6 - 0.34 * max(t, 0) ** 2)
        at = middle - tilt @ vec(0, 0, 0.29 * -t)
        s.ellipsoid(at, (w, w, 0.024), "eye_white", "load", tilt, "drum")
    for i in range(150):  # two bands wind around it
        at_z = -0.92 + 1.84 * i / 149
        wide = 0.185 * (1 - 0.46 * max(-at_z, 0) ** 1.6 - 0.34 * max(at_z, 0) ** 2)
        turn = 7.5 * at_z + np.pi * (i % 2)
        spot = middle + tilt @ vec(0.985 * wide * np.sin(turn), 0.985 * wide * np.cos(turn), 0.29 * at_z)
        s.ellipsoid(spot, (0.022, 0.022, 0.024), "band", "load", tilt, "band")
    for sign in SIDES:
        s.tube(
            vec(sign * 0.13, 0.14, -0.38),
            vec(sign * 0.05, 0.44, -0.42),
            0.018,
            0.018,
            "gunmetal",
            "body",
            f"leg{sign}",
        )
    s.tube(vec(0, 0.42, -0.42), vec(0, 0.22, -0.50), 0.045, 0.030, "metal", "body", "chute")
    return {**COMMON, "main": "#e0a02e", "band": "#d8483a"}


def dump_truck(s: Scene, r: random.Random) -> Colours:
    lorry(s)
    box(s, 0, 0.215, -0.13, (0.195, 0.018, 0.290), "main", "bed")
    for sign in SIDES:
        box(
            s, sign * 0.205, 0.305, -0.13, (0.016, 0.090, 0.300), "main", f"side{sign}", rot_z(-6 * sign)
        )
        for z in (-0.33, -0.13, 0.07):
            box(s, sign * 0.224, 0.300, z, (0.010, 0.090, 0.016), "metal", f"post{sign}{z}")
    box(s, 0, 0.330, 0.165, (0.200, 0.125, 0.014), "main", "front")
    box(s, 0, 0.290, -0.425, (0.195, 0.085, 0.014), "main", "gate")
    for _ in range(34):
        x, z = r.uniform(-0.16, 0.16), r.uniform(-0.38, 0.12)
        high = 0.300 + 0.13 * (1 - (x / 0.2) ** 2) * (1 - ((z + 0.13) / 0.32) ** 2)
        k = r.uniform(0.040, 0.062)
        s.ellipsoid(vec(x, high, z), (k, k * 0.8, k), "earth", "load", group=f"clod{r.randrange(5)}")
    return {**COMMON, "main": "#f0b429", "earth": "#8a6242"}


def tank_truck(s: Scene, r: random.Random) -> Colours:
    lorry(s)
    for t in np.linspace(-1, 1, 23):
        w = 0.180 * (1 - abs(t) ** 8) ** 0.125 if abs(t) < 1 else 0.13
        s.ellipsoid(
            vec(0, 0.345, -0.13 + 0.30 * t), (w * 1.08, w * 0.92, 0.030), "metal", "load", group="tank"
        )
    for z in (-0.33, -0.13, 0.07):
        s.ellipsoid(vec(0, 0.345, z), (0.202, 0.174, 0.012), "main", "load", group=f"ring{z}")
    for z in (-0.24, -0.02):
        s.ellipsoid(vec(0, 0.515, z), (0.052, 0.022, 0.052), "gunmetal", "load", group=f"lid{z}")
    return {**COMMON, "main": "#d8483a"}


def tow_truck(s: Scene, r: random.Random) -> Colours:
    lorry(s, (-0.28,))
    box(s, 0, 0.190, -0.12, (0.195, 0.030, 0.290), "main", "bed")
    box(s, 0, 0.255, 0.130, (0.150, 0.050, 0.040), "gunmetal", "winch")
    for sign in SIDES:
        s.tube(
            vec(sign * 0.10, 0.22, 0.04),
            vec(0, 0.50, -0.42),
            0.022,
            0.020,
            "gunmetal",
            "crane",
            f"boom{sign}",
        )
    s.tube(vec(0, 0.24, -0.18), vec(0, 0.42, -0.30), 0.018, 0.018, "metal", "crane", "piston")
    s.ellipsoid(vec(0, 0.505, -0.43), (0.040, 0.034, 0.034), "metal", "crane", group="pulley")
    s.tube(vec(0, 0.49, -0.45), vec(0, 0.29, -0.46), 0.010, 0.010, "outline", "crane", "cable")
    bend = [vec(0.040 * np.sin(a), 0.245 + 0.040 * np.cos(a), -0.46) for a in np.linspace(0, 4.2, 9)]
    for one, two in pairwise(bend):
        s.tube(one, two, 0.018, 0.016, "beacon", "crane", "hook")
    for x, mat in ((-0.08, "beacon"), (0, "beacon"), (0.08, "beacon")):
        s.ellipsoid(vec(x, 0.435, 0.28), (0.034, 0.022, 0.026), mat, "lights", group=f"beacon{x}")
    for i, z in enumerate(np.linspace(-0.38, 0.12, 8)):
        for sign in SIDES:
            box(
                s,
                sign * 0.198,
                0.190,
                z,
                (0.004, 0.024, 0.030),
                "outline" if i % 2 else "eye_white",
                f"stripe{i % 2}",
            )
    return {**COMMON, "main": "#3a76c4", "beacon": "#ffa62e"}


def ice_cream_truck(s: Scene, r: random.Random) -> Colours:
    four(s, 0.19, 0.09, 0.28, -0.28)
    box(s, 0, 0.290, -0.10, (0.205, 0.185, 0.330), "eye_white", "box")
    box(s, 0, 0.170, -0.10, (0.210, 0.050, 0.335), "main", "skirt")
    box(s, 0, 0.485, -0.10, (0.212, 0.014, 0.340), "main", "roof")
    box(s, 0, 0.185, 0.30, (0.190, 0.080, 0.125), "main", "bonnet")
    box(s, 0, 0.330, 0.245, (0.180, 0.070, 0.050), "glass", "glass", rot_x(-16))
    for sign in SIDES:
        box(s, sign * 0.208, 0.330, -0.14, (0.006, 0.070, 0.150), "outline", f"window{sign}")
        for i, z in enumerate(np.linspace(-0.29, 0.01, 8)):
            box(
                s,
                sign * 0.250,
                0.415,
                z,
                (0.050, 0.010, 0.023),
                "main" if i % 2 else "eye_white",
                f"awning{i % 2}",
                rot_z(-22 * sign),
            )
    for t in np.linspace(0, 1, 9):  # a giant cone on the roof
        s.ellipsoid(
            vec(0, 0.510 + 0.13 * t, -0.10),
            (0.018 + 0.052 * t, 0.014, 0.018 + 0.052 * t),
            "waffle",
            "cone",
            group="waffle",
        )
    for i, (y, w) in enumerate(((0.665, 0.090), (0.715, 0.070), (0.760, 0.046), (0.795, 0.024))):
        s.ellipsoid(vec(0, y, -0.10), (w, 0.036, w), "cream", "cone", group=f"cream{i}")
    s.ellipsoid(vec(0, 0.825, -0.10), (0.026,) * 3, "brake", "cone", group="cherry")
    lights(s, 0.145, 0.170, 0.428, -0.440)
    return {**COMMON, "main": "#f08ab0", "waffle": "#d9a050", "cream": "#fbeee0"}


# --- cars -------------------------------------------------------------------------------------------
def van(s: Scene, r: random.Random) -> Colours:
    four(s, 0.185, 0.085, 0.28, -0.28)
    bodywork(s, 0.195, 0.46, 0.170, 0.085, "main", "body", 8)
    box(s, 0, 0.320, -0.12, (0.185, 0.080, 0.310), "main", "box")
    box(s, 0, 0.405, -0.13, (0.176, 0.014, 0.295), "main", "roof")
    box(s, 0, 0.315, 0.205, (0.172, 0.068, 0.045), "glass", "screen", rot_x(-32))
    for sign in SIDES:
        box(s, sign * 0.188, 0.330, 0.10, (0.005, 0.045, 0.070), "glass", f"door{sign}")
        box(s, sign * 0.198, 0.220, -0.10, (0.004, 0.006, 0.180), "gunmetal", f"rail{sign}")
        box(s, sign * 0.075, 0.330, -0.432, (0.055, 0.040, 0.005), "glass", f"rear{sign}")
    lights(s, 0.145, 0.175, 0.438, -0.450)
    return {**COMMON, "main": "#e6e8ee"}


def camper_van(s: Scene, r: random.Random) -> Colours:
    """The round two-tone bus of the beach."""
    four(s, 0.180, 0.085, 0.27, -0.27)
    bodywork(s, 0.195, 0.44, 0.165, 0.080, "main", "body", 7)
    bodywork(s, 0.198, 0.445, 0.245, 0.014, "eye_white", "belt", 7)
    bodywork(s, 0.188, 0.420, 0.320, 0.062, "glass", "glass", 7)
    for z in (-0.36, -0.20, -0.04, 0.12, 0.27):
        box(s, 0, 0.320, z, (0.194, 0.064, 0.016), "eye_white", f"post{z}")
    box(s, 0, 0.320, 0.400, (0.014, 0.064, 0.030), "eye_white", "middle")
    bodywork(s, 0.188, 0.420, 0.395, 0.026, "eye_white", "roof", 6)
    for sign in SIDES:  # the V on the face and round lamps
        box(s, sign * 0.075, 0.205, 0.446, (0.095, 0.014, 0.008), "eye_white", "vee", rot_z(38 * sign))
        s.ellipsoid(
            vec(sign * 0.135, 0.165, 0.440), (0.042, 0.042, 0.026), "lamp", "lights", group=f"lamp{sign}"
        )
        s.box(
            vec(sign * 0.135, 0.170, -0.440),
            (0.030, 0.026, 0.016),
            "brake",
            "lights",
            group=f"tail{sign}",
        )
    s.ellipsoid(vec(0, 0.220, 0.452), (0.040, 0.040, 0.014), "metal", "body", group="badge")
    box(s, 0, 0.095, 0.440, (0.185, 0.020, 0.018), "metal", "bumper")
    for x, mat in ((-0.07, "board"), (0.07, "band")):  # surfboards on the roof
        s.ellipsoid(vec(x, 0.448, -0.03), (0.056, 0.014, 0.330), mat, "boards", group=mat)
    return {**COMMON, "main": "#3fa8b8", "board": "#f2c43a", "band": "#e8623a"}


def pickup(s: Scene, r: random.Random) -> Colours:
    four(s, 0.195, 0.095, 0.29, -0.28)
    bodywork(s, 0.200, 0.46, 0.165, 0.060, "main", "body", 7)
    box(s, 0, 0.225, 0.300, (0.180, 0.022, 0.140), "main", "bonnet")
    cabin(s, 0.170, 0.170, -0.080, 0.225, 0.095, "main")
    box(s, 0, 0.225, -0.280, (0.165, 0.006, 0.165), "outline", "bed")
    for sign in SIDES:
        box(s, sign * 0.186, 0.250, -0.280, (0.014, 0.036, 0.175), "main", f"side{sign}")
    box(s, 0, 0.250, -0.445, (0.190, 0.036, 0.014), "main", "gate")
    box(s, -0.075, 0.285, -0.200, (0.068, 0.056, 0.060), "wood", "crate")
    box(s, -0.075, 0.285, -0.138, (0.060, 0.010, 0.004), "leather", "slat")
    s.ellipsoid(vec(0.080, 0.275, -0.310), (0.072, 0.056, 0.085), "straw", "load", group="sack")
    lights(s, 0.150, 0.185, 0.440, -0.455)
    box(s, 0, 0.165, 0.455, (0.100, 0.030, 0.008), "gunmetal", "grille")
    return {**COMMON, "main": "#c8402f", "straw": "#dcc07a"}


def jeep(s: Scene, r: random.Random) -> Colours:
    four(s, 0.200, 0.105, 0.27, -0.27, 0.5)
    box(s, 0, 0.180, 0, (0.165, 0.055, 0.390), "main", "body")
    box(s, 0, 0.255, 0.260, (0.140, 0.030, 0.130), "main", "bonnet")
    for sign in SIDES:
        box(s, sign * 0.205, 0.225, 0.27, (0.050, 0.010, 0.115), "main", f"mud{sign}")
        box(s, sign * 0.205, 0.225, -0.27, (0.050, 0.010, 0.115), "main", f"mudb{sign}")
        box(s, sign * 0.075, 0.285, -0.020, (0.055, 0.040, 0.050), "seat", f"seat{sign}")
        box(s, sign * 0.075, 0.345, -0.075, (0.055, 0.050, 0.014), "seat", f"rest{sign}")
        s.tube(
            vec(sign * 0.150, 0.23, -0.17),
            vec(sign * 0.150, 0.49, -0.17),
            0.013,
            0.013,
            "gunmetal",
            "bars",
            f"bar{sign}",
        )
        s.tube(
            vec(sign * 0.150, 0.49, -0.17),
            vec(sign * 0.150, 0.40, 0.130),
            0.013,
            0.013,
            "gunmetal",
            "bars",
            f"bar{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.105, 0.225, 0.395), (0.032, 0.032, 0.016), "lamp", "lights", group=f"lamp{sign}"
        )
    s.tube(vec(-0.150, 0.49, -0.17), vec(0.150, 0.49, -0.17), 0.013, 0.013, "gunmetal", "bars", "top")
    box(s, 0, 0.350, 0.130, (0.150, 0.056, 0.008), "glass", "screen", rot_x(-12))
    box(s, 0, 0.408, 0.120, (0.156, 0.010, 0.012), "main", "frame")
    for x in np.linspace(-0.056, 0.056, 5):
        box(s, x, 0.215, 0.394, (0.007, 0.034, 0.005), "outline", f"grille{x:.2f}")
    s.ellipsoid(vec(0, 0.215, -0.425), (0.100, 0.100, 0.036), "tyre", "wheels", group="spare")
    s.ellipsoid(vec(0, 0.215, -0.455), (0.046, 0.046, 0.014), "metal", "wheels", group="sparehub")
    for i in range(5):  # the star on the bonnet
        a = 2 * np.pi * i / 5
        s.tube(
            vec(0, 0.290, 0.265),
            vec(0.062 * np.sin(a), 0.288, 0.265 + 0.062 * np.cos(a)),
            0.022,
            0.004,
            "eye_white",
            "body",
            "star",
        )
    return {**COMMON, "main": "#6a7a48", "seat": "#4a4636"}


def convertible(s: Scene, r: random.Random) -> Colours:
    four(s, 0.195, 0.085, 0.28, -0.28)
    bodywork(s, 0.200, 0.47, 0.150, 0.060, "main", "body", 5)
    bodywork(s, 0.172, 0.43, 0.205, 0.018, "main", "bonnet", 5)
    box(s, 0, 0.224, -0.075, (0.142, 0.008, 0.170), "outline", "inside")
    for x in (-0.072, 0.072):
        for z in (-0.020, -0.180):
            box(s, x, 0.240, z, (0.054, 0.024, 0.044), "seat", f"seat{x}{z}")
            box(s, x, 0.285, z - 0.046, (0.054, 0.044, 0.014), "seat", f"rest{x}{z}")
    box(s, 0, 0.275, 0.110, (0.150, 0.050, 0.007), "glass", "screen", rot_x(-34))
    s.tube(vec(-0.155, 0.318, 0.080), vec(0.155, 0.318, 0.080), 0.010, 0.010, "metal", "body", "frame")
    loop(s, vec(-0.072, 0.275, 0.060), 0.034, 0.009, "outline", "wheel", rot_x(-40))
    s.ellipsoid(vec(0, 0.232, -0.285), (0.150, 0.026, 0.050), "seat", "body", group="hood")
    lights(s, 0.140, 0.180, 0.440, -0.455)
    box(s, 0, 0.120, 0.462, (0.150, 0.016, 0.014), "metal", "bumper")
    return {**COMMON, "main": "#e0485a", "seat": "#f0dcc0"}


def limousine(s: Scene, r: random.Random) -> Colours:
    for sign in SIDES:
        for z in (0.36, -0.36):
            road_wheel(s, sign * 0.145, 0.066, z, 0.066)
    bodywork(s, 0.150, 0.52, 0.112, 0.046, "main", "body", 8)
    bodywork(s, 0.132, 0.49, 0.156, 0.014, "main", "bonnet", 8)
    cabin(s, 0.128, 0.240, -0.340, 0.165, 0.060, "main")
    for z in np.linspace(-0.24, 0.14, 5):
        box(s, 0, 0.195, z, (0.130, 0.036, 0.010), "main", f"post{z:.2f}")
    for sign in SIDES:
        box(s, sign * 0.153, 0.105, 0, (0.004, 0.007, 0.300), "metal", f"trim{sign}")
        s.tube(
            vec(sign * 0.110, 0.170, 0.440),
            vec(sign * 0.110, 0.240, 0.440),
            0.006,
            0.006,
            "metal",
            "body",
            f"pole{sign}",
        )
        box(s, sign * 0.110, 0.230, 0.415, (0.005, 0.018, 0.026), "brake", f"flag{sign}")
    lights(s, 0.105, 0.130, 0.498, -0.512)
    box(s, 0, 0.115, 0.518, (0.060, 0.026, 0.008), "metal", "grille")
    return {**COMMON, "main": "#34323f"}


def hearse(s: Scene, r: random.Random) -> Colours:
    four(s, 0.180, 0.080, 0.32, -0.30)
    bodywork(s, 0.185, 0.49, 0.140, 0.055, "main", "body", 7)
    bodywork(s, 0.160, 0.46, 0.192, 0.016, "main", "bonnet", 7)
    box(s, 0, 0.270, -0.155, (0.155, 0.070, 0.300), "glass", "glass")
    box(s, 0, 0.350, -0.155, (0.158, 0.014, 0.306), "main", "roof")
    for z in (0.140, -0.040, -0.450):
        box(s, 0, 0.270, z, (0.160, 0.072, 0.014), "main", f"post{z}")
    for sign in SIDES:  # curtains, and a wreath in the window
        for z in (-0.40, -0.10):
            box(s, sign * 0.158, 0.285, z, (0.004, 0.055, 0.030), "curtain", f"curtain{sign}{z}")
        for i in range(8):
            a = 2 * np.pi * i / 8
            s.ellipsoid(
                vec(sign * 0.164, 0.268 + 0.036 * np.sin(a), -0.25 + 0.036 * np.cos(a)),
                (0.012, 0.016, 0.016),
                "leaf" if i % 2 else "eye_white",
                "body",
                group=f"w{i % 2}",
            )
    for a, b in ((0.012, 0.070), (0.046, 0.012)):
        box(s, 0, 0.367, -0.155 + 0.018 * (a > b), (a, 0.004, b), "metal", "cross")
    lights(s, 0.130, 0.160, 0.470, -0.482)
    return {**COMMON, "main": "#3a3848", "glass": "#5a6880", "curtain": "#8a5aa8", "leaf": "#4f8f4a"}


def monster_truck(s: Scene, r: random.Random) -> Colours:
    for sign in SIDES:
        for z in (0.27, -0.27):
            road_wheel(s, sign * 0.245, 0.185, z, 0.185, 0.48)
            for a in np.arange(0, 360, 30):
                turn = rot_x(float(a))
                s.box(
                    vec(sign * 0.250, 0.185, z) + turn @ vec(0, 0.178, 0),
                    (0.092, 0.018, 0.020),
                    "tyre",
                    "wheels",
                    turn,
                    f"lug{a}",
                )
            s.tube(
                vec(sign * 0.18, 0.185, z),
                vec(sign * 0.07, 0.34, z * 0.7),
                0.018,
                0.018,
                "brake",
                "body",
                f"spring{sign}{z}",
            )
    box(s, 0, 0.330, 0, (0.110, 0.028, 0.330), "gunmetal", "frame")
    bodywork(s, 0.190, 0.42, 0.420, 0.055, "main", "body", 7)
    box(s, 0, 0.478, 0.270, (0.170, 0.020, 0.130), "main", "bonnet")
    cabin(s, 0.165, 0.150, -0.100, 0.475, 0.090, "main")
    box(s, 0, 0.485, -0.270, (0.150, 0.006, 0.130), "outline", "bed")
    for i, (z, tall) in enumerate(((0.33, 0.030), (0.22, 0.046), (0.10, 0.038), (-0.02, 0.026))):
        for sign in SIDES:
            s.tube(
                vec(sign * 0.196, 0.420, z + 0.05),
                vec(sign * 0.196, 0.420 + tall * (-1) ** i, z - 0.09),
                0.026,
                0.006,
                "flame_core",
                "body",
                f"flame{i}",
            )
    for x in (-0.11, -0.037, 0.037, 0.11):
        s.ellipsoid(vec(x, 0.610, 0.040), (0.028, 0.026, 0.022), "lamp", "lights", group=f"roof{x}")
    lights(s, 0.140, 0.430, 0.405, -0.415)
    return {**COMMON, "main": "#7a3fb8", "flame_core": "#ffc23a"}


def buggy(s: Scene, r: random.Random) -> Colours:
    for sign in SIDES:
        road_wheel(s, sign * 0.205, 0.100, 0.31, 0.100, 0.5)
        road_wheel(s, sign * 0.215, 0.130, -0.27, 0.130, 0.62)
        for z, y in ((0.31, 0.10), (-0.27, 0.13)):
            s.tube(
                vec(sign * 0.20, y, z),
                vec(sign * 0.08, 0.19, z * 0.8),
                0.014,
                0.014,
                "metal",
                "body",
                f"arm{sign}{z}",
            )
        s.tube(
            vec(sign * 0.13, 0.20, 0.17),
            vec(sign * 0.12, 0.47, 0.02),
            0.016,
            0.016,
            "gunmetal",
            "bars",
            f"a{sign}",
        )
        s.tube(
            vec(sign * 0.12, 0.47, 0.02),
            vec(sign * 0.12, 0.46, -0.16),
            0.016,
            0.016,
            "gunmetal",
            "bars",
            f"b{sign}",
        )
        s.tube(
            vec(sign * 0.12, 0.46, -0.16),
            vec(sign * 0.13, 0.20, -0.33),
            0.016,
            0.016,
            "gunmetal",
            "bars",
            f"c{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.055, 0.265, 0.330), (0.034, 0.034, 0.024), "lamp", "lights", group=f"lamp{sign}"
        )
        box(s, sign * 0.060, 0.250, -0.070, (0.046, 0.022, 0.050), "seat", f"seat{sign}")
        box(s, sign * 0.060, 0.310, -0.125, (0.046, 0.060, 0.014), "seat", f"rest{sign}")
    for z, y in ((0.02, 0.47), (-0.16, 0.46)):
        s.tube(vec(-0.12, y, z), vec(0.12, y, z), 0.016, 0.016, "gunmetal", "bars", f"across{z}")
    for t in np.linspace(0, 1, 12):
        w = 0.135 - 0.065 * t
        box(
            s, 0, 0.190 + 0.012 * (1 - t), 0.08 + 0.30 * t, (w, 0.045 - 0.014 * t, 0.018), "main", "nose"
        )
    box(s, 0, 0.180, -0.10, (0.135, 0.040, 0.200), "main", "tub")
    box(s, 0, 0.235, -0.330, (0.085, 0.060, 0.070), "metal", "engine")
    for x in (-0.05, 0.05):
        s.tube(vec(x, 0.26, -0.38), vec(x, 0.36, -0.45), 0.020, 0.026, "gunmetal", "body", f"pipe{x}")
    return {**COMMON, "main": "#f08a2e", "seat": "#3a4a6a"}


def golf_cart(s: Scene, r: random.Random) -> Colours:
    four(s, 0.170, 0.080, 0.27, -0.25)
    box(s, 0, 0.135, 0, (0.155, 0.022, 0.360), "main", "floor")
    box(s, 0, 0.215, 0.310, (0.150, 0.075, 0.050), "main", "front", rot_x(-14))
    box(s, 0, 0.215, -0.250, (0.150, 0.065, 0.110), "main", "back")
    box(s, 0, 0.245, -0.055, (0.140, 0.030, 0.060), "seat", "seat")
    box(s, 0, 0.330, -0.120, (0.140, 0.060, 0.016), "seat", "rest")
    for sign in SIDES:
        s.tube(
            vec(sign * 0.14, 0.27, 0.29),
            vec(sign * 0.13, 0.58, 0.19),
            0.011,
            0.011,
            "metal",
            "bars",
            f"post{sign}",
        )
        s.tube(
            vec(sign * 0.14, 0.27, -0.23),
            vec(sign * 0.13, 0.58, -0.21),
            0.011,
            0.011,
            "metal",
            "bars",
            f"postb{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.100, 0.215, 0.365), (0.026, 0.026, 0.014), "lamp", "lights", group=f"lamp{sign}"
        )
    box(s, 0, 0.592, 0, (0.165, 0.014, 0.260), "eye_white", "roof")
    loop(s, vec(-0.065, 0.310, 0.170), 0.040, 0.010, "outline", "wheel", rot_x(-40))
    s.tube(vec(0.05, 0.28, -0.32), vec(0.05, 0.42, -0.35), 0.042, 0.046, "brake", "body", "bag")
    for x in (0.03, 0.07):
        s.tube(vec(x, 0.42, -0.35), vec(x, 0.50, -0.36), 0.010, 0.022, "metal", "body", f"club{x}")
    return {**COMMON, "main": "#4aa06a", "seat": "#efe2c8"}


def flying_car(s: Scene, r: random.Random) -> Colours:
    up = 0.20
    bodywork(s, 0.180, 0.46, 0.120 + up, 0.050, "main", "body", 3)
    bodywork(s, 0.150, 0.40, 0.172 + up, 0.020, "main", "bonnet", 3)
    cabin(s, 0.140, 0.140, -0.180, 0.180 + up, 0.070, "main")
    for sign in SIDES:
        for z in (0.26, -0.26):  # four rings push it off the ground
            c = vec(sign * 0.215, 0.090 + up, z)
            s.ellipsoid(c, (0.072, 0.032, 0.090), "gunmetal", "pods", group=f"pod{sign}{z}")
            s.ellipsoid(
                c - vec(0, 0.030, 0), (0.056, 0.014, 0.072), "glow", "pods", group=f"ring{sign}{z}"
            )
            s.tube(c - vec(0, 0.04, 0), c - vec(0, 0.17, 0), 0.040, 0.008, "glow", "pods", "beam")
        box(s, sign * 0.150, 0.255 + up, -0.400, (0.010, 0.060, 0.050), "main", f"fin{sign}", rot_x(24))
        s.ellipsoid(
            vec(sign * 0.090, 0.125 + up, -0.470),
            (0.044, 0.032, 0.030),
            "glow",
            "pods",
            group=f"jet{sign}",
        )
        s.box(
            vec(sign * 0.105, 0.150 + up, 0.405),
            (0.045, 0.010, 0.030),
            "lamp",
            "lights",
            group=f"lamp{sign}",
        )
    return {**COMMON, "main": "#5a5fc8", "glow": "#7ff0ff"}


def wreck(s: Scene, r: random.Random) -> Colours:
    """Rusty, without glass or a wheel, and down on one corner."""
    for x, z, y in ((-0.195, 0.27, 0.080), (-0.195, -0.27, 0.080), (0.195, -0.27, 0.050)):
        s.ellipsoid(vec(x, y, z), (0.040, y, 0.082), "tyre", "wheels", group=f"w{x}{z}")
    lean = rot_z(-5) @ rot_x(3)
    rust = Scene()
    bodywork(rust, 0.200, 0.46, 0.145, 0.060, "main", "body")
    bodywork(rust, 0.170, 0.42, 0.205, 0.018, "main", "bonnet", 5)
    box(rust, 0, 0.225, -0.065, (0.150, 0.006, 0.190), "outline", "inside")
    for sign in SIDES:
        for z, lean_back in ((0.125, -0.050), (-0.255, 0.040)):
            rust.tube(
                vec(sign * 0.150, 0.215, z),
                vec(sign * 0.130, 0.315, z + lean_back),
                0.014,
                0.014,
                "main",
                "body",
                f"post{sign}{z}",
            )
    box(rust, 0, 0.322, -0.070, (0.140, 0.012, 0.150), "main", "roof")
    for _ in range(26):
        x, z = r.uniform(-0.19, 0.19), r.uniform(-0.44, 0.44)
        y = 0.330 if abs(z + 0.07) < 0.13 and abs(x) < 0.12 else 0.215
        rust.ellipsoid(
            vec(x, y, z),
            (r.uniform(0.018, 0.045), 0.010, r.uniform(0.018, 0.045)),
            r.choice(("rust", "dark")),
            "body",
            group=f"patch{r.randrange(4)}",
        )
    rust.ellipsoid(vec(0.135, 0.175, 0.440), (0.034, 0.024, 0.026), "outline", "lights", group="hole")
    rust.ellipsoid(vec(-0.135, 0.175, 0.440), (0.034, 0.024, 0.026), "lamp", "lights", group="lamp")
    rust.transform(lean, vec(0, -0.010, 0))
    s.prims += rust.prims
    for x, z in ((0.27, 0.22), (0.24, -0.02), (-0.27, 0.05)):
        for i in range(3):
            s.tube(
                vec(x, 0, z),
                vec(x + 0.03 * (i - 1), 0.11, z + 0.02 * i),
                0.012,
                0.003,
                "leaf",
                "grass",
                f"blade{x}",
            )
    s.ellipsoid(vec(0.27, 0.030, 0.35), (0.078, 0.030, 0.078), "tyre", "wheels", group="loose")
    s.ellipsoid(vec(0.27, 0.054, 0.35), (0.038, 0.014, 0.038), "metal", "wheels", group="loosehub")
    return {**COMMON, "main": "#a8744a", "rust": "#7a4630", "dark": "#c8a078", "leaf": "#5f9a48"}


def burnt_car(s: Scene, r: random.Random) -> Colours:
    colours = wreck(s, r)
    s.prims = [p for p in s.prims if p.material != "leaf"]
    for x, z, k in ((0.03, 0.30, 1.0), (-0.09, 0.24, 0.7), (0.02, -0.08, 1.2), (0.10, -0.12, 0.8)):
        s.tube(
            vec(x, 0.23, z),
            vec(x + 0.02, 0.23 + 0.20 * k, z),
            0.055 * k,
            0.008,
            "flame",
            "fire",
            f"fire{x}",
        )
        s.tube(
            vec(x, 0.23, z + 0.02),
            vec(x + 0.01, 0.23 + 0.12 * k, z + 0.02),
            0.032 * k,
            0.006,
            "flame_core",
            "fire",
            f"fire{x}",
        )
    for i, (x, y) in enumerate(((0.02, 0.56), (0.07, 0.66), (0.03, 0.76))):
        s.ellipsoid(vec(x, y, -0.10), (0.070 + 0.014 * i,) * 3, "smoke", "fire", group=f"smoke{i}")
    return {**colours, "main": "#4a4652", "rust": "#322e3a", "dark": "#6a5a58", "smoke": "#6b6878"}


# --- small rides ------------------------------------------------------------------------------------
def _spokes(s: Scene, z: float, r: float, x: float = 0.0, thick: float = 0.016) -> None:
    c = vec(x, r, z)
    loop(s, c, r - thick, thick, "tyre", f"rim{x}{z}", rot_y(90), "wheels")
    for a in range(0, 180, 45):
        d = rot_x(a) @ vec(0, r - thick, 0)
        s.tube(c - d, c + d, 0.004, 0.004, "metal", "wheels", f"spokes{x}{z}")
    s.ellipsoid(c, (0.020, 0.016, 0.016), "metal", "wheels", group=f"hub{x}{z}")


def bicycle(s: Scene, r: random.Random) -> Colours:
    back, front = vec(0, 0.17, -0.29), vec(0, 0.17, 0.29)
    _spokes(s, -0.29, 0.17)
    _spokes(s, 0.29, 0.17)
    pedal, saddle, head = vec(0, 0.17, -0.03), vec(0, 0.41, -0.11), vec(0, 0.42, 0.20)
    for one, two in (
        (back, pedal),
        (back, saddle),
        (pedal, saddle),
        (pedal, head),
        (saddle, head),
        (head, front),
    ):
        s.tube(one, two, 0.017, 0.017, "main", "body", "frame")
    s.tube(saddle, vec(0, 0.47, -0.12), 0.011, 0.011, "metal", "body", "post")
    s.ellipsoid(vec(0, 0.485, -0.125), (0.040, 0.020, 0.072), "leather", "body", group="saddle")
    s.tube(head, vec(0, 0.50, 0.185), 0.012, 0.012, "metal", "body", "stem")
    for sign in SIDES:
        s.tube(vec(0, 0.50, 0.185), vec(sign * 0.125, 0.52, 0.150), 0.012, 0.012, "metal", "body", "bar")
        s.ellipsoid(
            vec(sign * 0.130, 0.52, 0.140), (0.030, 0.018, 0.022), "outline", "body", group=f"grip{sign}"
        )
        s.tube(
            pedal,
            pedal + vec(sign * 0.05, -0.075 * sign, 0.02),
            0.009,
            0.009,
            "metal",
            "body",
            f"crank{sign}",
        )
        s.box(
            pedal + vec(sign * 0.070, -0.080 * sign, 0.02),
            (0.026, 0.008, 0.022),
            "outline",
            "body",
            group=f"pedal{sign}",
        )
    loop(s, pedal + vec(0.022, 0, 0), 0.040, 0.009, "metal", "chainring", rot_y(90))
    s.ellipsoid(vec(0, 0.42, 0.250), (0.026, 0.026, 0.020), "lamp", "body", group="lamp")
    return {**COMMON, "main": "#d8483a"}


def scooter(s: Scene, r: random.Random) -> Colours:
    """A motor scooter with a shield before the knees."""
    for z in (0.27, -0.24):
        s.ellipsoid(vec(0, 0.095, z), (0.040, 0.095, 0.095), "tyre", "wheels", group=f"w{z}")
        s.ellipsoid(vec(0, 0.095, z), (0.048, 0.044, 0.044), "metal", "wheels", group=f"h{z}")
    s.ellipsoid(vec(0, 0.165, 0.275), (0.056, 0.060, 0.100), "main", "body", group="mudguard")
    box(s, 0, 0.110, 0.04, (0.080, 0.018, 0.160), "main", "floor")
    for t in np.linspace(0, 1, 9):
        box(
            s, 0, 0.14 + 0.28 * t, 0.205 - 0.055 * t, (0.110 - 0.045 * t, 0.024, 0.018), "main", "shield"
        )
    s.ellipsoid(vec(0, 0.220, -0.195), (0.098, 0.105, 0.175), "main", "body", group="tail")
    for sign in SIDES:
        s.ellipsoid(
            vec(sign * 0.078, 0.210, -0.200), (0.036, 0.062, 0.105), "band", "body", group=f"cheek{sign}"
        )
        s.tube(
            vec(0, 0.455, 0.150), vec(sign * 0.140, 0.475, 0.115), 0.014, 0.014, "metal", "body", "bar"
        )
        s.ellipsoid(
            vec(sign * 0.150, 0.475, 0.110),
            (0.034, 0.018, 0.018),
            "outline",
            "body",
            group=f"grip{sign}",
        )
        s.tube(
            vec(sign * 0.09, 0.48, 0.13),
            vec(sign * 0.13, 0.56, 0.14),
            0.006,
            0.006,
            "metal",
            "body",
            f"stalk{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.135, 0.575, 0.14), (0.030, 0.024, 0.010), "metal", "body", group=f"mirror{sign}"
        )
    s.ellipsoid(vec(0, 0.450, 0.175), (0.058, 0.044, 0.050), "main", "body", group="head")
    s.ellipsoid(vec(0, 0.455, 0.218), (0.036, 0.034, 0.018), "lamp", "lights", group="lamp")
    s.ellipsoid(vec(0, 0.335, -0.150), (0.076, 0.034, 0.170), "leather", "body", group="saddle")
    s.ellipsoid(vec(0, 0.220, -0.372), (0.034, 0.022, 0.012), "brake", "lights", group="tail")
    return {**COMMON, "main": "#6fc0a8", "band": "#f2ead8"}


def kick_scooter(s: Scene, r: random.Random) -> Colours:
    for z in (0.26, -0.26):
        s.ellipsoid(vec(0, 0.050, z), (0.026, 0.050, 0.050), "tyre", "wheels", group=f"w{z}")
        s.ellipsoid(vec(0, 0.050, z), (0.030, 0.022, 0.022), "metal", "wheels", group=f"h{z}")
    box(s, 0, 0.080, -0.030, (0.062, 0.014, 0.210), "main", "deck")
    box(s, 0, 0.096, -0.030, (0.052, 0.004, 0.180), "outline", "grip")
    s.ellipsoid(vec(0, 0.105, -0.270), (0.032, 0.014, 0.060), "main", "body", group="brake")
    s.tube(vec(0, 0.060, 0.26), vec(0, 0.62, 0.170), 0.020, 0.016, "metal", "body", "column")
    s.tube(vec(0, 0.16, 0.243), vec(0, 0.30, 0.221), 0.028, 0.028, "main", "body", "sleeve")
    s.tube(vec(-0.13, 0.62, 0.170), vec(0.13, 0.62, 0.170), 0.014, 0.014, "metal", "body", "bar")
    for sign in SIDES:
        s.tube(
            vec(sign * 0.085, 0.62, 0.170),
            vec(sign * 0.145, 0.62, 0.170),
            0.023,
            0.023,
            "band",
            "body",
            f"hand{sign}",
        )
    s.ellipsoid(vec(0, 0.640, 0.180), (0.026, 0.020, 0.020), "lamp", "body", group="lamp")
    return {**COMMON, "main": "#3f86d8", "band": "#e8485a"}


def quad(s: Scene, r: random.Random) -> Colours:
    for sign in SIDES:
        for z in (0.24, -0.24):
            road_wheel(s, sign * 0.195, 0.115, z, 0.115, 0.62)
            s.ellipsoid(
                vec(sign * 0.175, 0.250, z), (0.086, 0.024, 0.125), "main", "body", group=f"mud{sign}{z}"
            )
        s.tube(
            vec(0, 0.345, 0.130),
            vec(sign * 0.155, 0.400, 0.075),
            0.015,
            0.015,
            "gunmetal",
            "body",
            "bar",
        )
        s.ellipsoid(
            vec(sign * 0.165, 0.402, 0.070),
            (0.034, 0.020, 0.020),
            "outline",
            "body",
            group=f"grip{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.055, 0.265, 0.335), (0.032, 0.026, 0.016), "lamp", "lights", group=f"lamp{sign}"
        )
    box(s, 0, 0.170, 0, (0.085, 0.050, 0.260), "gunmetal", "frame")
    s.ellipsoid(vec(0, 0.275, 0.210), (0.100, 0.075, 0.140), "main", "body", group="nose")
    s.ellipsoid(vec(0, 0.310, 0.050), (0.070, 0.055, 0.090), "main", "body", group="tank")
    s.ellipsoid(vec(0, 0.305, -0.130), (0.074, 0.040, 0.150), "leather", "body", group="saddle")
    for x in np.linspace(-0.11, 0.11, 5):
        s.tube(vec(x, 0.290, -0.36), vec(x, 0.290, -0.24), 0.008, 0.008, "gunmetal", "rack", f"r{x:.2f}")
    for z in (-0.36, -0.24):
        s.tube(vec(-0.12, 0.290, z), vec(0.12, 0.290, z), 0.010, 0.010, "gunmetal", "rack", f"q{z}")
    return {**COMMON, "main": "#d8432f"}


def stroller(s: Scene, r: random.Random) -> Colours:
    for sign in SIDES:
        for z in (0.20, -0.20):
            _spokes(s, z, 0.085, sign * 0.145, 0.013)
        s.tube(
            vec(sign * 0.145, 0.085, 0.20),
            vec(sign * 0.13, 0.30, -0.15),
            0.012,
            0.012,
            "metal",
            "body",
            f"x{sign}",
        )
        s.tube(
            vec(sign * 0.145, 0.085, -0.20),
            vec(sign * 0.13, 0.30, 0.15),
            0.012,
            0.012,
            "metal",
            "body",
            f"y{sign}",
        )
        s.tube(
            vec(sign * 0.13, 0.32, -0.20),
            vec(sign * 0.13, 0.52, -0.36),
            0.013,
            0.013,
            "metal",
            "body",
            f"handle{sign}",
        )
    s.tube(vec(-0.13, 0.52, -0.36), vec(0.13, 0.52, -0.36), 0.019, 0.019, "outline", "body", "bar")
    for t in np.linspace(0, 1, 7):
        s.ellipsoid(
            vec(0, 0.27 + 0.11 * t, 0),
            (0.115 + 0.030 * t, 0.026, 0.205 + 0.045 * t),
            "main",
            "body",
            group="basket",
        )
    s.ellipsoid(vec(0, 0.395, 0.040), (0.128, 0.020, 0.200), "eye_white", "body", group="blanket")
    s.ellipsoid(vec(0, 0.425, -0.060), (0.056, 0.050, 0.052), "skin", "body", group="baby")
    s.ellipsoid(vec(0, 0.410, 0.080), (0.095, 0.034, 0.110), "band", "body", group="cover")
    for a in np.linspace(-8, 84, 9):  # the hood in folds
        turn = rot_x(-float(a))
        s.ellipsoid(
            vec(0, 0.390, -0.055) + turn @ vec(0, 0.085, 0) - vec(0, 0, 0.055),
            (0.150, 0.115, 0.024),
            "main",
            "body",
            turn,
            f"fold{int(a) % 3}",
        )
    return {**COMMON, "main": "#5a86c8", "band": "#f2c0d0", "skin": "#f0c09a"}


# --- on site and in town ----------------------------------------------------------------------------
def armoured_car(s: Scene, r: random.Random) -> Colours:
    for sign in SIDES:
        for z in (0.29, 0.0, -0.29):
            road_wheel(s, sign * 0.195, 0.095, z, 0.095, 0.5)
    for t in np.linspace(0, 1, 9):  # sloping plates
        w = 0.205 - 0.055 * t
        box(s, 0, 0.155 + 0.16 * t, -0.01 * t, (w, 0.014, 0.440 - 0.085 * t), "main", "hull")
    box(s, 0, 0.170, 0, (0.208, 0.012, 0.445), "dark", "edge")
    for sign in SIDES:
        box(s, sign * 0.075, 0.262, 0.392, (0.044, 0.016, 0.010), "outline", f"slit{sign}")
        for z in (-0.16, 0.06):
            box(s, sign * 0.175, 0.262, z, (0.010, 0.014, 0.034), "outline", f"port{sign}{z}")
    s.ellipsoid(vec(0, 0.350, -0.050), (0.120, 0.075, 0.130), "main", "turret", group="turret")
    s.tube(vec(0, 0.365, 0.040), vec(0, 0.385, 0.330), 0.024, 0.018, "gunmetal", "turret", "gun")
    s.ellipsoid(vec(0.050, 0.425, -0.080), (0.046, 0.016, 0.046), "dark", "turret", group="hatch")
    s.tube(vec(-0.14, 0.32, -0.34), vec(-0.14, 0.60, -0.38), 0.006, 0.004, "outline", "body", "antenna")
    for _ in range(9):
        x, z = r.uniform(-0.13, 0.13), r.uniform(-0.33, 0.30)
        s.ellipsoid(
            vec(x, 0.318, z),
            (r.uniform(0.03, 0.05), 0.010, r.uniform(0.03, 0.06)),
            "dark",
            "body",
            group="spot",
        )
    lights(s, 0.150, 0.195, 0.440, -0.440)
    return {**COMMON, "main": "#7a8a58", "dark": "#56653f"}


def road_roller(s: Scene, r: random.Random) -> Colours:
    for x in np.linspace(-0.17, 0.17, 9):
        s.ellipsoid(vec(x, 0.150, 0.26), (0.030, 0.150, 0.150), "metal", "drum", group="drum")
    for sign in SIDES:
        s.ellipsoid(
            vec(sign * 0.196, 0.150, 0.26), (0.010, 0.062, 0.062), "gunmetal", "drum", group=f"hub{sign}"
        )
        s.tube(
            vec(sign * 0.212, 0.150, 0.26),
            vec(sign * 0.195, 0.260, 0.03),
            0.024,
            0.028,
            "main",
            "body",
            f"fork{sign}",
        )
        road_wheel(s, sign * 0.165, 0.125, -0.27, 0.125, 0.6)
        for z in (-0.20, 0.03):
            s.tube(
                vec(sign * 0.12, 0.30, z),
                vec(sign * 0.12, 0.60, z),
                0.012,
                0.012,
                "gunmetal",
                "bars",
                f"post{sign}{z}",
            )
    box(s, 0, 0.240, 0.050, (0.165, 0.045, 0.060), "main", "front")
    box(s, 0, 0.250, -0.260, (0.130, 0.080, 0.130), "main", "engine")
    for y in (0.225, 0.255, 0.285):
        box(s, 0, y, -0.392, (0.090, 0.007, 0.005), "outline", f"vent{y}")
    box(s, 0, 0.185, -0.080, (0.120, 0.020, 0.110), "gunmetal", "floor")
    box(s, 0, 0.275, -0.105, (0.070, 0.020, 0.050), "leather", "seat")
    box(s, 0, 0.335, -0.148, (0.070, 0.050, 0.014), "leather", "rest")
    loop(s, vec(0, 0.360, 0.000), 0.046, 0.010, "outline", "wheel", rot_x(-40))
    box(s, 0, 0.612, -0.085, (0.150, 0.014, 0.160), "main", "roof")
    return {**COMMON, "main": "#f0b429"}


def bulldozer(s: Scene, r: random.Random) -> Colours:
    tracks(s, 0.165, 0.24, 0.085)
    box(s, 0, 0.225, 0.110, (0.100, 0.085, 0.170), "main", "engine")
    for y in (0.185, 0.215, 0.245, 0.275):
        box(s, 0, y, 0.283, (0.070, 0.007, 0.005), "outline", f"vent{y}")
    box(s, 0, 0.165, -0.050, (0.120, 0.040, 0.230), "gunmetal", "frame")
    cab(s, vec(0, 0.360, -0.130), (0.110, 0.135, 0.105))
    s.tube(vec(0.055, 0.30, 0.18), vec(0.055, 0.46, 0.18), 0.020, 0.017, "gunmetal", "body", "pipe")
    for sign in SIDES:
        s.tube(
            vec(sign * 0.225, 0.130, -0.05),
            vec(sign * 0.210, 0.120, 0.360),
            0.024,
            0.024,
            "main",
            "blade",
            f"arm{sign}",
        )
    for a in np.linspace(-46, 46, 11):  # the blade is hollow
        t = np.radians(a)
        box(
            s,
            0,
            0.150 + 0.170 * np.sin(t),
            0.520 - 0.135 * np.cos(t),
            (0.270, 0.020, 0.012),
            "metal",
            "plate",
            rot_x(-float(a)),
        )
    box(s, 0, 0.018, 0.440, (0.270, 0.018, 0.014), "gunmetal", "edge")
    return {**COMMON, "main": "#f0a92e", "glass": "#8fd0ee"}


def caravan(s: Scene, r: random.Random) -> Colours:
    for sign in SIDES:
        road_wheel(s, sign * 0.185, 0.085, -0.05, 0.085)
        box(s, sign * 0.200, 0.350, 0.09, (0.006, 0.060, 0.085), "glass", f"window{sign}")
        box(s, sign * 0.202, 0.195, -0.02, (0.005, 0.022, 0.350), "main", f"band{sign}")
    for t in np.linspace(-1, 1, 21):  # rounded at the front and the back
        tall = 0.190 * (1 - abs(t) ** 5) ** 0.2 if abs(t) < 1 else 0.07
        box(s, 0, 0.310, -0.03 + 0.37 * t, (0.195, max(tall, 0.09), 0.022), "eye_white", "shell")
    box(s, 0.201, 0.290, -0.200, (0.005, 0.120, 0.060), "main", "door")
    box(s, 0.207, 0.345, -0.200, (0.004, 0.035, 0.036), "glass", "pane")
    box(s, 0, 0.375, 0.330, (0.140, 0.055, 0.010), "glass", "front", rot_x(-10))
    for i, z in enumerate(np.linspace(-0.02, 0.20, 7)):
        box(
            s,
            0.255,
            0.440,
            z,
            (0.055, 0.008, 0.018),
            "main" if i % 2 else "eye_white",
            f"awn{i % 2}",
            rot_z(-24),
        )
    box(s, 0, 0.505, -0.100, (0.075, 0.022, 0.075), "metal", "hatch")
    for sign in SIDES:
        s.tube(
            vec(sign * 0.12, 0.120, 0.33),
            vec(0, 0.105, 0.520),
            0.014,
            0.014,
            "gunmetal",
            "body",
            "hitch",
        )
        s.box(
            vec(sign * 0.145, 0.190, -0.405),
            (0.030, 0.026, 0.012),
            "brake",
            "lights",
            group=f"tail{sign}",
        )
    s.tube(vec(0, 0.105, 0.50), vec(0, 0.0, 0.50), 0.013, 0.013, "metal", "body", "jack")
    return {**COMMON, "main": "#e8843a"}


def tram(s: Scene, r: random.Random) -> Colours:
    """An old streetcar with open platforms and a pole to the wire."""
    for sign in SIDES:
        for z in (0.18, -0.18):
            road_wheel(s, sign * 0.130, 0.060, z, 0.060)
        s.tube(
            vec(sign * 0.115, 0.008, -0.55),
            vec(sign * 0.115, 0.008, 0.55),
            0.012,
            0.012,
            "metal",
            "rails",
            f"rail{sign}",
        )
    box(s, 0, 0.115, 0, (0.165, 0.022, 0.470), "gunmetal", "floor")
    box(s, 0, 0.200, 0, (0.165, 0.070, 0.300), "main", "side")
    box(s, 0, 0.265, 0, (0.170, 0.012, 0.305), "eye_white", "belt")
    box(s, 0, 0.345, 0, (0.155, 0.075, 0.290), "glass", "glass")
    for z in np.linspace(-0.29, 0.29, 7):
        box(s, 0, 0.345, z, (0.162, 0.078, 0.013), "wood", f"post{z:.2f}")
    for front in SIDES:
        box(s, 0, 0.200, front * 0.455, (0.150, 0.075, 0.018), "main", f"apron{front}")
        s.ellipsoid(
            vec(0, 0.215, front * 0.480), (0.038, 0.038, 0.018), "lamp", "lights", group=f"lamp{front}"
        )
        for sign in SIDES:
            s.tube(
                vec(sign * 0.140, 0.13, front * 0.44),
                vec(sign * 0.140, 0.43, front * 0.44),
                0.012,
                0.012,
                "wood",
                "body",
                f"pole{front}{sign}",
            )
        box(s, 0, 0.392, front * 0.450, (0.075, 0.026, 0.012), "eye_white", f"sign{front}")
    box(s, 0, 0.437, 0, (0.178, 0.016, 0.490), "main", "roof")
    box(s, 0, 0.475, 0, (0.095, 0.026, 0.330), "eye_white", "clerestory")
    box(s, 0, 0.507, 0, (0.110, 0.010, 0.345), "main", "top")
    s.tube(vec(0, 0.51, -0.03), vec(0, 0.72, -0.38), 0.010, 0.008, "gunmetal", "body", "trolley")
    s.tube(vec(0, 0.728, -0.55), vec(0, 0.728, 0.55), 0.005, 0.005, "outline", "body", "wire")
    return {**COMMON, "main": "#e8b33a", "wood": "#8a5230"}


def cable_car(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 9):
        tall = 0.150 * (1 - abs(t) ** 6) ** 0.17 if abs(t) < 1 else 0.05
        box(s, 0, 0.250, 0.210 * t, (0.165, max(tall, 0.085), 0.030), "main", "shell")
    for sign in SIDES:
        box(s, sign * 0.168, 0.300, 0, (0.006, 0.062, 0.165), "glass", f"side{sign}")
        box(s, sign * 0.170, 0.300, 0, (0.007, 0.066, 0.010), "main", f"post{sign}")
        box(s, 0, 0.300, sign * 0.226, (0.125, 0.062, 0.008), "glass", f"end{sign}")
    box(s, 0, 0.180, 0, (0.172, 0.016, 0.215), "eye_white", "band")
    box(s, 0, 0.412, 0, (0.135, 0.014, 0.170), "metal", "roof")
    s.tube(vec(0, 0.42, 0), vec(0, 0.66, 0), 0.020, 0.016, "gunmetal", "hanger", "arm")
    box(s, 0, 0.680, 0, (0.028, 0.026, 0.100), "gunmetal", "grip")
    for z in (-0.07, 0.07):
        s.ellipsoid(vec(0, 0.722, z), (0.016, 0.034, 0.034), "metal", "hanger", group=f"pulley{z}")
    s.tube(vec(0, 0.700, -0.50), vec(0, 0.740, 0.50), 0.010, 0.010, "outline", "wire", "wire")
    return {**COMMON, "main": "#d8483a"}


_OLD = r"(?:abandonad|enferrujad|velh|quebrad|destruid|amassad)[oa]s?"
TRAFFIC: list[tuple[str, str, float, Builder]] = [
    (
        "garbage_truck",
        r"(?:caminhao|carro) (?:d[eo] )?lixo|garbage truck|trash truck",
        34,
        garbage_truck,
    ),
    (
        "mixer_truck",
        r"(?:caminhao )?betoneira|caminhao de (?:cimento|concreto)|(?:cement|concrete) (?:mixer|truck)",
        48,
        mixer_truck,
    ),
    (
        "dump_truck",
        r"caminhao (?:basculante|cacamba|de (?:terra|areia|entulho|obras?))|cacamba\b|dump truck",
        40,
        dump_truck,
    ),
    (
        "tank_truck",
        r"caminhao.?(?:pipa|tanque|de (?:agua|combustivel|gasolina|leite))|(?:tanker|fuel) truck",
        50,
        tank_truck,
    ),
    ("tow_truck", r"\bguinchos?\b|\breboques?\b|tow truck", 50, tow_truck),
    (
        "ice_cream_truck",
        r"(?:caminhao|carro|van|carrinho) de sorvetes?|ice cream (?:truck|van)",
        34,
        ice_cream_truck,
    ),
    ("camper_van", r"\bkombis?\b|camper ?van|hippie van", 30, camper_van),
    ("van", r"\bvans?\b|\bfurg(?:ao|oes)\b", 34, van),
    ("pickup", r"caminhonetes?|camionetes?|\bpicapes?\b|\bpick ?-?ups?\b", 34, pickup),
    ("jeep", r"\bjipes?\b|\bjeeps?\b", 32, jeep),
    ("convertible", r"(?:carros? )?conversive(?:l|is)|convertible", 32, convertible),
    ("limousine", r"limusines?|limousine|\blimo\b", 44, limousine),
    ("hearse", r"carros? (?:funerario|funebre|de funeraria)|\bhearse", 40, hearse),
    ("monster_truck", r"monster ?truck|caminhao monstro|carro monstro", 30, monster_truck),
    ("buggy", r"\bbugg?(?:y|ies|ue)\b|dune buggy", 32, buggy),
    ("golf_cart", r"carr(?:inho|o)s? de golfe|golf cart", 34, golf_cart),
    (
        "flying_car",
        r"carros? (?:voador|flutuante|futurista)(?:es)?|(?:flying|hover) ?car",
        30,
        flying_car,
    ),
    (
        "burnt_car",
        r"carros? (?:queimad|em chamas|pegando fogo|incendiad)\w*|burn(?:ing|t) car",
        32,
        burnt_car,
    ),
    (
        "wreck",
        rf"(?:carros?|automove(?:l|is)) {_OLD}|sucata de carro|"
        r"(?:wrecked|abandoned|rusty) car|car wreck",
        32,
        wreck,
    ),
    ("bicycle", r"\bbicicletas?\b|\bbikes?\b|\bbicycles?\b", 62, bicycle),
    ("kick_scooter", r"\bpatinetes?\b|kick ?scooter", 56, kick_scooter),
    (
        "scooter",
        r"\blambretas?\b|\bscooters?\b|\bvespas?\b(?! (?:gigante|monstro|assassina))|motoneta",
        50,
        scooter,
    ),
    ("quad", r"quadriciclos?|\bquad ?bike|\batv\b", 32, quad),
    ("stroller", r"carrinhos? de bebe|\bstroller|baby carriage|\bpram\b", 44, stroller),
    (
        "armoured_car",
        r"\bblindados?\b|carro.?forte|(?:armou?red) (?:car|vehicle|truck)|\bapc\b",
        34,
        armoured_car,
    ),
    ("road_roller", r"rolos? compressor(?:es)?|road roller|steam ?roller", 48, road_roller),
    ("bulldozer", r"\bbuldozers?\b|\bbulldozers?\b|trator(?:es)? de esteiras?", 40, bulldozer),
    ("caravan", r"\btrailers?\b|motor ?home|\bcaravans?\b", 38, caravan),
    ("tram", r"\bbondes?\b|\bbondinhos?\b(?! aereo)|\btrams?\b|street ?car", 46, tram),
    ("cable_car", r"telefericos?|bondinhos? aereos?|cable ?car|\bgondola lift", 40, cable_car),
]
# How long each one is, in pixels, on the racing track.
LENGTHS = {
    "garbage_truck": 80,
    "mixer_truck": 80,
    "dump_truck": 80,
    "tank_truck": 80,
    "tow_truck": 78,
    "ice_cream_truck": 74,
    "camper_van": 70,
    "van": 70,
    "pickup": 66,
    "jeep": 60,
    "convertible": 60,
    "limousine": 84,
    "hearse": 70,
    "monster_truck": 70,
    "buggy": 58,
    "golf_cart": 54,
    "flying_car": 62,
    "burnt_car": 62,
    "wreck": 62,
    "armoured_car": 72,
    "road_roller": 62,
    "bulldozer": 64,
}
