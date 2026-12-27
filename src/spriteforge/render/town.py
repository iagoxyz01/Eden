"""Buildings of a town and of a farm that a map needs, from the fire station to the chicken coop.

Each builder faces +z. ``TOWN`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random
from itertools import pairwise

import numpy as np

from spriteforge.render.goods import round_wall
from spriteforge.render.landmarks import Builder, Colours, cone, spin
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

GLASS = "#9fd4ec"


# --- pieces that the buildings share ----------------------------------------------------------------
def slab(
    s: Scene,
    x: float,
    y: float,
    z: float,
    half: tuple[float, float, float],
    mat: str,
    group: str,
    layer: str = "body",
) -> None:
    s.box(vec(x, y, z), half, mat, layer, group=group)


def gable(
    s: Scene,
    wide: float,
    deep: float,
    low: float,
    rise: float,
    roof: str,
    wall: str,
    at: tuple[float, float] = (0, 0),
    sideways: bool = False,
    tag: str = "",
) -> None:
    """A roof with two slopes. Its gable looks to the front, or to the sides when ``sideways``."""
    turn = rot_y(90) if sideways else np.eye(3)
    span, run = (deep, wide) if sideways else (wide, deep)
    here = vec(at[0], 0, at[1])
    lean = float(np.degrees(np.arctan2(rise, span)))
    half = float(np.hypot(rise, span)) / 2 + 0.028
    rows = max(5, int(rise / 0.02))
    for i in range(rows):
        t = (i + 0.5) / rows
        s.box(
            here + turn @ vec(0, low + rise * t, 0),
            (span * (1 - t), rise / rows, run * 0.97),
            wall,
            "body",
            turn,
            f"gable{tag}",
        )
    for sign in (-1, 1):
        f = turn @ rot_z(-sign * lean)
        mid = here + turn @ vec(sign * span / 2, low + rise / 2 + 0.012, 0) + f @ vec(sign * 0.012, 0, 0)
        s.box(mid, (half, 0.017, run + 0.030), roof, "roof", f, f"slope{tag}{sign}")
        for k in (-0.55, 0.0, 0.55):  # rows of tiles
            s.box(
                mid + f @ vec(half * k, 0.014, 0),
                (0.007, 0.007, run + 0.032),
                roof,
                "roof",
                f,
                f"tile{tag}{sign}{k}",
            )


def flat_roof(s: Scene, wide: float, deep: float, y: float, mat: str, z: float = 0.0) -> None:
    slab(s, 0, y, z, (wide + 0.012, 0.012, deep + 0.012), mat, "top", "roof")
    for sign in (-1, 1):
        slab(s, sign * wide, y + 0.026, z, (0.016, 0.026, deep + 0.016), mat, f"rim{sign}", "roof")
        slab(s, 0, y + 0.026, z + sign * deep, (wide + 0.016, 0.026, 0.016), mat, f"brim{sign}", "roof")


def windows(
    s: Scene,
    xs: tuple[float, ...],
    ys: tuple[float, ...],
    z: float,
    mat: str = "sky",
    size: tuple[float, float] = (0.034, 0.040),
    frame: str = "eye_white",
) -> None:
    for x in xs:
        for y in ys:
            slab(s, x, y, z, (size[0] + 0.010, size[1] + 0.010, 0.006), frame, f"frame{x}{y}")
            slab(s, x, y, z + 0.006, (*size, 0.006), mat, f"pane{x}{y}")


def side_windows(
    s: Scene, zs: tuple[float, ...], ys: tuple[float, ...], x: float, mat: str = "sky"
) -> None:
    """The same windows on both sides of the house."""
    for sign in (-1, 1):
        for z in zs:
            for y in ys:
                slab(s, sign * x, y, z, (0.008, 0.046, 0.040), "eye_white", f"sill{sign}{z}{y}")
                slab(s, sign * (x + 0.005), y, z, (0.008, 0.036, 0.030), mat, f"light{sign}{z}{y}")


def awning(s: Scene, y: float, z: float, half: float, one: str, two: str, count: int = 7) -> None:
    f, step = rot_x(28), 2 * half / count
    for i in range(count):
        s.box(
            vec(-half + step * (i + 0.5), y, z),
            (step / 2, 0.012, 0.070),
            two if i % 2 else one,
            "roof",
            f,
            f"stripe{i}",
        )


def board(
    s: Scene,
    y: float,
    z: float,
    half: tuple[float, float],
    mat: str,
    letters: int,
    ink: str = "eye_white",
) -> None:
    """A sign with a line of letters too small to read."""
    slab(s, 0, y, z, (*half, 0.012), mat, "board")
    pitch = 2 * half[0] / (letters + 1)
    for i in range(letters):
        x = -half[0] + pitch * (i + 1)
        slab(
            s,
            x,
            y,
            z + 0.014,
            (pitch * 0.32, half[1] * (0.62 if i % 3 else 0.44), 0.005),
            ink,
            f"letter{i}",
        )


def pillars(s: Scene, xs: tuple[float, ...], low: float, high: float, z: float, mat: str) -> None:
    for x in xs:
        s.tube(vec(x, low, z), vec(x, high, z), 0.026, 0.023, mat, "body", f"pillar{x}")
        for y in (low + 0.008, high - 0.008):
            slab(s, x, y, z, (0.034, 0.012, 0.034), mat, f"cap{x}{y}")


def steps(s: Scene, half: float, z: float, mat: str, count: int = 3) -> None:
    for i in range(count):
        slab(
            s,
            0,
            0.014 + 0.026 * (count - 1 - i),
            z + 0.030 * i,
            (half + 0.012 * i, 0.014, 0.018),
            mat,
            f"step{i}",
        )


# --- the farm ---------------------------------------------------------------------------------------
def greenhouse(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.035, 0, (0.28, 0.035, 0.32), "stone", "base")
    slab(s, 0, 0.175, 0, (0.260, 0.110, 0.300), "main", "glass")
    gable(s, 0.262, 0.300, 0.285, 0.150, "main", "main")
    for z in (-0.30, -0.10, 0.10, 0.302):  # the frame, white like the panes are not
        for sign in (-1, 1):
            slab(s, sign * 0.264, 0.175, z, (0.010, 0.115, 0.010), "eye_white", f"post{z}{sign}")
            f = rot_z(-sign * 29.8)
            s.box(
                vec(sign * 0.135, 0.385, z),
                (0.160, 0.010, 0.010),
                "eye_white",
                "roof",
                f,
                f"rafter{z}{sign}",
            )
    slab(s, 0, 0.455, 0, (0.012, 0.012, 0.330), "eye_white", "ridge", "roof")
    for sign in (-1, 1):
        slab(s, sign * 0.268, 0.285, 0, (0.010, 0.010, 0.310), "eye_white", f"eave{sign}")
    slab(s, 0, 0.160, 0.308, (0.062, 0.120, 0.006), "eye_white", "door")
    slab(s, 0, 0.165, 0.314, (0.046, 0.100, 0.006), "main", "pane")
    for x, y in ((-0.185, 0.12), (-0.125, 0.10), (0.130, 0.11), (0.190, 0.13)):  # what grows inside
        s.ellipsoid(vec(x, y, 0.300), (0.042, 0.052, 0.012), "leaf", "body", group=f"plant{x}")
        s.ellipsoid(vec(x, y + 0.030, 0.310), (0.014, 0.014, 0.008), "fruit", "body", group=f"dot{x}")
    return {"main": "#a9dce4", "leaf": "#4f9f4a", "fruit": "#e8503a"}


def coop(s: Scene, r: random.Random) -> Colours:
    for x in (-0.19, 0.19):
        for z in (-0.13, 0.13):
            s.tube(vec(x, 0, z), vec(x, 0.16, z), 0.020, 0.020, "wood", "legs", f"leg{x}{z}")
    slab(s, 0, 0.270, 0, (0.225, 0.125, 0.165), "main", "house")
    for y in (0.20, 0.26, 0.32):
        slab(s, 0, y, 0.167, (0.225, 0.004, 0.004), "wood", f"plank{y}")
    gable(s, 0.225, 0.165, 0.390, 0.150, "roof", "main")
    slab(s, 0.085, 0.250, 0.170, (0.052, 0.072, 0.006), "outline", "hole")
    s.ellipsoid(vec(0.085, 0.320, 0.170), (0.052, 0.034, 0.006), "outline", "body", group="hole")
    slab(s, -0.105, 0.290, 0.172, (0.056, 0.046, 0.006), "eye_white", "frame")
    slab(s, -0.105, 0.290, 0.178, (0.044, 0.034, 0.006), "outline", "net")
    ramp = rot_x(38)
    s.box(vec(0.085, 0.090, 0.285), (0.045, 0.008, 0.140), "wood", "ramp", ramp, "ramp")
    for k in (-0.10, -0.05, 0.0, 0.05, 0.10):
        s.box(
            vec(0.085, 0.090, 0.285) + ramp @ vec(0, 0.012, k),
            (0.045, 0.006, 0.008),
            "bone",
            "ramp",
            ramp,
            f"rung{k}",
        )
    hen = vec(-0.130, 0.075, 0.300)
    s.ellipsoid(hen, (0.064, 0.056, 0.070), "eye_white", "hen", group="hen")
    s.ellipsoid(hen + vec(0.0, 0.070, 0.045), (0.034, 0.038, 0.034), "eye_white", "hen", group="head")
    s.ellipsoid(hen + vec(0.0, 0.112, 0.045), (0.010, 0.018, 0.022), "comb", "hen", group="comb")
    s.ellipsoid(hen + vec(0.0, 0.066, 0.084), (0.012, 0.010, 0.018), "gold", "hen", group="beak")
    s.ellipsoid(hen + vec(0.0, 0.030, -0.070), (0.020, 0.040, 0.028), "eye_white", "hen", group="tail")
    return {"main": "#c8884c", "roof": "#a8403a", "comb": "#d8322e"}


def corral(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.008, 0, (0.37, 0.008, 0.30), "sand", "ground", "ground")
    for x in np.linspace(-0.37, 0.37, 5):
        for z in (-0.30, 0.30):
            if z > 0 and abs(x) < 0.1:
                continue
            s.tube(vec(x, 0, z), vec(x, 0.200, z), 0.022, 0.020, "main", "fence", f"post{x:.1f}{z}")
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.37, 0, 0),
            vec(sign * 0.37, 0.200, 0),
            0.022,
            0.020,
            "main",
            "fence",
            f"mid{sign}",
        )
    for y in (0.085, 0.155):
        slab(s, 0, y, -0.30, (0.37, 0.015, 0.010), "main", f"back{y}", "fence")
        for sign in (-1, 1):
            slab(s, sign * 0.37, y, 0, (0.010, 0.015, 0.30), "main", f"side{sign}{y}", "fence")
            slab(s, sign * 0.278, y, 0.30, (0.092, 0.015, 0.010), "main", f"front{sign}{y}", "fence")
    gate = rot_y(-42)  # the gate stands open
    for y in (0.075, 0.120, 0.165):
        s.box(
            vec(-0.185, y, 0.30) + gate @ vec(0.095, 0, 0),
            (0.090, 0.012, 0.010),
            "wood",
            "gate",
            gate,
            f"bar{y}",
        )
    s.box(
        vec(-0.185, 0.120, 0.30) + gate @ vec(0.095, 0, 0.004),
        (0.100, 0.010, 0.010),
        "wood",
        "gate",
        gate @ rot_z(25),
        "brace",
    )
    for i in range(9):  # hay in a corner
        d = rot_y(40 * i) @ vec(0, 0, 0.060)
        s.ellipsoid(
            vec(0.230, 0.045, -0.170) + d, (0.055, 0.045, 0.055), "gold", "hay", group=f"hay{i % 3}"
        )
    s.ellipsoid(vec(0.230, 0.095, -0.170), (0.065, 0.050, 0.065), "gold", "hay", group="hay3")
    slab(s, -0.200, 0.040, -0.190, (0.110, 0.034, 0.045), "wood", "trough", "trough")
    slab(s, -0.200, 0.072, -0.190, (0.096, 0.006, 0.032), "water", "water", "trough")
    return {"main": "#a06c3c", "sand": "#c8a068", "water": "#5fb4e0"}


def silo(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.620, 0.170, 0.170, "main", "wall")
    for i in range(6):
        round_wall(s, 0.08 + 0.10 * i, 0.09 + 0.10 * i, 0.176, 0.176, "metal", f"hoop{i}")
    for t in np.linspace(0, 1, 10):
        a = np.pi / 2 * t
        s.ellipsoid(
            vec(0, 0.640 + 0.115 * np.sin(a), 0),
            (0.180 * np.cos(a) + 0.01, 0.022, 0.180 * np.cos(a) + 0.01),
            "roof",
            "roof",
            group="dome",
            shade=(1, 0.5, 1),
        )
    s.tube(vec(0, 0.75, 0), vec(0, 0.80, 0), 0.026, 0.018, "metal", "roof", "cap")
    for x in (-0.034, 0.034):
        s.tube(vec(x, 0.0, 0.190), vec(x, 0.660, 0.190), 0.008, 0.008, "outline", "ladder", f"rail{x}")
    for y in np.linspace(0.05, 0.62, 11):
        s.tube(
            vec(-0.034, y, 0.192),
            vec(0.034, y, 0.192),
            0.007,
            0.007,
            "outline",
            "ladder",
            f"rung{y:.2f}",
        )
    round_wall(s, 0.0, 0.300, 0.100, 0.100, "main", "small", (0.245, -0.03))
    cone(s, 0.305, 0.400, 0.112, ("roof",), "small", (0.245, -0.03))
    return {"main": "#d4d8de", "roof": "#b8483a"}


def sty(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.008, 0.02, (0.34, 0.008, 0.30), "mud", "ground", "ground")
    for x, z, w in ((0.12, 0.16, 0.11), (-0.16, 0.20, 0.08)):
        s.ellipsoid(vec(x, 0.014, z), (w, 0.012, w * 0.7), "puddle", "ground", group=f"puddle{x}")
    slab(s, -0.05, 0.110, -0.170, (0.200, 0.110, 0.100), "main", "shed")
    f = rot_x(14)
    s.box(vec(-0.05, 0.245, -0.160), (0.230, 0.016, 0.150), "roof", "roof", f, "roof")
    slab(s, -0.05, 0.085, -0.066, (0.100, 0.085, 0.006), "outline", "hole")
    for sign in (-1, 1):
        for y in (0.045, 0.095):
            slab(s, sign * 0.34, y, 0.02, (0.010, 0.014, 0.30), "wood", f"side{sign}{y}", "fence")
        for z in (-0.28, 0.02, 0.32):
            s.tube(
                vec(sign * 0.34, 0, z),
                vec(sign * 0.34, 0.130, z),
                0.018,
                0.016,
                "wood",
                "fence",
                f"post{sign}{z}",
            )
    for y in (0.045, 0.095):
        slab(s, 0, y, 0.32, (0.34, 0.014, 0.010), "wood", f"front{y}", "fence")
    s.tube(vec(0, 0, 0.32), vec(0, 0.130, 0.32), 0.018, 0.016, "wood", "fence", "mid")
    pig = vec(0.140, 0.085, 0.080)
    s.ellipsoid(pig, (0.070, 0.066, 0.095), "pig", "pig", group="pig")
    s.ellipsoid(pig + vec(0, 0.030, 0.095), (0.055, 0.052, 0.050), "pig", "pig", group="head")
    s.ellipsoid(pig + vec(0, 0.018, 0.145), (0.028, 0.022, 0.016), "snout", "pig", group="snout")
    for sign in (-1, 1):
        s.tube(
            pig + vec(sign * 0.036, 0.070, 0.090),
            pig + vec(sign * 0.052, 0.102, 0.098),
            0.018,
            0.006,
            "snout",
            "pig",
            f"ear{sign}",
        )
        s.ellipsoid(
            pig + vec(sign * 0.026, 0.046, 0.138),
            (0.009, 0.011, 0.008),
            "outline",
            "pig",
            group=f"eye{sign}",
        )
    return {
        "main": "#a5754a",
        "roof": "#7a5236",
        "mud": "#8a6242",
        "puddle": "#6a4630",
        "pig": "#eea0a0",
        "snout": "#d87a84",
    }


def kennel(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.015, 0, (0.235, 0.015, 0.255), "wood", "base")
    slab(s, 0, 0.150, 0, (0.210, 0.130, 0.230), "main", "house")
    gable(s, 0.215, 0.230, 0.280, 0.185, "roof", "main")
    slab(s, 0, 0.110, 0.236, (0.082, 0.085, 0.006), "outline", "hole")
    s.ellipsoid(vec(0, 0.195, 0.236), (0.082, 0.072, 0.006), "outline", "body", group="hole")
    s.tube(vec(-0.026, 0.335, 0.242), vec(0.026, 0.335, 0.242), 0.015, 0.015, "bone", "body", "bone")
    for x in (-0.034, 0.034):
        for y in (0.325, 0.345):
            s.ellipsoid(vec(x, y, 0.244), (0.017, 0.017, 0.012), "bone", "body", group="bone")
    s.ellipsoid(vec(0.255, 0.030, 0.270), (0.075, 0.030, 0.075), "bowl", "bowl")
    s.ellipsoid(vec(0.255, 0.056, 0.270), (0.056, 0.012, 0.056), "wood", "bowl", group="food")
    return {"main": "#c8864a", "roof": "#b8403a", "bowl": "#3f7fd0"}


# --- the town ---------------------------------------------------------------------------------------
def police_station(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.215, 0, (0.310, 0.215, 0.200), "cream", "wall")
    slab(s, 0, 0.215, 0.002, (0.314, 0.030, 0.202), "main", "band")
    flat_roof(s, 0.310, 0.200, 0.435, "main")
    windows(s, (-0.225, -0.130, 0.130, 0.225), (0.110, 0.330), 0.202)
    side_windows(s, (-0.10, 0.10), (0.110, 0.330), 0.310)
    slab(s, 0, 0.100, 0.206, (0.062, 0.100, 0.008), "main", "door")
    slab(s, 0, 0.110, 0.214, (0.044, 0.070, 0.006), "sky", "pane")
    slab(s, 0, 0.225, 0.250, (0.095, 0.012, 0.055), "main", "porch")
    badge = vec(0, 0.350, 0.212)  # a star over the door
    s.ellipsoid(badge, (0.066, 0.066, 0.010), "main", "body", group="badge")
    for a in range(0, 360, 72):
        s.tube(
            badge + vec(0, 0, 0.010),
            badge + rot_z(a) @ vec(0, 0.056, 0.010),
            0.022,
            0.005,
            "gold",
            "body",
            "star",
        )
    for x, mat in ((-0.045, "alarm"), (0.045, "main")):
        s.ellipsoid(vec(x, 0.505, 0.140), (0.034, 0.036, 0.034), mat, "roof", group=f"siren{x}")
    slab(s, 0, 0.480, 0.140, (0.090, 0.012, 0.038), "metal", "bar", "roof")
    return {"main": "#2f56a4", "cream": "#e6e2da", "sky": GLASS, "alarm": "#e03a38"}


def fire_station(s: Scene, r: random.Random) -> Colours:
    slab(s, 0.045, 0.210, 0, (0.290, 0.210, 0.210), "main", "wall")
    flat_roof(s, 0.290, 0.210, 0.430, "eye_white")
    slab(s, -0.255, 0.320, -0.02, (0.090, 0.320, 0.120), "main", "tower")
    slab(s, -0.255, 0.560, 0.102, (0.052, 0.052, 0.006), "outline", "belfry")
    s.ellipsoid(vec(-0.255, 0.560, 0.112), (0.034, 0.036, 0.018), "gold", "body", group="bell")
    slab(s, -0.255, 0.652, -0.02, (0.108, 0.014, 0.138), "eye_white", "cap", "roof")
    slab(s, 0.045, 0.345, 0.212, (0.230, 0.034, 0.010), "eye_white", "sign")
    for i in range(7):
        slab(s, -0.125 + 0.057 * i, 0.345, 0.224, (0.018, 0.020, 0.005), "main", f"letter{i}")
    for x in (-0.080, 0.170):  # two gates, one open with the engine inside
        slab(s, x, 0.140, 0.212, (0.108, 0.140, 0.006), "outline", f"gate{x}")
    for i in range(5):
        slab(s, 0.170, 0.030 + 0.050 * i, 0.218, (0.100, 0.021, 0.008), "metal", f"leaf{i}")
    slab(s, -0.080, 0.110, 0.226, (0.084, 0.068, 0.014), "engine", "engine")
    slab(s, -0.080, 0.140, 0.238, (0.068, 0.026, 0.008), "sky", "glass")
    slab(s, -0.080, 0.060, 0.240, (0.084, 0.014, 0.010), "eye_white", "bumper")
    slab(s, -0.080, 0.190, 0.226, (0.030, 0.012, 0.012), "alarm", "lamp")
    for x in (-0.135, -0.025):
        s.ellipsoid(vec(x, 0.085, 0.240), (0.014, 0.014, 0.010), "flame_core", "body", group=f"lamp{x}")
    return {"main": "#b8463a", "engine": "#e0302c", "sky": GLASS, "alarm": "#4a8af0"}


def supermarket(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.165, 0, (0.400, 0.165, 0.230), "cream", "wall")
    flat_roof(s, 0.400, 0.230, 0.335, "main")
    slab(s, 0, 0.130, 0.232, (0.350, 0.100, 0.006), "sky", "glass")
    for x in np.linspace(-0.35, 0.35, 8):
        slab(s, x, 0.130, 0.238, (0.008, 0.104, 0.006), "eye_white", f"bar{x:.2f}")
    slab(s, 0, 0.105, 0.244, (0.092, 0.105, 0.006), "eye_white", "door")
    for sign in (-1, 1):
        slab(s, sign * 0.042, 0.105, 0.250, (0.036, 0.092, 0.006), "sky", f"leaf{sign}")
    awning(s, 0.262, 0.290, 0.400, "main", "eye_white", 11)
    slab(s, 0, 0.410, 0.180, (0.200, 0.068, 0.018), "main", "board")
    cart = vec(-0.110, 0.415, 0.202)  # the sign of a basket, then its name
    s.tube(
        cart + vec(-0.045, 0.025, 0),
        cart + vec(-0.026, 0.020, 0),
        0.007,
        0.007,
        "eye_white",
        "body",
        "cart",
    )
    for y, half in ((0.018, 0.034), (0.004, 0.030), (-0.010, 0.026)):
        slab(s, cart[0] + 0.012, cart[1] + y, 0.202, (half, 0.008, 0.006), "eye_white", "cart")
    for wheel in (-0.006, 0.030):
        s.ellipsoid(
            cart + vec(wheel, -0.032, 0), (0.010, 0.010, 0.006), "eye_white", "body", group="cart"
        )
    for i in range(5):
        slab(s, -0.030 + 0.045 * i, 0.415, 0.202, (0.015, 0.024, 0.006), "eye_white", f"letter{i}")
    for i, mat in enumerate(("fruit", "gold", "leaf")):  # crates of fruit by the door
        stand = 0.190 + 0.085 * i
        slab(s, stand, 0.035, 0.330, (0.038, 0.035, 0.040), "wood", f"crate{i}", "crates")
        for k in range(4):
            s.ellipsoid(
                vec(stand - 0.018 + 0.036 * (k % 2), 0.078, 0.312 + 0.036 * (k // 2)),
                (0.020, 0.020, 0.020),
                mat,
                "crates",
                group=f"f{i}{k}",
            )
    return {"main": "#2f9a56", "cream": "#ece6d8", "sky": GLASS, "fruit": "#e0402e", "leaf": "#7fc04a"}


def factory(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.150, 0, (0.380, 0.150, 0.210), "main", "wall")
    for i in range(3):  # a roof like the teeth of a saw
        x = -0.253 + 0.253 * i
        for k in range(8):
            t = k / 7
            slab(
                s,
                x + 0.126 * t,
                0.310 + 0.105 * t,
                0,
                (0.126 * (1 - t) + 0.004, 0.008, 0.205),
                "roof",
                f"tooth{i}",
                "roof",
            )
        slab(s, x + 0.129, 0.360, 0, (0.006, 0.046, 0.180), "sky", f"light{i}", "roof")
    windows(s, (-0.300, -0.200, -0.100, 0.0), (0.175,), 0.212, "sky", (0.034, 0.046), "outline")
    side_windows(s, (-0.11, 0.0, 0.11), (0.175,), 0.380)
    slab(s, 0.220, 0.110, 0.214, (0.090, 0.110, 0.006), "metal", "gate")
    for y in (0.05, 0.10, 0.15, 0.20):
        slab(s, 0.220, y, 0.220, (0.090, 0.005, 0.005), "outline", f"slat{y}")
    for x, high in ((-0.240, 0.74), (-0.090, 0.68)):
        s.tube(vec(x, 0.25, -0.120), vec(x, high, -0.120), 0.052, 0.040, "brick", "chimney", f"stack{x}")
        for y in (high - 0.10, high - 0.02):
            round_wall(s, y, y + 0.022, 0.048, 0.048, "eye_white", f"ring{x}{y}", (x, -0.120), "chimney")
        for k in range(4):
            size = 0.044 + 0.020 * k
            s.ellipsoid(
                vec(x + 0.055 * k, high + 0.05 + 0.052 * k, -0.120),
                (size, size * 0.8, size),
                "smoke",
                "smoke",
                group=f"puff{x}{k}",
            )
    return {"main": "#8f97a8", "roof": "#5f6678", "sky": GLASS, "brick": "#b05a44", "smoke": "#c4c4cc"}


def nuclear_plant(s: Scene, r: random.Random) -> Colours:
    for x, z, k in ((-0.190, -0.09, 1.0), (0.130, -0.14, 0.92)):  # cooling towers with a waist
        for t in np.linspace(0, 1, 26):
            w = k * (0.120 + 0.062 * (1.55 * abs(t - 0.68)) ** 1.6 * (1.35 if t < 0.68 else 1.0) * 1.6)
            s.ellipsoid(
                vec(x, 0.015 + k * 0.52 * t, z),
                (w, 0.022, w),
                "main",
                "tower",
                group=f"t{x}",
                shade=(1, 0.05, 1),
            )
        top = k * 0.535
        s.ellipsoid(
            vec(x, top + 0.014, z), (0.108 * k, 0.010, 0.108 * k), "outline", "tower", group=f"mouth{x}"
        )
        for y in (0.330 * k, 0.420 * k):
            round_wall(s, y, y + 0.020, 0.134 * k, 0.133 * k, "alarm", f"band{x}{y}", (x, z), "tower")
        for i in range(5):
            size = 0.070 + 0.018 * i
            s.ellipsoid(
                vec(x + 0.040 * i, top + 0.050 + 0.055 * i, z),
                (size, size * 0.75, size),
                "steam",
                "steam",
                group=f"puff{x}{i}",
            )
    slab(s, 0.110, 0.095, 0.160, (0.230, 0.095, 0.100), "wall", "hall")
    slab(s, 0.110, 0.196, 0.160, (0.240, 0.010, 0.110), "roof", "top")
    windows(s, (-0.050, 0.030, 0.110), (0.110,), 0.262, "sky", (0.026, 0.030), "outline")
    c = vec(0.250, 0.110, 0.266)  # the sign of radiation
    s.ellipsoid(c, (0.064, 0.064, 0.008), "gold", "body", group="sign")
    for a in (0, 120, 240):
        f = rot_z(a)
        s.tube(
            c + f @ vec(0, 0.018, 0.009),
            c + f @ vec(0, 0.046, 0.009),
            0.007,
            0.020,
            "outline",
            "body",
            "sign2",
        )
    s.ellipsoid(c + vec(0, 0, 0.010), (0.011, 0.011, 0.006), "outline", "body", group="sign2")
    round_wall(s, 0.0, 0.110, 0.105, 0.105, "wall", "drum", (-0.250, 0.170))
    s.ellipsoid(vec(-0.250, 0.115, 0.170), (0.106, 0.090, 0.106), "wall", "body", group="dome")
    return {
        "main": "#d2d4d8",
        "wall": "#b0b6c0",
        "roof": "#6a7284",
        "steam": "#f0f3f8",
        "alarm": "#d8483a",
        "sky": GLASS,
    }


def train_station(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.030, 0.040, (0.420, 0.030, 0.270), "stone", "platform")
    slab(s, 0, 0.056, 0.296, (0.420, 0.006, 0.012), "gold", "line")
    slab(s, 0, 0.185, -0.070, (0.330, 0.130, 0.130), "main", "wall")
    gable(s, 0.330, 0.140, 0.315, 0.120, "roof", "main", (0, -0.070), sideways=True)
    slab(s, 0, 0.280, -0.050, (0.085, 0.230, 0.140), "main", "tower")
    gable(s, 0.090, 0.145, 0.510, 0.080, "roof", "main", (0, -0.050), tag="t")
    s.ellipsoid(vec(0, 0.440, 0.094), (0.052, 0.052, 0.008), "eye_white", "body", group="clock")
    for a, long in ((0, 0.040), (-120, 0.028)):
        s.tube(
            vec(0, 0.440, 0.104),
            vec(0, 0.440, 0.104) + rot_z(a) @ vec(0, long, 0),
            0.007,
            0.006,
            "outline",
            "body",
            "hands",
        )
    slab(s, 0, 0.140, 0.092, (0.048, 0.085, 0.006), "wood", "door")
    windows(s, (-0.260, -0.160, 0.160, 0.260), (0.170,), 0.062, "sky", (0.030, 0.044))
    slab(s, 0, 0.262, 0.140, (0.390, 0.012, 0.100), "roof", "shelter", "roof")
    pillars(s, (-0.360, -0.180, 0.180, 0.360), 0.060, 0.250, 0.215, "eye_white")
    for z in (0.370, 0.450):  # the track in front
        slab(s, 0, 0.028, z, (0.440, 0.010, 0.008), "metal", f"rail{z}", "track")
    for x in np.linspace(-0.40, 0.40, 9):
        slab(s, x, 0.010, 0.410, (0.018, 0.010, 0.072), "wood", f"tie{x:.1f}", "track")
    return {"main": "#c86e48", "roof": "#3f5a6e", "sky": GLASS}


def bus_stop(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.012, 0, (0.350, 0.012, 0.170), "stone", "ground", "ground")
    for x in (-0.300, 0.180):
        for z in (-0.130, 0.100):
            s.tube(vec(x, 0, z), vec(x, 0.480, z), 0.013, 0.013, "metal", "body", f"post{x}{z}")
    slab(s, -0.060, 0.265, -0.130, (0.235, 0.190, 0.006), "sky", "back")
    slab(s, -0.300, 0.265, -0.015, (0.006, 0.190, 0.105), "sky", "side")
    s.box(vec(-0.060, 0.495, -0.010), (0.275, 0.016, 0.165), "main", "roof", rot_x(-6), "roof")
    slab(s, -0.060, 0.140, -0.075, (0.190, 0.014, 0.046), "wood", "seat", "bench")
    for x in (-0.200, 0.080):
        slab(s, x, 0.070, -0.075, (0.012, 0.070, 0.036), "metal", f"foot{x}", "bench")
    s.tube(vec(0.300, 0, 0.060), vec(0.300, 0.560, 0.060), 0.014, 0.014, "metal", "sign", "pole")
    slab(s, 0.300, 0.560, 0.070, (0.070, 0.080, 0.010), "main", "plate", "sign")
    slab(s, 0.300, 0.575, 0.084, (0.046, 0.034, 0.005), "eye_white", "bus", "sign")
    slab(s, 0.300, 0.583, 0.090, (0.036, 0.012, 0.004), "sky", "glass", "sign")
    for x in (0.272, 0.328):
        s.ellipsoid(vec(x, 0.536, 0.086), (0.011, 0.011, 0.006), "eye_white", "sign", group="bus")
    return {"main": "#2f74c8", "sky": "#bfe2f0"}


def _columned(s: Scene, wide: float, tall: float, mat: str, columns: tuple[float, ...]) -> None:
    """The face of a bank or a museum: steps, columns and a pediment."""
    slab(s, 0, 0.040, 0, (wide + 0.02, 0.040, 0.220), "stone", "base")
    slab(s, 0, 0.080 + tall / 2, -0.030, (wide, tall / 2, 0.180), mat, "wall")
    steps(s, 0.150, 0.232, "stone")
    pillars(s, columns, 0.080, 0.080 + tall - 0.03, 0.190, "eye_white")
    slab(s, 0, 0.080 + tall, 0.015, (wide + 0.020, 0.026, 0.235), "eye_white", "beam", "roof")
    slab(s, 0, 0.175, 0.153, (0.050, 0.095, 0.006), "wood", "door")


def bank(s: Scene, r: random.Random) -> Colours:
    _columned(s, 0.300, 0.330, "main", (-0.250, -0.110, 0.110, 0.250))
    gable(s, 0.320, 0.235, 0.436, 0.130, "roof", "eye_white", (0, 0.015))
    s.ellipsoid(vec(0, 0.487, 0.250), (0.050, 0.050, 0.012), "gold", "body", group="coin")
    for y in (0.468, 0.487, 0.506):  # the sign of money
        slab(s, 0, y, 0.264, (0.020, 0.006, 0.004), "outline", "money")
    slab(s, 0, 0.487, 0.264, (0.005, 0.034, 0.005), "outline", "money")
    windows(s, (-0.180, 0.180), (0.250,), 0.153, "sky", (0.028, 0.070))
    side_windows(s, (-0.13, 0.0), (0.250,), 0.300)
    return {"main": "#ddd2b8", "roof": "#4f8f72", "sky": GLASS}


def museum(s: Scene, r: random.Random) -> Colours:
    _columned(s, 0.370, 0.280, "main", (-0.320, -0.210, -0.100, 0.100, 0.210, 0.320))
    flat_roof(s, 0.370, 0.190, 0.400, "main")
    slab(s, 0, 0.455, 0, (0.165, 0.050, 0.150), "main", "drum", "roof")
    for t in np.linspace(0, 1, 11):
        a = np.pi / 2 * t
        w = 0.145 * float(np.cos(a)) + 0.008
        s.ellipsoid(
            vec(0, 0.505 + 0.130 * np.sin(a), 0),
            (w, 0.020, w),
            "roof",
            "roof",
            group="dome",
            shade=(1, 0.5, 1),
        )
    s.tube(vec(0, 0.63, 0), vec(0, 0.70, 0), 0.014, 0.004, "gold", "roof", "tip")
    for x, mat in ((-0.265, "alarm"), (0.265, "banner")):  # banners between the columns
        slab(s, x, 0.235, 0.160, (0.032, 0.095, 0.006), mat, f"banner{x}")
    return {"main": "#d6cbb4", "roof": "#5a9a8a", "alarm": "#c83e48", "banner": "#3f68b8"}


def library(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.215, 0, (0.300, 0.215, 0.190), "main", "wall")
    gable(s, 0.310, 0.190, 0.430, 0.150, "roof", "main", sideways=True)
    windows(s, (-0.215, 0.215), (0.120, 0.320), 0.192, "flame_core", (0.044, 0.054))
    side_windows(s, (-0.09, 0.09), (0.120, 0.320), 0.300, "flame_core")
    slab(s, 0, 0.215, 0.200, (0.112, 0.215, 0.020), "eye_white", "porch")
    slab(s, 0, 0.120, 0.222, (0.056, 0.120, 0.006), "wood", "door")
    s.tube(vec(0, 0.02, 0.228), vec(0, 0.235, 0.228), 0.004, 0.004, "outline", "body", "gap")
    gable(s, 0.120, 0.060, 0.430, 0.090, "roof", "eye_white", (0, 0.165), tag="p")
    for sign in (-1, 1):  # an open book over the door
        f = rot_z(sign * 10)
        s.box(vec(sign * 0.042, 0.335, 0.228), (0.042, 0.034, 0.008), "book", "body", f, f"cover{sign}")
        s.box(vec(sign * 0.040, 0.340, 0.238), (0.036, 0.028, 0.006), "bone", "body", f, f"page{sign}")
    steps(s, 0.100, 0.250, "stone", 2)
    return {"main": "#a8583e", "roof": "#4a4460", "book": "#2f6fb0"}


def hotel(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.340, 0, (0.250, 0.340, 0.180), "main", "wall")
    flat_roof(s, 0.250, 0.180, 0.690, "eye_white")
    rows = (0.225, 0.340, 0.455, 0.570)
    windows(s, (-0.185, -0.092, 0.092, 0.185), rows, 0.182, "sky", (0.026, 0.034))
    side_windows(s, (-0.09, 0.09), rows, 0.250)
    for y in rows:  # little balconies in the middle
        slab(s, 0, y, 0.184, (0.030, 0.042, 0.006), "flame_core", f"door{y}")
        slab(s, 0, y - 0.034, 0.205, (0.050, 0.018, 0.024), "eye_white", f"rail{y}")
    awning(s, 0.145, 0.240, 0.110, "alarm", "gold", 5)
    slab(s, 0, 0.062, 0.186, (0.075, 0.062, 0.006), "wood", "entry")
    for x in (-0.036, 0.036):
        slab(s, x, 0.062, 0.192, (0.030, 0.052, 0.005), "sky", f"leaf{x}")
    slab(s, 0, 0.775, 0.120, (0.170, 0.050, 0.014), "alarm", "board", "roof")
    for i in range(5):
        slab(
            s,
            -0.116 + 0.058 * i,
            0.775,
            0.138,
            (0.018, 0.028, 0.005),
            "flame_core",
            f"letter{i}",
            "roof",
        )
    slab(s, 0, 0.004, 0.300, (0.052, 0.004, 0.100), "alarm", "carpet", "ground")
    return {"main": "#d8b078", "alarm": "#b8303e", "sky": GLASS}


def restaurant(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.165, 0, (0.300, 0.165, 0.190), "cream", "wall")
    gable(s, 0.310, 0.200, 0.330, 0.140, "roof", "cream", sideways=True)
    windows(s, (-0.190,), (0.155,), 0.192, "flame_core", (0.076, 0.060))
    slab(s, 0.055, 0.105, 0.194, (0.052, 0.105, 0.006), "wood", "door")
    slab(s, 0.055, 0.135, 0.200, (0.032, 0.046, 0.005), "flame_core", "pane")
    windows(s, (0.205,), (0.155,), 0.192, "flame_core", (0.052, 0.060))
    awning(s, 0.268, 0.240, 0.300, "main", "eye_white", 9)
    c = vec(0, 0.440, 0.170)  # a plate between a fork and a knife
    slab(s, 0, 0.440, 0.160, (0.150, 0.066, 0.012), "main", "board", "roof")
    s.ellipsoid(c + vec(0, 0, 0.006), (0.048, 0.048, 0.008), "eye_white", "roof", group="plate")
    s.ellipsoid(c + vec(0, 0, 0.012), (0.030, 0.030, 0.006), "metal", "roof", group="dish")
    for x in (-0.095, 0.095):
        s.tube(
            c + vec(x, -0.045, 0.006),
            c + vec(x, 0.045, 0.006),
            0.008,
            0.012 if x > 0 else 0.008,
            "eye_white",
            "roof",
            f"tool{x}",
        )
    for k in (-0.014, 0.0, 0.014):
        s.tube(
            c + vec(-0.095 + k, 0.015, 0.008),
            c + vec(-0.095 + k, 0.050, 0.008),
            0.005,
            0.005,
            "eye_white",
            "roof",
            "tool-0.095",
        )
    for x in (-0.180, 0.220):  # tables outside
        s.tube(vec(x, 0, 0.350), vec(x, 0.090, 0.350), 0.012, 0.012, "wood", "tables", f"leg{x}")
        s.ellipsoid(vec(x, 0.098, 0.350), (0.070, 0.012, 0.070), "main", "tables", group=f"top{x}")
        s.ellipsoid(vec(x, 0.112, 0.350), (0.024, 0.010, 0.024), "eye_white", "tables", group=f"cup{x}")
    return {"main": "#c83e36", "cream": "#f0dfbc", "roof": "#7a4a3a"}


def snack_bar(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.150, 0, (0.270, 0.150, 0.180), "cream", "wall")
    slab(s, 0, 0.040, 0.004, (0.274, 0.040, 0.182), "main", "band")
    flat_roof(s, 0.270, 0.180, 0.305, "main")
    slab(s, -0.075, 0.170, 0.184, (0.160, 0.070, 0.006), "outline", "hatch")
    slab(s, -0.075, 0.180, 0.188, (0.148, 0.056, 0.005), "flame_core", "inside")
    slab(s, -0.075, 0.098, 0.215, (0.170, 0.012, 0.036), "eye_white", "counter")
    slab(s, 0.180, 0.105, 0.186, (0.048, 0.105, 0.006), "main", "door")
    slab(s, 0.180, 0.140, 0.192, (0.032, 0.040, 0.005), "sky", "pane")
    awning(s, 0.262, 0.235, 0.240, "main", "gold", 8)
    c = vec(0, 0.370, 0.060)  # a burger on the roof
    s.ellipsoid(c, (0.115, 0.032, 0.115), "bun", "roof", group="low")
    s.ellipsoid(c + vec(0, 0.034, 0), (0.122, 0.022, 0.122), "meat", "roof", group="meat")
    s.box(c + vec(0, 0.054, 0), (0.095, 0.006, 0.095), "gold", "roof", rot_y(45), "cheese")
    s.ellipsoid(c + vec(0, 0.066, 0), (0.126, 0.014, 0.126), "leaf", "roof", group="leaf")
    s.ellipsoid(c + vec(0, 0.080, 0), (0.116, 0.068, 0.116), "bun", "roof", group="bun")
    for i, (_, at) in enumerate(spin(7, 0.066)):
        s.ellipsoid(c + at + vec(0, 0.137, 0), (0.010, 0.007, 0.010), "bone", "roof", group=f"seed{i}")
    for x in (-0.180, -0.075, 0.030):
        s.tube(vec(x, 0, 0.310), vec(x, 0.060, 0.310), 0.010, 0.010, "metal", "stools", f"leg{x}")
        s.ellipsoid(vec(x, 0.070, 0.310), (0.034, 0.014, 0.034), "main", "stools", group=f"seat{x}")
    return {
        "main": "#d8402e",
        "cream": "#f4e6c4",
        "bun": "#dd9444",
        "meat": "#6a3a28",
        "leaf": "#6cb044",
        "sky": GLASS,
    }


def cinema(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.235, 0, (0.300, 0.235, 0.190), "main", "wall")
    flat_roof(s, 0.300, 0.190, 0.475, "gold")
    slab(s, 0, 0.265, 0.250, (0.270, 0.046, 0.070), "eye_white", "marquee")
    for i, half in enumerate((0.040, 0.060, 0.034, 0.050)):
        slab(s, -0.190 + 0.125 * i, 0.265, 0.324, (half, 0.014, 0.004), "outline", f"title{i}")
    for i in range(12):  # bulbs along its edge
        for y in (0.224, 0.306):
            s.ellipsoid(
                vec(-0.253 + 0.046 * i, y, 0.322),
                (0.012, 0.012, 0.010),
                "flame_core",
                "body",
                group=f"bulb{i % 2}",
            )
    slab(s, 0, 0.480, 0.205, (0.052, 0.155, 0.022), "alarm", "tower")
    for i in range(5):
        slab(s, 0, 0.590 - 0.055 * i, 0.229, (0.026, 0.017, 0.005), "flame_core", f"letter{i}")
    for x in (-0.120, 0.0, 0.120):
        slab(s, x, 0.095, 0.194, (0.052, 0.095, 0.006), "gold", f"frame{x}")
        slab(s, x, 0.095, 0.200, (0.042, 0.085, 0.005), "sky", f"door{x}")
    for x, mat in ((-0.236, "banner"), (0.236, "leaf")):  # posters
        slab(s, x, 0.110, 0.194, (0.044, 0.068, 0.006), "eye_white", f"rim{x}")
        slab(s, x, 0.110, 0.200, (0.036, 0.058, 0.005), mat, f"poster{x}")
        s.ellipsoid(vec(x, 0.120, 0.206), (0.018, 0.022, 0.005), "cream", "body", group=f"star{x}")
    return {
        "main": "#7a3050",
        "alarm": "#c8303a",
        "sky": "#6fa8c8",
        "banner": "#2f4f9a",
        "leaf": "#3f8a5a",
        "cream": "#f0c8a0",
    }


def theatre(s: Scene, r: random.Random) -> Colours:
    _columned(s, 0.310, 0.320, "main", (-0.265, -0.135, 0.135, 0.265))
    gable(s, 0.330, 0.235, 0.426, 0.110, "roof", "eye_white", (0, 0.015))
    slab(s, 0, 0.250, 0.158, (0.300, 0.150, 0.004), "alarm", "drape")
    slab(s, 0, 0.180, 0.164, (0.056, 0.100, 0.005), "outline", "door2")
    for sign in (-1, 1):  # the two masks, one glad and one sad
        c = vec(sign * 0.045, 0.462 - 0.006 * sign, 0.254)
        s.ellipsoid(
            c, (0.036, 0.040, 0.012), "gold" if sign < 0 else "eye_white", "body", group=f"mask{sign}"
        )
        for x in (-0.013, 0.013):
            s.ellipsoid(
                c + vec(x, 0.010, 0.012), (0.007, 0.007, 0.004), "outline", "body", group=f"face{sign}"
            )
            s.ellipsoid(
                c + vec(x * 0.9, -0.012 + sign * -0.005, 0.012),
                (0.008, 0.005, 0.004),
                "outline",
                "body",
                group=f"face{sign}",
            )
        s.ellipsoid(
            c + vec(0, -0.016 + sign * 0.004, 0.012),
            (0.008, 0.005, 0.004),
            "outline",
            "body",
            group=f"face{sign}",
        )
    return {"main": "#c8a878", "roof": "#8a3a4a", "alarm": "#a82838"}


def city_hall(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.190, 0, (0.390, 0.190, 0.170), "main", "wall")
    gable(s, 0.400, 0.180, 0.380, 0.110, "roof", "main", sideways=True)
    windows(
        s, (-0.330, -0.240, -0.150, 0.150, 0.240, 0.330), (0.100, 0.275), 0.172, "sky", (0.024, 0.038)
    )
    side_windows(s, (-0.08, 0.08), (0.100, 0.275), 0.390)
    slab(s, 0, 0.205, 0.180, (0.095, 0.205, 0.030), "eye_white", "porch")
    slab(s, 0, 0.100, 0.212, (0.044, 0.100, 0.006), "wood", "door")
    slab(s, 0, 0.240, 0.235, (0.080, 0.022, 0.030), "eye_white", "balcony")
    slab(s, 0, 0.540, 0.060, (0.080, 0.155, 0.080), "main", "tower")
    for turn in (0, 90, 180, 270):
        f = rot_y(turn)
        c = vec(0, 0.610, 0.060) + f @ vec(0, 0, 0.082)
        s.ellipsoid(c, (0.050, 0.050, 0.008), "eye_white", "body", f, f"clock{turn}")
        s.tube(
            c + f @ vec(0, 0, 0.010),
            c + f @ vec(0, 0.036, 0.010),
            0.006,
            0.006,
            "outline",
            "body",
            f"hand{turn}",
        )
        s.tube(
            c + f @ vec(0, 0, 0.010),
            c + f @ vec(0.026, 0, 0.010),
            0.006,
            0.006,
            "outline",
            "body",
            f"hand{turn}",
        )
    for t in np.linspace(0, 1, 11):
        w = 0.096 * (1 - t) + 0.004
        slab(s, 0, 0.705 + 0.130 * t, 0.060, (w, 0.010, w), "roof", "spire", "roof")
    s.tube(vec(0, 0.82, 0.060), vec(0, 0.950, 0.060), 0.007, 0.007, "metal", "roof", "pole")
    slab(s, 0.052, 0.915, 0.060, (0.046, 0.028, 0.004), "leaf", "flag", "roof")
    s.ellipsoid(vec(0.052, 0.915, 0.066), (0.020, 0.018, 0.004), "gold", "roof", group="mark")
    return {"main": "#e4d4b4", "roof": "#4a6a8a", "sky": GLASS, "leaf": "#2f9a56"}


def _bowl(
    s: Scene, wide: float, deep: float, field: str, mats: tuple[str, ...], tiers: int, rise: float
) -> None:
    """Stands in an oval round a field."""
    for i in range(tiers):
        k = 0.62 + 0.38 * (i + 1) / tiers
        for a in np.linspace(0, 360, 56, endpoint=False):
            way = np.radians(a)
            at = vec(wide * k * np.sin(way), rise * (i + 1) / 2, deep * k * np.cos(way))
            half = wide * 0.085
            s.box(
                at,
                (half, rise * (i + 1) / 2, wide * 0.045),
                mats[(int(a // 40) + i) % len(mats)],
                "stands",
                rot_y(float(a)),
                f"tier{i}{int(a // 40)}",
            )
    s.ellipsoid(vec(0, 0.016, 0), (wide * 0.64, 0.012, deep * 0.64), field, "field")


def stadium(s: Scene, r: random.Random) -> Colours:
    _bowl(s, 0.46, 0.36, "grass", ("main", "eye_white", "alarm"), 4, 0.046)
    for sign in (-1, 1):  # the lines of a pitch
        slab(s, sign * 0.215, 0.030, 0, (0.005, 0.003, 0.110), "eye_white", f"goal{sign}", "field")
        slab(s, 0, 0.030, sign * 0.150, (0.180, 0.003, 0.005), "eye_white", f"side{sign}", "field")
    slab(s, 0, 0.030, 0, (0.005, 0.003, 0.150), "eye_white", "half", "field")
    for _, at in spin(18, 0.056):
        s.ellipsoid(at + vec(0, 0.031, 0), (0.010, 0.003, 0.010), "eye_white", "field", group="circle")
    for x in (-0.40, 0.40):
        for z in (-0.29, 0.29):
            s.tube(vec(x, 0.05, z), vec(x, 0.480, z), 0.011, 0.010, "metal", "lights", f"mast{x}{z}")
            f = rot_y(-40 if (x > 0) == (z > 0) else 40)
            s.box(vec(x, 0.500, z), (0.058, 0.034, 0.012), "flame_core", "lights", f, f"lamp{x}{z}")
    return {"main": "#3f74c0", "alarm": "#d8483e", "grass": "#5aa848"}


def arena(s: Scene, r: random.Random) -> Colours:
    _bowl(s, 0.44, 0.44, "sand", ("main",), 4, 0.052)
    for a, at in spin(18, 0.462):  # arches all round, like the one in Rome
        f = rot_y(a)
        for y in (0.055, 0.150):
            s.box(
                at + vec(0, y, 0) + f @ vec(0, 0, 0.004),
                (0.036, 0.030, 0.006),
                "outline",
                "stands",
                f,
                f"arch{a}{y}",
            )
            s.ellipsoid(
                at + vec(0, y + 0.030, 0) + f @ vec(0, 0, 0.004),
                (0.036, 0.022, 0.006),
                "outline",
                "stands",
                f,
                f"arch{a}{y}",
            )
        if int(a) % 40 == 0:
            s.tube(
                at * 0.97 + vec(0, 0.20, 0),
                at * 0.97 + vec(0, 0.330, 0),
                0.007,
                0.007,
                "wood",
                "flags",
                f"pole{a}",
            )
            s.box(
                at * 0.97 + vec(0.038, 0.305, 0),
                (0.034, 0.022, 0.004),
                "alarm",
                "flags",
                group=f"flag{a}",
            )
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.05, 0.035, -0.07),
            vec(-sign * 0.05, 0.035, 0.07),
            0.009,
            0.004,
            "metal",
            "field",
            f"sword{sign}",
        )
    return {"main": "#d2b080", "sand": "#ecd49a", "alarm": "#c8303a"}


def circus_tent(s: Scene, r: random.Random) -> Colours:
    for i in range(20):  # the wall in stripes
        a = 18 * i
        f = rot_y(a)
        mat = "eye_white" if i % 2 else "main"
        s.box(f @ vec(0, 0.115, 0.350), (0.060, 0.115, 0.012), mat, "wall", f, f"stripe{i}")
        rows = 15
        for k, t in enumerate(np.linspace(0, 1, rows)):  # and the roof, that sags like cloth
            radius = 0.385 * (1 - t) + 0.012
            y = 0.225 + 0.400 * t**1.45
            s.box(
                f @ vec(0, y, radius * 0.96),
                (radius * 0.165 + 0.004, 0.022, 0.024),
                mat,
                "roof",
                f @ rot_x(-38),
                f"cloth{i}",
            )
            if k == 0:
                s.ellipsoid(
                    f @ vec(0, 0.212, radius + 0.010),
                    (0.056, 0.030, 0.012),
                    "gold" if i % 2 else mat,
                    "roof",
                    f,
                    f"fringe{i}",
                )
    slab(s, 0, 0.095, 0.362, (0.066, 0.095, 0.010), "outline", "door")
    for sign in (-1, 1):
        s.box(
            vec(sign * 0.072, 0.095, 0.374),
            (0.026, 0.100, 0.010),
            "gold",
            "wall",
            rot_z(-sign * 12),
            f"flap{sign}",
        )
    s.tube(vec(0, 0.60, 0), vec(0, 0.760, 0), 0.010, 0.008, "wood", "flag", "pole")
    for t in np.linspace(0, 1, 7):
        slab(
            s,
            0.012 + 0.110 * t,
            0.735,
            0,
            (0.010, 0.034 * (1 - t) + 0.004, 0.004),
            "banner",
            "flag",
            "flag",
        )
    return {"main": "#d83a34", "banner": "#3f74d0"}


def bandstand(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.080, 0.290, 0.290, "stone", "base")
    s.ellipsoid(vec(0, 0.092, 0), (0.280, 0.010, 0.280), "wood", "body", group="floor")
    around = spin(8, 0.250, 22.5)
    for i, (a, at) in enumerate(around):
        s.tube(
            at + vec(0, 0.09, 0), at + vec(0, 0.420, 0), 0.015, 0.015, "eye_white", "posts", f"post{a}"
        )
        after = around[(i + 1) % 8][1]
        if i == 7:
            continue  # the way in, at the front
        for y in (0.115, 0.175):
            s.tube(
                at + vec(0, y, 0),
                after + vec(0, y, 0),
                0.009,
                0.009,
                "eye_white",
                "posts",
                f"rail{i}{y}",
            )
        for t in (0.25, 0.5, 0.75):
            foot = at + (after - at) * t
            s.tube(
                foot + vec(0, 0.11, 0),
                foot + vec(0, 0.175, 0),
                0.007,
                0.007,
                "eye_white",
                "posts",
                f"bar{i}{t}",
            )
    cone(s, 0.420, 0.640, 0.330, ("main",), "roof")
    for a, at in spin(8, 1.0, 22.5):
        s.tube(at * 0.325 + vec(0, 0.428, 0), vec(0, 0.655, 0), 0.012, 0.010, "gold", "roof", f"rib{a}")
    s.ellipsoid(vec(0, 0.680, 0), (0.030, 0.034, 0.030), "gold", "roof", group="ball")
    steps(s, 0.075, 0.300, "stone")
    return {"main": "#3f8f8a"}


def garage(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.170, 0, (0.320, 0.170, 0.210), "main", "wall")
    flat_roof(s, 0.320, 0.210, 0.345, "roof")
    slab(s, -0.090, 0.125, 0.212, (0.180, 0.125, 0.006), "outline", "bay")
    for i in range(2):
        slab(s, -0.090, 0.228 - 0.036 * i, 0.220, (0.172, 0.015, 0.006), "metal", f"leaf{i}")
    slab(s, -0.090, 0.075, 0.232, (0.100, 0.036, 0.020), "alarm", "car")
    slab(s, -0.090, 0.120, 0.226, (0.072, 0.026, 0.014), "sky", "glass")
    for x in (-0.165, -0.015):
        s.ellipsoid(vec(x, 0.076, 0.252), (0.015, 0.015, 0.008), "flame_core", "body", group=f"lamp{x}")
        slab(s, x, 0.026, 0.232, (0.020, 0.026, 0.016), "tyre", f"tyre{x}")
    slab(s, 0.200, 0.105, 0.214, (0.054, 0.105, 0.006), "wood", "door")
    slab(s, 0.200, 0.140, 0.220, (0.034, 0.038, 0.005), "sky", "pane")
    slab(s, 0, 0.420, 0.190, (0.190, 0.060, 0.014), "alarm", "board", "roof")
    s.tube(
        vec(-0.105, 0.420, 0.208), vec(0.105, 0.420, 0.208), 0.012, 0.012, "eye_white", "roof", "wrench"
    )
    for x in (-0.115, 0.115):
        for a in (-40, 40):
            f = rot_z((90 if x > 0 else -90) + a)
            s.tube(
                vec(x, 0.420, 0.208),
                vec(x, 0.420, 0.208) + f @ vec(0, -0.040, 0),
                0.012,
                0.010,
                "eye_white",
                "roof",
                "wrench",
            )
    for i in range(3):  # a pile of tyres
        s.ellipsoid(
            vec(0.320, 0.030 + 0.048 * i, 0.300), (0.076, 0.026, 0.076), "tyre", "tyres", group=f"t{i}"
        )
    s.ellipsoid(vec(0.320, 0.150, 0.300), (0.034, 0.010, 0.034), "outline", "tyres", group="hole")
    return {"main": "#c4c8ce", "roof": "#5a6274", "alarm": "#d8483a", "sky": GLASS}


def airport(s: Scene, r: random.Random) -> Colours:
    slab(s, 0.060, 0.115, -0.020, (0.340, 0.115, 0.160), "eye_white", "hall")
    slab(s, 0.060, 0.120, 0.142, (0.320, 0.076, 0.006), "sky", "glass")
    for x in np.linspace(-0.24, 0.36, 8):
        slab(s, x, 0.120, 0.148, (0.006, 0.080, 0.005), "eye_white", f"bar{x:.2f}")
    for t in np.linspace(-1, 1, 17):  # a roof in a long wave
        slab(
            s,
            0.060 + 0.360 * t,
            0.250 + 0.030 * np.cos(2.2 * t),
            0,
            (0.026, 0.012, 0.200),
            "main",
            "wave",
            "roof",
        )
    slab(s, 0.060, 0.080, 0.152, (0.050, 0.080, 0.006), "outline", "door")
    s.tube(vec(-0.330, 0, 0.020), vec(-0.330, 0.500, 0.020), 0.050, 0.040, "cream", "tower", "stem")
    round_wall(s, 0.480, 0.510, 0.070, 0.106, "cream", "cup", (-0.330, 0.020), "tower")
    round_wall(s, 0.515, 0.590, 0.108, 0.118, "sky", "cab", (-0.330, 0.020), "tower")
    round_wall(s, 0.595, 0.625, 0.126, 0.110, "main", "lid", (-0.330, 0.020), "tower")
    s.tube(vec(-0.330, 0.63, 0.020), vec(-0.330, 0.740, 0.020), 0.009, 0.006, "alarm", "tower", "mast")
    slab(s, 0, 0.006, 0.340, (0.440, 0.006, 0.105), "tyre", "runway", "ground")
    for x in np.linspace(-0.36, 0.36, 6):
        slab(s, x, 0.014, 0.340, (0.036, 0.003, 0.008), "eye_white", f"dash{x:.2f}", "ground")
    c = vec(0.140, 0.060, 0.340)  # a plane on the runway
    s.tube(c + vec(-0.110, 0, 0), c + vec(0.100, 0.006, 0), 0.030, 0.024, "eye_white", "plane", "body")
    s.box(c + vec(0, -0.004, 0), (0.030, 0.006, 0.110), "metal", "plane", rot_y(0), "wing")
    s.box(c + vec(0.100, 0.045, 0), (0.020, 0.034, 0.006), "alarm", "plane", rot_z(-20), "fin")
    s.ellipsoid(c + vec(-0.118, 0.012, 0), (0.016, 0.012, 0.018), "sky", "plane", group="nose")
    return {"main": "#3f7fc0", "sky": GLASS, "cream": "#d8dce2", "alarm": "#d8403a"}


def hangar(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 25):  # a round roof down to the ground
        a = np.radians(88 * t)
        f = rot_z(-88 * t)
        s.box(
            vec(0.330 * np.sin(a), 0.020 + 0.330 * np.cos(a), -0.020),
            (0.026, 0.012, 0.300),
            "main",
            "roof",
            f,
            f"rib{int((t + 1) * 6) % 2}",
        )
        s.box(
            vec(0.310 * np.sin(a) / 2, 0.010 + 0.155 * np.cos(a), 0.270),
            (0.155 * abs(np.sin(a)) + 0.004, 0.155 * np.cos(a) + 0.004, 0.004),
            "outline",
            "body",
            group="dark",
        )
    for sign in (-1, 1):  # the doors slid apart
        slab(s, sign * 0.250, 0.110, 0.284, (0.056, 0.110, 0.008), "metal", f"door{sign}")
        for y in (0.06, 0.12, 0.18):
            slab(s, sign * 0.250, y, 0.293, (0.056, 0.004, 0.004), "outline", f"line{sign}{y}")
    c = vec(0, 0.095, 0.300)  # the nose of the plane that waits inside
    s.ellipsoid(c, (0.056, 0.056, 0.110), "alarm", "plane", group="nose")
    slab(s, 0, 0.085, 0.262, (0.180, 0.010, 0.030), "alarm", "wing", "plane")
    s.ellipsoid(c + vec(0, 0.045, 0.010), (0.030, 0.026, 0.050), "sky", "plane", group="glass")
    for a in (35, 155, 275):
        s.tube(
            c + vec(0, 0, 0.115),
            c + rot_z(a) @ vec(0, 0.076, 0.115),
            0.009,
            0.013,
            "outline",
            "plane",
            f"blade{a}",
        )
    s.ellipsoid(c + vec(0, 0, 0.115), (0.018, 0.018, 0.018), "gold", "plane", group="hub")
    slab(s, 0, 0.375, 0.280, (0.072, 0.024, 0.010), "gold", "plate")
    return {"main": "#8fa0a8", "sky": GLASS, "alarm": "#d8483a"}


def tavern(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.105, 0, (0.270, 0.105, 0.190), "stone", "low")
    slab(s, 0, 0.295, 0.010, (0.290, 0.090, 0.205), "main", "high")  # the upper floor sticks out
    gable(s, 0.295, 0.205, 0.385, 0.185, "roof", "main", (0, 0.010), sideways=True)
    for x in (-0.285, -0.145, 0.0, 0.145, 0.285):  # beams
        slab(s, x, 0.295, 0.217, (0.012, 0.092, 0.006), "wood", f"beam{x}")
    for y in (0.208, 0.382):
        slab(s, 0, y, 0.217, (0.292, 0.012, 0.007), "wood", f"sill{y}")
    windows(s, (-0.215, 0.215), (0.300,), 0.217, "flame_core", (0.030, 0.036), "wood")
    windows(s, (-0.170,), (0.115,), 0.192, "flame_core", (0.052, 0.038), "wood")
    slab(s, 0.060, 0.088, 0.194, (0.052, 0.088, 0.006), "wood", "door")
    s.ellipsoid(vec(0.060, 0.165, 0.194), (0.052, 0.034, 0.006), "wood", "body", group="door")
    s.ellipsoid(vec(0.090, 0.090, 0.204), (0.009, 0.009, 0.006), "gold", "body", group="knob")
    s.tube(vec(0.185, 0.205, 0.200), vec(0.185, 0.205, 0.330), 0.009, 0.009, "outline", "sign", "arm")
    c = vec(0.185, 0.135, 0.290)  # the sign of a mug of beer
    s.box(c, (0.052, 0.052, 0.010), "wood", "sign", group="plate")
    slab(s, c[0] - 0.006, c[1] - 0.008, c[2] + 0.014, (0.022, 0.028, 0.006), "gold", "mug", "sign")
    s.ellipsoid(c + vec(-0.006, 0.026, 0.014), (0.028, 0.012, 0.008), "eye_white", "sign", group="foam")
    s.tube(vec(-0.190, 0.44, -0.060), vec(-0.190, 0.660, -0.060), 0.040, 0.036, "stone", "chimney")
    for k in range(3):
        s.ellipsoid(
            vec(-0.190 + 0.03 * k, 0.70 + 0.05 * k, -0.060),
            (0.034 + 0.012 * k,) * 3,
            "smoke",
            "smoke",
            group=f"puff{k}",
        )
    for t in np.linspace(0, 1, 9):  # a barrel by the wall
        w = 0.046 + 0.014 * np.sin(np.pi * t)
        s.ellipsoid(
            vec(-0.040, 0.010 + 0.120 * t, 0.262),
            (w, 0.012, w),
            "wood",
            "barrel",
            group="metal" if t in (0.25, 0.75) else "staves",
        )
    return {"main": "#ecd9b0", "roof": "#8f4a34", "smoke": "#d4d2d8"}


def smithy(s: Scene, r: random.Random) -> Colours:
    slab(s, -0.110, 0.140, -0.050, (0.180, 0.140, 0.160), "stone", "house")
    gable(s, 0.200, 0.170, 0.280, 0.150, "roof", "stone", (-0.110, -0.050))
    slab(s, -0.110, 0.095, 0.112, (0.052, 0.095, 0.006), "wood", "door")
    f = rot_z(-10)
    s.box(vec(0.205, 0.300, -0.020), (0.155, 0.014, 0.200), "roof", "roof", f, "lean")  # an open shed
    for z in (-0.190, 0.150):
        s.tube(vec(0.335, 0, z), vec(0.335, 0.280, z), 0.016, 0.016, "wood", "posts", f"post{z}")
    slab(s, 0.195, 0.075, -0.130, (0.090, 0.075, 0.060), "brick", "forge")
    s.tube(vec(0.195, 0.14, -0.150), vec(0.195, 0.540, -0.150), 0.044, 0.034, "brick", "chimney")
    s.ellipsoid(vec(0.195, 0.160, -0.100), (0.066, 0.024, 0.040), "flame", "fire", group="coal")
    s.tube(
        vec(0.195, 0.165, -0.085),
        vec(0.195, 0.235, -0.085),
        0.034,
        0.008,
        "flame_core",
        "fire",
        "tongue",
    )
    s.tube(vec(0.190, 0, 0.180), vec(0.190, 0.070, 0.180), 0.050, 0.046, "wood", "anvil", "stump")
    slab(s, 0.190, 0.090, 0.180, (0.036, 0.022, 0.028), "gunmetal", "waist", "anvil")
    slab(s, 0.190, 0.122, 0.180, (0.070, 0.018, 0.034), "gunmetal", "anvil", "anvil")
    s.tube(vec(0.255, 0.122, 0.180), vec(0.320, 0.130, 0.180), 0.018, 0.005, "gunmetal", "anvil", "beak")
    s.tube(vec(0.150, 0.150, 0.180), vec(0.225, 0.156, 0.210), 0.010, 0.012, "flame", "anvil", "blade")
    c = vec(-0.110, 0.330, 0.128)  # crossed hammers over the door
    for sign in (-1, 1):
        g = rot_z(sign * 42)
        s.tube(
            c + g @ vec(0, -0.045, 0),
            c + g @ vec(0, 0.040, 0),
            0.007,
            0.007,
            "wood",
            "sign",
            f"handle{sign}",
        )
        s.box(c + g @ vec(0, 0.045, 0.002), (0.026, 0.013, 0.010), "metal", "sign", g, f"hammer{sign}")
    return {"main": "#8d8f9c", "roof": "#6a4436", "brick": "#a4523e"}


def haunted_house(s: Scene, r: random.Random) -> Colours:
    f = rot_z(3)  # nothing in it is quite straight
    s.box(vec(0, 0.170, 0), (0.250, 0.170, 0.180), "main", "body", f, "house")
    for y in (0.07, 0.13, 0.19, 0.25):
        s.box(vec(0, y, 0.181), (0.250, 0.004, 0.004), "outline", "body", f, f"plank{y}")
    gable(s, 0.255, 0.185, 0.335, 0.185, "roof", "main", sideways=True)
    s.box(vec(0.200, 0.330, 0.100), (0.095, 0.330, 0.095), "main", "tower", rot_z(-3), "tower")
    for t in np.linspace(0, 1, 13):  # a bent, pointed roof
        w = 0.132 * (1 - t) + 0.005
        slab(s, 0.222 + 0.050 * t * t, 0.665 + 0.260 * t, 0.100, (w, 0.012, w), "roof", "hat", "roof")
    for x, y, z in ((0.215, 0.520, 0.198), (0.200, 0.330, 0.198), (-0.140, 0.235, 0.186)):
        slab(s, x, y, z, (0.036, 0.046, 0.006), "outline", f"frame{x}{y}")
        slab(s, x, y, z + 0.006, (0.027, 0.037, 0.005), "light", f"glow{x}{y}")
        slab(s, x, y, z + 0.012, (0.004, 0.038, 0.004), "outline", f"cross{x}{y}")
    slab(s, -0.010, 0.090, 0.190, (0.052, 0.090, 0.006), "outline", "door")
    s.box(vec(-0.150, 0.095, 0.196), (0.062, 0.012, 0.006), "wood", "body", rot_z(18), "board1")
    s.box(vec(-0.150, 0.095, 0.200), (0.062, 0.012, 0.006), "wood", "body", rot_z(-22), "board2")
    s.tube(vec(-0.300, 0, 0.170), vec(-0.330, 0.270, 0.170), 0.026, 0.014, "bark", "tree", "trunk")
    for a, b in (
        ((-0.325, 0.20), (-0.420, 0.340)),
        ((-0.328, 0.25), (-0.270, 0.400)),
        ((-0.390, 0.30), (-0.440, 0.290)),
        ((-0.300, 0.330), (-0.250, 0.340)),
    ):
        s.tube(vec(a[0], a[1], 0.170), vec(b[0], b[1], 0.170), 0.012, 0.005, "bark", "tree", "twigs")
    for x, y in ((-0.180, 0.620), (-0.050, 0.720)):  # bats
        s.ellipsoid(vec(x, y, 0.10), (0.016, 0.020, 0.014), "outline", "bats", group=f"bat{x}")
        for sign in (-1, 1):
            s.tube(
                vec(x, y, 0.10),
                vec(x + sign * 0.060, y + 0.024, 0.10),
                0.013,
                0.005,
                "outline",
                "bats",
                f"bat{x}",
            )
    return {"main": "#6a5c7c", "roof": "#3c3454", "light": "#c8f05a", "bark": "#4a3a40"}


def mansion(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.200, -0.030, (0.400, 0.200, 0.160), "main", "wall")
    gable(s, 0.410, 0.170, 0.400, 0.150, "roof", "main", (0, -0.030), sideways=True)
    for sign in (-1, 1):  # a wing on each side
        x = sign * 0.310
        slab(s, x, 0.200, 0.060, (0.100, 0.200, 0.180), "main", f"wing{sign}")
        gable(s, 0.108, 0.180, 0.400, 0.120, "roof", "main", (x, 0.060), tag=str(sign))
        windows(s, (x - 0.044, x + 0.044), (0.110, 0.290), 0.242, "sky", (0.022, 0.040))
        s.tube(
            vec(sign * 0.190, 0.45, -0.080),
            vec(sign * 0.190, 0.640, -0.080),
            0.032,
            0.030,
            "brick",
            "chimney",
            f"stack{sign}",
        )
        for z in (0.330, 0.400):
            s.ellipsoid(
                vec(sign * 0.130, 0.050, z),
                (0.046, 0.052, 0.040),
                "leaf",
                "garden",
                group=f"hedge{sign}{z}",
            )
    pillars(s, (-0.130, -0.050, 0.050, 0.130), 0.030, 0.340, 0.215, "eye_white")
    slab(s, 0, 0.352, 0.180, (0.165, 0.016, 0.066), "eye_white", "beam")
    gable(s, 0.160, 0.060, 0.366, 0.080, "roof", "eye_white", (0, 0.185), tag="p")
    slab(s, 0, 0.110, 0.134, (0.044, 0.110, 0.006), "wood", "door")
    windows(s, (-0.105, 0.105), (0.250,), 0.134, "sky", (0.022, 0.036))
    steps(s, 0.120, 0.250, "stone", 2)
    return {"main": "#ece2cc", "roof": "#4a5a78", "sky": GLASS, "brick": "#a85a44", "leaf": "#4f9440"}


def japanese_house(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.030, 0, (0.350, 0.012, 0.260), "wood", "deck")
    for x in (-0.31, 0.0, 0.31):
        for z in (-0.22, 0.22):
            slab(s, x, 0.012, z, (0.020, 0.014, 0.020), "stone", f"foot{x}{z}")
    slab(s, 0, 0.155, -0.020, (0.280, 0.115, 0.180), "main", "wall")
    for x in (-0.210, -0.070, 0.070, 0.210):  # paper doors
        slab(s, x, 0.145, 0.162, (0.064, 0.100, 0.005), "wood", f"frame{x}")
        slab(s, x, 0.145, 0.168, (0.055, 0.091, 0.004), "eye_white", f"paper{x}")
        slab(s, x, 0.145, 0.173, (0.003, 0.091, 0.003), "wood", f"grid{x}")
        for y in (0.110, 0.180):
            slab(s, x, y, 0.173, (0.055, 0.003, 0.003), "wood", f"grid{x}")
    for t in np.linspace(0, 1, 16):  # a roof whose eaves curve up
        wide = 0.390 * (1 - t) ** 1.25 + 0.190 * t + 0.010
        deep = 0.300 * (1 - t) ** 1.25 + 0.010
        slab(s, 0, 0.275 + 0.200 * t, -0.020, (wide, 0.010, deep), "roof", f"tier{int(t * 8)}", "roof")
    for x in (-0.385, 0.385):
        for z in (-0.310, 0.270):
            s.tube(
                vec(x * 0.94, 0.278, z * 0.94),
                vec(x * 1.05, 0.318, z * 1.05),
                0.018,
                0.008,
                "roof",
                "roof",
                f"tip{x}{z}",
            )
    s.tube(vec(-0.220, 0.492, -0.020), vec(0.220, 0.492, -0.020), 0.020, 0.020, "roof", "roof", "ridge")
    for x in (-0.225, 0.225):
        s.ellipsoid(vec(x, 0.505, -0.020), (0.020, 0.034, 0.024), "gold", "roof", group=f"end{x}")
    for x in (-0.300, 0.300):  # paper lanterns
        s.ellipsoid(vec(x, 0.205, 0.220), (0.028, 0.038, 0.028), "alarm", "lamp", group=f"lamp{x}")
    return {"main": "#e8dcc0", "roof": "#4a5268", "alarm": "#e8503a"}


def shack(s: Scene, r: random.Random) -> Colours:
    mats = ("main", "wood", "brick", "main", "bone", "wood", "main")
    for i, mat in enumerate(mats):  # odd boards
        x = -0.216 + 0.072 * i
        slab(s, x, 0.145 + 0.006 * (i % 3), 0, (0.036, 0.145, 0.180), mat, f"board{i}")
    s.box(vec(0, 0.325, 0.010), (0.285, 0.010, 0.230), "metal", "roof", rot_x(7), "tin")
    for i in range(11):  # corrugated
        s.box(
            vec(-0.270 + 0.054 * i, 0.336, 0.010),
            (0.010, 0.008, 0.230),
            "metal",
            "roof",
            rot_x(7),
            f"wave{i}",
        )
    s.box(
        vec(0.150, 0.350, 0.040), (0.070, 0.006, 0.080), "patch", "roof", rot_x(7) @ rot_y(14), "patch"
    )
    s.ellipsoid(vec(-0.170, 0.372, 0.080), (0.060, 0.022, 0.060), "tyre", "roof", group="tyre")
    slab(s, 0.075, 0.105, 0.186, (0.050, 0.105, 0.006), "outline", "door")
    s.box(vec(0.098, 0.105, 0.196), (0.034, 0.100, 0.006), "patch", "body", group="curtain")
    windows(s, (-0.115,), (0.170,), 0.186, "flame_core", (0.040, 0.034), "wood")
    return {"main": "#a8784a", "brick": "#7f9ab0", "patch": "#4a86b8"}


def stilt_house(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.012, 0), (0.440, 0.012, 0.360), "water", "ground")
    for x, z in ((-0.30, 0.22), (0.24, -0.23), (0.30, 0.18)):
        s.ellipsoid(vec(x, 0.024, z), (0.060, 0.004, 0.016), "eye_white", "ground", group=f"foam{x}{z}")
    for x in (-0.235, 0.0, 0.235):
        for z in (-0.165, 0.200):
            s.tube(vec(x, 0, z), vec(x, 0.240, z), 0.017, 0.017, "wood", "stilts", f"stilt{x}{z}")
    slab(s, 0, 0.245, 0.030, (0.290, 0.014, 0.250), "wood", "deck")
    slab(s, 0, 0.350, -0.040, (0.220, 0.095, 0.150), "main", "house")
    for y in (0.300, 0.340, 0.380, 0.420):
        slab(s, 0, y, 0.111, (0.220, 0.003, 0.003), "wood", f"plank{y}")
    gable(s, 0.235, 0.170, 0.445, 0.160, "roof", "main", (0, -0.030), sideways=True)
    slab(s, 0.060, 0.335, 0.113, (0.042, 0.078, 0.005), "wood", "door")
    windows(s, (-0.115,), (0.355,), 0.113, "flame_core", (0.036, 0.032))
    for x in (-0.28, -0.14, 0.0, 0.28):
        s.tube(vec(x, 0.25, 0.272), vec(x, 0.325, 0.272), 0.009, 0.009, "wood", "rails", f"post{x}")
    s.tube(vec(-0.28, 0.325, 0.272), vec(0.0, 0.325, 0.272), 0.009, 0.009, "wood", "rails", "hand")
    for x in (0.105, 0.185):  # a ladder down to the water
        s.tube(vec(x, 0.01, 0.380), vec(x, 0.255, 0.280), 0.009, 0.009, "bone", "ladder", f"rail{x}")
    for t in (0.2, 0.45, 0.7, 0.95):
        s.tube(
            vec(0.105, 0.01 + 0.245 * t, 0.380 - 0.1 * t),
            vec(0.185, 0.01 + 0.245 * t, 0.380 - 0.1 * t),
            0.008,
            0.008,
            "bone",
            "ladder",
            f"rung{t}",
        )
    return {"main": "#5fa0a8", "roof": "#c89a4a", "water": "#4f9ed8"}


# --- the dead, the army and the water supply --------------------------------------------------------
def cemetery(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.010, 0, (0.380, 0.010, 0.300), "grass", "ground", "ground")
    for i, (x, z) in enumerate(
        ((-0.24, -0.13), (0.0, -0.13), (0.24, -0.13), (-0.13, 0.12), (0.13, 0.12))
    ):
        s.ellipsoid(
            vec(x, 0.020, z + 0.085), (0.052, 0.024, 0.090), "earth", "ground", group=f"mound{i}"
        )
        if i in (1, 3):
            slab(s, x, 0.100, z, (0.016, 0.085, 0.014), "main", f"cross{i}", "stones")
            slab(s, x, 0.125, z, (0.050, 0.015, 0.014), "main", f"cross{i}", "stones")
        else:
            slab(s, x, 0.065, z, (0.050, 0.055, 0.016), "main", f"slab{i}", "stones")
            s.ellipsoid(vec(x, 0.120, z), (0.050, 0.044, 0.016), "main", "stones", group=f"slab{i}")
            for y in (0.100, 0.078):
                slab(s, x, y, z + 0.017, (0.028, 0.005, 0.004), "outline", f"name{i}{y}", "stones")
    for i, x in enumerate((-0.24, 0.13)):
        s.ellipsoid(
            vec(x, 0.045, -0.02 + 0.25 * i), (0.020, 0.016, 0.020), "alarm", "stones", group=f"flower{i}"
        )
    bars = [
        (float(x), z)
        for x in np.linspace(-0.38, 0.38, 13)
        for z in (-0.30, 0.30)
        if not (z > 0 and abs(x) < 0.09)
    ]
    bars += [(x, float(z)) for z in np.linspace(-0.24, 0.24, 8) for x in (-0.38, 0.38)]
    for x, z in bars:
        s.tube(vec(x, 0, z), vec(x, 0.120, z), 0.009, 0.006, "iron", "fence", f"bar{x:.2f}{z:.2f}")
    for sign in (-1, 1):
        slab(s, sign * 0.38, 0.085, 0, (0.006, 0.007, 0.30), "iron", f"side{sign}", "fence")
        slab(s, sign * 0.240, 0.085, 0.30, (0.140, 0.007, 0.006), "iron", f"front{sign}", "fence")
        slab(s, sign * 0.090, 0.100, 0.30, (0.024, 0.100, 0.024), "main", f"pier{sign}", "fence")
        s.ellipsoid(
            vec(sign * 0.090, 0.215, 0.30), (0.024, 0.024, 0.024), "main", "fence", group=f"ball{sign}"
        )
    slab(s, 0, 0.085, -0.30, (0.38, 0.007, 0.006), "iron", "back", "fence")
    return {
        "main": "#a4a8b4",
        "grass": "#5f8a4c",
        "earth": "#7a5a42",
        "iron": "#3a3848",
        "alarm": "#e0506a",
    }


def mausoleum(s: Scene, r: random.Random) -> Colours:
    slab(s, 0, 0.025, 0, (0.280, 0.025, 0.260), "stone", "base")
    slab(s, 0, 0.200, -0.030, (0.220, 0.150, 0.180), "main", "wall")
    gable(s, 0.250, 0.230, 0.365, 0.130, "main", "main", (0, 0.0))
    slab(s, 0, 0.355, 0.0, (0.255, 0.014, 0.235), "main", "beam", "roof")
    pillars(s, (-0.200, -0.115, 0.115, 0.200), 0.050, 0.342, 0.200, "main")
    slab(s, 0, 0.170, 0.152, (0.066, 0.120, 0.005), "outline", "door")
    for x in (-0.044, -0.015, 0.015, 0.044):
        s.tube(vec(x, 0.055, 0.162), vec(x, 0.285, 0.162), 0.006, 0.006, "gold", "body", f"bar{x}")
    skull = vec(0, 0.420, 0.232)
    s.ellipsoid(skull, (0.036, 0.034, 0.014), "bone", "roof", group="skull")
    slab(s, 0, 0.390, 0.234, (0.018, 0.012, 0.010), "bone", "skull", "roof")
    for x in (-0.013, 0.013):
        s.ellipsoid(
            skull + vec(x, -0.002, 0.012), (0.009, 0.011, 0.006), "outline", "roof", group="eyes"
        )
    s.tube(vec(0, 0.49, 0.18), vec(0, 0.610, 0.18), 0.012, 0.012, "main", "roof", "cross")
    s.tube(vec(-0.040, 0.570, 0.18), vec(0.040, 0.570, 0.18), 0.012, 0.012, "main", "roof", "cross")
    for sign in (-1, 1):  # torches with a green fire
        s.tube(
            vec(sign * 0.250, 0.05, 0.240),
            vec(sign * 0.250, 0.160, 0.240),
            0.014,
            0.020,
            "gunmetal",
            "torch",
            f"stand{sign}",
        )
        s.tube(
            vec(sign * 0.250, 0.170, 0.240),
            vec(sign * 0.250, 0.245, 0.240),
            0.026,
            0.005,
            "light",
            "torch",
            f"fire{sign}",
        )
    for x, y in ((-0.21, 0.10), (0.215, 0.13), (0.205, 0.08)):
        s.ellipsoid(vec(x, y, 0.155), (0.030, 0.034, 0.008), "leaf", "body", group=f"moss{x}")
    return {"main": "#8a8ca0", "light": "#7af0a0", "leaf": "#5f8a4c"}


def bunker(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 9):  # walls that lean in
        slab(s, 0, 0.012 + 0.170 * t, 0, (0.350 - 0.050 * t, 0.012, 0.270 - 0.045 * t), "main", "wall")
    slab(s, 0, 0.212, 0, (0.325, 0.024, 0.250), "main", "lid", "roof")
    slab(s, -0.105, 0.120, 0.246, (0.120, 0.022, 0.012), "outline", "slit")
    slab(s, 0.180, 0.085, 0.254, (0.052, 0.080, 0.012), "gunmetal", "door")
    s.ellipsoid(vec(0.180, 0.095, 0.270), (0.020, 0.020, 0.008), "metal", "body", group="wheel")
    s.tube(vec(-0.105, 0.120, 0.240), vec(-0.105, 0.124, 0.360), 0.015, 0.013, "gunmetal", "gun", "gun")
    for i in range(5):  # sandbags on the roof
        s.ellipsoid(
            vec(-0.220 + 0.085 * i, 0.258, 0.200), (0.050, 0.026, 0.034), "sand", "bags", group=f"bag{i}"
        )
    for i in range(4):
        s.ellipsoid(
            vec(-0.178 + 0.085 * i, 0.298, 0.200), (0.050, 0.026, 0.034), "sand", "bags", group=f"top{i}"
        )
    for x, z, w in ((0.170, -0.100, 0.110), (-0.120, -0.130, 0.130), (0.060, 0.0, 0.080)):
        s.ellipsoid(vec(x, 0.240, z), (w, 0.024, w * 0.7), "leaf", "roof", group=f"net{x}")
    s.tube(vec(0.260, 0.23, -0.180), vec(0.260, 0.460, -0.180), 0.007, 0.005, "outline", "roof", "mast")
    return {"main": "#8c9080", "sand": "#c8ac74", "leaf": "#5f7a42"}


def water_tower(s: Scene, r: random.Random) -> Colours:
    for a, at in spin(4, 0.215, 45):
        s.tube(at, at * 0.80 + vec(0, 0.420, 0), 0.018, 0.016, "metal", "legs", f"leg{a}")
        after = rot_y(90) @ at
        s.tube(
            at * 0.97 + vec(0, 0.06, 0),
            after * 0.86 + vec(0, 0.32, 0),
            0.007,
            0.007,
            "metal",
            "legs",
            f"brace{a}",
        )
        s.tube(
            after * 0.97 + vec(0, 0.06, 0),
            at * 0.86 + vec(0, 0.32, 0),
            0.007,
            0.007,
            "metal",
            "legs",
            f"cross{a}",
        )
    s.tube(vec(0, 0, 0), vec(0, 0.42, 0), 0.020, 0.020, "metal", "legs", "pipe")
    round_wall(s, 0.415, 0.430, 0.225, 0.225, "metal", "deck", layer="legs")
    round_wall(s, 0.440, 0.660, 0.200, 0.200, "main", "tank")
    for y in (0.475, 0.620):
        round_wall(s, y, y + 0.012, 0.205, 0.205, "eye_white", f"hoop{y}")
    cone(s, 0.670, 0.780, 0.215, ("main",), "lid")
    s.ellipsoid(vec(0, 0.785, 0), (0.022, 0.024, 0.022), "metal", "roof", group="knob")
    s.tube(vec(0, 0.590, 0.200), vec(0, 0.535, 0.206), 0.006, 0.032, "eye_white", "body", "drop")
    s.ellipsoid(vec(0, 0.530, 0.204), (0.033, 0.030, 0.010), "eye_white", "body", group="drop")
    return {"main": "#3f86c4"}


def watchtower(s: Scene, r: random.Random) -> Colours:
    for x in (-1, 1):
        for z in (-1, 1):
            s.tube(
                vec(x * 0.200, 0, z * 0.200),
                vec(x * 0.150, 0.440, z * 0.150),
                0.020,
                0.018,
                "main",
                "legs",
                f"leg{x}{z}",
            )
            s.tube(
                vec(x * 0.140, 0.44, z * 0.140),
                vec(x * 0.140, 0.700, z * 0.140),
                0.014,
                0.014,
                "main",
                "legs",
                f"post{x}{z}",
            )
        for y0, y1 in ((0.04, 0.22), (0.23, 0.41)):
            for sign in (-1, 1):
                k0, k1 = 0.200 - 0.11 * y0, 0.200 - 0.11 * y1
                s.tube(
                    vec(-sign * k0, y0, x * k0),
                    vec(sign * k1, y1, x * k1),
                    0.009,
                    0.009,
                    "main",
                    "legs",
                    f"brace{x}{y0}{sign}",
                )
                s.tube(
                    vec(x * k0, y0, -sign * k0),
                    vec(x * k1, y1, sign * k1),
                    0.009,
                    0.009,
                    "main",
                    "legs",
                    f"side{x}{y0}{sign}",
                )
    slab(s, 0, 0.450, 0, (0.180, 0.014, 0.180), "main", "deck")
    for sign in (-1, 1):
        slab(s, 0, 0.520, sign * 0.172, (0.180, 0.050, 0.008), "wood", f"front{sign}")
        slab(s, sign * 0.172, 0.520, 0, (0.008, 0.050, 0.180), "wood", f"wall{sign}")
    for t in np.linspace(0, 1, 11):
        w = 0.215 * (1 - t) + 0.008
        slab(s, 0, 0.705 + 0.130 * t, 0, (w, 0.010, w), "roof", f"tier{int(t * 5)}", "roof")
    for rail in (-0.034, 0.034):
        s.tube(
            vec(rail, 0, 0.300), vec(rail, 0.460, 0.186), 0.009, 0.009, "bone", "ladder", f"rail{rail}"
        )
    for t in np.linspace(0.08, 0.92, 7):
        s.tube(
            vec(-0.034, 0.46 * t, 0.300 - 0.114 * t),
            vec(0.034, 0.46 * t, 0.300 - 0.114 * t),
            0.008,
            0.008,
            "bone",
            "ladder",
            f"rung{t:.2f}",
        )
    s.ellipsoid(vec(0.100, 0.600, 0.190), (0.044, 0.044, 0.030), "gunmetal", "lamp", group="lamp")
    s.ellipsoid(vec(0.100, 0.600, 0.212), (0.036, 0.036, 0.016), "flame_core", "lamp", group="light")
    return {"main": "#9a6a3e", "roof": "#6a7a4a"}


def scaffold(s: Scene, r: random.Random) -> Colours:
    for x in (-0.300, 0.0, 0.300):
        for z in (-0.110, 0.110):
            s.tube(vec(x, 0, z), vec(x, 0.680, z), 0.012, 0.012, "main", "poles", f"pole{x}{z}")
        for y in (0.210, 0.440, 0.660):
            s.tube(vec(x, y, -0.110), vec(x, y, 0.110), 0.009, 0.009, "main", "poles", f"tie{x}{y}")
    for z in (-0.110, 0.110):
        for y in (0.200, 0.300, 0.430, 0.530, 0.660):
            s.tube(vec(-0.300, y, z), vec(0.300, y, z), 0.009, 0.009, "main", "poles", f"bar{y}{z}")
    s.tube(vec(-0.300, 0.010, 0.116), vec(0.0, 0.420, 0.116), 0.009, 0.009, "main", "poles", "brace1")
    s.tube(vec(0.300, 0.220, 0.116), vec(0.0, 0.640, 0.116), 0.009, 0.009, "main", "poles", "brace2")
    for y in (0.215, 0.445):
        for z in (-0.070, 0.0, 0.070):
            slab(s, 0, y, z, (0.320, 0.010, 0.031), "wood", f"plank{y}{z}", "deck")
    s.tube(vec(-0.180, 0.455, 0.030), vec(-0.180, 0.520, 0.030), 0.036, 0.046, "paint", "deck", "bucket")
    for i in range(5):  # a pile of bricks
        slab(
            s,
            0.150 + 0.070 * (i % 3) - 0.035 * (i // 3) * -1,
            0.244 + 0.040 * (i // 3),
            0.020,
            (0.032, 0.018, 0.034),
            "brick",
            f"brick{i}",
            "deck",
        )
    return {"main": "#e0a52e", "paint": "#4a8ad0", "brick": "#b8553e"}


def tesla_tower(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.110, 0.190, 0.170, "stone", "base")
    s.tube(vec(0, 0.10, 0), vec(0, 0.520, 0), 0.060, 0.040, "gunmetal", "body", "core")
    for i, y in enumerate(np.linspace(0.150, 0.500, 8)):  # the coil
        w = 0.125 - 0.065 * i / 7
        round_wall(s, y, y + 0.012, w, w, "main", f"coil{i}")
    s.ellipsoid(vec(0, 0.590, 0), (0.115, 0.050, 0.115), "metal", "top", group="ring")
    s.ellipsoid(vec(0, 0.640, 0), (0.070, 0.066, 0.070), "light", "top", group="ball")
    for i, (_, at) in enumerate(spin(5, 1.0, 20)):  # sparks that jump from it
        here = vec(0, 0.610, 0) + at * 0.110
        for k, (out, up) in enumerate(((0.055, 0.050), (0.030, -0.040), (0.060, 0.030))):
            after = here + at * out + vec(0, up * (1 if i % 2 else -1), 0)
            s.tube(here, after, 0.011 - 0.003 * k, 0.009 - 0.003 * k, "light", "spark", f"spark{i}")
            here = after
    return {"main": "#c87a3e", "light": "#7fe8ff"}


def radio_tower(s: Scene, r: random.Random) -> Colours:
    """A lattice mast in bands of red and white, with dishes and a light on top."""
    tall, foot = 0.92, 0.150
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))

    def at(corner: tuple[int, int], y: float) -> Vec:
        k = foot * (1 - 0.86 * y / tall)
        return vec(corner[0] * k, y, corner[1] * k)

    levels = [0.0, 0.17, 0.33, 0.47, 0.60, 0.71, 0.81, tall]
    for i, (low, high) in enumerate(pairwise(levels)):
        mat = "main" if i % 2 == 0 else "eye_white"
        for k, corner in enumerate(corners):
            after = corners[(k + 1) % 4]
            s.tube(at(corner, low), at(corner, high), 0.015, 0.014, mat, "body", f"leg{k}")
            s.tube(at(corner, high), at(after, high), 0.010, 0.010, mat, "body", f"ring{i}{k}")
            s.tube(at(corner, low), at(after, high), 0.008, 0.008, mat, "body", f"cross{i}{k}")
    s.tube(vec(0, tall, 0), vec(0, 1.08, 0), 0.012, 0.008, "metal", "body", "mast")
    s.ellipsoid(vec(0, 1.095, 0), (0.026, 0.026, 0.026), "alarm", "body", group="light")
    for y, turn in ((0.62, 20), (0.74, -50)):
        f = rot_y(turn)
        middle = vec(0, y, 0) + f @ vec(0, 0, 0.095)
        s.tube(vec(0, y, 0), middle, 0.012, 0.012, "metal", "body", f"arm{y}")
        s.ellipsoid(middle, (0.066, 0.066, 0.022), "sky", "dish", f, f"dish{y}")
        s.ellipsoid(middle + f @ vec(0, 0, 0.026), (0.014, 0.014, 0.018), "metal", "dish",
                    group=f"tip{y}")
    s.box(vec(0.20, 0.060, 0.10), (0.075, 0.060, 0.065), "metal", "hut", group="hut")
    s.box(vec(0.20, 0.126, 0.10), (0.085, 0.010, 0.075), "main", "hut", group="roof")
    s.box(vec(0.20, 0.048, 0.167), (0.024, 0.044, 0.004), "gunmetal", "hut", group="door")
    return {"main": "#d8402f", "alarm": "#ff5a4a", "sky": "#dfe6f0"}


TOWN: list[tuple[str, str, float, Builder]] = [
    ("greenhouse", r"\bestufas?\b|green ?house", 32, greenhouse),
    ("coop", r"galinheiro|chicken (?:coop|house)|hen ?house", 28, coop),
    ("corral", r"\bcurra(?:l|is)\b|\bcercado\b|\bcorral|cattle pen", 22, corral),
    ("silo", r"\bsilos?\b", 24, silo),
    ("sty", r"chiqueiro|pocilga|pig ?(?:sty|pen)", 20, sty),
    ("kennel", r"\bcanil|casinhas? d[eo] cachorro|casas? d[eo] cachorro|kennel|dog ?house", 30, kennel),
    ("police_station", r"delegacia|posto policial|police station", 24, police_station),
    (
        "fire_station",
        r"(?:corpo|quartel|posto|estacao) d[eo]s? bombeiros?|fire ?(?:station|house)",
        24,
        fire_station,
    ),
    ("supermarket", r"(?<!de )super ?mercado|hipermercado|super ?market", 24, supermarket),
    (
        "nuclear_plant",
        r"usina(?: nuclear| atomica)?\b|reator nuclear|nuclear (?:plant|reactor)|"
        r"power (?:plant|station)",
        24,
        nuclear_plant,
    ),
    ("factory", r"\bfabricas?\b|\bindustria\b|\bfactory", 24, factory),
    (
        "train_station",
        r"estacao (?:de trem|ferroviaria|do metro|de metro)|(?:train|railway) station",
        20,
        train_station,
    ),
    ("bus_stop", r"(?:ponto|parada) de onibus|bus ?stop", 24, bus_stop),
    ("bank", r"banco (?:central|de dinheiro)|agencia bancaria|predio do banco|bank building", 24, bank),
    ("museum", r"\bmuseus?\b|\bmuseum", 22, museum),
    ("library", r"\bbibliotecas?\b|\blibrary", 26, library),
    ("hotel", r"\bhote(?:l|is)\b|\bpousadas?\b", 24, hotel),
    ("restaurant", r"restaurantes?|pizzaria|churrascaria|\brestaurant", 24, restaurant),
    ("snack_bar", r"lanchonete|hamburgueria|snack ?bar|\bdiner\b|burger (?:shop|joint)", 26, snack_bar),
    ("cinema", r"\bcinemas?\b|movie theat(?:er|re)", 24, cinema),
    ("theatre", r"\bteatros?\b|opera house|\btheat(?:er|re)", 24, theatre),
    ("city_hall", r"prefeitura|\bcamara municipal|(?:city|town) hall", 22, city_hall),
    ("stadium", r"\bestadios?\b|\bstadium", 16, stadium),
    ("arena", r"\barena\b|coliseu|colosseum|coliseum", 10, arena),
    ("circus_tent", r"(?:tendas?|lonas?) d[eo] circo|\bcirco\b|circus(?: tent)?", 14, circus_tent),
    ("bandstand", r"\bcoretos?\b|\bgazebo|bandstand|quiosque de jardim", 12, bandstand),
    (
        "garage",
        r"\bgarage(?:m|ns)\b|oficinas?(?: mecanica)?\b|borracharia|\bgarage\b|(?:car )?repair shop",
        24,
        garage,
    ),
    ("airport", r"aeroporto|\bairport", 18, airport),
    ("hangar", r"\bhangar", 26, hangar),
    ("tavern", r"\btabernas?\b|\btavernas?\b|estalagem|\btavern|\binn\b", 24, tavern),
    ("smithy", r"ferraria|serralheria|\bsmithy|blacksmith'?s? (?:shop|house)", 24, smithy),
    (
        "haunted_house",
        r"(?:casa|mansao|casarao)s? (?:mal.?)?(?:assombrad[ao]|do terror|abandonad[ao])s?|"
        r"haunted (?:house|mansion)",
        18,
        haunted_house,
    ),
    ("mansion", r"\bmans(?:ao|oes)\b|casarao|palacete|\bmansion", 22, mansion),
    ("japanese_house", r"casas? japonesas?|\bdojo\b|casas? de cha|japanese house", 24, japanese_house),
    ("shack", r"\bbarracos?\b|\bcasebre|\bfavelas?\b|\bshack|\bshanty", 26, shack),
    ("stilt_house", r"palafitas?|stilt house|casas? sobre (?:a agua|palafitas?)", 24, stilt_house),
    ("cemetery", r"cemiterios?|cemetery|graveyard", 20, cemetery),
    ("mausoleum", r"mausoleus?|\bcriptas?\b|mausoleum|\bcrypt", 24, mausoleum),
    ("bunker", r"\bbunkers?\b|casamata|pillbox", 24, bunker),
    (
        "water_tower",
        r"caixas? d[' ]?.?agua|torres? d[e' ]*agua|reservatorio de agua|water tower",
        20,
        water_tower,
    ),
    (
        "watchtower",
        r"torres? de (?:vigi\w+|observacao|guarda)|guaritas?|watch ?tower|guard tower",
        24,
        watchtower,
    ),
    ("scaffold", r"andaimes?|scaffold", 24, scaffold),
    (
        "radio_tower",
        r"(?:torres?|antenas?) (?:de )?(?:radio|tv|televisao|celular|telefonia|transmissao|comunicacao)|"
        r"(?:radio|tv|cell|transmission) (?:tower|mast)",
        24,
        radio_tower,
    ),
    (
        "tesla_tower",
        r"(?:torres?|bobinas?) (?:de )?(?:tesla|raios?|eletricas?|choque)|tesla (?:tower|coil)",
        14,
        tesla_tower,
    ),
]
