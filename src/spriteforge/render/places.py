"""Houses inside and out: appliances, buildings, street pieces, machines, plants and the sky."""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.goods import FRONT, Builder, Colours, loop, part, round_wall
from spriteforge.render.raster import Scene, rot_x, rot_y, rot_z, vec


# --- at home ----------------------------------------------------------------------------------------
def vase(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 22):
        size = (
            0.105 + 0.110 * np.sin(np.pi * min(1.0, 1.25 * t)) ** 1.2 + 0.030 * max(0.0, t - 0.86) / 0.14
        )
        s.ellipsoid(
            vec(0, 0.02 + 0.46 * t, 0),
            (size, 0.024, size),
            "gold" if 0.42 < t < 0.56 else "main",
            "body",
            group="band" if 0.42 < t < 0.56 else "pot",
        )
    s.ellipsoid(vec(0, 0.500, 0), (0.095, 0.010, 0.095), "outline", "body", group="mouth")
    return {"main": "#b8623a"}


def clock(s: Scene, r: random.Random) -> Colours:
    f = FRONT @ rot_x(90)
    c = vec(0, 0.32, 0)
    for z, size, mat in ((0.0, 0.235, "main"), (0.040, 0.235, "main"), (0.066, 0.190, "eye_white")):
        s.ellipsoid(c + FRONT @ vec(0, 0, z), (size, 0.034, size), mat, "body", f, mat)
    for a in range(0, 360, 30):
        n = FRONT @ rot_z(a)
        s.box(
            c + n @ vec(0, 0.158, 0.098),
            (0.010, 0.018 if a % 90 else 0.028, 0.006),
            "outline",
            "body",
            n,
            "tick",
        )
    for a, long in ((-55, 0.095), (20, 0.135)):
        n = FRONT @ rot_z(a)
        s.tube(
            c + n @ vec(0, 0, 0.102),
            c + n @ vec(0, long, 0.102),
            0.014,
            0.010,
            "outline",
            "body",
            f"h{a}",
        )
    for sign in (-1, 1):
        s.ellipsoid(
            FRONT @ vec(sign * 0.125, 0.575, 0),
            (0.090, 0.065, 0.070),
            "gold",
            "body",
            FRONT @ rot_z(-sign * 28),
            f"bell{sign}",
        )
        s.tube(
            FRONT @ vec(sign * 0.13, 0.14, 0),
            FRONT @ vec(sign * 0.185, 0.02, 0),
            0.024,
            0.020,
            "main",
            "body",
            f"foot{sign}",
        )
    s.tube(FRONT @ vec(0, 0.55, 0), FRONT @ vec(0, 0.665, 0), 0.018, 0.028, "gunmetal", "body", "hammer")
    return {"main": "#d8323c"}


def radio(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.19, 0, (0.290, 0.175, 0.090), "main", "case")
    for x in (-0.170, 0.170):
        for size, mat, z in (
            (0.092, "gunmetal", 0.094),
            (0.066, "metal", 0.106),
            (0.026, "gunmetal", 0.118),
        ):
            s.ellipsoid(
                FRONT @ vec(x, 0.155, z), (size, size, 0.014), mat, "body", FRONT, f"cone{x}{size}"
            )
    part(s, 0, 0.295, 0.092, (0.180, 0.034, 0.008), "sky", "dial")
    part(s, 0.05, 0.295, 0.102, (0.008, 0.034, 0.004), "berry", "needle")
    part(s, 0, 0.150, 0.092, (0.052, 0.060, 0.008), "gunmetal", "deck")
    for x in (-0.200, 0.200):
        part(s, x, 0.395, 0, (0.016, 0.034, 0.018), "gunmetal", "handle")
    part(s, 0, 0.435, 0, (0.216, 0.016, 0.020), "gunmetal", "handle")
    s.tube(
        FRONT @ vec(0.25, 0.36, -0.05),
        FRONT @ vec(0.32, 0.66, -0.05),
        0.010,
        0.008,
        "metal",
        "body",
        "aerial",
    )
    return {"main": "#c8482f", "sky": "#e8d8a0", "berry": "#d8323c"}


def piano(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.29, -0.060, (0.310, 0.285, 0.090), "main", "back")
    part(s, 0, 0.585, -0.060, (0.325, 0.018, 0.105), "main", "lid")
    part(s, 0, 0.270, 0.110, (0.310, 0.030, 0.090), "main", "shelf")
    part(s, 0, 0.306, 0.118, (0.282, 0.008, 0.070), "eye_white", "keys")
    for i, at in enumerate(np.linspace(-0.255, 0.255, 14)):
        if i % 7 not in (2, 6):
            part(s, at, 0.320, 0.095, (0.011, 0.008, 0.042), "outline", "black")
    for x in (-0.285, 0.285):
        part(s, x, 0.120, 0.170, (0.024, 0.120, 0.024), "main", f"leg{x}")
    part(s, 0, 0.450, 0.034, (0.120, 0.076, 0.008), "eye_white", "sheet")
    for y in (0.485, 0.450, 0.415):
        part(s, 0, y, 0.044, (0.095, 0.007, 0.003), "outline", "lines")
    return {"main": "#6a3a28"}


def painting(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-6) @ rot_y(12)
    c = vec(0, 0.30, 0)
    s.box(c, (0.330, 0.255, 0.022), "main", "body", f, "frame")
    s.box(c + f @ vec(0, 0, 0.020), (0.275, 0.200, 0.010), "sky", "body", f, "sky")
    s.ellipsoid(c + f @ vec(0.14, 0.105, 0.032), (0.044, 0.044, 0.006), "flame_core", "body", f, "sun")
    for x, y, wide, tall, mat in (
        (-0.09, -0.075, 0.170, 0.170, "stone"),
        (0.12, -0.085, 0.130, 0.110, "stone"),
    ):
        for t in np.linspace(0, 1, 14):
            s.box(
                c + f @ vec(x, y + tall * t, 0.034),
                (wide * (1 - t) + 0.004, 0.008, 0.004),
                "eye_white" if t > 0.72 else mat,
                "body",
                f,
                f"hill{x}{t > 0.72}",
            )
    s.box(c + f @ vec(0, -0.140, 0.042), (0.275, 0.060, 0.004), "leaf", "body", f, "grass")
    return {"main": "#d8a030", "sky": "#8fd0f0", "leaf": "#5aa64a"}


def mirror(s: Scene, r: random.Random) -> Colours:
    f = FRONT
    for t in np.linspace(-1, 1, 25):
        wide = 0.185 * (1 - t * t) ** 0.5
        s.box(f @ vec(0, 0.42 + 0.270 * t, 0), (wide + 0.040, 0.020, 0.018), "main", "body", f, "frame")
        s.box(f @ vec(0, 0.42 + 0.255 * t, 0.020), (wide, 0.020, 0.008), "glass", "body", f, "glass")
    for x, long in ((-0.055, 0.110), (0.010, 0.070)):
        s.box(
            f @ vec(x, 0.50, 0.032), (0.012, long, 0.004), "eye_white", "body", f @ rot_z(-35), "glint"
        )
    for x in (-0.130, 0.130):
        s.tube(
            f @ vec(x, 0.16, 0), f @ vec(x * 1.4, 0.02, 0.05), 0.024, 0.024, "main", "body", f"foot{x}"
        )
        s.tube(
            f @ vec(x, 0.16, 0), f @ vec(x * 1.2, 0.02, -0.10), 0.022, 0.022, "main", "body", f"back{x}"
        )
    s.ellipsoid(f @ vec(0, 0.715, 0.01), (0.050, 0.040, 0.026), "main", "body", f, "crest")
    return {"main": "#d8a030", "glass": "#a8d8ec"}


def window(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.36, 0, (0.265, 0.285, 0.022), "main", "frame")
    part(s, 0, 0.055, 0.045, (0.300, 0.024, 0.070), "main", "sill")
    for x in (-0.122, 0.122):
        for y in (0.235, 0.490):
            part(s, x, y, 0.022, (0.098, 0.108, 0.008), "sky", f"pane{x}{y}")
            s.box(
                FRONT @ vec(x - 0.02, y + 0.03, 0.034),
                (0.010, 0.050, 0.004),
                "eye_white",
                "body",
                FRONT @ rot_z(-38),
                "glint",
            )
    for x in (-0.205, 0.205):
        for t in np.linspace(0, 1, 12):
            wide = 0.036 + 0.052 * abs(2 * t - 0.75)
            part(
                s,
                x + (0.052 - wide * 0.6) * (1 if x > 0 else -1),
                0.12 + 0.50 * t,
                0.052,
                (wide, 0.026, 0.018),
                "cloth",
                f"curtain{x}",
            )
    part(s, 0, 0.655, 0.055, (0.300, 0.018, 0.018), "wood", "rod")
    return {"main": "#a06a3c", "sky": "#7fc4ec", "cloth": "#c8404a"}


def fireplace(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.27, -0.03, (0.300, 0.265, 0.110), "main", "body")
    part(s, 0, 0.560, 0, (0.340, 0.028, 0.150), "wood", "mantel")
    part(s, 0, 0.660, -0.05, (0.200, 0.080, 0.080), "main", "flue")
    for y in range(5):
        for x in (-0.245, 0.245):
            part(
                s,
                x,
                0.060 + 0.098 * y,
                0.085,
                (0.044 - 0.010 * (y % 2), 0.036, 0.012),
                "main",
                f"b{y}{x}",
            )
    part(s, 0, 0.215, 0.078, (0.180, 0.200, 0.010), "outline", "hole")
    for x, a in ((-0.02, 12), (0.02, -12)):
        s.box(
            FRONT @ vec(x, 0.055, 0.130),
            (0.140, 0.026, 0.028),
            "wood",
            "body",
            FRONT @ rot_z(a),
            f"log{x}",
        )
    for x, tall in ((-0.080, 0.085), (0.0, 0.140), (0.080, 0.100)):
        s.ellipsoid(
            FRONT @ vec(x, 0.070 + tall, 0.110), (0.052, tall, 0.020), "flame", "flame", FRONT, "fire"
        )
        s.ellipsoid(
            FRONT @ vec(x, 0.060 + tall * 0.7, 0.128),
            (0.028, tall * 0.6, 0.014),
            "flame_core",
            "flame",
            FRONT,
            "fire",
        )
    return {"main": "#a8584a"}


def sink(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.17, 0, (0.260, 0.170, 0.170), "wood", "cabinet")
    for x in (-0.125, 0.125):
        part(s, x, 0.165, 0.174, (0.108, 0.130, 0.008), "wood", f"door{x}")
        s.ellipsoid(FRONT @ vec(x * 0.30, 0.20, 0.190), (0.016,) * 3, "metal", "body", group="knob")
    part(s, 0, 0.365, 0, (0.285, 0.026, 0.190), "main", "top")
    part(s, 0, 0.394, 0.020, (0.190, 0.006, 0.115), "sky", "water")
    s.tube(
        FRONT @ vec(0, 0.39, -0.14), FRONT @ vec(0, 0.53, -0.14), 0.024, 0.022, "metal", "body", "tap"
    )
    s.tube(
        FRONT @ vec(0, 0.53, -0.14), FRONT @ vec(0, 0.505, 0.01), 0.022, 0.020, "metal", "body", "tap"
    )
    for x, mat in ((-0.09, "berry"), (0.09, "sky")):
        s.ellipsoid(FRONT @ vec(x, 0.415, -0.14), (0.028,) * 3, mat, "body", group=f"knob{x}")
    return {"main": "#e6e6ee", "sky": "#5fb4e8", "berry": "#d8323c"}


def bathtub(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(20)
    for t in np.linspace(0, 1, 10):
        for x in np.linspace(-0.20, 0.20, 9):
            size = 0.125 + 0.045 * t
            s.ellipsoid(
                turn @ vec(x * (0.95 + 0.12 * t), 0.09 + 0.20 * t, 0),
                (size, 0.030, size),
                "main",
                "body",
                turn,
                "tub",
            )
    for x in np.linspace(-0.215, 0.215, 9):
        s.ellipsoid(turn @ vec(x, 0.315, 0), (0.140, 0.012, 0.140), "sky", "body", turn, "water")
    for i in range(14):
        a = 2.4 * i
        s.ellipsoid(
            turn @ vec(0.25 * np.cos(a) * (0.4 + 0.045 * i), 0.335, 0.085 * np.sin(a)),
            (0.044 + 0.006 * (i % 3),) * 3,
            "eye_white",
            "body",
            group=f"foam{i % 4}",
        )
    for side in (-0.20, 0.20):
        s.tube(
            turn @ vec(side, 0.10, 0.09),
            turn @ vec(side * 1.15, 0.02, 0.12),
            0.030,
            0.022,
            "gold",
            "body",
            f"f{side}",
        )
    s.tube(turn @ vec(-0.35, 0.28, 0), turn @ vec(-0.35, 0.47, 0), 0.020, 0.020, "gold", "body", "tap")
    s.tube(turn @ vec(-0.35, 0.47, 0), turn @ vec(-0.25, 0.44, 0), 0.020, 0.022, "gold", "body", "tap")
    return {"main": "#ecebf2", "sky": "#6fc0ec"}


def toilet(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.40, -0.150, (0.160, 0.135, 0.070), "main", "tank")
    part(s, 0, 0.545, -0.150, (0.175, 0.018, 0.084), "main", "lid")
    part(s, -0.090, 0.470, -0.074, (0.028, 0.012, 0.012), "metal", "flush")
    at = FRONT @ vec(0, 0, 0.05)
    round_wall(s, 0.0, 0.14, 0.120, 0.090, "main", "foot", (at[0], at[2]))
    for t in np.linspace(0, 1, 7):
        s.ellipsoid(
            at + vec(0, 0.14 + 0.12 * t, 0),
            (0.100 + 0.055 * t, 0.028, 0.120 + 0.065 * t),
            "main",
            "body",
            FRONT,
            "bowl",
        )
    s.ellipsoid(at + vec(0, 0.285, 0), (0.170, 0.018, 0.200), "eye_white", "body", FRONT, "seat")
    s.ellipsoid(at + vec(0, 0.298, 0.010), (0.105, 0.012, 0.132), "sky", "body", FRONT, "water")
    return {"main": "#e6e6ee", "sky": "#5fb4e8"}


def safe(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.27, 0, (0.245, 0.240, 0.190), "main", "case")
    part(s, 0, 0.27, 0.194, (0.200, 0.195, 0.012), "main", "door")
    c = FRONT @ vec(0.030, 0.290, 0.210)
    for size, mat, z in ((0.085, "metal", 0.0), (0.058, "gunmetal", 0.016)):
        s.ellipsoid(c + FRONT @ vec(0, 0, z), (size, size, 0.016), mat, "body", FRONT, f"dial{size}")
    for a in range(0, 360, 60):
        n = FRONT @ rot_z(a)
        s.tube(
            c + n @ vec(0, 0.02, 0.03),
            c + n @ vec(0, 0.120, 0.03),
            0.013,
            0.015,
            "gold",
            "body",
            "wheel",
        )
    for y in (0.150, 0.390):
        part(s, -0.215, y, 0.200, (0.024, 0.044, 0.018), "metal", f"hinge{y}")
    for x in (-0.18, 0.18):
        part(s, x, 0.016, 0.12, (0.034, 0.016, 0.034), "outline", f"foot{x}")
    return {"main": "#5f6a80"}


def rug(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(24)
    for half, y, mat in (
        ((0.40, 0.010, 0.27), 0.012, "main"),
        ((0.355, 0.006, 0.225), 0.024, "gold"),
        ((0.325, 0.006, 0.195), 0.030, "main"),
    ):
        s.box(vec(0, y, 0), half, mat, "body", turn, f"mat{y}")
    s.box(vec(0, 0.038, 0), (0.115, 0.005, 0.115), "gold", "body", turn @ rot_y(45), "sign")
    s.box(vec(0, 0.044, 0), (0.070, 0.005, 0.070), "main", "body", turn @ rot_y(45), "sign2")
    for x in (-0.415, 0.415):
        for z in np.linspace(-0.25, 0.25, 11):
            s.box(turn @ vec(x, 0.010, z), (0.026, 0.008, 0.010), "eye_white", "body", turn, "fringe")
    return {"main": "#b02f3c"}


def arcade(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.20, 0, (0.175, 0.200, 0.180), "main", "base")
    part(s, 0, 0.56, -0.060, (0.175, 0.170, 0.120), "main", "head")
    part(s, 0, 0.775, -0.020, (0.180, 0.050, 0.160), "gold", "sign")
    for x in (-0.09, 0.0, 0.09):
        part(s, x, 0.775, 0.146, (0.032, 0.022, 0.006), "berry", "name")
    part(s, 0, 0.415, 0.075, (0.185, 0.020, 0.120), "gunmetal", "desk")
    f = FRONT @ rot_x(-14)
    s.box(FRONT @ vec(0, 0.580, 0.066), (0.150, 0.130, 0.012), "screen", "body", f, "glass")
    for x, y, mat in (
        (-0.07, 0.64, "leaf"),
        (0.0, 0.64, "leaf"),
        (0.07, 0.64, "leaf"),
        (0.02, 0.50, "sky"),
        (0.02, 0.565, "eye_white"),
    ):
        s.box(
            FRONT @ vec(x, y, 0.088 - 0.25 * (y - 0.58)), (0.022, 0.016, 0.006), mat, "body", f, "game"
        )
    s.tube(
        FRONT @ vec(-0.09, 0.43, 0.10),
        FRONT @ vec(-0.09, 0.49, 0.10),
        0.012,
        0.012,
        "metal",
        "body",
        "stick",
    )
    s.ellipsoid(FRONT @ vec(-0.09, 0.505, 0.10), (0.028,) * 3, "berry", "body", group="knob")
    for x, mat in ((0.03, "berry"), (0.09, "gold"), (0.145, "sky")):
        s.ellipsoid(FRONT @ vec(x, 0.440, 0.11), (0.022, 0.014, 0.022), mat, "body", group=f"b{x}")
    part(s, 0, 0.19, 0.182, (0.060, 0.070, 0.008), "gunmetal", "coins")
    return {
        "main": "#3f4fa8",
        "screen": "#141a34",
        "berry": "#e8405a",
        "leaf": "#62e08a",
        "sky": "#4fc0f0",
    }


# --- buildings --------------------------------------------------------------------------------------
def igloo(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 26):
        size = 0.34 * (1 - (0.98 * t) ** 2) ** 0.5
        s.ellipsoid(
            vec(0, 0.02 + 0.33 * t, -0.04),
            (size, 0.024, size),
            "main",
            "body",
            group=f"row{int(t * 4.2)}",
        )
    for i, y in enumerate((0.095, 0.180, 0.260)):  # the joints between the blocks of snow
        size = 0.34 * (1 - (0.98 * (y - 0.02) / 0.33) ** 2) ** 0.5
        loop(s, vec(0, y, -0.04), size - 0.004, 0.012, "seam", "seam", rot_x(90))
        above = 0.34 * (1 - (0.98 * (y + 0.055) / 0.33) ** 2) ** 0.5
        for a in range(-90 + 20 * (i % 2), 91, 40):
            s.tube(
                rot_y(a) @ vec(0, y, size) - vec(0, 0, 0.04),
                rot_y(a) @ vec(0, y + 0.075, above) - vec(0, 0, 0.04),
                0.010,
                0.010,
                "seam",
                "body",
                "seam",
            )
    turn = rot_y(16)
    for z in np.linspace(0.22, 0.38, 7):
        for t in np.linspace(0, 1, 9):
            size = 0.150 * (1 - (0.97 * t) ** 2) ** 0.5
            s.box(
                turn @ vec(0, 0.02 + 0.175 * t, z), (size, 0.014, 0.018), "main", "body", turn, "porch"
            )
    for t in np.linspace(0, 1, 9):
        size = 0.100 * (1 - (0.97 * t) ** 2) ** 0.5
        s.box(
            turn @ vec(0, 0.010 + 0.130 * t, 0.402),
            (size, 0.012, 0.006),
            "outline",
            "body",
            turn,
            "door",
        )
    return {"main": "#d4e8f6", "seam": "#92b4d0"}


def pyramid(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(34)
    for i in range(9):
        size = 0.40 * (1 - i / 9)
        s.box(vec(0, 0.032 + 0.058 * i, 0), (size, 0.031, size), "main", "body", turn, f"step{i}")
    s.box(turn @ vec(0, 0.080, 0.365), (0.066, 0.080, 0.055), "main", "body", turn, "gate")
    s.box(turn @ vec(0, 0.068, 0.424), (0.040, 0.062, 0.006), "outline", "body", turn, "door")
    s.box(vec(0, 0.565, 0), (0.040, 0.026, 0.040), "gold", "body", turn, "tip")
    return {"main": "#d8b068"}


def temple(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-22)
    for i in range(3):
        part(
            s,
            0,
            0.022 + 0.040 * i,
            0,
            (0.390 - 0.028 * i, 0.021, 0.270 - 0.028 * i),
            "main",
            f"step{i}",
            turn,
        )
    part(s, 0, 0.270, -0.04, (0.230, 0.150, 0.130), "stone", "hall", turn)
    part(s, 0, 0.230, 0.094, (0.052, 0.110, 0.008), "outline", "door", turn)
    for x in (-0.280, -0.095, 0.095, 0.280):
        at = turn @ vec(x, 0, 0.175)
        round_wall(s, 0.125, 0.425, 0.036, 0.032, "main", f"col{x}", (at[0], at[2]))
        part(s, x, 0.425, 0.175, (0.048, 0.014, 0.046), "main", f"cap{x}", turn)
    for z in (0.02, -0.17):
        at = turn @ vec(0.280, 0, z)
        round_wall(s, 0.125, 0.425, 0.036, 0.032, "main", f"col{z}", (at[0], at[2]))
    part(s, 0, 0.460, 0, (0.345, 0.024, 0.235), "main", "beam", turn)
    for t in np.linspace(0, 1, 12):
        part(s, 0, 0.490 + 0.130 * t, 0, (0.355 * (1 - t) + 0.006, 0.010, 0.245), "main", "gable", turn)
    s.ellipsoid(turn @ vec(0, 0.530, 0.248), (0.040, 0.040, 0.010), "gold", "body", turn, "sun")
    return {"main": "#e4dcc8", "stone": "#a8a0a0"}


def wall(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(18)
    part(s, 0, 0.19, 0, (0.400, 0.190, 0.085), "main", "wall", turn)
    for side in (-0.084, 0.084):
        for row in range(4):  # dark seams between the stones
            y = 0.095 * (row + 1)
            if row < 3:
                part(s, 0, y, side, (0.400, 0.008, 0.006), "seam", "seam", turn)
            for i in range(5):
                part(
                    s,
                    -0.34 + 0.16 * i + 0.08 * (row % 2),
                    y - 0.048,
                    side,
                    (0.008, 0.046, 0.006),
                    "seam",
                    "seam",
                    turn,
                )
    part(s, 0, 0.395, 0, (0.412, 0.020, 0.100), "main", "walk", turn)
    for x in (-0.340, -0.113, 0.113, 0.340):
        part(s, x, 0.470, 0.052, (0.068, 0.062, 0.044), "main", f"tooth{x}", turn)
    return {"main": "#8f95a8", "seam": "#5a5f74"}


def _block(
    s: Scene, half: tuple[float, float, float], rows: int, columns: int, glass: str = "sky"
) -> None:
    """A building with a grid of windows on its two visible sides."""
    x0, high, z0 = half
    part(s, 0, high, 0, half, "main", "block")
    part(s, 0, 2 * high + 0.012, 0, (x0 + 0.018, 0.018, z0 + 0.018), "main", "roof")
    for row in range(rows):
        y = 0.215 + (2 * high - 0.26) * row / max(1, rows - 1)
        for i in range(columns):
            t = (i + 0.5) / columns * 2 - 1
            lit = "flame_core" if (row * 5 + i * 3) % 7 == 0 else glass
            part(s, t * x0 * 0.92, y, z0 + 0.004, (x0 * 0.56 / columns, 0.034, 0.006), lit, f"w{row}{i}")
            part(
                s,
                -x0 - 0.004,
                y,
                t * z0 * 0.92,
                (0.006, 0.034, z0 * 0.56 / columns),
                glass,
                f"v{row}{i}",
            )


def building(s: Scene, r: random.Random) -> Colours:
    _block(s, (0.205, 0.400, 0.180), 6, 4)
    part(s, 0, 0.070, 0.186, (0.056, 0.070, 0.008), "outline", "door")
    part(s, 0.07, 0.865, -0.04, (0.060, 0.044, 0.050), "metal", "machine")
    s.tube(
        FRONT @ vec(-0.10, 0.83, 0),
        FRONT @ vec(-0.10, 0.97, 0),
        0.010,
        0.008,
        "gunmetal",
        "body",
        "aerial",
    )
    return {"main": "#8a94b0", "sky": "#4f86c0"}


def hospital(s: Scene, r: random.Random) -> Colours:
    _block(s, (0.300, 0.235, 0.190), 2, 5)
    part(s, 0, 0.300, 0.195, (0.095, 0.300, 0.016), "main", "tower")
    for a, b in ((0.056, 0.020), (0.020, 0.056)):
        part(s, 0, 0.505, 0.216, (a, b, 0.008), "cross", "cross")
    part(s, 0, 0.075, 0.214, (0.056, 0.074, 0.008), "sky", "door")
    part(s, 0, 0.165, 0.250, (0.100, 0.012, 0.055), "cross", "porch")
    return {"main": "#eceff4", "cross": "#d8304a", "sky": "#5fa8d8"}


def school(s: Scene, r: random.Random) -> Colours:
    _block(s, (0.330, 0.190, 0.170), 2, 6)
    part(s, 0, 0.245, 0.180, (0.090, 0.245, 0.030), "main", "tower")
    for t in np.linspace(0, 1, 10):
        part(s, 0, 0.500 + 0.110 * t, 0.170, (0.118 * (1 - t) + 0.005, 0.010, 0.060), "roof", "peak")
    s.ellipsoid(FRONT @ vec(0, 0.420, 0.214), (0.046, 0.046, 0.010), "eye_white", "body", FRONT, "clock")
    for a in (0, -110):
        n = FRONT @ rot_z(a)
        s.tube(
            FRONT @ vec(0, 0.420, 0.226),
            FRONT @ vec(0, 0.420, 0.226) + n @ vec(0, 0.030, 0),
            0.007,
            0.006,
            "outline",
            "body",
            "hands",
        )
    part(s, 0, 0.080, 0.214, (0.048, 0.080, 0.008), "wood", "door")
    s.tube(FRONT @ vec(0, 0.60, 0.17), FRONT @ vec(0, 0.80, 0.17), 0.009, 0.008, "metal", "body", "mast")
    part(s, 0.058, 0.765, 0.17, (0.052, 0.032, 0.005), "gold", "flag")
    return {"main": "#c8704a", "roof": "#5a4a6a", "sky": "#bfe4f4"}


def shop(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.255, -0.02, (0.290, 0.255, 0.170), "cream", "body")
    part(s, 0, 0.525, -0.02, (0.310, 0.022, 0.190), "main", "roof")
    part(s, 0, 0.455, 0.158, (0.215, 0.046, 0.014), "main", "sign")
    for i, wide in enumerate((0.030, 0.045, 0.024, 0.040)):
        part(s, -0.120 + 0.080 * i, 0.455, 0.176, (wide, 0.014, 0.004), "eye_white", "name")
    slope = FRONT @ rot_x(30)
    for i in range(7):
        mat = "main" if i % 2 == 0 else "eye_white"
        s.box(
            FRONT @ vec(-0.258 + 0.086 * i, 0.345, 0.205),
            (0.043, 0.014, 0.080),
            mat,
            "roof",
            slope,
            f"s{i}",
        )
        s.ellipsoid(
            FRONT @ vec(-0.258 + 0.086 * i, 0.295, 0.276),
            (0.043, 0.026, 0.012),
            mat,
            "roof",
            FRONT,
            f"s{i}",
        )
    part(s, -0.100, 0.165, 0.154, (0.150, 0.095, 0.008), "sky", "glass")
    part(s, 0.180, 0.135, 0.154, (0.066, 0.135, 0.008), "wood", "door")
    for i, x in enumerate((-0.200, -0.120, -0.040)):
        s.ellipsoid(
            FRONT @ vec(x, 0.110, 0.168),
            (0.030, 0.034, 0.014),
            ("berry", "gold", "leaf")[i],
            "body",
            group=f"goods{i}",
        )
    return {
        "main": "#3f8a5a",
        "cream": "#ecdcb8",
        "sky": "#9fd8f0",
        "berry": "#d8323c",
        "leaf": "#62ae44",
    }


# --- street and machines ----------------------------------------------------------------------------
def gas_pump(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.022, 0, (0.200, 0.022, 0.150), "stone", "kerb")
    part(s, 0, 0.330, 0, (0.150, 0.290, 0.105), "main", "case")
    part(s, 0, 0.665, 0, (0.165, 0.050, 0.115), "eye_white", "head")
    part(s, 0, 0.500, 0.108, (0.108, 0.070, 0.008), "screen", "panel")
    for y in (0.525, 0.480):
        part(s, 0, y, 0.118, (0.074, 0.012, 0.004), "leaf", "digits")
    part(s, 0, 0.270, 0.108, (0.108, 0.100, 0.008), "eye_white", "plate")
    s.tube(
        FRONT @ vec(0, 0.225, 0.118), FRONT @ vec(0, 0.325, 0.118), 0.040, 0.006, "main", "body", "drop"
    )
    for t in np.linspace(0, 1, 20):
        s.ellipsoid(
            FRONT @ vec(0.170 + 0.090 * np.sin(np.pi * t), 0.52 - 0.44 * np.sin(np.pi * t * 0.75), 0.03),
            (0.018,) * 3,
            "outline",
            "body",
            group="hose",
        )
    s.tube(
        FRONT @ vec(0.175, 0.36, 0.05),
        FRONT @ vec(0.215, 0.250, 0.05),
        0.028,
        0.020,
        "gunmetal",
        "body",
        "gun",
    )
    return {"main": "#d8323c", "screen": "#1f2a3c", "leaf": "#62e08a"}


def hydrant(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.05, 0.170, 0.170, "main", "foot")
    round_wall(s, 0.05, 0.36, 0.115, 0.115, "main", "post")
    round_wall(s, 0.36, 0.40, 0.150, 0.150, "main", "collar")
    s.ellipsoid(vec(0, 0.40, 0), (0.125, 0.105, 0.125), "main", "body", group="dome")
    round_wall(s, 0.50, 0.545, 0.034, 0.034, "metal", "nut")
    for a in (-90, 90):
        d = rot_y(a) @ vec(0, 0, 1)
        s.tube(
            vec(0, 0.27, 0) + d * 0.09,
            vec(0, 0.27, 0) + d * 0.185,
            0.050,
            0.050,
            "main",
            "body",
            f"arm{a}",
        )
        s.tube(
            vec(0, 0.27, 0) + d * 0.180,
            vec(0, 0.27, 0) + d * 0.210,
            0.038,
            0.034,
            "metal",
            "body",
            f"cap{a}",
        )
    s.tube(vec(0, 0.23, 0.10), vec(0, 0.23, 0.165), 0.066, 0.066, "main", "body", "front")
    s.ellipsoid(vec(0, 0.23, 0.172), (0.048, 0.048, 0.014), "metal", "body", group="cap")
    return {"main": "#d8302c"}


def barrier(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(16)
    for x in (-0.270, 0.270):
        for z in (-0.10, 0.10):
            s.tube(
                turn @ vec(x, 0.42, 0),
                turn @ vec(x, 0.02, z),
                0.022,
                0.022,
                "gunmetal",
                "body",
                f"leg{x}{z}",
            )
        s.ellipsoid(
            turn @ vec(x, 0.475, 0), (0.044, 0.050, 0.034), "flame_core", "body", group=f"light{x}"
        )
    for y in (0.355, 0.205):
        part(s, 0, y, 0.030, (0.360, 0.056, 0.016), "eye_white", f"board{y}", turn)
        for i in range(5):
            s.box(
                turn @ vec(-0.290 + 0.145 * i, y, 0.044),
                (0.030, 0.056, 0.008),
                "main",
                "body",
                turn,
                f"stripe{y}",
            )
    return {"main": "#e8562a"}


def solar_panel(s: Scene, r: random.Random) -> Colours:
    f = FRONT @ rot_x(-38)
    c = FRONT @ vec(0, 0.33, 0)
    s.box(c, (0.360, 0.220, 0.016), "metal", "body", f, "frame")
    for column in range(5):
        for y in range(3):
            s.box(
                c + f @ vec(-0.276 + 0.138 * column, -0.138 + 0.138 * y, 0.018),
                (0.062, 0.062, 0.006),
                "main",
                "body",
                f,
                f"cell{(column + y) % 2}",
            )
    for x in (-0.20, 0.20):
        s.tube(
            FRONT @ vec(x, 0.0, -0.10),
            FRONT @ vec(x, 0.40, -0.10),
            0.020,
            0.020,
            "gunmetal",
            "body",
            f"p{x}",
        )
        s.tube(
            FRONT @ vec(x, 0.0, 0.14),
            FRONT @ vec(x, 0.18, 0.14),
            0.020,
            0.020,
            "gunmetal",
            "body",
            f"q{x}",
        )
    return {"main": "#2f58a8"}


def wind_turbine(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0.0, 0), vec(0, 0.62, 0), 0.040, 0.022, "main", "body", "tower")
    s.tube(
        rot_y(20) @ vec(0, 0.635, -0.10),
        rot_y(20) @ vec(0, 0.635, 0.06),
        0.034,
        0.040,
        "main",
        "body",
        "engine",
    )
    hub = rot_y(20) @ vec(0, 0.635, 0.085)
    for a in (15, 135, 255):
        n = rot_y(20) @ rot_z(a)
        for t in np.linspace(0, 1, 14):
            s.box(
                hub + n @ vec(0.010, 0.02 + 0.33 * t, 0),
                (0.036 * (1 - 0.75 * t), 0.014, 0.008),
                "main",
                "sails",
                n,
                f"blade{a}",
            )
        s.box(hub + n @ vec(0.004, 0.315, 0.002), (0.018, 0.020, 0.009), "berry", "sails", n, f"tip{a}")
    s.ellipsoid(hub, (0.036,) * 3, "metal", "sails", group="hub")
    return {"main": "#eef0f4", "berry": "#d8323c"}


def drone(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(28)
    s.ellipsoid(vec(0, 0.24, 0), (0.135, 0.070, 0.160), "main", "body", turn, "hull")
    s.ellipsoid(turn @ vec(0, 0.190, 0.100), (0.050,) * 3, "outline", "body", group="eye")
    s.ellipsoid(turn @ vec(0, 0.190, 0.146), (0.022, 0.022, 0.014), "berry", "body", group="lens")
    for x in (-1, 1):
        for z in (-1, 1):
            tip = turn @ vec(x * 0.265, 0.275, z * 0.215)
            s.tube(
                turn @ vec(x * 0.08, 0.250, z * 0.07),
                tip,
                0.024,
                0.020,
                "gunmetal",
                "body",
                f"arm{x}{z}",
            )
            s.tube(tip, tip + vec(0, 0.045, 0), 0.028, 0.022, "gunmetal", "body", f"motor{x}{z}")
            s.ellipsoid(
                tip + vec(0, 0.058, 0),
                (0.135, 0.008, 0.026),
                "metal",
                "rotor",
                rot_y(30 * x + 50 * z),
                f"rotor{x}{z}",
            )
        s.tube(
            turn @ vec(x * 0.09, 0.19, 0),
            turn @ vec(x * 0.13, 0.07, 0),
            0.013,
            0.013,
            "gunmetal",
            "body",
            f"s{x}",
        )
        s.tube(
            turn @ vec(x * 0.13, 0.07, -0.12),
            turn @ vec(x * 0.13, 0.07, 0.12),
            0.014,
            0.014,
            "gunmetal",
            "body",
            f"s{x}",
        )
    return {"main": "#d8dce6", "berry": "#e83a3a"}


def satellite(s: Scene, r: random.Random) -> Colours:
    turn = rot_z(-18) @ rot_y(24)
    c = vec(0, 0.38, 0)
    s.box(c, (0.090, 0.115, 0.090), "main", "body", turn, "hull")
    for sign in (-1, 1):
        s.tube(c, c + turn @ vec(sign * 0.18, 0, 0), 0.014, 0.014, "metal", "body", "axis")
        s.box(
            c + turn @ vec(sign * 0.300, 0, 0),
            (0.135, 0.090, 0.010),
            "metal",
            "body",
            turn,
            f"panel{sign}",
        )
        for x in range(3):
            for y in (-1, 1):
                s.box(
                    c + turn @ vec(sign * (0.215 + 0.085 * x), y * 0.043, 0.012),
                    (0.036, 0.036, 0.004),
                    "sky",
                    "body",
                    turn,
                    f"cell{sign}",
                )
    s.tube(
        c + turn @ vec(0, 0.10, 0), c + turn @ vec(0, 0.17, 0.03), 0.016, 0.016, "metal", "body", "neck"
    )
    dish = turn @ rot_x(35)
    for t in np.linspace(0, 1, 6):
        size = 0.105 * t**0.5 + 0.01
        s.ellipsoid(
            c + turn @ vec(0, 0.17, 0.03) + dish @ vec(0, 0.055 * t, 0),
            (size, 0.012, size),
            "eye_white",
            "body",
            dish,
            "dish",
        )
    s.ellipsoid(c + turn @ vec(0, 0, 0.096), (0.040, 0.040, 0.014), "berry", "body", group="lamp")
    return {"main": "#d8a83a", "sky": "#2f68c0", "berry": "#e83a3a"}


def raft(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(24)
    for i, x in enumerate(np.linspace(-0.27, 0.27, 6)):
        s.tube(
            turn @ vec(x, 0.062, -0.32 + 0.02 * (i % 2)),
            turn @ vec(x, 0.062, 0.32 - 0.025 * (i % 3)),
            0.054,
            0.054,
            "main",
            "body",
            f"log{i}",
        )
        s.ellipsoid(
            turn @ vec(x, 0.062, 0.33 - 0.025 * (i % 3)),
            (0.038, 0.038, 0.012),
            "cream",
            "body",
            turn,
            f"e{i}",
        )
    for z in (-0.20, 0.18):
        part(s, 0, 0.122, z, (0.335, 0.018, 0.028), "wood", f"bar{z}", turn)
    s.tube(turn @ vec(0, 0.11, -0.06), turn @ vec(0, 0.72, -0.06), 0.022, 0.018, "wood", "body", "mast")
    for t in np.linspace(0, 1, 12):
        part(
            s,
            0,
            0.32 + 0.33 * t,
            -0.030 + 0.055 * np.sin(np.pi * t),
            (0.205 - 0.03 * t, 0.018, 0.010),
            "sail",
            "sail",
            turn,
        )
    return {"main": "#a8743c", "cream": "#e8c890", "sail": "#efe4c8"}


def wheel(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-28)
    c = vec(0, 0.32, 0)
    loop(s, c, 0.270, 0.036, "main", "rim", turn)
    loop(s, c, 0.300, 0.020, "gunmetal", "band", turn)
    for a in range(0, 180, 30):
        n = turn @ rot_z(a)
        s.tube(
            c - n @ vec(0, 0.25, 0), c + n @ vec(0, 0.25, 0), 0.020, 0.020, "main", "body", f"spoke{a}"
        )
    s.ellipsoid(c, (0.070, 0.070, 0.055), "main", "body", turn, "hub")
    s.ellipsoid(c + turn @ vec(0, 0, 0.050), (0.032, 0.032, 0.020), "gunmetal", "body", turn, "pin")
    return {"main": "#a06a3c"}


def pipe(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.33, 0.205, 0.205, "main", "tube")
    round_wall(s, 0.33, 0.48, 0.255, 0.255, "main", "lip")
    round_wall(s, 0.482, 0.490, 0.185, 0.185, "outline", "mouth")
    return {"main": "#3fae4a"}


def push_button(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.10, 0.310, 0.275, "gunmetal", "foot")
    round_wall(s, 0.10, 0.14, 0.235, 0.235, "metal", "ring")
    round_wall(s, 0.14, 0.23, 0.200, 0.195, "main", "cap")
    s.ellipsoid(vec(0, 0.235, 0), (0.193, 0.052, 0.193), "main", "body", group="cap")
    s.ellipsoid(
        vec(-0.075, 0.272, 0.050), (0.046, 0.014, 0.030), "eye_white", "body", rot_y(30), "glint"
    )
    return {"main": "#e0302c"}


def bear_trap(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.035, 0.105, 0.105, "gunmetal", "plate")
    for side in (-1, 1):
        for t in np.linspace(0, 1, 21):
            a = np.pi * t
            at = vec(0.300 * np.cos(a), 0.05 + 0.030 * np.sin(a), side * 0.300 * np.sin(a))
            s.ellipsoid(at, (0.026,) * 3, "main", "body", group=f"jaw{side}")
            if 2 < int(t * 20) < 18 and int(t * 20) % 2:
                s.tube(
                    at, at + vec(0, 0.105, side * 0.020), 0.028, 0.003, "main", "body", f"tooth{t}{side}"
                )
    for x in (-0.33, 0.33):
        s.box(vec(x, 0.035, 0), (0.070, 0.026, 0.044), "gunmetal", "body", group=f"spring{x}")
    return {"main": "#9aa2b4"}


def wheelchair(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-38)
    part(s, 0, 0.300, 0, (0.150, 0.026, 0.150), "main", "seat", turn)
    part(s, 0, 0.470, -0.145, (0.150, 0.150, 0.020), "main", "back", turn)
    for x in (-0.195, 0.195):
        c = turn @ vec(x, 0.215, -0.050)
        loop(s, c, 0.190, 0.024, "outline", f"tyre{x}", turn @ rot_y(90), "wheels")
        for a in range(0, 180, 45):
            n = turn @ rot_x(a) @ vec(0, 0.17, 0)
            s.tube(c - n, c + n, 0.008, 0.008, "metal", "wheels", f"spoke{x}")
        s.ellipsoid(c, (0.034,) * 3, "metal", "wheels", group=f"hub{x}")
        s.ellipsoid(
            turn @ vec(x * 0.8, 0.055, 0.235), (0.050,) * 3, "outline", "wheels", group=f"small{x}"
        )
        s.tube(
            turn @ vec(x * 0.8, 0.055, 0.235),
            turn @ vec(x * 0.8, 0.30, 0.14),
            0.016,
            0.016,
            "metal",
            "body",
            f"f{x}",
        )
        s.tube(
            turn @ vec(x * 0.85, 0.425, -0.14),
            turn @ vec(x * 0.85, 0.425, 0.12),
            0.024,
            0.024,
            "gunmetal",
            "body",
            f"arm{x}",
        )
        s.tube(
            turn @ vec(x * 0.75, 0.615, -0.145),
            turn @ vec(x * 0.75, 0.625, -0.245),
            0.020,
            0.022,
            "outline",
            "body",
            f"grip{x}",
        )
    part(s, 0, 0.075, 0.270, (0.120, 0.012, 0.050), "gunmetal", "step", turn)
    return {"main": "#3f6fc0"}


def shopping_cart(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-34)
    for i in range(6):
        t = i / 5
        y, wide, deep = 0.235 + 0.230 * t, 0.130 + 0.035 * t, 0.180 + 0.060 * t
        for x in (-wide, wide):
            s.tube(
                turn @ vec(x, y, -deep), turn @ vec(x, y, deep), 0.011, 0.011, "main", "body", f"row{i}"
            )
        for z in (-deep, deep):
            s.tube(
                turn @ vec(-wide, y, z), turn @ vec(wide, y, z), 0.011, 0.011, "main", "body", f"row{i}"
            )
    for u in np.linspace(-1, 1, 6):
        for sign in (-1, 1):
            s.tube(
                turn @ vec(sign * 0.130, 0.235, u * 0.18),
                turn @ vec(sign * 0.165, 0.465, u * 0.24),
                0.010,
                0.010,
                "main",
                "body",
                f"rib{sign}",
            )
        s.tube(
            turn @ vec(u * 0.130, 0.235, 0.18),
            turn @ vec(u * 0.165, 0.465, 0.24),
            0.010,
            0.010,
            "main",
            "body",
            "ribf",
        )
        s.tube(
            turn @ vec(u * 0.130, 0.235, -0.18),
            turn @ vec(u * 0.130, 0.235, 0.18),
            0.010,
            0.010,
            "main",
            "body",
            "floor",
        )
    for x in (-0.13, 0.13):
        for z in (-0.17, 0.17):
            s.tube(
                turn @ vec(x, 0.235, z),
                turn @ vec(x, 0.075, z),
                0.014,
                0.014,
                "gunmetal",
                "body",
                f"leg{x}{z}",
            )
            s.ellipsoid(turn @ vec(x, 0.045, z), (0.044,) * 3, "outline", "wheels", group=f"w{x}{z}")
        s.tube(
            turn @ vec(x * 1.25, 0.465, -0.24),
            turn @ vec(x * 1.25, 0.555, -0.31),
            0.014,
            0.014,
            "gunmetal",
            "body",
            f"h{x}",
        )
    s.tube(
        turn @ vec(-0.18, 0.555, -0.31),
        turn @ vec(0.18, 0.555, -0.31),
        0.024,
        0.024,
        "berry",
        "body",
        "bar",
    )
    return {"main": "#a8b0c0", "berry": "#d8323c"}


# --- plants and sky ---------------------------------------------------------------------------------
def xmas_tree(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.10, 0.105, 0.125, "berry", "pot")
    round_wall(s, 0.10, 0.17, 0.040, 0.040, "wood", "trunk")
    for i in range(4):
        y, size = 0.17 + 0.145 * i, 0.270 - 0.056 * i
        for t in np.linspace(0, 1, 10):
            s.ellipsoid(
                vec(0, y + 0.185 * t, 0),
                (size * (1 - t) + 0.012, 0.020, size * (1 - t) + 0.012),
                "main",
                "body",
                group=f"tier{i}",
            )
        for j in range(5):
            a = rot_y(72 * j + 31 * i)
            s.ellipsoid(
                a @ vec(0, y + 0.030, size * 0.88),
                (0.030,) * 3,
                ("berry", "gold", "sky")[(i + j) % 3],
                "body",
                group=f"ball{i}{j}",
            )
    for point in range(0, 360, 72):
        s.tube(
            vec(0, 0.825, 0.01),
            vec(0, 0.825, 0.01) + rot_z(point) @ vec(0, 0.072, 0),
            0.028,
            0.006,
            "flame_core",
            "body",
            "star",
        )
    return {"main": "#2f8a4a", "berry": "#d8303c", "sky": "#4fa8e8"}


def wheat(s: Scene, r: random.Random) -> Colours:
    for i, lean in enumerate((-20, -10, 0, 10, 20, -5, 6)):
        f = rot_z(-lean) @ rot_x(8 if i > 4 else 0)
        base = vec(lean * 0.0030, 0, 0.03 if i > 4 else 0)
        tall = 0.40 + 0.03 * (i % 3)
        s.tube(base, base + f @ vec(0, tall, 0), 0.010, 0.009, "main", "body", f"stem{i}")
        for j in range(6):
            for sign in (-1, 1):
                s.ellipsoid(
                    base + f @ vec(sign * 0.022, tall - 0.01 + 0.031 * j, 0.004),
                    (0.017, 0.026, 0.017),
                    "main",
                    "body",
                    f @ rot_z(-sign * 22),
                    f"ear{i}{j % 2}",
                )
    loop(s, vec(0, 0.17, 0.015), 0.052, 0.018, "berry", "tie", rot_x(90))
    return {"main": "#e0b040", "berry": "#b8443c"}


def sunflower(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0.0, 0), vec(0.01, 0.52, 0), 0.022, 0.018, "leaf", "body", "stem")
    for sign, y in ((-1, 0.17), (1, 0.25)):
        s.ellipsoid(
            vec(sign * 0.105, y, 0.01),
            (0.110, 0.048, 0.022),
            "leaf",
            "body",
            rot_z(sign * 24),
            f"leaf{sign}",
        )
    f = rot_x(-10)
    c = vec(0.01, 0.62, 0.03)
    for ring, count, long in ((0, 14, 0.150), (1, 14, 0.125)):
        for i in range(count):
            n = f @ rot_z(360 / count * (i + ring / 2))
            s.ellipsoid(
                c + n @ vec(0, long, 0.012 * ring),
                (0.034, 0.078, 0.014),
                "main",
                "body",
                n,
                f"p{ring}{i % 2}",
            )
    s.ellipsoid(c + f @ vec(0, 0, 0.022), (0.100, 0.100, 0.034), "wood", "body", f, "face")
    for i in range(16):
        a, out = 2.4 * i, 0.020 * i**0.5
        s.ellipsoid(
            c + f @ vec(out * np.cos(a), out * np.sin(a), 0.056),
            (0.010, 0.010, 0.006),
            "gold",
            "body",
            group="seeds",
        )
    return {"main": "#f4c02c", "leaf": "#4f9f42"}


def bamboo(s: Scene, r: random.Random) -> Colours:
    for i, (x, z, tall) in enumerate(((-0.13, 0, 0.66), (0.0, 0.05, 0.80), (0.12, -0.03, 0.58))):
        count = int(tall / 0.13)
        for j in range(count):
            y = 0.130 * j
            s.tube(
                vec(x, y + 0.006, z),
                vec(x, y + 0.122, z),
                0.036,
                0.034,
                "main",
                "body",
                f"cane{i}{j % 2}",
            )
            s.ellipsoid(vec(x, y + 0.126, z), (0.042, 0.012, 0.042), "main", "body", group=f"knot{i}{j}")
        for j, sign in ((count - 1, 1), (count - 2, -1), (count - 3, 1)):
            for a in (12, 38):
                f = rot_z(sign * a)
                s.ellipsoid(
                    vec(x, 0.13 * j + 0.13, z + 0.03) + f @ vec(sign * 0.095, 0, 0),
                    (0.085, 0.024, 0.012),
                    "leaf",
                    "body",
                    f,
                    f"leaf{i}{j}{a}",
                )
    return {"main": "#8abf4a", "leaf": "#3f9a44"}


def logs(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-34)
    for i, (x, y) in enumerate(
        ((-0.165, 0.080), (0.0, 0.080), (0.165, 0.080), (-0.082, 0.220), (0.082, 0.220), (0.0, 0.360))
    ):
        s.tube(
            turn @ vec(x, y, -0.25),
            turn @ vec(x, y, 0.22 + 0.02 * (i % 2)),
            0.080,
            0.080,
            "main",
            "body",
            f"log{i}",
        )
        for size, mat, z in ((0.070, "cream", 0.292), (0.042, "main", 0.296), (0.026, "cream", 0.300)):
            s.ellipsoid(
                turn @ vec(x, y, z + 0.02 * (i % 2)),
                (size, size, 0.012),
                mat,
                "body",
                turn,
                f"end{i}{size}",
            )
    return {"main": "#8a5a34", "cream": "#e8c48c"}


def nest(s: Scene, r: random.Random) -> Colours:
    for i in range(5):
        size = 0.215 + 0.028 * i
        for a in np.linspace(0, 2 * np.pi, 26, endpoint=False):
            n = vec(size * np.sin(a), 0.035 + 0.042 * i, size * np.cos(a))
            s.ellipsoid(
                n,
                (0.052, 0.022, 0.030),
                "main",
                "body",
                rot_y(np.degrees(a) + r.uniform(-25, 25)),
                f"twig{i}{int(a * 5) % 3}",
            )
    round_wall(s, 0.05, 0.12, 0.20, 0.22, "wood", "bowl")
    for i, (x, z) in enumerate(((-0.095, 0.02), (0.090, 0.04), (0.0, -0.09))):
        s.ellipsoid(
            vec(x, 0.225, z), (0.088, 0.108, 0.088), "egg", "body", rot_z(-12 * i + 10), f"egg{i}"
        )
    return {"main": "#a8763c", "egg": "#a8dce8"}


def volcano(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 26):
        size = 0.400 - 0.265 * t**0.62
        for a in range(0, 360, 60):
            n = rot_y(a + 14) @ vec(0, 0, size * 0.22)
            s.ellipsoid(
                vec(n[0], 0.015 + 0.42 * t, n[2]),
                (size * 0.83, 0.022, size * 0.83),
                "main",
                "body",
                group=f"cone{int(t * 3)}",
            )
    round_wall(s, 0.440, 0.452, 0.108, 0.108, "flame_core", "lava")
    for a, long in ((12, 0.85), (-42, 0.55), (62, 0.45)):
        for t in np.linspace(0, long, 18):
            size = 0.400 - 0.265 * (1 - t) ** 0.62
            wave = a + 8 * np.sin(9 * t)
            s.ellipsoid(
                rot_y(wave) @ vec(0, 0.445 - 0.42 * t, size * 1.02),
                (0.036 + 0.012 * t, 0.024, 0.024),
                "flame" if t > 0.25 else "flame_core",
                "flame",
                group=f"flow{a}",
            )
    for i, (x, y, puff) in enumerate(
        ((0.0, 0.56, 0.080), (0.09, 0.66, 0.095), (-0.06, 0.70, 0.080), (0.04, 0.80, 0.075))
    ):
        s.ellipsoid(vec(x, y, -0.03), (puff,) * 3, "smoke", "smoke", group=f"puff{i}")
    return {"main": "#6a4a48", "smoke": "#8a8694"}


def cloud(s: Scene, r: random.Random) -> Colours:
    for x, y, size in (
        (-0.25, 0.16, 0.125),
        (-0.09, 0.24, 0.175),
        (0.10, 0.22, 0.150),
        (0.26, 0.155, 0.115),
        (0.0, 0.13, 0.130),
        (-0.14, 0.12, 0.110),
        (0.15, 0.12, 0.110),
    ):
        s.ellipsoid(vec(x, y, 0), (size, size * 0.92, size), "main", "body", group="puff")
    return {"main": "#eef4fc"}


def sun(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.38, 0)
    s.ellipsoid(c, (0.205,) * 3, "main", "body", group="disc")
    for a in range(0, 360, 30):
        n = rot_z(a)
        long = 0.355 if a % 60 == 0 else 0.310
        s.tube(c + n @ vec(0, 0.240, 0), c + n @ vec(0, long, 0), 0.036, 0.006, "ray", "body", f"ray{a}")
    return {"main": "#ffc832", "ray": "#f8932a"}


def moon(s: Scene, r: random.Random) -> Colours:
    c = vec(0.05, 0.34, 0)
    for a in np.linspace(-118, 118, 41):  # a crescent, thick in the middle
        t = abs(a) / 118
        size = 0.090 * (1 - t**2.2) + 0.008
        s.ellipsoid(
            c + rot_z(a + 100) @ vec(0, 0.245 + 0.030 * t, 0),
            (size,) * 3,
            "main",
            "body",
            group="crescent",
        )
    for x, y, long in ((0.13, 0.42, 0.040), (0.21, 0.26, 0.030)):
        for point in range(0, 360, 90):
            s.tube(
                vec(x, y, 0),
                vec(x, y, 0) + rot_z(point) @ vec(0, long * 1.7, 0),
                long * 0.6,
                0.003,
                "eye_white",
                "body",
                f"star{x}",
            )
    return {"main": "#f4dc8a"}


PLACES: list[tuple[str, str, Builder]] = [
    ("wheelchair", r"cadeira de rodas|wheelchair", wheelchair),
    ("xmas_tree", r"arvore de natal|pinheiro de natal|christmas tree", xmas_tree),
    ("vase", r"\bvasos?\b(?! sanitario| de flor)|\bjarros?\b|\banfora|\bvase\b|\burn\b", vase),
    ("clock", r"\brelogio|\bdespertador|\bclock", clock),
    ("radio", r"\bradio\b|caixa de som|boombox", radio),
    ("piano", r"\bpianos?\b", piano),
    ("painting", r"\bquadros?\b|\bpintura|\bpainting", painting),
    ("mirror", r"\bespelho|\bmirror", mirror),
    ("window", r"\bjanelas?\b|\bwindow", window),
    ("fireplace", r"\blareira|fireplace", fireplace),
    ("sink", r"\bpias?\b|\blavatorio|\bsink\b", sink),
    ("bathtub", r"\bbanheira|bath ?tub", bathtub),
    ("toilet", r"vaso sanitario|\bprivada|\btoilet", toilet),
    ("safe", r"\bcofre|\bsafe\b|\bvault", safe),
    ("rug", r"\btapete|\brug\b|\bcarpet", rug),
    ("arcade", r"\bfliperama|maquina de jogo|\barcade", arcade),
    ("igloo", r"\biglu\b|\bigloo", igloo),
    ("pyramid", r"\bpiramide|\bpyramid", pyramid),
    ("temple", r"\btemplo|\btemple", temple),
    ("wall", r"\bmuralha|\bmuros?\b|\bparede|\bwall\b", wall),
    ("hospital", r"\bhospital", hospital),
    ("school", r"\bescola|\bschool", school),
    ("shop", r"\blojas?\b|\bmercad(?:o|inho)|\bpadaria|\bfarmacia|\bshop\b|\bstore\b", shop),
    ("building", r"\bpredios?\b|\bedificio|arranha.ceu|skyscraper|\bbuilding", building),
    ("gas_pump", r"bomba de (?:gasolina|combustivel)|posto de gasolina|gas (?:pump|station)", gas_pump),
    ("hydrant", r"\bhidrante|\bhydrant", hydrant),
    ("barrier", r"\bbarreira|\bcavalete|\bbarrier|road block", barrier),
    ("solar_panel", r"pain(?:el|eis) sola\w+|solar panel", solar_panel),
    ("wind_turbine", r"turbina eolica|\baerogerador|wind turbine", wind_turbine),
    ("drone", r"\bdrones?\b", drone),
    ("satellite", r"\bsatelite|\bsatellite", satellite),
    ("raft", r"\bjangada|\bbalsas?\b|\braft\b", raft),
    ("wheel", r"\brodas? de (?:madeira|carroca)|^rodas?\b|\bwheel\b", wheel),
    ("pipe", r"\bcanos?\b|\btubula\w+|\bpipe\b", pipe),
    ("push_button", r"\bbota(?:o|es)\b|\bbutton", push_button),
    ("bear_trap", r"armadilhas?\b(?! de espinho)|\bbear trap|\btrap\b", bear_trap),
    ("shopping_cart", r"carrinho de (?:compras?|mercado|supermercado)|shopping cart", shopping_cart),
    ("wheat", r"\btrigo|\bwheat", wheat),
    ("sunflower", r"\bgirassol|\bgirassois|sunflower", sunflower),
    ("bamboo", r"\bbambu|\bbamboo", bamboo),
    ("logs", r"\blenha|\btoras?\b|\btroncos?\b|\blogs?\b|firewood", logs),
    ("nest", r"\bninhos?\b|\bnest\b", nest),
    ("volcano", r"\bvulcao|\bvulcoes|\bvolcano", volcano),
    ("cloud", r"\bnuve(?:m|ns)\b|\bclouds?\b", cloud),
    ("sun", r"\bsol\b|\bsun\b", sun),
    ("moon", r"\blua\b|\bmoon\b", moon),
]
