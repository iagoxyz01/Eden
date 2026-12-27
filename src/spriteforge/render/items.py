"""Small things that a player picks up: fruit, treasure, tools, toys and clothes."""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.goods import FRONT, ONE, Builder, Colours, loop, part, round_wall
from spriteforge.render.raster import Scene, rot_x, rot_y, rot_z, vec


# --- fruit and sweets -------------------------------------------------------------------------------
def orange(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.24, 0), (0.225, 0.215, 0.22), "main", "body", group="fruit")
    s.ellipsoid(vec(-0.01, 0.450, 0.03), (0.030, 0.014, 0.030), "wood", "body", group="stalk")
    s.ellipsoid(vec(0.10, 0.475, 0.02), (0.095, 0.020, 0.048), "leaf", "body", rot_z(16), "leaf")
    return {"main": "#f0902a", "leaf": "#5aa63e"}


def strawberry(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 12):
        size = 0.050 + 0.165 * np.sin(np.pi * 0.62 * t)
        s.ellipsoid(
            vec(0, 0.06 + 0.33 * t, 0), (size, 0.055, size * 0.92), "main", "body", group="fruit"
        )
    for y, xs in ((0.33, (-0.12, 0.0, 0.12)), (0.24, (-0.07, 0.07)), (0.15, (-0.03, 0.05))):
        for x in xs:
            s.ellipsoid(
                vec(x, y, 0.200 - 0.9 * x * x - 0.45 * abs(0.33 - y)),
                (0.013, 0.020, 0.030),
                "gold",
                "body",
                group="seed",
            )
    for a in range(0, 360, 60):
        s.tube(
            vec(0, 0.45, 0), rot_y(a + 20) @ vec(0, 0.415, 0.165), 0.045, 0.012, "leaf", "body", f"l{a}"
        )
    s.tube(vec(0, 0.45, 0), vec(0.03, 0.54, 0), 0.018, 0.016, "leaf", "body", "stalk")
    return {"main": "#e0304a", "leaf": "#4f9f42"}


def cherries(s: Scene, r: random.Random) -> Colours:
    for x, y in ((-0.135, 0.14), (0.135, 0.12)):
        s.ellipsoid(vec(x, y, 0), (0.128,) * 3, "main", "body", group=f"fruit{x}")
        s.ellipsoid(
            vec(x - 0.045, y + 0.050, 0.108), (0.022, 0.028, 0.012), "eye_white", "body", group="glint"
        )
        s.tube(
            vec(x, y + 0.11, 0), vec(0.04 + x * 0.25, 0.40, 0), 0.015, 0.014, "leaf", "body", f"stalk{x}"
        )
        s.tube(
            vec(0.04 + x * 0.25, 0.40, 0), vec(0.05, 0.53, 0), 0.014, 0.018, "leaf", "body", f"stalk{x}"
        )
    s.ellipsoid(vec(0.17, 0.52, 0), (0.125, 0.052, 0.022), "leaf", "body", rot_z(-12), "leaf")
    return {"main": "#c8203c", "leaf": "#4f9f42"}


def grapes(s: Scene, r: random.Random) -> Colours:
    for row, count in enumerate((4, 5, 4, 3, 2, 1)):
        for i in range(count):
            for z in (0.045, -0.045) if count > 1 else (0.0,):
                s.ellipsoid(
                    vec((i - (count - 1) / 2) * 0.098, 0.43 - 0.078 * row, z),
                    (0.060,) * 3,
                    "main",
                    "body",
                    group=f"g{row}{i}{z}",
                )
    s.tube(vec(0, 0.46, 0), vec(0.03, 0.58, 0), 0.018, 0.020, "wood", "body", "stalk")
    s.ellipsoid(vec(0.13, 0.535, 0.03), (0.110, 0.055, 0.022), "leaf", "body", rot_z(12), "leaf")
    return {"main": "#7a46b0", "leaf": "#5aa63e"}


def watermelon(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-14) @ rot_z(-10)
    c = vec(0, 0.36, 0)
    for mat, size, deep in (("leaf", 0.330, 0.060), ("eye_white", 0.292, 0.066), ("main", 0.270, 0.072)):
        for y in np.linspace(0, 1, 15):  # half a disc, flat side up
            wide = size * (1 - y * y) ** 0.5 + 0.004
            s.box(c + f @ vec(0, -size * y, 0), (wide, 0.016, deep), mat, "body", f, mat)
    for x, down in (
        (-0.15, 0.055),
        (-0.05, 0.075),
        (0.06, 0.060),
        (0.16, 0.070),
        (-0.09, 0.150),
        (0.02, 0.165),
        (0.11, 0.145),
    ):
        s.ellipsoid(c + f @ vec(x, -down, 0.074), (0.013, 0.022, 0.008), "outline", "body", f, "seed")
    return {"main": "#e8445a", "leaf": "#3f8f46"}


def ice_cream(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 18):
        size = 0.012 + 0.140 * t
        s.ellipsoid(
            vec(0, 0.03 + 0.34 * t, 0), (size, 0.024, size), "wafer", "body", group=f"w{int(t * 5)}"
        )
    scoops = ((0.0, 0.46, 0.165, "main"), (0.0, 0.64, 0.135, "cream"))
    for x, y, ball, mat in scoops:
        s.ellipsoid(vec(x, y, 0), (ball,) * 3, mat, "body", group=mat)
        for a in range(0, 360, 45):
            s.ellipsoid(
                rot_y(a) @ vec(0, y - ball * 0.55, ball * 0.80),
                (0.045, 0.034, 0.045),
                mat,
                "body",
                group=mat,
            )
    s.ellipsoid(vec(0.02, 0.795, 0.02), (0.044,) * 3, "berry", "body", group="cherry")
    return {"main": "#f08ab0", "cream": "#f8ecd0", "wafer": "#d09a50", "berry": "#c8203c"}


def donut(s: Scene, r: random.Random) -> Colours:
    turn = rot_x(-46)
    c = vec(0, 0.22, 0)
    loop(s, c, 0.170, 0.095, "dough", "dough", turn)
    loop(s, c + turn @ vec(0, 0, 0.036), 0.170, 0.084, "main", "icing", turn)
    for i in range(13):
        a = 2.4 * i
        at = c + turn @ vec(
            (0.135 + 0.075 * (i % 2)) * np.sin(a), (0.135 + 0.075 * (i % 2)) * np.cos(a), 0.108
        )
        s.ellipsoid(
            at,
            (0.024, 0.012, 0.012),
            ("sky", "gold", "eye_white")[i % 3],
            "body",
            rot_z(50 * i),
            f"s{i}",
        )
    return {"main": "#f07aa8", "dough": "#d0944c", "sky": "#4fa8e0"}


def cup(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.03, 0.235, 0.255, "main", "saucer")
    round_wall(s, 0.04, 0.27, 0.115, 0.165, "main", "cup")
    round_wall(s, 0.262, 0.274, 0.142, 0.142, "coffee", "coffee")
    loop(s, vec(0.190, 0.165, 0), 0.062, 0.020, "main", "grip")
    for x in (-0.05, 0.05):
        for t in np.linspace(0, 1, 9):
            s.ellipsoid(
                vec(x + 0.026 * np.sin(7 * t + x * 20), 0.35 + 0.17 * t, 0),
                (0.014,) * 3,
                "eye_white",
                "steam",
                group=f"steam{x}",
            )
    return {"main": "#e8e4ea", "coffee": "#5a3420"}


# --- treasure ---------------------------------------------------------------------------------------
def ingot(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-28)
    for i, (x, y) in enumerate(((-0.155, 0), (0.155, 0), (0, 0.135))):
        for t in np.linspace(0, 1, 6):
            s.box(
                turn @ vec(x, y + 0.012 + 0.110 * t, 0),
                (0.145 - 0.045 * t, 0.012, 0.260 - 0.045 * t),
                "main",
                "body",
                turn,
                f"bar{i}",
            )
    return {"main": "#f0b830"}


def goblet(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.05, 0.150, 0.110, "main", "foot")
    round_wall(s, 0.05, 0.20, 0.040, 0.034, "main", "stem")
    s.ellipsoid(vec(0, 0.145, 0), (0.060, 0.034, 0.060), "main", "body", group="knob")
    for t in np.linspace(0, 1, 11):
        size = 0.175 * (1 - (1 - t) ** 2.4) ** 0.5 + 0.02
        s.ellipsoid(vec(0, 0.21 + 0.24 * t, 0), (size, 0.026, size), "main", "body", group="bowl")
    round_wall(s, 0.460, 0.472, 0.160, 0.160, "berry", "wine")
    for a in (-50, 0, 50):
        s.ellipsoid(
            rot_y(a) @ vec(0, 0.355, 0.178), (0.032, 0.038, 0.020), "gem", "body", rot_y(a), f"gem{a}"
        )
    return {"main": "#e8b83a", "berry": "#8f2038", "gem": "#d8323c"}


def necklace(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 23):
        a = np.radians(152 * t)
        s.ellipsoid(
            vec(0.195 * np.sin(a), 0.42 - 0.215 * np.cos(a), 0),
            (0.024,) * 3,
            "main",
            "body",
            group=f"link{round(t * 11)}",
        )
    f = rot_z(45)
    s.box(vec(0, 0.115, 0.02), (0.085, 0.085, 0.026), "main", "body", f, "mount")
    s.box(vec(0, 0.115, 0.050), (0.058, 0.058, 0.020), "gem", "body", f, "gem")
    s.ellipsoid(vec(-0.022, 0.140, 0.074), (0.016,) * 3, "eye_white", "body", group="glint")
    return {"main": "#e8b83a", "gem": r.choice(["#3fb8e0", "#46c06a", "#b050d8"])}


def medal(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        f = rot_z(sign * 24)
        s.box(vec(sign * 0.080, 0.45, 0), (0.052, 0.165, 0.012), "ribbon", "body", f, f"ribbon{sign}")
        s.box(
            vec(sign * 0.080, 0.45, 0.010),
            (0.016, 0.165, 0.008),
            "eye_white",
            "body",
            f,
            f"stripe{sign}",
        )
    f = rot_x(90)
    for depth, size in ((0.0, 0.175), (0.022, 0.135)):
        s.ellipsoid(vec(0, 0.18, 0.03 + depth), (size, 0.026, size), "main", "body", f, f"disc{depth}")
    for a in range(0, 360, 72):
        s.tube(
            vec(0, 0.18, 0.082),
            vec(0, 0.18, 0.082) + rot_z(a) @ vec(0, 0.082, 0),
            0.030,
            0.006,
            "flame_core",
            "body",
            "star",
        )
    return {"main": "#e8b83a", "ribbon": "#c8323c"}


def crystal_ball(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.05, 0.185, 0.170, "gold", "foot")
    round_wall(s, 0.05, 0.12, 0.120, 0.150, "gold", "foot")
    s.ellipsoid(vec(0, 0.32, 0), (0.215,) * 3, "main", "body", group="ball")
    s.ellipsoid(vec(-0.085, 0.42, 0.158), (0.050, 0.036, 0.020), "eye_white", "body", rot_z(35), "glint")
    for t in np.linspace(0, 1, 16):
        a = 7.5 * t
        s.ellipsoid(
            vec(0.115 * t * np.cos(a), 0.30 + 0.115 * t * np.sin(a), 0.212 - 0.055 * t),
            (0.020, 0.020, 0.014),
            "swirl",
            "body",
            group="swirl",
        )
    return {"main": "#7a5ad8", "swirl": "#d8b8f8"}


# --- instruments of a traveller ---------------------------------------------------------------------
def compass(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-34)
    c = vec(0, 0.28, 0)
    for depth, size, mat in ((0.0, 0.245, "main"), (0.030, 0.245, "main"), (0.052, 0.200, "eye_white")):
        s.ellipsoid(c + f @ vec(0, 0, depth), (size, size, 0.026), mat, "body", f, mat)
    for a in range(0, 360, 90):
        s.box(
            c + f @ rot_z(a) @ vec(0, 0.160, 0.076),
            (0.012, 0.022, 0.006),
            "wood",
            "body",
            f @ rot_z(a),
            "tick",
        )
    for a, mat in ((-35, "berry"), (145, "sky")):
        n = f @ rot_z(a)
        s.tube(c + n @ vec(0, 0.0, 0.086), c + n @ vec(0, 0.150, 0.086), 0.036, 0.004, mat, "body", mat)
    s.ellipsoid(c + f @ vec(0, 0, 0.100), (0.022,) * 3, "gold", "body", group="pin")
    loop(s, c + f @ vec(0, 0.290, 0.01), 0.044, 0.014, "main", "eye", f)
    return {"main": "#c89238", "berry": "#d8323c", "sky": "#4a5a80"}


def hourglass(s: Scene, r: random.Random) -> Colours:
    for y in (0.02, 0.56):
        round_wall(s, y - 0.02, y + 0.025, 0.175, 0.175, "main", f"cap{y}")
    for a in (30, 150, 270):
        s.tube(
            rot_y(a) @ vec(0, 0.03, 0.150),
            rot_y(a) @ vec(0, 0.55, 0.150),
            0.016,
            0.016,
            "main",
            "body",
            f"post{a}",
        )
    for t in np.linspace(0, 1, 26):
        y = 0.055 + 0.47 * t
        size = 0.016 + 0.112 * abs(2 * t - 1) ** 0.65
        sand = t < 0.24 or 0.5 < t < 0.78
        s.ellipsoid(
            vec(0, y, 0),
            (size, 0.018, size),
            "sand" if sand else "glass",
            "body",
            group="sand" if sand else "glass",
        )
    s.tube(vec(0, 0.15, 0.03), vec(0, 0.29, 0.03), 0.008, 0.008, "sand", "body", "fall")
    return {"main": "#94603a", "sand": "#f0c860", "glass": "#cfe8f4"}


def bell(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.055, 0), (0.060,) * 3, "wood", "body", group="clapper")
    for t in np.linspace(0, 1, 16):
        size = 0.255 - 0.115 * min(1, t * 1.9) ** 0.7 - 0.080 * max(0, t - 0.55) ** 1.4 * 3
        s.ellipsoid(
            vec(0, 0.09 + 0.33 * t, 0),
            (max(size, 0.03), 0.028, max(size, 0.03)),
            "main",
            "body",
            group="lip" if t < 0.12 else "bell",
        )
    loop(s, vec(0, 0.480, 0), 0.050, 0.020, "main", "eye")
    return {"main": "#e8b030"}


def feather(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-38)
    c = vec(-0.16, 0.04, 0)
    for t in np.linspace(0, 1, 24):
        wide = 0.085 * np.sin(np.pi * (0.12 + 0.86 * t)) ** 0.7 + 0.004
        bend = 0.06 * t * t
        for sign in (-1, 1):
            s.box(
                c + f @ vec(bend + sign * wide / 2, 0.16 + 0.42 * t - 0.03, 0),
                (wide / 2, 0.016, 0.010),
                "main",
                "body",
                f @ rot_z(sign * 28),
                f"vane{sign}{int(t * 4)}",
            )
        s.ellipsoid(
            c + f @ vec(bend, 0.13 + 0.42 * t, 0.014),
            (0.009, 0.014, 0.010),
            "eye_white",
            "body",
            group="quill",
        )
    s.tube(c, c + f @ vec(0, 0.15, 0.01), 0.008, 0.011, "eye_white", "body", "quill")
    return {"main": "#4f8fd8"}


def rope(s: Scene, r: random.Random) -> Colours:
    for i in range(4):
        size = 0.215 - 0.012 * (i % 2)
        for a in np.linspace(0, 2 * np.pi, 40, endpoint=False):
            s.ellipsoid(
                vec(size * np.sin(a), 0.045 + 0.072 * i, size * np.cos(a)),
                (0.046,) * 3,
                "main",
                "body",
                group=f"turn{i}{int(a * 4) % 2}",
            )
    for t in np.linspace(0, 1, 9):
        s.ellipsoid(
            vec(0.17 + 0.17 * t, 0.29 - 0.25 * t**0.7, 0.17),
            (0.034,) * 3,
            "main",
            "body",
            group=f"end{int(t * 8) % 2}",
        )
    return {"main": "#c8a060"}


def anchor(s: Scene, r: random.Random) -> Colours:
    loop(s, vec(0, 0.62, 0), 0.060, 0.022, "main", "eye")
    s.tube(vec(0, 0.56, 0), vec(0, 0.07, 0), 0.036, 0.042, "main", "body", "shank")
    s.tube(vec(-0.155, 0.47, 0), vec(0.155, 0.47, 0), 0.028, 0.028, "main", "body", "stock")
    for t in np.linspace(-1, 1, 25):
        a = np.radians(72 * t)
        s.ellipsoid(
            vec(0.27 * np.sin(a), 0.33 - 0.275 * np.cos(a), 0),
            (0.036,) * 3,
            "main",
            "body",
            group="arms",
        )
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.225, 0.20, 0),
            vec(sign * 0.300, 0.345, 0),
            0.075,
            0.006,
            "main",
            "body",
            f"f{sign}",
        )
    return {"main": "#6b7690"}


def fishing_rod(s: Scene, r: random.Random) -> Colours:
    a, b, c = vec(-0.22, 0.03, 0), vec(0.05, 0.42, 0), vec(0.27, 0.62, 0)
    s.tube(a, b, 0.026, 0.017, "main", "body", "rod")
    s.tube(b, c, 0.017, 0.009, "main", "body", "rod")
    s.tube(a, a + vec(0.085, 0.123, 0), 0.036, 0.034, "cork", "body", "grip")
    s.ellipsoid(vec(-0.065, 0.185, 0.03), (0.060, 0.060, 0.030), "metal", "body", group="reel")
    s.tube(c, vec(0.29, 0.20, 0), 0.006, 0.006, "eye_white", "body", "line")
    s.ellipsoid(vec(0.29, 0.20, 0), (0.044,) * 3, "berry", "body", group="float")
    s.ellipsoid(vec(0.29, 0.170, 0), (0.042, 0.032, 0.042), "eye_white", "body", group="float2")
    s.tube(vec(0.29, 0.14, 0), vec(0.29, 0.055, 0), 0.010, 0.010, "metal", "body", "hook")
    s.tube(vec(0.29, 0.055, 0), vec(0.245, 0.085, 0), 0.010, 0.008, "metal", "body", "hook")
    return {"main": "#94603a", "cork": "#d8a868", "berry": "#d8323c"}


def fish(s: Scene, r: random.Random) -> Colours:
    f = rot_z(14)
    c = vec(0.03, 0.22, 0)
    for t in np.linspace(-1, 1, 19):
        size = 0.150 * (1 - t * t) ** 0.6 + 0.018
        s.ellipsoid(c + f @ vec(0.25 * t, 0, 0), (0.040, size, size * 0.55), "main", "body", f, "body")
        if abs(t) < 0.75:
            s.ellipsoid(
                c + f @ vec(0.25 * t, -size * 0.55, 0.02),
                (0.040, size * 0.42, size * 0.50),
                "eye_white",
                "body",
                f,
                "belly",
            )
    for sign in (-1, 1):
        s.tube(
            c + f @ vec(-0.23, 0, 0),
            c + f @ vec(-0.375, sign * 0.120, 0),
            0.022,
            0.048,
            "fin",
            "body",
            f"tail{sign}",
        )
    s.tube(c + f @ vec(0.06, 0.12, 0), c + f @ vec(-0.09, 0.200, 0), 0.046, 0.020, "fin", "body", "back")
    s.ellipsoid(
        c + f @ vec(0.0, -0.035, 0.095), (0.062, 0.032, 0.012), "fin", "body", f @ rot_z(28), "side"
    )
    s.ellipsoid(
        c + f @ vec(0.155, 0.040, 0.085), (0.034, 0.034, 0.020), "eye_white", "body", group="eye"
    )
    s.ellipsoid(
        c + f @ vec(0.163, 0.040, 0.105), (0.018, 0.020, 0.012), "outline", "body", group="pupil"
    )
    return {"main": "#4f9fd0", "fin": "#2f6fa8"}


# --- machines and tools -----------------------------------------------------------------------------
def gear(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-24)
    c = vec(0, 0.28, 0)
    for size in (0.110, 0.145, 0.180):
        loop(s, c, size, 0.038, "main", "wheel", turn)
    for a in range(0, 360, 45):
        f = turn @ rot_z(a)
        s.box(c + f @ vec(0, 0.232, 0), (0.044, 0.038, 0.038), "main", "body", f, "teeth")
    return {"main": "#a8864a"}


def spring(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.045, 0.200, 0.200, "gunmetal", "foot")
    for t in np.linspace(0, 1, 110):
        a = 2 * np.pi * 4 * t
        s.ellipsoid(
            vec(0.140 * np.sin(a), 0.07 + 0.31 * t, 0.140 * np.cos(a)),
            (0.026,) * 3,
            "metal",
            "body",
            group=f"coil{int(t * 4)}",
        )
    round_wall(s, 0.40, 0.46, 0.215, 0.215, "main", "pad")
    return {"main": "#d8323c"}


def battery(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.10, 0.145, 0.145, "outline", "base")
    round_wall(s, 0.10, 0.44, 0.145, 0.145, "main", "case")
    round_wall(s, 0.44, 0.49, 0.140, 0.130, "metal", "top")
    round_wall(s, 0.49, 0.54, 0.055, 0.055, "metal", "pole")
    for a, b in (
        (vec(0.035, 0.40, 0.15), vec(-0.045, 0.275, 0.155)),
        (vec(-0.045, 0.275, 0.155), vec(0.045, 0.265, 0.155)),
        (vec(0.045, 0.265, 0.155), vec(-0.035, 0.145, 0.150)),
    ):
        s.tube(a, b, 0.020, 0.020, "flame_core", "body", "bolt")
    return {"main": "#46a860"}


def extinguisher(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.40, 0.130, 0.130, "main", "tank")
    s.ellipsoid(vec(0, 0.40, 0), (0.130, 0.080, 0.130), "main", "body", group="tank")
    round_wall(s, 0.47, 0.53, 0.040, 0.040, "gunmetal", "neck")
    s.box(vec(-0.05, 0.575, 0), (0.105, 0.016, 0.028), "gunmetal", "body", rot_z(-14), "lever")
    s.box(vec(-0.05, 0.530, 0), (0.090, 0.014, 0.026), "gunmetal", "body", rot_z(8), "handle")
    for t in np.linspace(0, 1, 16):
        s.ellipsoid(
            vec(0.05 + 0.145 * np.sin(np.pi * 0.62 * t), 0.53 - 0.36 * t * t, 0.05),
            (0.020,) * 3,
            "outline",
            "body",
            group="hose",
        )
    s.tube(vec(0.185, 0.18, 0.05), vec(0.185, 0.06, 0.05), 0.024, 0.044, "outline", "body", "horn")
    s.box(vec(0, 0.23, 0.115), (0.075, 0.065, 0.024), "eye_white", "body", ONE, "label")
    return {"main": "#d8302c"}


def phone(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-16) @ rot_y(20) @ rot_z(-8)
    c = vec(0, 0.31, 0)
    s.box(c, (0.145, 0.275, 0.022), "main", "body", f, "case")
    s.box(c + f @ vec(0, 0.012, 0.024), (0.122, 0.220, 0.006), "screen", "body", f, "glass")
    for row in range(3):
        for column in range(3):
            s.box(
                c + f @ vec(-0.072 + 0.072 * column, 0.075 - 0.080 * row, 0.034),
                (0.026, 0.026, 0.004),
                ("leaf", "gold", "berry", "sky")[(row * 3 + column + row) % 4],
                "body",
                f,
                f"app{row}{column}",
            )
    s.box(c + f @ vec(0, 0.175, 0.034), (0.085, 0.014, 0.004), "eye_white", "body", f, "bar")
    s.ellipsoid(c + f @ vec(0, -0.242, 0.024), (0.018, 0.018, 0.006), "metal", "body", f, "button")
    return {
        "main": "#3a3d4e",
        "screen": "#23385c",
        "leaf": "#4fd06a",
        "berry": "#e8506a",
        "sky": "#4fa8e0",
    }


def camera(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.19, 0, (0.245, 0.155, 0.085), "main", "case")
    part(s, 0, 0.300, 0, (0.248, 0.040, 0.088), "metal", "top")
    part(s, 0, 0.365, 0, (0.075, 0.032, 0.060), "metal", "finder")
    part(s, 0.175, 0.350, 0, (0.032, 0.016, 0.032), "berry", "shutter")
    f = FRONT @ rot_x(90)
    for i, (size, mat) in enumerate(((0.120, "metal"), (0.105, "outline"), (0.080, "sky"))):
        s.ellipsoid(
            FRONT @ vec(0, 0.180, 0.100 + 0.034 * i), (size, 0.030, size), mat, "body", f, f"lens{i}"
        )
    s.ellipsoid(
        FRONT @ vec(-0.030, 0.210, 0.198), (0.020, 0.020, 0.012), "eye_white", "body", group="glint"
    )
    part(s, -0.170, 0.300, 0.092, (0.040, 0.022, 0.006), "flame_core", "flash")
    return {"main": "#3f3a4a", "berry": "#d8323c", "sky": "#3f7fc0"}


def pan(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.02, 0.25, 0.215, 0.225, "main", "pot")
    round_wall(s, 0.255, 0.275, 0.240, 0.232, "main", "rim")
    s.ellipsoid(vec(0, 0.275, 0), (0.220, 0.075, 0.220), "metal", "body", group="lid")
    s.ellipsoid(vec(0, 0.365, 0), (0.040, 0.030, 0.040), "outline", "body", group="grip")
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.225, 0.215, 0.03),
            vec(sign * 0.315, 0.225, 0.03),
            0.022,
            0.026,
            "outline",
            "body",
            f"ear{sign}",
        )
    return {"main": "#c8482f"}


def pencil(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-42)
    c = vec(-0.18, 0.03, 0)
    s.tube(c, c + f @ vec(0, 0.05, 0), 0.006, 0.022, "outline", "body", "lead")
    s.tube(c + f @ vec(0, 0.05, 0), c + f @ vec(0, 0.14, 0), 0.024, 0.056, "cream", "body", "wood")
    s.tube(c + f @ vec(0, 0.14, 0), c + f @ vec(0, 0.46, 0), 0.056, 0.056, "main", "body", "shaft")
    s.tube(c + f @ vec(0, 0.46, 0), c + f @ vec(0, 0.51, 0), 0.058, 0.058, "metal", "body", "band")
    s.tube(c + f @ vec(0, 0.51, 0), c + f @ vec(0, 0.565, 0), 0.056, 0.050, "rubber", "body", "rubber")
    return {"main": "#f0b830", "cream": "#ecc890", "rubber": "#e87a90"}


def letter(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-22) @ rot_z(-8)
    c = vec(0, 0.24, 0)
    s.box(c, (0.275, 0.185, 0.014), "main", "body", f, "sheet")
    for sign in (-1, 1):
        s.tube(
            c + f @ vec(sign * 0.268, 0.178, 0.016),
            c + f @ vec(0, -0.015, 0.018),
            0.010,
            0.010,
            "wood",
            "body",
            "flap",
        )
        s.tube(
            c + f @ vec(sign * 0.268, -0.178, 0.014),
            c + f @ vec(sign * 0.085, 0.015, 0.014),
            0.007,
            0.007,
            "wood",
            "body",
            "fold",
        )
    s.ellipsoid(c + f @ vec(0, -0.010, 0.024), (0.056, 0.056, 0.018), "berry", "body", f, "seal")
    return {"main": "#f4ead0", "wood": "#b89a6a", "berry": "#c8283c"}


# --- toys and clothes -------------------------------------------------------------------------------
def die(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(32)
    s.box(vec(0, 0.20, 0), (0.180,) * 3, "main", "body", turn, "cube")
    spots = {1: ((0, 0),), 2: ((-1, 1), (1, -1)), 3: ((-1, 1), (0, 0), (1, -1))}
    for x, y in spots[3]:
        s.ellipsoid(
            turn @ vec(x * 0.09, 0.20 + y * 0.09, 0.182),
            (0.036, 0.036, 0.010),
            "outline",
            "body",
            turn,
            "spot",
        )
    for z, y in spots[2]:
        s.ellipsoid(
            turn @ vec(-0.182, 0.20 + y * 0.09, z * 0.09),
            (0.010, 0.036, 0.036),
            "outline",
            "body",
            turn,
            "spot",
        )
        s.ellipsoid(
            turn @ vec(0.182, 0.20 + y * 0.09, z * 0.09),
            (0.010, 0.036, 0.036),
            "outline",
            "body",
            turn,
            "spot",
        )
    s.ellipsoid(turn @ vec(0, 0.382, 0), (0.044, 0.010, 0.044), "berry", "body", turn, "spot")
    return {"main": "#f0ece4", "berry": "#d8323c"}


def pawn(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.07, 0.175, 0.165, "main", "foot")
    round_wall(s, 0.07, 0.11, 0.135, 0.120, "main", "step")
    round_wall(s, 0.11, 0.34, 0.110, 0.055, "main", "body")
    round_wall(s, 0.34, 0.37, 0.100, 0.100, "main", "collar")
    s.ellipsoid(vec(0, 0.47, 0), (0.115,) * 3, "main", "body", group="head")
    return {"main": "#ece0c8"}


def cards(s: Scene, r: random.Random) -> Colours:
    for i, a in enumerate((26, 4, -18)):
        f = rot_x(-8) @ rot_z(a)
        c = vec(0, 0.02, 0.028 * i) + f @ vec(0, 0.30, 0)
        s.box(c, (0.135, 0.200, 0.008), "eye_white", "body", f, f"card{i}")
        if i < 2:
            s.ellipsoid(
                c + f @ vec(-0.095, 0.150, 0.012), (0.024, 0.030, 0.006), "outline", "body", f, f"m{i}"
            )
        else:
            for sign in (-1, 1):
                s.ellipsoid(
                    c + f @ vec(sign * 0.030, 0.022, 0.012),
                    (0.040, 0.036, 0.008),
                    "main",
                    "body",
                    f,
                    "h",
                )
            s.tube(
                c + f @ vec(0, 0.005, 0.012),
                c + f @ vec(0, -0.060, 0.012),
                0.050,
                0.006,
                "main",
                "body",
                "h",
            )
            for x, y in ((-0.100, 0.160), (0.100, -0.160)):
                s.ellipsoid(c + f @ vec(x, y, 0.012), (0.018, 0.024, 0.006), "main", "body", f, "pip")
    return {"main": "#d8283c"}


def spinning_top(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-12)
    s.tube(f @ vec(0, 0.0, 0), f @ vec(0, 0.07, 0), 0.010, 0.034, "metal", "body", "tip")
    for i, t in enumerate(np.linspace(0, 1, 14)):
        size = 0.045 + 0.190 * t**0.8
        s.ellipsoid(
            f @ vec(0, 0.08 + 0.22 * t, 0),
            (size, 0.022, size),
            ("main", "gold", "sky")[i // 5 % 3],
            "body",
            f,
            f"band{i // 5}",
        )
    s.ellipsoid(f @ vec(0, 0.31, 0), (0.225, 0.055, 0.225), "main", "body", f, "lid")
    s.tube(f @ vec(0, 0.34, 0), f @ vec(0, 0.48, 0), 0.026, 0.022, "wood", "body", "stem")
    return {"main": "#d8323c", "sky": "#3f8fd0"}


def balloon(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.62, 0), (0.185, 0.200, 0.185), "main", "body", group="air")
    s.tube(vec(0, 0.56, 0), vec(0, 0.420, 0), 0.160, 0.030, "main", "body", "air")
    s.tube(vec(0, 0.425, 0), vec(0, 0.385, 0), 0.012, 0.034, "main", "body", "knot")
    s.ellipsoid(
        vec(-0.080, 0.70, 0.148), (0.032, 0.048, 0.016), "eye_white", "body", rot_z(-25), "glint"
    )
    for t in np.linspace(0, 1, 26):
        s.ellipsoid(
            vec(0.030 * np.sin(9 * t), 0.38 - 0.37 * t, 0),
            (0.008, 0.012, 0.008),
            "eye_white",
            "body",
            group="string",
        )
    return {"main": "#e0384a"}


def gift(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.155, 0, (0.200, 0.155, 0.200), "main", "box")
    part(s, 0, 0.330, 0, (0.222, 0.036, 0.222), "main", "lid")
    for half in ((0.040, 0.158, 0.204), (0.204, 0.158, 0.040)):
        part(s, 0, 0.155, 0, half, "ribbon", "ribbon")
    for half in ((0.042, 0.040, 0.227), (0.227, 0.040, 0.042)):
        part(s, 0, 0.330, 0, half, "ribbon", "ribbon2")
    for sign in (-1, 1):
        s.ellipsoid(
            vec(sign * 0.085, 0.435, 0.02),
            (0.090, 0.050, 0.045),
            "ribbon",
            "body",
            rot_z(sign * 24),
            f"bow{sign}",
        )
    s.ellipsoid(vec(0, 0.405, 0.03), (0.038,) * 3, "ribbon", "body", group="knot")
    return {"main": "#d8303c", "ribbon": "#f0c040"}


def umbrella(s: Scene, r: random.Random) -> Colours:
    f = rot_z(16)
    s.tube(f @ vec(0, 0.08, 0), f @ vec(0, 0.72, 0), 0.015, 0.015, "wood", "body", "stick")
    for t in np.linspace(0, 1, 8):
        bend = np.pi * t
        s.ellipsoid(
            f @ vec(0.045 - 0.045 * np.cos(bend), 0.08 - 0.055 * np.sin(bend), 0),
            (0.018,) * 3,
            "wood",
            "body",
            group="stick",
        )
    for t in np.linspace(0, 1, 13):
        size = 0.330 * (1 - t**2.2) ** 0.5 + 0.004
        for i in range(8):
            a = rot_y(45 * i + 22)
            s.box(
                f @ (vec(0, 0.44 + 0.21 * t, 0) + a @ vec(0, 0, size * 0.88)),
                (size * 0.385, 0.014, 0.024),
                "main" if i % 2 else "eye_white",
                "body",
                f @ a,
                f"side{i}",
            )
    return {"main": "#d8323c"}


def hat(s: Scene, r: random.Random) -> Colours:
    f = rot_z(6)
    s.ellipsoid(f @ vec(0, 0.05, 0), (0.330, 0.036, 0.270), "main", "body", f, "brim")
    for t in np.linspace(0, 1, 15):
        size = 0.180 * (1 - t) ** 0.8 + 0.016
        s.ellipsoid(
            vec(0.115 * t**3, 0.07 + 0.40 * t, 0), (size, 0.034, size), "main", "body", group="cone"
        )
    round_wall(s, 0.085, 0.140, 0.188, 0.172, "band", "band")
    s.box(vec(0, 0.112, 0.188), (0.040, 0.034, 0.012), "gold", "body", ONE, "buckle")
    return {"main": "#4f3f8a", "band": "#c8482f"}


def cap(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-38)
    for t in np.linspace(0, 1, 14):  # a dome, cut flat where the head goes
        size = 0.215 * (1 - (0.97 * t) ** 2.4) ** 0.5
        for i in range(6):
            a = rot_y(60 * i + 30)
            s.ellipsoid(
                turn @ a @ vec(0, 0.085 + 0.225 * t, size * 0.30),
                (size * 0.62, 0.022, size * 0.70),
                "main",
                "body",
                turn @ a,
                f"panel{i % 2}",
            )
    for x in np.linspace(-1, 1, 15):
        deep = 0.185 * (1 - x * x) ** 0.5
        s.box(
            turn @ vec(0.185 * x, 0.098 - 0.020 * x * x, 0.165 + deep / 2),
            (0.016, 0.016, deep / 2 + 0.02),
            "peak",
            "body",
            turn,
            "peak",
        )
    s.ellipsoid(vec(0, 0.318, 0), (0.028, 0.018, 0.028), "peak", "body", group="button")
    s.ellipsoid(turn @ vec(0, 0.205, 0.195), (0.050, 0.044, 0.020), "eye_white", "body", turn, "badge")
    return {"main": "#d8323c", "peak": "#8f2030"}


def gloves(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        f = rot_z(-sign * 12)
        c = vec(sign * 0.150, 0.02, 0.0)
        s.ellipsoid(c + f @ vec(0, 0.200, 0), (0.092, 0.100, 0.055), "main", "body", f, f"palm{sign}")
        for i, x in enumerate((-0.066, -0.022, 0.022, 0.066)):
            tall = (0.105, 0.130, 0.125, 0.095)[i]
            s.tube(
                c + f @ vec(x, 0.255, 0.01),
                c + f @ vec(x * 1.15, 0.265 + tall, 0.01),
                0.027,
                0.024,
                "main",
                "body",
                f"finger{sign}{i}",
            )
        s.tube(
            c + f @ vec(-sign * 0.070, 0.180, 0.02),
            c + f @ vec(-sign * 0.140, 0.265, 0.03),
            0.034,
            0.027,
            "main",
            "body",
            f"thumb{sign}",
        )
        for y in (0.045, 0.085):
            s.ellipsoid(c + f @ vec(0, y, 0), (0.100, 0.034, 0.066), "cuff", "body", f, f"cuff{sign}{y}")
        s.ellipsoid(
            c + f @ vec(0, 0.205, 0.050), (0.042, 0.042, 0.016), "gold", "body", f, f"stud{sign}"
        )
    return {"main": "#8a5230", "cuff": "#c89a60"}


def glasses(s: Scene, r: random.Random) -> Colours:
    for x in (-0.155, 0.155):
        s.ellipsoid(vec(x, 0.18, 0), (0.105, 0.095, 0.012), "glass", "body", group=f"lens{x}")
        loop(s, vec(x, 0.18, 0.010), 0.112, 0.024, "main", f"rim{x}")
        s.box(
            vec(x - 0.030, 0.210, 0.018), (0.012, 0.036, 0.006), "eye_white", "body", rot_z(-35), "glint"
        )
        s.tube(
            vec(x * 1.75, 0.205, 0), vec(x * 1.75, 0.215, -0.30), 0.017, 0.015, "main", "body", f"arm{x}"
        )
    s.tube(vec(-0.050, 0.200, 0.01), vec(0.050, 0.200, 0.01), 0.018, 0.018, "main", "body", "bridge")
    return {"main": "#3a3548", "glass": "#7fc8e8"}


def suitcase(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.20, 0, (0.290, 0.180, 0.095), "main", "case")
    for x in (-0.175, 0.175):
        part(s, x, 0.20, 0, (0.026, 0.184, 0.100), "wood", f"strap{x}")
        part(s, x, 0.265, 0.104, (0.034, 0.026, 0.008), "gold", f"lock{x}")
    for x in (-0.275, 0.275):
        for y in (0.045, 0.355):
            part(s, x, y, 0.004, (0.030, 0.030, 0.098), "gold", "corner")
    for x in (-0.075, 0.075):
        part(s, x, 0.405, 0, (0.016, 0.030, 0.018), "wood", "handle")
    part(s, 0, 0.440, 0, (0.092, 0.016, 0.020), "wood", "handle")
    return {"main": "#b87840"}


def drum(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.03, 0.33, 0.225, 0.225, "main", "shell")
    for y in (0.03, 0.31):
        round_wall(s, y, y + 0.05, 0.242, 0.242, "gold", f"hoop{y}")
    s.ellipsoid(vec(0, 0.366, 0), (0.215, 0.014, 0.215), "eye_white", "body", group="skin")
    for i in range(10):
        a, b = 36 * i, 36 * i + 18
        s.tube(
            rot_y(a) @ vec(0, 0.07, 0.232),
            rot_y(b) @ vec(0, 0.31, 0.232),
            0.010,
            0.010,
            "eye_white",
            "body",
            "cord",
        )
        s.tube(
            rot_y(b) @ vec(0, 0.31, 0.232),
            rot_y(a + 36) @ vec(0, 0.07, 0.232),
            0.010,
            0.010,
            "eye_white",
            "body",
            "cord",
        )
    for sign in (-1, 1):
        near, far = vec(sign * 0.20, 0.415, 0.10), vec(-sign * 0.12, 0.400, -0.05)
        s.tube(near, far, 0.016, 0.014, "wood", "body", f"stick{sign}")
        s.ellipsoid(far, (0.028, 0.024, 0.028), "wood", "body", group=f"stick{sign}")
    return {"main": "#c8323c"}


def trumpet(s: Scene, r: random.Random) -> Colours:
    f = rot_z(18) @ rot_y(-12)
    c = vec(-0.05, 0.27, 0)
    s.tube(
        c + f @ vec(-0.33, 0.055, 0), c + f @ vec(0.16, 0.055, 0), 0.018, 0.022, "main", "body", "pipe"
    )
    for t in np.linspace(0, 1, 12):
        size = 0.024 + 0.105 * t**2.4
        s.ellipsoid(
            c + f @ vec(0.16 + 0.19 * t, 0.055, 0), (0.016, size, size), "main", "body", f, "bell"
        )
    s.tube(
        c + f @ vec(-0.14, -0.060, 0), c + f @ vec(0.11, -0.060, 0), 0.018, 0.018, "main", "body", "low"
    )
    for x, y0 in ((-0.14, -0.060), (0.11, -0.060)):
        for t in np.linspace(0, 1, 7):
            a = np.pi * t
            side = -1 if x < 0 else 1
            s.ellipsoid(
                c + f @ vec(x + side * 0.052 * np.sin(a), y0 + 0.115 * t, 0),
                (0.018,) * 3,
                "main",
                "body",
                group="low",
            )
    for x in (-0.075, -0.015, 0.045):
        s.tube(
            c + f @ vec(x, -0.105, 0.02),
            c + f @ vec(x, 0.110, 0.02),
            0.024,
            0.024,
            "metal",
            "body",
            f"v{x}",
        )
        s.ellipsoid(c + f @ vec(x, 0.135, 0.02), (0.022,) * 3, "eye_white", "body", group="button")
    s.ellipsoid(c + f @ vec(-0.345, 0.055, 0), (0.020, 0.030, 0.030), "metal", "body", group="mouth")
    return {"main": "#f0b830"}


ITEMS: list[tuple[str, str, Builder]] = [
    ("orange", r"^laranjas?\b|(?:suco|cesto|fruta) (?:de )?laranja|orange fruit", orange),
    ("strawberry", r"\bmorangos?\b|strawberr", strawberry),
    ("cherries", r"\bcerejas?\b|\bcherr", cherries),
    ("grapes", r"\buvas?\b|\bgrapes?\b", grapes),
    ("watermelon", r"melancia|watermelon", watermelon),
    ("ice_cream", r"\bsorvete|\bpicole|ice ?cream", ice_cream),
    ("donut", r"rosquinha|\bdonuts?\b|doughnut", donut),
    ("cup", r"\bxicaras?\b|\bcaneca|\bcafe\b|\bcoffee|\bcup\b|\bmug\b", cup),
    (
        "ingot",
        r"\b(?:barras?|lingotes?) de (?:ouro|ferro|prata|cobre|metal)|\blingote|\bingot|gold bar",
        ingot,
    ),
    ("goblet", r"\bcalice|\btaca\b|\bgoblet|\bchalice|\bgrail", goblet),
    ("necklace", r"\bcolar\b|\bcolares\b|\bamuleto|\bmedalhao|\bnecklace|\bamulet|\bpendant", necklace),
    ("medal", r"\bmedalhas?\b|\bmedals?\b", medal),
    ("crystal_ball", r"bolas? de cristal|crystal ball", crystal_ball),
    ("compass", r"\bbussola|\bcompass", compass),
    ("hourglass", r"\bampulheta|hourglass", hourglass),
    ("bell", r"\bsinos?\b|\bsineta|\bbells?\b", bell),
    ("feather", r"\bpenas?\b|\bfeather|\bquill\b", feather),
    ("rope", r"\bcordas?\b|\bropes?\b", rope),
    ("anchor", r"\bancoras?\b|\banchor", anchor),
    ("fishing_rod", r"vara de pesca\w*|fishing rod", fishing_rod),
    ("fish", r"\bpeixes?\b|\bfish\b", fish),
    ("gear", r"engrenagem|engrenagens|\bgears?\b|\bcog\b", gear),
    ("spring", r"\bmolas?\b|\btrampolim|\bspring\b|trampoline", spring),
    ("battery", r"\bbaterias?\b|\bpilhas?\b(?! de)|\bbatter(?:y|ies)", battery),
    ("extinguisher", r"extintor|extinguisher", extinguisher),
    ("phone", r"\bcelular|\btelefone|smartphone|\bphone", phone),
    ("camera", r"\bcamera|maquina fotografica", camera),
    ("pan", r"\bpanela|cooking pot|saucepan", pan),
    ("pencil", r"\blapis\b|\bpencil", pencil),
    ("letter", r"\benvelope|\bcarta\b|\bletter\b", letter),
    ("die", r"\bdados?\b|\bdice\b", die),
    ("pawn", r"\bpeao\b|\bpeoes\b|\bxadrez|\bpawn|chess", pawn),
    ("cards", r"\bcartas\b|\bbaralho|playing cards", cards),
    ("spinning_top", r"\bpiao\b|\bpioes\b|spinning top", spinning_top),
    ("balloon", r"\bbalao\b|\bbaloes\b|\bballoon", balloon),
    ("gift", r"\bpresentes?\b|\bgift", gift),
    ("umbrella", r"guarda.?(?:chuva|sol)\b|\bsombrinhas?\b|\bumbrella", umbrella),
    ("hat", r"\bchapeus?\b|\bhats?\b", hat),
    ("cap", r"\bbones?\b|baseball cap", cap),
    ("gloves", r"\bluvas?\b|\bgloves?\b", gloves),
    ("glasses", r"\boculos|\bglasses|\bgoggles", glasses),
    ("suitcase", r"\bmalas?\b|\bmaleta|suitcase", suitcase),
    ("drum", r"\btambor|\bdrums?\b", drum),
    ("trumpet", r"\btrompete|\bcorneta|\btrumpet", trumpet),
]
