"""What an adventurer picks up: raw materials, spell things, small gear and traces left on the ground.

Each builder faces +z. ``LOOT`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random
from itertools import pairwise

import numpy as np

from spriteforge.render.goods import loop
from spriteforge.render.kitchen import lathe
from spriteforge.render.landmarks import Builder, Colours, spin
from spriteforge.render.larder import blob
from spriteforge.render.oddments import chain
from spriteforge.render.raster import Scene, rot_x, rot_y, rot_z, vec


def ring_flat(s: Scene, r: float, y: float, thick: float, mat: str, group: str) -> None:
    for a in np.linspace(0, 2 * np.pi, 56, endpoint=False):
        blob(s, r * np.sin(a), y, r * np.cos(a), (thick, 0.012, thick), mat, group)


def vial(s: Scene, drink: str, high: float = 0.20) -> None:
    """A round flask with a cork; ``high`` is how far it is full."""
    shape = [(0.0, 0.112), (0.05, 0.191), (0.16, 0.220), (0.27, 0.165), (0.34, 0.070), (0.46, 0.062)]
    heights, widths = zip(*shape, strict=True)
    level = float(np.interp(high, heights, widths))
    lathe(s, [*(p for p in shape if p[0] < high), (high, level)], drink, "drink")
    lathe(s, [(high + 0.012, level), *(p for p in shape if p[0] > high + 0.012)], "glass", "glass")
    s.ellipsoid(vec(0, 0.465, 0), (0.080, 0.020, 0.080), "glass", "body", group="lip")
    s.tube(vec(0, 0.47, 0), vec(0, 0.53, 0), 0.056, 0.064, "wood", "body", "cork")
    blob(s, -0.105, 0.235, 0.160, (0.018, 0.045, 0.014), "eye_white", "shine", rot_z(-20))


# --- raw materials ----------------------------------------------------------------------------------
def coal(s: Scene, r: random.Random) -> Colours:
    for i, (x, y, z, k) in enumerate(
        (
            (-0.17, 0.10, 0.05, 1.0),
            (0.16, 0.10, 0.08, 0.95),
            (0.0, 0.09, -0.15, 0.95),
            (0.0, 0.11, 0.20, 0.8),
            (0.01, 0.255, 0.01, 0.95),
        )
    ):
        for k2 in range(3):
            turn = rot_y(40 * i + 31 * k2) @ rot_x(25 * k2 + 10 * i) @ rot_z(33 * k2)
            s.box(vec(x, y, z), (0.125 * k, 0.090 * k, 0.105 * k), "main", "body", turn, f"lump{i}{k2}")
        blob(
            s,
            x - 0.04,
            y + 0.075 * k,
            z + 0.085 * k,
            (0.030, 0.014, 0.014),
            "shine",
            f"shine{i}",
            rot_z(24),
        )
    return {"main": "#3b3848", "shine": "#9a9cb8"}


def planks(s: Scene, r: random.Random) -> Colours:
    for i, (x, y, turn) in enumerate(
        ((-0.14, 0.035, 0), (0.14, 0.035, 0), (-0.13, 0.105, 0), (0.15, 0.105, 0), (0.02, 0.178, 13))
    ):
        f = rot_y(turn)
        s.box(vec(x, y, 0), (0.125, 0.032, 0.400), "main", "body", f, f"plank{i}")
        for k in (-0.05, 0.045):
            s.box(
                vec(x, y + 0.031, 0) + f @ vec(k, 0, 0.04 * i - 0.1),
                (0.005, 0.004, 0.230),
                "grain",
                "body",
                f,
                f"grain{i}",
            )
        for z in (-0.35, 0.35):
            for k in (-0.07, 0.07):
                s.ellipsoid(
                    vec(x, y + 0.034, 0) + f @ vec(k, 0, z),
                    (0.013, 0.006, 0.013),
                    "gunmetal",
                    "body",
                    group=f"nail{i}{z}{k}",
                )
        s.box(vec(x, y, 0) + f @ vec(0, 0, 0.398), (0.118, 0.026, 0.006), "cut", "body", f, f"cut{i}")
    return {"main": "#b87c42", "grain": "#8f5a2c", "cut": "#e6bc80"}


def leather(s: Scene, r: random.Random) -> Colours:
    edge = [
        (0.0, 0.40),
        (0.16, 0.34),
        (0.37, 0.40),
        (0.33, 0.20),
        (0.25, 0.02),
        (0.30, -0.18),
        (0.36, -0.36),
        (0.17, -0.31),
        (0.0, -0.40),
    ]
    for (x0, z0), (x1, z1) in pairwise(edge):
        for t in np.linspace(0, 1, 9):
            x, z = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
            for k in np.linspace(0.05, 1, 8):
                for sign in (-1, 1):
                    y = 0.045 + 0.030 * np.sin(6 * x * k + 3 * z) * k
                    mat = "dark" if k > 0.92 else "main"
                    blob(s, sign * x * k, y, z * k, (0.040, 0.020, 0.040), mat, mat)
    for left, front in ((-0.11, 0.10), (0.09, 0.02), (-0.04, -0.17)):
        blob(s, left, 0.075, front, (0.062, 0.012, 0.044), "spot", f"spot{left}", rot_y(40 * left))
    return {"main": "#b8743a", "dark": "#7f4a26", "spot": "#8f5428"}


def cloth(s: Scene, r: random.Random) -> Colours:
    """A roll of fabric with its end laid out in front."""
    s.tube(vec(-0.34, 0.150, -0.12), vec(0.34, 0.150, -0.12), 0.150, 0.150, "main", "body", "roll")
    for sign in (-1, 1):
        for k in (0.115, 0.070):
            loop(s, vec(sign * 0.415, 0.150, -0.12), k, 0.012, "dark", f"turn{sign}{k}", rot_y(90))
        blob(s, sign * 0.420, 0.150, -0.12, (0.024, 0.034, 0.034), "wood", f"core{sign}")
    for z in np.linspace(-0.10, 0.36, 18):
        y = 0.022 + 0.014 * np.sin(z * 24)
        s.box(vec(0, y, z), (0.335, 0.012, 0.022), "main", "body", group="sheet")
        for x in (-0.27, 0.27):
            s.box(vec(x, y + 0.010, z), (0.022, 0.006, 0.022), "gold", "body", group=f"band{x}")
    for x in (-0.27, 0.27):
        for t in np.linspace(-0.3, 1.9, 14):
            blob(
                s,
                x,
                0.150 + 0.151 * np.sin(t),
                -0.12 + 0.151 * np.cos(t),
                (0.022, 0.014, 0.014),
                "gold",
                f"band{x}",
            )
    return {"main": "#7a4ab8", "dark": "#4f2f80", "gold": "#f0c23a"}


def wool(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.180, 0), (0.270, 0.160, 0.200), "main", "body", group="core")
    for i in range(30):
        d = np.array([r.gauss(0, 1), abs(r.gauss(0.2, 0.8)), r.gauss(0.2, 1)])
        d = d / np.linalg.norm(d) * np.array([0.27, 0.17, 0.20])
        k = r.uniform(0.070, 0.105)
        s.ellipsoid(vec(0, 0.170, 0) + d, (k, k, k), "main", "body", group=f"tuft{i}")
    return {"main": "#f4efe6"}


def fang(s: Scene, r: random.Random) -> Colours:
    spots = [
        vec(0.23 * np.cos(t) - 0.02, 0.46 - 0.44 * np.sin(t) * 0.98, 0)
        for t in np.linspace(0.05, 1.62, 16)
    ]
    chain(s, spots[::-1], 0.012, 0.118, "main", "tooth")
    blob(s, 0.215, 0.470, 0, (0.130, 0.060, 0.120), "root", "root", rot_z(8))
    blob(s, 0.215, 0.520, 0, (0.095, 0.040, 0.088), "dark", "stump", rot_z(8))
    for t in (0.35, 0.6):
        blob(
            s,
            0.23 * np.cos(t) - 0.07,
            0.46 - 0.43 * np.sin(t),
            0.085,
            (0.012, 0.050, 0.012),
            "dark",
            f"line{t}",
            rot_z(-30),
        )
    return {"main": "#f4ecd2", "root": "#d8b88a", "dark": "#a8805a"}


def scale(s: Scene, r: random.Random) -> Colours:
    for i, (x, y, z, turn) in enumerate(
        ((-0.17, 0.25, -0.06, 14), (0.17, 0.25, -0.03, -14), (0.0, 0.24, 0.06, 0))
    ):
        f = rot_z(turn) @ rot_x(-12)
        for t in np.linspace(-1, 1, 25):  # a shield shape that ends in a point
            half = (
                0.165 * float(np.sqrt(max(1 - max(t, 0) ** 2.4, 0.0)))
                if t > 0
                else 0.165 * (1 - abs(t) ** 1.8)
            )
            s.ellipsoid(
                vec(x, y, z) + f @ vec(0, 0.21 * t, 0),
                (half + 0.012, 0.020, 0.036),
                "main",
                "body",
                f,
                f"scale{i}",
            )
            if abs(t) < 0.75:
                s.ellipsoid(
                    vec(x, y, z) + f @ vec(0, 0.21 * t, 0.036),
                    (0.014, 0.014, 0.012),
                    "light",
                    "body",
                    f,
                    f"ridge{i}",
                )
        s.ellipsoid(
            vec(x, y, z) + f @ vec(-0.070, 0.085, 0.034),
            (0.024, 0.044, 0.010),
            "eye_white",
            "body",
            f,
            f"shine{i}",
        )
    return {"main": "#2fa06a", "light": "#8fe8a8"}


def claw(s: Scene, r: random.Random) -> Colours:
    for i, x in enumerate((-0.19, 0.0, 0.19)):
        spots = [
            vec(x + 0.12 * np.sin(1.7 * t), 0.44 - 0.42 * t, 0.06 * np.sin(np.pi * t))
            for t in np.linspace(0, 1, 13)
        ]
        chain(s, spots, 0.066, 0.008, "main", f"claw{i}")
        blob(s, x, 0.465, 0, (0.078, 0.052, 0.078), "wrap", f"wrap{i}")
        blob(s, x - 0.020, 0.36, 0.064, (0.010, 0.050, 0.010), "shine", f"shine{i}", rot_z(10))
    s.tube(vec(-0.25, 0.50, 0), vec(0.25, 0.50, 0), 0.026, 0.026, "wrap", "body", "cord")
    return {"main": "#4a4458", "shine": "#b8b4cc", "wrap": "#a8683a"}


def pearl(s: Scene, r: random.Random) -> Colours:
    for low in (True, False):
        f = rot_x(0 if low else -64)
        base = vec(0, 0.055, -0.02) if low else vec(0, 0.075, -0.16)
        for a in np.linspace(-78, 78, 9):
            d = f @ rot_y(a) @ vec(0, 0, 1)
            start = base + (f @ vec(0, 0, -0.16) if low else vec(0, 0, 0))
            for t in np.linspace(0.1, 1, 9):
                s.ellipsoid(
                    start + d * 0.36 * t,
                    (0.052 * t + 0.014, 0.024, 0.052 * t + 0.014),
                    "shell" if int(a) % 2 == 0 else "ridge",
                    "shell",
                    f,
                    f"rib{low}{a:.0f}",
                )
    s.ellipsoid(vec(0, 0.165, 0.030), (0.105, 0.105, 0.105), "main", "body", group="pearl")
    blob(s, -0.040, 0.215, 0.105, (0.030, 0.026, 0.020), "eye_white", "shine")
    return {"main": "#dcd2f0", "shell": "#e88aa4", "ridge": "#f4b0c0"}


def ice_cube(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.200, 0), (0.200, 0.200, 0.200), "main", "body", group="cube")
    s.box(vec(0, 0.402, 0), (0.160, 0.004, 0.160), "light", "body", group="top")
    s.box(vec(-0.05, 0.220, 0.201), (0.110, 0.130, 0.004), "light", "body", group="face")
    for x, y, h in ((-0.150, 0.300, 0.060), (-0.115, 0.330, 0.030)):
        s.box(vec(x, y, 0.206), (0.012, h, 0.004), "eye_white", "body", rot_z(-28), f"shine{x}")
    for x, z, k in ((0.24, 0.16, 0.10), (-0.16, 0.25, 0.12), (0.04, 0.27, 0.09)):
        blob(s, x, 0.010, z, (k, 0.010, k * 0.7), "pool", "pool")
    return {"main": "#8fd6f4", "light": "#c4ecfc", "pool": "#6fc0ea"}


def stalactite(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.66, 0), (0.36, 0.045, 0.16), "main", "body", group="roof")
    for i, (x, z, tall, w) in enumerate(
        (
            (-0.24, 0.02, 0.30, 0.075),
            (-0.06, 0.06, 0.58, 0.110),
            (0.13, 0.0, 0.40, 0.090),
            (0.28, 0.05, 0.24, 0.065),
        )
    ):
        for t in np.linspace(0, 1, 22):
            k = w * (1 - float(t)) ** 0.8 + 0.008
            k *= 1 + 0.10 * np.sin(18 * t + i)
            blob(
                s,
                x,
                0.63 - tall * t,
                z,
                (k, 0.022, k),
                "main" if int(t * 6) % 2 == 0 else "light",
                f"spike{i}{int(t * 6)}",
            )
    for x, y in ((-0.06, 0.020),):
        blob(s, x, y, 0.06, (0.018, 0.026, 0.018), "water", "drop")
    return {"main": "#8a8498", "light": "#a8a2b8", "water": "#6fc8f4"}


# --- plants for potions -----------------------------------------------------------------------------
def herb(s: Scene, r: random.Random) -> Colours:
    for i, (x, tall, lean) in enumerate(((-0.10, 0.42, -16), (0.0, 0.54, 0), (0.10, 0.44, 16))):
        f = rot_z(-lean)
        foot = vec(x * 0.3, 0.06, 0)
        s.tube(foot, foot + f @ vec(0, tall, 0), 0.016, 0.010, "stem", "body", f"stem{i}")
        for k, t in enumerate(np.linspace(0.36, 0.95, 5)):
            for sign in (-1, 1):
                at = foot + f @ vec(sign * 0.062, tall * t, 0.018 * (k % 2))
                s.ellipsoid(
                    at,
                    (0.070, 0.030, 0.018),
                    "main" if k % 2 else "light",
                    "body",
                    f @ rot_z(34 * sign),
                    f"leaf{i}{k}{sign}",
                )
        s.ellipsoid(foot + f @ vec(0, tall, 0), (0.024, 0.044, 0.020), "light", "body", f, f"tip{i}")
    for y in (0.115, 0.140, 0.165):
        s.ellipsoid(vec(0, y, 0), (0.055, 0.015, 0.045), "rope", "body", group="rope")
    for x in (-0.04, 0.0, 0.04):
        s.tube(vec(x * 0.6, 0.11, 0), vec(x * 1.8, 0.0, 0), 0.016, 0.012, "stem", "body", f"foot{x}")
    return {"main": "#4f9a3f", "light": "#86cc56", "stem": "#6a8a3a", "rope": "#d8b070"}


def clover(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.44, 0)
    chain(
        s,
        [vec(0.11 * t * t, 0.44 - 0.44 * t, -0.02) for t in np.linspace(0, 1, 9)],
        0.018,
        0.024,
        "stem",
        "stem",
    )
    for a in (45, 135, 225, 315):
        f = rot_z(a)
        for sign in (-1, 1):
            s.ellipsoid(
                c + f @ vec(sign * 0.058, 0.155, 0), (0.092, 0.098, 0.022), "main", "body", f, f"leaf{a}"
            )
        s.ellipsoid(c + f @ vec(0, 0.080, 0), (0.066, 0.092, 0.022), "main", "body", f, f"leaf{a}")
        s.tube(
            c + f @ vec(0, 0.03, 0.024),
            c + f @ vec(0, 0.18, 0.024),
            0.011,
            0.007,
            "light",
            "body",
            f"rib{a}",
        )
    return {"main": "#3fa648", "light": "#a4e880", "stem": "#4f8a3a"}


def seeds(s: Scene, r: random.Random) -> Colours:
    """A small open sack with seeds in it and in front of it."""
    lathe(s, [(0, 0.17), (0.08, 0.215), (0.22, 0.195), (0.30, 0.165), (0.36, 0.190)], "main", "sack")
    s.ellipsoid(vec(0, 0.365, 0), (0.200, 0.020, 0.200), "main", "body", group="lip")
    s.ellipsoid(vec(0, 0.370, 0), (0.160, 0.032, 0.160), "seed", "body", group="fill")
    for i in range(26):
        a, out = r.uniform(0, 6.28), 0.14 * r.random() ** 0.5
        blob(
            s,
            out * np.sin(a),
            0.400,
            out * np.cos(a),
            (0.026, 0.014, 0.016),
            ("seed", "pale")[i % 2],
            f"seed{i}",
            rot_y(i * 40),
        )
    for i, (x, z) in enumerate(
        ((0.24, 0.17), (0.13, 0.28), (-0.12, 0.28), (0.02, 0.33), (0.31, 0.06), (-0.24, 0.20))
    ):
        blob(s, x, 0.016, z, (0.032, 0.016, 0.020), ("seed", "pale")[i % 2], f"loose{i}", rot_y(i * 50))
    s.tube(vec(0, 0.15, 0.225), vec(0, 0.225, 0.215), 0.010, 0.010, "stem", "body", "mark")
    for sign in (-1, 1):
        blob(
            s, sign * 0.036, 0.235, 0.212, (0.040, 0.022, 0.014), "leaf", f"mark{sign}", rot_z(28 * sign)
        )
    return {
        "main": "#d0a468",
        "seed": "#7f5230",
        "pale": "#e8c890",
        "leaf": "#4fa048",
        "stem": "#4fa048",
    }


# --- flasks and what is left of monsters ------------------------------------------------------------
def poison(s: Scene, r: random.Random) -> Colours:
    vial(s, "main", 0.24)
    blob(s, 0, 0.170, 0.212, (0.062, 0.054, 0.018), "eye_white", "skull")
    s.box(vec(0, 0.112, 0.206), (0.034, 0.020, 0.014), "eye_white", "body", group="jaw")
    for sign in (-1, 1):
        blob(s, sign * 0.024, 0.168, 0.232, (0.016, 0.018, 0.008), "outline", f"eye{sign}")
    for x, y in ((0.06, 0.60), (-0.05, 0.66), (0.02, 0.72)):
        blob(s, x, y, 0, (0.030, 0.030, 0.030), "main", f"fume{y}")
    return {"main": "#8fd83a", "glass": "#cfe4ea"}


def blood_vial(s: Scene, r: random.Random) -> Colours:
    vial(s, "main", 0.25)
    for t in np.linspace(0, 1, 9):
        w = 0.040 * float(np.sin(np.pi * (0.12 + 0.88 * t))) + 0.003
        blob(s, 0, 0.205 - 0.095 * t, 0.226, (w, 0.012, 0.012), "eye_white", "drop")
    return {"main": "#c81e30", "glass": "#cfe4ea"}


def empty_flask(s: Scene, r: random.Random) -> Colours:
    vial(s, "main", 0.17)
    return {"main": "#d2e8f0", "glass": "#a8ccd8"}


def eyeball(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.24, 0)
    s.ellipsoid(c, (0.235,) * 3, "eye_white", "body", group="ball")
    f = rot_y(12) @ rot_x(-10)
    for k, z, mat in ((0.125, 0.202, "dark"), (0.108, 0.212, "main"), (0.056, 0.228, "outline")):
        s.ellipsoid(c + f @ vec(0, 0, z), (k, k, 0.022), mat, "body", f, mat)
    s.ellipsoid(
        c + f @ vec(-0.045, 0.050, 0.236), (0.026, 0.026, 0.012), "eye_white", "body", f, "glint"
    )
    for a in (70, 130, 200, 260, 320):
        spots = [
            c + f @ rot_z(a) @ vec(0.024 * np.sin(9 * t), 0.236 * np.sin(t), 0.236 * np.cos(t))
            for t in np.linspace(0.72, 1.35, 8)
        ]
        chain(s, spots, 0.006, 0.012, "vein", f"vein{a}")
    chain(
        s,
        [vec(0.10 * np.sin(4 * t), 0.20 - 0.10 * t, -0.22 - 0.20 * t) for t in np.linspace(0, 1, 7)],
        0.040,
        0.020,
        "vein",
        "nerve",
    )
    return {"main": "#3f9ae0", "dark": "#23508f", "vein": "#d8404a"}


def brain(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.ellipsoid(
            vec(sign * 0.095, 0.235, 0), (0.135, 0.165, 0.225), "main", "body", group=f"half{sign}"
        )
        for i in range(7):
            z = -0.18 + 0.06 * i
            tall = float(np.sqrt(1 - (z / 0.235) ** 2))
            spots = [
                vec(
                    sign * (0.030 + 0.205 * np.sin(t) * tall),
                    0.235 + 0.170 * np.cos(t) * tall,
                    z + 0.024 * np.sin(7 * t + i),
                )
                for t in np.linspace(0.1, 1.9, 13)
            ]
            chain(s, spots, 0.030, 0.030, "main", f"fold{sign}{i}")
    blob(s, 0, 0.110, -0.14, (0.110, 0.070, 0.085), "dark", "back")
    s.tube(vec(0, 0.12, -0.06), vec(0, 0.0, -0.10), 0.045, 0.034, "dark", "body", "stem")
    return {"main": "#f09aa8", "dark": "#c8606f"}


def horn(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-26)
    foot = vec(-0.13, 0.06, 0)
    for t in np.linspace(0, 1, 32):
        w = 0.092 * (1 - float(t)) + 0.008
        s.ellipsoid(foot + f @ vec(0, 0.62 * t, 0), (w, 0.022, w), "main", "body", f, "horn")
    for t in np.linspace(0, 0.96, 80):
        w = 0.092 * (1 - float(t)) + 0.010
        a = 30 * t
        s.ellipsoid(
            foot + f @ vec(w * np.sin(a), 0.62 * t, w * np.cos(a)),
            (0.015, 0.014, 0.015),
            "gold",
            "body",
            group="spiral",
        )
    for x, y in ((0.26, 0.56), (-0.12, 0.42), (0.20, 0.22)):
        for d in (vec(0.034, 0, 0), vec(0, 0.034, 0)):
            s.tube(vec(x, y, 0.05) - d, vec(x, y, 0.05) + d, 0.008, 0.008, "glow", "body", f"spark{x}")
    return {"main": "#f6eef8", "gold": "#e8b4e0", "glow": "#fff2a0"}


def zombie_hand(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.030, 0), (0.300, 0.060, 0.230), "soil", "ground", group="soil")
    for i in range(9):
        blob(s, 0.24 * np.sin(0.7 * i), 0.050, 0.17 * np.cos(0.7 * i),
             (0.062, 0.042, 0.052), "soil", f"clod{i}")
    s.tube(vec(0.02, 0.04, 0), vec(0, 0.33, 0), 0.070, 0.058, "main", "body", "arm")
    s.tube(vec(0.02, 0.06, 0), vec(0.01, 0.17, 0), 0.090, 0.088, "rag", "body", "sleeve")
    s.ellipsoid(vec(0, 0.395, 0), (0.092, 0.090, 0.050), "main", "body", group="palm")
    for i, (x, tall, lean) in enumerate(
        ((-0.072, 0.15, 24), (-0.026, 0.20, 8), (0.026, 0.19, -8), (0.074, 0.14, -24))
    ):
        a = vec(x, 0.455, 0.0)
        b = a + rot_z(lean) @ vec(0, tall * 0.6, 0.02)
        c = b + rot_z(lean * 1.2) @ vec(0, tall * 0.45, 0.085)
        s.tube(a, b, 0.027, 0.024, "main", "body", f"finger{i}")
        s.tube(b, c, 0.024, 0.018, "main", "body", f"finger{i}")
        blob(s, c[0], c[1], c[2] + 0.006, (0.014, 0.018, 0.012), "nail", f"nail{i}")
    s.tube(vec(0.075, 0.37, 0), vec(0.170, 0.440, 0.05), 0.030, 0.020, "main", "body", "thumb")
    blob(s, 0.02, 0.26, 0.058, (0.034, 0.024, 0.014), "wound", "wound")
    return {
        "main": "#8ab46a",
        "soil": "#6b4a34",
        "rag": "#5a5a7a",
        "nail": "#e8e0b8",
        "wound": "#a83a3a",
    }


def puddle(s: Scene, r: random.Random) -> Colours:
    for x, z, a, b in (
        (0, 0, 0.30, 0.20),
        (-0.22, 0.07, 0.15, 0.11),
        (0.22, -0.05, 0.17, 0.12),
        (0.08, 0.17, 0.14, 0.09),
        (-0.08, -0.15, 0.15, 0.09),
        (0.40, 0.13, 0.050, 0.036),
        (-0.36, -0.13, 0.045, 0.034),
    ):
        blob(s, x, 0.014, z, (a, 0.016, b), "main", "pool")
    for x, z, a in ((-0.10, 0.03, 0.085), (0.16, -0.05, 0.055)):
        blob(s, x, 0.032, z, (a, 0.006, 0.022), "shine", f"shine{x}", rot_y(-14))
    return {"main": "#4aa0e0", "shine": "#d4f0ff"}


def blood_puddle(s: Scene, r: random.Random) -> Colours:
    puddle(s, r)
    return {"main": "#b01c2c", "shine": "#f07a7a"}


def acid_puddle(s: Scene, r: random.Random) -> Colours:
    puddle(s, r)
    for x, z, k in (
        (0.03, 0.08, 0.052),
        (-0.20, 0.04, 0.036),
        (0.22, -0.02, 0.042),
        (0.06, -0.10, 0.030),
    ):
        blob(s, x, 0.040, z, (k, k, k), "bubble", f"bubble{x}")
    for x, y in ((0.03, 0.17), (-0.16, 0.14), (0.20, 0.22)):
        blob(s, x, y, 0, (0.018,) * 3, "bubble", f"drop{x}")
    return {"main": "#7ac82a", "shine": "#e4ff9a", "bubble": "#b8f05a"}


# --- magic ------------------------------------------------------------------------------------------
def rune(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-8)
    c = vec(0, 0.30, 0)
    for i in range(4):
        s.box(c, (0.200, 0.262, 0.060), "main", "body", f @ rot_z((-9, -3, 4, 10)[i]), "stone")
    for a, b in (
        ((-0.055, -0.170), (-0.055, 0.180)),
        ((-0.055, 0.180), (0.085, 0.080)),
        ((0.085, 0.080), (-0.055, 0.0)),
        ((-0.055, 0.0), (0.095, -0.160)),
    ):
        s.tube(
            c + f @ vec(a[0], a[1], 0.064),
            c + f @ vec(b[0], b[1], 0.064),
            0.022,
            0.022,
            "glow",
            "body",
            "sign",
        )
    return {"main": "#7d8296", "glow": "#5af0ff"}


def orb(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.34, 0)
    s.ellipsoid(c, (0.225,) * 3, "main", "body", group="ball")
    s.ellipsoid(c + vec(0.03, -0.03, 0.150), (0.115, 0.115, 0.090), "glow", "body", group="heart")
    s.ellipsoid(c + vec(0.03, -0.03, 0.205), (0.056, 0.056, 0.050), "eye_white", "body", group="light")
    blob(s, -0.105, 0.455, 0.150, (0.040, 0.028, 0.020), "eye_white", "shine", rot_z(30))
    for tilt, turn in ((62, 18), (62, -46)):
        loop(s, c, 0.300, 0.011, "gold", f"ring{turn}", rot_z(turn) @ rot_x(tilt))
    for x, y in ((0.31, 0.60), (-0.32, 0.20), (-0.27, 0.62)):
        blob(s, x, y, 0, (0.020,) * 3, "glow", f"mote{x}")
    return {"main": "#5a3ad0", "glow": "#a88aff"}


def magic_circle(s: Scene, r: random.Random) -> Colours:
    for k, thick in ((0.42, 0.018), (0.345, 0.010)):
        ring_flat(s, k, 0.012, thick, "main", f"ring{k}")
    tips = [
        vec(0.335 * np.sin(a), 0.012, 0.335 * np.cos(a)) for a in np.radians(np.arange(5) * 72 + 180)
    ]
    for i in range(5):
        a, b = tips[i], tips[(i + 2) % 5]
        for t in np.linspace(0, 1, 30):
            s.ellipsoid(a + (b - a) * t, (0.014, 0.010, 0.014), "main", "body", group="star")
        s.tube(
            tips[i] * 1.14,
            tips[i] * 1.14 + vec(0, 0.080, 0),
            0.022,
            0.020,
            "eye_white",
            "body",
            f"candle{i}",
        )
        top = tips[i] * 1.14 + vec(0, 0.115, 0)
        s.ellipsoid(top, (0.018, 0.036, 0.018), "flame", "body", group=f"flame{i}")
        s.ellipsoid(
            top - vec(0, 0.008, 0), (0.009, 0.018, 0.022), "flame_core", "body", group=f"flame{i}"
        )
    return {"main": "#d83ae0"}


def soul_shard(s: Scene, r: random.Random) -> Colours:
    for x, y, tall, w, lean in (
        (0.0, 0.34, 0.30, 0.105, 6),
        (-0.19, 0.22, 0.17, 0.062, 24),
        (0.19, 0.20, 0.15, 0.056, -22),
    ):
        f = rot_z(lean)
        for t in np.linspace(-1, 1, 25):
            k = w * (1 - abs(t) ** 1.3) + 0.006
            for side, mat in ((-1, "main"), (1, "light")):
                s.box(
                    vec(x, y, 0) + f @ vec(side * k * 0.5, tall * t, 0),
                    (k * 0.52, tall / 22, k * 0.72),
                    mat,
                    "body",
                    f @ rot_y(20 * side),
                    f"shard{x}{side}",
                )
    for i, (x, y) in enumerate(((-0.10, 0.60), (0.16, 0.52), (0.27, 0.40), (-0.29, 0.46))):
        blob(s, x, y, 0.03, (0.020, 0.028, 0.020), "light", f"mote{i}")
    return {"main": "#3ab8c8", "light": "#b4fff4"}


def idol(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.040, 0), (0.190, 0.040, 0.140), "stone", "body", group="base")
    s.box(vec(0, 0.100, 0), (0.150, 0.024, 0.110), "main", "body", group="step")
    s.ellipsoid(vec(0, 0.220, 0), (0.130, 0.120, 0.095), "main", "body", group="belly")
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.120, 0.270, 0),
            vec(sign * 0.165, 0.180, 0.05),
            0.036,
            0.032,
            "main",
            "body",
            f"arm{sign}",
        )
        s.tube(
            vec(sign * 0.165, 0.180, 0.05),
            vec(sign * 0.045, 0.190, 0.105),
            0.032,
            0.028,
            "main",
            "body",
            f"arm{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.080, 0.135, 0.075), (0.070, 0.040, 0.066), "main", "body", group=f"leg{sign}"
        )
        s.ellipsoid(
            vec(sign * 0.058, 0.455, 0.112), (0.036, 0.026, 0.018), "gem", "body", group=f"eye{sign}"
        )
        s.ellipsoid(
            vec(sign * 0.165, 0.430, 0), (0.030, 0.062, 0.034), "main", "body", group=f"ear{sign}"
        )
    s.box(vec(0, 0.440, 0), (0.145, 0.125, 0.100), "main", "body", group="head")
    s.box(vec(0, 0.425, 0.110), (0.022, 0.040, 0.022), "main", "body", group="nose")
    s.box(vec(0, 0.355, 0.102), (0.074, 0.020, 0.010), "outline", "body", group="mouth")
    for x in (-0.045, -0.015, 0.015, 0.045):
        s.box(vec(x, 0.356, 0.110), (0.010, 0.014, 0.006), "eye_white", "body", group=f"tooth{x}")
    for x, tall in ((-0.105, 0.05), (-0.053, 0.075), (0.0, 0.095), (0.053, 0.075), (0.105, 0.05)):
        s.box(
            vec(x, 0.560 + tall, 0),
            (0.023, tall, 0.045),
            "main" if abs(x) != 0.053 else "gem",
            "body",
            group=f"plume{x}",
        )
    return {"main": "#f0bc32", "gem": "#2fb08a", "stone": "#8d8496"}


def dragon_egg(s: Scene, r: random.Random) -> Colours:
    lathe(
        s,
        [(0, 0.07), (0.04, 0.15), (0.16, 0.225), (0.30, 0.215), (0.44, 0.130), (0.53, 0.030)],
        "main",
        "egg",
    )
    for row, y in enumerate(np.linspace(0.06, 0.47, 8)):
        w = float(
            np.interp(y, [0, 0.04, 0.16, 0.30, 0.44, 0.53], [0.07, 0.15, 0.225, 0.215, 0.13, 0.03])
        )
        count = max(5, int(w * 60))
        for a, _ in spin(count, 1, 180 / count * (row % 2)):
            d = rot_y(a) @ vec(0, 0, w)
            s.ellipsoid(
                vec(d[0], y, d[2]),
                (0.044, 0.040, 0.016),
                "light" if row % 2 else "main",
                "body",
                rot_y(a),
                f"scale{row}{a:.0f}",
            )
    for a, spot in spin(11, 0.21):
        s.tube(
            vec(spot[0], 0.030, spot[2]),
            rot_y(a + 50) @ vec(0, 0.050, 0.27),
            0.022,
            0.014,
            "straw",
            "nest",
            f"twig{a:.0f}",
        )
    return {"main": "#c0392f", "light": "#ee7a42", "straw": "#c89a4a"}


# --- gear -------------------------------------------------------------------------------------------
def padlock(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.180, 0), (0.200, 0.165, 0.080), "main", "body", group="case")
    for y in (0.030, 0.330):
        s.box(vec(0, y, 0), (0.210, 0.022, 0.090), "dark", "body", group=f"band{y}")
    for t in np.linspace(0, np.pi, 26):
        blob(s, 0.128 * np.cos(t), 0.43 + 0.145 * np.sin(t), 0, (0.036, 0.036, 0.036), "metal", "bow")
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.128, 0.33, 0), vec(sign * 0.128, 0.43, 0), 0.036, 0.036, "metal", "body", "bow"
        )
    blob(s, 0, 0.205, 0.084, (0.036, 0.036, 0.010), "outline", "hole")
    s.box(vec(0, 0.150, 0.082), (0.016, 0.052, 0.008), "outline", "body", group="hole")
    return {"main": "#e8b030", "dark": "#a87020"}


def chain_links(s: Scene, r: random.Random) -> Colours:
    for i, t in enumerate(np.linspace(-1, 1, 5)):
        c = vec(0.34 * t, 0.29 + 0.17 * t, 0)
        f = rot_z(27) @ rot_x(20 if i % 2 else 78)
        for a in np.linspace(0, 2 * np.pi, 30, endpoint=False):
            at = f @ vec(0.150 * np.cos(a), 0.086 * np.sin(a), 0)
            s.ellipsoid(c + at, (0.030,) * 3, "main" if i % 2 else "dark", "body", group=f"link{i}")
    return {"main": "#b0b8ca", "dark": "#848ca4"}


def chandelier(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0.42, 0), vec(0, 0.86, 0), 0.014, 0.014, "main", "body", "rod")
    lathe(s, [(0.18, 0.012), (0.24, 0.050), (0.30, 0.030), (0.38, 0.056), (0.46, 0.020)], "main", "stem")
    ring_flat(s, 0.33, 0.285, 0.020, "main", "ring")
    for a, spot in spin(8, 0.33, 22):
        s.tube(
            vec(0, 0.62, 0), vec(spot[0], 0.29, spot[2]), 0.008, 0.008, "main", "body", f"cord{a:.0f}"
        )
        s.ellipsoid(
            vec(spot[0], 0.312, spot[2]), (0.046, 0.016, 0.046), "main", "body", group=f"dish{a:.0f}"
        )
        s.tube(
            vec(spot[0], 0.32, spot[2]),
            vec(spot[0], 0.40, spot[2]),
            0.020,
            0.018,
            "eye_white",
            "body",
            f"candle{a:.0f}",
        )
        s.ellipsoid(
            vec(spot[0], 0.446, spot[2]), (0.022, 0.042, 0.022), "flame", "body", group=f"flame{a:.0f}"
        )
        s.ellipsoid(
            vec(spot[0], 0.436, spot[2]),
            (0.011, 0.022, 0.026),
            "flame_core",
            "body",
            group=f"flame{a:.0f}",
        )
        s.ellipsoid(
            vec(spot[0], 0.225, spot[2]), (0.014, 0.032, 0.014), "gem", "body", group=f"drop{a:.0f}"
        )
    s.ellipsoid(vec(0, 0.150, 0), (0.024, 0.046, 0.024), "gem", "body", group="drop")
    return {"main": "#e0ac34", "gem": "#a8ecff"}


def ship_wheel(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.42, 0)
    for k, thick in ((0.265, 0.036), (0.265, 0.024)):
        loop(
            s,
            c + vec(0, 0, 0.0 if thick > 0.03 else 0.026),
            k,
            thick,
            "main" if thick > 0.03 else "gold",
            f"rim{thick}",
        )
    for a in range(0, 360, 45):
        d = rot_z(a) @ vec(0, 1, 0)
        s.tube(c, c + d * 0.27, 0.020, 0.020, "main", "body", f"spoke{a}")
        s.tube(c + d * 0.28, c + d * 0.40, 0.020, 0.030, "main", "body", f"grip{a}")
    s.ellipsoid(c, (0.078, 0.078, 0.050), "main", "body", group="hub")
    s.ellipsoid(c + vec(0, 0, 0.044), (0.044, 0.044, 0.020), "gold", "body", group="boss")
    return {"main": "#9a5a30", "gold": "#e8b83a"}


def bandage(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.190), (0.26, 0.190)], "main", "roll")
    for k in (0.150, 0.105, 0.062):
        ring_flat(s, k, 0.274, 0.011, "dark", f"turn{k}")
    for t in np.linspace(0, 1, 14):  # the loose end
        s.box(
            vec(0.15 + 0.30 * t, 0.130 - 0.105 * np.sin(1.6 * t), 0.145 + 0.05 * t),
            (0.018, 0.115 - 0.09 * t, 0.012),
            "main",
            "body",
            group="end",
        )
    for hx, hy in ((0.016, 0.056), (0.056, 0.016)):
        s.box(vec(-0.03, 0.135, 0.186), (hx, hy, 0.012), "cross", "body", group="cross")
    return {"main": "#f4efe4", "dark": "#c4b8a4", "cross": "#d8303a"}


def ammo(s: Scene, r: random.Random) -> Colours:
    for i, (x, z) in enumerate(((-0.21, 0.02), (-0.07, 0.05), (0.07, 0.05), (0.21, 0.02))):
        at = vec(x, 0, z)
        lathe(
            s,
            [(0, 0.064), (0.02, 0.064), (0.03, 0.052), (0.05, 0.060), (0.30, 0.060)],
            "main",
            f"case{i}",
            at,
        )
        lathe(s, [(0.30, 0.050), (0.38, 0.042), (0.46, 0.010)], "tip", f"tip{i}", at)
        blob(s, x - 0.026, 0.18, z + 0.054, (0.009, 0.080, 0.008), "shine", f"shine{i}")
    return {"main": "#e0a838", "tip": "#b8663a", "shine": "#fff0a8"}


def cannonball(s: Scene, r: random.Random) -> Colours:
    for i, (x, y, z) in enumerate(
        ((-0.15, 0.145, -0.05), (0.15, 0.145, -0.05), (0.0, 0.145, 0.19), (0.0, 0.375, 0.02))
    ):
        blob(s, x, y, z, (0.146,) * 3, "main", f"ball{i}")
        blob(s, x - 0.045, y + 0.070, z + 0.110, (0.030, 0.022, 0.016), "shine", f"shine{i}")
    return {"main": "#4a4a5e", "shine": "#b8bcd0"}


def playing_card(s: Scene, r: random.Random) -> Colours:
    for i, (lean, x, z) in enumerate(((20, -0.13, -0.03), (-12, 0.10, 0.03))):
        f = rot_z(lean)
        c = vec(x, 0.33, z)
        s.box(c, (0.165, 0.245, 0.012), "eye_white", "body", f, f"card{i}")
        ink = "ink" if i == 0 else "main"
        front = 0.016
        if i == 0:  # a spade
            for sign in (-1, 1):
                s.ellipsoid(
                    c + f @ vec(sign * 0.034, -0.02, front),
                    (0.042, 0.042, 0.006),
                    ink,
                    "body",
                    f,
                    "suit0",
                )
            for t in np.linspace(0, 1, 9):
                s.box(
                    c + f @ vec(0, 0.10 * t, front),
                    (0.066 * (1 - t) + 0.004, 0.009, 0.005),
                    ink,
                    "body",
                    f,
                    "suit0",
                )
            s.box(c + f @ vec(0, -0.065, front), (0.012, 0.034, 0.005), ink, "body", f, "suit0")
        else:  # a heart
            for sign in (-1, 1):
                s.ellipsoid(
                    c + f @ vec(sign * 0.040, 0.035, front),
                    (0.048, 0.048, 0.006),
                    ink,
                    "body",
                    f,
                    "suit1",
                )
            for t in np.linspace(0, 1, 11):
                s.box(
                    c + f @ vec(0, 0.022 - 0.112 * t, front),
                    (0.080 * (1 - t) + 0.004, 0.009, 0.005),
                    ink,
                    "body",
                    f,
                    "suit1",
                )
        for sign in (-1, 1):
            s.ellipsoid(
                c + f @ vec(-sign * 0.122, sign * 0.190, front),
                (0.020, 0.028, 0.006),
                ink,
                "body",
                f,
                f"corner{i}{sign}",
            )
    return {"main": "#d8263a", "ink": "#2f2b3c"}


def broken_sword(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-30)
    c = vec(-0.10, 0.20, 0)
    s.tube(c + f @ vec(0, -0.20, 0), c + f @ vec(0, -0.02, 0), 0.026, 0.026, "leather", "body", "grip")
    s.ellipsoid(c + f @ vec(0, -0.22, 0), (0.040,) * 3, "gold", "body", group="pommel")
    s.tube(c + f @ vec(-0.13, 0, 0), c + f @ vec(0.13, 0, 0), 0.026, 0.026, "gold", "body", "guard")
    s.box(c + f @ vec(0, 0.13, 0), (0.052, 0.120, 0.014), "main", "body", f, "blade")
    for x, tall in ((-0.036, 0.030), (0.0, 0.060), (0.034, 0.016)):  # a jagged end
        s.box(
            c + f @ vec(x, 0.25 + tall * 0.6, 0),
            (0.017, tall, 0.013),
            "main",
            "body",
            f @ rot_z(12),
            "blade",
        )
    s.box(c + f @ vec(0, 0.13, 0.014), (0.010, 0.110, 0.004), "dark", "body", f, "groove")
    g = rot_z(-48)
    d = vec(0.25, 0.42, 0)
    for t in np.linspace(0, 1, 14):
        s.box(
            d + g @ vec(0, 0.20 * t - 0.08, 0),
            (0.050 * (1 - t**2) + 0.004, 0.012, 0.013),
            "main",
            "body",
            g,
            "tip",
        )
    for x, y in ((0.12, 0.24), (0.24, 0.23), (0.05, 0.52)):
        s.box(vec(x, y, 0), (0.018, 0.014, 0.008), "main", "body", rot_z(x * 400), f"bit{x}")
    return {"main": "#c0cad8", "dark": "#8a94a8"}


def binoculars(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-22)
    c = vec(0, 0.23, 0)
    for sign in (-1, 1):
        x = sign * 0.125
        for z0, z1, a, b, mat in (
            (-0.26, -0.17, 0.066, 0.070, "gunmetal"),
            (-0.17, 0.02, 0.078, 0.098, "main"),
            (0.02, 0.22, 0.104, 0.118, "main"),
            (0.20, 0.25, 0.126, 0.126, "gunmetal"),
        ):
            s.tube(c + f @ vec(x, 0, z0), c + f @ vec(x, 0, z1), a, b, mat, "body", f"tube{sign}{z0}")
        s.ellipsoid(c + f @ vec(x, 0, 0.330), (0.098, 0.098, 0.050), "glass", "body", f, f"lens{sign}")
        s.ellipsoid(
            c + f @ vec(x - 0.030, 0.034, 0.372),
            (0.026, 0.018, 0.012),
            "eye_white",
            "body",
            f,
            f"glint{sign}",
        )
    s.tube(
        c + f @ vec(-0.09, 0.02, -0.02),
        c + f @ vec(0.09, 0.02, -0.02),
        0.040,
        0.040,
        "gunmetal",
        "body",
        "bridge",
    )
    s.ellipsoid(c + f @ vec(0, 0.055, -0.03), (0.030, 0.030, 0.050), "metal", "body", f, "wheel")
    return {"main": "#5a6a48", "glass": "#5fb8f0"}


def canteen(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.26, 0)
    s.ellipsoid(c, (0.245, 0.245, 0.105), "main", "body", group="body")
    loop(s, c, 0.238, 0.026, "leather", "seam")
    s.tube(vec(0, 0.49, 0), vec(0, 0.57, 0), 0.046, 0.042, "metal", "body", "neck")
    s.tube(vec(0, 0.58, 0), vec(0, 0.62, 0), 0.056, 0.056, "wood", "body", "cap")
    for sign in (-1, 1):
        blob(s, sign * 0.175, 0.455, 0, (0.030, 0.034, 0.026), "metal", f"ring{sign}")
        chain(
            s,
            [
                vec(sign * (0.18 + 0.13 * np.sin(2.6 * t)), 0.46 + 0.28 * t, -0.05)
                for t in np.linspace(0, 1, 9)
            ],
            0.018,
            0.018,
            "leather",
            "strap",
        )
    chain(
        s,
        [vec(x, 0.74 + 0.03 * np.cos(x * 6), -0.05) for x in np.linspace(-0.25, 0.25, 9)],
        0.018,
        0.018,
        "leather",
        "strap",
    )
    s.ellipsoid(vec(0, 0.26, 0.104), (0.076, 0.076, 0.014), "leather", "body", group="mark")
    s.ellipsoid(vec(0, 0.25, 0.117), (0.030, 0.038, 0.008), "water", "body", group="drop")
    return {"main": "#c89a5a", "leather": "#7f4c2a", "water": "#6fc8f4"}


def cross(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.045, 0), (0.170, 0.045, 0.110), "stone", "body", group="base")
    s.box(vec(0, 0.400, 0), (0.052, 0.330, 0.042), "main", "body", group="post")
    s.box(vec(0, 0.520, 0), (0.205, 0.052, 0.044), "main", "body", group="arms")
    for at in (vec(0, 0.735, 0), vec(-0.215, 0.52, 0), vec(0.215, 0.52, 0)):
        s.ellipsoid(at, (0.056, 0.056, 0.048), "gold", "body", group=f"end{at[0]}")
    loop(s, vec(0, 0.52, 0), 0.118, 0.017, "gold", "halo")
    s.ellipsoid(vec(0, 0.52, 0.050), (0.040, 0.040, 0.022), "gem", "body", group="gem")
    return {"main": "#8a5a34", "stone": "#8d8f9c", "gem": "#d8323a"}


_MADE = r"(?<!\bde )(?<!\bem )(?<!\bd[ao] )"
LOOT: list[tuple[str, str, float, Builder]] = [
    ("coal", r"(?<!mina de )\bcarv(?:ao|oes)\b|\bcoal\b|\bcharcoal", 0, coal),
    ("planks", rf"\btabuas?\b|{_MADE}\bmadeiras?\b|\bplanks?\b|\blumber\b", 34, planks),
    ("leather", rf"{_MADE}\bcouros?\b|peles? de animal|\bhide\b|(?:raw )?\bleather\b$", 0, leather),
    ("cloth", rf"{_MADE}\btecidos?\b|\bfabric\b|(?:roll of|bolt of) cloth", 24, cloth),
    ("wool", rf"{_MADE}\blas?\b(?! [a-z])|\bwool\b", 20, wool),
    ("fang", r"\bdentes?\b(?! de leao| de alho)|\bpresas?\b|\bfangs?\b|\btooth\b|\bteeth\b", 0, fang),
    ("scale", r"\bescamas?\b|dragon scales?|fish scales?", 0, scale),
    ("claw", r"\bgarras?\b|\bclaws?\b", 0, claw),
    ("pearl", r"\bperolas?\b|\bpearls?\b", 0, pearl),
    ("ice_cube", r"(?:cubos?|pedras?) de gelo|ice cubes?", 30, ice_cube),
    ("stalactite", r"\bestala[cg]?[tm]ites?\b|\bstala[cg]tites?\b", 0, stalactite),
    ("herb", r"\bervas?\b|\bherbs?\b|plantas? medicina(?:l|is)", 0, herb),
    ("clover", r"\btrevos?\b|\bclovers?\b", 0, clover),
    ("seeds", r"\bsementes?\b|\bseeds?\b", 0, seeds),
    (
        "acid_puddle",
        r"pocas? de (?:acido|veneno|gosma|lodo)|(?:acid|slime|toxic) (?:puddle|pool)",
        0,
        acid_puddle,
    ),
    (
        "blood_puddle",
        r"pocas? de sangue|(?:manchas? de sangue)|blood (?:puddle|pool|stain)",
        0,
        blood_puddle,
    ),
    ("puddle", r"\bpocas?\b(?! d[eo] (?:elixir))|\bpuddles?\b", 0, puddle),
    ("empty_flask", r"(?:frascos?|potes? de vidro) vazios?|empty (?:flask|bottle|vial)", 0, empty_flask),
    (
        "poison",
        r"(?:frascos? de |pocao de )?\bvenenos?\b|\bpoison\b",
        0,
        poison,
    ),
    ("blood_vial", r"(?:frascos? de )?\bsangue\b|blood vial|\bblood\b", 0, blood_vial),
    ("eyeball", r"(?<!tapa.)\bolho\b|globos? ocular(?:es)?|\beye ?balls?\b", 0, eyeball),
    ("brain", r"\bcerebros?\b|\bmiolos\b|\bbrains?\b", 24, brain),
    ("horn", r"\bchifres?\b|unicorn horn|\bhorns?\b", 0, horn),
    (
        "zombie_hand",
        r"m(?:ao|aos) (?:d[eo] )?(?:zumbi|morto|cadaver|esqueleto)|zombie hand",
        14,
        zombie_hand,
    ),
    ("rune", r"\brunas?\b|pedras? runicas?|\brunes?\b|\brunestone", 20, rune),
    ("orb", r"\borbes?\b|\besferas? (?:magica|de energia|de poder)s?|\borbs?\b", 0, orb),
    (
        "magic_circle",
        r"pentagramas?|(?:circulos?|selos?) (?:magico|de invocacao|arcano)s?|magic circle|"
        r"summoning circle|pentagrams?",
        0,
        magic_circle,
    ),
    (
        "soul_shard",
        r"fragmentos? (?:de|da) (?:alma|cristal|energia|poder)|(?:soul|crystal) shards?|\balmas? presa",
        0,
        soul_shard,
    ),
    ("idol", r"\bidolos?\b|estatuetas?|\bidols?\b|\bfigurine", 20, idol),
    ("dragon_egg", r"ovos? de dragao|dragon eggs?", 0, dragon_egg),
    ("padlock", r"\bcadeados?\b|\bpadlocks?\b", 24, padlock),
    ("chain_links", r"\bcorrentes?\b(?! (?:de ar|eletrica|sanguinea))|\bchains?\b", 0, chain_links),
    ("chandelier", r"\blustres?\b|\bchandeliers?\b", 0, chandelier),
    ("ship_wheel", r"\btimao\b|\btimoes\b|leme de navio|ship'?s? ?wheel|\bhelm\b", 24, ship_wheel),
    ("bandage", r"\bbandage(?:m|ns)\b|\bataduras?\b|\bcurativos?\b|\bgaze\b|\bbandages?\b", 0, bandage),
    ("cannonball", r"(?:balas?|bolas?) de canhao|cannon ?balls?", 0, cannonball),
    (
        "ammo",
        r"\bmunic(?:ao|oes)\b|\bcartuchos?\b|\bprojeteis\b|balas? de (?:revolver|pistola|fuzil|arma)|"
        r"\bammo\b|\bammunition|\bbullets?\b",
        14,
        ammo,
    ),
    (
        "playing_card",
        r"cartas? de (?:baralho|jogo|jogar)|\bbaralhos?\b|playing cards?|deck of cards",
        14,
        playing_card,
    ),
    ("broken_sword", r"espadas? (?:quebrada|partida)s?|broken sword", 0, broken_sword),
    ("binoculars", r"\bbinoculos?\b|\bbinoculars?\b", 24, binoculars),
    ("canteen", r"\bcanti(?:l|s)\b|odre|\bcanteen|water ?skin", 20, canteen),
    ("cross", r"(?<!da )\bcruz(?:es)?\b(?! vermelha)|crucifixos?|\bcrucifix", 20, cross),
]
