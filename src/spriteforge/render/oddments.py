"""Thrown weapons, things to wear, small life of the sea and the woods, instruments and street furniture.

Each builder faces +z. ``ODDMENTS`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random
from itertools import pairwise

import numpy as np

from spriteforge.render.goods import loop, round_wall
from spriteforge.render.landmarks import Builder, Colours
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec


def chain(s: Scene, spots: list[Vec], ra: float, rb: float, mat: str, group: str,
          layer: str = "body") -> None:
    """A bent tube that gets thinner or thicker along the way."""
    last = len(spots) - 1
    for i, (a, b) in enumerate(pairwise(spots)):
        s.tube(a, b, ra + (rb - ra) * i / last, ra + (rb - ra) * (i + 1) / last, mat, layer, group)


# --- weapons to throw and swing ---------------------------------------------------------------------
def nunchaku(s: Scene, r: random.Random) -> Colours:
    tips = []
    for sign, lean in ((-1, 14), (1, -34)):
        f = rot_z(lean)
        c = vec(sign * 0.15, 0.30, 0)
        s.tube(c + f @ vec(0, -0.24, 0), c + f @ vec(0, 0.20, 0), 0.046, 0.038, "main", "body",
               f"stick{sign}")
        for y in (-0.21, 0.10):
            s.tube(c + f @ vec(0, y, 0), c + f @ vec(0, y + 0.05, 0), 0.050, 0.049, "gold", "body",
                   f"band{sign}{y}")
        tips.append(c + f @ vec(0, 0.225, 0))
    for i, t in enumerate(np.linspace(0, 1, 9)):
        at = tips[0] * (1 - t) + tips[1] * t + vec(0, 0.13 * np.sin(np.pi * t), 0)
        s.ellipsoid(at, (0.024, 0.020, 0.018), "metal" if i % 2 else "gunmetal", "chain",
                    group=f"c{i % 2}")
    return {"main": "#a8322e"}


def shuriken(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.36, 0)
    for k in range(4):
        f = rot_z(90 * k + 14)
        for t in np.linspace(0, 1, 12):
            s.box(c + f @ vec(0.05 * (1 - t), 0.09 + 0.25 * t, 0), (0.100 * (1 - t) + 0.004, 0.015,
                  0.012), "main", "body", f, f"blade{k}")
        s.tube(c + f @ vec(0.02, 0.10, 0.016), c + f @ vec(0, 0.32, 0.010), 0.014, 0.004, "edge", "body",
               f"edge{k}")
    s.ellipsoid(c, (0.115, 0.115, 0.020), "main", "body", group="hub")
    loop(s, c + vec(0, 0, 0.016), 0.066, 0.015, "edge", "ring")
    s.ellipsoid(c + vec(0, 0, 0.018), (0.050, 0.050, 0.012), "outline", "body", group="hole")
    return {"main": "#5d6880", "edge": "#c8d2e0"}


def boomerang(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 34):
        a = np.pi * (0.04 + 0.92 * t)
        at = vec(-0.36 * np.cos(a), 0.12 + 0.40 * np.sin(a) ** 0.8, 0)
        mat = "gold" if 0.12 < t < 0.20 or 0.80 < t < 0.88 else "cape" if 0.44 < t < 0.56 else "main"
        s.ellipsoid(at, (0.074, 0.074, 0.028), mat, "body", group="wing")
    return {"main": "#b8743a", "cape": "#c8403a"}


def whip(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(-0.34, 0.06, 0), vec(-0.17, 0.27, 0), 0.044, 0.034, "wood", "body", "grip")
    for t in (0.0, 0.5, 1.0):
        s.ellipsoid(vec(-0.34 + 0.17 * t, 0.06 + 0.21 * t, 0), (0.050,) * 3, "gold", "body",
                    group=f"ring{t}")
    spots = []
    for t in np.linspace(0, 1, 46):  # two loops that open towards the tip
        a = np.radians(200 - 830 * t)
        w = 0.17 + 0.10 * t
        spots.append(vec(0.09 + w * np.cos(a), 0.36 + w * 0.86 * np.sin(a), 0.10 * t))
    chain(s, [vec(-0.17, 0.27, 0), *spots], 0.034, 0.013, "main", "lash")
    return {"main": "#7a4630"}


def arrow(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-45), vec(0, 0.38, 0)
    s.tube(c + f @ vec(0, -0.42, 0), c + f @ vec(0, 0.34, 0), 0.020, 0.020, "wood", "body", "shaft")
    for t in np.linspace(0, 1, 10):
        s.box(c + f @ vec(0, 0.32 + 0.17 * t, 0), (0.078 * (1 - t) + 0.004, 0.012, 0.022), "metal",
              "body", f, "head")
        for sign in (-1, 1):
            s.box(c + f @ vec(sign * 0.045, -0.42 + 0.18 * t - 0.02, 0), (0.042, 0.012, 0.010), "main",
                  "body", f @ rot_z(sign * 24), f"feather{sign}")
    return {"main": "#d8403a"}


def dynamite(s: Scene, r: random.Random) -> Colours:
    for i, (x, z) in enumerate(((-0.11, -0.05), (0.11, -0.05), (0, 0.09))):
        s.tube(vec(x, 0.03, z), vec(x, 0.42, z), 0.100, 0.100, "main", "body", f"stick{i}")
        s.ellipsoid(vec(x, 0.42, z), (0.094, 0.018, 0.094), "bone", "body", group=f"end{i}")
        chain(s, [vec(x, 0.42, z), vec(x * 0.6, 0.52, z * 0.6), vec(0.01, 0.58, 0)], 0.014, 0.014,
              "wood", f"fuse{i}")
    for y in (0.13, 0.30):
        for x, z in ((-0.11, -0.05), (0.11, -0.05), (0, 0.09)):
            s.tube(vec(x, y, z), vec(x, y + 0.035, z), 0.107, 0.107, "outline", "body", f"tape{y}")
    chain(s, [vec(0.01, 0.58, 0), vec(0.07, 0.66, 0), vec(0.05, 0.74, 0)], 0.016, 0.016, "wood", "fuse")
    s.ellipsoid(vec(0.05, 0.78, 0), (0.060,) * 3, "flame", "fire", group="spark")
    s.ellipsoid(vec(0.05, 0.78, 0.035), (0.034,) * 3, "flame_core", "fire", group="heart")
    return {"main": "#d2352e"}


def land_mine(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.085, 0.34, 0.32, "main", "base")
    round_wall(s, 0.085, 0.12, 0.23, 0.22, "gunmetal", "ring")
    round_wall(s, 0.12, 0.165, 0.13, 0.11, "main", "plate")
    s.ellipsoid(vec(0, 0.185, 0), (0.052, 0.034, 0.052), "flame", "body", group="light")
    for a in range(0, 360, 60):
        s.ellipsoid(rot_y(a + 20) @ vec(0, 0.095, 0.275), (0.030, 0.018, 0.030), "metal", "body",
                    group=f"bolt{a}")
    return {"main": "#5d6b45", "flame": "#f0443a"}


# --- to wear ----------------------------------------------------------------------------------------
def vest(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 18):
        w = 0.225 - 0.025 * np.sin(np.pi * t)
        s.ellipsoid(vec(0, 0.06 + 0.40 * t, 0), (w, 0.028, 0.125), "main", "body", group="shell",
                    shade=(1, 0.2, 1))
    for sign in (-1, 1):
        s.tube(vec(sign * 0.135, 0.44, 0.02), vec(sign * 0.125, 0.60, 0), 0.066, 0.060, "main", "body",
               f"strap{sign}")
        s.box(vec(sign * 0.115, 0.17, 0.135), (0.066, 0.058, 0.026), "dark", "body",
              group=f"pouch{sign}")
        s.box(vec(sign * 0.115, 0.215, 0.142), (0.070, 0.016, 0.028), "main", "body",
              group=f"flap{sign}")
    s.box(vec(0, 0.355, 0.126), (0.115, 0.075, 0.014), "dark", "body", group="plate")
    s.box(vec(0, 0.355, 0.142), (0.080, 0.022, 0.004), "eye_white", "body", group="label")
    return {"main": "#4a5a78", "dark": "#333f58"}


def cloak(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 26):  # it hangs in folds
        wide = 0.15 + 0.19 * t ** 0.8
        for k, a in enumerate(np.linspace(-150, 150, 19)):
            fold = 1 + 0.10 * t * np.cos(np.radians(a * 7))
            d = rot_y(180 + float(a)) @ vec(0, 0, wide * fold)
            s.ellipsoid(vec(d[0], 0.60 - 0.56 * t, d[2] * 0.70), (0.040, 0.026, 0.034), "main", "body",
                        group=f"fold{k // 3}")
    for t in np.linspace(0, 1, 12):  # the inside
        s.ellipsoid(vec(0, 0.58 - 0.50 * t, -0.04), (0.10 + 0.16 * t, 0.034, 0.05), "dark", "body",
                    group="lining")
    loop(s, vec(0, 0.615, 0.0), 0.105, 0.046, "gold", "collar", rot_x(76))
    s.ellipsoid(vec(0, 0.585, 0.125), (0.040, 0.040, 0.024), "glow", "body", group="gem")
    return {"main": "#6a3fa8", "dark": "#33245a", "glow": "#5fe0f0"}


def belt(s: Scene, r: random.Random) -> Colours:
    for y in (0.12, 0.16, 0.20):
        for a in range(0, 360, 10):
            d = rot_y(a) @ vec(0, 0, 0.33)
            s.ellipsoid(vec(d[0], y, d[2] * 0.62), (0.036, 0.030, 0.032), "main", "body", group="strap")
    s.box(vec(0, 0.16, 0.225), (0.090, 0.088, 0.020), "gold", "body", group="buckle")
    s.box(vec(0, 0.16, 0.243), (0.052, 0.050, 0.008), "main", "body", group="hole")
    s.box(vec(0.02, 0.16, 0.254), (0.058, 0.012, 0.008), "gold", "body", group="pin")
    s.box(vec(-0.22, 0.13, 0.175), (0.052, 0.070, 0.040), "leather", "body", rot_y(-34), "pouch")
    return {"main": "#7a4630", "leather": "#a8703f"}


def wristwatch(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        for t in np.linspace(0, 1, 12):
            s.box(vec(0, 0.38 + sign * (0.16 + 0.20 * t), -0.05 * t), (0.085 - 0.022 * t, 0.014, 0.018),
                  "main", "body", group=f"strap{sign}")
    c = vec(0, 0.38, 0.02)
    s.ellipsoid(c, (0.185, 0.185, 0.040), "gold", "body", group="case")
    s.ellipsoid(c + vec(0, 0, 0.018), (0.150, 0.150, 0.032), "eye_white", "body", group="face")
    s.box(c + vec(0.195, 0, 0), (0.024, 0.026, 0.020), "gold", "body", group="crown")
    for k in range(12):
        a = np.radians(30 * k)
        s.ellipsoid(c + vec(0.122 * np.sin(a), 0.122 * np.cos(a), 0.046), (0.011, 0.011, 0.006),
                    "outline", "body", group="marks")
    for a, long in ((50, 0.095), (-40, 0.070)):
        tip = vec(long * np.sin(np.radians(a)), long * np.cos(np.radians(a)), 0.052)
        s.tube(c + vec(0, 0, 0.052), c + tip, 0.013, 0.010, "outline", "body", f"hand{a}")
    return {"main": "#5a3a2a"}


# --- woods and sea ----------------------------------------------------------------------------------
def spider_web(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.42, 0)
    spots = [c + vec(0.42 * np.sin(np.radians(a)), 0.42 * np.cos(np.radians(a)), 0)
             for a in np.arange(10, 370, 45)]
    for i, tip in enumerate(spots):
        s.tube(c, tip, 0.011, 0.011, "main", "body", f"ray{i}")
        after = spots[(i + 1) % len(spots)]
        for t in (0.28, 0.52, 0.76, 0.96):  # the threads sag towards the middle
            a, b = c + (tip - c) * t, c + (after - c) * t
            mid = c + ((a + b) / 2 - c) * 0.86
            chain(s, [a, mid, b], 0.008, 0.008, "main", f"thread{t}")
    at = c + vec(0.13, -0.12, 0.05)
    s.ellipsoid(at, (0.046, 0.054, 0.040), "outline", "spider", group="body")
    s.ellipsoid(at + vec(0, 0.055, 0.01), (0.030,) * 3, "outline", "spider", group="head")
    for sign in (-1, 1):
        for k in range(4):
            y = 0.045 - 0.030 * k
            chain(s, [at + vec(0, y * 0.5, 0), at + vec(sign * 0.075, y + 0.020, 0.02),
                      at + vec(sign * 0.110, y * 1.6 - 0.020, 0)], 0.010, 0.008, "outline", "leg",
                  "spider")
    s.ellipsoid(at + vec(0, -0.01, 0.036), (0.016, 0.022, 0.010), "flame", "spider", group="mark")
    return {"main": "#e8ecf4", "flame": "#e0443a"}


def cocoon(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(-0.32, 0.80, 0), vec(0.32, 0.74, 0), 0.036, 0.026, "wood", "branch", "branch")
    s.tube(vec(0.18, 0.75, 0), vec(0.29, 0.86, 0), 0.018, 0.010, "wood", "branch", "twig")
    s.ellipsoid(vec(0.30, 0.86, 0.02), (0.060, 0.032, 0.020), "leaf", "branch", rot_z(30), "leaf")
    s.tube(vec(0, 0.77, 0), vec(0, 0.68, 0), 0.018, 0.034, "main", "body", "stalk")
    for i, t in enumerate(np.linspace(0, 1, 26)):
        w = 0.165 * np.sin(np.pi * (0.10 + 0.86 * t)) ** 0.75
        s.ellipsoid(vec(0, 0.69 - 0.60 * t, 0), (w, 0.024, w), "main", "body", rot_z(9), f"wrap{i // 3}")
    s.ellipsoid(vec(0.02, 0.40, 0.140), (0.045, 0.085, 0.030), "glow", "body", rot_z(9), "light")
    return {"main": "#d8c89a", "glow": "#bdf07a", "leaf": "#5fa84a"}


def anthill(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 16):
        w = 0.40 * (1 - t) ** 0.8 + 0.085
        s.ellipsoid(vec(0.015 * np.sin(9 * t), 0.03 + 0.36 * t, 0), (w, 0.040, w * 0.9), "main", "body",
                    group=f"soil{int(t * 5)}")
    s.ellipsoid(vec(0, 0.415, 0.01), (0.066, 0.026, 0.060), "outline", "body", group="hole")
    s.ellipsoid(vec(0.17, 0.14, 0.262), (0.046, 0.038, 0.030), "outline", "body", group="hole2")
    for i, (x, y, z, turn) in enumerate(((-0.12, 0.26, 0.20, 40), (-0.20, 0.10, 0.31, 20),
                                         (0.05, 0.13, 0.33, -50), (0.30, 0.05, 0.27, 80),
                                         (0.10, 0.33, 0.13, 10))):
        f = rot_z(turn)
        for k, part in ((-0.030, 0.024), (0.004, 0.015), (0.032, 0.019)):
            s.ellipsoid(vec(x, y, z + 0.03) + f @ vec(k, 0, 0), (part, part * 0.85, part), "ant", "ants",
                        group=f"ant{i}")
    return {"main": "#a8693c", "ant": "#3a2030"}


def seashell(s: Scene, r: random.Random) -> Colours:
    for i, a in enumerate(np.linspace(-68, 68, 9)):  # ribs that open like a fan
        for t in np.linspace(0, 1, 14):
            d = rot_z(-float(a)) @ vec(0, 0.08 + 0.42 * t * (1 - 0.0016 * abs(a)), 0)
            w = 0.018 + 0.052 * t
            s.ellipsoid(d + vec(0, 0.05, 0.07 * np.sin(np.pi * min(t, 0.9))), (w, w, 0.045),
                        "main" if i % 2 else "pale", "body", group=f"rib{i}")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.075, 0.075, 0), (0.080, 0.050, 0.040), "main", "body",
                    rot_z(sign * 18), f"ear{sign}")
    s.ellipsoid(vec(0, 0.080, 0.035), (0.060, 0.046, 0.040), "pale", "body", group="hinge")
    return {"main": "#ee8a8f", "pale": "#ffd9cc"}


def coral(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.035, 0), (0.30, 0.060, 0.20), "stone", "base")

    def grow(at: Vec, lean: float, long: float, thick: float, depth: int, name: str) -> None:
        tip = at + rot_z(-lean) @ vec(0, long, 0) + vec(0, 0, r.uniform(-0.03, 0.03))
        s.tube(at, tip, thick, thick * 0.80, "main", "body", name)
        s.ellipsoid(tip, (thick * 0.95,) * 3, "main" if depth else "pale", "body", group=name)
        if depth:
            for k, turn in enumerate((-30, 26)):
                grow(tip, lean + turn + r.uniform(-7, 7), long * 0.78, thick * 0.80, depth - 1,
                     f"{name}{k}")

    for i, (x, lean, long) in enumerate(((-0.13, -24, 0.17), (0.02, 3, 0.21), (0.15, 26, 0.16))):
        grow(vec(x, 0.06, 0.03 * i), lean, long, 0.046, 2, f"c{i}")
    return {"main": "#ec5f6e", "pale": "#ffc0b8", "stone": "#8d8f9c"}


def seaweed(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.025, 0), (0.24, 0.040, 0.15), "stone", "base")
    for i, (x, high, z) in enumerate(((-0.17, 0.46, 0), (-0.06, 0.74, -0.03), (0.06, 0.60, 0.05),
                                      (0.17, 0.40, 0.0))):
        for t in np.linspace(0, 1, 26):
            w = (0.040 + 0.016 * np.sin(26 * t)) * (1.05 - 0.75 * t ** 3)
            s.ellipsoid(vec(x + 0.055 * np.sin(6.5 * t + 1.7 * i), 0.03 + high * t, z), (w, 0.026,
                        0.020), "main" if i % 2 else "dark", "body", group=f"blade{i}")
    return {"main": "#4fae5a", "dark": "#2f7f55", "stone": "#b89a66"}


def lily_pad(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 90):  # a round leaf with a cut
        a, w = 2 * np.pi * 7 * t, 0.36 * t ** 0.5
        if abs((np.degrees(a) % 360) - 40) < 16 and w > 0.06:
            continue
        s.ellipsoid(vec(w * np.sin(a), 0.025, w * np.cos(a)), (0.070, 0.022, 0.070), "main", "body",
                    group="leaf")
    for k in range(9):
        b = np.radians(75 + 36 * k)
        s.tube(vec(0, 0.046, 0), vec(0.33 * np.sin(b), 0.044, 0.33 * np.cos(b)), 0.010, 0.006, "dark",
               "body", "veins")
    at = vec(-0.05, 0.06, -0.03)
    for ring, (count, lean, long, mat) in enumerate(((8, 62, 0.17, "petal"), (6, 34, 0.17, "pale"))):
        for k in range(count):
            f = rot_y(360 * k / count + 20 * ring) @ rot_x(lean)
            s.ellipsoid(at + f @ vec(0, long * 0.62, 0), (0.044, long * 0.62, 0.018), mat, "flower", f,
                        f"p{ring}{k}")
    s.ellipsoid(at + vec(0, 0.095, 0.01), (0.036, 0.034, 0.036), "gold", "flower", group="heart")
    return {"main": "#3f9a4a", "dark": "#2a6f3c", "petal": "#f08ab4", "pale": "#ffd2e2"}


def bonsai(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.075, 0), (0.25, 0.055, 0.15), "pot", "pot", group="pot")
    s.box(vec(0, 0.130, 0), (0.27, 0.018, 0.17), "pot", "pot", group="lip")
    s.ellipsoid(vec(0, 0.145, 0), (0.22, 0.026, 0.13), "leaf", "pot", group="moss")
    for x in (-0.17, 0.17):
        s.box(vec(x, 0.012, 0), (0.040, 0.014, 0.11), "pot", "pot", group=f"foot{x}")
    trunk = [vec(-0.03, 0.14, 0), vec(0.06, 0.25, 0), vec(-0.03, 0.36, 0), vec(0.05, 0.48, 0),
             vec(0.02, 0.56, 0)]
    chain(s, trunk, 0.058, 0.026, "wood", "trunk")
    s.tube(vec(0.05, 0.27, 0), vec(0.22, 0.35, 0.03), 0.030, 0.018, "wood", "body", "bough1")
    s.tube(vec(-0.02, 0.37, 0), vec(-0.21, 0.45, 0.02), 0.028, 0.018, "wood", "body", "bough2")
    for i, (x, y, z, w) in enumerate(((0.24, 0.385, 0.03, 0.125), (-0.23, 0.485, 0.02, 0.130),
                                      (0.03, 0.620, 0, 0.170))):
        for dx, dy, k in ((-0.45, 0, 0.72), (0.45, 0, 0.72), (0, 0.18, 0.90)):
            s.ellipsoid(vec(x + dx * w, y + dy * w, z + 0.02), (w * k, w * 0.40 * k, w * 0.72 * k),
                        "main", "leaves", group=f"cloud{i}{dx}")
    return {"main": "#4a9a48", "pot": "#4a6aa8", "leaf": "#6f8f3f"}


# --- food -------------------------------------------------------------------------------------------
def sushi(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.070, 0), (0.42, 0.020, 0.24), "wood", "board", group="board")
    for x in (-0.28, 0.28):
        s.box(vec(x, 0.026, 0), (0.030, 0.028, 0.22), "wood", "board", group=f"foot{x}")
    for i, (x, z, mat) in enumerate(((-0.24, -0.08, "main"), (-0.02, -0.08, "pale"))):
        s.ellipsoid(vec(x, 0.145, z), (0.085, 0.062, 0.130), "eye_white", "food", group=f"rice{i}")
        s.ellipsoid(vec(x, 0.205, z), (0.090, 0.040, 0.145), mat, "food", group=f"fish{i}")
        for k in (-0.07, 0.0, 0.07):
            s.box(vec(x, 0.238, z + k), (0.060, 0.008, 0.010), "eye_white", "food", group=f"line{i}")
    for i, (x, z) in enumerate(((0.24, -0.09), (0.26, 0.12), (0.06, 0.15))):
        round_wall(s, 0.09, 0.205, 0.088, 0.088, "nori", f"roll{i}", (x, z), "food")
        s.ellipsoid(vec(x, 0.215, z), (0.074, 0.016, 0.074), "eye_white", "food", group=f"top{i}")
        s.ellipsoid(vec(x, 0.228, z), (0.036, 0.016, 0.036), ("main", "leaf", "gold")[i], "food",
                    group=f"heart{i}")
    s.ellipsoid(vec(-0.20, 0.110, 0.17), (0.050, 0.034, 0.042), "leaf", "food", group="wasabi")
    return {"main": "#f08050", "pale": "#e8596a", "nori": "#24382f", "leaf": "#8fc45a"}


def juice(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.42, 0.125, 0.175, "main", "drink")
    round_wall(s, 0.42, 0.50, 0.177, 0.184, "glass", "rim")
    s.ellipsoid(vec(0, 0.425, 0), (0.165, 0.014, 0.165), "main", "body", group="top")
    s.tube(vec(-0.115, 0.10, 0.10), vec(-0.135, 0.38, 0.11), 0.016, 0.018, "eye_white", "body", "shine")
    s.tube(vec(0.02, 0.40, 0), vec(-0.10, 0.66, 0.0), 0.021, 0.021, "cape", "body", "straw")
    s.tube(vec(-0.10, 0.66, 0.0), vec(-0.21, 0.69, 0.0), 0.021, 0.021, "cape", "body", "straw")
    f, c = rot_y(24), vec(0.175, 0.50, 0.05)
    s.ellipsoid(c, (0.105, 0.105, 0.018), "peel", "body", f, "slice")
    s.ellipsoid(c + f @ vec(0, 0, 0.012), (0.084, 0.084, 0.014), "gold", "body", f, "flesh")
    for k in range(3):
        d = rot_z(60 * k + 20) @ vec(0, 0.080, 0)
        s.tube(c + f @ (d + vec(0, 0, 0.026)), c + f @ (vec(0, 0, 0.026) - d), 0.008, 0.008, "eye_white",
               "body", "ribs")
    return {"main": "#f0982a", "glass": "#d6ecf4", "peel": "#e8752a", "gold": "#ffc04a",
            "cape": "#e0453a"}


# --- the street -------------------------------------------------------------------------------------
def phone_booth(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.020, 0), (0.23, 0.020, 0.23), "stone", "base")
    s.box(vec(0, 0.43, 0), (0.165, 0.38, 0.165), "glass", "body", group="inside")
    s.box(vec(0.05, 0.46, 0.168), (0.050, 0.090, 0.006), "outline", "body", group="phone")
    for sx in (-1, 1):
        for sz in (-1, 1):
            s.box(vec(sx * 0.180, 0.43, sz * 0.180), (0.024, 0.39, 0.024), "main", "body",
                  group=f"post{sx}{sz}")
    for turn in (0, 90, -90):
        f = rot_y(turn)
        for y in (0.08, 0.20, 0.32, 0.44, 0.56, 0.68):
            s.box(f @ vec(0, y, 0.180), (0.16, 0.013 if y > 0.1 else 0.045, 0.010), "main", "body", f,
                  f"bar{turn}")
        for x in (-0.055, 0.055):
            s.box(f @ vec(x, 0.42, 0.178), (0.010, 0.32, 0.010), "main", "body", f, f"bar{turn}")
        s.box(f @ vec(0, 0.785, 0.196), (0.140, 0.026, 0.010), "eye_white", "body", f, f"sign{turn}")
    s.box(vec(0, 0.80, 0), (0.205, 0.045, 0.205), "main", "body", group="lintel")
    s.ellipsoid(vec(0, 0.855, 0), (0.195, 0.065, 0.195), "main", "body", group="dome")
    return {"main": "#d2322e", "glass": "#a8dcec"}


def stop_sign(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0, -0.03), vec(0, 0.72, -0.03), 0.026, 0.026, "metal", "post")
    c = vec(0, 0.72, 0)
    for wide, mat, z in ((0.245, "eye_white", 0.0), (0.212, "main", 0.014)):
        for turn in (0, 45, 90, 135):
            s.box(c + vec(0, 0, z), (wide, wide * 0.414, 0.012), mat, "plate", rot_z(turn), mat)
    for i, x in enumerate((-0.135, -0.045, 0.045, 0.135)):  # P A R E at the size of a sprite
        s.box(c + vec(x - 0.022, 0, 0.030), (0.011, 0.062, 0.006), "eye_white", "plate", group="word")
        for y in ((0.052, 0.0), (0.052, 0.0), (0.052, 0.0), (0.052, 0.0, -0.052))[i]:
            s.box(c + vec(x + 0.004, y, 0.030), (0.024, 0.011, 0.006), "eye_white", "plate",
                  group="word")
        if i in (1, 2):
            s.box(c + vec(x + 0.024, -0.030 if i == 2 else 0, 0.030), (0.010, 0.030 if i == 2 else 0.062,
                  0.006), "eye_white", "plate", group="word")
        if i in (0, 2):
            s.box(c + vec(x + 0.026, 0.028, 0.030), (0.010, 0.026, 0.006), "eye_white", "plate",
                  group="word")
    return {"main": "#d2322e"}


def vending_machine(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.42, 0), (0.24, 0.42, 0.17), "main", "body", group="case")
    s.box(vec(-0.045, 0.52, 0.170), (0.165, 0.265, 0.008), "outline", "body", group="window")
    for i, y in enumerate((0.34, 0.47, 0.60, 0.72)):
        s.box(vec(-0.045, y - 0.050, 0.180), (0.160, 0.009, 0.010), "metal", "body", group=f"rack{i}")
        for k, x in enumerate((-0.155, -0.082, -0.009, 0.064)):
            mat = ("flame", "leaf", "gold", "sky", "cape")[(i * 2 + k) % 5]
            s.tube(vec(x, y - 0.034, 0.182), vec(x, y + 0.034, 0.182), 0.027, 0.027, mat, "body",
                   f"can{i}{k}")
            s.ellipsoid(vec(x, y + 0.038, 0.182), (0.022, 0.010, 0.022), "eye_white", "body",
                        group=f"lid{i}{k}")
    s.box(vec(0.180, 0.56, 0.172), (0.038, 0.14, 0.008), "metal", "body", group="panel")
    for i, y in enumerate((0.64, 0.60, 0.56)):
        s.box(vec(0.180, y, 0.182), (0.022, 0.011, 0.006), "outline", "body", group=f"key{i}")
    s.box(vec(0.180, 0.48, 0.182), (0.008, 0.026, 0.006), "outline", "body", group="slot")
    s.box(vec(-0.03, 0.155, 0.172), (0.150, 0.050, 0.010), "outline", "body", group="mouth")
    s.box(vec(0, 0.80, 0.174), (0.215, 0.024, 0.008), "eye_white", "body", group="banner")
    return {"main": "#d2322e", "flame": "#e8752a", "sky": "#4aa8e8", "cape": "#a03fa8",
            "leaf": "#5fb84a"}


# --- instruments and toys ---------------------------------------------------------------------------
def spyglass(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-58) @ rot_y(0), vec(0, 0.30, 0)
    for i, (a, b, w) in enumerate(((-0.40, -0.12, 0.064), (-0.14, 0.14, 0.086), (0.12, 0.40, 0.108))):
        s.tube(c + f @ vec(0, a, 0), c + f @ vec(0, b, 0), w, w, "main", "body", f"tube{i}")
        for y in (a, b - 0.035):
            s.tube(c + f @ vec(0, y, 0), c + f @ vec(0, y + 0.035, 0), w + 0.014, w + 0.014, "gold",
                   "body", f"ring{i}{y}")
    s.ellipsoid(c + f @ vec(0, 0.405, 0), (0.098, 0.014, 0.098), "glass", "body", f, "lens")
    return {"main": "#7a4630", "glass": "#8fdcf4"}


def telescope(s: Scene, r: random.Random) -> Colours:
    top = vec(0, 0.44, 0)
    for a in (40, 160, 280):
        s.tube(top, rot_y(a) @ vec(0, 0, 0.27), 0.024, 0.018, "wood", "legs", f"leg{a}")
        s.tube(top * 0.5 + rot_y(a) @ vec(0, 0, 0.135), top * 0.5, 0.010, 0.010, "gold", "legs", "brace")
    s.ellipsoid(top, (0.050,) * 3, "gold", "legs", group="joint")
    f = rot_x(-58)
    c = vec(0, 0.55, 0)
    tubes = ((-0.30, -0.16, 0.044), (-0.18, 0.12, 0.076), (0.10, 0.36, 0.096))
    for i, (near, far, w) in enumerate(tubes):
        s.tube(c + f @ vec(0, 0, near), c + f @ vec(0, 0, far), w, w, "main", "body", f"tube{i}")
        s.tube(c + f @ vec(0, 0, far - 0.03), c + f @ vec(0, 0, far), w + 0.013, w + 0.013, "gold",
               "body", f"ring{i}")
    s.ellipsoid(c + f @ vec(0, 0, 0.365), (0.086, 0.086, 0.012), "glass", "body", f, "lens")
    s.tube(c + f @ vec(0, 0.115, -0.10), c + f @ vec(0, 0.115, 0.06), 0.022, 0.026, "gold", "body",
           "finder")
    return {"main": "#3a5a9c", "glass": "#8fdcf4"}


def globe(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.05, 0.19, 0.17, "wood", "base")
    s.tube(vec(0, 0.05, 0), vec(0, 0.17, 0), 0.030, 0.026, "wood", "body", "stem")
    c, f = vec(0, 0.46, 0), rot_z(-23)
    s.ellipsoid(c, (0.235,) * 3, "main", "ball", group="sea")
    lands = ((-34, 34, 0.085, 0.060), (-24, 12, 0.060, 0.080), (-14, -28, 0.050, 0.095),
             (30, 30, 0.095, 0.060), (38, 2, 0.060, 0.085), (60, 34, 0.080, 0.070),
             (70, -22, 0.055, 0.045),
             (4, 62, 0.080, 0.040), (150, 20, 0.10, 0.09), (200, -10, 0.08, 0.10), (-80, 20, 0.07, 0.07))
    for i, (a, up, w, h) in enumerate(lands):
        turn = f @ rot_y(a) @ rot_x(-up)
        s.ellipsoid(c + turn @ vec(0, 0, 0.222), (w, h, 0.022), "leaf", "ball", turn, f"land{i}")
    for on in np.radians(np.linspace(-155, 25, 24)):
        at = vec(0.278 * np.cos(on), 0.278 * np.sin(on), 0)
        s.ellipsoid(c + rot_z(67) @ at, (0.021,) * 3, "gold", "frame", group="arc")
    for sign in (-1, 1):
        s.ellipsoid(c + f @ vec(0, sign * 0.262, 0), (0.032,) * 3, "gold", "frame", group=f"pole{sign}")
    return {"main": "#3f8fd8", "leaf": "#5fb04a"}


def microscope(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.030, 0), (0.17, 0.030, 0.20), "gunmetal", "body", group="foot")
    spots = [vec(0, 0.05, -0.13), vec(0, 0.22, -0.20), vec(0, 0.40, -0.18), vec(0, 0.52, -0.06)]
    chain(s, spots, 0.046, 0.040, "main", "arm")
    s.box(vec(0, 0.215, 0.02), (0.130, 0.018, 0.120), "gunmetal", "body", group="stage")
    s.box(vec(0, 0.240, 0.03), (0.080, 0.008, 0.032), "glass", "body", group="slide")
    s.ellipsoid(vec(0, 0.250, 0.03), (0.022, 0.008, 0.018), "leaf", "body", group="sample")
    s.ellipsoid(vec(0, 0.085, 0.04), (0.060, 0.030, 0.060), "flame_core", "body", group="lamp")
    f, c = rot_x(-16), vec(0, 0.50, 0.0)
    s.tube(c + f @ vec(0, -0.10, 0.04), c + f @ vec(0, 0.17, 0.04), 0.056, 0.056, "eye_white", "body",
           "tube")
    s.tube(c + f @ vec(0, 0.17, 0.04), c + f @ vec(0, 0.25, 0.04), 0.044, 0.050, "gunmetal", "body",
           "eye")
    for k, x in enumerate((-0.050, 0.0, 0.050)):
        s.tube(c + f @ vec(x * 0.5, -0.10, 0.04), c + f @ vec(x, -0.185, 0.04), 0.026, 0.017, "metal",
               "body", f"lens{k}")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.055, 0.28, -0.195), (0.030, 0.046, 0.046), "gunmetal", "body",
                    group=f"knob{sign}")
    return {"main": "#5a78b8", "glass": "#a8e4f4", "leaf": "#e0596a"}


def sewing_machine(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.040, 0), (0.38, 0.040, 0.15), "wood", "base", group="table")
    s.box(vec(0, 0.092, 0), (0.34, 0.016, 0.115), "main", "body", group="bed")
    s.tube(vec(0.23, 0.10, 0), vec(0.21, 0.40, 0), 0.080, 0.064, "main", "body", "pillar")
    s.tube(vec(0.22, 0.42, 0), vec(-0.20, 0.42, 0), 0.070, 0.056, "main", "body", "arm")
    s.tube(vec(-0.21, 0.46, 0), vec(-0.21, 0.27, 0), 0.062, 0.050, "main", "body", "head")
    s.tube(vec(-0.21, 0.28, 0), vec(-0.21, 0.125, 0), 0.014, 0.008, "metal", "body", "needle")
    s.box(vec(-0.21, 0.125, 0.01), (0.036, 0.012, 0.042), "metal", "body", group="shoe")
    s.box(vec(-0.21, 0.112, 0.05), (0.12, 0.008, 0.14), "cape", "body", group="cloth")
    for z in (0.036, 0.0):
        s.ellipsoid(vec(0.335, 0.40, z), (0.018, 0.100, 0.100), "gold" if z else "gunmetal", "body",
                    group=f"wheel{z}")
    s.ellipsoid(vec(0.358, 0.40, 0), (0.012, 0.060, 0.060), "gold", "body", group="hub")
    s.tube(vec(0.02, 0.48, 0), vec(0.02, 0.58, 0), 0.042, 0.042, "flame", "body", "spool")
    for y in (0.485, 0.585):
        s.ellipsoid(vec(0.02, y, 0), (0.050, 0.012, 0.050), "wood", "body", group=f"cap{y}")
    chain(s, [vec(0.02, 0.56, 0.04), vec(-0.14, 0.51, 0.05), vec(-0.21, 0.40, 0.062)], 0.007, 0.007,
          "flame", "thread")
    for x in (-0.06, 0.02, 0.10):
        s.ellipsoid(vec(x, 0.42, 0.062), (0.032, 0.014, 0.010), "gold", "body", group="scroll")
    return {"main": "#2f3448", "cape": "#5a9ad8", "flame": "#e0453a"}


def game_console(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.080, -0.10), (0.31, 0.060, 0.18), "main", "body", group="case")
    s.box(vec(0, 0.145, -0.12), (0.24, 0.012, 0.13), "dark", "body", group="top")
    s.box(vec(0, 0.205, -0.12), (0.115, 0.070, 0.026), "cape", "body", group="cartridge")
    s.box(vec(0, 0.215, -0.092), (0.080, 0.036, 0.006), "eye_white", "body", group="label")
    for x, mat in ((-0.24, "flame"), (-0.18, "eye_white")):
        s.box(vec(x, 0.085, 0.084), (0.022, 0.018, 0.010), mat, "body", group=f"key{x}")
    chain(s, [vec(0.18, 0.07, 0.08), vec(0.32, 0.03, 0.14), vec(0.06, 0.05, 0.26)], 0.013, 0.013,
          "outline", "cord")
    c = vec(0, 0.060, 0.33)
    s.box(c, (0.200, 0.034, 0.075), "bone", "pad", group="pad")
    for sign in (-1, 1):
        s.ellipsoid(c + vec(sign * 0.200, 0, 0.004), (0.120, 0.044, 0.120), "bone", "pad", group="pad")
    for half in ((0.074, 0.014, 0.026), (0.026, 0.014, 0.074)):
        s.box(c + vec(-0.195, 0.044, 0), half, "outline", "pad", group="cross")
    for dx, dz, mat in ((0.150, 0.0, "flame"), (0.245, 0.0, "leaf"), (0.198, -0.055, "glow"),
                        (0.198, 0.055, "gold")):
        s.ellipsoid(c + vec(dx, 0.046, dz), (0.030, 0.016, 0.030), mat, "pad", group=f"b{dx}{dz}")
    return {"main": "#a8aebe", "dark": "#767e94", "cape": "#3a4258", "flame": "#e0453a",
            "leaf": "#5fc45a", "glow": "#4a9af0"}


def teddy_bear(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.23, 0), (0.165, 0.190, 0.145), "main", "body", group="trunk")
    s.ellipsoid(vec(0, 0.22, 0.075), (0.105, 0.130, 0.085), "pale", "body", group="belly")
    head = vec(0, 0.52, 0.01)
    s.ellipsoid(head, (0.175, 0.155, 0.150), "main", "body", group="head")
    s.ellipsoid(head + vec(0, -0.045, 0.125), (0.075, 0.056, 0.052), "pale", "body", group="snout")
    s.ellipsoid(head + vec(0, -0.022, 0.175), (0.028, 0.020, 0.016), "outline", "body", group="nose")
    for sign in (-1, 1):
        s.ellipsoid(head + vec(sign * 0.130, 0.120, 0), (0.066, 0.066, 0.042), "main", "body",
                    group=f"ear{sign}")
        s.ellipsoid(head + vec(sign * 0.130, 0.118, 0.032), (0.038, 0.038, 0.020), "pale", "body",
                    group=f"inner{sign}")
        s.ellipsoid(head + vec(sign * 0.066, 0.020, 0.138), (0.020, 0.024, 0.014), "outline", "body",
                    group=f"eye{sign}")
        s.ellipsoid(vec(sign * 0.185, 0.285, 0.055), (0.062, 0.110, 0.066), "main", "body",
                    rot_z(sign * 34), f"arm{sign}")
        s.ellipsoid(vec(sign * 0.130, 0.070, 0.135), (0.078, 0.072, 0.105), "main", "body",
                    rot_y(sign * 22), f"leg{sign}")
        s.ellipsoid(vec(sign * 0.158, 0.075, 0.232), (0.046, 0.048, 0.018), "pale", "body",
                    rot_y(sign * 22), f"sole{sign}")
        s.ellipsoid(vec(sign * 0.055, 0.385, 0.135), (0.052, 0.036, 0.024), "cape", "body",
                    rot_z(sign * 14), f"bow{sign}")
    s.ellipsoid(vec(0, 0.385, 0.150), (0.022,) * 3, "cape", "body", group="knot")
    return {"main": "#b0763f", "pale": "#ead0a0", "cape": "#d8403a"}


def aquarium(s: Scene, r: random.Random) -> Colours:
    """Drawn as the picture of a full tank: water behind the frame, with what swims in front of it."""
    s.box(vec(0, 0.045, 0), (0.300, 0.045, 0.160), "main", "body", group="base")
    s.box(vec(0, 0.285, 0), (0.280, 0.190, 0.140), "water", "body", group="water")
    s.box(vec(0, 0.482, 0), (0.300, 0.022, 0.160), "main", "body", group="lid")
    for x in (-0.288, 0.288):
        for z in (-0.146, 0.146):
            s.box(vec(x, 0.285, z), (0.012, 0.190, 0.012), "main", "body", group=f"post{x}{z}")
    s.box(vec(0, 0.112, 0.004), (0.282, 0.020, 0.142), "sand", "body", group="sand")
    for x, y, way, mat in ((-0.120, 0.350, 1, "fish"), (0.100, 0.270, -1, "tail"),
                              (-0.030, 0.205, 1, "fish")):
        s.ellipsoid(vec(x, y, 0.146), (0.052, 0.032, 0.014), mat, "fish", group=f"fish{x}")
        s.ellipsoid(vec(x - way * 0.062, y, 0.146), (0.022, 0.032, 0.010), mat, "fish", group=f"fin{x}")
        s.ellipsoid(vec(x + way * 0.028, y + 0.008, 0.160), (0.009, 0.009, 0.006), "outline", "fish",
                    group=f"eye{x}")
    for x, tall in ((-0.235, 0.20), (-0.200, 0.13), (0.205, 0.16), (0.240, 0.24)):
        chain(s, [vec(x + 0.014 * np.sin(4 * t + x * 9), 0.13 + tall * t, 0.146)
                  for t in np.linspace(0, 1, 7)], 0.016, 0.007, "weed", f"weed{x}", "fish")
    for x, y in ((0.030, 0.360), (0.050, 0.405), (0.025, 0.440)):
        s.ellipsoid(vec(x, y, 0.146), (0.011, 0.011, 0.008), "eye_white", "fish", group=f"bubble{y}")
    return {"main": "#4a4660", "water": "#5cc0e6", "sand": "#e8d09a", "fish": "#f0822e",
            "tail": "#f2c832", "weed": "#3f9a4a"}


ODDMENTS: list[tuple[str, str, float, Builder]] = [
    ("nunchaku", r"nunch(?:aku|aco|uck)\w*", 0, nunchaku),
    ("shuriken", r"estrelas? ninja|shuriken|throwing star|ninja star", 0, shuriken),
    ("boomerang", r"bumerangue|boomerang", 0, boomerang), ("whip", r"\bchicote|\bwhip", 0, whip),
    ("arrow", r"\bflechas?\b|\barrows?\b", 0, arrow),
    ("dynamite", r"dinamite|dynamite|\btnt\b", 0, dynamite),
    ("land_mine", r"minas? (?:terrestre|explosiva)s?|land ?mine", 0, land_mine),
    ("vest", r"\bcoletes?\b|\bvest\b", 24, vest),
    ("cloak", r"\bmantos?\b|\bcapas?\b(?! de (?:livro|chuva))|\bcloak|\bcape\b", 20, cloak),
    ("belt", r"\bcintos?\b|cinturao|\bbelt\b", 18, belt),
    ("wristwatch", r"relogios? de (?:pulso|braco)|wrist ?watch", 20, wristwatch),
    ("spider_web", r"teias?\b|spider ?web|cobweb", 0, spider_web),
    ("cocoon", r"\bcasulo|cocoon", 0, cocoon),
    ("anthill", r"formigueiro|ant ?hill", 0, anthill),
    ("seashell", r"\bconchas?\b|sea ?shell", 0, seashell), ("coral", r"\bcora(?:l|is)\b", 0, coral),
    ("seaweed", r"\balgas?\b|sea ?weed|\bkelp", 0, seaweed),
    ("lily_pad", r"vitoria.?regia|nenufar|flor de lotus|lily ?pad|water ?lily|\blotus\b", 0, lily_pad),
    ("bonsai", r"bonsai", 0, bonsai), ("sushi", r"\bsushi|\bsashimi", 24, sushi),
    ("juice", r"\bsucos?\b|limonada|refresco|\bjuice|lemonade|coquetel|cocktail", 0, juice),
    ("phone_booth", r"cabines? telefonica|orelhao|phone ?(?:booth|box)", 24, phone_booth),
    ("stop_sign", r"placas? (?:de )?pare\b|stop sign", 14, stop_sign),
    ("vending_machine", r"maquinas? de (?:refrigerante|venda|lanche|bebida)s?|vending machine", 24,
     vending_machine),
    ("spyglass", r"\blunetas?\b|spyglass", 0, spyglass),
    ("aquarium", r"\baquarios?\b|aquarium|fish ?(?:tank|bowl)", 20, aquarium),
    ("telescope", r"telescopio|telescope", 56, telescope),
    ("globe", r"globos? terrestre|\bglobe\b", 0, globe),
    ("microscope", r"microscopio|microscope", 52, microscope),
    ("sewing_machine", r"maquinas? de costura|sewing machine", -18, sewing_machine),
    ("game_console", r"video ?game|consoles? de jogo|game ?console", 22, game_console),
    ("teddy_bear", r"ursos? de pelucia|\bursinhos?\b|\bpelucia|teddy ?bear", 16, teddy_bear),
]
