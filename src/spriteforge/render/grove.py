"""Nature and outdoor pieces of a map: trees, water, rock, crops, docks and what soldiers dig in.

Each builder faces +z. ``GROVE`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.landmarks import Builder, Colours, spin
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec


def _trunk(s: Scene, high: float, low: float, top: float, mat: str = "wood", lean: float = 0.0) -> Vec:
    end = vec(lean, high, 0)
    s.tube(vec(0, 0, 0), end, low, top, mat, "trunk")
    for a, at in spin(5, low * 1.9, 20):
        s.tube(vec(0, low * 0.9, 0), at, low * 0.55, low * 0.18, mat, "trunk", f"root{a}")
    return end


def _crown(
    s: Scene,
    r: random.Random,
    center: Vec,
    wide: float,
    high: float,
    mats: tuple[str, ...],
    count: int = 13,
) -> None:
    """Leaves in rounded tufts, larger below."""
    for i in range(count):
        up = 1 - 2 * (i + 0.5) / count
        flat = float(np.sqrt(1 - up * up))
        at = center + rot_y(137.5 * i) @ vec(0, high * 0.62 * up, wide * 0.62 * flat)
        w = wide * (0.44 + 0.08 * r.random())
        s.ellipsoid(at, (w, w * 0.80, w), mats[i % len(mats)], "leaves", group=f"tuft{i}")
    s.ellipsoid(center, (wide * 0.74, high * 0.74, wide * 0.74), mats[0], "leaves", group="heart")


def _specks(
    s: Scene,
    center: Vec,
    wide: float,
    high: float,
    mat: str,
    count: int,
    size: float,
    layer: str = "leaves",
) -> None:
    for i in range(count):
        up = 1 - 1.75 * (i + 0.5) / count
        flat = float(np.sqrt(max(1 - up * up, 0)))
        at = center + rot_y(137.5 * i + 30) @ vec(0, high * up, wide * flat)
        s.ellipsoid(at, (size,) * 3, mat, layer, group=f"speck{i}")


def _pool(s: Scene, wide: float, deep: float, rim: str, water: str = "water", y: float = 0.0) -> None:
    s.ellipsoid(vec(0, y + 0.012, 0), (wide, 0.026, deep), rim, "ground", group="bank")
    s.ellipsoid(vec(0, y + 0.030, 0), (wide * 0.86, 0.016, deep * 0.84), water, "water")
    for i, (x, z, long) in enumerate(((-0.35, 0.20, 0.16), (0.30, -0.25, 0.20), (0.15, 0.45, 0.13))):
        s.ellipsoid(
            vec(wide * x, y + 0.046, deep * z),
            (wide * long, 0.004, 0.009),
            "eye_white",
            "water",
            group=f"glint{i}",
        )


def _boulder(
    s: Scene, at: Vec, size: float, mat: str, turn: float, group: str, layer: str = "rock"
) -> None:
    s.box(at, (size, size * 0.72, size * 0.86), mat, layer, rot_y(turn) @ rot_z(12), group)
    s.box(
        at + vec(0, size * 0.18, 0),
        (size * 0.80, size * 0.78, size * 0.74),
        mat,
        layer,
        rot_y(turn + 40) @ rot_x(10),
        group,
    )


# --- trees ------------------------------------------------------------------------------------------
def cherry_tree(s: Scene, r: random.Random) -> Colours:
    _trunk(s, 0.36, 0.062, 0.044)
    for x, y, z in ((-0.20, 0.52, 0.02), (0.20, 0.50, 0.02), (0.02, 0.56, -0.10)):
        s.tube(vec(0, 0.30, 0), vec(x, y, z), 0.036, 0.018, "wood", "trunk", f"limb{x}")
    c = vec(0, 0.62, 0)
    _crown(s, r, c, 0.36, 0.26, ("main", "main", "light"), 15)
    _specks(s, c, 0.345, 0.265, "eye_white", 16, 0.020)
    for i in range(9):  # petals on the ground
        at = rot_y(137.5 * i) @ vec(0, 0.008, 0.16 + 0.022 * i)
        s.ellipsoid(at, (0.022, 0.006, 0.015), "main", "petals", group=f"petal{i}")
    return {"main": "#f2a0bc", "light": "#f9c4d6", "wood": "#6a4238"}


def ipe(s: Scene, r: random.Random) -> Colours:
    _trunk(s, 0.42, 0.055, 0.040)
    for x, y in ((-0.18, 0.58), (0.19, 0.56)):
        s.tube(vec(0, 0.36, 0), vec(x, y, 0), 0.030, 0.016, "wood", "trunk", f"limb{x}")
    c = vec(0, 0.68, 0)
    _crown(s, r, c, 0.31, 0.25, ("main", "light"), 15)
    _specks(s, c, 0.300, 0.250, "light", 14, 0.022)
    for i in range(12):
        s.ellipsoid(
            rot_y(137.5 * i) @ vec(0, 0.008, 0.10 + 0.020 * i),
            (0.022, 0.006, 0.016),
            "main",
            "petals",
            group=f"petal{i}",
        )
    return {"main": "#f2b81e", "light": "#ffdc50", "wood": "#7a5a44"}


def willow(s: Scene, r: random.Random) -> Colours:
    _trunk(s, 0.46, 0.078, 0.052)
    s.ellipsoid(vec(0, 0.640, 0), (0.240, 0.130, 0.240), "main", "leaves", group="cap")
    for ring, (count, radius, low) in enumerate(((16, 0.335, 0.10), (11, 0.235, 0.20))):
        for i, (_, at) in enumerate(spin(count, 1.0, 11 * ring)):  # long branches that hang down
            top = vec(0, 0.700, 0) + at * radius * 0.45
            bend = vec(0, 0.590, 0) + at * radius
            end = vec(0, low + 0.05 * (i % 3), 0) + at * (radius + 0.018)
            mat = "main" if (i + ring) % 2 else "light"
            s.tube(top, bend, 0.056, 0.044, mat, "leaves", f"bough{ring}{i}")
            s.tube(bend, end, 0.040, 0.012, mat, "leaves", f"bough{ring}{i}")
    return {"main": "#6f9f48", "light": "#8dbb58"}


def banana_tree(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0, 0), vec(0, 0.460, 0), 0.066, 0.044, "stem", "trunk")
    for y in (0.10, 0.20, 0.30, 0.40):
        s.ellipsoid(vec(0, y, 0), (0.066, 0.010, 0.066), "wood", "trunk", group=f"ring{y}")
    for i in range(8):  # wide leaves that arch over
        f = rot_y(45 * i + 14)
        rise, long = 0.16 + 0.06 * (i % 2), 0.31
        for t in np.linspace(0, 1, 13):
            w = 0.068 * float(np.sin(np.pi * min(0.12 + 0.80 * t, 1)))
            at = vec(0, 0.450 + rise * float(np.sin(2.2 * t)) - 0.13 * t * t, 0) + f @ vec(
                0, 0, long * t
            )
            s.ellipsoid(at, (w, 0.012, 0.024), "main", "leaves", f, f"leaf{i}")
            s.ellipsoid(at + vec(0, 0.010, 0), (0.008, 0.008, 0.022), "light", "leaves", f, f"rib{i}")
    for row in range(4):  # the bunch
        for k in range(6):
            f = rot_y(60 * k + 30 * row)
            low = vec(0.075, 0.375 - 0.045 * row, 0.105)
            s.tube(low, low + f @ vec(0, 0.022, 0.046), 0.018, 0.010, "fruit", "fruit", f"b{row}{k}")
    s.tube(vec(0.02, 0.45, 0.04), vec(0.075, 0.20, 0.105), 0.012, 0.012, "stem", "fruit", "stalk")
    s.ellipsoid(vec(0.075, 0.175, 0.105), (0.026, 0.040, 0.026), "bud", "fruit", group="bud")
    return {
        "main": "#4f9f44",
        "light": "#9ed068",
        "stem": "#9aa65a",
        "fruit": "#f4cc3a",
        "bud": "#8a3050",
    }


def snowy_pine(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0, 0), vec(0, 0.22, 0), 0.058, 0.050, "wood", "trunk")
    for tier in range(4):
        wide, foot = 0.32 - 0.058 * tier, 0.17 + 0.18 * tier
        for i, (_, at) in enumerate(spin(12 - tier, 1.0, 17 * tier)):
            tip = vec(0, foot, 0) + at * wide
            top = vec(0, foot + 0.215, 0) + at * wide * 0.12
            s.tube(top, tip, wide * 0.24, wide * 0.10, "main", "leaves", f"bough{tier}{i % 2}")
            snow = top + (tip - top) * 0.40 + vec(0, 0.046, 0)  # snow lies on each branch
            s.tube(
                snow,
                tip + vec(0, 0.024, 0) - at * 0.035,
                wide * 0.21,
                wide * 0.09,
                "snow",
                "snow",
                f"snow{tier}{i % 2}",
            )
    s.ellipsoid(vec(0, 0.930, 0), (0.044, 0.060, 0.044), "snow", "snow", group="top")
    s.ellipsoid(vec(0, 0.010, 0), (0.200, 0.022, 0.200), "snow", "ground")
    return {"main": "#2f6f5a", "snow": "#eef4fb"}


def berry_bush(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.200, 0)
    _crown(s, r, c, 0.30, 0.20, ("leaf",), 13)
    for i in range(26):
        up = 0.95 - 1.15 * (i + 0.5) / 26
        flat = float(np.sqrt(1 - up * up))
        at = c + rot_y(137.5 * i) @ vec(0, 0.205 * up, 0.292 * flat)
        s.ellipsoid(at, (0.027, 0.027, 0.027), "main", "fruit", group=f"berry{i}")
        s.ellipsoid(
            at + vec(-0.008, 0.012, 0.018), (0.008,) * 3, "eye_white", "fruit", group=f"berry{i}"
        )
    return {"main": "#d8304a", "leaf": "#4a9446"}


def fern(s: Scene, r: random.Random) -> Colours:
    for ring, (count, long, rise) in enumerate(((9, 0.36, 0.20), (6, 0.26, 0.34))):
        for i, (a, at) in enumerate(spin(count, 1.0, 20 * ring)):
            f = rot_y(a)
            for k, t in enumerate(np.linspace(0.08, 1, 11)):
                mid = at * long * t + vec(0, 0.03 + rise * float(np.sin(2.5 * t)), 0)
                s.ellipsoid(mid, (0.010, 0.010, 0.022), "stem", "leaves", f, f"rib{ring}{i}")
                w = 0.078 * (1 - t) ** 0.7 + 0.008
                for sign in (-1, 1):
                    s.tube(
                        mid,
                        mid + f @ vec(sign * w, -0.012, 0.020),
                        0.015,
                        0.006,
                        "main" if k % 2 else "light",
                        "leaves",
                        f"frond{ring}{i}{sign}",
                    )
    return {"main": "#3f9048", "light": "#5fb05a", "stem": "#2f6f3a"}


def hedge(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.150, 0), (0.380, 0.140, 0.100), "main", "leaves", group="block")
    for i in range(46):
        side = i % 3
        x = -0.36 + 0.72 * ((i * 0.381966) % 1)
        y = 0.04 + 0.24 * ((i * 0.27) % 1)
        at = vec(x, 0.285, -0.08 + 0.16 * ((i * 0.27) % 1)) if side == 0 else vec(x, y, 0.100)
        s.ellipsoid(at, (0.044, 0.034, 0.032), "main" if i % 2 else "light", "leaves", group=f"tuft{i}")
    for x in (-0.380, 0.380):
        for y in (0.07, 0.15, 0.23):
            for z in (-0.05, 0.05):
                s.ellipsoid(vec(x, y, z), (0.026, 0.040, 0.044), "main", "leaves", group=f"end{x}{y}{z}")
    return {"main": "#3f8a46", "light": "#55a552"}


def vine_plant(s: Scene, r: random.Random) -> Colours:
    for x in (-0.150, 0.0, 0.150):  # a trellis with a climbing plant
        s.box(vec(x, 0.360, 0), (0.014, 0.360, 0.012), "wood", "trellis", group=f"post{x}")
    for y in (0.120, 0.300, 0.480, 0.660):
        s.box(vec(0, y, 0.004), (0.185, 0.012, 0.012), "wood", "trellis", group=f"bar{y}")
    for sign in (-1, 1):
        for i, t in enumerate(np.linspace(0, 1, 26)):
            at = vec(sign * 0.130 * float(np.cos(7.5 * t)), 0.02 + 0.70 * t, 0.030)
            s.ellipsoid(at, (0.014, 0.022, 0.014), "stem", "plant", group=f"stem{sign}")
            if i % 2 == 0:
                f = rot_z(sign * (70 if i % 4 else -60))
                s.ellipsoid(
                    at + f @ vec(0, 0.046, 0.016),
                    (0.034, 0.046, 0.014),
                    "main",
                    "plant",
                    f,
                    f"leaf{sign}{i}",
                )
            if i % 7 == 3:
                for k in range(5):
                    s.ellipsoid(
                        at + rot_z(72 * k) @ vec(0, 0.020, 0.034),
                        (0.016, 0.016, 0.010),
                        "flower",
                        "plant",
                        group=f"flower{sign}{i}",
                    )
                s.ellipsoid(at + vec(0, 0, 0.044), (0.010,) * 3, "gold", "plant", group=f"eye{sign}{i}")
    return {"main": "#4f9f4a", "stem": "#3a7038", "flower": "#b06ad8"}


# --- crops ------------------------------------------------------------------------------------------
def _soil(s: Scene, wide: float, deep: float, rows: tuple[float, ...]) -> None:
    s.box(vec(0, 0.014, 0), (wide, 0.014, deep), "earth", "ground", group="soil")
    for z in rows:
        s.tube(
            vec(-wide * 0.94, 0.026, z),
            vec(wide * 0.94, 0.026, z),
            0.030,
            0.030,
            "ridge",
            "ground",
            f"row{z}",
        )


def cornfield(s: Scene, r: random.Random) -> Colours:
    rows = (-0.20, 0.0, 0.20)
    _soil(s, 0.38, 0.29, rows)
    for z in rows:
        for i in range(6):
            foot = vec(-0.31 + 0.124 * i + 0.02 * (z == 0), 0.03, z)
            high = 0.40 + 0.05 * r.random()
            s.tube(foot, foot + vec(0, high, 0), 0.013, 0.009, "stem", "plants", f"stem{z}{i}")
            for k, sign in enumerate((-1, 1, -1, 1)):
                at = foot + vec(0, 0.09 + 0.075 * k, 0)
                bend = at + rot_y(20 * i) @ vec(sign * 0.060, 0.050, 0.020)
                s.tube(at, bend, 0.013, 0.013, "main", "plants", f"leaf{z}{i}{k}")
                s.tube(
                    bend,
                    bend + vec(sign * 0.035, -0.045, 0.010),
                    0.013,
                    0.004,
                    "main",
                    "plants",
                    f"leaf{z}{i}{k}",
                )
            ear = foot + vec(0.024, 0.215, 0.022)
            s.tube(ear, ear + vec(0.014, 0.085, 0.008), 0.023, 0.014, "gold", "plants", f"ear{z}{i}")
            s.tube(
                ear - vec(0, 0.020, 0),
                ear + vec(0.004, 0.030, 0.004),
                0.026,
                0.020,
                "stem",
                "plants",
                f"husk{z}{i}",
            )
            s.tube(
                foot + vec(0, high, 0),
                foot + vec(0, high + 0.070, 0),
                0.010,
                0.014,
                "tassel",
                "plants",
                f"tassel{z}{i}",
            )
    return {
        "main": "#5fae48",
        "stem": "#7fbf56",
        "earth": "#7a5236",
        "ridge": "#8f6242",
        "tassel": "#dcbc70",
        "gold": "#f4c83a",
    }


def vegetable_patch(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.030, 0), (0.36, 0.028, 0.27), "earth", "ground", group="soil")
    for sign in (-1, 1):  # a frame of planks
        s.box(vec(0, 0.045, sign * 0.285), (0.385, 0.045, 0.014), "wood", "frame", group=f"front{sign}")
        s.box(vec(sign * 0.372, 0.045, 0), (0.014, 0.045, 0.285), "wood", "frame", group=f"side{sign}")
    for i in range(5):
        x = -0.28 + 0.14 * i
        cabbage = vec(x, 0.085, -0.170)
        for k, (_, at) in enumerate(spin(6, 0.040)):
            s.ellipsoid(cabbage + at, (0.040, 0.034, 0.040), "leaf", "plants", group=f"cab{i}{k}")
        s.ellipsoid(
            cabbage + vec(0, 0.024, 0), (0.040, 0.036, 0.040), "light", "plants", group=f"cab{i}"
        )
        carrot = vec(x, 0.062, 0.0)
        s.ellipsoid(carrot, (0.030, 0.026, 0.030), "carrot", "plants", group=f"car{i}")
        for k, (_, at) in enumerate(spin(5, 0.040, 20)):
            s.tube(carrot, carrot + at + vec(0, 0.095, 0), 0.010, 0.006, "leaf", "plants", f"top{i}{k}")
        s.tube(vec(x, 0.05, 0.170), vec(x, 0.235, 0.170), 0.008, 0.008, "bone", "plants", f"stake{i}")
        for k in range(4):
            a = 137.5 * k
            at = vec(x, 0.090 + 0.038 * k, 0.170) + rot_y(a) @ vec(0, 0, 0.030)
            s.ellipsoid(at, (0.034, 0.026, 0.028), "leaf", "plants", group=f"tom{i}{k}")
        for dx, y in ((-0.026, 0.115), (0.024, 0.165)):
            s.ellipsoid(
                vec(x + dx, y, 0.205), (0.020, 0.020, 0.018), "tomato", "plants", group=f"fruit{i}{y}"
            )
    return {
        "earth": "#6a4630",
        "leaf": "#4f9f44",
        "light": "#a4d87a",
        "carrot": "#f0822e",
        "tomato": "#e03a30",
        "main": "#4f9f44",
    }


def rice_paddy(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.020, 0), (0.40, 0.020, 0.31), "earth", "ground", group="bank")
    s.box(vec(0, 0.038, 0), (0.365, 0.006, 0.275), "water", "water")
    s.box(vec(0, 0.040, 0), (0.014, 0.014, 0.290), "earth", "ground", group="dike")
    for i, x in enumerate(np.linspace(-0.31, 0.31, 8)):
        for j, z in enumerate(np.linspace(-0.21, 0.21, 5)):
            foot = vec(x, 0.044, z)
            s.ellipsoid(foot, (0.022, 0.003, 0.014), "eye_white", "water", group=f"ring{i}{j}")
            for k in (-28, -9, 10, 30):
                f = rot_y(40 * (i + j)) @ rot_z(k)
                s.tube(
                    foot,
                    foot + f @ vec(0, 0.105, 0),
                    0.010,
                    0.004,
                    "main" if k < 0 else "light",
                    "plants",
                    f"blade{i}{j}{k}",
                )
    return {"main": "#5fae44", "light": "#8fd05a", "earth": "#86603e", "water": "#6fb6dc"}


def vineyard(s: Scene, r: random.Random) -> Colours:
    rows = (-0.18, 0.12)
    _soil(s, 0.38, 0.29, rows)
    for z in rows:
        for x in (-0.33, 0.0, 0.33):
            s.tube(vec(x, 0.02, z), vec(x, 0.300, z), 0.014, 0.012, "wood", "posts", f"post{x}{z}")
        for y in (0.16, 0.27):
            s.tube(vec(-0.35, y, z), vec(0.35, y, z), 0.005, 0.005, "metal", "posts", f"wire{y}{z}")
        for i in range(12):
            at = vec(-0.32 + 0.058 * i, 0.265 + 0.018 * (i % 3), z + 0.014 * (-1) ** i)
            s.ellipsoid(
                at, (0.050, 0.042, 0.044), "leaf" if i % 2 else "light", "plants", group=f"leaf{i}{z}"
            )
        for i in range(6):  # bunches of grapes
            c = vec(-0.28 + 0.112 * i, 0.195, z + 0.040)
            for k, (dx, dy) in enumerate(
                (
                    (-0.018, 0.0),
                    (0.0, 0.004),
                    (0.018, 0.0),
                    (-0.009, -0.024),
                    (0.009, -0.024),
                    (0.0, -0.046),
                )
            ):
                s.ellipsoid(
                    c + vec(dx, dy, 0.006 * (k % 2)),
                    (0.014,) * 3,
                    "main",
                    "plants",
                    group=f"grape{i}{z}{k}",
                )
    return {
        "main": "#7a3f9a",
        "leaf": "#4f9444",
        "light": "#6fb050",
        "earth": "#7a5236",
        "ridge": "#8f6242",
    }


# --- water, rock and ice ----------------------------------------------------------------------------
def waterfall(s: Scene, r: random.Random) -> Colours:
    for i, (x, y, z, w) in enumerate(
        (
            (-0.26, 0.16, -0.10, 0.17),
            (0.26, 0.17, -0.10, 0.17),
            (-0.24, 0.42, -0.12, 0.15),
            (0.25, 0.43, -0.12, 0.15),
            (0.0, 0.26, -0.20, 0.22),
            (0.0, 0.46, -0.20, 0.20),
        )
    ):
        _boulder(s, vec(x, y, z), w, "main", 25 * i, f"cliff{i}")
    for x in (-0.25, 0.25):  # grass on top
        s.ellipsoid(vec(x, 0.565, -0.12), (0.155, 0.034, 0.140), "leaf", "rock", group=f"grass{x}")
    for i, x in enumerate(np.linspace(-0.100, 0.100, 7)):  # the water, in falling strands
        mat = "eye_white" if i % 3 == 1 else "water"
        s.tube(vec(x, 0.590, -0.150), vec(x, 0.565, 0.020), 0.024, 0.024, mat, "fall", f"strand{i}")
        s.tube(
            vec(x, 0.565, 0.020), vec(x * 1.15, 0.050, 0.080), 0.024, 0.026, mat, "fall", f"strand{i}"
        )
    s.ellipsoid(vec(0, 0.018, 0.180), (0.350, 0.022, 0.200), "water", "water")
    for i in range(9):  # foam where it lands
        s.ellipsoid(
            vec(-0.150 + 0.0375 * i, 0.046, 0.110 + 0.016 * (i % 3)),
            (0.038, 0.030, 0.032),
            "eye_white",
            "water",
            group=f"foam{i}",
        )
    for x, z, w in ((-0.30, 0.26, 0.055), (0.31, 0.24, 0.065), (0.20, 0.36, 0.040)):
        _boulder(s, vec(x, w * 0.6, z), w, "main", 300 * x, f"stone{x}")
    return {"main": "#7d8291", "water": "#4fa8e0", "leaf": "#5aa04a"}


def cave(s: Scene, r: random.Random) -> Colours:
    for i, (x, y, z, w) in enumerate(
        (
            (-0.27, 0.14, 0.0, 0.17),
            (0.27, 0.14, 0.0, 0.17),
            (-0.19, 0.34, -0.03, 0.16),
            (0.20, 0.35, -0.03, 0.16),
            (0.0, 0.45, -0.05, 0.18),
            (0.0, 0.22, -0.22, 0.26),
        )
    ):
        _boulder(s, vec(x, y, z), w, "main", 31 * i, f"rock{i}")
    s.box(vec(0, 0.130, 0.105), (0.118, 0.130, 0.040), "outline", "mouth", group="dark")
    s.ellipsoid(vec(0, 0.255, 0.105), (0.118, 0.090, 0.040), "outline", "mouth", group="dark")
    for x, long in ((-0.075, 0.075), (-0.025, 0.050), (0.030, 0.085), (0.080, 0.055)):  # stalactites
        s.tube(
            vec(x, 0.330, 0.150), vec(x, 0.325 - long, 0.150), 0.022, 0.005, "main", "mouth", f"spike{x}"
        )
    for x in (-0.036, 0.036):  # somebody looks out
        s.ellipsoid(vec(x, 0.150, 0.150), (0.017, 0.013, 0.008), "gold", "mouth", group=f"eye{x}")
    for x, y, z, w in ((-0.20, 0.490, 0.02, 0.10), (0.16, 0.560, 0.0, 0.12), (0.28, 0.275, 0.10, 0.07)):
        s.ellipsoid(vec(x, y, z), (w, 0.032, w * 0.8), "leaf", "rock", group=f"moss{x}")
    return {"main": "#7f7a8a", "leaf": "#5f9a4a"}


def iceberg(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.012, 0), (0.440, 0.014, 0.360), "water", "water")
    for i, (_, at) in enumerate(spin(14, 1.0)):
        s.ellipsoid(
            vec(at[0] * 0.33, 0.030, at[2] * 0.26),
            (0.050, 0.008, 0.034),
            "eye_white",
            "water",
            group=f"foam{i}",
        )
    for i, (x, z, high, w) in enumerate(
        (
            (0.02, -0.04, 0.60, 0.17),
            (-0.18, 0.02, 0.36, 0.14),
            (0.20, 0.03, 0.28, 0.13),
            (-0.02, 0.13, 0.20, 0.14),
        )
    ):
        f = rot_y(35 * i) @ rot_z((-1) ** i * 6)
        for t in np.linspace(0, 1, 9):
            k = w * (1 - 0.80 * t)
            s.box(
                vec(x, 0.02, z) + f @ vec(0, high * t, 0),
                (k, high / 14, k * 0.85),
                "main",
                "ice",
                f,
                f"peak{i}",
            )
        s.ellipsoid(
            vec(x, 0.02, z) + f @ vec(0, high, 0),
            (w * 0.30, 0.040, w * 0.28),
            "eye_white",
            "ice",
            f,
            f"snow{i}",
        )
    return {"main": "#a9dcf4", "water": "#3f86c8"}


def oasis(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.008, 0), (0.430, 0.020, 0.350), "main", "ground")
    s.ellipsoid(vec(0.03, 0.026, 0.07), (0.250, 0.012, 0.180), "leaf", "ground", group="grass")
    s.ellipsoid(vec(0.03, 0.036, 0.07), (0.210, 0.012, 0.145), "water", "water")
    for x, z in ((-0.04, 0.05), (0.10, 0.12)):
        s.ellipsoid(vec(x, 0.050, z), (0.046, 0.004, 0.009), "eye_white", "water", group=f"glint{x}")
    for i, (x, z, high, lean) in enumerate(((-0.20, -0.10, 0.52, -0.08), (0.14, -0.17, 0.42, 0.10))):
        top = vec(x + lean, high, z)
        for t in np.linspace(0, 1, 12):
            at = vec(x + lean * t * t, 0.02 + (high - 0.02) * t, z)
            s.ellipsoid(
                at,
                (0.032 - 0.010 * t, 0.026, 0.032 - 0.010 * t),
                "wood",
                "trunk",
                group=f"ring{i}{int(t * 11) % 2}",
            )
        for k in range(8):
            f = rot_y(45 * k + 12)
            for t in np.linspace(0.05, 1, 9):
                w = 0.034 * float(np.sin(np.pi * min(0.2 + 0.72 * t, 1)))
                s.ellipsoid(
                    top + f @ vec(0, 0.075 * float(np.sin(2.6 * t)) - 0.11 * t * t, 0.200 * t),
                    (w, 0.012, 0.020),
                    "leaf",
                    "leaves",
                    f,
                    f"frond{i}{k}",
                )
        for k in range(3):
            s.ellipsoid(
                top + rot_y(120 * k) @ vec(0, -0.030, 0.030),
                (0.020,) * 3,
                "nut",
                "leaves",
                group=f"nut{i}{k}",
            )
    for x, z in ((-0.20, 0.16), (0.27, 0.0), (0.22, 0.20)):
        for k in (-20, 0, 20):
            s.tube(
                vec(x, 0.02, z),
                vec(x, 0.02, z) + rot_z(k) @ vec(0, 0.075, 0),
                0.010,
                0.004,
                "leaf",
                "reeds",
                f"reed{x}{k}",
            )
    return {"main": "#ecca84", "leaf": "#58a848", "water": "#46b4e0", "nut": "#6a4028"}


def pond(s: Scene, r: random.Random) -> Colours:
    _pool(s, 0.40, 0.30, "leaf")
    for i, (_, at) in enumerate(spin(15, 1.0)):
        if i in (0, 1):
            continue
        w = 0.040 + 0.014 * (i % 3)
        _boulder(s, vec(at[0] * 0.375, 0.028, at[2] * 0.280), w * 0.8, "stone", 47 * i, f"stone{i}")
    for x, z, w in ((-0.15, 0.04, 0.062), (0.12, -0.08, 0.052), (0.17, 0.09, 0.042)):
        s.ellipsoid(vec(x, 0.050, z), (w, 0.006, w * 0.85), "pad", "water", group=f"pad{x}")
    for k in range(6):
        s.ellipsoid(
            vec(-0.15, 0.066, 0.04) + rot_y(60 * k) @ vec(0, 0.006, 0.020),
            (0.014, 0.014, 0.018),
            "flower",
            "water",
            group=f"petal{k % 2}",
        )
    for i, (x, high) in enumerate(
        ((-0.30, 0.26), (-0.26, 0.32), (-0.22, 0.24), (0.31, 0.27), (0.27, 0.22))
    ):
        foot = vec(x, 0.02, -0.170)
        s.tube(foot, foot + vec(0, high, 0), 0.008, 0.006, "pad", "reeds", f"reed{i}")
        s.tube(
            foot + vec(0, high - 0.03, 0),
            foot + vec(0, high + 0.040, 0),
            0.017,
            0.015,
            "wood",
            "reeds",
            f"head{i}",
        )
    return {
        "main": "#4aa0d8",
        "water": "#4aa0d8",
        "leaf": "#6aa84e",
        "pad": "#3f8a44",
        "flower": "#f4a8c4",
    }


def swamp(s: Scene, r: random.Random) -> Colours:
    _pool(s, 0.42, 0.33, "earth")
    s.tube(vec(-0.200, 0, -0.100), vec(-0.240, 0.420, -0.100), 0.044, 0.022, "wood", "tree", "trunk")
    for (x, y), (u, v) in (
        ((-0.225, 0.28), (-0.110, 0.420)),
        ((-0.235, 0.36), (-0.340, 0.500)),
        ((-0.240, 0.40), (-0.190, 0.560)),
        ((-0.150, 0.37), (-0.070, 0.370)),
    ):
        s.tube(vec(x, y, -0.100), vec(u, v, -0.100), 0.018, 0.006, "wood", "tree", "twigs")
    for x, y, long in ((-0.110, 0.41, 0.13), (-0.320, 0.46, 0.15), (-0.080, 0.37, 0.09)):  # moss
        s.tube(vec(x, y, -0.090), vec(x, y - long, -0.090), 0.018, 0.005, "main", "tree", f"moss{x}")
    s.tube(vec(0.060, 0.050, 0.130), vec(0.290, 0.066, 0.020), 0.036, 0.030, "wood", "log", "log")
    for x, z, w in (
        (0.02, -0.06, 0.036),
        (0.10, -0.13, 0.026),
        (-0.08, 0.14, 0.030),
        (0.16, -0.05, 0.018),
    ):
        s.ellipsoid(vec(x, 0.050, z), (w, w * 0.8, w), "bubble", "water", group=f"bubble{x}")
    for sign in (-1, 1):  # two eyes above the water
        s.ellipsoid(
            vec(-0.020 + sign * 0.026, 0.060, 0.060),
            (0.018, 0.020, 0.018),
            "main",
            "beast",
            group=f"lid{sign}",
        )
        s.ellipsoid(
            vec(-0.020 + sign * 0.026, 0.066, 0.074),
            (0.010, 0.012, 0.008),
            "gold",
            "beast",
            group=f"eye{sign}",
        )
    for i, x in enumerate((0.26, 0.31, 0.35)):
        s.tube(
            vec(x, 0.02, -0.12),
            vec(x + 0.01, 0.24 + 0.05 * (i % 2), -0.12),
            0.009,
            0.005,
            "main",
            "reeds",
            f"reed{i}",
        )
    return {
        "main": "#6f9a48",
        "water": "#5f8a4a",
        "earth": "#5a4a34",
        "bubble": "#a4c86a",
        "wood": "#5a463c",
    }


def geyser(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 8):
        w = 0.330 - 0.200 * t
        s.ellipsoid(
            vec(0, 0.010 + 0.120 * t, 0),
            (w, 0.026, w * 0.88),
            "main" if int(t * 7) % 2 else "ridge",
            "ground",
            group=f"ring{int(t * 7)}",
        )
    s.ellipsoid(vec(0, 0.150, 0), (0.092, 0.012, 0.084), "water", "water", group="pool")
    for i, x in enumerate((-0.030, 0.0, 0.030)):
        s.tube(
            vec(x, 0.14, 0),
            vec(x * 1.5, 0.600 + 0.05 * (i == 1), 0),
            0.036,
            0.046,
            "eye_white" if i == 1 else "water",
            "jet",
            f"jet{i}",
        )
    for i, (_, at) in enumerate(spin(9, 1.0)):  # it opens at the top and falls
        top = vec(0, 0.640, 0) + at * 0.060
        s.tube(
            top,
            vec(0, 0.560, 0) + at * 0.190,
            0.044,
            0.018,
            "eye_white" if i % 2 else "water",
            "jet",
            f"fall{i}",
        )
        s.ellipsoid(
            vec(0, 0.450 - 0.04 * (i % 3), 0) + at * 0.225,
            (0.014, 0.020, 0.014),
            "water",
            "jet",
            group=f"drop{i}",
        )
    for x, y, puff in ((-0.12, 0.74, 0.080), (0.08, 0.78, 0.095), (0.0, 0.70, 0.085)):
        s.ellipsoid(vec(x, y, -0.02), (puff, puff * 0.75, puff), "steam", "steam", group=f"puff{x}")
    return {"main": "#b89a7a", "ridge": "#a08064", "water": "#6fc4ea", "steam": "#eef3f8"}


def dune(s: Scene, r: random.Random) -> Colours:
    for i, (x, z, w, high) in enumerate(
        ((-0.08, -0.06, 0.38, 0.22), (0.18, 0.09, 0.27, 0.14), (-0.24, 0.13, 0.20, 0.09))
    ):
        for t in np.linspace(0, 1, 9):
            k = float(np.sqrt(1 - t)) * w
            s.ellipsoid(
                vec(x + 0.10 * high * t * 4, high * t, z),
                (k, 0.030, k * 0.55),
                "main",
                "sand",
                group=f"dune{i}",
            )
        for level in (0.25, 0.5, 0.75):  # ripples that the wind draws
            k = float(np.sqrt(1 - level)) * w
            for u in np.linspace(-0.8, 0.8, 13):
                at = vec(
                    x + 0.40 * high * level + k * u,
                    high * level + 0.016,
                    z + k * 0.56 * float(np.sqrt(1 - u * u)),
                )
                s.ellipsoid(at, (0.026, 0.007, 0.010), "ridge", "sand", group=f"ripple{i}{level}")
    return {"main": "#ecc67c", "ridge": "#c8985a"}


def standing_stones(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.008, 0), (0.430, 0.014, 0.350), "leaf", "ground")
    ring = [(a, vec(at[0] * 0.34, 0, at[2] * 0.265)) for a, at in spin(9, 1.0)]
    for i, (a, at) in enumerate(ring):
        high = 0.150 if i not in (1, 6) else 0.080  # some have fallen or broken
        f = rot_y(a)
        s.box(at + vec(0, high, 0), (0.046, high, 0.032), "main", "stones", f, f"stone{i}")
        after = ring[(i + 1) % 9][1]
        if i in (2, 4, 7):
            mid = (at + after) / 2
            way = after - at
            turn = rot_y(float(np.degrees(np.arctan2(-way[2], way[0]))))
            s.box(
                mid + vec(0, 0.325, 0),
                (float(np.linalg.norm(way)) / 2 + 0.046, 0.028, 0.038),
                "main",
                "stones",
                turn,
                f"lintel{i}",
            )
    s.box(vec(0, 0.040, 0.02), (0.085, 0.030, 0.050), "main", "stones", rot_y(12), "altar")
    return {"main": "#8f93a0", "leaf": "#6a9f50"}


def ruins(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.018, 0), (0.390, 0.018, 0.300), "main", "ground", group="floor")
    for x in (-0.26, 0.0, 0.26):
        for z in (-0.15, 0.15):
            s.box(vec(x, 0.038, z), (0.124, 0.004, 0.142), "ridge", "ground", group=f"tile{x}{z}")
    for i, (x, z, high) in enumerate(
        (
            (-0.30, -0.22, 0.50),
            (-0.10, -0.22, 0.50),
            (0.12, -0.22, 0.30),
            (0.31, -0.22, 0.40),
            (0.31, 0.04, 0.17),
            (-0.30, 0.20, 0.12),
        )
    ):
        s.box(vec(x, 0.055, z), (0.056, 0.020, 0.056), "main", "columns", group=f"foot{i}")
        s.tube(vec(x, 0.07, z), vec(x, high, z), 0.040, 0.036, "main", "columns", f"column{i}")
        for a in (-50, -17, 17, 50):
            at = rot_y(a) @ vec(0, 0, 0.038)
            s.tube(
                vec(x, 0.08, z) + at,
                vec(x, high - 0.01, z) + at,
                0.005,
                0.005,
                "ridge",
                "columns",
                f"flute{i}{a}",
            )
        if high == 0.50:
            s.box(vec(x, high + 0.014, z), (0.056, 0.020, 0.056), "main", "columns", group=f"head{i}")
    s.box(vec(-0.20, 0.555, -0.22), (0.170, 0.026, 0.050), "main", "columns", group="beam")
    f = rot_y(24)  # a column that has fallen in pieces
    for k in range(3):
        at = vec(0.02, 0.078, 0.10) + f @ vec(-0.13 + 0.125 * k, 0, 0.02 * k)
        s.tube(at, at + f @ vec(0.090, 0, 0), 0.040, 0.040, "main", "rubble", f"drum{k}")
    for x, y, z, w in (
        (-0.31, 0.30, -0.18, 0.040),
        (-0.27, 0.42, -0.18, 0.034),
        (0.30, 0.20, -0.18, 0.044),
        (0.13, 0.10, -0.17, 0.040),
        (-0.18, 0.050, 0.17, 0.060),
    ):
        s.ellipsoid(vec(x, y, z), (w, w * 0.9, 0.020), "leaf", "ivy", group=f"ivy{x}{y}")
    return {"main": "#c4bca8", "ridge": "#a49c8c", "leaf": "#5f9a4a"}


def stone_arch(s: Scene, r: random.Random) -> Colours:
    count = 17
    for i in range(count):  # a natural arch
        t = i / (count - 1)
        a = np.pi * t
        at = vec(-0.270 * float(np.cos(a)), 0.05 + 0.400 * float(np.sin(a)) ** 0.8, 0)
        w = 0.105 - 0.040 * float(np.sin(a))
        s.box(
            at,
            (w, w * 0.9, w * 1.1),
            "main" if i % 3 else "ridge",
            "rock",
            rot_z(90 - 180 * t) @ rot_y(17 * i),
            f"rock{i}",
        )
    for x, z, w in ((-0.38, 0.12, 0.060), (0.36, 0.14, 0.070), (0.20, 0.17, 0.040)):
        _boulder(s, vec(x, w * 0.6, z), w, "main", 200 * x, f"stone{x}")
    for x, y in ((-0.06, 0.510), (0.10, 0.500)):
        s.ellipsoid(vec(x, y, 0.0), (0.085, 0.026, 0.070), "leaf", "rock", group=f"grass{x}")
    return {"main": "#b8835c", "ridge": "#a06c48", "leaf": "#6aa04c"}


# --- by the water -----------------------------------------------------------------------------------
def dock(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.008, 0), (0.380, 0.008, 0.380), "water", "water")
    for x, z in ((-0.26, 0.20), (0.27, -0.06), (-0.28, -0.20), (0.24, 0.26)):
        s.ellipsoid(vec(x, 0.018, z), (0.062, 0.004, 0.011), "eye_white", "water", group=f"wave{x}{z}")
    for i in range(13):  # the planks
        s.box(
            vec(0.004 * (-1) ** i, 0.150, -0.345 + 0.056 * i),
            (0.130, 0.012, 0.025),
            "main",
            "deck",
            group=f"plank{i}",
        )
    for z in (-0.32, -0.02, 0.30):
        for sign in (-1, 1):
            s.tube(
                vec(sign * 0.128, 0, z),
                vec(sign * 0.128, 0.225, z),
                0.024,
                0.022,
                "wood",
                "posts",
                f"post{z}{sign}",
            )
            s.ellipsoid(
                vec(sign * 0.128, 0.170, z),
                (0.030, 0.014, 0.030),
                "rope",
                "posts",
                group=f"rope{z}{sign}",
            )
    for z in (0.16, -0.14):
        for t in np.linspace(0, 1, 13):  # the rope sags between the posts
            at = vec(-0.128, 0.215 - 0.055 * float(np.sin(np.pi * t)), z + 0.14 - 0.30 * t)
            s.ellipsoid(at, (0.009, 0.009, 0.015), "rope", "posts", group=f"line{z}")
    s.box(vec(0.060, 0.200, -0.170), (0.044, 0.038, 0.044), "wood", "deck", rot_y(15), "crate")
    return {"main": "#b98a56", "water": "#3f90cc", "rope": "#e0cb98"}


def fishing_net(s: Scene, r: random.Random) -> Colours:
    for x in (-0.30, 0.30):
        s.tube(vec(x, 0, 0), vec(x, 0.540, 0), 0.020, 0.018, "wood", "posts", f"post{x}")
    s.tube(vec(-0.33, 0.520, 0), vec(0.33, 0.520, 0), 0.014, 0.014, "wood", "posts", "bar")
    for sign in (-1, 1):  # the net hangs to dry
        for i in range(-6, 13):
            for t in np.linspace(0, 1, 26):
                x, y = -0.28 + 0.048 * i + 0.42 * t * 0.75, 0.42 * t
                if -0.28 <= x <= 0.28:
                    z = 0.035 * float(np.sin(9 * x)) + 0.02
                    s.ellipsoid(
                        vec(sign * x, 0.510 - y + 0.02 * float(np.cos(11 * x)), z),
                        (0.008,) * 3,
                        "main",
                        "net",
                        group="net",
                    )
    for x in np.linspace(-0.27, 0.27, 7):
        s.ellipsoid(vec(x, 0.105, 0.025), (0.026, 0.026, 0.026), "float", "net", group=f"float{x:.2f}")
    fish = vec(0.13, 0.300, 0.050)
    s.ellipsoid(fish, (0.062, 0.034, 0.020), "fish", "net", rot_z(20), "fish")
    s.tube(
        fish + vec(-0.05, -0.02, 0), fish + vec(-0.095, -0.036, 0), 0.010, 0.030, "fish", "net", "fish"
    )
    s.ellipsoid(fish + vec(0.038, 0.020, 0.018), (0.008,) * 3, "outline", "net", group="eye")
    return {"main": "#d8cfae", "float": "#e0582e", "fish": "#7fb0d8"}


def sailboat(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 25):
        w = 0.125 * (1 - abs(t) ** 2.6) + 0.012
        x, up = 0.360 * t, 0.060 * abs(t) ** 2.4
        s.ellipsoid(vec(x, 0.085 + up, 0), (0.028, 0.070, w), "main", "hull", shade=(0.1, 1, 1))
        s.ellipsoid(
            vec(x, 0.140 + up, 0),
            (0.028, 0.018, w * 1.05),
            "eye_white",
            "hull",
            group="stripe",
            shade=(0.1, 1, 1),
        )
        s.ellipsoid(vec(x, 0.158 + up, 0), (0.028, 0.008, w * 0.86), "wood", "hull", group="deck")
    s.box(vec(-0.12, 0.190, 0), (0.085, 0.034, 0.058), "wood", "hull", group="cabin")
    s.tube(vec(0.030, 0.15, 0), vec(0.030, 0.920, 0), 0.014, 0.010, "wood", "mast")
    s.tube(vec(0.030, 0.255, 0), vec(-0.290, 0.265, 0), 0.010, 0.008, "wood", "mast", "boom")
    for t in np.linspace(0, 1, 30):  # a large sail and a small one before the mast, both full of wind
        big, small = 0.300 * (1 - t) + 0.004, 0.225 * (1 - t) + 0.004
        s.box(
            vec(0.014 - big / 2, 0.285 + 0.600 * t, 0.030 * float(np.sin(np.pi * t))),
            (big / 2, 0.012, 0.008),
            "sail2" if 0.30 < t < 0.42 else "eye_white",
            "sail",
            group="main" if not 0.30 < t < 0.42 else "band",
        )
        s.box(
            vec(0.050 + small / 2, 0.255 + 0.520 * t, 0.020 * float(np.sin(np.pi * t))),
            (small / 2, 0.011, 0.008),
            "sail2",
            "sail",
            group="jib",
        )
    s.box(vec(-0.020, 0.915, 0), (0.036, 0.018, 0.004), "sail2", "mast", group="flag")
    s.transform(rot_y(-90), vec(0, 0, 0))  # its bow to the front
    return {"main": "#3a5f9a", "sail2": "#e0483a", "wood": "#a8713e"}


def stone_bridge(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 27):
        top = 0.200 + 0.120 * (1 - t * t)
        x = 0.420 * t
        inside = 0.270**2 - x * x
        low = float(np.sqrt(inside)) * 0.80 if inside > 0 else 0.0
        half = (top - low) / 2
        s.box(vec(x, low + half, 0), (0.018, half, 0.150), "main", "body", group=f"b{int((t + 1) * 6)}")
        s.box(vec(x, top + 0.004, 0), (0.018, 0.008, 0.118), "path", "body", group="path")
        for sign in (-1, 1):
            s.box(
                vec(x, top + 0.046, sign * 0.136),
                (0.018, 0.046, 0.016),
                "main",
                "rail",
                group=f"wall{sign}{int((t + 1) * 6)}",
            )
    for a in np.linspace(-78, 78, 11):  # the stones of the arch
        f = rot_z(-float(a))
        s.box(
            vec(0, 0, 0.152) + f @ vec(0, 0.232 + 0.02 * abs(float(a)) / 78, 0),
            (0.026, 0.032, 0.008),
            "ridge",
            "body",
            f,
            f"key{a}",
        )
    for sign in (-1, 1):
        for end in (-0.405, 0.405):
            s.box(
                vec(end, 0.170, sign * 0.136),
                (0.034, 0.170, 0.030),
                "ridge",
                "rail",
                group=f"pier{sign}{end}",
            )
    return {"main": "#8d8f9c", "ridge": "#747888", "path": "#b8b4a8"}


# --- barriers ---------------------------------------------------------------------------------------
def iron_gate(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.box(vec(sign * 0.330, 0.250, 0), (0.062, 0.250, 0.062), "stone", "piers", group=f"pier{sign}")
        s.box(vec(sign * 0.330, 0.512, 0), (0.078, 0.018, 0.078), "stone", "piers", group=f"cap{sign}")
        s.ellipsoid(
            vec(sign * 0.330, 0.570, 0), (0.046, 0.046, 0.046), "stone", "piers", group=f"ball{sign}"
        )
        for i in range(5):
            x = sign * (0.022 + 0.057 * i)
            high = 0.560 - 0.040 * i + 0.006 * i * i
            s.tube(vec(x, 0.035, 0), vec(x, high, 0), 0.010, 0.010, "main", "gate", f"bar{x:.2f}")
            s.tube(vec(x, high, 0), vec(x, high + 0.060, 0), 0.020, 0.004, "gold", "gate", f"tip{x:.2f}")
        for y in (0.060, 0.260, 0.400):
            s.box(vec(sign * 0.138, y, 0), (0.128, 0.011, 0.011), "main", "gate", group=f"rail{y}{sign}")
        for k in range(12):  # a ring of iron in the middle
            f = rot_z(30 * k)
            s.ellipsoid(
                vec(sign * 0.140, 0.330, 0.012) + f @ vec(0, 0.050, 0),
                (0.012,) * 3,
                "main",
                "gate",
                group=f"ring{sign}",
            )
    s.box(vec(0, 0.250, 0.016), (0.026, 0.034, 0.012), "gold", "gate", group="lock")
    return {"main": "#454860"}


def barbed_wire(s: Scene, r: random.Random) -> Colours:
    for x in (-0.36, 0.0, 0.36):  # crossed stakes, with a coil between them
        for sign in (-1, 1):
            s.tube(
                vec(x, 0, sign * 0.120),
                vec(x, 0.300, -sign * 0.070),
                0.018,
                0.015,
                "wood",
                "stakes",
                f"stake{x}{sign}",
            )
    for i, t in enumerate(np.linspace(0, 1, 190)):
        a = 2 * np.pi * 9 * t
        at = vec(-0.37 + 0.74 * t, 0.155 + 0.120 * float(np.cos(a)), 0.120 * float(np.sin(a)))
        s.ellipsoid(at, (0.011, 0.011, 0.011), "main", "wire", group=f"loop{int(t * 18) % 2}")
        if i % 9 == 0:
            out = vec(0.012, 0.032 * float(np.cos(a)), 0.032 * float(np.sin(a)))
            s.tube(at - out * 0.6, at + out, 0.007, 0.003, "main", "wire", f"barb{i}")
    return {"main": "#8f99ac"}


def sandbags(s: Scene, r: random.Random) -> Colours:
    for row, count in enumerate((6, 5, 6, 5)):
        for i in range(count):  # a low wall that curves
            t = (i + 0.5 * (row % 2) + 0.5) / 6 * 2 - 1
            f = rot_y(-34 * t)
            at = vec(0.350 * t, 0.040 + 0.066 * row, -0.120 * t * t + 0.05)
            s.ellipsoid(
                at,
                (0.072, 0.042, 0.052),
                "main" if (i + row) % 3 else "ridge",
                "bags",
                f,
                f"bag{row}{i}",
            )
            s.ellipsoid(
                at + f @ vec(0.066, 0.004, 0), (0.014, 0.022, 0.022), "ridge", "bags", f, f"tie{row}{i}"
            )
    return {"main": "#ccb07a", "ridge": "#b0925e"}


def trench(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.box(vec(0, 0.035, sign * 0.215), (0.400, 0.035, 0.115), "main", "ground", group=f"earth{sign}")
        for i in range(7):  # bags along its edge
            s.ellipsoid(
                vec(-0.340 + 0.113 * i, 0.096, sign * 0.135),
                (0.062, 0.034, 0.044),
                "bag",
                "bags",
                group=f"bag{sign}{i}",
            )
    s.box(vec(0, 0.006, 0), (0.400, 0.006, 0.110), "dark", "ground", group="pit")
    for i in range(10):  # duckboards at the bottom
        s.box(
            vec(-0.360 + 0.080 * i, 0.016, 0), (0.026, 0.006, 0.075), "wood", "ground", group=f"board{i}"
        )
    for x in (-0.10, 0.02):
        s.tube(vec(x, 0.01, -0.050), vec(x, 0.215, -0.110), 0.011, 0.011, "bone", "ladder", f"rail{x}")
    for t in (0.2, 0.5, 0.8):
        s.tube(
            vec(-0.10, 0.205 * t, -0.050 - 0.06 * t),
            vec(0.02, 0.205 * t, -0.050 - 0.06 * t),
            0.010,
            0.010,
            "bone",
            "ladder",
            f"rung{t}",
        )
    s.box(vec(0.250, 0.045, 0.0), (0.050, 0.038, 0.040), "crate", "ground", rot_y(20), "crate")
    return {"main": "#8a6644", "dark": "#4a3428", "bag": "#ccb07a", "crate": "#6a7a44"}


def trough(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.box(
            vec(0, 0.155, sign * 0.085),
            (0.290, 0.075, 0.014),
            "main",
            "body",
            rot_x(sign * 16),
            f"side{sign}",
        )
        s.box(vec(sign * 0.285, 0.155, 0), (0.014, 0.080, 0.094), "main", "body", group=f"end{sign}")
        for z in (-1, 1):
            s.tube(
                vec(sign * 0.220, 0.0, z * 0.110),
                vec(sign * 0.220, 0.120, z * 0.050),
                0.018,
                0.018,
                "wood",
                "legs",
                f"leg{sign}{z}",
            )
        s.box(
            vec(sign * 0.150, 0.155, 0.103),
            (0.012, 0.078, 0.008),
            "metal",
            "body",
            rot_x(16),
            f"band{sign}",
        )
    s.box(vec(0, 0.190, 0), (0.276, 0.014, 0.078), "water", "water")
    for x in (-0.13, 0.10):
        s.ellipsoid(vec(x, 0.206, 0.01), (0.060, 0.004, 0.012), "eye_white", "water", group=f"glint{x}")
    return {"main": "#a8753f", "water": "#5fb4e4"}


GROVE: list[tuple[str, str, float, Builder]] = [
    ("cherry_tree", r"cerejeiras?|\bsakuras?\b|cherry (?:tree|blossom)", 0, cherry_tree),
    ("ipe", r"\bipes?\b(?: amarelos?| rosas?| roxos?| brancos?)?|trumpet tree", 0, ipe),
    ("willow", r"salgueiros?|\bchorao\b|\bwillow", 0, willow),
    ("banana_tree", r"bananeiras?|pes? de banana|banana (?:tree|plant)", 10, banana_tree),
    (
        "snowy_pine",
        r"(?:pinheiros?|arvores?) (?:com|de|coberto de|coberta de|cobertos de) neve|"
        r"(?:pinheiros?|arvores?) nevad[ao]s?|snowy (?:pine|tree)",
        0,
        snowy_pine,
    ),
    (
        "berry_bush",
        r"(?:arbustos?|moitas?) (?:com|de) (?:frutas?|frutinhas?|bagas?|amoras?|morangos?)|"
        r"(?:berry|fruit) bush",
        0,
        berry_bush,
    ),
    ("fern", r"samambaias?|\bfern", 0, fern),
    ("hedge", r"cercas? vivas?|\bhedge\b", 24, hedge),
    ("vine_plant", r"trepadeiras?|\btrelica|climbing plant|trellis", 20, vine_plant),
    ("cornfield", r"milhar(?:al|ais)|plantacao de milho|corn ?field", 22, cornfield),
    ("vineyard", r"vinhedos?|\bvideiras?|\bparreiras?|vineyard|grape ?vine", 22, vineyard),
    ("rice_paddy", r"arroza(?:l|is)|plantacao de arroz|rice (?:paddy|field)", 22, rice_paddy),
    (
        "vegetable_patch",
        r"\bhortas?\b|canteiros? de (?:verduras?|legumes?)|vegetable (?:patch|garden)",
        22,
        vegetable_patch,
    ),
    ("waterfall", r"cachoeiras?|cascatas?|queda d.?agua|waterfall", 14, waterfall),
    ("cave", r"\bcavernas?\b|\bgrutas?\b|\bcaves?\b|\bcavern", 16, cave),
    ("iceberg", r"iceberg|\bgeleiras?|glacier", 10, iceberg),
    ("oasis", r"\boasis\b", 8, oasis),
    ("swamp", r"\bpantanos?\b|\bbrejos?\b|\bswamp|\bmarsh", 8, swamp),
    ("pond", r"\blagoas?\b|\blagos?\b|\bpond\b|\blake\b", 8, pond),
    ("geyser", r"\bgeiser(?:es)?|\bgeysers?", 0, geyser),
    ("dune", r"\bdunas?\b|\bdunes?\b", 14, dune),
    (
        "standing_stones",
        r"stonehenge|circulo de pedras|stone circle|standing stones",
        10,
        standing_stones,
    ),
    ("ruins", r"\bruinas?\b|\bruins?\b", 24, ruins),
    ("stone_arch", r"arcos? (?:de pedra|natura(?:l|is))|stone arch", 18, stone_arch),
    ("dock", r"\bcais\b|\bdocas?\b|\bpier\b|\bporto\b|trapiche|\bdocks?\b", 28, dock),
    ("fishing_net", r"redes? de pesca|fishing net", 20, fishing_net),
    ("sailboat", r"(?:barcos?|botes?) a? ?vela|veleiros?|sail ?boat", 110, sailboat),
    ("stone_bridge", r"pontes? (?:de|em) pedras?|stone bridge", 24, stone_bridge),
    ("iron_gate", r"port(?:ao|oes) (?:de )?(?:ferro|grades?|cemiterio|mansao)|iron gate", 18, iron_gate),
    ("barbed_wire", r"arames? farpados?|barbed wire|razor wire", 20, barbed_wire),
    ("sandbags", r"sac(?:os?|as?) de areia|sand ?bags?", 8, sandbags),
    ("trench", r"trincheiras?|\btrench", 24, trench),
    ("trough", r"\bcochos?\b|\bbebedouros?\b|\btrough", 26, trough),
]
