"""Objects for farms, dungeons, camps, towns, tracks, pitches and puzzle boards.

They add to the ones in ``props``; every builder draws on a scene and returns its own colours.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np

from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Colours = dict[str, str]
Builder = Callable[[Scene, random.Random], Colours]
ONE = np.eye(3)


def _ring(count: int, radius: float, start: float = 0.0) -> list[tuple[float, Vec]]:
    """Angle and place of ``count`` points around the vertical axis."""
    return [(a, rot_y(a) @ vec(0, 0, radius)) for a in (360 * i / count + start for i in range(count))]


def _drum(s: Scene, y0: float, y1: float, r0: float, r1: float, mat: str, group: str,
          layer: str = "body") -> None:
    """A round wall with straight sides and a flat top."""
    for t in np.linspace(0, 1, max(4, int((y1 - y0) / 0.022))):
        r = r0 + (r1 - r0) * t
        s.ellipsoid(vec(0, y0 + (y1 - y0) * t, 0), (r, 0.022, r), mat, layer, group=group,
                    shade=(1, 0.12 if t < 1 else 1, 1))


def _cone(s: Scene, y0: float, y1: float, r: float, mat: str, group: str, layer: str = "roof") -> None:
    for t in np.linspace(0, 1, max(8, int((y1 - y0) / 0.018))):
        s.ellipsoid(vec(0, y0 + (y1 - y0) * t, 0), (r * (1 - t) + 0.012, 0.022, r * (1 - t) + 0.012),
                    mat,
                    layer, group=f"{group}{int(t * 4)}", shade=(1, 0.35, 1))


def _gable(
    s: Scene, turn: Vec, half: tuple[float, float], y: float, slope: float, mat: str, wall: str,
    rows: int = 4, over: float = 0.05,
) -> float:
    """A roof with two slopes in rows of tiles, and the wall under its ends. Returns the ridge."""
    wide, deep = half
    rise = float((deep + over) * np.tan(np.radians(slope)))
    for t in np.linspace(0, 1, 12):
        s.box(turn @ vec(0, y + (rise - 0.05) * t, 0), (wide * 0.985, 0.022, (deep + 0.005) * (1 - t)),
              wall, "walls", turn, "walls")
    run = (deep + over) / np.cos(np.radians(slope))
    for sign in (-1, 1):
        for i in range(rows):
            u = (i + 0.5) / rows
            at = vec(0, y + rise * u + 0.012 * (rows - i) / rows, sign * (deep + over) * (1 - u))
            s.box(turn @ at, (wide + over, 0.018, run / rows * 0.56), mat, "roof",
                  turn @ rot_x(sign * (slope - 5)), f"roof{sign}{i}")
    s.box(turn @ vec(0, y + rise + 0.012, 0), (wide + over + 0.008, 0.024, 0.03), mat, "roof", turn,
          "ridge")
    return y + rise


def _window(s: Scene, turn: Vec, x: float, y: float, z: float, w: float = 0.05) -> None:
    s.box(turn @ vec(x, y, z), (w + 0.014, w + 0.014, 0.008), "wood", "window", turn, f"f{x}{y}")
    s.box(turn @ vec(x, y, z + 0.006), (w, w, 0.008), "glow", "window", turn, f"g{x}{y}")
    s.box(turn @ vec(x, y, z + 0.012), (0.008, w, 0.006), "wood", "window", turn, f"b{x}{y}")
    s.box(turn @ vec(x, y, z + 0.012), (w, 0.008, 0.006), "wood", "window", turn, f"b{x}{y}")


# --- nature -----------------------------------------------------------------------------------------
def tree(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0, 0), vec(0.01, 0.40, 0), 0.085, 0.06, "wood", "trunk")
    for turn in (20, 95, 170, 245, 320):
        d = rot_y(turn) @ vec(0, 0, 1)
        s.tube(vec(0, 0.09, 0), d * 0.17 + vec(0, 0.015, 0), 0.05, 0.018, "wood", "trunk", f"root{turn}")
    for i in range(64):  # leaves in clumps: a dark mass inside, lit tufts outside
        up = 1 - 2 * (i + 0.5) / 64
        around = i * 2.39996
        ring = np.sqrt(1 - up * up)
        out = 0.27 + r.uniform(-0.02, 0.03)
        at = vec(ring * np.cos(around) * out, 0.66 + up * 0.235, ring * np.sin(around) * out)
        puff = r.uniform(0.070, 0.098)
        s.ellipsoid(at, (puff, puff * 0.8, puff), "main", "leaves",
                    group=f"leaf{i % 9}")
    s.ellipsoid(vec(0, 0.64, 0), (0.27, 0.22, 0.27), "main", "leaves", group="mass")
    return {"main": "#4a9a48"}


def fruit_tree(s: Scene, r: random.Random) -> Colours:
    out = tree(s, r)
    for i in range(11):
        a, up = r.uniform(-85, 85), r.uniform(-0.6, 0.55)
        d = rot_y(a) @ vec(0, 0, 0.335 * np.sqrt(1 - up * up))
        s.ellipsoid(d + vec(0, 0.66 + 0.27 * up, 0), (0.036,) * 3, "fruit", "fruit", group=f"f{i}")
    return {**out, "fruit": "#e2493f"}


def cactus(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0, 0), vec(0, 0.62, 0), 0.115, 0.105, "main", "stem", "stem")
    for side, low, high in ((-1, 0.26, 0.56), (1, 0.36, 0.70)):
        s.tube(vec(0, low, 0), vec(0.23 * side, low + 0.03, 0), 0.065, 0.065, "main", "arm",
               f"arm{side}")
        s.tube(vec(0.23 * side, low + 0.03, 0), vec(0.23 * side, high, 0), 0.068, 0.058, "main", "arm",
               f"arm{side}")
    for i in range(22):
        a = 47.0 * i
        d = rot_y(a) @ vec(0, 0, 0.108)
        s.ellipsoid(vec(d[0], 0.07 + 0.026 * i, d[2]), (0.010, 0.016, 0.010), "thorn", "thorn")
    s.ellipsoid(vec(0.02, 0.74, 0), (0.055, 0.04, 0.055), "bloom", "bloom")
    return {"main": "#3f9a55", "thorn": "#d8f0b0", "bloom": "#f0609a"}


def dead_tree(s: Scene, r: random.Random) -> Colours:
    def branch(a: Vec, way: Vec, long: float, thick: float, left: int, name: str) -> None:
        b = a + way * long
        s.tube(a, b, thick, thick * 0.66, "main", "trunk", name[:3])
        if left:
            for k, side in enumerate((-1, 1)):
                bend = rot_z(side * r.uniform(24, 46)) @ rot_x(r.uniform(-34, 34))
                branch(b, bend @ way, long * r.uniform(0.62, 0.8), thick * 0.64, left - 1, f"{name}{k}")

    branch(vec(0, 0, 0), vec(0, 1, 0), 0.34, 0.075, 3, "b")
    return {"main": "#6b5560"}


def palm(s: Scene, r: random.Random) -> Colours:
    top = vec(0.10, 0.70, 0)
    for i, t in enumerate(np.linspace(0, 1, 15)):
        s.ellipsoid(vec(0.10 * t * t, 0.70 * t, 0), (0.055 - 0.015 * t, 0.034, 0.055 - 0.015 * t),
                    "wood",
                    "trunk", group=f"r{i % 2}")
    for i, (turn, _) in enumerate(_ring(7, 1, 12)):
        for t in np.linspace(0, 1, 11):
            d = rot_y(turn) @ vec(0, 0, 0.36 * t)
            w = 0.055 * np.sin(np.pi * (0.1 + 0.86 * t)) + 0.01
            s.ellipsoid(top + d + vec(0, 0.13 * np.sin(2.5 * t) - 0.20 * t * t, 0), (w, 0.02, 0.035),
                        "main", "leaves", rot_y(turn), f"p{i}")
    for x, z in ((-0.03, 0.06), (0.05, 0.05), (0.0, -0.05)):
        s.ellipsoid(top + vec(x, -0.03, z), (0.04,) * 3, "leather", "fruit", group=f"c{x}")
    return {"main": "#4fa34a"}


def stump(s: Scene, r: random.Random) -> Colours:
    _drum(s, 0.03, 0.26, 0.24, 0.20, "wood", "bark")
    for turn, d in _ring(6, 0.30, 15):
        s.tube(d * 0.6 + vec(0, 0.09, 0), d + vec(0, 0.02, 0), 0.06, 0.025, "wood", "body", f"r{turn}")
    for rad, mat in ((0.19, "main"), (0.135, "leather"), (0.115, "main"), (0.06, "leather"), (0.04,
                                                                                              "main")):
        s.ellipsoid(vec(0, 0.275 + 0.008 * (0.2 - rad) * 10, 0), (rad, 0.012, rad), mat, "top",
                    group=f"t{rad}", shade=(0.1, 1, 0.1))
    return {"main": "#dcae76"}


def rock(s: Scene, r: random.Random) -> Colours:
    for x, z, size, turn in ((0, 0, 0.23, 18), (-0.22, 0.07, 0.14, 50), (0.21, 0.10, 0.12, -30)):
        tilt = rot_y(turn)
        s.box(vec(x, size * 0.62, z), (size, size * 0.62, size * 0.8), "main", "body", tilt, f"r{x}")
        s.box(vec(x, size * 0.72, z), (size * 0.74, size * 0.80, size * 0.62), "main", "body",
              tilt @ rot_y(38) @ rot_z(9), f"r{x}")
        s.ellipsoid(vec(x, size * 0.55, z), (size * 1.02, size * 0.80, size * 0.92), "main", "body",
                    tilt, f"r{x}")
    for x, y, z in ((-0.03, 0.31, 0.05), (0.09, 0.30, 0.0)):
        s.ellipsoid(vec(x, y, z), (0.09, 0.035, 0.08), "moss", "body", group="moss")
    return {"main": "#8b90a0", "moss": "#6a9f52"}


def ore(s: Scene, r: random.Random) -> Colours:
    rock(s, r)
    for i, (x, y, z) in enumerate(((-0.08, 0.20, 0.19), (0.07, 0.13, 0.20), (0.02, 0.29, 0.13),
                                   (-0.24, 0.12, 0.18), (0.22, 0.11, 0.18), (0.14, 0.24, 0.10))):
        s.box(vec(x, y, z), (0.036, 0.046, 0.036), "vein", "ore", rot_z(30 + 40 * i) @ rot_x(35),
              f"o{i}")
    return {"main": "#7a7f92", "moss": "#7a7f92", "vein": "#f0b53c"}


def flowers(s: Scene, r: random.Random) -> Colours:
    for i, (x, z, h) in enumerate(((-0.20, 0.04, 0.30), (0.0, 0.14, 0.26), (0.19, 0.0, 0.34),
                                   (-0.06, -0.10, 0.40), (0.10, -0.12, 0.30))):
        top = vec(x * 1.15, h, z)
        s.tube(vec(x * 0.6, 0, z * 0.6), top, 0.014, 0.012, "leaf", "stem", f"s{i}")
        s.ellipsoid(vec(x * 0.85, h * 0.4, z), (0.06, 0.018, 0.03), "leaf", "stem", rot_z(28), f"l{i}")
        for a, d in _ring(5, 0.052, 20 * i):
            s.ellipsoid(top + rot_x(38) @ d, (0.036, 0.024, 0.036), "main", "petals", group=f"p{i}{a}")
        s.ellipsoid(top + vec(0, 0.018, 0.02), (0.030,) * 3, "gold", "petals", group=f"c{i}")
    return {"main": "#e8709c", "leaf": "#4a9a48"}


# --- farm -------------------------------------------------------------------------------------------
def fence(s: Scene, r: random.Random) -> Colours:
    for x in (-0.36, 0.0, 0.36):
        s.box(vec(x, 0.20, 0), (0.042, 0.20, 0.036), "main", "posts", group=f"p{x}")
        s.box(vec(x, 0.405, 0), (0.030, 0.022, 0.026), "main", "posts", group=f"p{x}")
    for y in (0.15, 0.29):
        s.box(vec(0, y, 0.034), (0.47, 0.034, 0.016), "main", "rails", group=f"r{y}")
        for x in (-0.36, 0.0, 0.36):
            s.ellipsoid(vec(x, y, 0.052), (0.013, 0.013, 0.008), "gunmetal", "rails", group="nail")
    return {"main": "#b27a48"}


def hay(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(68)
    for t in np.linspace(-1, 1, 15):
        s.ellipsoid(vec(0, 0.25, 0) + turn @ vec(0.22 * t, 0, 0), (0.03, 0.25, 0.25), "main", "body",
                    turn,
                    "bale", (0.15 if abs(t) < 1 else 1, 1, 1))
    for x in (-0.11, 0.11):
        for a in np.linspace(0, 360, 40):
            s.ellipsoid(vec(0, 0.25, 0) + turn @ rot_x(a) @ vec(x, 0.252, 0), (0.016,) * 3, "leather",
                        "rope", group=f"rope{x}")
    face = vec(0, 0.25, 0) + turn @ vec(0.235, 0, 0)
    for k, rad in enumerate((0.19, 0.125, 0.06)):
        for a in np.linspace(0, 330, 30):
            s.ellipsoid(face + turn @ rot_x(a) @ vec(0.012, rad, 0), (0.014,) * 3, "straw", "body",
                        group=f"spiral{k}")
    return {"main": "#e2b84e", "straw": "#b98a34"}


def pumpkin(s: Scene, r: random.Random) -> Colours:
    for a, d in _ring(9, 0.13, 20):
        s.ellipsoid(d + vec(0, 0.20, 0), (0.125, 0.19, 0.125), "main", "body", group=f"rib{a}")
    s.tube(vec(0, 0.34, 0), vec(0.05, 0.47, 0.02), 0.042, 0.026, "leaf", "stem")
    s.ellipsoid(vec(0.13, 0.38, 0.06), (0.10, 0.02, 0.07), "leaf", "stem", rot_z(-18), "leaf")
    return {"main": "#ec8a2e", "leaf": "#4f9a45"}


def corn(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0, 0), vec(0, 0.80, 0), 0.030, 0.018, "leaf", "stem")
    for i, (turn, h) in enumerate(((60, 0.16), (240, 0.26), (110, 0.38), (300, 0.50), (20, 0.62))):
        for t in np.linspace(0, 1, 9):
            d = rot_y(turn) @ vec(0, 0, 0.30 * t)
            s.ellipsoid(d + vec(0, h + 0.17 * np.sin(2.3 * t) - 0.08 * t, 0),
                        (0.040 * (1 - 0.8 * t) + 0.008, 0.02, 0.035), "leaf", "leaves", rot_y(turn),
                        f"l{i}")
    for x, y in ((-0.075, 0.40), (0.08, 0.54)):
        s.tube(vec(x, y - 0.08, 0.06), vec(x * 1.5, y + 0.10, 0.07), 0.050, 0.026, "main", "cob",
               f"c{x}")
        s.tube(vec(x, y - 0.11, 0.05), vec(x * 1.1, y - 0.01, 0.075), 0.055, 0.044, "leaf", "cob",
               f"h{x}")
    for a in (-24, 0, 24):
        s.tube(vec(0, 0.78, 0), vec(0, 0.78, 0) + rot_z(a) @ vec(0, 0.13, 0), 0.016, 0.010, "straw",
               "top",
               f"t{a}")
    return {"main": "#f4c93f", "leaf": "#58a546", "straw": "#cfa04a"}


def tomato_plant(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0.02, 0, -0.03), vec(0, 0.62, -0.03), 0.018, 0.016, "wood", "stake")
    for i in range(16):
        a, h = i * 137.5, 0.12 + 0.42 * i / 15
        d = rot_y(a) @ vec(0, 0, 0.17 * (1 - 0.55 * i / 15))
        s.ellipsoid(d + vec(0, h, 0), (0.088, 0.05, 0.08), "leaf", "leaves", rot_y(a), f"l{i % 6}")
    for i, (x, y, z) in enumerate(((-0.13, 0.20, 0.16), (0.10, 0.16, 0.19), (0.02, 0.32, 0.17),
                                   (0.15, 0.36, 0.09), (-0.10, 0.42, 0.11))):
        s.ellipsoid(vec(x, y, z), (0.056, 0.052, 0.054), "main", "fruit", group=f"f{i}")
    return {"main": "#e2412f", "leaf": "#4a9646"}


def carrot(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0.50, 0), vec(0, 0.03, 0), 0.125, 0.012, "main", "body")
    for y, x in ((0.42, -0.05), (0.32, 0.05), (0.24, -0.03)):
        s.box(vec(x, y, 0.105 * (y + 0.15) / 0.62), (0.045, 0.008, 0.02), "line", "body", group="line")
    for a, h in ((-34, 0.24), (-12, 0.32), (12, 0.30), (34, 0.24)):
        s.tube(vec(0, 0.50, 0), vec(0, 0.52, 0) + rot_z(a) @ vec(0, h, 0), 0.026, 0.040, "leaf",
               "leaves",
               f"l{a}")
    return {"main": "#f08a35", "leaf": "#5bab48", "line": "#c4611f"}


def watering_can(s: Scene, r: random.Random) -> Colours:
    _drum(s, 0.03, 0.30, 0.19, 0.17, "main", "can")
    s.ellipsoid(vec(0, 0.315, 0), (0.13, 0.012, 0.13), "outline", "body", group="hole")
    s.tube(vec(0.15, 0.10, 0), vec(0.38, 0.37, 0), 0.038, 0.026, "main", "spout")
    s.ellipsoid(vec(0.40, 0.395, 0), (0.028, 0.070, 0.070), "main", "spout", rot_z(42), "rose")
    for a in np.linspace(-75, 105, 15):
        s.ellipsoid(vec(-0.17 - 0.12 * np.cos(np.radians(a)), 0.23 + 0.15 * np.sin(np.radians(a)), 0),
                    (0.022,) * 3, "main", "handle")
    s.ellipsoid(vec(0, 0.16, 0), (0.194, 0.018, 0.194), "gold", "body", group="band", shade=(1, 0.1, 1))
    return {"main": "#5f8fb8"}


def well(s: Scene, r: random.Random) -> Colours:
    for row in range(3):
        for i, (a, d) in enumerate(_ring(12, 0.27, 15 * (row % 2))):
            s.box(d + vec(0, 0.055 + 0.095 * row, 0), (0.062, 0.042, 0.042), "main", "wall", rot_y(a),
                  f"s{row}{i}")
    s.ellipsoid(vec(0, 0.23, 0), (0.23, 0.012, 0.23), "water", "water", shade=(0, 1, 0))
    for x in (-0.27, 0.27):
        s.box(vec(x, 0.50, 0), (0.026, 0.25, 0.026), "wood", "posts", group=f"p{x}")
    s.tube(vec(-0.27, 0.58, 0), vec(0.27, 0.58, 0), 0.030, 0.030, "wood", "posts", "axle")
    s.tube(vec(0.02, 0.57, 0), vec(0.02, 0.44, 0), 0.010, 0.010, "straw", "bucket", "rope")
    s.tube(vec(0.02, 0.36, 0), vec(0.02, 0.44, 0), 0.050, 0.062, "leather", "bucket")
    _gable(s, ONE, (0.30, 0.17), 0.70, 36, "roof", "wood", 3)
    return {"main": "#8d92a6", "water": "#3f8fd0", "roof": "#b5533f", "straw": "#d8bd86"}


def scarecrow(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0, 0), vec(0, 0.60, 0), 0.026, 0.026, "wood", "pole")
    s.tube(vec(-0.33, 0.50, 0), vec(0.33, 0.50, 0), 0.022, 0.022, "wood", "pole", "arms")
    for t in np.linspace(0, 1, 7):
        s.ellipsoid(vec(0, 0.28 + 0.25 * t, 0), (0.135 - 0.02 * t, 0.05, 0.095), "main", "shirt",
                    group="shirt", shade=(1, 0.1, 1))
    for sign in (-1, 1):
        s.tube(vec(sign * 0.09, 0.51, 0), vec(sign * 0.27, 0.49, 0), 0.062, 0.052, "main", "shirt",
               f"sleeve{sign}")
        for a in (-26, 0, 26):
            s.tube(vec(sign * 0.29, 0.49, 0), vec(sign * 0.29, 0.49, 0) + rot_z(a) @ vec(sign * 0.09,
                                                                                         0, 0),
                   0.014, 0.010, "straw", "straw", f"h{sign}{a}")
    for x in (-0.08, 0.0, 0.08):
        s.tube(vec(x, 0.28, 0.02), vec(x * 1.3, 0.17, 0.03), 0.022, 0.012, "straw", "straw", f"w{x}")
    s.box(vec(0.04, 0.40, 0.10), (0.035, 0.035, 0.008), "gold", "shirt", rot_z(12), "patch")
    s.ellipsoid(vec(0, 0.66, 0), (0.115, 0.115, 0.108), "sack", "head")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.045, 0.665, 0.098), (0.020, 0.024, 0.014), "outline", "head",
                    group="eye")
    s.box(vec(0, 0.605, 0.095), (0.045, 0.008, 0.012), "outline", "head", group="mouth")
    s.ellipsoid(vec(0, 0.74, 0), (0.20, 0.018, 0.19), "hatm", "hat")
    s.tube(vec(0, 0.74, 0), vec(0.02, 0.89, -0.02), 0.115, 0.045, "hatm", "hat", "crown")
    return {"main": "#c2453f", "straw": "#e6c25a", "sack": "#dcc08e", "hatm": "#8a5c3a"}


def barn(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-62)
    s.box(vec(0, 0.17, 0), (0.30, 0.17, 0.25), "main", "walls", turn, "walls")
    _gable(s, turn, (0.30, 0.25), 0.34, 40, "roof", "main", 4)
    out = 0.303
    for y in (0.02, 0.335):
        s.box(turn @ vec(out, y, 0), (0.008, 0.014, 0.25), "eye_white", "trim", turn, "trim")
    s.box(turn @ vec(out, 0.135, 0), (0.008, 0.125, 0.115), "door", "door", turn, "door")
    for sign in (-1, 1):
        s.box(turn @ vec(out + 0.008, 0.135, sign * 0.115), (0.008, 0.125, 0.012), "eye_white", "door",
              turn,
              "x")
        s.box(turn @ vec(out + 0.008, 0.135, 0), (0.008, 0.012, 0.165), "eye_white", "door",
              turn @ rot_x(sign * 47), "x")
        s.box(turn @ vec(out, 0.18, sign * 0.245), (0.008, 0.17, 0.014), "eye_white", "trim", turn,
              "trim")
    s.box(turn @ vec(out + 0.008, 0.262, 0), (0.008, 0.012, 0.125), "eye_white", "door", turn, "x")
    s.box(turn @ vec(out, 0.43, 0), (0.008, 0.05, 0.05), "eye_white", "window", turn, "loft")
    s.box(turn @ vec(out + 0.006, 0.43, 0), (0.008, 0.036, 0.036), "outline", "window", turn, "hole")
    return {"main": "#b8413a", "roof": "#6d5a6b", "door": "#9a332f"}


def house(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(24)
    s.box(vec(0, 0.045, 0), (0.315, 0.045, 0.245), "stone", "walls", turn, "base")
    s.box(vec(0, 0.20, 0), (0.30, 0.15, 0.23), "bone", "walls", turn, "walls")
    _gable(s, turn, (0.30, 0.23), 0.34, 44, "main", "bone", 5)
    for x in (-0.29, -0.10, 0.10, 0.29):
        s.box(turn @ vec(x, 0.21, 0.234), (0.016, 0.135, 0.008), "wood", "walls", turn, "beam")
    s.box(turn @ vec(0, 0.335, 0.234), (0.30, 0.016, 0.008), "wood", "walls", turn, "beam")
    for z in (-0.22, 0.0, 0.22):
        s.box(turn @ vec(0.303, 0.21, z), (0.008, 0.135, 0.016), "wood", "walls", turn, "beam")
    s.box(turn @ vec(0.303, 0.335, 0), (0.008, 0.016, 0.23), "wood", "walls", turn, "beam")
    s.box(turn @ vec(0, 0.165, 0.238), (0.070, 0.125, 0.012), "door", "door", turn, "door")
    s.ellipsoid(turn @ vec(0.045, 0.16, 0.255), (0.014,) * 3, "gold", "door", group="knob")
    s.box(turn @ vec(0, 0.03, 0.29), (0.10, 0.028, 0.045), "stone", "walls", turn, "step")
    for x in (-0.195, 0.195):
        _window(s, turn, x, 0.215, 0.236, 0.046)
        s.box(turn @ vec(x, 0.135, 0.262), (0.068, 0.018, 0.022), "wood", "window", turn, f"box{x}")
        for dx in (-0.045, 0, 0.045):
            s.ellipsoid(turn @ vec(x + dx, 0.162, 0.268), (0.022,) * 3, "flower", "window",
                        group=f"fl{x}{dx}")
    s.box(turn @ vec(0.19, 0.60, -0.09), (0.045, 0.13, 0.045), "stone", "chimney", turn, "chimney")
    s.box(turn @ vec(0.19, 0.735, -0.09), (0.058, 0.018, 0.058), "stone", "chimney", turn, "cap")
    return {"main": "#c2503f", "stone": "#868b9c", "glow": "#ffd97a", "bone": "#efe2c6",
            "door": "#7a4a34", "flower": "#e8709c"}


# --- camp, dungeon and town -------------------------------------------------------------------------
def tent(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(28)
    for sign in (-1, 1):
        s.box(turn @ vec(sign * 0.155, 0.22, 0), (0.018, 0.285, 0.30), "main", "cloth",
              turn @ rot_z(sign * 36), f"side{sign}")
    for t in np.linspace(0, 1, 14):
        s.box(turn @ vec(0, 0.02 + 0.40 * t, 0.262), (0.29 * (1 - t) + 0.004, 0.018, 0.010), "inside",
              "cloth", turn, "front")
    for sign in (-1, 1):  # flaps tied open
        for t in np.linspace(0, 1, 12):
            s.box(turn @ vec(sign * (0.295 * (1 - t) - 0.045), 0.02 + 0.40 * t, 0.278),
                  (0.050 * (1 - 0.5 * t), 0.018, 0.010), "main", "cloth", turn, f"flap{sign}")
    s.tube(turn @ vec(0, 0, 0.30), turn @ vec(0, 0.50, 0.30), 0.016, 0.014, "wood", "poles")
    s.tube(turn @ vec(0, 0.445, -0.30), turn @ vec(0, 0.445, 0.32), 0.018, 0.018, "wood", "poles",
           "ridge")
    return {"main": "#c9773f", "inside": "#4a3140"}


def bed(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-34)
    s.box(turn @ vec(0, 0.10, 0), (0.24, 0.05, 0.40), "wood", "frame", turn)
    s.box(turn @ vec(0, 0.22, -0.40), (0.25, 0.20, 0.03), "wood", "frame", turn, group="head")
    s.box(turn @ vec(0, 0.13, 0.40), (0.25, 0.10, 0.03), "wood", "frame", turn, group="foot")
    s.box(turn @ vec(0, 0.18, 0), (0.225, 0.05, 0.37), "eye_white", "sheet", turn)
    s.box(turn @ vec(0, 0.20, 0.10), (0.235, 0.055, 0.27), "main", "blanket", turn)
    s.box(turn @ vec(0, 0.215, -0.15), (0.237, 0.045, 0.035), "eye_white", "blanket", turn, group="fold")
    s.ellipsoid(turn @ vec(0, 0.25, -0.28), (0.16, 0.055, 0.085), "eye_white", "pillow", turn)
    return {"main": "#3f74bd"}


def medkit(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-18)
    s.box(vec(0, 0.17, 0), (0.29, 0.17, 0.15), "main", "body", turn)
    s.box(vec(0, 0.235, 0), (0.297, 0.012, 0.157), "metal", "body", turn, "seam")
    for a, b in ((0.085, 0.030), (0.030, 0.085)):
        s.box(turn @ vec(0, 0.14, 0.155), (a, b, 0.012), "cross", "body", turn, "cross")
        s.box(turn @ vec(0, 0.345, 0), (a, 0.010, b), "cross", "body", turn, "cross2")
    for x in (-0.09, 0.09):
        s.box(turn @ vec(x, 0.37, 0), (0.015, 0.04, 0.02), "gunmetal", "handle", turn, "handle")
    s.box(turn @ vec(0, 0.41, 0), (0.105, 0.018, 0.022), "gunmetal", "handle", turn, "handle")
    return {"main": "#eceff2", "cross": "#d8384c"}


def tin(s: Scene, r: random.Random) -> Colours:
    _drum(s, 0.04, 0.50, 0.20, 0.20, "main", "label")
    for y in (0.03, 0.085, 0.455, 0.51):
        s.ellipsoid(vec(0, y, 0), (0.212, 0.020, 0.212), "metal", "rims", group=f"r{y}", shade=(1, 0.6,
                                                                                                1))
    s.ellipsoid(vec(0, 0.53, 0), (0.175, 0.010, 0.175), "metal", "rims", group="lid", shade=(0, 1, 0))
    s.ellipsoid(vec(0, 0.27, 0.16), (0.095, 0.095, 0.055), "gold", "label", group="badge")
    return {"main": "#c93f3a"}


def door(s: Scene, r: random.Random) -> Colours:
    for x in (-0.28, 0.28):
        for i, y in enumerate((0.09, 0.27, 0.45)):
            s.box(vec(x, y, 0), (0.075 + 0.012 * (i % 2), 0.085, 0.08), "stone", "frame",
                  group=f"f{x}{y}")
    for i, a in enumerate(np.linspace(-72, 72, 7)):
        d = rot_z(a) @ vec(0, 0.29, 0)
        s.box(vec(0, 0.50, 0) + d, (0.062, 0.075, 0.08), "stone", "frame", rot_z(a), f"arch{i}")
    for i, x in enumerate((-0.165, -0.055, 0.055, 0.165)):
        tall = 0.36 if abs(x) < 0.1 else 0.32
        s.box(vec(x, tall, 0), (0.054, tall, 0.035), "main", "door", group=f"b{i}")
    for y in (0.16, 0.48):
        s.box(vec(0, y, 0.040), (0.22, 0.024, 0.010), "gunmetal", "door", group=f"h{y}")
    s.ellipsoid(vec(0.13, 0.32, 0.055), (0.032, 0.040, 0.016), "gold", "door", group="ring")
    return {"main": "#8f5a36", "stone": "#7d8296"}


def pillar(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.045, 0), (0.20, 0.045, 0.20), "main", "base", group="b0")
    s.box(vec(0, 0.115, 0), (0.165, 0.03, 0.165), "main", "base", group="b1")
    _drum(s, 0.15, 0.80, 0.135, 0.12, "main", "shaft")
    for a, d in _ring(10, 0.127, 18):
        s.tube(d + vec(0, 0.17, 0), d * 0.93 + vec(0, 0.78, 0), 0.026, 0.024, "main", "body",
               f"flute{a}")
    s.box(vec(0, 0.835, 0), (0.165, 0.03, 0.165), "main", "top", group="t0")
    s.box(vec(0, 0.895, 0), (0.20, 0.035, 0.20), "main", "top", group="t1")
    return {"main": "#9a9fb2"}


def grave(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.02, 0.20), (0.22, 0.06, 0.26), "soil", "ground")
    s.box(vec(0, 0.04, -0.03), (0.25, 0.04, 0.09), "main", "stone", group="base")
    for t in np.linspace(-0.05, 0.05, 5):
        s.box(vec(0, 0.24, -0.04 + t), (0.19, 0.18, 0.012), "main", "stone", group="slab")
        s.ellipsoid(vec(0, 0.42, -0.04 + t), (0.19, 0.17, 0.012), "main", "stone", group="slab",
                    shade=(1, 1, 0.2))
    s.box(vec(0, 0.40, 0.024), (0.020, 0.095, 0.010), "dark", "stone", group="cross")
    s.box(vec(0, 0.43, 0.024), (0.065, 0.020, 0.010), "dark", "stone", group="cross")
    s.box(vec(0, 0.24, 0.024), (0.10, 0.010, 0.010), "dark", "stone", group="text")
    s.box(vec(0, 0.19, 0.024), (0.07, 0.010, 0.010), "dark", "stone", group="text")
    for x, z in ((-0.22, 0.07), (0.23, 0.05)):
        for a in (-20, 0, 20):
            s.tube(vec(x, 0, z), vec(x, 0, z) + rot_z(a) @ vec(0, 0.10, 0), 0.016, 0.006, "leaf",
                   "grass",
                   f"g{x}{a}")
    return {"main": "#8d92a4", "dark": "#474b60", "soil": "#7a5243", "leaf": "#5a9e44"}


def statue(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.09, 0), (0.21, 0.09, 0.18), "main", "base", group="b")
    s.box(vec(0, 0.195, 0), (0.18, 0.022, 0.15), "main", "base", group="b2")
    for sign in (-1, 1):
        s.tube(vec(sign * 0.06, 0.22, 0), vec(sign * 0.055, 0.42, 0), 0.050, 0.055, "main", "body",
               f"leg{sign}")
        s.tube(vec(sign * 0.13, 0.62, 0), vec(sign * 0.02, 0.50, 0.12), 0.045, 0.040, "main", "body",
               f"arm{sign}")
    s.tube(vec(0, 0.42, 0), vec(0, 0.62, 0), 0.105, 0.125, "main", "body", "chest")
    s.ellipsoid(vec(0, 0.79, 0), (0.095, 0.10, 0.095), "main", "head")
    s.tube(vec(0, 0.86, 0.04), vec(0, 0.87, -0.10), 0.034, 0.020, "main", "head", "crest")
    s.box(vec(0, 0.36, 0.13), (0.022, 0.15, 0.010), "main", "sword", group="blade")
    s.box(vec(0, 0.51, 0.13), (0.065, 0.016, 0.020), "main", "sword", group="guard")
    s.ellipsoid(vec(-0.11, 0.68, 0.0), (0.06, 0.022, 0.05), "moss", "moss")
    return {"main": "#9095a8", "moss": "#6a9f52"}


def lever(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.06, 0), (0.22, 0.06, 0.14), "stone", "base")
    s.box(vec(0, 0.125, 0), (0.15, 0.012, 0.045), "outline", "base", group="slot")
    s.tube(vec(0, 0.12, 0), vec(0.17, 0.44, 0), 0.026, 0.024, "metal", "stick")
    s.ellipsoid(vec(0.18, 0.47, 0), (0.062,) * 3, "main", "stick", group="knob")
    return {"main": "#d8384c", "stone": "#7d8296"}


def portal(s: Scene, r: random.Random) -> Colours:
    for i, a in enumerate(range(0, 360, 24)):
        d = rot_z(a) @ vec(0, 0.36, 0)
        s.box(vec(0, 0.44, 0) + d * vec(0.80, 1, 1), (0.072, 0.052, 0.075), "stone", "frame", rot_z(a),
              f"s{i}")
    s.ellipsoid(vec(0, 0.44, -0.02), (0.27, 0.335, 0.03), "main", "magic", group="disc")
    for arm in range(3):
        for t in np.linspace(0.12, 1, 20):
            d = rot_z(120 * arm + 250 * t) @ vec(0, 0.29 * t, 0)
            s.ellipsoid(vec(0, 0.44, 0.02) + d * vec(0.80, 1, 1), (0.026, 0.026, 0.012), "spark",
                        "magic",
                        group=f"arm{arm}")
    s.ellipsoid(vec(0, 0.44, 0.025), (0.05, 0.06, 0.02), "eye_white", "magic", group="heart")
    return {"main": "#6a3fc0", "spark": "#c08cff", "stone": "#747a90"}


def crystal(s: Scene, r: random.Random) -> Colours:
    for i, (x, z, h, lean) in enumerate(((0, 0, 0.72, 0), (-0.16, 0.04, 0.46, 20), (0.16, 0.06, 0.52,
                                                                                    -18),
                                         (0.05, 0.16, 0.30, -8), (-0.07, 0.17, 0.26, 14))):
        f = rot_z(lean) @ rot_y(20 + 31 * i)
        w = 0.055 + h * 0.055
        s.box(vec(x, 0, z) + f @ vec(0, h * 0.36, 0), (w, h * 0.38, w), "main", "body", f, f"c{i}")
        for t in np.linspace(0, 1, 9):
            s.box(vec(x, 0, z) + f @ vec(0, h * (0.74 + 0.26 * t), 0),
                  (w * (1 - t) + 0.004, h * 0.02, w * (1 - t) + 0.004), "main", "body", f, f"c{i}")
    for a, d in _ring(7, 0.24, 10):
        s.ellipsoid(d + vec(0, 0.03, 0), (0.075, 0.05, 0.065), "stone", "ground", group=f"g{a}")
    return {"main": "#58c4ea", "stone": "#6d7288"}


# --- strategy and tower defence ---------------------------------------------------------------------
def castle(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(24)
    s.box(vec(0, 0.17, 0), (0.29, 0.17, 0.25), "stone", "walls", turn, "walls")
    for i, t in enumerate(np.linspace(-0.8, 0.8, 5)):
        for x, z, kind in ((0.27 * t, 0.24, "a"), (0.27 * t, -0.24, "b"), (0.28, 0.23 * t, "c"),
                           (-0.28, 0.23 * t, "d")):
            s.box(turn @ vec(x, 0.365, z), (0.028, 0.030, 0.028), "stone", "walls", turn, f"m{kind}{i}")
    for x in (-0.28, 0.28):
        for z in (-0.24, 0.24):
            c = turn @ vec(x, 0, z)
            for t in np.linspace(0, 1, 18):
                s.ellipsoid(c + vec(0, 0.02 + 0.45 * t, 0), (0.085, 0.022, 0.085), "stone", "towers",
                            group=f"t{x}{z}", shade=(1, 0.1, 1))
            for t in np.linspace(0, 1, 14):
                w = 0.115 * (1 - t) + 0.008
                s.ellipsoid(c + vec(0, 0.49 + 0.20 * t, 0), (w, 0.02, w), "main", "roofs",
                            group=f"r{x}{z}", shade=(1, 0.4, 1))
    s.box(turn @ vec(0, 0.42, -0.04), (0.13, 0.17, 0.11), "stone", "keep", turn, "keep")
    for t in np.linspace(0, 1, 14):
        s.box(turn @ vec(0, 0.60 + 0.19 * t, -0.04), (0.155 * (1 - t) + 0.006, 0.014,
                                                      0.135 * (1 - t) + 0.006),
              "main", "roofs", turn, "keeproof")
    s.box(turn @ vec(0, 0.12, 0.254), (0.075, 0.12, 0.010), "wood", "gate", turn, "gate")
    s.ellipsoid(turn @ vec(0, 0.235, 0.254), (0.075, 0.055, 0.012), "wood", "gate", turn, "gate")
    for x in (-0.05, 0.05):
        s.box(turn @ vec(x, 0.47, 0.075), (0.016, 0.034, 0.008), "glow", "keep", turn, f"w{x}")
    top = turn @ vec(0, 0.80, -0.04)
    s.tube(top, top + vec(0, 0.14, 0), 0.010, 0.010, "wood", "flag", "pole")
    s.box(top + vec(0.06, 0.115, 0), (0.06, 0.032, 0.006), "main", "flag")
    return {"main": "#3a68c4", "stone": "#9aa0b2", "glow": "#ffd97a"}


def barracks(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(24)
    s.box(vec(0, 0.15, 0), (0.36, 0.15, 0.21), "wood", "walls", turn, "walls")
    for x in np.linspace(-0.34, 0.34, 9):
        s.box(turn @ vec(x, 0.15, 0.212), (0.008, 0.15, 0.006), "outline", "walls", turn, "gap")
    _gable(s, turn, (0.36, 0.21), 0.30, 38, "main", "wood", 4)
    s.box(turn @ vec(0, 0.13, 0.22), (0.075, 0.13, 0.012), "outline", "door", turn, "door")
    for sign in (-1, 1):
        c = turn @ vec(sign * 0.21, 0.17, 0.228)
        s.ellipsoid(c, (0.070, 0.080, 0.014), "metal", "shield", turn, f"s{sign}")
        s.ellipsoid(c + turn @ vec(0, 0, 0.008), (0.054, 0.062, 0.014), "main", "shield", turn,
                    f"i{sign}")
        s.box(c + turn @ vec(0, 0, 0.020), (0.010, 0.045, 0.006), "gold", "shield", turn, f"e{sign}")
        a = turn @ vec(sign * 0.10, 0.30, 0.25)
        s.tube(a, a + vec(0, 0.30, 0), 0.012, 0.010, "wood", "flags", f"p{sign}")
        s.box(a + vec(0, 0.22, 0.012), (0.045, 0.070, 0.006), "main", "flags", group=f"b{sign}")
    return {"main": "#b83f3f"}


def gold_mine(s: Scene, r: random.Random) -> Colours:
    for x, z, size in ((0, -0.10, 0.30), (-0.22, -0.02, 0.22), (0.23, -0.02, 0.21), (0.05, -0.22, 0.25)):
        s.ellipsoid(vec(x, size * 0.62, z), (size, size * 1.05, size * 0.85), "stone", "hill",
                    group=f"h{x}")
        s.box(vec(x, size * 0.62, z), (size * 0.74, size * 0.86, size * 0.66), "stone", "hill",
              rot_y(x * 120 + 20) @ rot_z(8), f"h{x}")
    s.box(vec(0, 0.13, 0.20), (0.115, 0.13, 0.012), "outline", "mouth")
    for x in (-0.13, 0.13):
        s.box(vec(x, 0.14, 0.225), (0.022, 0.14, 0.026), "wood", "beams", group=f"b{x}")
    s.box(vec(0, 0.285, 0.225), (0.17, 0.024, 0.030), "wood", "beams", group="lintel")
    for i, (x, y, z) in enumerate(((-0.27, 0.05, 0.22), (-0.19, 0.045, 0.28), (0.24, 0.05, 0.25),
                                   (0.30, 0.04, 0.17), (-0.25, 0.27, 0.14), (0.23, 0.30, 0.12),
                                   (0.06, 0.43, 0.13))):
        s.box(vec(x, y, z), (0.042, 0.038, 0.040), "main", "gold", rot_y(35 * i) @ rot_z(28), f"g{i}")
    return {"main": "#f5c03a", "stone": "#7d8194"}


def catapult(s: Scene, r: random.Random) -> Colours:
    for x in (-0.17, 0.17):
        s.box(vec(x, 0.13, 0), (0.026, 0.034, 0.36), "main", "frame", group=f"beam{x}")
        s.tube(vec(x, 0.14, 0.18), vec(x, 0.42, 0.02), 0.026, 0.026, "main", "frame", f"a{x}")
        s.tube(vec(x, 0.14, -0.16), vec(x, 0.42, 0.02), 0.026, 0.026, "main", "frame", f"b{x}")
        for z in (-0.26, 0.26):
            c = vec(x * 1.35, 0.11, z)
            s.ellipsoid(c, (0.030, 0.11, 0.11), "wood", "wheels", group=f"w{x}{z}")
            s.ellipsoid(c + vec(np.sign(x) * 0.022, 0, 0), (0.018, 0.035, 0.035), "metal", "wheels",
                        group=f"h{x}{z}")
    for z in (-0.32, 0.32):
        s.box(vec(0, 0.13, z), (0.19, 0.030, 0.026), "main", "frame", group=f"c{z}")
    s.tube(vec(-0.19, 0.42, 0.02), vec(0.19, 0.42, 0.02), 0.028, 0.028, "main", "frame", "axle")
    s.tube(vec(0, 0.24, 0.16), vec(0, 0.58, -0.32), 0.028, 0.022, "wood", "arm")
    s.ellipsoid(vec(0, 0.61, -0.36), (0.085, 0.045, 0.085), "leather", "arm", rot_x(30), "cup")
    s.ellipsoid(vec(0, 0.67, -0.36), (0.068,) * 3, "stone", "shot")
    return {"main": "#a87042", "stone": "#7d8194"}


def _tower_base(s: Scene, high: float = 0.52) -> None:
    for row in range(int(high / 0.085)):
        w = 0.215 - 0.004 * row
        for i, (a, d) in enumerate(_ring(9, w * 0.80, 20 * (row % 2))):
            s.box(d + vec(0, 0.045 + 0.085 * row, 0), (0.074, 0.040, 0.045), "stone", "base", rot_y(a),
                  f"s{row}{i}")
    s.ellipsoid(vec(0, high + 0.01, 0), (0.25, 0.035, 0.25), "wood", "deck", shade=(1, 0.6, 1))


def archer_tower(s: Scene, r: random.Random) -> Colours:
    _tower_base(s, 0.42)
    for a, d in _ring(4, 0.21, 45):
        s.box(d + vec(0, 0.55, 0), (0.020, 0.13, 0.020), "wood", "posts", rot_y(a), f"p{a}")
    for a, d in _ring(4, 0.155, 0):
        s.box(d * 1.02 + vec(0, 0.49, 0), (0.15, 0.036, 0.012), "wood", "posts", rot_y(a), f"r{a}")
    _cone(s, 0.68, 0.98, 0.30, "main", "roof")
    s.tube(vec(-0.02, 0.56, 0.10), vec(0.08, 0.60, 0.30), 0.012, 0.012, "wood", "arrow")
    s.ellipsoid(vec(0.085, 0.602, 0.31), (0.024,) * 3, "metal", "arrow", group="tip")
    return {"main": "#4f9a48", "stone": "#8f95a8"}


def magic_tower(s: Scene, r: random.Random) -> Colours:
    _tower_base(s, 0.52)
    for a, d in _ring(4, 0.18, 45):
        s.tube(d + vec(0, 0.53, 0), d * 0.72 + vec(0, 0.74, 0), 0.030, 0.012, "stone", "claws", f"c{a}")
    s.ellipsoid(vec(0, 0.76, 0), (0.125,) * 3, "main", "orb")
    s.ellipsoid(vec(-0.045, 0.81, 0.085), (0.030,) * 3, "eye_white", "orb", group="glint")
    for t in np.linspace(0, 360, 46):
        s.ellipsoid(vec(0, 0.76, 0) + rot_x(20) @ rot_z(14) @ rot_y(t) @ vec(0, 0, 0.195), (0.013,) * 3,
                    "spark", "ring")
    return {"main": "#8a4fd8", "spark": "#e2b8ff", "stone": "#6f7490"}


def cannon_tower(s: Scene, r: random.Random) -> Colours:
    _tower_base(s, 0.46)
    s.ellipsoid(vec(0, 0.53, 0), (0.17, 0.07, 0.17), "gunmetal", "mount")
    turn = rot_y(62)  # seen from the side, the barrel is long and not a ball
    s.tube(turn @ vec(0, 0.62, -0.12), turn @ vec(0, 0.66, 0.34), 0.105, 0.068, "main", "barrel")
    s.tube(turn @ vec(0, 0.655, 0.33), turn @ vec(0, 0.665, 0.390), 0.092, 0.092, "main", "barrel",
           "ring")
    s.ellipsoid(turn @ vec(0, 0.667, 0.395), (0.058, 0.058, 0.012), "outline", "barrel", turn,
                group="mouth")
    s.ellipsoid(turn @ vec(0, 0.61, -0.20), (0.045,) * 3, "main", "barrel", group="knob")
    for sign in (-1, 1):
        s.box(turn @ vec(sign * 0.13, 0.57, 0), (0.024, 0.075, 0.09), "wood", "mount", turn,
              group=f"m{sign}")
    return {"main": "#565d72", "stone": "#8f95a8"}


def ice_tower(s: Scene, r: random.Random) -> Colours:
    _tower_base(s, 0.40)
    for i, (x, z, h, lean) in enumerate(((0, 0, 0.52, 0), (-0.13, 0.04, 0.30, 20), (0.13, 0.04, 0.32,
                                                                                    -20),
                                         (0.0, 0.13, 0.22, 0))):
        f = rot_z(lean) @ rot_y(25 + 20 * i)
        for t in np.linspace(0, 1, 18):
            w = (0.095 if i == 0 else 0.065) * min(1, (1 - t) * 2.2) + 0.004
            s.box(vec(x, 0.42, z) + f @ vec(0, h * t, 0), (w, h * 0.035, w), "main", "ice", f, f"i{i}")
    return {"main": "#7fd4f2", "stone": "#7f8aa6"}


# --- sport and racing -------------------------------------------------------------------------------
def goal(s: Scene, r: random.Random) -> Colours:
    for across in np.linspace(-0.42, 0.42, 13):
        s.tube(vec(across, 0.42, 0), vec(across, 0.02, -0.22), 0.004, 0.004, "net", "net", "net")
    for t in np.linspace(0, 1, 7):
        s.tube(vec(-0.42, 0.42 - 0.40 * t, -0.22 * t), vec(0.42, 0.42 - 0.40 * t, -0.22 * t),
               0.004, 0.004, "net", "net", "net")
    for x in (-0.44, 0.44):
        s.tube(vec(x, 0, 0), vec(x, 0.44, 0), 0.022, 0.022, "main", "posts", "posts")
        s.tube(vec(x, 0.44, 0), vec(x, 0.02, -0.24), 0.012, 0.012, "main", "posts", f"back{x}")
        for t in np.linspace(0.2, 0.9, 5):
            s.tube(vec(x, 0.44 * (1 - t), 0), vec(x, 0.44 * (1 - t), -0.24 * t), 0.004, 0.004, "net",
                   "net", "net")
    s.tube(vec(-0.44, 0.44, 0), vec(0.44, 0.44, 0), 0.022, 0.022, "main", "posts", "posts")
    return {"main": "#f2f4f6", "net": "#cdd6dc"}


def hoop(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.03, -0.12), (0.16, 0.03, 0.12), "gunmetal", "base")
    s.tube(vec(0, 0.03, -0.14), vec(0, 0.62, -0.10), 0.030, 0.026, "gunmetal", "pole")
    s.box(vec(0, 0.76, -0.06), (0.27, 0.18, 0.016), "eye_white", "board")
    for a, b, x, y in ((0.10, 0.008, 0, 0.80), (0.10, 0.008, 0, 0.67), (0.008, 0.07, -0.1, 0.735),
                       (0.008, 0.07, 0.1, 0.735)):
        s.box(vec(x, y, -0.040), (a, b, 0.006), "main", "board", group="square")
    for a in np.linspace(0, 360, 30):
        d = rot_y(a) @ vec(0, 0, 0.11)
        s.ellipsoid(vec(0, 0.64, 0.08) + d, (0.016,) * 3, "main", "ring")
        if round(a / 12.4) % 3 == 0:
            s.tube(vec(0, 0.63, 0.08) + d, vec(0, 0.48, 0.08) + d * 0.6, 0.006, 0.006, "eye_white",
                   "net",
                   "net")
    return {"main": "#e8602c"}


def racket(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-32)
    c = vec(0.10, 0.52, 0)
    for a in range(0, 360, 9):
        s.ellipsoid(c + f @ (rot_z(a) @ vec(0, 0.225, 0) * vec(0.80, 1, 1)), (0.026,) * 3, "main",
                    "frame")
    for t in np.linspace(-0.8, 0.8, 7):
        w = np.sqrt(1 - t * t)
        s.tube(c + f @ vec(0.17 * t, -0.21 * w, 0), c + f @ vec(0.17 * t, 0.21 * w, 0), 0.004, 0.004,
               "eye_white", "strings", "strings")
        s.tube(c + f @ vec(-0.17 * w, 0.21 * t, 0), c + f @ vec(0.17 * w, 0.21 * t, 0), 0.004, 0.004,
               "eye_white", "strings", "strings")
    for x in (-0.06, 0.06):
        s.tube(c + f @ vec(x, -0.22, 0), c + f @ vec(0, -0.33, 0), 0.020, 0.020, "main", "frame",
               "throat")
    s.tube(c + f @ vec(0, -0.33, 0), c + f @ vec(0, -0.55, 0), 0.030, 0.034, "leather", "grip")
    return {"main": "#d23b3b"}


def tyres(s: Scene, r: random.Random) -> Colours:
    for i, y in enumerate((0.09, 0.25, 0.41)):
        for a in range(0, 360, 14):
            s.ellipsoid(vec(0.012 * (-1) ** i, y, 0) + rot_y(a) @ vec(0, 0, 0.18), (0.085, 0.078, 0.085),
                        "eye_white" if i == 1 else "main", "body", group=f"t{i}")
    s.ellipsoid(vec(0, 0.43, 0), (0.12, 0.02, 0.12), "outline", "body", group="hole")
    return {"main": "#3d3b49"}


def checkered_flag(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(-0.28, 0, 0), vec(-0.22, 0.86, 0), 0.020, 0.018, "wood", "pole")
    s.ellipsoid(vec(-0.22, 0.88, 0), (0.032,) * 3, "gold", "pole", group="top")
    for i in range(12):
        for j in range(4):
            x, wave = -0.19 + 0.042 * i, 0.028 * np.sin(i * 0.8)
            s.box(vec(x, 0.76 - 0.085 * j + wave, 0.03 * np.sin(i * 0.8)), (0.022, 0.044, 0.010),
                  "eye_white" if (i // 2 + j) % 2 else "main", "cloth", rot_y(-30 * np.cos(i * 0.8)),
                  f"c{(i // 2 + j) % 2}")
    return {"main": "#2c2a38"}


# --- puzzle pieces ----------------------------------------------------------------------------------
def star(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.42, 0)
    for i in range(5):
        a = rot_z(72 * i)
        for side in (-1, 1):
            for t in np.linspace(0, 1, 12):
                s.ellipsoid(c + a @ vec(side * 0.055 * (1 - t), 0.10 + 0.27 * t, 0),
                            (0.085 * (1 - t) + 0.012, 0.045, 0.085 * (1 - t) + 0.02), "main", "body",
                            a @ rot_y(side * 38), "star")
    s.ellipsoid(c, (0.19, 0.19, 0.11), "main", "body", group="star")
    for x in (-0.055, 0.055):
        s.ellipsoid(c + vec(x, 0.02, 0.105), (0.018, 0.036, 0.014), "eye", "face", group="eye")
    return {"main": "#f6c73a"}


def candy(s: Scene, r: random.Random) -> Colours:
    f = rot_z(28)
    c = vec(0, 0.32, 0)
    for i, t in enumerate(np.linspace(-1, 1, 15)):
        w = 0.19 * np.sqrt(max(1 - (t * 0.93) ** 2, 0))
        s.ellipsoid(c + f @ vec(0.19 * t, 0, 0), (0.024, w, w), "eye_white" if i % 4 == 0 else "main",
                    "body", f, f"s{i % 4 == 0}", (0.4, 1, 1))
    for sign in (-1, 1):
        for a in (-34, -12, 12, 34):
            root = c + f @ vec(sign * 0.18, 0, 0)
            s.tube(root, root + f @ rot_z(a) @ vec(sign * 0.17, 0, 0), 0.020, 0.040, "main", "wrap",
                   f"w{sign}{a}")
    return {"main": r.choice(["#e8458a", "#45a8e8", "#58c04c", "#f08a35"])}


def block(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.30, 0), (0.28, 0.28, 0.20), "main", "body")
    for sign in (-1, 1):
        s.box(vec(sign * 0.25, 0.30, 0.20), (0.032, 0.28, 0.025), "main", "body", group="rim")
        s.box(vec(0, 0.30 + sign * 0.25, 0.20), (0.28, 0.032, 0.025), "main", "body", group="rim")
    s.ellipsoid(vec(-0.14, 0.44, 0.205), (0.05, 0.03, 0.012), "eye_white", "body", rot_z(35), "glint")
    return {"main": r.choice(["#e2493f", "#3f86d8", "#4bb058", "#f0b43a", "#9a56cc"])}


THINGS: list[tuple[str, str, Builder]] = [
    ("archer_tower", r"torres? d[eo] (?:arqueir\w+|flechas?)|archer tower", archer_tower),
    ("magic_tower", r"torres? (?:d[eo] )?(?:mag\w+)|mag(?:e|ic) tower", magic_tower),
    ("cannon_tower", r"torres? d[eo] canh\w+|cannon tower", cannon_tower),
    ("ice_tower", r"torres? d[eo] gelo|ice tower|frost tower", ice_tower),
    ("castle", r"\bcastelo|\bfortaleza|\bcastle|fortress", castle),
    ("barracks", r"\bquartel|quarteis|barracks", barracks),
    ("gold_mine", r"\bminas?\b(?: de ouro)?|gold ?mine|\bmine\b", gold_mine),
    ("catapult", r"catapulta?", catapult), ("goal", r"\bgol\b|\btrave\b|goal ?post", goal),
    ("hoop", r"\bcesta de basquete|\btabela de basquete|basketball hoop|\bhoop\b", hoop),
    ("racket", r"\braquete|\bracket", racket), ("tyres", r"\bpneus?\b|\btyres?\b|\btires?\b", tyres),
    ("checkered_flag", r"bandeira (?:quadriculada|de chegada)|checkered flag|finish flag",
     checkered_flag),
    ("fruit_tree", r"macieira|laranjeira|arvore (?:de frut\w+|frutifera)|(?:apple|fruit) tree",
     fruit_tree),
    ("cactus", r"\bcacto|\bcactus|\bcacti", cactus),
    ("dead_tree", r"arvore (?:mort|sec)a|dead tree", dead_tree),
    ("palm", r"palmeira|coqueiro|\bpalm\b", palm), ("tree", r"arvore|\btree|carvalho", tree),
    ("stump", r"\btoco\b|tronco cortado|\bstump", stump),
    ("ore", r"minerio|\bjazida|\bore\b", ore), ("rock", r"\bpedra|rocha|\brocks?\b|\bstone", rock),
    ("flowers", r"\bflor(?:es)?\b|\bflowers?\b|^rosas?\b|\btulipas?\b|margaridas?\b|"
     r"\broses?\b|\btulips?\b",
     flowers),
    ("fence", r"\bcercas?\b|\bfence", fence),
    ("hay", r"\bfeno\b|\bpalha\b|\bhay\b", hay), ("pumpkin", r"abobora|pumpkin", pumpkin),
    ("corn", r"\bmilho|\bcorn\b", corn), ("tomato_plant", r"\btomate|\btomato", tomato_plant),
    ("carrot", r"\bcenoura|\bcarrot", carrot),
    ("watering_can", r"\bregador|watering can", watering_can),
    ("well", r"\bpoco\b|\bwell\b", well), ("scarecrow", r"espantalho|scarecrow", scarecrow),
    ("barn", r"celeiro|\bbarn\b|estabulo", barn),
    ("house", r"\bcasas?\b|cabana|\bhouse|\bhut\b|cottage", house),
    ("tent", r"\bbarraca|\btenda\b|\btent\b", tent), ("bed", r"\bcama\b|\bbed\b", bed),
    ("medkit", r"kit medico|primeiros socorros|medkit|first aid", medkit),
    ("tin", r"\blatas?\b|enlatad|\btin\b|\bcanned", tin), ("door", r"\bporta\b|\bportao|\bdoor", door),
    ("pillar", r"\bpilar|\bcoluna|\bpillar|\bcolumn", pillar),
    ("grave", r"tumulo|lapide|\bgrave|tombstone", grave), ("statue", r"\bestatua|\bstatue", statue),
    ("lever", r"alavanca|\blever", lever), ("portal", r"\bportal", portal),
    ("crystal", r"\bcrista(?:l|is)\b|\bcrystal", crystal),
    ("star", r"\bestrela|\bstar\b", star), ("candy", r"\bdoces?\b|\bbala\b|\bcand(?:y|ies)", candy),
    ("block", r"\bblocos?\b|\bblock", block),
]
