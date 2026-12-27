"""The fair, the beach, temples of the world and the traps of a dungeon.

Each builder faces +z. ``LANDMARKS`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np

from spriteforge.render.goods import loop, round_wall
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Colours = dict[str, str]
Builder = Callable[[Scene, random.Random], Colours]
ONE = np.eye(3)


def spin(count: int, radius: float, start: float = 0.0) -> list[tuple[float, Vec]]:
    """Angle and place of ``count`` points around the vertical axis."""
    return [(a, rot_y(a) @ vec(0, 0, radius)) for a in (360 * i / count + start for i in range(count))]


def cone(s: Scene, y0: float, y1: float, r: float, mats: tuple[str, ...], group: str,
         at: tuple[float, float] = (0, 0), layer: str = "roof") -> None:
    """A round roof in rows, whose colours take turns."""
    rows = max(8, int((y1 - y0) / 0.018))
    for i, t in enumerate(np.linspace(0, 1, rows)):
        wide = r * (1 - t) + 0.012
        row = int(i * 2 * len(mats) / rows)
        s.ellipsoid(vec(at[0], y0 + (y1 - y0) * t, at[1]), (wide, 0.022, wide), mats[row % len(mats)],
                    layer, group=f"{group}{row}", shade=(1, 0.35, 1))


# --- the fair ---------------------------------------------------------------------------------------
def carousel(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.02, 0.09, 0.40, 0.40, "main", "floor")
    round_wall(s, 0.09, 0.11, 0.37, 0.37, "wood", "deck")
    s.tube(vec(0, 0.10, 0), vec(0, 0.62, 0), 0.085, 0.085, "gold", "body", "mast")
    for i, (a, d) in enumerate(spin(6, 0.29, 15)):
        up = 0.27 + 0.05 * (i % 2)
        turn = rot_y(a + 90)
        coat = ("eye_white", "wood", "bone")[i % 3]
        s.tube(d + vec(0, 0.10, 0), d + vec(0, 0.64, 0), 0.011, 0.011, "gold", "body", f"pole{i}")
        c = d + vec(0, up, 0)
        s.ellipsoid(c, (0.040, 0.045, 0.085), coat, "body", turn, f"horse{i}")
        s.tube(c + turn @ vec(0, 0.02, 0.06), c + turn @ vec(0, 0.105, 0.105), 0.030, 0.026, coat,
               "body", f"horse{i}")
        s.ellipsoid(c + turn @ vec(0, 0.105, 0.130), (0.024, 0.026, 0.042), coat, "body", turn,
                    f"horse{i}")
        s.ellipsoid(c + vec(0, 0.040, 0), (0.044, 0.020, 0.040), "main", "body", turn, f"saddle{i}")
        for z in (-0.055, 0.055):
            s.tube(c + turn @ vec(0, -0.02, z), c + turn @ vec(0, -0.10, z * 1.5), 0.014, 0.011, coat,
                   "body", f"horse{i}")
    for i, (_a, d) in enumerate(spin(16, 0.40)):
        s.ellipsoid(d + vec(0, 0.635, 0), (0.078, 0.048, 0.078), "main" if i % 2 else "eye_white",
                    "roof", group=f"skirt{i}")
    cone(s, 0.66, 0.90, 0.42, ("main", "eye_white"), "roof")
    s.ellipsoid(vec(0, 0.94, 0), (0.040,) * 3, "gold", "roof", group="knob")
    return {"main": "#d8453f"}


def ferris_wheel(s: Scene, r: random.Random) -> Colours:
    hub = vec(0, 0.52, 0)
    for z in (-0.09, 0.09):
        for sign in (-1, 1):
            s.tube(vec(sign * 0.24, 0.02, z * 1.5), hub + vec(0, 0, z), 0.024, 0.018, "metal", "frame",
                   f"leg{sign}{z}")
        loop(s, hub + vec(0, 0, z * 0.55), 0.37, 0.014, "main", f"rim{z}")
    s.box(vec(0, 0.02, 0), (0.32, 0.02, 0.17), "stone", "frame", group="base")
    colours = ("main", "gold", "leaf", "sky")
    for i in range(8):
        a = np.pi * i / 4 + 0.2
        way = vec(np.sin(a), np.cos(a), 0)
        s.tube(hub, hub + way * 0.37, 0.009, 0.009, "metal", "wheel", f"spoke{i}")
        c = hub + way * 0.40 - vec(0, 0.055, 0)
        s.ellipsoid(c, (0.052, 0.038, 0.055), colours[i % 4], "cabins", group=f"cabin{i}")
        s.ellipsoid(c + vec(0, 0.062, 0), (0.056, 0.022, 0.060), colours[i % 4], "cabins",
                    group=f"top{i}")
        for sign in (-1, 1):
            s.tube(c + vec(sign * 0.040, 0, 0.02), c + vec(sign * 0.040, 0.062, 0.02), 0.007, 0.007,
                   "metal", "cabins", f"bar{i}")
    s.ellipsoid(hub, (0.050, 0.050, 0.10), "gold", "wheel", group="hub")
    return {"main": "#d8453f", "leaf": "#4fa85a", "sky": "#4a8fd8"}


def roller_coaster(s: Scene, r: random.Random) -> Colours:
    def way(t: float) -> Vec:
        return vec(-0.46 + 0.92 * t, 0.30 + 0.24 * np.cos(2 * np.pi * 1.5 * t) + 0.10 * (1 - t),
                   0.10 * np.sin(2 * np.pi * t))

    for t in np.linspace(0, 1, 13):
        top = way(float(t))
        for z in (-0.045, 0.045):
            s.tube(vec(top[0], 0, top[2] + z * 1.5), top + vec(0, 0, z), 0.011, 0.011, "wood", "frame",
                   f"post{t:.2f}")
        for y in np.arange(0.12, top[1] - 0.04, 0.13):
            s.tube(vec(top[0], y, top[2] - 0.05), vec(top[0], y, top[2] + 0.05), 0.008, 0.008, "wood",
                   "frame", f"bar{t:.2f}")
    for t in np.linspace(0, 1, 60):
        at = way(float(t))
        for z in (-0.045, 0.045):
            s.ellipsoid(at + vec(0, 0, z), (0.017,) * 3, "main", "rail", group=f"rail{z}")
        if round(t * 59) % 4 == 0:
            s.tube(at - vec(0, 0.008, 0.05), at + vec(0, -0.008, 0.05), 0.009, 0.009, "metal", "rail",
                   "tie")
    for i, on in enumerate((0.05, 0.13, 0.21)):  # three cars on the first slope
        at, ahead = way(on), way(on + 0.02) - way(on - 0.02)
        f = rot_z(float(np.degrees(np.arctan2(ahead[1], ahead[0]))))
        s.box(at + f @ vec(0, 0.045, 0), (0.040, 0.030, 0.052), "gold" if i == 2 else "sky", "cars", f,
              f"car{i}")
        s.ellipsoid(at + f @ vec(0, 0.095, 0.02), (0.022, 0.026, 0.022), "skin", "cars",
                    group=f"head{i}")
        s.ellipsoid(at + f @ vec(0, 0.108, 0.015), (0.024, 0.020, 0.024), "hair", "cars",
                    group=f"hair{i}")
    return {"main": "#d8453f", "sky": "#4a8fd8"}


def slide(s: Scene, r: random.Random) -> Colours:
    top = 0.46
    for x in (-0.09, 0.09):
        s.tube(vec(x, 0, -0.30), vec(x, top + 0.17, -0.18), 0.016, 0.016, "metal", "ladder", f"rail{x}")
        s.tube(vec(x, 0, -0.04), vec(x, top, -0.08), 0.016, 0.016, "metal", "ladder", f"leg{x}")
    for t in (0.18, 0.38, 0.58):
        s.tube(vec(-0.09, 0.63 * t, -0.30 + 0.12 * t), vec(0.09, 0.63 * t, -0.30 + 0.12 * t), 0.013,
               0.013, "metal", "ladder", f"step{t}")
    s.box(vec(0, top, -0.13), (0.10, 0.014, 0.075), "metal", "body", group="deck")
    for t in np.linspace(0, 1, 26):
        y = top * (1 - t) ** 1.25 + 0.045
        z = -0.06 + 0.50 * t
        s.ellipsoid(vec(0, y, z), (0.095, 0.016, 0.030), "main", "body", group="chute")
        for x in (-0.095, 0.095):
            s.ellipsoid(vec(x, y + 0.030, z), (0.015, 0.032, 0.026), "gold", "body", group=f"side{x}")
    return {"main": "#d8453f"}


def swing(s: Scene, r: random.Random) -> Colours:
    for x in (-0.40, 0.40):
        for z in (-0.17, 0.17):
            s.tube(vec(x, 0, z), vec(x * 0.94, 0.66, 0), 0.020, 0.018, "main", "frame", f"leg{x}{z}")
    s.tube(vec(-0.40, 0.66, 0), vec(0.40, 0.66, 0), 0.022, 0.022, "main", "frame", "bar")
    for x, z in ((-0.17, 0.05), (0.17, -0.04)):
        for side in (-0.065, 0.065):
            s.tube(vec(x + side, 0.65, 0), vec(x + side, 0.20, z), 0.008, 0.008, "metal", "seats",
                   f"chain{x}{side}")
        s.box(vec(x, 0.19, z), (0.085, 0.014, 0.045), "wood", "seats", rot_x(-z * 120), f"seat{x}")
    return {"main": "#4a8fd8"}


def seesaw(s: Scene, r: random.Random) -> Colours:
    f = rot_z(13)
    c = vec(0, 0.20, 0)
    for z in (-0.06, 0.06):
        for x in (-0.10, 0.10):
            s.tube(vec(x, 0, z), c + vec(0, -0.01, z), 0.022, 0.020, "metal", "frame", f"leg{x}{z}")
    s.tube(c - vec(0, 0, 0.09), c + vec(0, 0, 0.09), 0.026, 0.026, "gold", "frame", "axle")
    s.box(c + f @ vec(0, 0.03, 0), (0.45, 0.018, 0.055), "main", "body", f, "board")
    for sign in (-1, 1):
        s.box(c + f @ vec(sign * 0.38, 0.055, 0), (0.060, 0.012, 0.062), "gold", "body", f,
              f"seat{sign}")
        s.tube(c + f @ vec(sign * 0.28, 0.04, 0), c + f @ vec(sign * 0.28, 0.14, 0), 0.012, 0.012,
               "metal", "body", f"post{sign}")
        s.tube(c + f @ vec(sign * 0.28, 0.14, -0.05), c + f @ vec(sign * 0.28, 0.14, 0.05), 0.013, 0.013,
               "metal", "body", f"grip{sign}")
    return {"main": "#d8453f"}


# --- water and beach --------------------------------------------------------------------------------
def pool(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.035, 0), (0.46, 0.035, 0.32), "eye_white", "body", group="edge")
    s.box(vec(0, 0.050, 0), (0.40, 0.026, 0.26), "main", "body", group="water")
    waves = ((-0.22, -0.12), (0.05, 0.05), (0.22, -0.10), (-0.16, 0.14), (0.24, 0.16))
    for i, (x, z) in enumerate(waves):
        for t in np.linspace(-1, 1, 7):
            s.ellipsoid(vec(x + 0.055 * t, 0.076, z + 0.012 * np.sin(3 * t)), (0.014, 0.006, 0.010),
                        "glint", "water", group=f"wave{i}")
    for z in (0.02, 0.12):
        s.tube(vec(0.40, 0.06, z), vec(0.40, 0.18, z), 0.012, 0.012, "metal", "ladder", f"a{z}")
        s.tube(vec(0.40, 0.18, z), vec(0.45, 0.07, z), 0.012, 0.012, "metal", "ladder", f"b{z}")
    s.box(vec(-0.36, 0.15, 0), (0.12, 0.012, 0.055), "gold", "board", group="board")
    s.box(vec(-0.44, 0.10, 0), (0.030, 0.05, 0.050), "metal", "board", group="foot")
    return {"main": "#3fa8dc", "glint": "#bfe8f8"}


def canoe(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 27):
        wide = 0.115 * (1 - abs(t) ** 2.4) + 0.012
        lift = 0.10 * abs(t) ** 3
        s.ellipsoid(vec(0, 0.085 + lift, 0.46 * t), (wide, 0.075, 0.032), "main", "body", group="hull",
                    shade=(1, 0.5, 0.2))
        if abs(t) < 0.86:
            s.ellipsoid(vec(0, 0.142 + lift, 0.46 * t), (wide * 0.78, 0.022, 0.030), "dark", "body",
                        group="inside")
        for sign in (-1, 1):
            s.ellipsoid(vec(sign * wide * 0.94, 0.150 + lift, 0.46 * t), (0.016, 0.016, 0.026), "gold",
                        "body", group=f"edge{sign}")
    for z in (-0.18, 0.16):
        s.box(vec(0, 0.155, z), (0.095, 0.012, 0.028), "gold", "body", group=f"seat{z}")
    s.tube(vec(-0.17, 0.19, -0.18), vec(0.14, 0.18, 0.20), 0.012, 0.012, "wood", "oar", "oar")
    s.ellipsoid(vec(0.17, 0.178, 0.24), (0.034, 0.012, 0.062), "wood", "oar", rot_y(38), "blade")
    return {"main": "#a8552f", "dark": "#5a2f24"}


def life_ring(s: Scene, r: random.Random) -> Colours:
    c, f = vec(0, 0.32, 0), rot_x(-8)
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 48, endpoint=False)):
        s.ellipsoid(c + f @ vec(0.225 * np.sin(a), 0.225 * np.cos(a), 0), (0.078, 0.078, 0.066),
                    "main" if (i // 6) % 2 else "eye_white", "body", f, f"ring{i // 6}")
    for k in range(4):
        b = np.pi / 2 * k + 0.4
        s.ellipsoid(c + f @ vec(0.315 * np.sin(b), 0.315 * np.cos(b), 0), (0.020,) * 3, "bone", "body",
                    group=f"rope{k}")
    return {"main": "#e0453a"}


def sand_castle(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.02, 0), (0.44, 0.055, 0.36), "main", "body", group="ground", shade=(1, 0.5, 1))
    s.box(vec(0, 0.15, 0), (0.22, 0.12, 0.17), "main", "body", group="wall")
    for tooth in np.linspace(-0.17, 0.17, 5):
        s.box(vec(tooth, 0.285, 0.15), (0.022, 0.024, 0.022), "main", "body", group="wall")
    for i, (x, z) in enumerate(((-0.24, 0.17), (0.24, 0.17), (-0.24, -0.17), (0.24, -0.17))):
        round_wall(s, 0.03, 0.31, 0.105, 0.080, "main", f"tower{i}", (x, z))
        for _a, d in spin(5, 0.066, 20):
            s.box(vec(x, 0.335, z) + d, (0.020, 0.024, 0.020), "main", "body", group=f"tower{i}")
    round_wall(s, 0.25, 0.46, 0.110, 0.085, "main", "keep")
    cone(s, 0.46, 0.60, 0.115, ("main",), "tip")
    s.tube(vec(0, 0.58, 0), vec(0, 0.74, 0), 0.009, 0.008, "wood", "flag", "pole")
    s.box(vec(0.055, 0.70, 0), (0.052, 0.034, 0.008), "cape", "flag", group="cloth")
    s.ellipsoid(vec(0, 0.10, 0.175), (0.052, 0.085, 0.014), "dark", "body", group="gate")
    s.ellipsoid(vec(0.33, 0.075, 0.27), (0.040, 0.028, 0.030), "shell", "body", group="shell")
    return {"main": "#e2bd72", "dark": "#7a5636", "shell": "#f2b0a8", "cape": "#d8453f"}


# --- temples and houses of the world ----------------------------------------------------------------
def obelisk(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.045, 0), (0.20, 0.045, 0.20), "main", "base", group="step")
    s.box(vec(0, 0.115, 0), (0.145, 0.035, 0.145), "main", "base", group="plinth")
    for t in np.linspace(0, 1, 24):
        w = 0.100 - 0.030 * t
        s.box(vec(0, 0.17 + 0.66 * t, 0), (w, 0.022, w), "main", "body", group="shaft")
    for t in np.linspace(0, 1, 8):
        w = 0.070 * (1 - t) + 0.006
        s.box(vec(0, 0.86 + 0.085 * t, 0), (w, 0.010, w), "gold", "body", group="tip")
    for i, y in enumerate(np.linspace(0.24, 0.76, 6)):  # carved signs on two sides
        w = 0.100 - 0.030 * (y - 0.17) / 0.66
        for f in (ONE, rot_y(90), rot_y(-90)):
            if i % 3 == 0:
                s.ellipsoid(f @ vec(0, y, w), (0.030, 0.026, 0.008), "dark", "body", f, f"sign{i}")
            else:
                s.box(f @ vec(0.016 * (-1) ** i, y, w), (0.024, 0.009, 0.006), "dark", "body", f,
                      f"sign{i}")
                s.box(f @ vec(-0.016 * (-1) ** i, y - 0.025, w), (0.009, 0.022, 0.006), "dark", "body",
                      f, f"sign{i}")
    return {"main": "#d8b878", "dark": "#86603a"}


def sphinx(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.040, 0), (0.22, 0.040, 0.46), "stone", "base")
    for t in np.linspace(-1, 1, 9):
        s.ellipsoid(vec(0, 0.20 + 0.012 * t, -0.12 + 0.22 * t), (0.135, 0.120, 0.12), "main", "body",
                    group="trunk")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.125, 0.175, -0.28), (0.070, 0.105, 0.125), "main", "body",
                    group=f"thigh{sign}")
        s.tube(vec(sign * 0.105, 0.125, 0.06), vec(sign * 0.105, 0.110, 0.40), 0.050, 0.046, "main",
               "body", f"paw{sign}")
    head = vec(0, 0.470, 0.140)
    s.tube(vec(0, 0.24, 0.08), head, 0.110, 0.080, "main", "body", "neck")
    for i, t in enumerate(np.linspace(0, 1, 9)):  # the striped cloth of a king
        w = 0.125 + 0.075 * t ** 0.8
        s.ellipsoid(vec(0, 0.560 - 0.27 * t, 0.095), (w, 0.024, 0.082), "gold" if i % 2 else "blue",
                    "head", group=f"cloth{i}")
    s.ellipsoid(vec(0, 0.560, 0.115), (0.122, 0.070, 0.105), "gold", "head", group="crown")
    s.ellipsoid(head + vec(0, 0, 0.045), (0.088, 0.105, 0.085), "main", "head", group="face")
    for sign in (-1, 1):
        s.ellipsoid(head + vec(sign * 0.036, 0.020, 0.122), (0.021, 0.013, 0.010), "outline", "head",
                    group=f"eye{sign}")
    s.ellipsoid(head + vec(0, -0.010, 0.130), (0.013, 0.028, 0.016), "main", "head", group="nose")
    s.tube(head + vec(0, -0.090, 0.100), head + vec(0, -0.165, 0.105), 0.019, 0.014, "blue", "head",
           "beard")
    s.tube(vec(0, 0.605, 0.200), vec(0, 0.660, 0.215), 0.017, 0.010, "gold", "head", "snake")
    return {"main": "#dcb870", "stone": "#b98f58", "blue": "#3a5fa8"}


def _curved_roof(s: Scene, y: float, wide: float, deep: float, high: float, mat: str, name: str) -> None:
    """A roof whose corners turn up."""
    for t in np.linspace(0, 1, 9):
        w, d = wide * (1 - 0.68 * t ** 0.7), deep * (1 - 0.68 * t ** 0.7)
        s.box(vec(0, y + high * t, 0), (w, 0.016, d), mat, "roof", group=f"{name}{int(t * 3)}")
    for sx in (-1, 1):
        for sz in (-1, 1):
            a = vec(sx * wide * 0.86, y + 0.012, sz * deep * 0.86)
            s.tube(a, vec(sx * (wide + 0.045), y + 0.062, sz * (deep + 0.045)), 0.022, 0.010, mat,
                   "roof", f"{name}c{sx}{sz}")


def pagoda(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.030, 0), (0.34, 0.030, 0.34), "stone", "base")
    y = 0.06
    for i, w in enumerate((0.210, 0.165, 0.120)):
        s.box(vec(0, y + 0.080, 0), (w, 0.080, w), "eye_white", "body", group=f"wall{i}")
        for f in (ONE, rot_y(90), rot_y(-90)):
            for post in (-1, 0, 1):
                s.box(f @ vec(post * w * 0.96, y + 0.080, w), (0.014, 0.080, 0.010), "main", "body", f,
                      f"post{i}{post}")
            for x in (-0.48, 0.48):
                s.box(f @ vec(x * w, y + 0.080, w), (w * 0.24, 0.044, 0.007), "glow", "body", f,
                      f"window{i}{x}")
        _curved_roof(s, y + 0.165, w + 0.115, w + 0.115, 0.075, "main", f"roof{i}")
        y += 0.235
    s.tube(vec(0, y, 0), vec(0, y + 0.19, 0), 0.013, 0.008, "gold", "roof", "spire")
    for k in range(3):
        s.ellipsoid(vec(0, y + 0.050 + 0.040 * k, 0), (0.036 - 0.007 * k, 0.010, 0.036 - 0.007 * k),
                    "gold", "roof", group=f"ring{k}")
    return {"main": "#c8403a", "glow": "#ffd98a", "stone": "#8d8f9c"}


def torii(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.29, 0.025, 0), (0.075, 0.035, 0.075), "stone", "base",
                    group=f"foot{sign}")
        s.tube(vec(sign * 0.29, 0.03, 0), vec(sign * 0.25, 0.66, 0), 0.040, 0.034, "main", "body",
               f"post{sign}")
        s.tube(vec(sign * 0.29, 0.03, 0), vec(sign * 0.284, 0.12, 0), 0.046, 0.045, "outline", "body",
               f"shoe{sign}")
    s.box(vec(0, 0.53, 0), (0.36, 0.024, 0.026), "main", "body", group="tie")
    s.box(vec(0, 0.605, 0), (0.030, 0.050, 0.020), "gold", "body", group="plate")
    for t in np.linspace(-1, 1, 25):
        lift = 0.055 * abs(t) ** 2.6
        s.box(vec(0.46 * t, 0.680 + lift, 0), (0.024, 0.026, 0.040), "main", "body", group="beam")
        s.box(vec(0.48 * t, 0.725 + lift, 0), (0.024, 0.018, 0.054), "outline", "body", group="cap")
    return {"main": "#d8432e", "stone": "#8d8f9c"}


def oca(s: Scene, r: random.Random) -> Colours:
    for i, t in enumerate(np.linspace(0, 1, 26)):  # straw in rows down to the ground
        w = (1 - t ** 2.3) ** 0.5
        s.ellipsoid(vec(0, 0.02 + 0.50 * t, 0), (0.40 * w + 0.02, 0.030, 0.30 * w + 0.02), "main",
                    "body", group=f"row{i // 5}", shade=(1, 0.5, 1))
    for i, x in enumerate(np.linspace(-0.33, 0.33, 12)):  # loose straw at the foot
        z = 0.31 * (1 - (x / 0.42) ** 2) ** 0.5
        s.tube(vec(x, 0.09, z * 0.97), vec(x * 1.04, 0.0, z * 1.06), 0.020, 0.008, "main", "body",
               f"tuft{i % 3}")
    s.ellipsoid(vec(0, 0.10, 0.290), (0.082, 0.150, 0.036), "outline", "door", group="door")
    for sign in (-1, 1):
        s.tube(vec(sign * 0.088, 0, 0.325), vec(sign * 0.070, 0.225, 0.270), 0.016, 0.014, "wood",
               "door", f"post{sign}")
        s.tube(vec(sign * 0.05, 0.49, 0), vec(-sign * 0.07, 0.62, 0), 0.014, 0.010, "wood", "body",
               f"cross{sign}")
    s.tube(vec(-0.085, 0.225, 0.275), vec(0.085, 0.225, 0.275), 0.016, 0.016, "wood", "door", "lintel")
    return {"main": "#cfa24e"}


def tree_house(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0, 0), vec(0, 0.58, -0.05), 0.100, 0.070, "wood", "trunk")
    for a in (20, 140, 260):
        s.tube(vec(0, 0.10, 0), rot_y(a) @ vec(0, 0, 0.19), 0.055, 0.020, "wood", "trunk", f"root{a}")
    for x, y, z, w in ((-0.22, 0.80, -0.12, 0.20), (0.20, 0.84, -0.14, 0.21), (0, 0.97, -0.10, 0.21),
                       (-0.06, 0.76, -0.24, 0.20)):
        s.ellipsoid(vec(x, y, z), (w, w * 0.78, w * 0.9), "leaf", "leaves", group=f"l{x}")
    s.box(vec(0, 0.400, 0.09), (0.26, 0.016, 0.19), "main", "house", group="floor")
    s.box(vec(0.03, 0.515, 0.07), (0.17, 0.10, 0.13), "main", "house", group="wall")
    for sign in (-1, 1):
        f = rot_z(-sign * 38)
        s.box(vec(0.03 + sign * 0.095, 0.690, 0.07), (0.145, 0.016, 0.165), "cape", "house", f,
              f"roof{sign}")
    s.ellipsoid(vec(0.03, 0.635, 0.195), (0.110, 0.080, 0.010), "main", "house", group="gable")
    s.box(vec(0.09, 0.490, 0.202), (0.042, 0.075, 0.006), "outline", "house", group="door")
    s.box(vec(-0.06, 0.530, 0.202), (0.036, 0.036, 0.006), "flame_core", "house", group="window")
    for x in np.linspace(-0.25, 0.25, 6):
        s.tube(vec(x, 0.41, 0.27), vec(x, 0.485, 0.27), 0.009, 0.009, "wood", "house", f"rail{x:.2f}")
    s.tube(vec(-0.26, 0.485, 0.27), vec(0.26, 0.485, 0.27), 0.010, 0.010, "wood", "house", "hand")
    for x in (-0.19, -0.09):
        s.tube(vec(x, 0.0, 0.34), vec(x, 0.40, 0.29), 0.011, 0.011, "bone", "ladder", f"side{x}")
    for y in (0.07, 0.15, 0.23, 0.31):
        s.tube(vec(-0.19, y, 0.335 - y * 0.12), vec(-0.09, y, 0.335 - y * 0.12), 0.010, 0.010, "bone",
               "ladder", f"step{y}")
    return {"main": "#b07a44", "leaf": "#4f9440", "cape": "#b8483a"}


def water_mill(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0.10, 0.17, 0), (0.24, 0.17, 0.20), "stone", "body", group="wall")
    s.box(vec(0.10, 0.40, 0), (0.235, 0.075, 0.195), "eye_white", "body", group="upper")
    for z in np.linspace(-0.23, 0.23, 9):
        y = 0.64 - 0.75 * abs(z)
        s.box(vec(0.10, y, z), (0.285, 0.022, 0.038), "main", "roof",
              rot_x(37 if z > 0 else -37 if z < 0 else 0), f"row{int(abs(z) * 14)}")
    for sign in (-1, 1):
        s.ellipsoid(vec(0.10 + sign * 0.23, 0.50, 0), (0.012, 0.11, 0.15), "eye_white", "body",
                    group=f"gable{sign}")
    s.box(vec(0.16, 0.13, 0.202), (0.055, 0.115, 0.008), "wood", "body", group="door")
    s.box(vec(0.01, 0.39, 0.200), (0.036, 0.036, 0.008), "glow", "body", group="window")
    c = vec(-0.21, 0.24, 0)
    for x in (-0.045, 0.045):
        loop(s, c + vec(x, 0, 0), 0.225, 0.017, "wood", f"rim{x}", rot_y(90), "wheel")
    for i in range(10):
        a = 2 * np.pi * i / 10
        way = vec(0, np.cos(a), np.sin(a))
        s.tube(c, c + way * 0.225, 0.013, 0.013, "wood", "wheel", "spoke")
        s.box(c + way * 0.245, (0.052, 0.012, 0.036), "leather", "wheel",
              rot_x(-float(np.degrees(a))), f"paddle{i}")
    s.ellipsoid(c, (0.075, 0.036, 0.036), "metal", "wheel", group="hub")
    s.box(vec(-0.22, 0.012, 0.02), (0.13, 0.012, 0.36), "water", "stream")
    for t in np.linspace(0, 1, 8):
        s.ellipsoid(vec(-0.21, 0.50 - 0.02 * t, -0.30 + 0.24 * t), (0.050, 0.016, 0.024), "water",
                    "stream", group="fall")
    return {"main": "#a8553a", "stone": "#8d8f9c", "glow": "#ffd98a", "water": "#4aa8e0"}


def altar(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.030, 0), (0.42, 0.030, 0.27), "stone", "base", group="step")
    s.box(vec(0, 0.165, 0), (0.29, 0.105, 0.145), "stone", "body", group="block")
    s.box(vec(0, 0.290, 0), (0.34, 0.026, 0.185), "stone", "body", group="top")
    s.box(vec(0, 0.310, 0), (0.120, 0.012, 0.192), "main", "cloth", group="cloth")
    s.box(vec(0, 0.225, 0.192), (0.120, 0.090, 0.008), "main", "cloth", group="fall")
    s.ellipsoid(vec(0, 0.225, 0.202), (0.046, 0.046, 0.008), "gold", "cloth", group="sign")
    s.tube(vec(0, 0.32, 0), vec(0, 0.40, 0), 0.045, 0.016, "gold", "cup", "stem")
    for t in np.linspace(0, 1, 6):
        s.ellipsoid(vec(0, 0.41 + 0.075 * t, 0), (0.034 + 0.034 * t, 0.014, 0.034 + 0.034 * t), "gold",
                    "cup", group="cup")
    for sign in (-1, 1):
        for x, high in ((0.20, 0.13), (0.27, 0.09)):
            at = vec(sign * x, 0.315, 0.04)
            s.tube(at, at + vec(0, high, 0), 0.024, 0.022, "bone", "candles", f"wax{sign}{x}")
            s.tube(at + vec(0, high + 0.012, 0), at + vec(0, high + 0.075, 0), 0.018, 0.004, "flame",
                   "candles", f"fire{sign}{x}")
            s.ellipsoid(at + vec(0, high + 0.022, 0.006), (0.010, 0.018, 0.012), "flame_core", "candles",
                        group=f"core{sign}{x}")
    return {"main": "#a8323c", "stone": "#7d8194"}


# --- rest and traps ---------------------------------------------------------------------------------
def sleeping_bag(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 16):
        w = 0.165 - 0.045 * t
        s.ellipsoid(vec(0, 0.070, 0.16 - 0.58 * t + 0.10), (w, 0.070 - 0.012 * t, 0.055), "main", "body",
                    group=f"quilt{int(t * 5)}")
    s.ellipsoid(vec(0, 0.050, 0.36), (0.185, 0.055, 0.13), "inside", "body", group="hood")
    s.ellipsoid(vec(0, 0.085, 0.36), (0.115, 0.045, 0.075), "eye_white", "body", group="pillow")
    s.box(vec(0, 0.118, 0.225), (0.150, 0.018, 0.040), "inside", "body", rot_x(8), "fold")
    for t in np.linspace(0, 1, 14):
        s.ellipsoid(vec(0.120 - 0.03 * t, 0.112 - 0.012 * t, 0.17 - 0.50 * t), (0.008, 0.008, 0.012),
                    "gold", "body", group="zip")
    return {"main": "#3f7fc4", "inside": "#e8944a"}


def hammock(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.tube(vec(sign * 0.45, 0, 0), vec(sign * 0.45, 0.60, 0), 0.040, 0.034, "wood", "posts",
               f"post{sign}")
        s.ellipsoid(vec(sign * 0.45, 0.46, 0), (0.047, 0.022, 0.047), "bone", "posts",
                    group=f"knot{sign}")
        for z in (-0.13, 0, 0.13):
            s.tube(vec(sign * 0.44, 0.46, 0), vec(sign * 0.31, 0.345, z), 0.008, 0.008, "bone", "ropes",
                   f"rope{sign}{z}")
    for i, x in enumerate(np.linspace(-1, 1, 24)):
        sag = 0.350 - 0.19 * (1 - x * x)
        for z in np.linspace(-1, 1, 5):
            s.ellipsoid(vec(0.31 * x, sag + 0.045 * z * z, 0.145 * z), (0.020, 0.016, 0.042),
                        "main" if (i // 3) % 2 else "eye_white", "cloth", group=f"band{i // 3}")
    return {"main": "#d8453f"}


def guillotine(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.030, 0), (0.26, 0.030, 0.24), "main", "base")
    for x in (-0.15, 0.15):
        s.box(vec(x, 0.47, 0), (0.026, 0.42, 0.030), "main", "frame", group=f"post{x}")
        s.tube(vec(x, 0.06, 0.20), vec(x, 0.30, 0.02), 0.018, 0.018, "main", "frame", f"brace{x}")
    s.box(vec(0, 0.905, 0), (0.20, 0.030, 0.038), "main", "frame", group="beam")
    for x in np.linspace(-0.118, 0.118, 14):  # the blade slants
        low = 0.66 + 0.35 * (x + 0.118)
        s.box(vec(x, (low + 0.82) / 2, 0), (0.011, (0.82 - low) / 2, 0.009), "metal", "blade",
              group="blade")
        s.box(vec(x, low + 0.008, 0.003), (0.011, 0.014, 0.010), "eye_white", "blade", group="edge")
    s.box(vec(0, 0.835, 0), (0.125, 0.030, 0.024), "gunmetal", "blade", group="weight")
    s.tube(vec(0, 0.86, 0), vec(0, 0.93, 0), 0.010, 0.010, "bone", "blade", "rope")
    for y, z in ((0.19, "low"), (0.31, "high")):
        s.box(vec(0, y, 0), (0.125, 0.055, 0.022), "leather", "stock", group=z)
    s.ellipsoid(vec(0, 0.250, 0.018), (0.042, 0.042, 0.012), "outline", "stock", group="hole")
    s.box(vec(0, 0.16, 0.0), (0.09, 0.012, 0.21), "leather", "stock", group="bench")
    return {"main": "#7a4a2e", "metal": "#b4c0d0"}


def saw_blade(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.36, 0)
    s.ellipsoid(c, (0.265, 0.265, 0.020), "main", "body", group="disc")
    for i in range(16):
        f = rot_z(360 / 16 * i)
        s.tube(c + f @ vec(0, 0.235, 0), c + f @ vec(0.045, 0.335, 0), 0.050, 0.006, "main", "body",
               f"tooth{i % 2}", flat=0.35)
    s.ellipsoid(c, (0.165, 0.165, 0.027), "gunmetal", "body", group="ring")
    s.ellipsoid(c, (0.140, 0.140, 0.032), "main", "body", group="inner")
    s.ellipsoid(c, (0.050, 0.050, 0.045), "cape", "body", group="hub")
    s.ellipsoid(c + vec(0, 0, 0.03), (0.020, 0.020, 0.025), "gold", "body", group="bolt")
    return {"main": "#b4bfce", "cape": "#c8403a"}


def lava_pit(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.030, 0), (0.42, 0.035, 0.32), "main", "body", group="lava", shade=(1, 0.3, 1))
    for i, (_a, d) in enumerate(spin(15, 1.0)):
        size = 0.062 + 0.018 * ((i * 7) % 4) / 3
        s.ellipsoid(vec(d[0] * 0.43, 0.040, d[2] * 0.33), (size, size * 0.85, size), "stone", "rim",
                    group=f"rock{i}")
    for i, (x, z, w) in enumerate(((-0.17, 0.03, 0.095), (0.13, -0.10, 0.080), (0.17, 0.12, 0.070),
                                   (-0.05, 0.18, 0.055), (-0.08, -0.17, 0.060))):
        s.ellipsoid(vec(x, 0.058, z), (w, 0.010, w * 0.55), "flame_core", "body", group=f"hot{i}")
    for x, z, w in ((0.02, 0.02, 0.055), (0.24, -0.02, 0.036), (-0.24, 0.12, 0.034)):
        s.ellipsoid(vec(x, 0.075, z), (w, w * 0.9, w), "main", "body", group=f"bubble{x}")
        s.ellipsoid(vec(x - 0.012, 0.075 + w * 0.6, z + w * 0.4), (w * 0.3,) * 3, "flame_core", "body",
                    group=f"shine{x}")
    return {"main": "#e8502a", "stone": "#4f4a58", "flame_core": "#ffc84a"}


def laser_gate(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.box(vec(sign * 0.34, 0.34, 0), (0.065, 0.34, 0.085), "gunmetal", "frame", group=f"post{sign}")
        s.box(vec(sign * 0.34, 0.71, 0), (0.080, 0.030, 0.100), "metal", "frame", group=f"cap{sign}")
        s.box(vec(sign * 0.34, 0.02, 0), (0.085, 0.025, 0.105), "metal", "frame", group=f"foot{sign}")
        s.ellipsoid(vec(sign * 0.34, 0.755, 0), (0.030, 0.026, 0.030), "main", "frame",
                    group=f"lamp{sign}")
        for y in (0.13, 0.26, 0.39, 0.52, 0.62):
            s.ellipsoid(vec(sign * 0.272, y, 0), (0.022, 0.030, 0.034), "metal", "frame",
                        group=f"eye{sign}{y}")
    for y in (0.13, 0.26, 0.39, 0.52, 0.62):
        s.tube(vec(-0.27, y, 0), vec(0.27, y, 0), 0.020, 0.020, "main", "beams", f"beam{y}")
        s.tube(vec(-0.27, y + 0.003, 0.014), vec(0.27, y + 0.003, 0.014), 0.009, 0.009, "eye_white",
               "beams", f"core{y}")
    return {"main": "#ff3b4a"}


LANDMARKS: list[tuple[str, str, float, Builder]] = [
    ("carousel", r"carross?el|carousel|merry.?go.?round", 0, carousel),
    ("ferris_wheel", r"roda.?gigante|ferris wheel", 24, ferris_wheel),
    ("roller_coaster", r"montanha.?russa|roller ?coaster", 10, roller_coaster),
    ("slide", r"escorregador|tobogan|playground slide|\bslide\b", -52, slide),
    ("swing", r"\bbalancos?\b|swing set|\bswings?\b", 26, swing),
    ("seesaw", r"gangorra|see.?saw", 20, seesaw),
    ("pool", r"piscina|swimming pool", 24, pool), ("canoe", r"\bcanoa|caiaque|canoe|kayak", -58, canoe),
    ("life_ring", r"\bboias?\b|salva.?vidas|life ?(?:ring|buoy)", 18, life_ring),
    ("sand_castle", r"castelos? de areia|sand ?castle", 20, sand_castle),
    ("obelisk", r"obelisco|obelisk", 28, obelisk), ("sphinx", r"esfinge|sphinx", 42, sphinx),
    ("pagoda", r"pagode|pagoda", 30, pagoda),
    ("torii", r"\btorii|portal japones|shrine gate", 18, torii),
    ("oca", r"\bocas?\b|maloca|palhoca|straw hut|native hut", 14, oca),
    ("tree_house", r"casas? (?:na|da|de) arvore|tree ?house", 18, tree_house),
    ("water_mill", r"moinhos? d[e']? ?agua|azenha|water ?mill", 30, water_mill),
    ("altar", r"\baltar", 20, altar), ("sleeping_bag", r"saco de dormir|sleeping bag", 40, sleeping_bag),
    ("hammock", r"\bredes? (?:de dormir|de descanso)|\bhammock", 16, hammock),
    ("guillotine", r"guilhotina|guillotine", 30, guillotine),
    ("saw_blade", r"serra circular|disco de serra|\bsaw ?blade|circular saw", 24, saw_blade),
    ("lava_pit", r"\blava\b|poco de magma|\bmagma\b", 0, lava_pit),
    ("laser_gate", r"(?:porta|portao|barreira|grade|cerca) (?:de )?laser|laser (?:gate|door|fence)", 18,
     laser_gate),
]
