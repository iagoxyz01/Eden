"""The laboratory, the building site and large vehicles.

Each builder faces +z. ``MACHINERY`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random
from itertools import pairwise

import numpy as np

from spriteforge.render.goods import loop, round_wall
from spriteforge.render.landmarks import Builder, Colours
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

ONE = np.eye(3)


def wheels(s: Scene, x: float, r: float, *at: float, wide: float = 0.04) -> None:
    for sign in (-1, 1):
        for z in at:
            c = vec(sign * x, r, z)
            s.ellipsoid(c, (wide, r, r), "tyre", "wheels", group=f"w{sign}{z}")
            s.ellipsoid(c + vec(sign * wide * 0.5, 0, 0), (wide * 0.7, r * 0.5, r * 0.5), "metal",
                        "wheels", group=f"h{sign}{z}")


def tracks(s: Scene, x: float, long: float, r: float) -> None:
    for sign in (-1, 1):
        for i, z in enumerate(np.linspace(-long, long, 11)):
            s.ellipsoid(vec(sign * x, r, z), (0.055, r, r * 0.95), "tyre", "tracks", group=f"t{sign}")
            if i % 2 == 0:
                s.ellipsoid(vec(sign * (x + 0.03), r, z), (0.035, r * 0.55, r * 0.55), "metal", "tracks",
                            group=f"h{sign}{i}")


def cab(s: Scene, c: Vec, half: tuple[float, float, float], mat: str = "main") -> None:
    """A driver's cabin with glass on every side."""
    x, y, z = half
    s.box(c, half, mat, "cab", group="cab")
    s.box(c + vec(0, y * 0.25, z), (x * 0.82, y * 0.52, 0.008), "glass", "cab", group="front")
    s.box(c + vec(0, y * 0.25, -z), (x * 0.82, y * 0.52, 0.008), "glass", "cab", group="back")
    for sign in (-1, 1):
        s.box(c + vec(sign * x, y * 0.25, 0), (0.008, y * 0.52, z * 0.76), "glass", "cab",
              group=f"side{sign}")
    s.box(c + vec(0, y + 0.012, 0), (x * 1.08, 0.014, z * 1.08), mat, "cab", group="roof")


# --- the laboratory ---------------------------------------------------------------------------------
def conveyor(s: Scene, r: random.Random) -> Colours:
    for x in (-0.36, 0.0, 0.36):
        for z in (-0.12, 0.12):
            s.box(vec(x, 0.09, z), (0.018, 0.09, 0.018), "metal", "legs", group=f"leg{x}{z}")
    for i, x in enumerate(np.linspace(-0.44, 0.44, 23)):
        s.box(vec(x, 0.215, 0), (0.021, 0.034, 0.125), "tyre" if i % 3 else "gunmetal", "belt",
              group=f"belt{i % 3 == 0}")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.45, 0.215, 0), (0.034, 0.034, 0.125), "gunmetal", "belt",
                    group=f"roll{sign}")
        s.box(vec(0, 0.215, sign * 0.140), (0.46, 0.028, 0.014), "main", "rails", group=f"rail{sign}")
    for x, w in ((-0.24, 0.070), (0.12, 0.085)):
        s.box(vec(x, 0.250 + w, 0), (w, w, w), "crate", "load", rot_y(12), f"box{x}")
        s.box(vec(x, 0.250 + w, 0), (w * 0.2, w * 1.03, w * 1.03), "gold", "load", rot_y(12),
              f"tape{x}")
    return {"main": "#e8b030", "crate": "#b8864e"}


def elevator(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.41, 0), (0.28, 0.41, 0.09), "metal", "body", group="frame")
    s.box(vec(0, 0.35, 0.086), (0.205, 0.33, 0.010), "gunmetal", "body", group="hole")
    for sign in (-1, 1):
        s.box(vec(sign * 0.101, 0.35, 0.096), (0.096, 0.325, 0.010), "main", "body", group=f"door{sign}")
        s.box(vec(sign * 0.101, 0.40, 0.106), (0.055, 0.20, 0.004), "shine", "body",
              group=f"panel{sign}")
    s.box(vec(0, 0.755, 0.092), (0.085, 0.034, 0.010), "outline", "body", group="screen")
    s.tube(vec(0, 0.740, 0.105), vec(0, 0.775, 0.105), 0.022, 0.004, "flame", "body", "arrow")
    s.box(vec(0.243, 0.38, 0.094), (0.020, 0.050, 0.010), "gunmetal", "body", group="plate")
    for y, mat in ((0.400, "leaf"), (0.360, "flame")):
        s.ellipsoid(vec(0.243, y, 0.106), (0.011, 0.011, 0.007), mat, "body", group=f"button{y}")
    return {"main": "#9fb0c4", "shine": "#c4d2e0", "metal": "#6d7688", "leaf": "#5fd06a"}


def security_camera(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.46, -0.26), (0.085, 0.11, 0.022), "metal", "mount", group="plate")
    s.tube(vec(0, 0.46, -0.24), vec(0, 0.50, -0.10), 0.028, 0.028, "metal", "mount", "arm")
    s.ellipsoid(vec(0, 0.50, -0.10), (0.042,) * 3, "gunmetal", "mount", group="joint")
    f = rot_x(16)
    c = vec(0, 0.40, 0.05)
    s.box(c, (0.095, 0.082, 0.205), "main", "body", f, "case")
    s.box(c + f @ vec(0, 0.094, 0.030), (0.110, 0.012, 0.235), "main", "body", f, "hood")
    s.box(c + f @ vec(0, 0, 0.207), (0.082, 0.070, 0.008), "gunmetal", "body", f, "face")
    s.ellipsoid(c + f @ vec(0, 0, 0.215), (0.058, 0.058, 0.030), "outline", "body", f, "lens")
    s.ellipsoid(c + f @ vec(0, 0, 0.232), (0.036, 0.036, 0.020), "glass", "body", f, "glass")
    s.ellipsoid(c + f @ vec(0.060, 0.048, 0.216), (0.014, 0.014, 0.010), "flame", "body", f, "light")
    s.box(c + f @ vec(0.096, -0.02, -0.05), (0.004, 0.020, 0.10), "blue", "body", f, "stripe")
    return {"main": "#e4e8ee", "glass": "#5ab4e8", "flame": "#ff3b3b", "blue": "#3a68c4"}


def server_rack(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.42, 0), (0.21, 0.42, 0.20), "main", "body", group="case")
    for i, y in enumerate(np.linspace(0.10, 0.76, 7)):
        s.box(vec(0, y, 0.202), (0.180, 0.038, 0.010), "gunmetal", "body", group=f"unit{i % 2}")
        for j, x in enumerate((-0.14, -0.105, -0.07)):
            s.ellipsoid(vec(x, y, 0.214), (0.012, 0.012, 0.007), ("leaf", "glow", "flame")[(i + j) % 3],
                        "body", group=f"lamp{i}{j}")
        for x in np.linspace(0.02, 0.15, 6):
            s.box(vec(x, y, 0.213), (0.007, 0.022, 0.003), "outline", "body", group="vent")
    s.box(vec(0, 0.85, 0), (0.22, 0.014, 0.21), "metal", "body", group="lid")
    return {"main": "#3f4658", "leaf": "#5fe07a", "glow": "#58c8f8", "flame": "#ff9a3a"}


def control_panel(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.13, -0.03), (0.36, 0.13, 0.14), "main", "body", group="base")
    f = rot_x(38)
    c = vec(0, 0.31, 0.03)
    s.box(c, (0.40, 0.026, 0.165), "metal", "body", f, "desk")
    for i, x in enumerate(np.linspace(-0.33, -0.09, 4)):
        for j, z in enumerate((-0.06, 0.02, 0.10)):
            mat = ("flame", "gold", "leaf", "glow")[(i + j) % 4]
            s.ellipsoid(c + f @ vec(x, 0.032, z), (0.024, 0.016, 0.022), mat, "body", f, f"key{i}{j}")
    for at in (0.05, 0.12):
        s.tube(c + f @ vec(at, 0.03, 0.07), c + f @ vec(at, 0.12, 0.02), 0.012, 0.012, "gunmetal",
               "body", f"stick{at}")
        s.ellipsoid(c + f @ vec(at, 0.13, 0.015), (0.026,) * 3, "flame", "body", group=f"grip{at}")
    s.ellipsoid(c + f @ vec(0.27, 0.030, 0.02), (0.080, 0.020, 0.080), "outline", "body", f, "dial")
    s.tube(c + f @ vec(0.27, 0.052, 0.04), c + f @ vec(0.31, 0.052, -0.03), 0.010, 0.006, "flame",
           "body", "needle")
    s.box(vec(0, 0.57, -0.13), (0.31, 0.16, 0.022), "gunmetal", "screen", group="case")
    s.box(vec(0, 0.57, -0.106), (0.275, 0.130, 0.005), "outline", "screen", group="glass")
    for t in np.linspace(0, 1, 26):
        s.ellipsoid(vec(-0.23 + 0.46 * t, 0.57 + 0.075 * np.sin(11 * t) * np.sin(3 * t), -0.098),
                    (0.014, 0.012, 0.006), "leaf", "screen", group="wave")
    s.tube(vec(0, 0.36, -0.13), vec(0, 0.44, -0.13), 0.04, 0.04, "gunmetal", "screen", "neck")
    return {"main": "#5a6a8c", "leaf": "#5fe07a", "glow": "#58c8f8", "flame": "#f04a3a"}


def cryo_pod(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.02, 0.13, 0.225, 0.205, "main", "base")
    round_wall(s, 0.68, 0.78, 0.200, 0.215, "main", "cap")
    round_wall(s, 0.78, 0.83, 0.150, 0.110, "gunmetal", "lid")
    s.tube(vec(0, 0.16, -0.02), vec(0, 0.66, -0.02), 0.165, 0.165, "glass", "body", "liquid")
    # Somebody sleeps in it.
    s.ellipsoid(vec(0, 0.545, 0.145), (0.052, 0.060, 0.030), "sleeper", "body", group="head")
    s.tube(vec(0, 0.47, 0.145), vec(0, 0.24, 0.145), 0.062, 0.036, "sleeper", "body", "figure")
    bubbles = ((-0.09, 0.30, 0.016), (0.10, 0.42, 0.020), (-0.10, 0.52, 0.013), (0.085, 0.60, 0.014))
    for x, y, w in bubbles:
        s.ellipsoid(vec(x, y, 0.135), (w,) * 3, "eye_white", "body", group=f"bubble{y}")
    for a in (60, 120, 240, 300):
        d = rot_y(a) @ vec(0, 0, 0.180)
        s.tube(d + vec(0, 0.12, 0), d + vec(0, 0.69, 0), 0.018, 0.018, "metal", "frame", f"rib{a}")
    for x, mat in ((-0.06, "leaf"), (0, "gold"), (0.06, "flame")):
        s.ellipsoid(vec(x, 0.080, 0.215), (0.017, 0.017, 0.012), mat, "frame", group=f"lamp{x}")
    s.tube(vec(0.19, 0.06, -0.08), vec(0.24, 0.44, -0.12), 0.022, 0.022, "tyre", "frame", "hose")
    return {"main": "#8a98b0", "glass": "#58c8e0", "sleeper": "#2f7f9c", "leaf": "#5fe07a"}


def dish(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.03, 0), (0.19, 0.03, 0.19), "stone", "base")
    s.tube(vec(0, 0.05, 0), vec(0, 0.33, 0), 0.060, 0.042, "metal", "base", "post")
    s.ellipsoid(vec(0, 0.35, 0), (0.060,) * 3, "gunmetal", "base", group="joint")
    f = rot_x(-34)
    c = vec(0, 0.44, 0.03)
    for t in np.linspace(0, 1, 12):  # the bowl opens forward and up
        w = 0.34 * t ** 0.5 + 0.02
        s.ellipsoid(c + f @ vec(0, 0, -0.04 + 0.135 * t), (w, w, 0.016), "main", "dish", f, "bowl",
                    (0.25, 0.25, 1))
    loop(s, c + f @ vec(0, 0, 0.100), 0.35, 0.017, "metal", "rim", f, "dish")
    s.ellipsoid(c + f @ vec(0, 0, 0.100), (0.31, 0.31, 0.010), "shade", "dish", f, "inside")
    s.ellipsoid(c + f @ vec(0, -0.03, 0.106), (0.20, 0.19, 0.010), "main", "dish", f, "middle")
    tip = c + f @ vec(0, 0, 0.33)
    for a in (90, 210, 330):
        s.tube(c + f @ (rot_z(a) @ vec(0, 0.33, 0) + vec(0, 0, 0.10)), tip, 0.011, 0.011, "gunmetal",
               "dish", f"arm{a}")
    s.ellipsoid(tip, (0.036, 0.036, 0.046), "flame", "dish", f, "horn")
    return {"main": "#e4e8ee", "shade": "#b4c0d0", "flame": "#e8453a"}


# --- the building site ------------------------------------------------------------------------------
def oil_derrick(s: Scene, r: random.Random) -> Colours:
    def corner(sx: int, sz: int, t: float) -> Vec:
        w = 0.25 - 0.19 * t
        return vec(sx * w, 0.06 + 0.76 * t, sz * w)

    s.box(vec(0, 0.030, 0), (0.33, 0.030, 0.33), "stone", "base")
    levels = np.linspace(0, 1, 6)
    for sx in (-1, 1):
        for sz in (-1, 1):
            s.tube(corner(sx, sz, 0), corner(sx, sz, 1), 0.020, 0.015, "main", "frame", f"leg{sx}{sz}")
    for i, (a, b) in enumerate(pairwise(levels)):
        for p, q in (((-1, 1), (1, 1)), ((1, 1), (1, -1)), ((1, -1), (-1, -1)), ((-1, -1), (-1, 1))):
            s.tube(corner(*p, b), corner(*q, b), 0.011, 0.011, "main", "frame", f"tie{i}{p}")
            one, two = (p, q) if i % 2 else (q, p)
            s.tube(corner(*one, a), corner(*two, b), 0.009, 0.009, "metal", "frame", f"x{i}{p}")
    s.box(vec(0, 0.835, 0), (0.085, 0.020, 0.085), "gunmetal", "frame", group="top")
    s.tube(vec(0, 0.84, 0), vec(0, 0.06, 0), 0.014, 0.014, "gunmetal", "drill", "pipe")
    for t in np.linspace(0, 1, 9):  # oil bursts out of the top
        s.ellipsoid(vec(0.05 * np.sin(5 * t), 0.86 + 0.17 * t, 0), (0.028 + 0.030 * t,) * 3, "oil",
                    "drill", group="jet")
    for x, z in ((-0.13, 0.05), (0.13, 0.02), (0.02, 0.12)):
        s.ellipsoid(vec(x, 0.985, z), (0.046, 0.040, 0.046), "oil", "drill", group=f"drop{x}")
    return {"main": "#c8503a", "oil": "#2f2b3a", "stone": "#8d8f9c"}


def crane(s: Scene, r: random.Random) -> Colours:
    s.box(vec(-0.12, 0.030, 0), (0.17, 0.030, 0.15), "stone", "base")
    for sx in (-0.045, 0.045):
        for sz in (-0.045, 0.045):
            s.tube(vec(-0.12 + sx, 0.05, sz), vec(-0.12 + sx, 0.76, sz), 0.013, 0.013, "main", "mast",
                   f"m{sx}{sz}")
    for i, y in enumerate(np.arange(0.09, 0.74, 0.085)):
        sign = 1 if i % 2 else -1
        for z in (-0.045, 0.045):
            s.tube(vec(-0.12 - 0.045 * sign, y, z), vec(-0.12 + 0.045 * sign, y + 0.085, z), 0.009,
                   0.009, "main", "mast", f"z{i}{z}")
    cab(s, vec(-0.04, 0.80, 0.0), (0.060, 0.055, 0.062))
    for z in (-0.036, 0.036):
        s.tube(vec(-0.34, 0.86, z), vec(0.46, 0.86, z), 0.012, 0.011, "main", "jib", f"low{z}")
    s.tube(vec(-0.12, 0.93, 0), vec(0.44, 0.90, 0), 0.012, 0.010, "main", "jib", "high")
    for i, x in enumerate(np.arange(-0.06, 0.44, 0.07)):
        s.tube(vec(x, 0.86, 0.036), vec(x + 0.035, 0.92, 0), 0.008, 0.008, "main", "jib", f"a{i}")
        s.tube(vec(x + 0.07, 0.86, 0.036), vec(x + 0.035, 0.92, 0), 0.008, 0.008, "main", "jib", f"b{i}")
    s.box(vec(-0.31, 0.80, 0), (0.055, 0.070, 0.055), "stone", "jib", group="weight")
    s.tube(vec(0.32, 0.85, 0), vec(0.32, 0.50, 0), 0.008, 0.008, "outline", "cable", "cable")
    s.ellipsoid(vec(0.32, 0.49, 0), (0.024, 0.030, 0.024), "gunmetal", "cable", group="hook")
    for sign in (-1, 1):
        s.tube(vec(0.32, 0.48, 0), vec(0.32 + sign * 0.10, 0.385, 0), 0.007, 0.007, "outline", "cable",
               f"sling{sign}")
    s.box(vec(0.32, 0.355, 0), (0.13, 0.030, 0.045), "crate", "cable", group="load")
    return {"main": "#f0b429", "stone": "#7d8194", "crate": "#c8503a", "glass": "#8fd0ee"}


def excavator(s: Scene, r: random.Random) -> Colours:
    tracks(s, 0.165, 0.21, 0.062)
    s.box(vec(0, 0.145, -0.02), (0.15, 0.030, 0.16), "gunmetal", "body", group="deck")
    s.box(vec(0, 0.225, -0.13), (0.155, 0.070, 0.115), "main", "body", group="engine")
    for x in (-0.08, 0, 0.08):
        s.box(vec(x, 0.225, -0.248), (0.022, 0.040, 0.006), "outline", "body", group=f"vent{x}")
    cab(s, vec(0.065, 0.300, 0.045), (0.078, 0.125, 0.085))
    root, elbow, wrist = vec(-0.075, 0.21, 0.09), vec(-0.075, 0.55, 0.26), vec(-0.075, 0.33, 0.47)
    s.tube(root, elbow, 0.040, 0.034, "main", "arm", "boom")
    s.tube(elbow, wrist, 0.034, 0.026, "main", "arm", "stick")
    s.tube(vec(-0.075, 0.22, 0.17), vec(-0.075, 0.44, 0.245), 0.017, 0.012, "metal", "arm", "piston")
    for at in (elbow, wrist):
        s.ellipsoid(at, (0.045, 0.032, 0.032), "gunmetal", "arm", group=f"pin{at[1]}")
    for i in range(9):  # the bucket curls back towards the cab
        a = np.radians(-20 + 24 * i)
        at = wrist + vec(0, -0.105 - 0.075 * np.cos(a), -0.005 + 0.085 * np.sin(a))
        s.box(at, (0.074, 0.016, 0.020), "gunmetal", "arm", rot_x(-float(np.degrees(a))), "bucket")
    for x in (-0.055, 0, 0.055):
        s.tube(wrist + vec(x, -0.180, -0.03), wrist + vec(x, -0.150, -0.105), 0.016, 0.005, "metal",
               "arm", f"tooth{x}")
    return {"main": "#f0b429", "glass": "#8fd0ee"}


def forklift(s: Scene, r: random.Random) -> Colours:
    wheels(s, 0.145, 0.075, -0.16, 0.12)
    s.box(vec(0, 0.165, -0.04), (0.135, 0.075, 0.215), "main", "body", group="body")
    s.box(vec(0, 0.270, -0.19), (0.125, 0.055, 0.070), "gunmetal", "body", group="weight")
    s.box(vec(0, 0.260, -0.07), (0.075, 0.020, 0.060), "tyre", "body", group="seat")
    s.box(vec(0, 0.320, -0.115), (0.075, 0.060, 0.016), "tyre", "body", group="back")
    s.tube(vec(0, 0.24, 0.10), vec(0, 0.34, 0.055), 0.012, 0.012, "gunmetal", "body", "column")
    for sx in (-0.12, 0.12):
        s.tube(vec(sx, 0.24, 0.13), vec(sx, 0.55, 0.06), 0.014, 0.014, "gunmetal", "cage", f"f{sx}")
        s.tube(vec(sx, 0.30, -0.20), vec(sx, 0.55, -0.14), 0.014, 0.014, "gunmetal", "cage", f"b{sx}")
        s.box(vec(sx * 0.62, 0.36, 0.215), (0.016, 0.33, 0.018), "metal", "mast", group=f"mast{sx}")
        s.box(vec(sx * 0.58, 0.165, 0.350), (0.022, 0.010, 0.125), "metal", "mast", group=f"fork{sx}")
    s.box(vec(0, 0.56, -0.04), (0.14, 0.012, 0.13), "main", "cage", group="roof")
    s.box(vec(0, 0.69, 0.215), (0.090, 0.016, 0.018), "metal", "mast", group="top")
    s.box(vec(0, 0.215, 0.238), (0.100, 0.045, 0.010), "gunmetal", "mast", group="plate")
    s.box(vec(0, 0.285, 0.355), (0.115, 0.105, 0.105), "crate", "load", group="box")
    s.box(vec(0, 0.285, 0.355), (0.024, 0.108, 0.108), "gold", "load", group="tape")
    return {"main": "#e8752a", "crate": "#b8864e"}


def harvester(s: Scene, r: random.Random) -> Colours:
    wheels(s, 0.215, 0.130, 0.10, wide=0.055)
    wheels(s, 0.190, 0.080, -0.28)
    s.box(vec(0, 0.265, -0.08), (0.175, 0.105, 0.275), "main", "body", group="body")
    s.box(vec(0, 0.395, -0.16), (0.155, 0.040, 0.175), "main", "body", group="tank")
    s.ellipsoid(vec(0, 0.435, -0.16), (0.135, 0.040, 0.155), "gold", "body", group="grain")
    cab(s, vec(0, 0.420, 0.110), (0.115, 0.095, 0.075))
    s.tube(vec(0.165, 0.39, -0.22), vec(0.36, 0.52, -0.22), 0.028, 0.026, "main", "body", "spout")
    s.box(vec(0, 0.100, 0.320), (0.34, 0.050, 0.055), "main", "head", group="header")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.35, 0.165, 0.390), (0.016, 0.115, 0.115), "main", "head",
                    group=f"side{sign}")
    for i in range(6):
        a = 2 * np.pi * i / 6 + 0.3
        at = vec(0, 0.165 + 0.100 * np.cos(a), 0.390 + 0.100 * np.sin(a))
        s.tube(at - vec(0.34, 0, 0), at + vec(0.34, 0, 0), 0.014, 0.014, "gold", "head", f"reel{i}")
    s.tube(vec(-0.34, 0.165, 0.390), vec(0.34, 0.165, 0.390), 0.020, 0.020, "gunmetal", "head", "axle")
    return {"main": "#3f9a4a", "glass": "#8fd0ee"}


# --- large vehicles ---------------------------------------------------------------------------------
def rocket(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 26):
        w = 0.135 if t < 0.55 else 0.135 * (1 - ((t - 0.55) / 0.47) ** 2) ** 0.5
        mat = "main" if t > 0.72 or 0.06 < t < 0.14 else "eye_white"
        s.ellipsoid(vec(0, 0.22 + 0.68 * t, 0), (w + 0.004, 0.024, w + 0.004), mat, "body",
                    group=f"hull{mat}{t > 0.5}", shade=(1, 0.25, 1))
    for a in (45, 135, 225, 315):
        f = rot_y(a)
        for t in np.linspace(0, 1, 9):
            s.box(f @ vec(0, 0.32 - 0.20 * t, 0.115 + 0.13 * t), (0.012, 0.070 - 0.018 * t, 0.016),
                  "main", "fins", f, f"fin{a}")
    s.ellipsoid(vec(0, 0.62, 0.118), (0.056, 0.056, 0.028), "metal", "body", group="ring")
    s.ellipsoid(vec(0, 0.62, 0.130), (0.040, 0.040, 0.024), "glass", "body", group="window")
    s.tube(vec(0, 0.21, 0), vec(0, 0.145, 0), 0.075, 0.095, "gunmetal", "body", "nozzle")
    s.tube(vec(0, 0.14, 0), vec(0, -0.05, 0), 0.075, 0.010, "flame", "fire", "fire")
    s.tube(vec(0, 0.14, 0.012), vec(0, 0.02, 0.012), 0.045, 0.008, "flame_core", "fire", "core")
    return {"main": "#d8453f", "glass": "#58b4e8"}


def fire_truck(s: Scene, r: random.Random) -> Colours:
    wheels(s, 0.140, 0.075, -0.24, 0.25)
    s.box(vec(0, 0.190, -0.09), (0.140, 0.100, 0.300), "main", "body", group="body")
    s.box(vec(0, 0.110, 0.0), (0.143, 0.022, 0.40), "eye_white", "body", group="line")
    cab(s, vec(0, 0.225, 0.305), (0.138, 0.130, 0.098))
    s.box(vec(0, 0.115, 0.406), (0.130, 0.024, 0.014), "metal", "body", group="bumper")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.095, 0.155, 0.405), (0.024, 0.022, 0.012), "flame_core", "body",
                    group=f"light{sign}")
        s.box(vec(sign * 0.142, 0.215, -0.16), (0.006, 0.050, 0.085), "metal", "body",
              group=f"shutter{sign}")
        s.box(vec(sign * 0.142, 0.215, 0.07), (0.006, 0.050, 0.075), "metal", "body",
              group=f"shutter2{sign}")
        s.ellipsoid(vec(sign * 0.065, 0.400, 0.300), (0.042, 0.026, 0.032), "siren", "body",
                    group=f"siren{sign}")
        s.tube(vec(sign * 0.045, 0.320, -0.38), vec(sign * 0.045, 0.395, 0.17), 0.013, 0.013, "metal",
               "ladder", f"rail{sign}")
    for t in np.linspace(0.05, 0.95, 10):
        at = vec(0, 0.320 + 0.075 * t, -0.38 + 0.55 * t)
        s.tube(at - vec(0.045, 0, 0), at + vec(0.045, 0, 0), 0.009, 0.009, "metal", "ladder",
               f"r{t:.1f}")
    return {"main": "#d8322e", "glass": "#8fd0ee", "siren": "#3a8af0"}


def locomotive(s: Scene, r: random.Random) -> Colours:
    wheels(s, 0.125, 0.085, -0.25, -0.07, 0.11, wide=0.028)
    wheels(s, 0.120, 0.055, 0.29, wide=0.026)
    s.box(vec(0, 0.145, 0.0), (0.115, 0.024, 0.40), "gunmetal", "body", group="deck")
    for sign in (-1, 1):
        s.tube(vec(sign * 0.158, 0.085, -0.25), vec(sign * 0.158, 0.085, 0.13), 0.013, 0.013, "metal",
               "wheels", f"rod{sign}")
    s.tube(vec(0, 0.275, -0.12), vec(0, 0.275, 0.35), 0.112, 0.112, "main", "body", "boiler")
    for z in (-0.02, 0.12, 0.26):
        s.tube(vec(0, 0.275, z), vec(0, 0.275, z + 0.018), 0.119, 0.119, "gold", "body", f"band{z}")
    s.ellipsoid(vec(0, 0.275, 0.365), (0.100, 0.100, 0.018), "gunmetal", "body", group="face")
    s.ellipsoid(vec(0, 0.275, 0.382), (0.030, 0.030, 0.014), "gold", "body", group="boss")
    s.tube(vec(0, 0.37, 0.27), vec(0, 0.54, 0.27), 0.038, 0.062, "gunmetal", "body", "chimney")
    s.ellipsoid(vec(0, 0.545, 0.27), (0.068, 0.020, 0.068), "main", "body", group="lip")
    s.ellipsoid(vec(0, 0.395, 0.08), (0.050, 0.050, 0.050), "gold", "body", group="dome")
    s.ellipsoid(vec(0, 0.415, 0.375), (0.034, 0.034, 0.026), "flame_core", "body", group="lamp")
    cab(s, vec(0, 0.330, -0.265), (0.135, 0.160, 0.115))
    for i, x in enumerate(np.linspace(-0.10, 0.10, 6)):  # the cowcatcher
        s.tube(vec(x, 0.13, 0.39), vec(x * 1.15, 0.025, 0.47 - abs(x) * 0.35), 0.014, 0.012, "cape",
               "body", f"bar{i}")
    for k, (y, z, w) in enumerate(((0.62, 0.24, 0.050), (0.70, 0.15, 0.066), (0.76, 0.02, 0.080))):
        s.ellipsoid(vec(0, y, z), (w, w * 0.8, w), "smoke", "smoke", group=f"puff{k}")
    return {"main": "#2f7a52", "cape": "#c8403a", "glass": "#ffd98a", "smoke": "#dfe3ea"}


def subway(s: Scene, r: random.Random) -> Colours:
    wheels(s, 0.115, 0.045, -0.33, -0.22, 0.20, 0.31, wide=0.022)
    for z in np.linspace(-0.40, 0.36, 20):
        s.box(vec(0, 0.215, z), (0.145, 0.135, 0.022), "metal", "body", group="shell")
        s.ellipsoid(vec(0, 0.345, z), (0.142, 0.050, 0.030), "metal", "body", group="roof")
    s.box(vec(0, 0.135, -0.02), (0.148, 0.026, 0.402), "main", "body", group="stripe")
    s.ellipsoid(vec(0, 0.215, 0.375), (0.143, 0.150, 0.065), "main", "body", group="nose")
    s.box(vec(0, 0.265, 0.425), (0.105, 0.058, 0.014), "glass", "body", rot_x(-14), "front")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.085, 0.150, 0.430), (0.022, 0.018, 0.012), "flame_core", "body",
                    group=f"light{sign}")
        for i, z in enumerate(np.linspace(-0.34, 0.28, 7)):
            if i % 3 == 1:
                s.box(vec(sign * 0.147, 0.225, z), (0.006, 0.100, 0.040), "main", "body",
                      group=f"door{sign}{i}")
                s.box(vec(sign * 0.151, 0.265, z), (0.005, 0.042, 0.026), "glass", "body",
                      group=f"pane{sign}{i}")
            else:
                s.box(vec(sign * 0.147, 0.265, z), (0.006, 0.048, 0.036), "glass", "body",
                      group=f"window{sign}{i}")
    return {"main": "#3a68c4", "metal": "#c4ccd8", "glass": "#3f5570"}


def hot_air_balloon(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.62, 0)
    mats = ("main", "gold", "eye_white")
    for i in range(12):  # segments from pole to pole
        a = np.radians(30 * i)
        for t in np.linspace(-0.97, 1, 17):
            w = 0.31 * (1 - t * t) ** 0.5 if t > -0.35 else 0.31 * (0.937 - 0.62 * (-t - 0.35) / 0.62)
            at = c + vec(w * 0.80 * np.sin(a), 0.32 * t, w * 0.80 * np.cos(a))
            s.ellipsoid(at, (max(w * 0.29, 0.02), 0.045, max(w * 0.29, 0.02)), mats[i % 3], "balloon",
                        group=f"seg{i}")
    s.ellipsoid(c + vec(0, 0.315, 0), (0.060, 0.020, 0.060), "main", "balloon", group="cap")
    for sx in (-0.062, 0.062):
        for sz in (-0.062, 0.062):
            s.tube(vec(sx, 0.13, sz), vec(sx * 1.4, 0.32, sz * 1.4), 0.007, 0.007, "bone", "basket",
                   f"rope{sx}{sz}")
    s.tube(vec(0, 0.20, 0), vec(0, 0.29, 0), 0.028, 0.006, "flame", "basket", "fire")
    for i, y in enumerate((0.03, 0.06, 0.09, 0.12)):
        s.box(vec(0, y, 0), (0.078, 0.017, 0.078), "wood" if i % 2 else "leather", "basket",
              group=f"weave{i}")
    s.box(vec(0, 0.142, 0), (0.086, 0.012, 0.086), "leather", "basket", group="rim")
    return {"main": "#d8453f"}


def zeppelin(s: Scene, r: random.Random) -> Colours:
    for i, t in enumerate(np.linspace(-1, 1, 29)):
        w = 0.175 * (1 - abs(t) ** 2.6) ** 0.5 + 0.006
        s.ellipsoid(vec(0, 0.38, 0.47 * t), (w, w, 0.032), "metal" if i % 7 == 3 else "main", "body",
                    group=f"skin{i // 7}{i % 7 == 3}", shade=(1, 1, 0.25))
    for a in (0, 90, 180, 270):
        f = rot_z(a)
        for t in np.linspace(0, 1, 8):
            s.box(vec(0, 0.38, -0.32 - 0.13 * t) + f @ vec(0, 0.12 + 0.02 * t, 0),
                  (0.010, 0.075, 0.018), "cape", "fins", f, f"fin{a}")
    s.box(vec(0, 0.170, 0.05), (0.052, 0.038, 0.140), "gunmetal", "cabin", group="cabin")
    s.box(vec(0, 0.175, 0.193), (0.040, 0.020, 0.005), "glass", "cabin", group="front")
    for sign in (-1, 1):
        for z in (-0.04, 0.03, 0.10, 0.16):
            s.box(vec(sign * 0.053, 0.175, z), (0.004, 0.017, 0.020), "glass", "cabin",
                  group=f"w{sign}{z}")
        s.tube(vec(sign * 0.05, 0.19, -0.05), vec(sign * 0.165, 0.200, -0.05), 0.012, 0.012, "gunmetal",
               "cabin", f"arm{sign}")
        s.tube(vec(sign * 0.175, 0.200, -0.09), vec(sign * 0.175, 0.200, 0.00), 0.026, 0.030, "gunmetal",
               "cabin", f"engine{sign}")
        s.box(vec(sign * 0.175, 0.200, -0.105), (0.010, 0.062, 0.006), "metal", "cabin", rot_z(24),
              f"blade{sign}")
    return {"main": "#c4a878", "cape": "#c8403a", "glass": "#ffd98a", "metal": "#8f7650"}


def submarine(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 27):
        w = 0.150 * (1 - abs(t) ** 3.2) ** 0.5 + 0.010
        s.ellipsoid(vec(0, 0.215, 0.42 * t), (w, w, 0.034), "main", "body", group="hull",
                    shade=(1, 1, 0.25))
        if abs(t) < 0.9:
            s.ellipsoid(vec(0, 0.195, 0.42 * t), (w * 1.012, w * 0.13, 0.034), "gold", "body",
                        group="line")
    for t in np.linspace(0, 1, 8):
        s.ellipsoid(vec(0, 0.34 + 0.13 * t, 0.02), (0.060, 0.022, 0.105 - 0.015 * t), "main", "tower",
                    group="tower", shade=(1, 0.15, 1))
    s.ellipsoid(vec(0, 0.485, 0.02), (0.064, 0.014, 0.096), "gold", "tower", group="top")
    s.tube(vec(0, 0.48, 0.0), vec(0, 0.64, 0.0), 0.017, 0.017, "metal", "tower", "scope")
    s.tube(vec(0, 0.64, -0.01), vec(0, 0.64, 0.075), 0.022, 0.026, "metal", "tower", "eye")
    s.ellipsoid(vec(0, 0.64, 0.085), (0.020, 0.020, 0.010), "glass", "tower", group="glass")
    for sign in (-1, 1):
        for z in (-0.16, 0.02, 0.20):
            s.ellipsoid(vec(sign * 0.138, 0.255, z), (0.020, 0.044, 0.044), "gold", "body",
                        group=f"ring{sign}{z}")
            s.ellipsoid(vec(sign * 0.150, 0.257, z), (0.016, 0.028, 0.028), "glass", "body",
                        group=f"port{sign}{z}")
        s.box(vec(sign * 0.13, 0.215, -0.36), (0.075, 0.010, 0.040), "cape", "body", group=f"fin{sign}")
    s.box(vec(0, 0.215, -0.36), (0.010, 0.125, 0.040), "cape", "body", group="rudder")
    s.ellipsoid(vec(0, 0.225, 0.415), (0.066, 0.066, 0.034), "glass", "body", group="nose")
    for i in range(3):
        f = rot_z(120 * i)
        s.ellipsoid(vec(0, 0.215, -0.46) + f @ vec(0, 0.055, 0), (0.022, 0.052, 0.010), "gold", "body",
                    f, f"blade{i}")
    return {"main": "#e8b838", "gold": "#a8752a", "cape": "#c8503a", "glass": "#7fd4f4"}


def pirate_ship(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 29):
        wide = 0.135 * (1 - max(t, 0) ** 2.6) * (1 - 0.18 * max(-t, 0)) + 0.012
        deck = 0.185 + 0.075 * max(t, 0) ** 2 + (0.095 if t < -0.52 else 0)
        for k, y in enumerate(np.linspace(0.03, deck, 6)):
            w = wide * (0.50 + 0.50 * (y / deck) ** 0.6)
            s.box(vec(0, y, 0.40 * t), (w, 0.024, 0.017), "main" if k % 2 else "wood", "hull",
                  group=f"plank{k}")
        s.box(vec(0, deck + 0.018, 0.40 * t), (wide + 0.008, 0.011, 0.017), "gold", "hull", group="rail")
    for sign in (-1, 1):
        for z in (-0.13, 0.0, 0.13):
            s.box(vec(sign * 0.125, 0.125, z), (0.018, 0.024, 0.026), "outline", "hull",
                  group=f"port{sign}{z}")
            s.tube(vec(sign * 0.13, 0.122, z), vec(sign * 0.178, 0.122, z), 0.014, 0.016, "gunmetal",
                   "hull", f"gun{sign}{z}")
    s.tube(vec(0, 0.24, 0.36), vec(0, 0.36, 0.53), 0.016, 0.010, "wood", "masts", "bowsprit")
    for x in (-0.05, 0.05):
        s.box(vec(x, 0.235, -0.412), (0.030, 0.026, 0.008), "flame_core", "hull", group=f"window{x}")
    for z, high, w in ((-0.20, 0.66, 0.150), (0.10, 0.80, 0.180)):
        s.tube(vec(0, 0.18, z), vec(0, high, z), 0.017, 0.012, "wood", "masts", f"mast{z}")
        for low, up in ((0.30, 0.50), (0.53, 0.68)):
            if up > high:
                continue
            size = w * (1.0 if low < 0.4 else 0.74)
            s.tube(vec(-size, up, z), vec(size, up, z), 0.012, 0.012, "wood", "masts", f"yard{z}{up}")
            for t in np.linspace(0, 1, 9):  # the wind fills the sail
                y = low + (up - low) * t
                s.box(vec(0, y, z + 0.022 + 0.050 * np.sin(np.pi * t)), (size * (1.03 - 0.06 * t),
                      (up - low) / 14, 0.010), "sail", "sails", group=f"sail{z}{low}")
    s.ellipsoid(vec(0, 0.415, 0.190), (0.044, 0.042, 0.012), "outline", "sails", group="skull")
    s.box(vec(0, 0.370, 0.182), (0.024, 0.018, 0.014), "outline", "sails", group="skull")
    s.box(vec(0.0, 0.830, 0.04), (0.007, 0.036, 0.056), "outline", "sails", group="flag")
    return {"main": "#8a5230", "wood": "#6b3f28", "sail": "#e8e0cc"}


MACHINERY: list[tuple[str, str, float, Builder]] = [
    ("conveyor", r"esteira (?:rolante|transportadora)|conveyor", 20, conveyor),
    ("elevator", r"\belevador|\belevator", 20, elevator),
    ("security_camera", r"cameras? de (?:seguranca|vigilancia)|security camera|\bcctv\b", 40,
     security_camera),
    ("server_rack", r"\bservidor(?:es)?\b|data ?center|\bserver\b", 26, server_rack),
    ("control_panel", r"paine(?:l|is) de controle|mesa de controle|control (?:panel|desk)", 20,
     control_panel),
    ("cryo_pod", r"criogenic|cryo|capsula (?:de sono|medica|de clonagem)|tubo de clonagem|cloning tube",
     20, cryo_pod),
    ("dish", r"antenas?\b|radiotelescopio|satellite dish", 30, dish),
    ("oil_derrick", r"torre de petroleo|poco de petroleo|oil (?:derrick|well|rig)", 28, oil_derrick),
    ("crane", r"guindaste|\bgrua\b|tower crane|construction crane", 16, crane),
    ("excavator", r"escavadeira|retroescavadeira|excavator", 58, excavator),
    ("forklift", r"empilhadeira|forklift", 52, forklift),
    ("harvester", r"colheitadeira|colhedora|combine harvester|\bharvester", 48, harvester),
    ("rocket", r"\bfoguetes?\b|\brockets?\b(?! launcher)", 20, rocket),
    ("fire_truck", r"(?:caminhao|carro) d[eo]s? bombeir|fire ?(?:truck|engine)", 56, fire_truck),
    ("locomotive", r"(?<!de )\btrem\b|\btrens\b|locomotiva|maria fumaca|\btrain\b|locomotive", 58,
     locomotive),
    ("subway", r"\bmetro\b|trem bala|\bvlt\b|\bbonde\b|\bsubway|bullet train", 58, subway),
    ("hot_air_balloon", r"bal(?:ao|oes) de ar quente|hot.?air balloon", 20, hot_air_balloon),
    ("zeppelin", r"zepelim|zepelins|dirigivel|zeppelin|airship|\bblimp", 66, zeppelin),
    ("submarine", r"submarino|submarine", 60, submarine),
    ("pirate_ship", r"(?:navio|barco|galeao) (?:de )?pirata|galeao|pirate ship|galleon", 62,
     pirate_ship),
]
# Those that games need in several directions.
MOVING = ("canoe", "excavator", "forklift", "harvester", "fire_truck", "locomotive", "subway",
          "zeppelin", "submarine", "pirate_ship")
