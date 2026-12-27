"""Sport and games, the home, the hospital, the police, the sky and a few treasures.

Each builder faces +z. ``TRINKETS`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.goods import loop, round_wall
from spriteforge.render.landmarks import Builder, Colours
from spriteforge.render.oddments import chain
from spriteforge.render.raster import Scene, rot_x, rot_y, rot_z, vec


# --- treasures and bones ----------------------------------------------------------------------------
def skull(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.40, 0), (0.265, 0.245, 0.250), "main", "body", group="head")
    s.box(vec(0, 0.175, 0.105), (0.150, 0.085, 0.100), "main", "body", group="jaw")
    s.ellipsoid(vec(0, 0.215, 0.120), (0.200, 0.070, 0.120), "main", "body", group="cheeks")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.108, 0.345, 0.205), (0.078, 0.082, 0.050), "outline", "body",
                    rot_z(sign * 14), f"eye{sign}")
        s.tube(vec(sign * 0.020, 0.262, 0.250), vec(0, 0.225, 0.255), 0.018, 0.012, "outline", "body",
               "nose")
    for x in (-0.095, -0.047, 0, 0.047, 0.095):
        s.box(vec(x, 0.130, 0.206), (0.007, 0.046, 0.006), "outline", "body", group="teeth")
    s.box(vec(0, 0.142, 0.206), (0.130, 0.006, 0.006), "outline", "body", group="teeth")
    chain(s, [vec(0.10, 0.60, 0.145), vec(0.14, 0.53, 0.190), vec(0.11, 0.48, 0.222)], 0.010, 0.008,
          "outline", "crack")
    return {"main": "#ece4cc"}


def pot_of_gold(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 18):
        w = 0.17 + 0.17 * np.sin(np.pi * (0.10 + 0.78 * t))
        s.ellipsoid(vec(0, 0.05 + 0.34 * t, 0), (w, 0.026, w), "main", "body", group="pot",
                    shade=(1, 0.4, 1))
    round_wall(s, 0.385, 0.425, 0.285, 0.290, "main", "lip")
    s.ellipsoid(vec(0, 0.43, 0), (0.255, 0.080, 0.255), "gold", "body", group="heap")
    for i in range(16):
        a, w = r.uniform(0, 360), r.uniform(0.02, 0.21)
        at = rot_y(a) @ vec(0, 0.50 - 0.25 * w, w)
        s.ellipsoid(at, (0.056, 0.056, 0.016), "gold", "body", rot_y(a) @ rot_x(r.uniform(-80, -20)),
                    f"coin{i}")
    for a in (50, 170, 290):
        s.ellipsoid(rot_y(a) @ vec(0, 0.030, 0.17), (0.044, 0.036, 0.044), "main", "body",
                    group=f"foot{a}")
    return {"main": "#3b3f52"}


def fireball(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-52), vec(-0.08, 0.26, 0)
    for i, (x, long, w) in enumerate(((0, 0.68, 0.180), (-0.12, 0.50, 0.120), (0.12, 0.54, 0.120),
                                      (-0.18, 0.32, 0.080), (0.19, 0.36, 0.080))):
        s.tube(c + f @ vec(x * 0.7, 0, -0.02), c + f @ vec(x * 1.1, long, -0.02), w, 0.006, "main",
               "fire", f"tail{i}")
    s.ellipsoid(c, (0.225,) * 3, "main", "fire", group="ball")
    s.ellipsoid(c + f @ vec(0, -0.02, 0.09), (0.165,) * 3, "flame_core", "fire", group="heart")
    s.tube(c + f @ vec(0, 0, 0.12), c + f @ vec(0, 0.36, 0.09), 0.105, 0.006, "flame_core", "fire",
           "heart")
    s.ellipsoid(c + f @ vec(0, -0.04, 0.20), (0.085,) * 3, "eye_white", "fire", group="core")
    return {"main": "#f0642a"}


def totem(s: Scene, r: random.Random) -> Colours:
    for i, (y, mat) in enumerate(((0.13, "cape"), (0.38, "main"), (0.63, "sky"))):
        round_wall(s, y - 0.115, y + 0.115, 0.135, 0.140, mat, f"face{i}")
        s.ellipsoid(vec(0, y + 0.122, 0), (0.146, 0.016, 0.146), "wood", "body", group=f"ring{i}")
        for sign in (-1, 1):
            s.ellipsoid(vec(sign * 0.060, y + 0.040, 0.118), (0.040, 0.036, 0.026), "eye_white", "body",
                        group=f"eye{i}{sign}")
            s.ellipsoid(vec(sign * 0.055, y + 0.038, 0.140), (0.017, 0.020, 0.012), "outline", "body",
                        group=f"pupil{i}{sign}")
        s.box(vec(0, y - 0.055, 0.128), (0.072, 0.026, 0.016), "outline", "body", group=f"mouth{i}")
        for x in (-0.042, 0, 0.042):
            s.box(vec(x, y - 0.047, 0.146), (0.012, 0.014, 0.004), "eye_white", "body",
                  group=f"tooth{i}")
    s.tube(vec(0, 0.655, 0.12), vec(0, 0.605, 0.25), 0.044, 0.012, "gold", "body", "beak")
    for sign in (-1, 1):
        for k in range(5):
            s.ellipsoid(vec(sign * (0.175 + 0.052 * k), 0.685 + 0.018 * k, 0), (0.038, 0.100 - 0.010 * k,
                        0.020), "gold" if k % 2 else "cape", "wings", rot_z(sign * -12), f"w{sign}{k}")
        s.tube(vec(sign * 0.075, 0.75, 0.03), vec(sign * 0.105, 0.87, 0.03), 0.034, 0.006, "gold",
               "body", f"horn{sign}")
    return {"main": "#c98a3a", "cape": "#c8463a", "sky": "#3f8fb8"}


def candelabra(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.045, 0.15, 0.11, "main", "foot")
    s.tube(vec(0, 0.04, 0), vec(0, 0.46, 0), 0.026, 0.022, "main", "body", "stem")
    for y in (0.14, 0.30):
        s.ellipsoid(vec(0, y, 0), (0.046, 0.032, 0.046), "main", "body", group=f"knot{y}")
    for sign in (-1, 1):
        chain(s, [vec(0, 0.28, 0), vec(sign * 0.11, 0.24, 0), vec(sign * 0.21, 0.29, 0),
                  vec(sign * 0.24, 0.40, 0)], 0.020, 0.020, "main", f"arm{sign}")
    for x, y in ((-0.24, 0.40), (0, 0.47), (0.24, 0.40)):
        s.ellipsoid(vec(x, y, 0), (0.070, 0.022, 0.070), "main", "body", group=f"cup{x}")
        s.tube(vec(x, y, 0), vec(x, y + 0.17, 0), 0.034, 0.030, "eye_white", "body", f"candle{x}")
        s.ellipsoid(vec(x, y + 0.235, 0), (0.030, 0.055, 0.030), "flame", "fire", group=f"fire{x}")
        s.ellipsoid(vec(x, y + 0.220, 0.02), (0.017, 0.032, 0.017), "flame_core", "fire",
                    group=f"core{x}")
    return {"main": "#d8a838"}


# --- vehicles without an engine ---------------------------------------------------------------------
def carriage(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        for z, w in ((-0.23, 0.150), (0.25, 0.115)):
            c, turn = vec(sign * 0.185, w, z), rot_y(90)
            loop(s, c, w - 0.018, 0.018, "wood", f"rim{sign}{z}", turn, "wheels")
            for a in range(0, 180, 45):
                d = turn @ rot_z(a) @ vec(0, w - 0.02, 0)
                s.tube(c - d, c + d, 0.010, 0.010, "gold", "wheels", f"spoke{sign}{z}")
            s.ellipsoid(c, (0.028, 0.030, 0.030), "gold", "wheels", group=f"hub{sign}{z}")
    s.box(vec(0, 0.215, 0.02), (0.13, 0.020, 0.33), "wood", "body", group="frame")
    for t in np.linspace(0, 1, 16):  # a cabin that bulges in the middle
        w = 0.125 + 0.045 * np.sin(np.pi * t)
        s.box(vec(0, 0.25 + 0.30 * t, -0.03), (w, 0.014, w * 1.12), "main", "body", group="cabin")
    s.ellipsoid(vec(0, 0.565, -0.03), (0.165, 0.050, 0.180), "gold", "body", group="roof")
    s.ellipsoid(vec(0, 0.635, -0.03), (0.034, 0.040, 0.034), "gold", "body", group="top")
    for sign in (-1, 1):
        s.box(vec(sign * 0.170, 0.445, -0.03), (0.010, 0.062, 0.070), "glass", "body", group=f"w{sign}")
        s.box(vec(sign * 0.172, 0.325, -0.03), (0.010, 0.040, 0.068), "gold", "body", group=f"d{sign}")
        s.ellipsoid(vec(sign * 0.15, 0.40, 0.155), (0.028, 0.040, 0.028), "flame_core", "body",
                    group=f"lamp{sign}")
    s.box(vec(0, 0.445, 0.160), (0.075, 0.058, 0.010), "glass", "body", group="front")
    s.box(vec(0, 0.300, 0.265), (0.120, 0.024, 0.060), "cape", "body", group="seat")
    s.box(vec(0, 0.245, 0.345), (0.115, 0.045, 0.012), "main", "body", rot_x(-24), "board")
    return {"main": "#8a2f5a", "glass": "#bfe4f0", "cape": "#c8403a"}


def sled(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        x = sign * 0.13
        chain(s, [vec(x, 0.03, -0.36), vec(x, 0.03, 0.22), vec(x, 0.07, 0.33), vec(x, 0.17, 0.39),
                  vec(x, 0.24, 0.34)], 0.022, 0.018, "metal", f"runner{sign}")
        for z in (-0.24, 0.0, 0.20):
            s.tube(vec(x, 0.03, z), vec(x, 0.14, z), 0.018, 0.018, "wood", "body", f"leg{sign}{z}")
    for x in np.linspace(-0.145, 0.145, 5):
        s.box(vec(x, 0.155, -0.04), (0.030, 0.016, 0.32), "main", "body", group=f"plank{x:.2f}")
    for z in (-0.26, 0.20):
        s.box(vec(0, 0.176, z), (0.18, 0.012, 0.026), "wood", "body", group=f"bar{z}")
    chain(s, [vec(-0.13, 0.22, 0.35), vec(-0.05, 0.13, 0.50), vec(0.05, 0.13, 0.50),
              vec(0.13, 0.22, 0.35)], 0.011, 0.011, "bone", "rope")
    return {"main": "#d2402e"}


# --- sport and games --------------------------------------------------------------------------------
def surfboard(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 36):
        w = 0.165 * np.sin(np.pi * (0.06 + 0.90 * t ** 0.85)) ** 0.62
        mat = "eye_white" if 0.30 < t < 0.42 or 0.48 < t < 0.52 else "main"
        s.box(vec(0, 0.03 + 0.80 * t, 0.05 * (2 * t - 1) ** 2), (w, 0.014, 0.022), mat, "body", rot_z(0),
              "board")
    s.box(vec(0, 0.43, 0.026), (0.008, 0.36, 0.006), "wood", "body", group="stringer")
    return {"main": "#2fa8c8"}


def skates(s: Scene, r: random.Random) -> Colours:
    for i, (x, z) in enumerate(((-0.17, 0.03), (0.17, -0.03))):
        at = vec(x, 0, z)
        for k in range(4):
            s.ellipsoid(at + vec(0, 0.050, -0.165 + 0.110 * k), (0.026, 0.052, 0.052),
                        "cape" if k % 2 else "tyre", "wheels", group=f"wheel{i}{k}")
        s.box(at + vec(0, 0.095, 0), (0.030, 0.020, 0.190), "gunmetal", "body", group=f"rail{i}")
        s.ellipsoid(at + vec(0, 0.165, 0.080), (0.082, 0.062, 0.140), "main", "body", group=f"boot{i}")
        s.tube(at + vec(0, 0.165, -0.085), at + vec(0, 0.42, -0.105), 0.086, 0.094, "main", "body",
               f"boot{i}")
        s.ellipsoid(at + vec(0, 0.428, -0.105), (0.098, 0.024, 0.098), "eye_white", "body",
                    group=f"cuff{i}")
        for y in (0.24, 0.33):
            s.box(at + vec(0, y, -0.010 - 0.04 * y), (0.080, 0.018, 0.020), "gold", "body",
                  group=f"clip{i}{y}")
    return {"main": "#6a4ac8", "cape": "#f05a8a"}


def bowling_ball(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.36, 0)
    s.ellipsoid(c, (0.34,) * 3, "main", "body", group="ball")
    for x, y in ((-0.045, 0.17), (0.055, 0.19), (0.015, 0.085)):
        z = (0.34 ** 2 - x * x - y * y) ** 0.5
        s.ellipsoid(c + vec(x, y, z - 0.004), (0.034, 0.034, 0.020), "outline", "body", rot_x(-26),
                    f"hole{x}")
    return {"main": "#3a4fa8"}


def bowling_pin(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 44):
        w = float(np.interp(t, [0, 0.08, 0.30, 0.45, 0.66, 0.74, 0.90, 1],
                            [0.075, 0.098, 0.150, 0.130, 0.058, 0.058, 0.088, 0.030]))
        mat = "main" if 0.635 < t < 0.675 or 0.71 < t < 0.75 else "eye_white"
        s.ellipsoid(vec(0, 0.02 + 0.78 * t, 0), (w, 0.020, w), mat, "body", group=f"pin{mat}",
                    shade=(1, 0.25, 1))
    return {"main": "#d8342e"}


def target(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.46, 0)
    for sign in (-1, 1):
        s.tube(vec(sign * 0.14, 0.62, -0.05), vec(sign * 0.27, 0, 0.04), 0.026, 0.022, "wood", "legs",
               f"leg{sign}")
    s.tube(vec(0, 0.66, -0.06), vec(0, 0, -0.30), 0.024, 0.020, "wood", "legs", "back")
    for i, w in enumerate((0.33, 0.265, 0.200, 0.135, 0.070)):
        s.ellipsoid(c + vec(0, 0, 0.012 * i), (w, w, 0.032), "eye_white" if i % 2 else "main", "body",
                    group=f"ring{i}")
    s.tube(c + vec(0.03, 0.02, 0.07), c + vec(0.20, 0.17, 0.36), 0.013, 0.013, "wood", "body", "arrow")
    for turn in (0, 90):
        s.box(c + vec(0.19, 0.16, 0.33), (0.036, 0.010, 0.050), "sky", "body",
              rot_y(30) @ rot_x(-25) @ rot_z(turn), f"feather{turn}")
    return {"main": "#d8342e", "sky": "#4aa8e8"}


def chessboard(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.035, 0), (0.42, 0.035, 0.42), "wood", "body", group="board")
    for i in range(6):
        for k in range(6):
            s.box(vec(-0.3125 + 0.125 * i, 0.074, -0.3125 + 0.125 * k), (0.062, 0.006, 0.062),
                  "bone" if (i + k) % 2 else "main", "body", group=f"cell{(i + k) % 2}")
    for i, k, mat, high in ((1, 1, "outline", 0.16), (3, 0, "outline", 0.22), (4, 2, "outline", 0.13),
                            (0, 3, "eye_white", 0.13), (2, 4, "eye_white", 0.20),
                            (5, 5, "eye_white", 0.15)):
        at = vec(-0.3125 + 0.125 * i, 0.08, -0.3125 + 0.125 * k)
        s.ellipsoid(at + vec(0, 0.018, 0), (0.048, 0.024, 0.048), mat, "pieces", group=f"p{i}{k}")
        s.tube(at, at + vec(0, high, 0), 0.036, 0.020, mat, "pieces", f"p{i}{k}")
        s.ellipsoid(at + vec(0, high + 0.012, 0), (0.036, 0.040, 0.036), mat, "pieces", group=f"h{i}{k}")
    return {"main": "#7a4630"}


def boxing_gloves(s: Scene, r: random.Random) -> Colours:
    for i, (x, turn, z) in enumerate(((-0.17, 12, 0.0), (0.17, -12, 0.03))):
        f, at, inner = rot_z(turn), vec(x, 0.30, z), 1 if x < 0 else -1
        s.ellipsoid(at + f @ vec(0, 0.13, 0.02), (0.145, 0.160, 0.130), "main", "body", f, f"fist{i}")
        s.ellipsoid(at + f @ vec(0, 0.01, 0), (0.115, 0.130, 0.105), "main", "body", f, f"fist{i}")
        s.ellipsoid(at + f @ vec(inner * 0.115, 0.075, 0.085), (0.054, 0.100, 0.060), "main", "body",
                    f @ rot_z(inner * 12), f"thumb{i}")
        s.tube(at + f @ vec(0, -0.10, 0), at + f @ vec(0, -0.25, 0), 0.090, 0.098, "eye_white", "body",
               f"cuff{i}")
        s.tube(at + f @ vec(0, -0.155, 0), at + f @ vec(0, -0.185, 0), 0.100, 0.102, "main", "body",
               f"band{i}")
    return {"main": "#d2302e"}


def casino_chip(s: Scene, r: random.Random) -> Colours:
    f, c = rot_x(-14), vec(0, 0.36, 0)
    for k in range(16):
        d = f @ rot_z(22.5 * k) @ vec(0, 0.275, 0)
        s.ellipsoid(c + d, (0.075, 0.075, 0.046), "eye_white" if k % 4 == 0 else "main", "body",
                    group=f"edge{k % 4 == 0}{k // 4}")
    s.ellipsoid(c, (0.285, 0.285, 0.046), "main", "body", f, "disc")
    loop(s, c + f @ vec(0, 0, 0.038), 0.185, 0.015, "gold", "ring", f)
    for a in (0, 90, 180, 270):
        s.box(c + f @ rot_z(a) @ vec(0, 0.045, 0) + f @ vec(0, 0, 0.046), (0.045, 0.045, 0.010), "gold",
              "body", f @ rot_z(45), "suit")
    return {"main": "#c8302e"}


def slot_machine(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.32, 0), (0.235, 0.32, 0.17), "main", "body", group="case")
    s.ellipsoid(vec(0, 0.66, 0), (0.235, 0.105, 0.17), "gold", "body", group="crown")
    s.ellipsoid(vec(0, 0.685, 0.135), (0.120, 0.050, 0.060), "flame", "body", group="sign")
    s.box(vec(0, 0.48, 0.172), (0.200, 0.095, 0.010), "gold", "body", group="frame")
    for i, x in enumerate((-0.122, 0, 0.122)):
        s.box(vec(x, 0.48, 0.184), (0.054, 0.076, 0.006), "eye_white", "body", group=f"reel{i}")
        s.ellipsoid(vec(x, 0.480, 0.194), (0.034, 0.038, 0.010), ("flame", "leaf", "flame")[i], "body",
                    group=f"fruit{i}")
        s.ellipsoid(vec(x, 0.300, 0.176), (0.032, 0.024, 0.014), ("flame", "gold", "leaf")[i], "body",
                    group=f"key{i}")
    s.box(vec(0, 0.115, 0.190), (0.150, 0.040, 0.040), "gunmetal", "body", group="tray")
    for x in (-0.09, -0.03, 0.04, 0.09):
        s.ellipsoid(vec(x, 0.158, 0.200), (0.036, 0.016, 0.034), "gold", "body", group=f"coin{x}")
    s.tube(vec(0.235, 0.36, 0.05), vec(0.31, 0.38, 0.05), 0.022, 0.022, "metal", "body", "arm")
    s.tube(vec(0.31, 0.38, 0.05), vec(0.31, 0.60, 0.05), 0.017, 0.017, "metal", "body", "arm")
    s.ellipsoid(vec(0.31, 0.62, 0.05), (0.042,) * 3, "flame", "body", group="knob")
    return {"main": "#a02a5a", "flame": "#f0443a", "leaf": "#5fc45a"}


# --- the home ---------------------------------------------------------------------------------------
def microwave(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.20, 0), (0.36, 0.19, 0.20), "main", "body", group="case")
    s.box(vec(-0.075, 0.20, 0.202), (0.255, 0.150, 0.010), "gunmetal", "body", group="door")
    s.box(vec(-0.095, 0.20, 0.214), (0.190, 0.105, 0.004), "flame_core", "body", group="light")
    s.ellipsoid(vec(-0.095, 0.150, 0.218), (0.095, 0.024, 0.008), "cape", "body", group="food")
    s.tube(vec(0.145, 0.09, 0.235), vec(0.145, 0.31, 0.235), 0.015, 0.015, "metal", "body", "handle")
    s.box(vec(0.265, 0.305, 0.202), (0.062, 0.030, 0.008), "outline", "body", group="screen")
    s.box(vec(0.265, 0.305, 0.212), (0.036, 0.013, 0.004), "leaf", "body", group="digits")
    for i in range(3):
        for k in range(3):
            s.box(vec(0.225 + 0.040 * k, 0.235 - 0.045 * i, 0.206), (0.013, 0.013, 0.008), "metal",
                  "body", group=f"key{i}{k}")
    return {"main": "#dfe4ea", "leaf": "#5fe07a", "cape": "#c8703a"}


def washing_machine(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.36, 0), (0.29, 0.36, 0.25), "main", "body", group="case")
    s.box(vec(0, 0.64, 0.252), (0.275, 0.060, 0.008), "metal", "body", group="panel")
    s.ellipsoid(vec(0.19, 0.64, 0.268), (0.040, 0.040, 0.020), "gunmetal", "body", group="knob")
    s.box(vec(-0.17, 0.64, 0.262), (0.075, 0.030, 0.006), "main", "body", group="drawer")
    s.box(vec(0.04, 0.64, 0.262), (0.055, 0.022, 0.006), "outline", "body", group="screen")
    c = vec(0, 0.32, 0.255)
    s.ellipsoid(c, (0.205, 0.205, 0.030), "gunmetal", "body", group="door")
    s.ellipsoid(c + vec(0, 0, 0.018), (0.160, 0.160, 0.030), "glass", "body", group="glass")
    for t in np.linspace(-1, 1, 9):
        s.ellipsoid(c + vec(0.115 * t, -0.055 + 0.018 * np.sin(5 * t), 0.036),
                    (0.030, 0.070 * (1 - 0.6 * t * t), 0.014), "sky", "body", group="water")
    for x, y, w in ((-0.05, 0.03, 0.026), (0.03, 0.055, 0.020), (0.06, 0.01, 0.024)):
        s.ellipsoid(c + vec(x, y, 0.044), (w, w, 0.010), "eye_white", "body", group=f"foam{x}")
    return {"main": "#e8ecf2", "glass": "#5a7aa8", "sky": "#4aa8e8"}


def fan(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.045, 0.17, 0.14, "main", "foot")
    s.tube(vec(0, 0.04, -0.03), vec(0, 0.36, -0.03), 0.030, 0.026, "metal", "body", "stem")
    c = vec(0, 0.54, 0)
    s.tube(c + vec(0, 0, -0.16), c + vec(0, 0, -0.04), 0.060, 0.075, "main", "body", "motor")
    for k in range(4):
        f = rot_z(90 * k + 20)
        s.ellipsoid(c + f @ vec(0.035, 0.115, 0), (0.070, 0.105, 0.014), "sky", "body",
                    f @ rot_y(18), f"blade{k}")
    loop(s, c + vec(0, 0, 0.02), 0.245, 0.017, "main", "rim")
    for a in range(0, 180, 30):
        d = rot_z(a) @ vec(0, 0.245, 0)
        s.tube(c - d + vec(0, 0, 0.045), c + d + vec(0, 0, 0.045), 0.006, 0.006, "main", "body", "grid")
    s.ellipsoid(c + vec(0, 0, 0.050), (0.050, 0.050, 0.020), "main", "body", group="hub")
    return {"main": "#dfe4ea", "sky": "#5ab0d8"}


def air_conditioner(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.30, 0), (0.42, 0.130, 0.110), "main", "body", group="case")
    s.ellipsoid(vec(0, 0.36, 0.075), (0.42, 0.080, 0.060), "main", "body", group="case")
    s.box(vec(0, 0.195, 0.108), (0.37, 0.024, 0.014), "outline", "body", group="slot")
    s.box(vec(0, 0.178, 0.135), (0.37, 0.008, 0.034), "metal", "body", rot_x(34), "flap")
    s.box(vec(0.30, 0.285, 0.128), (0.040, 0.012, 0.010), "leaf", "body", group="light")
    for i, x in enumerate((-0.26, 0, 0.26)):
        for t in np.linspace(0, 1, 9):
            s.ellipsoid(vec(x + 0.040 * np.sin(6 * t), 0.145 - 0.135 * t, 0.15 + 0.08 * t),
                        (0.020 * (1.1 - 0.7 * t),) * 3, "sky", "air", group=f"air{i}")
    return {"main": "#e8ecf2", "leaf": "#5fe07a", "sky": "#9adcf6"}


def light_bulb(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.50, 0), (0.225,) * 3, "main", "body", group="glass")
    s.tube(vec(0, 0.38, 0), vec(0, 0.24, 0), 0.175, 0.095, "main", "body", "glass")
    s.ellipsoid(vec(0, 0.50, 0.12), (0.125, 0.125, 0.110), "eye_white", "body", group="light")
    chain(s, [vec(-0.055, 0.34, 0.24), vec(-0.050, 0.47, 0.24), vec(0, 0.42, 0.24),
              vec(0.050, 0.47, 0.24), vec(0.055, 0.34, 0.24)], 0.011, 0.011, "flame", "wire")
    for i, y in enumerate((0.215, 0.165, 0.115)):
        s.ellipsoid(vec(0, y, 0), (0.108 - 0.008 * i, 0.030, 0.108 - 0.008 * i), "metal", "body",
                    rot_z(6), f"thread{i}")
    s.ellipsoid(vec(0, 0.070, 0), (0.055, 0.034, 0.055), "outline", "body", group="tip")
    return {"main": "#ffe07a"}


def screw(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-38), vec(0, 0.40, 0)
    s.ellipsoid(c + f @ vec(0, 0.29, 0), (0.150, 0.070, 0.150), "main", "body", f, "head")
    s.box(c + f @ vec(0, 0.350, 0), (0.130, 0.018, 0.026), "outline", "body", f, "slot")
    s.tube(c + f @ vec(0, 0.27, 0), c + f @ vec(0, -0.24, 0), 0.056, 0.048, "dark", "body", "core")
    s.tube(c + f @ vec(0, -0.24, 0), c + f @ vec(0, -0.38, 0), 0.048, 0.004, "main", "body", "tip")
    for i, y in enumerate(np.linspace(0.17, -0.25, 7)):
        s.ellipsoid(c + f @ vec(0, y, 0), (0.084 - 0.004 * i, 0.017, 0.084 - 0.004 * i), "main", "body",
                    f @ rot_z(12), f"thread{i}")
    return {"main": "#b4becc", "dark": "#7a859a"}


def magnet(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 34):
        a = np.pi * t
        s.box(vec(-0.20 * np.cos(a), 0.40 + 0.20 * np.sin(a), 0), (0.074, 0.020, 0.062), "main", "body",
              rot_z(90 - float(np.degrees(a)) + 90), "arch")
    for sign in (-1, 1):
        s.box(vec(sign * 0.20, 0.30, 0), (0.074, 0.105, 0.062), "main", "body", group="arch")
        s.box(vec(sign * 0.20, 0.135, 0), (0.076, 0.062, 0.064), "metal", "body", group=f"tip{sign}")
        chain(s, [vec(sign * 0.33, 0.16, 0), vec(sign * 0.38, 0.11, 0), vec(sign * 0.34, 0.09, 0),
                  vec(sign * 0.40, 0.03, 0)], 0.014, 0.008, "flame_core", f"spark{sign}", "spark")
    return {"main": "#d8342e", "metal": "#d6dee8"}


# --- hospital and laboratory ------------------------------------------------------------------------
def syringe(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-45), vec(0, 0.42, 0)
    s.tube(c + f @ vec(0, -0.16, 0), c + f @ vec(0, 0.16, 0), 0.086, 0.086, "eye_white", "body", "case")
    s.tube(c + f @ vec(0, -0.15, 0.012), c + f @ vec(0, 0.05, 0.012), 0.080, 0.080, "main", "body",
           "liquid")
    for i in range(4):
        s.box(c + f @ vec(0.045, -0.11 + 0.07 * i, 0.086), (0.026, 0.007, 0.006), "outline", "body", f,
              "marks")
    s.box(c + f @ vec(0, 0.17, 0), (0.140, 0.018, 0.050), "metal", "body", f, "wings")
    s.tube(c + f @ vec(0, 0.17, 0), c + f @ vec(0, 0.36, 0), 0.028, 0.028, "metal", "body", "rod")
    s.ellipsoid(c + f @ vec(0, 0.37, 0), (0.088, 0.022, 0.088), "metal", "body", f, "thumb")
    s.tube(c + f @ vec(0, -0.16, 0), c + f @ vec(0, -0.22, 0), 0.044, 0.026, "metal", "body", "neck")
    s.tube(c + f @ vec(0, -0.22, 0), c + f @ vec(0, -0.44, 0), 0.010, 0.006, "metal", "body", "needle")
    s.ellipsoid(c + f @ vec(0, -0.46, 0), (0.020, 0.024, 0.020), "main", "body", group="drop")
    return {"main": "#5fd08a"}


def pill(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-52), vec(-0.05, 0.30, 0)
    s.tube(c + f @ vec(0, -0.17, 0), c, 0.125, 0.125, "eye_white", "body", "low")
    s.tube(c, c + f @ vec(0, 0.17, 0), 0.132, 0.132, "main", "body", "high")
    s.ellipsoid(c + f @ vec(-0.05, 0.15, 0.105), (0.026, 0.070, 0.020), "eye_white", "body", f, "shine")
    s.ellipsoid(vec(0.24, 0.10, 0.16), (0.105, 0.042, 0.105), "sky", "body", group="tablet")
    s.box(vec(0.24, 0.142, 0.16), (0.075, 0.006, 0.010), "outline", "body", rot_y(30), "line")
    return {"main": "#e0403a", "sky": "#8fd0ee"}


def stethoscope(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        chain(s, [vec(sign * 0.13, 0.80, 0), vec(sign * 0.19, 0.70, 0), vec(sign * 0.17, 0.54, 0),
                  vec(0, 0.40, 0)], 0.018, 0.020, "metal", f"ear{sign}")
        s.ellipsoid(vec(sign * 0.115, 0.815, 0), (0.034, 0.026, 0.026), "outline", "body",
                    group=f"tip{sign}")
    spots = [vec(0, 0.41, 0)]
    for t in np.linspace(0, 1, 16):
        a = np.pi * (1 + 1.05 * t)
        spots.append(vec(0.14 + 0.14 * np.cos(a), 0.22 + 0.17 * np.sin(a), 0.02))
    chain(s, spots, 0.030, 0.030, "main", "hose")
    c = vec(0.27, 0.33, 0.03)
    s.ellipsoid(c, (0.105, 0.105, 0.036), "metal", "body", group="chest")
    s.ellipsoid(c + vec(0, 0, 0.022), (0.072, 0.072, 0.026), "eye_white", "body", group="skin")
    return {"main": "#3a6ac8"}


def stretcher(s: Scene, r: random.Random) -> Colours:
    for x in (-0.13, 0.13):
        for z in (-0.28, 0.28):
            s.ellipsoid(vec(x, 0.035, z), (0.020, 0.036, 0.036), "tyre", "legs", group=f"w{x}{z}")
        s.tube(vec(x, 0.05, -0.28), vec(x, 0.28, 0.22), 0.014, 0.014, "metal", "legs", f"a{x}")
        s.tube(vec(x, 0.05, 0.28), vec(x, 0.28, -0.22), 0.014, 0.014, "metal", "legs", f"b{x}")
        s.tube(vec(x * 1.35, 0.37, -0.22), vec(x * 1.35, 0.37, 0.16), 0.012, 0.012, "metal", "body",
               f"rail{x}")
    s.box(vec(0, 0.285, 0), (0.17, 0.016, 0.38), "metal", "body", group="frame")
    s.box(vec(0, 0.325, 0.05), (0.155, 0.030, 0.32), "main", "body", group="mattress")
    s.box(vec(0, 0.380, -0.30), (0.150, 0.022, 0.110), "main", "body", rot_x(38), "back")
    s.ellipsoid(vec(0, 0.430, -0.27), (0.110, 0.034, 0.060), "eye_white", "body", rot_x(38), "pillow")
    for z in (-0.06, 0.18):
        s.box(vec(0, 0.350, z), (0.162, 0.014, 0.026), "gunmetal", "body", group=f"belt{z}")
    return {"main": "#d8503f"}


def tube_rack(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.030, 0), (0.34, 0.030, 0.10), "wood", "rack", group="base")
    s.box(vec(0, 0.310, 0), (0.34, 0.018, 0.10), "wood", "rack", group="shelf")
    for x in (-0.32, 0.32):
        s.box(vec(x, 0.17, 0), (0.020, 0.150, 0.09), "wood", "rack", group=f"side{x}")
    for i, (x, mat, high) in enumerate(((-0.19, "main", 0.34), (0, "flame", 0.24), (0.19, "sky", 0.40))):
        s.tube(vec(x, 0.12, 0), vec(x, 0.52, 0), 0.066, 0.066, "glass", "body", f"glass{i}")
        s.tube(vec(x, 0.12, 0.010), vec(x, high, 0.010), 0.063, 0.063, mat, "body", f"drink{i}")
        s.ellipsoid(vec(x, 0.535, 0), (0.078, 0.018, 0.078), "eye_white", "body", group=f"lip{i}")
        s.box(vec(x, 0.310, 0.090), (0.070, 0.018, 0.014), "wood", "rack", group="shelf")
    for x, y, w in ((-0.20, 0.61, 0.024), (-0.16, 0.68, 0.018), (0.19, 0.62, 0.020)):
        s.ellipsoid(vec(x, y, 0), (w,) * 3, "main" if x < 0 else "sky", "body", group=f"b{y}")
    return {"main": "#6fd04a", "flame": "#e0508a", "sky": "#4aa8f0", "glass": "#d6ecf4"}


# --- the police -------------------------------------------------------------------------------------
def siren(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.09, 0.24, 0.23, "gunmetal", "base")
    round_wall(s, 0.09, 0.33, 0.180, 0.170, "main", "lamp")
    s.ellipsoid(vec(0, 0.33, 0), (0.170, 0.110, 0.170), "main", "body", group="lamp")
    s.ellipsoid(vec(-0.02, 0.26, 0.120), (0.070, 0.090, 0.060), "flame_core", "body", group="light")
    s.ellipsoid(vec(-0.02, 0.27, 0.165), (0.032, 0.046, 0.026), "eye_white", "body", group="core")
    for a in (-62, -31, 0, 31, 62):
        f = rot_z(-a)
        s.tube(vec(0, 0.28, 0) + f @ vec(0, 0.27, 0), vec(0, 0.28, 0) + f @ vec(0, 0.37, 0), 0.022,
               0.014, "flame_core", "rays", f"ray{a}")
    return {"main": "#e8302e"}


def handcuffs(s: Scene, r: random.Random) -> Colours:
    for sign, y in ((-1, 0.36), (1, 0.28)):
        c = vec(sign * 0.215, y, 0)
        loop(s, c, 0.150, 0.034, "main", f"cuff{sign}")
        s.box(c + rot_z(sign * 62) @ vec(0, 0.165, 0), (0.066, 0.046, 0.044), "main", "body",
              rot_z(sign * 62), f"lock{sign}")
        s.ellipsoid(c + rot_z(sign * 62) @ vec(0, 0.165, 0) + vec(0, 0, 0.046), (0.014, 0.018, 0.006),
                    "outline", "body", group=f"hole{sign}")
    for i, t in enumerate(np.linspace(0, 1, 5)):
        s.ellipsoid(vec(-0.050 + 0.10 * t, 0.480 - 0.055 * t + 0.03 * np.sin(np.pi * t), 0.02),
                    (0.024, 0.020, 0.020), "dark" if i % 2 else "main", "body", group=f"link{i}")
    return {"main": "#c0cad8", "dark": "#6d788e"}


def badge(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.40, 0)
    for k in range(6):
        f = rot_z(60 * k)
        for t in np.linspace(0, 1, 9):
            s.box(c + f @ vec(0, 0.13 + 0.19 * t, 0), (0.130 * (1 - t) + 0.012, 0.014, 0.024), "main",
                  "body", f, f"point{k}")
        s.ellipsoid(c + f @ vec(0, 0.335, 0), (0.036,) * 3, "main", "body", group=f"ball{k}")
    s.ellipsoid(c, (0.185, 0.185, 0.036), "main", "body", group="disc")
    loop(s, c + vec(0, 0, 0.034), 0.135, 0.013, "dark", "ring")
    for k in range(5):
        f = rot_z(72 * k)
        s.tube(c + vec(0, 0, 0.042), c + f @ vec(0, 0.095, 0) + vec(0, 0, 0.042), 0.036, 0.006, "sky",
               "body", "star")
    return {"main": "#e8b838", "dark": "#9a6a20", "sky": "#3a68c4"}


def banknote(s: Scene, r: random.Random) -> Colours:
    for i, (x, y, z, turn) in enumerate(((-0.05, 0.27, -0.10, 16), (0.0, 0.32, -0.05, 4),
                                         (0.04, 0.36, 0.0, -9))):
        f, c = rot_z(turn), vec(x, y, z)
        s.box(c, (0.39, 0.200, 0.012), "main", "body", f, f"note{i}")
        s.box(c + f @ vec(0, 0, 0.010), (0.345, 0.158, 0.008), "pale", "body", f, f"inner{i}")
    s.ellipsoid(c + f @ vec(0, 0, 0.018), (0.105, 0.125, 0.012), "main", "body", f, "medal")
    for y, sign in ((0.040, 1), (-0.040, -1)):
        s.box(c + f @ vec(0, y, 0.036), (0.046, 0.013, 0.006), "eye_white", "body", f, "sign")
        s.box(c + f @ vec(-0.040 * sign, y * 0.5 + 0.004, 0.036), (0.012, 0.026, 0.006), "eye_white",
              "body", f, "sign")
    s.box(c + f @ vec(0, 0, 0.036), (0.046, 0.012, 0.006), "eye_white", "body", f, "sign")
    s.box(c + f @ vec(0, -0.076, 0.036), (0.046, 0.012, 0.006), "eye_white", "body", f, "sign")
    s.box(c + f @ vec(0, 0.076, 0.036), (0.046, 0.012, 0.006), "eye_white", "body", f, "sign")
    for sx in (-1, 1):
        for sy in (-1, 1):
            s.ellipsoid(c + f @ vec(sx * 0.29, sy * 0.105, 0.018), (0.030, 0.030, 0.008), "main",
                        "body", f, f"corner{sx}{sy}")
    return {"main": "#3f9a5a", "pale": "#b4e0a8"}


def passport(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-6), vec(0, 0.40, 0)
    s.box(c + f @ vec(0.012, -0.006, -0.030), (0.255, 0.345, 0.022), "eye_white", "body", f, "pages")
    s.box(c, (0.262, 0.355, 0.016), "main", "body", f, "cover")
    front = c + f @ vec(0, 0.045, 0.018)
    loop(s, front, 0.130, 0.013, "gold", "world", f)
    for a in (0, 60, 120):
        d = f @ rot_z(a) @ vec(0, 0.125, 0)
        s.tube(front - d, front + d, 0.009, 0.009, "gold", "body", "world")
    s.box(c + f @ vec(0, 0.255, 0.018), (0.150, 0.018, 0.006), "gold", "body", f, "title")
    for y, w in ((-0.165, 0.110), (-0.215, 0.070)):
        s.box(c + f @ vec(0, y, 0.018), (w, 0.012, 0.006), "gold", "body", f, "lines")
    return {"main": "#24407a"}


# --- the sky ----------------------------------------------------------------------------------------
def planet(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.42, 0)
    for i, t in enumerate(np.linspace(-0.96, 0.96, 25)):
        w = 0.255 * (1 - t * t) ** 0.5
        mat = "pale" if i in (6, 7, 12, 13, 14, 19) else "main"
        s.ellipsoid(c + rot_z(-18) @ vec(0, 0.255 * t, 0), (w, 0.020, w), mat, "body", rot_z(-18),
                    f"band{mat}", (1, 1, 1))
    f = rot_z(-18) @ rot_x(16)
    for far, mat in ((0.345, "gold"), (0.390, "ring"), (0.430, "gold")):
        for a in range(0, 360, 5):
            d = f @ rot_y(a) @ vec(0, 0, far)
            s.ellipsoid(c + d, (0.026, 0.009, 0.026), mat, "ring", group=f"ring{far}")
    s.ellipsoid(c + vec(-0.09, 0.10, 0.215), (0.044, 0.030, 0.018), "pale", "body", rot_z(-18), "storm")
    return {"main": "#d88a4a", "pale": "#f4c88a", "ring": "#b89a78", "gold": "#e8d2a0"}


def comet(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-50), vec(-0.17, 0.20, 0)
    for i, (x, long, w, mat) in enumerate(((0.0, 0.72, 0.150, "main"), (-0.10, 0.52, 0.090, "main"),
                                           (0.10, 0.56, 0.090, "main"), (0, 0.50, 0.090, "pale"))):
        z = 0.05 if mat == "pale" else -0.02
        s.tube(c + f @ vec(x, 0, z), c + f @ vec(x * 1.5, long, z), w, 0.004, mat, "tail", f"tail{i}")
    s.ellipsoid(c, (0.170, 0.170, 0.160), "stone", "body", f, "rock")
    for px, py, pit in ((-0.05, 0.05, 0.042), (0.06, -0.02, 0.034), (-0.03, -0.08, 0.030)):
        s.ellipsoid(c + vec(px, py, 0.140), (pit, pit, 0.022), "dark", "body", group=f"pit{px}")
    for sx, sy in ((0.36, 0.22), (-0.26, 0.62), (0.10, 0.80)):
        for half in ((0.034, 0.008, 0.006), (0.008, 0.034, 0.006)):
            s.box(vec(sx, sy, 0), half, "eye_white", "stars", group=f"star{sx}")
    return {"main": "#4a9af0", "pale": "#c8f0ff", "stone": "#a8aebe", "dark": "#6d758c"}


def black_hole(s: Scene, r: random.Random) -> Colours:
    c, f = vec(0, 0.40, 0), rot_z(-16) @ rot_x(20)
    for w, mat, thick in ((0.41, "cape", 0.030), (0.36, "main", 0.032), (0.31, "gold", 0.030),
                          (0.265, "eye_white", 0.024)):
        for a in range(0, 360, 4):
            d = f @ rot_y(a) @ vec(0, 0, w)
            s.ellipsoid(c + d, (thick, thick * 0.45, thick), mat, "disc", group=f"disc{w}")
    for w, mat in ((0.235, "gold"), (0.215, "eye_white")):  # the light that bends over the top
        loop(s, c + vec(0, 0, -0.03), w, 0.022, mat, f"halo{w}")
    s.ellipsoid(c, (0.200,) * 3, "outline", "body", group="hole")
    return {"main": "#f0862a", "cape": "#b0305a"}


def space_station(s: Scene, r: random.Random) -> Colours:
    c, f = vec(0, 0.42, 0), rot_z(12) @ rot_x(28)
    for a in range(0, 360, 6):  # a wheel that turns to make weight
        d = f @ rot_y(a) @ vec(0, 0, 0.36)
        s.ellipsoid(c + d, (0.050, 0.042, 0.050), "eye_white" if (a // 30) % 2 else "main", "wheel",
                    group=f"wheel{a // 30}")
        if a % 30 == 12:
            s.ellipsoid(c + f @ rot_y(a) @ vec(0, 0.010, 0.405), (0.016, 0.014, 0.016), "glass", "wheel",
                        group=f"w{a}")
    for a in (0, 90, 180, 270):
        s.tube(c, c + f @ rot_y(a) @ vec(0, 0, 0.34), 0.024, 0.024, "metal", "wheel", f"spoke{a}")
    s.tube(c + f @ vec(0, -0.19, 0), c + f @ vec(0, 0.17, 0), 0.085, 0.085, "main", "body", "hub")
    s.ellipsoid(c + f @ vec(0, 0.20, 0), (0.075, 0.060, 0.075), "glass", "body", f, "dome")
    s.tube(c + f @ vec(0, 0.02, 0), c + f @ vec(0, 0.05, 0), 0.094, 0.094, "cape", "body", "band")
    s.tube(c + f @ vec(0, 0.24, 0), c + f @ vec(0, 0.38, 0), 0.010, 0.006, "metal", "body", "mast")
    for sign in (-1, 1):
        s.box(c + f @ vec(sign * 0.18, -0.20, 0), (0.115, 0.008, 0.060), "sky", "body", f,
              f"panel{sign}")
    s.ellipsoid(c + f @ vec(0, 0.39, 0), (0.018,) * 3, "flame", "body", group="lamp")
    return {"main": "#b4becc", "glass": "#7fd4f4", "cape": "#e8752a", "sky": "#3a5ac0",
            "flame": "#f0443a"}


TRINKETS: list[tuple[str, str, float, Builder]] = [
    ("skull", r"caveira|\bcranios?\b|\bskull", 20, skull),
    ("pot_of_gold", r"potes? de (?:ouro|moedas)|pot of gold", 0, pot_of_gold),
    ("fireball", r"bolas? de fogo|fire ?ball", 0, fireball), ("totem", r"\btotem|\btotens", 14, totem),
    ("candelabra", r"candelabro|castical|candelabra", 0, candelabra),
    ("carriage", r"carruagem|carruagens|diligencia|\bcarriage|stagecoach", 58, carriage),
    ("sled", r"\btreno\b|\btrenos\b|\bsled\b|\bsleigh", 56, sled),
    ("surfboard", r"pranchas? de surfe?|surf ?board", 18, surfboard),
    ("skates", r"\bpatins\b|roller ?(?:skates?|blades?)", 44, skates),
    ("bowling_ball", r"bolas? de boliche|bowling ball", 0, bowling_ball),
    ("bowling_pin", r"pinos? de boliche|bowling pin|\bboliche", 0, bowling_pin),
    ("target", r"\balvos?\b|\btarget|bullseye", 20, target),
    ("chessboard", r"tabuleiros?\b|chess ?board", 30, chessboard),
    ("boxing_gloves", r"luvas? de boxe|boxing glove", 0, boxing_gloves),
    ("casino_chip", r"fichas? (?:de|do) (?:cassino|poquer|poker)|casino chip|poker chip", 0,
     casino_chip),
    ("slot_machine", r"caca.?niquel|caca.?niqueis|slot machine", 22, slot_machine),
    ("microwave", r"micro.?ondas|microwave", 22, microwave),
    ("washing_machine", r"maquinas? de lavar|lavadora|washing machine", 24, washing_machine),
    ("fan", r"ventilador|electric fan|\bfan\b", 22, fan),
    ("air_conditioner", r"ar.?condicionado|air ?condition", 18, air_conditioner),
    ("light_bulb", r"\blampadas?\b|light ?bulb", 0, light_bulb),
    ("screw", r"\bparafusos?\b|\bscrews?\b", 0, screw),
    ("magnet", r"\bimas?\b|\bmagnet", 14, magnet),
    ("syringe", r"\bseringa|syringe|\bvacina", 0, syringe),
    ("pill", r"comprimidos?\b|\bpilulas?\b|\bpills?\b", 0, pill),
    ("stethoscope", r"estetoscopio|stethoscope", 0, stethoscope),
    ("stretcher", r"\bmacas? (?:de hospital|hospitalar|de ambulancia)|stretcher|gurney", 56, stretcher),
    ("test_tube", r"tubos? de ensaio|test ?tube", 14, tube_rack),
    ("siren", r"\bsirenes?\b|\bsiren\b|giroflex", 0, siren),
    ("handcuffs", r"\balgemas?\b|handcuff", 0, handcuffs),
    ("badge", r"distintivo|estrela de xerife|\bbadge|sheriff star", 0, badge),
    ("banknote", r"notas? de (?:dinheiro|dolar|reais|cem)|\bcedulas?\b|\bdinheiro\b|banknote|\bcash\b",
     0, banknote),
    ("passport", r"passaporte|passport", 0, passport),
    ("planet", r"\bplanetas?\b|\bsaturno|\bplanet", 0, planet),
    ("comet", r"\bcometas?\b|\bcomet\b|estrela cadente|shooting star", 0, comet),
    ("black_hole", r"buracos? negros?|black hole", 0, black_hole),
    ("space_station", r"esta(?:cao|coes) espacia(?:l|is)|space station", 0, space_station),
]
