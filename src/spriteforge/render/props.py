"""Objects, weapons and scenery items built from the same primitives as characters."""

from __future__ import annotations

import random
import re
from collections.abc import Callable

import numpy as np

from spriteforge.domain.prompt import DEFAULT_MATERIALS, WEAPON_WORDS, normalise, read_colors
from spriteforge.render.equipment import add_weapon
from spriteforge.render.raster import Scene, rot_x, rot_y, rot_z, vec

Builder = Callable[[Scene, random.Random], dict[str, str]]


def _chest(s: Scene, r: random.Random) -> dict[str, str]:
    turn = rot_y(28)
    s.box(vec(0, 0.17, 0), (0.33, 0.17, 0.22), "main", "body", turn)
    for t in np.linspace(-1, 1, 25):
        s.ellipsoid(turn @ vec(0.33 * t, 0.36, 0), (0.03, 0.17, 0.22), "main", "lid", turn,
                    shade=(0, 1, 1))
    for x in (-0.27, 0, 0.27):
        s.box(turn @ vec(x, 0.18, 0), (0.03, 0.19, 0.235), "metal", "trim", turn, "band")
        for a in np.linspace(-90, 90, 15):
            s.ellipsoid(turn @ vec(x, 0.36 + 0.18 * np.cos(np.radians(a)),
                                   0.23 * np.sin(np.radians(a))), (0.032, 0.022, 0.03), "metal",
                        "trim", turn, "band", (0, 1, 1))
    s.box(turn @ vec(0, 0.32, 0.235), (0.05, 0.065, 0.025), "gold", "trim", turn, "lock")
    return {"main": "#8a5a30"}


def _barrel(s: Scene, r: random.Random) -> dict[str, str]:
    for t in np.linspace(0, 1, 24):
        w = 0.21 + 0.065 * np.sin(np.pi * t)
        band = 0.16 < t < 0.26 or 0.74 < t < 0.84
        s.ellipsoid(vec(0, 0.04 + 0.6 * t, 0), (w + 0.008 * band, 0.03, w + 0.008 * band),
                    "metal" if band else "main", "body", group=f"b{band}{t > 0.5}", shade=(1, 0, 1))
    s.ellipsoid(vec(0, 0.665, 0), (0.18, 0.012, 0.18), "leather", "lid")
    return {"main": "#9a6233"}


def _crate(s: Scene, r: random.Random) -> dict[str, str]:
    turn = rot_y(32)
    s.box(vec(0, 0.28, 0), (0.26, 0.26, 0.26), "leather", "body", turn)
    for a in (-1, 1):
        for b in (-1, 1):
            s.box(turn @ vec(a * 0.25, 0.28, b * 0.25), (0.045, 0.29, 0.045), "main", "trim", turn,
                  "frame")
            s.box(turn @ vec(0, 0.28 + a * 0.25, b * 0.25), (0.29, 0.045, 0.045), "main", "trim", turn,
                  "frame")
            s.box(turn @ vec(a * 0.25, 0.28 + b * 0.25, 0), (0.045, 0.045, 0.29), "main", "trim", turn,
                  "frame")
    s.box(turn @ vec(0, 0.28, 0.262), (0.31, 0.035, 0.012), "main", "trim", turn @ rot_z(45), "brace")
    return {"main": "#b57c43"}


def _potion(s: Scene, r: random.Random) -> dict[str, str]:
    s.ellipsoid(vec(0, 0.24, 0), (0.24, 0.23, 0.22), "main", "liquid")
    s.tube(vec(0, 0.42, 0), vec(0, 0.60, 0), 0.075, 0.075, "glass", "glass")
    s.ellipsoid(vec(0, 0.60, 0), (0.11, 0.03, 0.11), "glass", "glass", group="lip")
    s.tube(vec(0, 0.62, 0), vec(0, 0.70, 0), 0.065, 0.07, "wood", "cork")
    s.ellipsoid(vec(-0.10, 0.33, 0.17), (0.035, 0.055, 0.03), "eye_white", "liquid")
    return {"main": r.choice(["#d23b4e", "#3a7fd0", "#4bb058", "#9a51c4"]), "glass": "#bcd8e2"}


def _tree(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0, 0), vec(0, 0.42, 0), 0.085, 0.06, "wood", "trunk")
    for turn in (40, 160, 280):
        d = rot_y(turn) @ vec(0, 0, 1)
        s.tube(vec(0, 0.05, 0), d * 0.15 + vec(0, 0.02, 0), 0.05, 0.02, "wood", "trunk")
    for i in range(11):
        a = i * 137.5 + r.uniform(-15, 15)
        h = 0.40 + 0.40 * i / 10
        d = rot_y(a) @ vec(0, 0, 0.23 * (1 - (i / 10) ** 2) + 0.03)
        size = r.uniform(0.17, 0.21) * (1 - 0.15 * i / 10)
        s.ellipsoid(d + vec(0, h, 0), (size, size * 0.85, size), "main", "leaves", group=f"l{i}")
    return {"main": "#3f8f43"}


def _pine(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0, 0), vec(0, 0.25, 0), 0.06, 0.05, "wood", "trunk")
    for tier in range(4):
        for t in np.linspace(0, 1, 9):
            w = (0.32 - 0.055 * tier) * (1 - 0.8 * t)
            s.ellipsoid(vec(0, 0.18 + 0.18 * tier + 0.24 * t, 0), (w, 0.03, w), "main", "leaves",
                        group=f"tier{tier}", shade=(1, 0.25, 1))
    return {"main": "#2f7352"}


def _rock(s: Scene, r: random.Random) -> dict[str, str]:
    for _i in range(6):
        x, z = r.uniform(-0.2, 0.2), r.uniform(-0.12, 0.12)
        size = r.uniform(0.14, 0.23)
        tilt = rot_y(r.uniform(0, 90)) @ rot_x(r.uniform(-25, 25)) @ rot_z(r.uniform(-25, 25))
        s.box(vec(x, size * 0.62, z), (size, size * 0.72, size * 0.85), "main", "body", tilt, "rock")
    return {"main": "#868b98"}


def _coin(s: Scene, r: random.Random) -> dict[str, str]:
    c, f = vec(0, 0.34, 0), rot_y(-22) @ rot_x(90)
    for t in np.linspace(-0.035, 0.035, 5):
        s.ellipsoid(c + f @ vec(0, t, 0), (0.30, 0.03, 0.30), "main", "body", f, "rim")
    s.ellipsoid(c + f @ vec(0, 0.05, 0), (0.22, 0.03, 0.22), "main", "body", f, "face")
    s.box(c + f @ vec(0, 0.085, 0), (0.045, 0.02, 0.12), "gold", "body", f, "mark")
    return {"main": "#e8b838"}


def _gem(s: Scene, r: random.Random) -> dict[str, str]:
    for i in range(6):
        f = rot_y(i * 60 + 12)
        s.box(vec(0, 0.36, 0) + f @ vec(0, -0.10, 0.08), (0.115, 0.23, 0.05), "main", "body",
              f @ rot_x(33), "gem")
        s.box(vec(0, 0.36, 0) + f @ vec(0, 0.13, 0.12), (0.115, 0.09, 0.05), "main", "body",
              f @ rot_x(-42), "gem")
    s.box(vec(0, 0.45, 0), (0.12, 0.08, 0.12), "main", "body", rot_y(20), "gem")
    return {"main": r.choice(["#3fa9e0", "#d2425f", "#46b86a", "#a056d0"])}


def _key(s: Scene, r: random.Random) -> dict[str, str]:
    for a in np.arange(0, 360, 15):
        s.ellipsoid(vec(0.13 * np.cos(np.radians(a)), 0.60 + 0.13 * np.sin(np.radians(a)), 0),
                    (0.045,) * 3, "main", "body")
    s.tube(vec(0, 0.46, 0), vec(0, 0.06, 0), 0.04, 0.04, "main", "body")
    s.box(vec(0.09, 0.10, 0), (0.08, 0.03, 0.03), "main", "body")
    s.box(vec(0.075, 0.20, 0), (0.065, 0.03, 0.03), "main", "body")
    return {"main": "#e0ac35"}


def _campfire(s: Scene, r: random.Random) -> dict[str, str]:
    for i in range(9):
        d = rot_y(i * 40) @ vec(0, 0, 0.27)
        s.ellipsoid(d + vec(0, 0.05, 0), (0.075, 0.06, 0.065), "stone", "stones", group=f"s{i}")
    for a in (25, 90, 155):
        d = rot_y(a) @ vec(0, 0, 0.22)
        s.tube(d + vec(0, 0.04, 0), vec(0, 0.13, 0) - d * 0.25, 0.04, 0.035, "wood", "logs", f"g{a}")
    for x, z, h, w in ((0, 0, 0.52, 0.13), (-0.10, 0.03, 0.33, 0.09), (0.10, 0.02, 0.38, 0.09)):
        s.tube(vec(x, 0.14, z), vec(x * 0.8, 0.14 + h, z), w, 0.012, "flame", "fire")
        s.tube(vec(x, 0.13, z + 0.07), vec(x * 0.8, 0.13 + h * 0.5, z + 0.07), w * 0.55, 0.01,
               "flame_core", "fire", "core")
    return {"main": "#e8702a", "stone": "#7d8291"}


def _mushroom(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0.04, 0), vec(0, 0.33, 0), 0.10, 0.075, "bone", "stem")
    s.ellipsoid(vec(0, 0.40, 0), (0.29, 0.20, 0.28), "main", "cap")
    s.ellipsoid(vec(0, 0.33, 0), (0.30, 0.07, 0.29), "main", "cap")
    for x, y, z in ((-0.13, 0.50, 0.17), (0.12, 0.44, 0.23), (0.02, 0.58, 0.07), (-0.23, 0.40, 0.12)):
        s.ellipsoid(vec(x, y, z), (0.042, 0.036, 0.03), "eye_white", "cap")
    return {"main": "#c93f3a"}


def _bush(s: Scene, r: random.Random) -> dict[str, str]:
    for i in range(9):
        a = i * 137.5
        d = rot_y(a) @ vec(0, 0, 0.20 * np.sqrt(i / 8))
        s.ellipsoid(d + vec(0, 0.17 + 0.08 * (1 - i / 8), 0), (0.16, 0.14, 0.15), "main", "leaves",
                    group=f"l{i}")
    return {"main": "#4c9a48"}


def _sign(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0, 0), vec(0, 0.4, 0), 0.045, 0.045, "wood", "post")
    s.box(vec(0, 0.46, 0.03), (0.30, 0.16, 0.035), "main", "board")
    for y in (0.52, 0.46, 0.40):
        s.box(vec(-0.03 * (y < 0.42), 0.0 + y, 0.07), (0.20 - 0.05 * (y < 0.42), 0.011, 0.01), "wood",
              "board", group="text")
    return {"main": "#b98448"}


def _torch(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0.05, 0), vec(0, 0.42, 0), 0.04, 0.055, "wood", "handle")
    s.ellipsoid(vec(0, 0.42, 0), (0.085, 0.045, 0.085), "metal", "handle", group="ring")
    s.tube(vec(0, 0.52, 0), vec(0.02, 0.82, 0), 0.12, 0.015, "flame", "fire")
    s.tube(vec(0, 0.49, 0.07), vec(0, 0.64, 0.07), 0.07, 0.015, "flame_core", "fire", "core")
    return {"main": "#e8702a"}


def _house(s: Scene, r: random.Random) -> dict[str, str]:
    turn = rot_y(24)
    s.box(vec(0, 0.17, 0), (0.29, 0.17, 0.23), "bone", "walls", turn)
    for sign in (-1, 1):
        s.box(turn @ vec(0, 0.45, sign * 0.13), (0.34, 0.025, 0.205), "main", "roof",
              turn @ rot_x(sign * 42), f"roof{sign}")
        s.box(turn @ vec(sign * 0.28, 0.17, 0.225), (0.025, 0.17, 0.02), "wood", "walls", turn, "beam")
    for t in np.linspace(0, 1, 9):
        s.box(turn @ vec(0, 0.34 + 0.21 * t, 0), (0.285, 0.016, 0.235 * (1 - t)), "bone", "walls", turn)
    s.box(turn @ vec(0.02, 0.12, 0.235), (0.07, 0.125, 0.012), "wood", "door", turn)
    s.box(turn @ vec(-0.17, 0.19, 0.235), (0.05, 0.05, 0.01), "glow", "window", turn)
    s.box(turn @ vec(0.19, 0.19, 0.235), (0.05, 0.05, 0.01), "glow", "window", turn)
    s.box(turn @ vec(0.17, 0.62, -0.08), (0.045, 0.10, 0.045), "stone", "chimney", turn)
    return {"main": "#b5483c", "stone": "#7d8291", "glow": "#ffd97a"}


def _heart(s: Scene, r: random.Random) -> dict[str, str]:
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.13, 0.46, 0), (0.17, 0.17, 0.12), "main", "body")
        s.tube(vec(sign * 0.15, 0.42, 0), vec(0, 0.13, 0), 0.155, 0.02, "main", "body")
    s.ellipsoid(vec(-0.16, 0.54, 0.11), (0.05, 0.04, 0.02), "eye_white", "body")
    return {"main": "#d8384c"}


def _bomb(s: Scene, r: random.Random) -> dict[str, str]:
    s.ellipsoid(vec(0, 0.27, 0), (0.26, 0.26, 0.26), "main", "body")
    s.tube(vec(0.10, 0.46, 0), vec(0.13, 0.55, 0), 0.075, 0.075, "metal", "cap")
    s.tube(vec(0.13, 0.55, 0), vec(0.24, 0.68, 0), 0.022, 0.02, "bone", "fuse")
    s.ellipsoid(vec(0.25, 0.70, 0), (0.055,) * 3, "flame_core", "fuse", group="spark")
    return {"main": "#3b3d4d"}


def _wheels(s: Scene, x: float, r: float, *at: float) -> None:
    for z in at:
        for sign in (-1, 1):
            s.ellipsoid(vec(sign * x, r, z), (r * 0.45, r, r), "tyre", "wheels", group=f"w{sign}{z}")
            s.ellipsoid(vec(sign * (x + r * 0.38), r, z), (r * 0.16, r * 0.5, r * 0.5), "metal",
                        "wheels", group=f"h{sign}{z}")


# Vehicles point towards +z, so rotating them by a direction's yaw faces them that way.
def _car(s: Scene, r: random.Random) -> dict[str, str]:
    _wheels(s, 0.20, 0.085, -0.27, 0.27)
    s.box(vec(0, 0.15, 0), (0.20, 0.07, 0.44), "main", "body")
    s.ellipsoid(vec(0, 0.17, 0.40), (0.195, 0.07, 0.10), "main", "body", group="nose")
    s.box(vec(0, 0.215, -0.06), (0.165, 0.055, 0.20), "glass", "cabin")
    s.box(vec(0, 0.275, -0.07), (0.15, 0.014, 0.15), "main", "cabin", group="roof")
    s.box(vec(0, 0.225, 0.29), (0.045, 0.006, 0.14), "eye_white", "body", group="stripe")
    s.box(vec(0, 0.292, -0.07), (0.045, 0.006, 0.14), "eye_white", "body", group="stripe")
    s.box(vec(0, 0.27, -0.42), (0.19, 0.012, 0.045), "main", "body", group="wing")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.13, 0.18, 0.475), (0.04, 0.03, 0.025), "gold", "lights")
        s.box(vec(sign * 0.13, 0.18, -0.445), (0.04, 0.02, 0.01), "flame", "lights")
    return {"main": "#d23b3b", "glass": "#7fb4d8"}


def _truck(s: Scene, r: random.Random) -> dict[str, str]:
    _wheels(s, 0.20, 0.09, -0.36, -0.14, 0.32)
    s.box(vec(0, 0.13, 0), (0.17, 0.03, 0.46), "gunmetal", "frame")
    s.box(vec(0, 0.33, -0.15), (0.21, 0.18, 0.32), "bone", "cargo")
    s.box(vec(0, 0.27, 0.33), (0.20, 0.13, 0.13), "main", "cabin")
    s.box(vec(0, 0.32, 0.45), (0.17, 0.06, 0.02), "glass", "cabin", rot_x(-12), "window")
    s.box(vec(0, 0.17, 0.46), (0.19, 0.03, 0.02), "metal", "cabin", group="bumper")
    return {"main": "#d9a52e", "glass": "#7fb4d8"}


def _motorcycle(s: Scene, r: random.Random) -> dict[str, str]:
    for z in (-0.28, 0.28):
        s.ellipsoid(vec(0, 0.13, z), (0.045, 0.13, 0.13), "tyre", "wheels", group=f"w{z}")
        s.ellipsoid(vec(0, 0.13, z), (0.055, 0.06, 0.06), "metal", "wheels", group=f"h{z}")
    s.tube(vec(0, 0.17, -0.22), vec(0, 0.27, 0.14), 0.055, 0.085, "main", "body")
    s.ellipsoid(vec(0, 0.31, -0.12), (0.06, 0.035, 0.15), "leather", "seat")
    s.tube(vec(0, 0.13, 0.28), vec(0, 0.40, 0.17), 0.022, 0.022, "metal", "body", "fork")
    s.tube(vec(-0.15, 0.41, 0.15), vec(0.15, 0.41, 0.15), 0.018, 0.018, "gunmetal", "body", "bar")
    s.ellipsoid(vec(0, 0.34, 0.23), (0.05, 0.05, 0.04), "gold", "lights")
    return {"main": "#3f9a4a"}


def _tank(s: Scene, r: random.Random) -> dict[str, str]:
    for sign in (-1, 1):
        for z in np.linspace(-0.32, 0.32, 9):
            s.ellipsoid(vec(sign * 0.23, 0.09, z), (0.075, 0.09, 0.075), "tyre", "tracks",
                        group=f"t{sign}{z:.2f}")
    s.box(vec(0, 0.17, 0), (0.22, 0.07, 0.38), "main", "body")
    s.ellipsoid(vec(0, 0.28, -0.05), (0.17, 0.09, 0.19), "main", "turret")
    s.tube(vec(0, 0.29, 0.10), vec(0, 0.31, 0.56), 0.034, 0.028, "main", "turret", "gun")
    s.tube(vec(0, 0.31, 0.56), vec(0, 0.312, 0.62), 0.042, 0.042, "gunmetal", "turret", "muzzle")
    s.ellipsoid(vec(0.05, 0.36, -0.08), (0.06, 0.03, 0.06), "gunmetal", "turret", group="hatch")
    return {"main": "#66794a"}


def _spaceship(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0.2, -0.30), vec(0, 0.2, 0.18), 0.11, 0.095, "bone", "body")
    s.tube(vec(0, 0.2, 0.18), vec(0, 0.19, 0.52), 0.095, 0.015, "main", "body", "nose")
    s.ellipsoid(vec(0, 0.28, 0.08), (0.06, 0.06, 0.13), "glass", "cockpit")
    for sign in (-1, 1):
        for t in np.linspace(0, 1, 8):
            s.box(vec(sign * (0.09 + 0.34 * t), 0.19, -0.08 - 0.16 * t),
                  (0.03, 0.018, 0.17 - 0.10 * t), "main", "wings", group=f"wing{sign}")
        s.tube(vec(sign * 0.42, 0.20, -0.30), vec(sign * 0.42, 0.20, 0.04), 0.025, 0.018, "metal",
               "wings", f"gun{sign}")
        s.tube(vec(sign * 0.09, 0.2, -0.24), vec(sign * 0.09, 0.2, -0.38), 0.05, 0.06, "gunmetal",
               "engine", f"e{sign}")
        s.tube(vec(sign * 0.09, 0.2, -0.38), vec(sign * 0.09, 0.2, -0.55), 0.045, 0.01, "flame",
               "fire", f"f{sign}")
        s.tube(vec(sign * 0.09, 0.23, -0.38), vec(sign * 0.09, 0.22, -0.46), 0.026, 0.01,
               "flame_core", "fire", f"c{sign}")
    return {"main": "#3a68c4", "glass": "#7fe3ff"}


def _ufo(s: Scene, r: random.Random) -> dict[str, str]:
    s.ellipsoid(vec(0, 0.22, 0), (0.42, 0.075, 0.42), "metal", "body")
    s.ellipsoid(vec(0, 0.25, 0), (0.28, 0.07, 0.28), "main", "body", group="top")
    s.ellipsoid(vec(0, 0.32, 0), (0.17, 0.15, 0.17), "glass", "dome")
    for a in range(0, 360, 45):
        s.ellipsoid(rot_y(a) @ vec(0, 0, 0.36) + vec(0, 0.25, 0), (0.035,) * 3, "flame_core",
                    "lights", group=f"l{a}")
    return {"main": "#5aa84f", "glass": "#a8e8d8"}


def _plane(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0.22, -0.42), vec(0, 0.22, 0.34), 0.035, 0.085, "main", "body")
    s.ellipsoid(vec(0, 0.22, 0.36), (0.08, 0.08, 0.08), "metal", "body", group="nose")
    s.box(vec(0, 0.23, 0.10), (0.46, 0.014, 0.095), "main", "wings")
    s.box(vec(0, 0.24, -0.38), (0.18, 0.012, 0.055), "main", "wings", group="tail")
    s.box(vec(0, 0.32, -0.40), (0.012, 0.09, 0.05), "main", "wings", group="fin")
    s.ellipsoid(vec(0, 0.30, 0.08), (0.05, 0.05, 0.11), "glass", "cockpit")
    s.box(vec(0, 0.22, 0.45), (0.17, 0.018, 0.008), "wood", "propeller", rot_z(25))
    return {"main": "#8a92a3", "glass": "#7fb4d8"}


def _boat(s: Scene, r: random.Random) -> dict[str, str]:
    for t in np.linspace(-1, 1, 17):
        w = 0.17 * (1 - max(t, 0) ** 2.2) + 0.01
        s.ellipsoid(vec(0, 0.13, 0.42 * t), (w, 0.10, 0.05), "main", "hull", shade=(1, 1, 0.1))
        s.ellipsoid(vec(0, 0.20, 0.42 * t), (w * 1.05, 0.02, 0.05), "wood", "hull", group="deck",
                    shade=(0.2, 1, 0.1))
    s.tube(vec(0, 0.2, 0.02), vec(0, 0.78, 0.02), 0.022, 0.016, "wood", "mast")
    for t in np.linspace(0, 1, 12):
        s.box(vec(0, 0.32 + 0.40 * t, -0.03 - 0.13 * (1 - t)), (0.012, 0.02, 0.15 * (1 - t) + 0.012),
              "eye_white", "sail")
    return {"main": "#8a5a34"}


def _asteroid(s: Scene, r: random.Random) -> dict[str, str]:
    for _ in range(12):
        d = np.array([r.gauss(0, 1) for _ in range(3)])
        d = d / np.linalg.norm(d) * 0.16
        size = r.uniform(0.15, 0.21)
        s.ellipsoid(vec(0, 0.36, 0) + d, (size, size, size), "main", "body")
    for _ in range(7):
        d = np.array([r.gauss(0, 1), r.gauss(0.3, 1), abs(r.gauss(0, 1))])
        s.ellipsoid(vec(0, 0.36, 0) + d / np.linalg.norm(d) * 0.31, (r.uniform(0.04, 0.07),) * 3,
                    "stone", "body", group="crater")
    return {"main": "#8d8179", "stone": "#5f5650"}


def _missile(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0.2, -0.26), vec(0, 0.2, 0.22), 0.07, 0.07, "bone", "body")
    s.tube(vec(0, 0.2, 0.22), vec(0, 0.2, 0.42), 0.07, 0.01, "main", "body", "tip")
    for a in (45, 135, 225, 315):
        s.box(vec(0, 0.2, -0.24) + rot_z(a) @ vec(0, 0.09, 0), (0.01, 0.06, 0.07), "main", "fins",
              rot_z(a), f"fin{a}")
    s.tube(vec(0, 0.2, -0.28), vec(0, 0.2, -0.46), 0.05, 0.01, "flame", "fire")
    return {"main": "#c93f3a"}


def _ball(s: Scene, r: random.Random) -> dict[str, str]:
    s.ellipsoid(vec(0, 0.3, 0), (0.29,) * 3, "main", "body")
    return {"main": "#e07a2e"}


def _basketball(s: Scene, r: random.Random) -> dict[str, str]:
    _ball(s, r)
    for a in np.arange(0, 360, 6):
        c, n = 0.293 * np.cos(np.radians(a)), 0.293 * np.sin(np.radians(a))
        for at in (vec(c, n, 0), vec(0, c, n), vec(c, 0, n)):
            s.ellipsoid(vec(0, 0.3, 0) + rot_y(20) @ rot_x(18) @ at, (0.014,) * 3, "tyre", "lines")
    return {"main": "#e07a2e"}


def _soccer(s: Scene, r: random.Random) -> dict[str, str]:
    _ball(s, r)
    g = (1 + 5 ** 0.5) / 2
    turn = rot_y(12) @ rot_x(20)
    for a in (-1, 1):
        for b in (-g, g):
            for p in (vec(0, a, b), vec(a, b, 0), vec(b, 0, a)):
                s.ellipsoid(vec(0, 0.3, 0) + turn @ (p / np.linalg.norm(p) * 0.225), (0.095,) * 3,
                            "tyre", "patches")
    return {"main": "#eceff2"}


def _cone(s: Scene, r: random.Random) -> dict[str, str]:
    s.box(vec(0, 0.03, 0), (0.24, 0.03, 0.24), "main", "base", rot_y(20))
    for t in np.linspace(0, 1, 16):
        w = 0.17 * (1 - t) + 0.035
        s.ellipsoid(vec(0, 0.07 + 0.52 * t, 0), (w, 0.028, w), "eye_white" if 0.35 < t < 0.62 else
                    "main", "body", group=f"c{0.35 < t < 0.62}{t > 0.5}", shade=(1, 0.1, 1))
    return {"main": "#e8702a"}


def _trophy(s: Scene, r: random.Random) -> dict[str, str]:
    s.box(vec(0, 0.06, 0), (0.17, 0.06, 0.14), "wood", "base", rot_y(15))
    s.tube(vec(0, 0.12, 0), vec(0, 0.30, 0), 0.07, 0.035, "main", "body", "stem")
    for t in np.linspace(0, 1, 9):
        w = 0.07 + 0.15 * t ** 0.6
        s.ellipsoid(vec(0, 0.32 + 0.30 * t, 0), (w, 0.03, w), "main", "body", group="cup",
                    shade=(1, 0.1, 1))
    for sign in (-1, 1):
        for a in np.linspace(-80, 80, 11):
            s.ellipsoid(vec(sign * (0.20 + 0.10 * np.cos(np.radians(a))),
                            0.48 + 0.11 * np.sin(np.radians(a)), 0), (0.024,) * 3, "main", "body",
                        group=f"handle{sign}")
    return {"main": "#e8b838"}


def _spikes(s: Scene, r: random.Random) -> dict[str, str]:
    s.box(vec(0, 0.03, 0), (0.46, 0.03, 0.12), "stone", "base")
    for x in np.linspace(-0.36, 0.36, 4):
        s.tube(vec(x, 0.05, 0), vec(x, 0.42, 0), 0.095, 0.006, "main", "body", f"s{x:.2f}")
    return {"main": "#aab4c2", "stone": "#5f6474"}


def _flag(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(-0.18, 0, 0), vec(-0.18, 0.86, 0), 0.024, 0.02, "metal", "pole")
    s.ellipsoid(vec(-0.18, 0.88, 0), (0.04,) * 3, "gold", "pole", group="top")
    for t in np.linspace(0, 1, 14):
        s.box(vec(-0.15 + 0.42 * t, 0.70 + 0.015 * np.sin(6 * t), 0.03 * np.sin(7 * t)),
              (0.02, 0.13 * (1 - 0.35 * t), 0.012), "main", "cloth", rot_y(-40 * np.cos(7 * t)))
    return {"main": "#d23b3b"}


def _tower(s: Scene, r: random.Random) -> dict[str, str]:
    for i, t in enumerate(np.linspace(0, 1, 9)):
        w = 0.21 - 0.03 * t
        s.ellipsoid(vec(0, 0.06 + 0.60 * t, 0), (w, 0.055, w), "stone", "body", group=f"r{i % 2}",
                    shade=(1, 0.1, 1))
    s.ellipsoid(vec(0, 0.72, 0), (0.25, 0.05, 0.25), "stone", "top", shade=(1, 0.4, 1))
    for a in range(0, 360, 45):
        s.box(rot_y(a) @ vec(0, 0, 0.21) + vec(0, 0.79, 0), (0.05, 0.05, 0.035), "stone", "top",
              rot_y(a), f"m{a}")
    s.box(vec(0, 0.12, 0.19), (0.06, 0.11, 0.03), "wood", "door")
    s.box(vec(0, 0.46, 0.18), (0.022, 0.06, 0.02), "outline", "window")
    s.tube(vec(0, 0.74, 0), vec(0, 1.08, 0), 0.014, 0.012, "wood", "flag", "pole")
    s.box(vec(0.09, 1.0, 0), (0.09, 0.05, 0.008), "main", "flag")
    return {"main": "#3a68c4", "stone": "#8d93a3"}


def _cannon(s: Scene, r: random.Random) -> dict[str, str]:
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.17, 0.15, -0.05), (0.04, 0.15, 0.15), "wood", "wheels",
                    group=f"w{sign}")
        s.ellipsoid(vec(sign * 0.20, 0.15, -0.05), (0.025, 0.05, 0.05), "gold", "wheels",
                    group=f"h{sign}")
    s.tube(vec(0, 0.22, -0.26), vec(0, 0.34, 0.36), 0.12, 0.085, "main", "barrel")
    s.tube(vec(0, 0.335, 0.33), vec(0, 0.345, 0.39), 0.105, 0.105, "main", "barrel", "ring")
    s.ellipsoid(vec(0, 0.345, 0.40), (0.06, 0.06, 0.012), "outline", "barrel", rot_x(-11), "mouth")
    return {"main": "#4d5566"}


def _grenade(s: Scene, r: random.Random) -> dict[str, str]:
    s.ellipsoid(vec(0, 0.24, 0), (0.19, 0.23, 0.18), "main", "body")
    for y in (0.14, 0.24, 0.34):
        s.ellipsoid(vec(0, y, 0), (0.197 - 0.03 * abs(y - 0.24) * 8, 0.012, 0.187), "tyre", "body",
                    group="lines")
    s.box(vec(0, 0.49, 0), (0.06, 0.05, 0.06), "metal", "top")
    s.box(vec(0.12, 0.44, 0), (0.02, 0.12, 0.04), "metal", "top", rot_z(18), "lever")
    return {"main": "#5d7a45"}


def _generic(s: Scene, r: random.Random) -> dict[str, str]:
    s.box(vec(0, 0.24, 0), (0.24, 0.22, 0.20), "main", "body", rot_y(28))
    s.ellipsoid(vec(0, 0.50, 0), (0.16, 0.10, 0.16), "gold", "top")
    return {"main": "#7b539e"}


PROPS: list[tuple[str, str, Builder]] = [
    ("spaceship", r"\bnaves?\b|spaceship|starship|foguete|\brocket", _spaceship),
    ("ufo", r"\bovni|\bufo\b|disco voador|flying saucer", _ufo),
    ("tank", r"\btanque|\btank\b", _tank), ("truck", r"caminhao|caminhoes|\btruck", _truck),
    ("motorcycle", r"\bmotos?\b|motocicleta|motorcycle|motorbike", _motorcycle),
    ("car", r"\bcarros?\b|\bcar\b|\bkart|automovel", _car),
    ("plane", r"\baviao|avioes|airplane|\bplane\b|\bcaca\b", _plane),
    ("boat", r"\bbarco|\bnavio|veleiro|\bboat|\bship\b", _boat),
    ("asteroid", r"asteroid|meteor", _asteroid),
    ("missile", r"\bmissil|\bmisseis|torpedo|missile", _missile),
    ("soccer_ball", r"bola de futebol|soccer ball|football", _soccer),
    ("basketball", r"basquete|basketball", _basketball),
    ("ball", r"\bbola\b|\bball\b", _ball), ("cone", r"\bcone\b", _cone),
    ("trophy", r"trofeu|\btaca\b|trophy", _trophy), ("spikes", r"espinho|\bspikes?\b", _spikes),
    ("flag", r"bandeira|\bflag", _flag), ("tower", r"\btorre|\btower", _tower),
    ("cannon", r"canhao|canhoes|cannon", _cannon), ("grenade", r"granada|grenade", _grenade),
    ("chest", r"\bbau\b|bau do|arca\b|\bchest\b|tesouro|treasure", _chest),
    ("barrel", r"barril|barris|barrel", _barrel), ("crate", r"caixa|caixote|crate|\bbox\b", _crate),
    ("potion", r"pocao|pocoes|frasco|potion|flask|elixir", _potion),
    ("pine", r"pinheiro|\bpine", _pine), ("tree", r"arvore|\btree|carvalho", _tree),
    ("rock", r"\bpedra|rocha|\brock|\bstone|minerio", _rock), ("coin", r"moeda|\bcoin", _coin),
    ("gem", r"\bgema|joia|cristal|diamante|rubi|esmeralda|\bgem|crystal|diamond", _gem),
    ("key", r"\bchave|\bkey", _key), ("campfire", r"fogueira|campfire", _campfire),
    ("mushroom", r"cogumelo|mushroom", _mushroom), ("bush", r"arbusto|moita|\bbush", _bush),
    ("sign", r"\bplaca|\bsign", _sign), ("torch", r"\btocha|\btorch", _torch),
    ("house", r"\bcasa|cabana|\bhouse|\bhut\b|cottage", _house),
    ("heart", r"coracao|\bheart|\bvida\b", _heart), ("bomb", r"\bbomba|\bbomb", _bomb),
]


TURNING = frozenset({
    "spaceship", "ufo", "tank", "truck", "motorcycle", "car", "plane", "boat", "missile", "cannon"})


def find_prop(text: str) -> str | None:
    """The object named first wins, so 'espada com rubi' is a sword and not a gem."""
    rules = [(name, pattern) for name, pattern, _ in PROPS]
    rules += [(name, pattern) for pattern, name in WEAPON_WORDS]
    found = [(m.start(), i, name) for i, (name, pattern) in enumerate(rules)
             if (m := re.search(pattern, text))]
    return min(found)[2] if found else None


def turns(prompt: str) -> bool:
    """Whether the object has a front, so that games need it in several directions."""
    return find_prop(normalise(prompt)) in TURNING


def build_prop(prompt: str, seed: int) -> tuple[Scene, dict[str, str], str | None]:
    """Return the scene, its materials and the recognised kind (``None`` = generic shape)."""
    text = normalise(prompt)
    rng = random.Random(seed)
    scene = Scene()
    materials = {**DEFAULT_MATERIALS, "flame": "#e8702a", "flame_core": "#ffd75a",
                 "tyre": "#34323f", "stone": "#7d8291"}
    bound, free = read_colors(prompt)
    kind: str | None = None
    named = find_prop(text)
    builder = next((b for name, _, b in PROPS if name == named), None)
    if builder:
        kind = named
        materials.update(builder(scene, rng))
    else:
        weapon = named
        if weapon:
            kind = weapon
            add_weapon(scene, weapon, vec(0, 0, 0), rot_y(20) @ rot_z(145))
            scene.transform(np.eye(3), vec(0, -scene.min_y(), 0))
            target = {"staff": "glow", "bow": "wood"}.get(weapon, "metal")
            materials.setdefault("main", materials[target])
            if free:
                materials[target] = free
        elif re.search(r"escudo|shield", text):
            kind = "shield"
            c = vec(0, 0.36, 0)
            scene.ellipsoid(c, (0.30, 0.35, 0.07), "metal", "rim")
            scene.ellipsoid(c + vec(0, 0, 0.03), (0.245, 0.295, 0.075), "main", "face")
            scene.box(c + vec(0, 0, 0.095), (0.035, 0.21, 0.02), "gold", "emblem")
            scene.box(c + vec(0, 0.05, 0.095), (0.15, 0.035, 0.02), "gold", "emblem")
            materials["main"] = bound.get("shield", "#3a68c4")
        elif re.search(r"\belmo|capacete|helmet", text):
            kind = "helmet"
            scene.ellipsoid(vec(0, 0.32, 0), (0.29, 0.29, 0.28), "armor", "body")
            scene.ellipsoid(vec(0, 0.24, 0.13), (0.24, 0.065, 0.17), "outline", "visor")
            scene.box(vec(0, 0.12, 0.25), (0.02, 0.09, 0.035), "gold", "trim")
            scene.tube(vec(0, 0.62, 0.08), vec(0, 0.50, -0.27), 0.05, 0.07, "cape", "plume")
            materials["armor"] = free or bound.get("hat", materials["armor"])
        else:
            materials.update(_generic(scene, rng))
    if free:
        materials["main"] = free
    elif bound and "main" in materials and kind != "shield":
        materials["main"] = next(iter(bound.values()))
    return scene, materials, kind
