"""Food, furniture, pieces of a town and things that an adventurer finds.

They add to ``things`` and ``props``; every builder draws on a scene and returns its own colours.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np

from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Colours = dict[str, str]
Builder = Callable[[Scene, random.Random], Colours]
ONE = np.eye(3)
FRONT = rot_y(24)  # shows the front and one side


def round_wall(
    s: Scene,
    y0: float,
    y1: float,
    r0: float,
    r1: float,
    mat: str,
    group: str,
    at: tuple[float, float] = (0, 0),
    layer: str = "body",
) -> None:
    """A round wall with straight sides and a flat top."""
    for t in np.linspace(0, 1, max(4, int((y1 - y0) / 0.022))):
        r = r0 + (r1 - r0) * t
        s.ellipsoid(
            vec(at[0], y0 + (y1 - y0) * t, at[1]),
            (r, 0.022, r),
            mat,
            layer,
            group=group,
            shade=(1, 0.12 if t < 1 else 1, 1),
        )


def loop(
    s: Scene, c: Vec, r: float, thick: float, mat: str, group: str, turn: Vec = ONE, layer: str = "body"
) -> None:
    for a in np.linspace(0, 2 * np.pi, 34, endpoint=False):
        s.ellipsoid(
            c + turn @ vec(r * np.sin(a), r * np.cos(a), 0), (thick,) * 3, mat, layer, group=group
        )


def part(
    s: Scene,
    x: float,
    y: float,
    z: float,
    half: tuple[float, float, float],
    mat: str,
    group: str,
    turn: Vec = FRONT,
    layer: str = "body",
) -> None:
    """A box in the frame of a piece of furniture."""
    s.box(turn @ vec(x, y, z), half, mat, layer, turn, group)


def _legs(s: Scene, wide: float, deep: float, high: float, thick: float, mat: str = "main") -> None:
    for x in (-wide, wide):
        for z in (-deep, deep):
            part(s, x, high / 2, z, (thick, high / 2, thick), mat, f"leg{x}{z}")


# --- food -------------------------------------------------------------------------------------------
def bread(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(28)
    for t in np.linspace(-1, 1, 9):
        size = 0.150 * (1 - 0.40 * t * t)
        s.ellipsoid(
            turn @ vec(0.27 * t, size * 0.82, 0),
            (0.085, size * 0.85, size),
            "main",
            "body",
            turn,
            "loaf",
        )
    for x in (-0.15, 0.0, 0.15):
        s.tube(
            turn @ vec(x - 0.03, 0.225, -0.05),
            turn @ vec(x + 0.03, 0.225, 0.07),
            0.022,
            0.022,
            "cream",
            "body",
            f"cut{x}",
        )
    return {"main": "#c9823c", "cream": "#f2d29a"}


def meat(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-38)
    c = vec(-0.06, 0.30, 0)
    s.tube(c + f @ vec(0, 0.02, 0), c + f @ vec(0, 0.42, 0), 0.036, 0.030, "bone", "body", "bone")
    for sign in (-1, 1):
        s.ellipsoid(c + f @ vec(sign * 0.036, 0.44, 0), (0.044,) * 3, "bone", "body", group="bone")
    for t in np.linspace(0, 1, 7):
        size = 0.185 * (1 - 0.62 * t**1.5)
        s.ellipsoid(
            c + f @ vec(0, -0.06 + 0.25 * t, 0), (size, 0.085, size * 0.92), "main", "body", f, "meat"
        )
    return {"main": "#a8542e"}


def apple(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.075, 0.23, 0), (0.175, 0.205, 0.19), "main", "body", group="fruit")
    s.tube(vec(0, 0.40, 0), vec(0.035, 0.53, 0), 0.020, 0.024, "wood", "body", "stalk")
    s.ellipsoid(vec(0.125, 0.50, 0.02), (0.095, 0.022, 0.050), "leaf", "body", rot_z(22), "leaf")
    s.ellipsoid(vec(-0.11, 0.32, 0.155), (0.034, 0.044, 0.02), "eye_white", "body", group="glint")
    return {"main": "#d8382f", "leaf": "#5aa63e"}


def banana(s: Scene, r: random.Random) -> Colours:
    for bunch, spread in enumerate((-20, 0, 20)):
        turn = rot_z(spread) @ rot_y(bunch * 8)
        for t in np.linspace(0, 1, 15):
            a = np.radians(-62 + 124 * t)
            size = 0.060 * (1 - abs(2 * t - 1) ** 3) + 0.018
            at = vec(0, 0.47, 0) + turn @ vec(
                0.30 * np.cos(a) - 0.17, -0.20 - 0.27 * np.sin(a), 0.03 * bunch
            )
            s.ellipsoid(
                at, (size,) * 3, "main" if 0.06 < t < 0.94 else "wood", "body", group=f"banana{bunch}"
            )
    return {"main": "#f0c93a"}


def cheese(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-32)
    for t in np.linspace(0, 1, 16):  # a wedge that narrows to the back
        s.box(
            turn @ vec(0, 0.13, 0.22 - 0.46 * t),
            (0.235 * (1 - t) + 0.008, 0.125, 0.018),
            "main",
            "body",
            turn,
            "wedge",
        )
    for x, y, size in ((-0.12, 0.17, 0.040), (0.06, 0.08, 0.050), (0.14, 0.19, 0.030)):
        s.ellipsoid(turn @ vec(x, y, 0.240), (size, size, 0.010), "hole", "body", turn, f"hole{x}")
    s.ellipsoid(turn @ vec(-0.03, 0.258, 0.09), (0.046, 0.008, 0.046), "hole", "body", turn, "top")
    return {"main": "#f0c040", "hole": "#b87f22"}


def egg(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.215, 0), (0.200, 0.195, 0.200), "main", "body", group="egg")
    s.ellipsoid(vec(0, 0.275, 0), (0.180, 0.235, 0.180), "main", "body", group="egg")
    for x, y, z in ((-0.09, 0.30, 0.15), (0.10, 0.22, 0.17), (0.03, 0.40, 0.14), (-0.02, 0.13, 0.17)):
        s.ellipsoid(vec(x, y, z), (0.036, 0.036, 0.024), "spot", "body", group="spot")
    return {"main": "#f2ead8", "spot": "#6fae7a"}


def cake(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.02, 0.05, 0.33, 0.33, "eye_white", "plate")
    round_wall(s, 0.06, 0.20, 0.27, 0.27, "main", "low")
    round_wall(s, 0.19, 0.24, 0.28, 0.27, "cream", "icing")
    for i in range(9):
        a = np.radians(40 * i)
        s.ellipsoid(
            vec(0.262 * np.sin(a), 0.185, 0.262 * np.cos(a)),
            (0.040, 0.055, 0.034),
            "cream",
            "body",
            group="icing",
        )
        s.ellipsoid(
            vec(0.20 * np.sin(a), 0.275, 0.20 * np.cos(a)),
            (0.034,) * 3,
            "berry",
            "body",
            group=f"berry{i}",
        )
    s.tube(vec(0, 0.24, 0), vec(0, 0.42, 0), 0.024, 0.024, "sky", "body", "candle")
    s.ellipsoid(vec(0, 0.475, 0), (0.026, 0.046, 0.026), "flame", "flame", group="fire")
    return {"main": "#c98a4c", "cream": "#f8e6ea", "berry": "#d8324a", "sky": "#5fa8d8"}


def pizza(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-24) @ rot_z(-16)
    c = vec(0, 0.29, 0)
    for t in np.linspace(0, 1, 18):
        s.box(
            c + f @ vec(0, 0.20 - 0.46 * t, 0),
            (0.235 * (1 - t) + 0.008, 0.018, 0.022),
            "cream",
            "body",
            f,
            "slice",
        )
    s.tube(
        c + f @ vec(-0.24, 0.225, 0), c + f @ vec(0.24, 0.225, 0), 0.044, 0.044, "main", "body", "crust"
    )
    for x, y in ((-0.10, 0.11), (0.09, 0.09), (-0.01, -0.04)):
        s.ellipsoid(c + f @ vec(x, y, 0.026), (0.054, 0.054, 0.014), "berry", "body", f, f"slice{x}")
    return {"main": "#c9823c", "cream": "#f8d868", "berry": "#c23a2c"}


def burger(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.03, 0.09, 0.23, 0.25, "main", "low")
    round_wall(s, 0.11, 0.17, 0.26, 0.26, "meat", "meat")
    s.box(vec(0, 0.195, 0), (0.215, 0.012, 0.215), "cream", "body", rot_y(45), "cheese")
    for i in range(12):
        a = np.radians(30 * i)
        s.ellipsoid(
            vec(0.235 * np.sin(a), 0.225 + 0.012 * (i % 2), 0.235 * np.cos(a)),
            (0.065, 0.022, 0.065),
            "leaf",
            "body",
            group="salad",
        )
    s.ellipsoid(vec(0, 0.255, 0), (0.262, 0.190, 0.262), "main", "body", group="top", shade=(1, 1, 1))
    for x, z in ((-0.11, 0.09), (0.02, 0.15), (0.13, 0.05), (-0.02, -0.02), (0.07, -0.10)):
        s.ellipsoid(
            vec(x, 0.255 + 0.19 * (1 - (x * x + z * z) / 0.0686) ** 0.5, z),
            (0.022, 0.012, 0.016),
            "eye_white",
            "body",
            group="seed",
        )
    return {"main": "#d08a40", "meat": "#6b3a28", "cream": "#f2b838", "leaf": "#62ae44"}


def milk(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.02, 0.32, 0.135, 0.135, "eye_white", "bottle")
    round_wall(s, 0.32, 0.42, 0.130, 0.066, "eye_white", "neck")
    round_wall(s, 0.42, 0.50, 0.064, 0.064, "eye_white", "neck")
    round_wall(s, 0.50, 0.55, 0.080, 0.080, "main", "lid")
    s.box(vec(0, 0.19, 0.115), (0.094, 0.066, 0.028), "main", "body", ONE, "label")
    return {"main": "#3f86d8"}


# --- furniture --------------------------------------------------------------------------------------
def table(s: Scene, r: random.Random) -> Colours:
    _legs(s, 0.29, 0.17, 0.30, 0.030)
    part(s, 0, 0.32, 0, (0.36, 0.026, 0.23), "main", "top")
    for z in (-0.075, 0.075):
        part(s, 0, 0.349, z, (0.355, 0.004, 0.006), "wood", "seam")
    return {"main": "#a06a3c"}


def chair(s: Scene, r: random.Random) -> Colours:
    _legs(s, 0.145, 0.135, 0.24, 0.024)
    part(s, 0, 0.255, 0, (0.18, 0.024, 0.17), "main", "seat")
    for x in (-0.150, 0.150):
        part(s, x, 0.44, -0.145, (0.024, 0.19, 0.024), "main", f"post{x}")
    for y in (0.40, 0.50, 0.60):
        part(s, 0, y, -0.145, (0.13, 0.026, 0.014), "main", f"bar{y}")
    return {"main": "#a06a3c"}


def sofa(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.12, 0, (0.40, 0.085, 0.19), "main", "base")
    part(s, 0, 0.31, -0.15, (0.40, 0.155, 0.060), "main", "back")
    for x in (-0.18, 0.18):
        part(s, x, 0.225, 0.035, (0.165, 0.040, 0.145), "main", f"cushion{x}")
    for x in (-0.40, 0.40):
        part(s, x, 0.19, 0.01, (0.052, 0.150, 0.200), "main", f"arm{x}")
        part(s, x * 0.9, 0.022, 0.14, (0.022, 0.022, 0.022), "wood", f"foot{x}")
    return {"main": r.choice(["#b8443c", "#4a78b0", "#4f9468"])}


def shelf(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.36, -0.07, (0.29, 0.35, 0.014), "wood", "back")
    for x in (-0.29, 0.29):
        part(s, x, 0.36, 0, (0.022, 0.36, 0.085), "main", f"side{x}")
    colours = ("berry", "sky", "leaf", "gold")
    for row, y in enumerate((0.02, 0.24, 0.46, 0.70)):
        part(s, 0, y, 0, (0.30, 0.018, 0.085), "main", f"board{y}")
        if row < 3:
            x, i = -0.235, row
            while x < 0.22:
                wide, tall = r.uniform(0.020, 0.032), r.uniform(0.065, 0.085)
                part(
                    s,
                    x + wide,
                    y + 0.018 + tall,
                    0.010,
                    (wide * 0.92, tall, 0.055),
                    colours[i % 4],
                    f"book{row}{i}",
                )
                x, i = x + 2 * wide + 0.006, i + 1
    return {"main": "#8a5a34", "berry": "#b8443c", "sky": "#4a78b0", "leaf": "#4f9468"}


def wardrobe(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.37, 0, (0.27, 0.33, 0.14), "main", "body")
    part(s, 0, 0.715, 0, (0.30, 0.024, 0.165), "main", "crown")
    part(s, 0, 0.030, 0, (0.285, 0.030, 0.150), "main", "plinth")
    for x in (-0.13, 0.13):
        part(s, x, 0.38, 0.145, (0.118, 0.285, 0.012), "main", f"door{x}")
        part(s, x, 0.50, 0.158, (0.076, 0.120, 0.006), "wood", f"panel{x}")
        part(s, x, 0.22, 0.158, (0.076, 0.085, 0.006), "wood", f"panel{x}")
        s.ellipsoid(FRONT @ vec(x * 0.20, 0.36, 0.170), (0.018,) * 3, "gold", "body", group="knob")
    return {"main": "#94603a"}


def stove(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.22, 0, (0.235, 0.215, 0.20), "main", "body")
    part(s, 0, 0.445, 0, (0.250, 0.016, 0.215), "gunmetal", "top")
    part(s, 0, 0.18, 0.200, (0.165, 0.110, 0.012), "gunmetal", "oven")
    part(s, 0, 0.18, 0.212, (0.125, 0.072, 0.006), "flame", "fire")
    part(s, 0, 0.315, 0.215, (0.165, 0.014, 0.014), "metal", "bar")
    for x in (-0.15, -0.05, 0.05, 0.15):
        s.ellipsoid(
            FRONT @ vec(x, 0.385, 0.205), (0.022, 0.022, 0.016), "eye_white", "body", group="knobs"
        )
    at = FRONT @ vec(-0.09, 0, -0.03)
    round_wall(s, 0.47, 0.56, 0.100, 0.100, "metal", "pot", (at[0], at[2]))
    round_wall(s, 0.565, 0.585, 0.108, 0.080, "metal", "lid", (at[0], at[2]))
    s.ellipsoid(at + vec(0, 0.61, 0), (0.022,) * 3, "outline", "body", group="grip")
    return {"main": "#d6d3da"}


def fridge(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.38, 0, (0.20, 0.37, 0.175), "main", "body")
    part(s, 0, 0.575, 0.180, (0.188, 0.155, 0.014), "main", "upper")
    part(s, 0, 0.215, 0.180, (0.188, 0.190, 0.014), "main", "lower")
    for y, tall in ((0.53, 0.065), (0.31, 0.080)):
        part(s, -0.145, y, 0.205, (0.012, tall, 0.012), "gunmetal", f"handle{y}")
    part(s, 0.06, 0.60, 0.198, (0.036, 0.030, 0.004), "gold", "note")
    return {"main": "#c9dbe4"}


def screen(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.14, 0, (0.26, 0.022, 0.13), "wood", "stand")
    part(s, 0, 0.065, 0, (0.23, 0.060, 0.11), "wood", "box")
    part(s, 0, 0.36, 0, (0.27, 0.195, 0.075), "main", "case")
    part(s, -0.035, 0.36, 0.080, (0.195, 0.150, 0.008), "sky", "glass")
    for y in (0.44, 0.38):
        s.ellipsoid(FRONT @ vec(0.215, y, 0.080), (0.024, 0.024, 0.014), "metal", "body", group="knobs")
    for x in (-0.13, 0.13):
        s.tube(
            FRONT @ vec(0, 0.55, 0), FRONT @ vec(x, 0.72, 0), 0.010, 0.010, "metal", "body", f"aerial{x}"
        )
    s.box(
        FRONT @ vec(-0.10, 0.42, 0.090),
        (0.055, 0.016, 0.004),
        "eye_white",
        "body",
        FRONT @ rot_z(35),
        "glint",
    )
    return {"main": "#4a4658", "sky": "#6fc3e8"}


def computer(s: Scene, r: random.Random) -> Colours:
    f = FRONT @ rot_x(-14)
    part(s, 0, 0.030, 0.10, (0.27, 0.018, 0.165), "main", "base")
    part(s, 0, 0.050, 0.075, (0.225, 0.004, 0.085), "gunmetal", "keys")
    for x in np.linspace(-0.19, 0.19, 8):
        for z in (0.025, 0.075, 0.125):
            part(s, x, 0.056, z, (0.018, 0.004, 0.016), "metal", "key")
    s.box(FRONT @ vec(0, 0.245, -0.085), (0.27, 0.195, 0.016), "main", "body", f, "lid")
    s.box(FRONT @ vec(0, 0.248, -0.066), (0.238, 0.165, 0.008), "screen", "body", f, "glass")
    for i, wide in enumerate((0.14, 0.09, 0.16, 0.06)):
        s.box(
            FRONT @ vec(-0.20 + wide, 0.345 - 0.055 * i, -0.040 - 0.014 * i),
            (wide, 0.012, 0.004),
            "leaf",
            "body",
            f,
            f"line{i}",
        )
    return {"main": "#7d8291", "screen": "#1f2a3c", "leaf": "#62e08a"}


def throne(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.035, 0.02, (0.30, 0.035, 0.27), "stone", "step")
    part(s, 0, 0.18, 0, (0.20, 0.120, 0.17), "gold", "base")
    part(s, 0, 0.315, 0.015, (0.165, 0.030, 0.15), "main", "seat")
    part(s, 0, 0.55, -0.165, (0.20, 0.26, 0.030), "gold", "back")
    part(s, 0, 0.54, -0.130, (0.145, 0.20, 0.018), "main", "cloth")
    for x in (-0.20, 0.20):
        part(s, x, 0.36, 0, (0.032, 0.085, 0.165), "gold", f"arm{x}")
        s.ellipsoid(FRONT @ vec(x, 0.47, 0.145), (0.038,) * 3, "gold", "body", group=f"arm{x}")
        s.tube(
            FRONT @ vec(x, 0.80, -0.165),
            FRONT @ vec(x, 0.93, -0.165),
            0.032,
            0.008,
            "gold",
            "body",
            f"spire{x}",
        )
    s.ellipsoid(FRONT @ vec(0, 0.83, -0.160), (0.075, 0.075, 0.030), "gold", "body", FRONT, "crest")
    s.ellipsoid(FRONT @ vec(0, 0.84, -0.130), (0.036, 0.036, 0.016), "glow", "body", FRONT, "gem")
    return {"main": "#b02f3c"}


# --- town ------------------------------------------------------------------------------------------
def fountain(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.02, 0.14, 0.38, 0.38, "main", "wall")
    loop(s, vec(0, 0.155, 0), 0.355, 0.034, "main", "rim", rot_x(90))
    round_wall(s, 0.13, 0.145, 0.325, 0.325, "water", "pool")
    round_wall(s, 0.14, 0.38, 0.062, 0.046, "main", "post")
    round_wall(s, 0.38, 0.43, 0.090, 0.175, "main", "bowl")
    round_wall(s, 0.432, 0.440, 0.145, 0.145, "water", "bowl_water")
    for i in range(8):
        a = np.radians(45 * i + 12)
        for t in np.linspace(0, 1, 9):
            out = 0.15 + 0.12 * t
            s.ellipsoid(
                vec(out * np.sin(a), 0.43 + 0.05 * t - 0.33 * t * t, out * np.cos(a)),
                (0.015,) * 3,
                "water" if i % 2 else "eye_white",
                "water",
                group=f"jet{i}",
            )
    s.tube(vec(0, 0.44, 0), vec(0, 0.60, 0), 0.030, 0.012, "eye_white", "water", "jet")
    return {"main": "#a3a6b4", "water": "#5fb4e8"}


def windmill(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.02, 0.56, 0.215, 0.140, "eye_white", "wall")
    round_wall(s, 0.02, 0.09, 0.235, 0.225, "stone", "foot")
    for t in np.linspace(0, 1, 10):
        s.ellipsoid(
            vec(0, 0.57 + 0.17 * t, 0),
            (0.175 * (1 - t) + 0.012, 0.022, 0.175 * (1 - t) + 0.012),
            "main",
            "roof",
            group=f"roof{int(t * 3)}",
        )
    turn = rot_y(18)
    s.box(turn @ vec(0, 0.125, 0.205), (0.056, 0.105, 0.020), "wood", "body", turn, "door")
    s.box(turn @ vec(0, 0.35, 0.168), (0.036, 0.040, 0.018), "sky", "body", turn, "window")
    hub = turn @ vec(0, 0.56, 0.220)
    for i in range(4):
        blade = turn @ rot_z(90 * i + 28)
        s.tube(hub, hub + blade @ vec(0, 0.42, 0), 0.014, 0.012, "wood", "sails", f"arm{i}")
        s.box(
            hub + blade @ vec(0.044, 0.25, 0.006),
            (0.044, 0.155, 0.006),
            "cloth",
            "sails",
            blade,
            f"sail{i}",
        )
        for y in (0.15, 0.25, 0.35):
            s.box(
                hub + blade @ vec(0.044, y, 0.014),
                (0.046, 0.007, 0.004),
                "wood",
                "sails",
                blade,
                f"lath{i}",
            )
    s.ellipsoid(hub, (0.034,) * 3, "wood", "sails", group="hub")
    return {"main": "#b8443c", "cloth": "#efe4c8", "sky": "#5f7fa8"}


def lighthouse(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.06, 0.27, 0.24, "stone", "rock")
    for i in range(5):
        y = 0.06 + 0.115 * i
        round_wall(
            s,
            y,
            y + 0.115,
            0.185 - 0.016 * i,
            0.169 - 0.016 * i,
            "main" if i % 2 == 0 else "eye_white",
            f"band{i}",
        )
    round_wall(s, 0.64, 0.665, 0.150, 0.150, "gunmetal", "deck")
    round_wall(s, 0.67, 0.77, 0.080, 0.080, "flame_core", "lamp")
    for a in range(0, 360, 60):
        at = rot_y(a) @ vec(0, 0, 0.088)
        s.tube(at + vec(0, 0.665, 0), at + vec(0, 0.775, 0), 0.010, 0.010, "gunmetal", "body", f"bar{a}")
    for t in np.linspace(0, 1, 6):
        s.ellipsoid(
            vec(0, 0.785 + 0.09 * t, 0),
            (0.110 * (1 - t) + 0.01, 0.022, 0.110 * (1 - t) + 0.01),
            "main",
            "roof",
            group="roof",
        )
    s.box(rot_y(20) @ vec(0, 0.145, 0.175), (0.046, 0.085, 0.020), "wood", "body", rot_y(20), "door")
    return {"main": "#c8362f"}


def church(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-30)
    part(s, 0, 0.17, -0.10, (0.17, 0.17, 0.25), "eye_white", "nave", turn)
    for sign in (-1, 1):
        for i in range(4):
            u = (i + 0.5) / 4
            s.box(
                turn @ vec(sign * 0.205 * (1 - u), 0.335 + 0.20 * u, -0.10),
                (0.036, 0.016, 0.275),
                "main",
                "roof",
                turn @ rot_z(-sign * 44),
                f"roof{sign}{i}",
            )
    for t in np.linspace(0, 1, 9):
        part(s, 0, 0.34 + 0.18 * t, -0.10, (0.17 * (1 - t), 0.014, 0.245), "eye_white", "gable", turn)
    part(s, 0, 0.27, 0.19, (0.090, 0.27, 0.090), "eye_white", "tower", turn)
    for t in np.linspace(0, 1, 14):
        size = 0.112 * (1 - t) + 0.006
        part(s, 0, 0.55 + 0.23 * t, 0.19, (size, 0.014, size), "main", "spire", turn, "roof")
    part(s, 0, 0.845, 0.19, (0.010, 0.062, 0.010), "gold", "cross", turn)
    part(s, 0, 0.860, 0.19, (0.036, 0.010, 0.010), "gold", "cross", turn)
    part(s, 0, 0.095, 0.282, (0.048, 0.092, 0.010), "wood", "door", turn)
    s.ellipsoid(turn @ vec(0, 0.40, 0.280), (0.040, 0.040, 0.012), "sky", "body", turn, "rose")
    for z in (-0.24, -0.09):
        part(s, 0.172, 0.18, z, (0.010, 0.062, 0.030), "sky", f"window{z}", turn)
        part(s, -0.172, 0.18, z, (0.010, 0.062, 0.030), "sky", f"window{z}", turn)
    return {"main": "#5a6484", "sky": "#5f9fd8"}


def stall(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.13, 0.03, (0.34, 0.13, 0.14), "wood", "counter")
    part(s, 0, 0.275, 0.03, (0.36, 0.018, 0.165), "wood", "board")
    for x in (-0.33, 0.33):
        for z in (-0.17, 0.18):
            part(s, x, 0.32, z, (0.017, 0.32, 0.017), "wood", f"post{x}{z}")
    slope = FRONT @ rot_x(17)
    for i in range(8):
        s.box(
            FRONT @ vec(-0.35 + 0.10 * i, 0.655, 0.02),
            (0.050, 0.018, 0.255),
            "main" if i % 2 == 0 else "eye_white",
            "roof",
            slope,
            f"stripe{i}",
        )
        s.ellipsoid(
            FRONT @ vec(-0.35 + 0.10 * i, 0.565, 0.262),
            (0.050, 0.042, 0.014),
            "main" if i % 2 == 0 else "eye_white",
            "roof",
            FRONT,
            f"stripe{i}",
        )
    for i, x in enumerate(np.linspace(-0.27, 0.27, 7)):
        for z in (-0.03, 0.07):
            s.ellipsoid(
                FRONT @ vec(x, 0.325, z),
                (0.036,) * 3,
                ("berry", "gold", "leaf")[i % 3],
                "body",
                group=f"fruit{i}{z}",
            )
    return {"main": "#d0453a", "berry": "#c8323a", "leaf": "#62ae44"}


def bench(s: Scene, r: random.Random) -> Colours:
    for x in (-0.28, 0.28):
        for z in (-0.09, 0.10):
            part(s, x, 0.10, z, (0.022, 0.10, 0.022), "gunmetal", f"leg{x}{z}")
        part(s, x, 0.34, -0.12, (0.022, 0.15, 0.018), "gunmetal", f"post{x}")
    for z in (-0.075, 0.005, 0.085):
        part(s, 0, 0.215, z, (0.36, 0.016, 0.034), "main", f"seat{z}")
    for y in (0.33, 0.43):
        part(s, 0, y, -0.095, (0.36, 0.036, 0.014), "main", f"back{y}")
    return {"main": "#a8703c"}


def lamp_post(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.07, 0.085, 0.060, "main", "foot")
    s.tube(vec(0, 0.05, 0), vec(0, 0.66, 0), 0.026, 0.022, "main", "body", "post")
    round_wall(s, 0.655, 0.680, 0.075, 0.075, "main", "tray")
    round_wall(s, 0.69, 0.81, 0.052, 0.074, "flame_core", "light")
    for a in range(0, 360, 90):
        s.tube(
            rot_y(a + 20) @ vec(0, 0.68, 0.058),
            rot_y(a + 20) @ vec(0, 0.82, 0.084),
            0.010,
            0.010,
            "main",
            "body",
            f"bar{a}",
        )
    for t in np.linspace(0, 1, 6):
        s.ellipsoid(
            vec(0, 0.825 + 0.075 * t, 0),
            (0.105 * (1 - t) + 0.01, 0.020, 0.105 * (1 - t) + 0.01),
            "main",
            "body",
            group="cap",
        )
    return {"main": "#3d4152"}


def bin_(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.02, 0.40, 0.165, 0.200, "main", "can")
    for a in range(0, 360, 30):
        s.tube(
            rot_y(a) @ vec(0, 0.06, 0.172),
            rot_y(a) @ vec(0, 0.37, 0.200),
            0.010,
            0.010,
            "main",
            "body",
            f"rib{a}",
        )
    round_wall(s, 0.42, 0.45, 0.222, 0.215, "main", "lid")
    s.ellipsoid(vec(0, 0.455, 0), (0.200, 0.060, 0.200), "main", "body", group="lid")
    loop(s, vec(0, 0.520, 0), 0.045, 0.014, "gunmetal", "grip")
    return {"main": "#8b93a3"}


def mailbox(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.16, 0), (0.030, 0.17, 0.030), "wood", "body", FRONT, "post")
    turn = rot_y(-38)
    for t in np.linspace(-1, 1, 24):
        s.ellipsoid(turn @ vec(0, 0.415, 0.17 * t), (0.112, 0.100, 0.022), "main", "body", turn, "box")
        s.box(turn @ vec(0, 0.360, 0.17 * t), (0.110, 0.055, 0.016), "main", "body", turn, "box")
    s.ellipsoid(turn @ vec(0, 0.415, 0.190), (0.092, 0.080, 0.010), "eye_white", "body", turn, "door")
    s.box(turn @ vec(0.125, 0.50, -0.04), (0.010, 0.090, 0.014), "gold", "body", turn, "flag")
    s.box(turn @ vec(0.125, 0.570, 0.01), (0.010, 0.030, 0.050), "gold", "body", turn, "flag")
    return {"main": "#c8362f"}


def traffic_light(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.04, 0.10, 0.08, "gunmetal", "foot")
    s.tube(vec(0, 0.03, 0), vec(0, 0.40, 0), 0.028, 0.028, "gunmetal", "body", "post")
    part(s, 0, 0.60, 0, (0.105, 0.215, 0.075), "main", "case")
    for y, mat in ((0.735, "berry"), (0.60, "gold"), (0.465, "leaf")):
        s.ellipsoid(FRONT @ vec(0, y, 0.078), (0.056, 0.056, 0.022), mat, "body", FRONT, f"light{y}")
        s.box(FRONT @ vec(0, y + 0.058, 0.110), (0.062, 0.008, 0.036), "main", "body", FRONT, f"hood{y}")
    return {"main": "#3a3d4e", "berry": "#e8402f", "leaf": "#4fd06a", "gold": "#f2c03a"}


def bridge(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(18)
    for i, t in enumerate(np.linspace(-1, 1, 11)):
        y = 0.10 + 0.115 * (1 - t * t)
        s.box(
            turn @ vec(0.43 * t, y, 0),
            (0.036, 0.018, 0.185),
            "main",
            "body",
            turn @ rot_z(-16 * t),
            f"plank{i}",
        )
    for z in (-0.18, 0.18):
        for t in np.linspace(-1, 1, 5):
            y = 0.10 + 0.115 * (1 - t * t)
            s.box(
                turn @ vec(0.42 * t, y + 0.075, z),
                (0.017, 0.105, 0.017),
                "wood",
                "body",
                turn,
                f"post{t}{z}",
            )
        for t in np.linspace(-1, 1, 25):
            s.ellipsoid(
                turn @ vec(0.43 * t, 0.275 + 0.105 * (1 - t * t), z),
                (0.026, 0.018, 0.018),
                "wood",
                "body",
                group=f"rail{z}",
            )
    return {"main": "#b07a48"}


def cart(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-30)
    part(s, 0, 0.20, -0.04, (0.17, 0.018, 0.25), "main", "floor", turn)
    for x in (-0.17, 0.17):
        part(s, x, 0.285, -0.04, (0.014, 0.075, 0.25), "main", f"side{x}", turn)
        c = turn @ vec(x * 1.28, 0.165, -0.06)
        loop(s, c, 0.140, 0.020, "wood", f"wheel{x}", turn @ rot_y(90), "wheels")
        for a in (0, 60, 120):
            spoke = turn @ rot_x(a) @ vec(0, 0.135, 0)
            s.tube(c - spoke, c + spoke, 0.011, 0.011, "wood", "wheels", f"spoke{x}")
        s.tube(
            turn @ vec(x * 0.8, 0.19, 0.20),
            turn @ vec(x * 0.8, 0.15, 0.48),
            0.016,
            0.014,
            "wood",
            "body",
            f"shaft{x}",
        )
    for z in (-0.29, 0.21):
        part(s, 0, 0.285, z, (0.17, 0.075, 0.014), "main", f"end{z}", turn)
    for i in range(9):
        s.ellipsoid(
            turn @ vec(-0.09 + 0.09 * (i % 3), 0.335 + 0.03 * (i % 2), -0.18 + 0.13 * (i // 3)),
            (0.080, 0.070, 0.080),
            "straw",
            "load",
            group=f"hay{i % 4}",
        )
    return {"main": "#a06a3c", "straw": "#e0b848"}


# --- work and war ----------------------------------------------------------------------------------
def anvil(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.17, 0.175, 0.165, "wood", "stump")
    turn = rot_y(22)
    part(s, 0, 0.200, 0, (0.130, 0.030, 0.085), "main", "foot", turn)
    part(s, 0, 0.265, 0, (0.075, 0.045, 0.055), "main", "waist", turn)
    part(s, 0.02, 0.350, 0, (0.175, 0.048, 0.080), "main", "face", turn)
    s.tube(
        turn @ vec(-0.14, 0.362, 0), turn @ vec(-0.35, 0.385, 0), 0.066, 0.010, "main", "body", "horn"
    )
    s.tube(
        turn @ vec(0.02, 0.425, 0.06),
        turn @ vec(0.22, 0.455, -0.03),
        0.014,
        0.014,
        "wood",
        "body",
        "handle",
    )
    part(s, 0.03, 0.440, 0.055, (0.030, 0.034, 0.060), "metal", "hammer", turn)
    return {"main": "#5d6476"}


def furnace(s: Scene, r: random.Random) -> Colours:
    part(s, 0, 0.25, 0, (0.25, 0.25, 0.20), "main", "body")
    part(s, 0, 0.525, 0, (0.27, 0.030, 0.22), "main", "ledge")
    part(s, 0.05, 0.63, -0.05, (0.105, 0.085, 0.095), "main", "flue")
    for y in (0.10, 0.22, 0.34, 0.44):
        for i, x in enumerate((-0.19, 0.19)):
            part(s, x + 0.012 * (i - 0.5), y, 0.200, (0.040, 0.036, 0.012), "main", f"brick{y}{x}")
    for t in np.linspace(0, 1, 8):
        part(s, 0, 0.09 + 0.20 * t, 0.200, (0.125 * (1 - t**3 * 0.6), 0.016, 0.010), "outline", "mouth")
    for x, tall in ((-0.065, 0.085), (0.0, 0.130), (0.065, 0.095)):
        s.ellipsoid(
            FRONT @ vec(x, 0.075 + tall * 0.6, 0.212),
            (0.042, tall, 0.014),
            "flame",
            "flame",
            FRONT,
            "fire",
        )
        s.ellipsoid(
            FRONT @ vec(x, 0.065 + tall * 0.4, 0.222),
            (0.022, tall * 0.55, 0.012),
            "flame_core",
            "flame",
            FRONT,
            "fire",
        )
    return {"main": "#8a8494"}


def cauldron(s: Scene, r: random.Random) -> Colours:
    for x, z in ((-0.13, 0.11), (0.13, 0.11), (0, -0.15)):
        s.tube(vec(x, 0.0, z), vec(x * 0.9, 0.14, z * 0.9), 0.022, 0.034, "main", "body", f"foot{x}")
    for t in np.linspace(0, 1, 9):
        size = 0.255 * np.sin(np.pi * (0.22 + 0.46 * t))
        s.ellipsoid(vec(0, 0.13 + 0.25 * t, 0), (size, 0.040, size), "main", "body", group="pot")
    loop(s, vec(0, 0.405, 0), 0.222, 0.030, "main", "rim", rot_x(90))
    round_wall(s, 0.396, 0.410, 0.195, 0.195, "brew", "brew")
    for x, z, size in (
        (-0.09, 0.05, 0.048),
        (0.07, 0.09, 0.036),
        (0.05, -0.07, 0.054),
        (-0.03, 0.13, 0.026),
    ):
        s.ellipsoid(vec(x, 0.425, z), (size,) * 3, "brew", "body", group=f"bubble{x}")
    s.ellipsoid(vec(0.05, 0.56, 0.0), (0.030,) * 3, "brew", "body", group="drop")
    s.ellipsoid(vec(-0.05, 0.63, 0.0), (0.020,) * 3, "brew", "body", group="drop2")
    return {"main": "#454155", "brew": "#6fd04a"}


def ballista(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(-38)
    for x, z in ((-0.17, -0.20), (0.17, -0.20), (-0.17, 0.13), (0.17, 0.13)):
        s.tube(
            turn @ vec(x, 0.0, z),
            turn @ vec(x * 0.2, 0.27, z * 0.3),
            0.026,
            0.026,
            "main",
            "body",
            f"leg{x}{z}",
        )
    part(s, 0, 0.31, 0, (0.042, 0.038, 0.36), "main", "stock", turn)
    part(s, 0, 0.33, 0.24, (0.090, 0.055, 0.045), "gunmetal", "frame", turn)
    for sign in (-1, 1):
        a, b, c = (turn @ vec(sign * x, 0.345, z) for x, z in ((0.07, 0.25), (0.24, 0.20), (0.36, 0.06)))
        s.tube(a, b, 0.032, 0.026, "main", "body", f"arm{sign}")
        s.tube(b, c, 0.026, 0.016, "main", "body", f"arm{sign}")
        s.tube(c, turn @ vec(0, 0.360, -0.15), 0.008, 0.008, "eye_white", "body", "string")
    s.tube(turn @ vec(0, 0.375, -0.15), turn @ vec(0, 0.375, 0.40), 0.016, 0.016, "wood", "body", "bolt")
    s.tube(turn @ vec(0, 0.375, 0.39), turn @ vec(0, 0.375, 0.52), 0.044, 0.004, "metal", "body", "head")
    loop(s, turn @ vec(0.075, 0.30, -0.25), 0.060, 0.012, "gunmetal", "winch", turn @ rot_y(90))
    return {"main": "#94603a"}


# --- adventure --------------------------------------------------------------------------------------
def book(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-52) @ rot_z(18)
    c = vec(0, 0.22, 0)
    s.box(c + f @ vec(0, 0, -0.042), (0.205, 0.265, 0.014), "main", "body", f, "back")
    s.box(c + f @ vec(0.012, 0, 0), (0.185, 0.245, 0.034), "bone", "body", f, "pages")
    s.box(c + f @ vec(0, 0, 0.042), (0.205, 0.265, 0.014), "main", "body", f, "cover")
    s.box(c + f @ vec(-0.198, 0, 0), (0.016, 0.265, 0.048), "main", "body", f, "spine")
    for x in (-0.175, 0.175):
        for y in (-0.235, 0.235):
            s.box(c + f @ vec(x, y, 0.058), (0.034, 0.034, 0.006), "gold", "body", f, "corner")
    s.box(c + f @ vec(0, 0.02, 0.060), (0.062, 0.062, 0.006), "gold", "body", f @ rot_z(45), "sign")
    s.ellipsoid(c + f @ vec(0, 0.02, 0.068), (0.030, 0.030, 0.012), "glow", "body", f, "gem")
    return {"main": r.choice(["#7a3a9c", "#a8323c", "#2f5fa8"])}


def scroll(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-30) @ rot_z(12)
    c = vec(0, 0.29, 0)
    s.box(c, (0.185, 0.215, 0.012), "main", "body", f, "sheet")
    for y in (-0.235, 0.235):
        s.tube(
            c + f @ vec(-0.20, y, 0.016),
            c + f @ vec(0.20, y, 0.016),
            0.044,
            0.044,
            "main",
            "body",
            f"roll{y}",
        )
        for x in (-0.225, 0.225):
            s.ellipsoid(
                c + f @ vec(x, y, 0.016), (0.030, 0.030, 0.030), "berry", "body", group=f"knob{x}{y}"
            )
    for i, wide in enumerate((0.125, 0.140, 0.095)):
        s.box(
            c + f @ vec(wide - 0.14, 0.105 - 0.070 * i, 0.016),
            (wide, 0.011, 0.004),
            "wood",
            "body",
            f,
            f"line{i}",
        )
    s.ellipsoid(c + f @ vec(0.095, -0.115, 0.018), (0.040, 0.040, 0.012), "berry", "body", f, "seal")
    return {"main": "#f0dcae", "berry": "#b8323a"}


def map_(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-34)
    c = vec(0, 0.26, 0)
    for i, x in enumerate((-0.21, -0.07, 0.07, 0.21)):  # folded in four
        fold = f @ rot_y(20 if i % 2 else -20)
        s.box(c + f @ vec(x, 0, 0), (0.076, 0.215, 0.010), "main", "body", fold, f"page{i}")
    s.ellipsoid(c + f @ vec(-0.12, 0.09, 0.034), (0.090, 0.066, 0.012), "leaf", "body", f, "land")
    s.ellipsoid(c + f @ vec(0.15, 0.11, 0.034), (0.060, 0.046, 0.012), "sky", "body", f, "lake")
    for i, (x, y) in enumerate(
        ((-0.20, -0.13), (-0.13, -0.09), (-0.06, -0.11), (0.01, -0.07), (0.07, -0.02))
    ):
        s.ellipsoid(c + f @ vec(x, y, 0.036), (0.020, 0.014, 0.008), "wood", "body", f, f"step{i}")
    for turn in (45, -45):
        s.box(
            c + f @ vec(0.155, -0.045, 0.040),
            (0.058, 0.015, 0.006),
            "berry",
            "body",
            f @ rot_z(turn),
            "x",
        )
    return {"main": "#ecd49c", "berry": "#c8322a", "leaf": "#8fb35e", "sky": "#6fa8cc"}


def ring(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(32) @ rot_x(-12)
    c = vec(0, 0.21, 0)
    loop(s, c, 0.170, 0.036, "main", "band", turn)
    top = c + turn @ vec(0, 0.205, 0)
    s.ellipsoid(top - vec(0, 0.012, 0), (0.070, 0.030, 0.070), "main", "body", turn, "mount")
    for t in np.linspace(0, 1, 5):
        size = 0.100 * (1 - 0.55 * abs(2 * t - 0.7))
        s.box(
            top + turn @ vec(0, 0.030 + 0.115 * t, 0),
            (size, 0.020, size * 0.8),
            "gem",
            "body",
            turn,
            "gem",
        )
    s.ellipsoid(
        top + turn @ vec(-0.035, 0.115, 0.070), (0.020, 0.024, 0.012), "eye_white", "body", group="glint"
    )
    return {"main": "#e8b83a", "gem": r.choice(["#e0364a", "#3f8fe0", "#46c06a"])}


def crown(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.05, 0.15, 0.240, 0.245, "main", "band")
    for i in range(8):
        a = 45 * i + 8
        base, tip = rot_y(a) @ vec(0, 0.14, 0.235), rot_y(a) @ vec(0, 0.36, 0.275)
        s.tube(base, tip, 0.082, 0.008, "main", "body", f"point{i}")
        s.ellipsoid(tip, (0.030,) * 3, "main", "body", group=f"point{i}")
        s.ellipsoid(
            rot_y(a) @ vec(0, 0.105, 0.248),
            (0.034, 0.034, 0.020),
            "gem" if i % 2 else "sky",
            "body",
            rot_y(a),
            f"gem{i}",
        )
    s.ellipsoid(vec(0, 0.13, 0), (0.205, 0.120, 0.205), "cloth", "body", group="lining")
    return {"main": "#f0be3c", "gem": "#d8323c", "sky": "#3f8fe0", "cloth": "#9c2f3c"}


def boots(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(62)
    for z, group in ((-0.13, "far"), (0.13, "near")):
        at = vec(0.05 if group == "near" else -0.05, 0, 0)
        for t in np.linspace(0, 1, 8):
            s.ellipsoid(
                turn @ vec(z, 0.09 + 0.26 * t, -0.05) + at,
                (0.080 + 0.012 * t, 0.030, 0.085),
                "main",
                "body",
                turn,
                group,
            )
        s.ellipsoid(turn @ vec(z, 0.080, 0.075) + at, (0.082, 0.070, 0.135), "main", "body", turn, group)
        s.box(
            turn @ vec(z, 0.018, 0.035) + at, (0.084, 0.018, 0.165), "wood", "body", turn, group + "sole"
        )
        s.ellipsoid(
            turn @ vec(z, 0.365, -0.05) + at, (0.100, 0.034, 0.102), "cream", "body", turn, group + "fur"
        )
        s.box(
            turn @ vec(z, 0.150, 0.010) + at,
            (0.088, 0.016, 0.080),
            "gold",
            "body",
            turn,
            group + "strap",
        )
    return {"main": "#8a5230", "cream": "#e8d8b8"}


def armour(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(18)
    for t in np.linspace(0, 1, 10):
        wide = 0.165 + 0.060 * t
        s.ellipsoid(
            turn @ vec(0, 0.10 + 0.32 * t, 0),
            (wide, 0.040, 0.125 + 0.02 * t),
            "main",
            "body",
            turn,
            "chest",
        )
    for sign in (-1, 1):
        s.ellipsoid(
            turn @ vec(sign * 0.092, 0.335, 0.090),
            (0.098, 0.085, 0.062),
            "main",
            "body",
            turn,
            f"plate{sign}",
        )
        for i, (x, y, size) in enumerate(((0.292, 0.350, 0.082), (0.262, 0.420, 0.096))):
            s.ellipsoid(
                turn @ vec(sign * x, y, 0),
                (size, 0.062, size * 1.15),
                "main",
                "body",
                turn @ rot_z(-sign * 28),
                f"shoulder{sign}{i}",
            )
        s.tube(
            turn @ vec(sign * 0.055, 0.225 - 0.01, 0.135),
            turn @ vec(sign * 0.115, 0.180, 0.110),
            0.012,
            0.010,
            "gold",
            "body",
            f"fold{sign}",
        )
    for i, y in enumerate((0.045, 0.085)):  # the skirt of plates
        s.ellipsoid(
            turn @ vec(0, y, 0), (0.205 - 0.018 * i, 0.030, 0.150), "main", "body", turn, f"skirt{i}"
        )
    loop(s, turn @ vec(0, 0.455, 0.0), 0.085, 0.024, "gold", "collar", turn @ rot_x(80))
    s.box(turn @ vec(0, 0.110, 0.0), (0.172, 0.022, 0.135), "wood", "body", turn, "belt")
    s.box(turn @ vec(0, 0.110, 0.135), (0.034, 0.030, 0.012), "gold", "body", turn, "buckle")
    return {"main": "#9aa6b8"}


def backpack(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(FRONT @ vec(0, 0.24, 0), (0.220, 0.240, 0.150), "main", "body", FRONT, "bag")
    s.box(FRONT @ vec(0, 0.17, 0), (0.200, 0.160, 0.130), "main", "body", FRONT, "bag")
    s.ellipsoid(FRONT @ vec(0, 0.375, 0.035), (0.215, 0.105, 0.150), "main", "body", FRONT, "flap")
    s.box(FRONT @ vec(0, 0.125, 0.145), (0.120, 0.082, 0.032), "main", "body", FRONT, "pocket")
    for x in (-0.115, 0.115):
        s.box(FRONT @ vec(x, 0.285, 0.170), (0.018, 0.070, 0.012), "wood", "body", FRONT, f"strap{x}")
        s.box(FRONT @ vec(x, 0.245, 0.182), (0.026, 0.022, 0.010), "gold", "body", FRONT, f"buckle{x}")
    s.tube(
        FRONT @ vec(-0.21, 0.520, -0.01),
        FRONT @ vec(0.21, 0.520, -0.01),
        0.062,
        0.062,
        "roll",
        "body",
        "bedroll",
    )
    return {"main": "#9c6a3a", "roll": "#7ab86a"}


def money_bag(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 9):
        size = 0.225 * np.sin(np.pi * (0.25 + 0.62 * t)) + 0.01
        s.ellipsoid(vec(0, 0.09 + 0.30 * t, 0), (size, 0.065, size * 0.92), "main", "body", group="sack")
    loop(s, vec(0, 0.405, 0), 0.082, 0.024, "wood", "tie", rot_x(90))
    for a in range(0, 360, 60):
        s.tube(
            vec(0, 0.41, 0), rot_y(a) @ vec(0, 0.515, 0.105), 0.050, 0.030, "main", "body", f"frill{a}"
        )
    s.ellipsoid(vec(0, 0.195, 0.190), (0.092, 0.092, 0.050), "flame_core", "body", group="coin")
    s.box(vec(0, 0.195, 0.246), (0.018, 0.052, 0.006), "wood", "body", ONE, "mark")
    for x, z in ((0.23, 0.12), (0.17, 0.20), (-0.23, 0.13)):
        round_wall(s, 0.012, 0.040, 0.060, 0.060, "gold", f"loose{x}", (x, z))
    return {"main": "#b8894e"}


def lantern(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.055, 0.145, 0.125, "main", "foot")
    round_wall(s, 0.07, 0.27, 0.090, 0.090, "flame_core", "light")
    s.ellipsoid(vec(0, 0.165, 0.080), (0.034, 0.066, 0.022), "flame", "flame", group="fire")
    for a in range(0, 360, 60):
        s.tube(
            rot_y(a) @ vec(0, 0.05, 0.112),
            rot_y(a) @ vec(0, 0.285, 0.112),
            0.013,
            0.013,
            "main",
            "body",
            f"bar{a}",
        )
    round_wall(s, 0.285, 0.315, 0.140, 0.140, "main", "top")
    s.ellipsoid(vec(0, 0.325, 0), (0.105, 0.075, 0.105), "main", "body", group="dome")
    loop(s, vec(0, 0.455, 0), 0.070, 0.014, "main", "grip", FRONT)
    return {"main": "#8a6a34"}


def coffin(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-66) @ rot_z(20)
    c = vec(0, 0.17, 0)
    for depth, mat, shrink in ((-0.03, "wood", 0.0), (0.075, "main", 0.012)):
        for t in np.linspace(-1, 1, 22):
            wide = 0.115 + 0.095 * (1 - abs(t - 0.45) / (0.55 if t > 0.45 else 1.45))
            s.box(
                c + f @ vec(0, 0.40 * t, depth),
                (wide - shrink, 0.022, 0.062),
                mat,
                "body",
                f,
                mat + "lid",
            )
    s.box(c + f @ vec(0, 0.10, 0.145), (0.018, 0.150, 0.010), "gold", "body", f, "cross")
    s.box(c + f @ vec(0, 0.16, 0.145), (0.076, 0.018, 0.010), "gold", "body", f, "cross")
    return {"main": "#7a4a34"}


def cage(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.045, 0.235, 0.235, "main", "floor")
    for i in range(12):
        a = 30 * i
        low, high = rot_y(a) @ vec(0, 0.04, 0.215), rot_y(a) @ vec(0, 0.42, 0.215)
        s.tube(low, high, 0.013, 0.013, "main", "body", f"bar{i}")
        s.tube(high, rot_y(a) @ vec(0, 0.545, 0.095), 0.013, 0.013, "main", "body", f"bar{i}")
        s.tube(
            rot_y(a) @ vec(0, 0.545, 0.095), vec(0, 0.575, 0), 0.013, 0.013, "main", "body", f"bar{i}"
        )
    for y in (0.23, 0.42):
        loop(s, vec(0, y, 0), 0.215, 0.016, "main", f"hoop{y}", rot_x(90))
    loop(s, vec(0, 0.625, 0), 0.042, 0.013, "gold", "hook")
    s.box(rot_y(15) @ vec(0, 0.23, 0.235), (0.034, 0.040, 0.014), "gold", "body", rot_y(15), "lock")
    return {"main": "#5f6678"}


def ladder(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-10) @ rot_z(8)
    for x in (-0.13, 0.13):
        s.tube(f @ vec(x, 0.0, 0), f @ vec(x, 0.78, 0), 0.024, 0.024, "main", "body", f"rail{x}")
    for i, y in enumerate(np.linspace(0.08, 0.70, 6)):
        s.tube(
            f @ vec(-0.13, y, 0.012), f @ vec(0.13, y, 0.012), 0.019, 0.019, "main", "body", f"rung{i}"
        )
    return {"main": "#b07a48"}


def candle(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.0, 0.035, 0.165, 0.180, "gold", "dish")
    loop(s, vec(0.215, 0.050, 0), 0.046, 0.013, "gold", "grip")
    round_wall(s, 0.04, 0.34, 0.070, 0.064, "main", "wax")
    for a, low in ((20, 0.20), (140, 0.25), (-60, 0.16)):
        s.tube(
            rot_y(a) @ vec(0, 0.345, 0.056),
            rot_y(a) @ vec(0, low, 0.068),
            0.022,
            0.026,
            "main",
            "body",
            f"drip{a}",
        )
    s.tube(vec(0, 0.35, 0), vec(0, 0.385, 0), 0.009, 0.009, "outline", "body", "wick")
    s.ellipsoid(vec(0, 0.450, 0), (0.046, 0.082, 0.046), "flame", "flame", group="fire")
    s.ellipsoid(vec(0, 0.430, 0.030), (0.026, 0.046, 0.026), "flame_core", "flame", group="fire")
    return {"main": "#f0e6cc"}


def kite(s: Scene, r: random.Random) -> Colours:
    f = rot_y(-14) @ rot_z(-22)
    c = vec(0, 0.52, 0)
    for t in np.linspace(0, 1, 26):
        y = 0.25 - 0.60 * t
        wide = 0.205 * (1 - abs(y - 0.06) / (0.19 if y > 0.06 else 0.41)) + 0.006
        for sign in (-1, 1):
            mat = "main" if (sign > 0) == (y > 0.06) else "gold"
            s.box(
                c + f @ vec(sign * wide / 2, y, 0),
                (wide / 2, 0.014, 0.008),
                mat,
                "body",
                f,
                f"{mat}{sign}",
            )
    s.tube(
        c + f @ vec(0, 0.25, 0.014), c + f @ vec(0, -0.35, 0.014), 0.009, 0.009, "wood", "body", "stick"
    )
    s.tube(
        c + f @ vec(-0.20, 0.06, 0.014),
        c + f @ vec(0.20, 0.06, 0.014),
        0.009,
        0.009,
        "wood",
        "body",
        "stick",
    )
    tail = c + f @ vec(0, -0.35, 0)
    for i, t in enumerate(np.linspace(0, 1, 16)):
        at = tail + vec(-0.05 * t + 0.045 * np.sin(8 * t), -0.17 * t, 0)
        s.ellipsoid(at, (0.010,) * 3, "wood", "body", group="tail")
        if i % 5 == 3:
            for sign in (-1, 1):
                s.ellipsoid(
                    at + vec(sign * 0.028, 0, 0),
                    (0.028, 0.018, 0.010),
                    "main",
                    "body",
                    rot_z(sign * 20),
                    f"bow{i}",
                )
    return {"main": "#e0423a"}


def skateboard(s: Scene, r: random.Random) -> Colours:
    turn = rot_y(28)
    for t in np.linspace(-1, 1, 21):
        lift = 0.075 * max(0.0, abs(t) - 0.68) / 0.32
        wide = 0.105 * (1 - abs(t) ** 6) ** 0.5 + 0.008
        s.box(turn @ vec(0.36 * t, 0.125 + lift, 0), (0.024, 0.014, wide), "main", "body", turn, "deck")
        s.box(
            turn @ vec(0.36 * t, 0.141 + lift, 0),
            (0.022, 0.004, wide * 0.90),
            "outline",
            "body",
            turn,
            "grip",
        )
    for x in (-0.20, 0.20):
        s.box(turn @ vec(x, 0.085, 0), (0.026, 0.020, 0.070), "metal", "body", turn, f"axle{x}")
        for z in (-0.092, 0.092):
            s.ellipsoid(
                turn @ vec(x, 0.050, z),
                (0.050, 0.050, 0.030),
                "eye_white",
                "wheels",
                turn,
                f"wheel{x}{z}",
            )
    return {"main": "#e0523a"}


def guitar(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-34)
    c = vec(-0.10, 0.20, 0)
    s.ellipsoid(c, (0.175, 0.150, 0.055), "main", "body", f, "body")
    s.ellipsoid(c + f @ vec(0, 0.165, 0), (0.125, 0.115, 0.052), "main", "body", f, "body")
    s.ellipsoid(c + f @ vec(0, 0.095, 0.050), (0.052, 0.052, 0.014), "outline", "body", f, "hole")
    s.box(c + f @ vec(0, -0.055, 0.056), (0.058, 0.015, 0.010), "wood", "body", f, "bridge")
    s.box(c + f @ vec(0, 0.400, 0.040), (0.022, 0.200, 0.014), "fret", "body", f, "neck")
    s.box(c + f @ vec(0, 0.635, 0.036), (0.034, 0.050, 0.014), "wood", "body", f, "head")
    for y in (0.615, 0.655):
        for sign in (-1, 1):
            s.ellipsoid(c + f @ vec(sign * 0.046, y, 0.036), (0.014,) * 3, "gold", "body", group="pegs")
    return {"main": "#d08a3c", "fret": "#4a2c20"}


def beehive(s: Scene, r: random.Random) -> Colours:
    for i in range(6):
        t = i / 5
        size = 0.245 * (1 - (0.92 * t) ** 2.2) ** 0.5
        s.ellipsoid(vec(0, 0.08 + 0.088 * i, 0), (size, 0.058, size), "main", "body", group=f"coil{i}")
    s.ellipsoid(vec(0, 0.115, 0.225), (0.056, 0.056, 0.030), "outline", "body", group="hole")
    for x, y, z in ((0.27, 0.40, 0.08), (-0.27, 0.28, 0.12), (0.17, 0.60, 0.05)):
        s.ellipsoid(vec(x, y, z), (0.034, 0.026, 0.026), "gold", "body", group=f"bee{x}")
        s.ellipsoid(
            vec(x + 0.012, y, z + 0.006), (0.010, 0.027, 0.027), "outline", "body", group=f"bee{x}"
        )
        s.ellipsoid(vec(x, y + 0.034, z), (0.018, 0.020, 0.012), "eye_white", "body", group=f"wing{x}")
    return {"main": "#d89a3a"}


def bone(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-52)
    c = vec(0, 0.22, 0)
    s.tube(c + f @ vec(0, -0.20, 0), c + f @ vec(0, 0.20, 0), 0.044, 0.044, "main", "body", "bone")
    for y in (-0.215, 0.215):
        for x in (-0.050, 0.050):
            s.ellipsoid(c + f @ vec(x, y, 0), (0.066, 0.062, 0.058), "main", "body", group="bone")
    return {"main": "#efe8d2"}


GOODS: list[tuple[str, str, Builder]] = [
    ("bread", r"\bpa(?:o|es)\b|\bbread|\bbaguete", bread),
    ("meat", r"\bcarne|\bcoxa de|\bfrango assado|\bbife|\bmeat|\bsteak|drumstick", meat),
    ("apple", r"\bmaca\b(?! (?:de (?:guerra|ferro)|com))|\bmacas\b|\bapples?\b(?! tree)", apple),
    ("banana", r"\bbananas?\b", banana),
    ("cheese", r"\bqueijo|\bcheese", cheese),
    ("egg", r"\bovos?\b|\beggs?\b", egg),
    ("cake", r"\bbolos?\b|\btorta|\bcakes?\b", cake),
    ("pizza", r"\bpizza", pizza),
    ("burger", r"hamburguer|\bsanduiche|\bburger|sandwich", burger),
    ("milk", r"\bleite\b|\bmilk\b", milk),
    ("table", r"\bmesas?\b|\btables?\b", table),
    ("chair", r"\bcadeiras?\b|\bchairs?\b", chair),
    ("sofa", r"\bsofas?\b|\bpoltrona|\bcouch", sofa),
    ("shelf", r"\bestante|\bprateleira|\bbookshel(?:f|ves)|\bshel(?:f|ves)\b", shelf),
    ("wardrobe", r"\bguarda.?roupa|\barmario|wardrobe|\bcloset", wardrobe),
    ("stove", r"\bfogao|\bfogoes|\bstove", stove),
    ("fridge", r"\bgeladeira|\bfridge|refrigerator", fridge),
    ("screen", r"\btelevisao|\btelevisor|\btv\b|television", screen),
    ("computer", r"\bcomputador|\bnotebook|\blaptop|\bcomputer", computer),
    ("throne", r"\btrono|\bthrone", throne),
    ("fountain", r"\bfonte\b|chafariz|fountain", fountain),
    ("windmill", r"\bmoinho|windmill", windmill),
    ("lighthouse", r"\bfarol\b|lighthouse", lighthouse),
    ("church", r"\bigreja|\bcapela|\bchurch|\bchapel", church),
    ("stall", r"\bbarraca d[eo] (?:feira|frut\w+|mercado)|\bbanca\b|market stall|\bstall\b", stall),
    ("bench", r"\bbanco\b|\bbancos\b|\bbench", bench),
    ("lamp_post", r"\bposte\b|street ?lamp|lamp ?post", lamp_post),
    ("bin", r"\blixeira|\blata de lixo|trash ?can|garbage", bin_),
    ("mailbox", r"caixa de correio|\bmailbox", mailbox),
    ("traffic_light", r"semaforo|traffic light", traffic_light),
    ("bridge", r"\bponte|\bbridge", bridge),
    ("cart", r"\bcarroca|\bcarreta de feno|\bwagon|\bcart\b", cart),
    ("anvil", r"\bbigorna|\banvil", anvil),
    ("furnace", r"\bfornalha|\bforno|\bforja|\bfurnace|\bforge\b|\boven\b", furnace),
    ("cauldron", r"caldeirao|caldeiroes|\bcauldron", cauldron),
    ("ballista", r"\bbalista|\bballista", ballista),
    ("book", r"\blivros?\b|\bgrimorio|\bbooks?\b|\btome\b", book),
    ("scroll", r"pergaminho|\bscrolls?\b", scroll),
    ("map", r"\bmapas?\b|\bmap\b", map_),
    ("ring", r"\banel\b|\baneis\b|\bring\b", ring),
    ("crown", r"\bcoroa|\bcrown", crown),
    ("boots", r"\bbotas?\b|\bboots?\b", boots),
    ("armour", r"\barmadura|\bpeitoral|\barmou?r\b|breastplate", armour),
    ("backpack", r"\bmochila|backpack", backpack),
    (
        "money_bag",
        r"(?:saco|bolsa|sacola) (?:de|com) (?:dinheiro|moedas?|ouro)|money ?bag|coin (?:bag|pouch)",
        money_bag,
    ),
    ("lantern", r"\blanterna|\blampiao|\blamparina|\blantern", lantern),
    ("coffin", r"\bcaixao|\bcaixoes|sarcofago|\bcoffin", coffin),
    ("cage", r"\bgaiola|\bjaula|\bcage\b", cage),
    ("ladder", r"\bescada|\bladder", ladder),
    ("candle", r"\bvelas?\b|\bcastical|\bcandle", candle),
    ("kite", r"\bpipas?\b|papagaio de papel|\bkite", kite),
    ("skateboard", r"\bskates?\b|skateboard", skateboard),
    ("guitar", r"\bviolao|\bguitarra|\bguitar", guitar),
    ("beehive", r"\bcolmeia|\bbeehive", beehive),
    ("bone", r"\bossos?\b|\bbones\b", bone),
]
