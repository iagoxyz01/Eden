"""Food, drinks, fruit and what a kitchen needs.

Each builder faces +z. ``KITCHEN`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.goods import round_wall
from spriteforge.render.landmarks import Builder, Colours
from spriteforge.render.oddments import chain
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

ONE = np.eye(3)


def lathe(s: Scene, profile: list[tuple[float, float]], mat: str, group: str, at: Vec | None = None,
          turn: Vec = ONE, layer: str = "body") -> None:
    """A round body from pairs of height and radius, bottom first."""
    low, high = profile[0][0], profile[-1][0]
    at = vec(0, 0, 0) if at is None else at
    for y in np.linspace(low, high, max(6, int((high - low) / 0.018))):
        w = float(np.interp(y, [p[0] for p in profile], [p[1] for p in profile]))
        s.ellipsoid(at + turn @ vec(0, y, 0), (w, 0.022, w), mat, layer, turn, group, (1, 0.3, 1))


def plate(s: Scene, r: float = 0.38, mat: str = "eye_white") -> None:
    s.ellipsoid(vec(0, 0.030, 0), (r, 0.026, r), mat, "plate", group="plate")
    s.ellipsoid(vec(0, 0.046, 0), (r * 0.74, 0.016, r * 0.74), "bone", "plate", group="dip")


# --- pots and drinks --------------------------------------------------------------------------------
def bucket(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.17), (0.40, 0.25)], "main", "wall")
    for y, w in ((0.10, 0.196), (0.30, 0.236)):
        s.ellipsoid(vec(0, y, 0), (w, 0.014, w), "gunmetal", "body", group=f"hoop{y}")
    s.ellipsoid(vec(0, 0.405, 0), (0.262, 0.020, 0.262), "main", "body", group="lip")
    s.ellipsoid(vec(0, 0.415, 0), (0.225, 0.018, 0.225), "water", "body", group="water")
    s.ellipsoid(vec(-0.07, 0.428, 0.06), (0.070, 0.010, 0.022), "eye_white", "body", group="shine")
    for t in np.linspace(0, 1, 26):
        a = np.pi * t
        s.ellipsoid(vec(0.255 * np.cos(a), 0.40 + 0.27 * np.sin(a), -0.05), (0.015,) * 3, "gunmetal",
                    "body", group="handle")
    return {"main": "#98a2b4", "water": "#4aa8e8"}


def bottle(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.125), (0.02, 0.140), (0.42, 0.140), (0.54, 0.055), (0.74, 0.046)], "main", "glass")
    s.ellipsoid(vec(0, 0.70, 0), (0.060, 0.022, 0.060), "main", "body", group="ring")
    s.tube(vec(0, 0.74, 0), vec(0, 0.80, 0), 0.038, 0.042, "wood", "body", "cork")
    round_wall(s, 0.13, 0.33, 0.146, 0.146, "bone", "label")
    s.ellipsoid(vec(0, 0.235, 0.140), (0.052, 0.052, 0.014), "cape", "body", group="mark")
    s.tube(vec(-0.080, 0.37, 0.110), vec(-0.080, 0.43, 0.110), 0.016, 0.014, "eye_white", "body",
           "shine")
    return {"main": "#3f8a5a", "cape": "#a8323a"}


def wine(s: Scene, r: random.Random) -> Colours:
    colours = bottle(s, r)
    s.transform(ONE, vec(-0.14, 0, 0))
    at = vec(0.20, 0, 0.12)
    lathe(s, [(0, 0.105), (0.02, 0.080), (0.03, 0.018), (0.22, 0.016)], "glass", "stem", at)
    lathe(s, [(0.22, 0.030), (0.27, 0.095), (0.35, 0.105)], "drink", "drink", at)
    lathe(s, [(0.35, 0.108), (0.44, 0.090)], "glass", "rim", at)
    return {**colours, "main": "#3a5a3f", "drink": "#a8203f", "glass": "#d6e6f0"}


def beer(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.18), (0.42, 0.18)], "main", "drink")
    s.ellipsoid(vec(0, 0.015, 0), (0.196, 0.024, 0.196), "glass", "body", group="foot")
    for a in range(0, 360, 45):
        d = rot_y(a) @ vec(0, 0, 0.180)
        s.tube(d + vec(0, 0.05, 0), d + vec(0, 0.36, 0), 0.016, 0.016, "gold", "body", f"rib{a}")
    for a in range(0, 360, 40):
        s.ellipsoid(rot_y(a) @ vec(0, 0.455, 0.125), (0.080, 0.062, 0.080), "eye_white", "foam",
                    group=f"foam{a}")
    s.ellipsoid(vec(0, 0.49, 0), (0.135, 0.062, 0.135), "eye_white", "foam", group="top")
    s.ellipsoid(vec(-0.10, 0.375, 0.150), (0.030, 0.062, 0.026), "eye_white", "foam", group="drip")
    chain(s, [vec(0.17, 0.36, 0), vec(0.29, 0.34, 0), vec(0.31, 0.22, 0), vec(0.27, 0.11, 0),
              vec(0.17, 0.10, 0)], 0.028, 0.028, "glass", "handle")
    return {"main": "#f0a52a", "gold": "#ffd06a", "glass": "#d6e6f0"}


def kettle(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.22), (0.05, 0.265), (0.18, 0.260), (0.32, 0.15)], "main", "belly")
    s.ellipsoid(vec(0, 0.325, 0), (0.155, 0.030, 0.155), "main", "body", group="lid")
    s.ellipsoid(vec(0, 0.375, 0), (0.036,) * 3, "outline", "body", group="knob")
    chain(s, [vec(0.20, 0.12, 0), vec(0.33, 0.20, 0), vec(0.38, 0.33, 0)], 0.056, 0.028, "main", "spout")
    for t in np.linspace(0, 1, 26):
        a = np.pi * t
        s.ellipsoid(vec(0.215 * np.cos(a), 0.28 + 0.27 * np.sin(a), 0), (0.024,) * 3,
                    "wood" if 0.28 < t < 0.72 else "metal", "body", group=f"handle{0.28 < t < 0.72}")
    for i, (x, y) in enumerate(((0.41, 0.42), (0.45, 0.50), (0.41, 0.58))):
        s.ellipsoid(vec(x, y, 0), (0.028 + 0.008 * i,) * 3, "eye_white", "steam", group=f"steam{i}")
    return {"main": "#c8443a"}


def fork(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-38), vec(0, 0.38, 0)
    s.tube(c + f @ vec(0, -0.42, 0), c + f @ vec(0, 0.08, 0), 0.036, 0.022, "main", "body", "stem")
    s.ellipsoid(c + f @ vec(0, 0.14, 0), (0.105, 0.072, 0.024), "main", "body", f, "head")
    for x in (-0.078, -0.026, 0.026, 0.078):
        s.tube(c + f @ vec(x, 0.15, 0), c + f @ vec(x, 0.40, 0), 0.017, 0.010, "main", "body",
               f"tine{x}")
    return {"main": "#c0cad8"}


def spoon(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-38), vec(0, 0.38, 0)
    s.tube(c + f @ vec(0, -0.42, 0), c + f @ vec(0, 0.14, 0), 0.036, 0.022, "main", "body", "stem")
    s.ellipsoid(c + f @ vec(0, 0.28, 0), (0.115, 0.160, 0.030), "main", "body", f, "bowl")
    s.ellipsoid(c + f @ vec(0, 0.285, 0.022), (0.082, 0.122, 0.020), "dark", "body", f, "dip")
    return {"main": "#c0cad8", "dark": "#8a96aa"}


def kitchen_knife(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-42), vec(0, 0.36, 0)
    s.tube(c + f @ vec(0, -0.42, 0), c + f @ vec(0, -0.12, 0), 0.046, 0.040, "wood", "body", "grip")
    for y in (-0.36, -0.27, -0.18):
        s.ellipsoid(c + f @ vec(0, y, 0.040), (0.014, 0.014, 0.010), "gold", "body", group="rivet")
    for t in np.linspace(0, 1, 28):
        w = 0.078 * (1 - max(0.0, (t - 0.45) / 0.55) ** 2)
        s.box(c + f @ vec(0.040 - (0.078 - w), -0.11 + 0.56 * t, 0), (w + 0.004, 0.012, 0.010), "main",
              "body", f, "blade")
    return {"main": "#c8d2de"}


# --- meals ------------------------------------------------------------------------------------------
def meal(s: Scene, r: random.Random) -> Colours:
    plate(s)
    for t in np.linspace(0, 1, 10):
        a = 0.2 + 2.2 * t
        s.ellipsoid(vec(-0.12 + 0.060 * np.cos(a), 0.095, -0.06 + 0.13 * np.sin(a) - 0.05),
                    (0.085, 0.050, 0.066), "eye_white", "food", group="rice")
    s.ellipsoid(vec(-0.12, 0.135, -0.04), (0.10, 0.050, 0.085), "eye_white", "food", group="rice")
    s.ellipsoid(vec(0.13, 0.085, 0.06), (0.150, 0.040, 0.110), "main", "food", rot_y(24), "steak")
    for x in (-0.06, 0, 0.06):
        s.box(vec(0.13, 0.122, 0.06) + rot_y(24) @ vec(x, 0, 0), (0.009, 0.008, 0.075), "outline",
              "food", rot_y(48), "grill")
    for i, (x, z) in enumerate(((-0.17, 0.14), (-0.10, 0.19), (-0.05, 0.13), (-0.12, 0.12))):
        s.ellipsoid(vec(x, 0.075, z), (0.048, 0.034, 0.044), "beans", "food", group=f"bean{i}")
    for i, (x, z) in enumerate(((0.10, -0.17), (0.17, -0.12), (0.05, -0.13))):
        s.ellipsoid(vec(x, 0.090, z), (0.066, 0.040, 0.050), "leaf", "food", rot_y(40 * i), f"leaf{i}")
    s.ellipsoid(vec(0.20, 0.110, -0.12), (0.046, 0.040, 0.046), "tomato", "food", group="tomato")
    return {"main": "#8a4a2c", "beans": "#4a2a26", "leaf": "#5fb04a", "tomato": "#e0403a"}


def soup(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.15), (0.03, 0.14), (0.08, 0.24), (0.20, 0.33)], "bowl", "bowl")
    s.ellipsoid(vec(0, 0.205, 0), (0.342, 0.020, 0.342), "bowl", "body", group="lip")
    s.ellipsoid(vec(0, 0.218, 0), (0.295, 0.018, 0.295), "main", "food", group="soup")
    for i, (x, z, mat) in enumerate(((-0.12, 0.05, "gold"), (0.08, -0.10, "leaf"), (0.14, 0.08, "gold"),
                                     (-0.03, -0.15, "gold"), (0.01, 0.14, "leaf"), (-0.17, -0.08,
                                      "leaf"))):
        s.ellipsoid(vec(x, 0.234, z), (0.045, 0.018, 0.038), mat, "food", rot_y(50 * i), f"bit{i}")
    for i, x in enumerate((-0.11, 0.02, 0.14)):
        chain(s, [vec(x, 0.30, 0), vec(x + 0.035, 0.38, 0), vec(x - 0.02, 0.46, 0),
                  vec(x + 0.02, 0.54, 0)], 0.018, 0.008, "eye_white", f"steam{i}", "steam")
    return {"main": "#e8803a", "bowl": "#4a78b8", "leaf": "#5fb04a"}


def barbecue(s: Scene, r: random.Random) -> Colours:
    for a in (30, 150, 270):
        s.tube(rot_y(a) @ vec(0, 0.28, 0.12), rot_y(a) @ vec(0, 0, 0.25), 0.020, 0.016, "metal", "legs",
               f"leg{a}")
    lathe(s, [(0.22, 0.10), (0.27, 0.24), (0.40, 0.32)], "main", "bowl")
    s.ellipsoid(vec(0, 0.405, 0), (0.335, 0.020, 0.335), "main", "body", group="lip")
    s.ellipsoid(vec(0, 0.415, 0), (0.300, 0.018, 0.300), "flame", "body", group="coal")
    for x in np.linspace(-0.26, 0.26, 8):
        w = (0.31 ** 2 - x * x) ** 0.5
        s.tube(vec(x, 0.440, -w), vec(x, 0.440, w), 0.009, 0.009, "metal", "grill", "grill")
    s.ellipsoid(vec(-0.12, 0.475, 0.06), (0.110, 0.034, 0.080), "steak", "food", rot_y(30), "steak")
    s.ellipsoid(vec(0.12, 0.475, 0.10), (0.090, 0.034, 0.070), "steak", "food", rot_y(-30), "steak2")
    for i, z in enumerate((-0.09, -0.17)):
        s.tube(vec(-0.10, 0.480, z), vec(0.16, 0.480, z), 0.032, 0.032, "sausage", "food", f"sausage{i}")
    for i, (puff, y) in enumerate(((-0.05, 0.60), (0.03, 0.70), (-0.03, 0.80))):
        s.ellipsoid(vec(puff, y, 0), (0.040 + 0.010 * i,) * 3, "smoke", "smoke", group=f"smoke{i}")
    return {"main": "#3b3f52", "steak": "#8a4a2c", "sausage": "#c8503a", "smoke": "#dfe3ea"}


def fries(s: Scene, r: random.Random) -> Colours:
    for i in range(15):
        x, z = -0.15 + 0.075 * (i % 5) + r.uniform(-0.012, 0.012), -0.06 + 0.055 * (i // 5)
        top = 0.60 + r.uniform(-0.07, 0.09)
        s.box(vec(x, top / 2 + 0.06, z), (0.024, top / 2 - 0.06, 0.022), "fried" if i % 2 else "gold",
              "food", rot_z(-60 * x + r.uniform(-4, 4)), f"fry{i}")
    for t in np.linspace(0, 1, 22):
        s.box(vec(0, 0.01 + 0.36 * t, 0), (0.135 + 0.075 * t, 0.012, 0.085 + 0.025 * t), "main", "body",
              group="box")
    s.ellipsoid(vec(0, 0.20, 0.100), (0.080, 0.080, 0.016), "gold", "body", group="mark")
    return {"main": "#d8322e", "fried": "#ffd87a"}


def skewer(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-45), vec(0, 0.40, 0)
    s.tube(c + f @ vec(0, -0.50, 0), c + f @ vec(0, 0.46, 0), 0.016, 0.008, "wood", "body", "stick")
    for i, mat in enumerate(("main", "leaf", "main", "gold", "main", "tomato")):
        y = -0.22 + 0.108 * i
        s.box(c + f @ vec(0, y, 0), (0.088, 0.042, 0.078) if mat == "main" else (0.076, 0.026, 0.070),
              mat, "food", f @ rot_y(20 * i), f"bit{i}")
    return {"main": "#9a4f2c", "leaf": "#5fb04a", "tomato": "#e0403a"}


def popcorn(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 22):
        w = 0.155 + 0.065 * t
        for k in range(5):
            s.box(vec(w * (-0.8 + 0.4 * k), 0.01 + 0.40 * t, 0), (w * 0.205, 0.012, w * 0.86),
                  "eye_white" if k % 2 else "main", "body", group=f"stripe{k}")
    for i in range(30):
        x, z = r.uniform(-0.20, 0.20), r.uniform(-0.15, 0.17)
        y = 0.44 + 0.13 * (1 - (x / 0.24) ** 2) * r.uniform(0.5, 1)
        s.ellipsoid(vec(x, y, z), (0.046, 0.040, 0.044), "gold" if i % 4 == 0 else "corn", "food",
                    group=f"corn{i}")
    s.ellipsoid(vec(0.30, 0.035, 0.12), (0.046, 0.038, 0.044), "corn", "food", group="fallen")
    return {"main": "#d8342e", "corn": "#fff0c0"}


def chocolate(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-12), vec(0, 0.40, 0)
    s.box(c, (0.225, 0.34, 0.030), "main", "body", f, "bar")
    for x in (-0.145, 0, 0.145):
        for y in (0.255, 0.125, -0.005):
            s.box(c + f @ vec(x, y, 0.032), (0.058, 0.050, 0.014), "main", "body", f, f"cell{x}{y}")
    s.box(c + f @ vec(0, -0.225, 0.004), (0.238, 0.135, 0.040), "cape", "body", f, "paper")
    s.box(c + f @ vec(0, -0.225, 0.046), (0.150, 0.042, 0.004), "gold", "body", f, "label")
    for k, x in enumerate(np.linspace(-0.20, 0.20, 6)):
        s.ellipsoid(c + f @ vec(x, -0.090 + 0.018 * (k % 2), 0.030), (0.046, 0.030, 0.020), "metal",
                    "body", f, "foil")
    return {"main": "#6a3a26", "cape": "#a8323a", "metal": "#d6dee8"}


def cookie(s: Scene, r: random.Random) -> Colours:
    f, c = rot_x(-20), vec(0, 0.34, 0)
    s.ellipsoid(c, (0.31, 0.31, 0.066), "main", "body", f, "dough")
    for a in range(0, 360, 30):
        s.ellipsoid(c + f @ rot_z(a + 9) @ vec(0, 0.265, 0), (0.072, 0.066, 0.056), "main", "body", f,
                    "dough")
    for x, y in ((-0.14, 0.13), (0.05, 0.19), (0.17, 0.04), (-0.03, 0.00), (-0.19, -0.08), (0.06, -0.17),
                 (-0.09, -0.20), (0.19, -0.13)):
        s.ellipsoid(c + f @ vec(x, y, 0.062), (0.038, 0.034, 0.024), "dark", "body", f, f"chip{x}")
    return {"main": "#d29a55", "dark": "#5a3020"}


def fried_egg(s: Scene, r: random.Random) -> Colours:
    for x, z, w in ((0, 0, 0.25), (-0.17, 0.05, 0.13), (0.16, -0.08, 0.14), (0.06, 0.17, 0.13),
                    (-0.08, -0.16, 0.13), (0.19, 0.10, 0.10)):
        s.ellipsoid(vec(x, 0.030, z), (w, 0.030, w), "eye_white", "body", group="white")
    s.ellipsoid(vec(0, 0.070, 0), (0.125, 0.076, 0.125), "main", "body", group="yolk")
    s.ellipsoid(vec(-0.040, 0.125, 0.045), (0.032, 0.018, 0.026), "eye_white", "body", group="shine")
    return {"main": "#f8b02a"}


def shrimp(s: Scene, r: random.Random) -> Colours:
    spots = []
    for i, t in enumerate(np.linspace(0, 1, 9)):
        a = np.radians(200 - 245 * t)
        w = 0.105 - 0.055 * t
        at = vec(0.20 * np.cos(a), 0.36 + 0.20 * np.sin(a), 0)
        spots.append(at)
        s.ellipsoid(at, (w, w, w * 0.85), "main" if i % 2 else "pale", "body", group=f"ring{i}")
        if 1 < i < 8:
            s.tube(at, at * 0.62 + vec(0, 0.36, 0) * 0.38 + vec(0, -0.05, 0.04), 0.014, 0.006, "main",
                   "body", f"leg{i}")
    head, tail = spots[0], spots[-1]
    s.tube(head, head + vec(-0.05, -0.17, 0), 0.095, 0.012, "main", "body", "nose")
    s.ellipsoid(head + vec(-0.065, -0.05, 0.075), (0.020,) * 3, "outline", "body", group="eye")
    for k in (0, 1):
        chain(s, [head + vec(-0.05, -0.12, 0.02), head + vec(-0.14 - 0.03 * k, -0.02 + 0.06 * k, 0.03),
                  head + vec(-0.12, 0.20 + 0.10 * k, 0.03)], 0.009, 0.005, "main", f"feeler{k}")
    for a in (-40, 0, 40):
        s.ellipsoid(tail + rot_z(a - 190) @ vec(0, 0.070, 0), (0.028, 0.070, 0.016), "main", "body",
                    rot_z(a - 190), f"tail{a}")
    return {"main": "#ee7048", "pale": "#ffb08c"}


# --- fruit and vegetables ---------------------------------------------------------------------------
def potato(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-20)
    for x, y, w, h in ((-0.10, 0.25, 0.21, 0.19), (0.12, 0.26, 0.20, 0.17), (0, 0.27, 0.25, 0.20)):
        s.ellipsoid(vec(x, y, 0), (w, h, 0.17), "main", "body", f, "body")
    for x, y in ((-0.16, 0.32), (0.05, 0.36), (0.18, 0.25), (-0.04, 0.20), (-0.20, 0.17), (0.12, 0.15)):
        s.ellipsoid(vec(x, y, 0.150), (0.024, 0.012, 0.014), "dark", "body", f, f"eye{x}")
    return {"main": "#c89a5a", "dark": "#7a5230"}


def onion(s: Scene, r: random.Random) -> Colours:
    for i, a in enumerate(range(0, 360, 30)):
        d = rot_y(a) @ vec(0, 0, 0.085)
        s.ellipsoid(d + vec(0, 0.25, 0), (0.175, 0.205, 0.175), "main" if i % 2 else "pale", "body",
                    group=f"skin{i % 2}")
    s.tube(vec(0, 0.42, 0), vec(0.02, 0.62, 0), 0.075, 0.016, "main", "body", "neck")
    for x in (-0.05, 0, 0.05):
        s.tube(vec(x, 0.06, 0.03), vec(x * 1.8, 0.0, 0.05), 0.012, 0.005, "bone", "body", "root")
    return {"main": "#c86a3a", "pale": "#dc8a52"}


def chili(s: Scene, r: random.Random) -> Colours:
    chain(s, [vec(-0.20, 0.60, 0), vec(-0.16, 0.44, 0), vec(-0.05, 0.28, 0), vec(0.12, 0.16, 0),
              vec(0.32, 0.12, 0)], 0.115, 0.008, "main", "pod")
    s.ellipsoid(vec(-0.20, 0.625, 0), (0.115, 0.048, 0.110), "leaf", "body", rot_z(12), "cap")
    chain(s, [vec(-0.20, 0.64, 0), vec(-0.18, 0.74, 0), vec(-0.11, 0.80, 0)], 0.026, 0.020, "leaf",
          "stem")
    s.ellipsoid(vec(-0.20, 0.48, 0.100), (0.022, 0.075, 0.014), "eye_white", "body", rot_z(14), "shine")
    return {"main": "#e02f2a", "leaf": "#4a9a48"}


def pineapple(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0.0, 0.13), (0.06, 0.185), (0.24, 0.205), (0.42, 0.165), (0.47, 0.10)], "main", "fruit")
    for i, y in enumerate(np.linspace(0.05, 0.42, 6)):
        w = float(np.interp(y, [0.0, 0.06, 0.24, 0.42], [0.13, 0.185, 0.205, 0.165]))
        for k in range(10):
            d = rot_y(36 * k + 18 * (i % 2)) @ vec(0, y, w)
            s.ellipsoid(d, (0.024, 0.022, 0.024), "dark", "body", group=f"scale{i}{k}")
    for ring, (count, lean, long) in enumerate(((8, 50, 0.22), (6, 26, 0.29), (3, 6, 0.33))):
        for k in range(count):
            f = rot_y(360 * k / count + 25 * ring) @ rot_x(lean)
            s.tube(vec(0, 0.46, 0), vec(0, 0.46, 0) + f @ vec(0, long, 0), 0.044, 0.006, "leaf",
                   "leaves", f"leaf{ring}{k}")
    return {"main": "#f0b030", "dark": "#b06a20", "leaf": "#3f9a4a"}


def coconut(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(-0.14, 0.23, -0.06), (0.225, 0.225, 0.225), "main", "body", group="whole")
    for x, y in ((-0.20, 0.32), (-0.11, 0.34), (-0.16, 0.25)):
        s.ellipsoid(vec(x, y, 0.135), (0.024, 0.024, 0.018), "outline", "body", group=f"eye{x}")
    f, c = rot_y(26) @ rot_x(-34), vec(0.19, 0.17, 0.16)
    s.ellipsoid(c + f @ vec(0, 0, -0.04), (0.185, 0.185, 0.135), "main", "half", f, "shell")
    s.ellipsoid(c + f @ vec(0, 0, 0.050), (0.180, 0.180, 0.040), "eye_white", "half", f, "flesh")
    s.ellipsoid(c + f @ vec(0, 0, 0.078), (0.120, 0.120, 0.020), "milk", "half", f, "milk")
    return {"main": "#7a4a2c", "milk": "#c8e0ee"}


def pear(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0.0, 0.08), (0.06, 0.20), (0.20, 0.235), (0.36, 0.150), (0.50, 0.095), (0.56, 0.030)],
          "main", "fruit")
    s.tube(vec(0, 0.55, 0), vec(0.04, 0.68, 0), 0.018, 0.016, "wood", "body", "stem")
    s.ellipsoid(vec(0.13, 0.645, 0), (0.110, 0.045, 0.022), "leaf", "body", rot_z(18), "leaf")
    s.ellipsoid(vec(-0.09, 0.27, 0.185), (0.034, 0.055, 0.018), "eye_white", "body", rot_z(-14), "shine")
    return {"main": "#b8d048", "leaf": "#3f9a4a"}


def lemon(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-60), vec(-0.05, 0.27, 0)
    s.ellipsoid(c, (0.185, 0.235, 0.185), "main", "body", f, "fruit")
    for sign in (-1, 1):
        s.ellipsoid(c + f @ vec(0, sign * 0.225, 0), (0.060, 0.070, 0.060), "main", "body", f, "fruit")
    s.ellipsoid(c + f @ vec(0.05, 0.33, 0), (0.046, 0.105, 0.020), "leaf", "body", f @ rot_z(-30),
                "leaf")
    half = vec(0.21, 0.14, 0.17)
    s.ellipsoid(half, (0.150, 0.150, 0.050), "main", "slice", group="peel")
    s.ellipsoid(half + vec(0, 0, 0.036), (0.128, 0.128, 0.028), "eye_white", "slice", group="white")
    for k in range(6):
        d = rot_z(60 * k + 30)
        s.ellipsoid(half + vec(0, 0, 0.060) + d @ vec(0, 0.064, 0), (0.030, 0.046, 0.012), "main",
                    "slice", d, f"cell{k}")
    return {"main": "#f4d83a", "leaf": "#3f9a4a"}


KITCHEN: list[tuple[str, str, float, Builder]] = [
    ("bucket", r"\bbaldes?\b|\bbuckets?\b", 14, bucket),
    ("wine", r"\bvinhos?\b|\bwine\b", 0, wine),
    ("beer", r"cervejas?\b|\bchopp?s?\b|\bbeers?\b", 0, beer),
    ("bottle", r"\bgarrafas?\b(?! quebrad)|\bbottles?\b", 0, bottle),
    ("kettle", r"\bchaleiras?\b|\bbules?\b|\bkettle|tea ?pot", 14, kettle),
    ("fork", r"\bgarfos?\b|\bforks?\b", 0, fork), ("spoon", r"\bcolher(?:es)?\b|\bspoons?\b", 0, spoon),
    ("kitchen_knife", r"facas? de (?:cozinha|chef|carne|pao)|kitchen knife", 0, kitchen_knife),
    ("meal", r"\bpratos?\b|\brefeicao|\balmoco|\bmeal\b", 16, meal),
    ("soup", r"\bsopas?\b|\bensopado|\bcaldo\b|\bsoup|\bstew\b|\bramen\b", 0, soup),
    ("barbecue", r"churrasqueira|churrasco|\bbarbecue|\bbbq\b", 20, barbecue),
    ("skewer", r"espetinhos?\b|espeto de carne|\bskewer|\bkebab", 0, skewer),
    ("fries", r"batatas? fritas?|french fries|\bfries\b", 16, fries),
    ("popcorn", r"\bpipocas?\b|\bpop ?corn", 18, popcorn),
    ("chocolate", r"\bchocolates?\b", 14, chocolate),
    ("cookie", r"\bbiscoitos?\b|\bbolachas?\b|\bcookies?\b", 0, cookie),
    ("fried_egg", r"ovos? fritos?|fried egg", 0, fried_egg),
    ("shrimp", r"\bcamar(?:ao|oes)\b|\bshrimps?\b|\bprawn", 0, shrimp),
    ("potato", r"\bbatatas?\b(?! frita)|\bpotato", 0, potato),
    ("onion", r"\bcebolas?\b|\bonions?\b", 0, onion),
    ("chili", r"\bpimentas?\b|\bchil+i\b|hot pepper", 0, chili),
    ("pineapple", r"\babacaxis?\b|\bananas\b|pineapple", 0, pineapple),
    ("coconut", r"\bcocos?\b|\bcoconuts?\b(?! tree)", 0, coconut),
    ("pear", r"\bperas?\b|\bpears?\b", 0, pear),
    ("lemon", r"\blim(?:ao|oes)\b|\blemons?\b|\blimes?\b", 0, lemon),
]
