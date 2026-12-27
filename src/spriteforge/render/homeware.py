"""What fills a home, a gym and a toy box: furniture, small machines, sport, music and parties.

Each builder faces +z. ``HOMEWARE`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.goods import loop
from spriteforge.render.kitchen import lathe
from spriteforge.render.landmarks import Builder, Colours, spin
from spriteforge.render.larder import blob
from spriteforge.render.oddments import chain
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec


def box(
    s: Scene,
    x: float,
    y: float,
    z: float,
    half: tuple[float, float, float],
    mat: str,
    group: str,
    rot: Vec | None = None,
) -> None:
    s.box(vec(x, y, z), half, mat, "body", rot, group)


def rod(
    s: Scene,
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    w: float,
    mat: str,
    group: str,
) -> None:
    s.tube(vec(*a), vec(*b), w, w, mat, "body", group)


# --- furniture --------------------------------------------------------------------------------------
def desk_lamp(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.150), (0.03, 0.150), (0.05, 0.050), (0.10, 0.030)], "gold", "foot")
    rod(s, (0, 0.08, 0), (0, 0.44, 0), 0.020, "gold", "stem")
    blob(s, 0, 0.22, 0, (0.052, 0.052, 0.052), "gold", "knob")
    s.ellipsoid(vec(0, 0.405, 0), (0.225, 0.020, 0.225), "flame_core", "body", group="light")
    lathe(s, [(0.42, 0.250), (0.68, 0.140)], "main", "shade")
    for y, w in ((0.420, 0.258), (0.685, 0.148)):
        s.ellipsoid(vec(0, y, 0), (w, 0.016, w), "band", "body", group=f"rim{y}")
    rod(s, (0.10, 0.40, 0.17), (0.10, 0.27, 0.17), 0.007, "gold", "cord")
    blob(s, 0.10, 0.26, 0.17, (0.015,) * 3, "gold", "bead")
    return {"main": "#f2d08a", "band": "#c8743a"}


def bunk_bed(s: Scene, r: random.Random) -> Colours:
    for x in (-0.20, 0.20):
        for z in (-0.38, 0.38):
            box(s, x, 0.40, z, (0.026, 0.40, 0.026), "wood", f"post{x}{z}")
    for y, quilt in ((0.17, "main"), (0.56, "band")):
        box(s, 0, y, 0, (0.20, 0.030, 0.38), "wood", f"frame{y}")
        box(s, 0, y + 0.055, 0, (0.180, 0.035, 0.360), "eye_white", f"mattress{y}")
        box(s, 0, y + 0.075, 0.09, (0.192, 0.034, 0.270), quilt, f"quilt{y}")
        box(s, 0, y + 0.108, -0.165, (0.190, 0.008, 0.030), "eye_white", f"fold{y}")
        s.ellipsoid(
            vec(0, y + 0.115, -0.275), (0.130, 0.040, 0.070), "eye_white", "body", group=f"pillow{y}"
        )
    for z in (-0.38, 0.38):
        box(s, 0, 0.76, z, (0.20, 0.028, 0.016), "wood", f"end{z}")
    box(s, 0.205, 0.71, -0.18, (0.012, 0.020, 0.19), "wood", "guard")
    for z in (0.12, 0.28):
        rod(s, (0.245, 0.0, z), (0.215, 0.66, z), 0.016, "wood", f"rail{z}")
    for y in np.linspace(0.10, 0.58, 5):
        rod(s, (0.240 - 0.04 * y, y, 0.12), (0.240 - 0.04 * y, y, 0.28), 0.014, "wood", f"rung{y:.2f}")
    return {"main": "#d8483a", "band": "#3f7fd0", "wood": "#b87c42"}


def crib(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.13, 0, (0.21, 0.022, 0.32), "wood", "base")
    box(s, 0, 0.175, 0, (0.190, 0.032, 0.300), "eye_white", "mattress")
    box(s, 0, 0.200, 0.10, (0.196, 0.022, 0.190), "main", "quilt")
    s.ellipsoid(vec(0, 0.225, -0.20), (0.110, 0.030, 0.062), "eye_white", "body", group="pillow")
    for x in (-0.21, 0.21):
        rod(s, (x, 0.44, -0.32), (x, 0.44, 0.32), 0.018, "wood", f"rail{x}")
        for z in np.linspace(-0.26, 0.26, 7).tolist():
            rod(s, (x, 0.13, z), (x, 0.44, z), 0.009, "wood", f"bar{x}{z:.2f}")
        for z in (-0.32, 0.32):
            box(s, x, 0.26, z, (0.022, 0.26, 0.022), "wood", f"post{x}{z}")
            blob(s, x, 0.535, z, (0.028,) * 3, "wood", f"knob{x}{z}")
    for z in (-0.32, 0.32):
        rod(s, (-0.21, 0.44, z), (0.21, 0.44, z), 0.018, "wood", f"end{z}")
        for x in (-0.13, -0.045, 0.045, 0.13):
            rod(s, (x, 0.13, z), (x, 0.44, z), 0.009, "wood", f"slat{x}{z}")
    chain(
        s,
        [
            vec(0, 0.50 + 0.30 * np.sin(t), -0.32 + 0.30 * (1 - np.cos(t)))
            for t in np.linspace(0, 1.4, 9)
        ],
        0.012,
        0.010,
        "wood",
        "arm",
    )
    for i, (x, z) in enumerate(((-0.08, -0.06), (0.08, -0.06), (0.0, 0.04))):
        rod(s, (0, 0.79, -0.06), (x, 0.68, z), 0.005, "metal", f"string{i}")
        blob(s, x, 0.66, z, (0.030,) * 3, ("gold", "main", "pink")[i], f"toy{i}")
    return {"main": "#8fc8f0", "wood": "#f0dcc0", "pink": "#f58ab0"}


def desk(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.42, 0, (0.40, 0.022, 0.21), "main", "top")
    box(s, 0.27, 0.205, 0, (0.115, 0.195, 0.185), "main", "drawers")
    for y in (0.085, 0.205, 0.325):
        box(s, 0.27, y, 0.188, (0.098, 0.050, 0.008), "front", f"drawer{y}")
        blob(s, 0.27, y, 0.204, (0.024, 0.010, 0.012), "gold", f"handle{y}")
    for z in (-0.17, 0.17):
        box(s, -0.36, 0.20, z, (0.024, 0.20, 0.024), "main", f"leg{z}")
    box(s, -0.06, 0.27, -0.17, (0.30, 0.10, 0.012), "main", "back")
    box(s, -0.08, 0.452, 0.03, (0.120, 0.008, 0.085), "eye_white", "paper", rot_y(8))
    for i, (tall, mat) in enumerate(((0.085, "red"), (0.100, "sky"), (0.075, "gold"))):
        box(s, 0.22 + 0.046 * i, 0.445 + tall, -0.10, (0.020, tall, 0.065), mat, f"book{i}")
    lathe(s, [(0, 0.030), (0.08, 0.034)], "gunmetal", "cup", vec(-0.30, 0.445, -0.08))
    for x, mat in ((-0.312, "gold"), (-0.288, "red")):
        rod(s, (x, 0.50, -0.08), (x * 1.04, 0.60, -0.09), 0.009, mat, f"pencil{x}")
    return {"main": "#a8683a", "front": "#c0824c", "red": "#d8483a", "sky": "#4a90d8"}


def curtain(s: Scene, r: random.Random) -> Colours:
    rod(s, (-0.42, 0.78, 0), (0.42, 0.78, 0), 0.018, "gold", "rod")
    for sign in (-1, 1):
        blob(s, sign * 0.44, 0.78, 0, (0.036,) * 3, "gold", f"end{sign}")
        for k in np.linspace(0, 1, 9):
            spots = []
            for t in np.linspace(0, 1, 15):
                pull = 0.56 * float(np.exp(-(((t - 0.62) / 0.26) ** 2)))
                x = 0.03 + 0.35 * k
                spots.append(
                    vec(sign * (x + (0.36 - x) * pull), 0.76 - 0.74 * t, 0.026 * (-1) ** int(k * 8))
                )
            chain(
                s, spots, 0.032, 0.036, "main" if int(k * 8) % 2 == 0 else "dark", f"fold{sign}{k:.2f}"
            )
        blob(s, sign * 0.27, 0.300, 0.040, (0.105, 0.020, 0.040), "gold", f"tie{sign}", rot_z(12 * sign))
    for x in np.linspace(-0.38, 0.38, 12):
        blob(s, x, 0.725, 0.040, (0.040, 0.046, 0.022), "main", f"top{x:.2f}")
    return {"main": "#c8323f", "dark": "#8f2032"}


def pillow(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.130, 0), (0.300, 0.105, 0.190), "main", "body", group="pillow")
    for sx in (-1, 1):
        for sz in (-1, 1):
            for t in np.linspace(0, 1, 8):
                w = 0.120 * (1 - t) + 0.028
                blob(
                    s,
                    sx * (0.16 + 0.17 * t),
                    0.130 + 0.01 * t,
                    sz * (0.08 + 0.13 * t),
                    (w, 0.075 * (1 - t) + 0.022, w),
                    "main",
                    "pillow",
                )
    return {"main": "#eef0f8"}


def blanket(s: Scene, r: random.Random) -> Colours:
    for i in range(4):
        y = 0.050 + 0.082 * i
        box(s, 0, y, 0, (0.30, 0.034, 0.22), "main", f"layer{i}")
        s.tube(vec(-0.30, y, 0.215), vec(0.30, y, 0.215), 0.040, 0.040, "main", "body", f"fold{i}")
        for x in (-0.17, 0.0, 0.17):
            box(s, x, y, 0.232, (0.026, 0.037, 0.026), "band", f"stripe{i}{x}")
    for x in (-0.17, 0.0, 0.17):
        box(s, x, 0.332, 0, (0.026, 0.004, 0.22), "band", f"top{x}")
    for z in (-0.12, 0.06):
        box(s, 0, 0.333, z, (0.30, 0.004, 0.022), "light", f"cross{z}")
    return {"main": "#c8483a", "band": "#f2d8a0", "light": "#7a2a34"}


# --- small machines and the kitchen -----------------------------------------------------------------
def blender(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.165), (0.05, 0.170), (0.20, 0.125)], "main", "base")
    blob(s, 0, 0.105, 0.150, (0.034, 0.034, 0.018), "metal", "dial")
    for x in (-0.075, 0.075):
        blob(s, x, 0.095, 0.138, (0.016, 0.016, 0.014), "eye_white", f"button{x}")
    lathe(s, [(0.21, 0.105), (0.43, 0.150)], "drink", "drink")
    lathe(s, [(0.45, 0.156), (0.59, 0.180)], "glass", "jar")
    s.ellipsoid(vec(0, 0.605, 0), (0.186, 0.030, 0.186), "gunmetal", "body", group="lid")
    blob(s, 0, 0.645, 0, (0.056, 0.030, 0.056), "gunmetal", "cap")
    chain(
        s,
        [vec(0.155 + 0.090 * np.sin(t), 0.41 + 0.13 * np.cos(t), 0) for t in np.linspace(0.1, 3.0, 11)],
        0.022,
        0.022,
        "glass",
        "handle",
    )
    for x, y in ((-0.05, 0.32), (0.04, 0.38), (0.02, 0.28)):
        blob(s, x, y, 0.128, (0.016,) * 3, "eye_white", f"bubble{y}")
    return {"main": "#d8323a", "drink": "#f0709a", "glass": "#cfe6f0"}


def toaster(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.170, 0, (0.255, 0.135, 0.130), "main", "body")
    for x in (-0.255, 0.255):
        s.ellipsoid(vec(x, 0.170, 0), (0.030, 0.135, 0.130), "main", "body", group=f"side{x}")
    s.tube(vec(-0.25, 0.300, 0), vec(0.25, 0.300, 0), 0.050, 0.050, "main", "body", "top")
    for z in (-0.052, 0.058):
        box(s, 0, 0.345, z, (0.200, 0.010, 0.024), "outline", f"slot{z}")
        box(s, 0, 0.410, z, (0.155, 0.085, 0.017), "crumb", f"toast{z}")
        for x in (-0.085, 0.085):
            blob(s, x, 0.485, z, (0.085, 0.052, 0.019), "crust", f"crust{z}{x}")
        box(s, 0, 0.405, z + 0.012, (0.130, 0.076, 0.008), "crumb", f"face{z}")
    box(s, 0.292, 0.215, 0, (0.022, 0.020, 0.034), "outline", "lever")
    for x in (-0.16, 0.16):
        box(s, x, 0.018, 0, (0.040, 0.018, 0.110), "outline", f"foot{x}")
    box(s, -0.06, 0.200, 0.134, (0.120, 0.012, 0.004), "eye_white", "shine")
    return {"main": "#b4bece", "crumb": "#f0c078", "crust": "#b8702e"}


def coffee_maker(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.040, 0.02, (0.200, 0.040, 0.220), "main", "base")
    box(s, 0, 0.320, -0.130, (0.200, 0.300, 0.075), "main", "tower")
    box(s, 0, 0.560, 0.030, (0.200, 0.085, 0.195), "main", "head")
    box(s, 0, 0.580, 0.228, (0.110, 0.030, 0.006), "outline", "panel")
    blob(s, 0.055, 0.580, 0.236, (0.012,) * 3, "red", "light")
    blob(s, -0.045, 0.580, 0.236, (0.012,) * 3, "green", "go")
    s.ellipsoid(vec(0, 0.086, 0.060), (0.140, 0.010, 0.140), "gunmetal", "body", group="plate")
    at = vec(0, 0.095, 0.060)
    lathe(s, [(0, 0.110), (0.05, 0.142), (0.13, 0.142)], "coffee", "coffee", at)
    lathe(s, [(0.145, 0.140), (0.21, 0.100), (0.25, 0.104)], "glass", "jug", at)
    s.ellipsoid(at + vec(0, 0.265, 0), (0.104, 0.018, 0.104), "outline", "body", group="lid")
    chain(
        s,
        [
            at + vec(0.135 + 0.080 * np.sin(t), 0.12 + 0.085 * np.cos(t), 0.03)
            for t in np.linspace(0.1, 3.0, 9)
        ],
        0.019,
        0.019,
        "outline",
        "handle",
    )
    return {
        "main": "#5a5a70",
        "coffee": "#4a2a1c",
        "glass": "#d0e6f0",
        "red": "#ff4a3a",
        "green": "#5ae06a",
    }


def drinking_glass(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.120), (0.03, 0.130)], "glass", "foot")
    lathe(s, [(0.045, 0.133), (0.33, 0.172)], "main", "drink")
    s.ellipsoid(vec(0, 0.338, 0), (0.166, 0.014, 0.166), "light", "body", group="top")
    lathe(s, [(0.36, 0.178), (0.45, 0.190)], "glass", "rim")
    s.ellipsoid(vec(0, 0.470, 0), (0.168, 0.012, 0.168), "light", "body", group="mouth")
    s.tube(
        vec(-0.092, 0.10, 0.118), vec(-0.115, 0.32, 0.138), 0.013, 0.013, "eye_white", "body", "shine"
    )
    return {"main": "#6cc0ee", "light": "#a8def8", "glass": "#d8eaf4"}


def jug(s: Scene, r: random.Random) -> Colours:
    lathe(
        s,
        [(0, 0.120), (0.05, 0.180), (0.20, 0.215), (0.36, 0.130), (0.48, 0.125), (0.54, 0.155)],
        "main",
        "jug",
    )
    s.ellipsoid(vec(0, 0.552, 0), (0.130, 0.014, 0.130), "dark", "body", group="mouth")
    s.ellipsoid(vec(-0.150, 0.545, 0), (0.060, 0.022, 0.050), "main", "body", rot_z(-20), "spout")
    chain(
        s,
        [vec(0.135 + 0.130 * np.sin(t), 0.35 + 0.165 * np.cos(t), 0) for t in np.linspace(0.1, 2.9, 14)],
        0.026,
        0.026,
        "main",
        "handle",
    )
    for a, spot in spin(12, 0.212):
        blob(s, spot[0], 0.200, spot[2], (0.030, 0.030, 0.012), "band", f"dot{a:.0f}", rot_y(a))
    return {"main": "#5f8fd0", "dark": "#2f4a78", "band": "#f2ead0"}


def mop(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0.14, 0.24, 0), vec(-0.14, 0.92, 0), 0.020, 0.020, "wood", "body", "stick")
    blob(s, 0.145, 0.220, 0, (0.070, 0.046, 0.050), "band", "clamp", rot_z(22))
    for i in range(17):
        a = 2 * np.pi * i / 17
        out = 0.17 + 0.05 * (i % 2)
        chain(
            s,
            [
                vec(0.155 + out * t * np.sin(a), 0.205 - 0.185 * t**0.7, 0.8 * out * t * np.cos(a))
                for t in np.linspace(0, 1, 7)
            ],
            0.026,
            0.021,
            "main",
            f"strand{i}",
        )
    return {"main": "#eceff6", "band": "#3f8fd8", "wood": "#d89a4a"}


def squeegee(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0.06, 0.08, 0), vec(-0.16, 0.94, 0), 0.020, 0.020, "wood", "body", "stick")
    box(s, 0.06, 0.070, 0, (0.250, 0.034, 0.030), "main", "head")
    box(s, 0.06, 0.022, 0, (0.250, 0.022, 0.012), "outline", "rubber")
    blob(s, 0.052, 0.120, 0, (0.044, 0.050, 0.036), "main", "socket")
    return {"main": "#3f9ad8", "wood": "#d89a4a"}


def faucet(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.36, -0.20), (0.085, 0.085, 0.024), "main", "body", group="flange")
    s.tube(vec(0, 0.36, -0.20), vec(0, 0.36, 0.06), 0.052, 0.050, "main", "body", "pipe")
    chain(
        s,
        [
            vec(0, 0.36 - 0.115 * (1 - np.cos(t)), 0.06 + 0.115 * np.sin(t))
            for t in np.linspace(0, 1.6, 8)
        ],
        0.050,
        0.044,
        "main",
        "spout",
    )
    s.ellipsoid(vec(0, 0.225, 0.176), (0.054, 0.018, 0.054), "main", "body", group="lip")
    rod(s, (0, 0.38, -0.03), (0, 0.49, -0.03), 0.028, "main", "stem")
    for a in (0, 90):
        d = rot_y(a) @ vec(0.115, 0, 0)
        s.tube(vec(0, 0.50, -0.03) - d, vec(0, 0.50, -0.03) + d, 0.024, 0.024, "band", "body", "wheel")
    for y, k in ((0.13, 0.028), (0.05, 0.020)):
        blob(s, 0, y, 0.178, (k * 0.8, k * 1.4, k * 0.8), "water", f"drop{y}")
    return {"main": "#c0cad8", "band": "#d8483a", "water": "#5fc0f4"}


def nails(s: Scene, r: random.Random) -> Colours:
    for i, (x, z, a) in enumerate(
        ((-0.18, 0.02, 24), (0.02, 0.10, -14), (0.20, -0.03, 38), (0.02, -0.13, 78))
    ):
        f = rot_z(a)
        c = vec(x, 0.20, z)
        s.tube(
            c + f @ vec(0, 0.17, 0), c + f @ vec(0, -0.13, 0), 0.022, 0.020, "main", "body", f"nail{i}"
        )
        s.tube(
            c + f @ vec(0, -0.13, 0), c + f @ vec(0, -0.20, 0), 0.020, 0.003, "main", "body", f"nail{i}"
        )
        s.ellipsoid(c + f @ vec(0, 0.18, 0), (0.054, 0.017, 0.054), "main", "body", f, f"head{i}")
    return {"main": "#a2acbe"}


def shopping_bag(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.220, 0, (0.200, 0.220, 0.100), "main", "bag")
    box(s, 0, 0.442, 0, (0.180, 0.004, 0.080), "dark", "mouth")
    for z in (-0.080, 0.095):
        chain(
            s,
            [vec(0.095 * np.cos(t), 0.43 + 0.155 * np.sin(t), z) for t in np.linspace(0, np.pi, 13)],
            0.014,
            0.014,
            "dark",
            f"handle{z}",
        )
    blob(s, 0, 0.215, 0.100, (0.080, 0.080, 0.008), "eye_white", "mark")
    for sign in (-1, 1):
        blob(s, sign * 0.022, 0.230, 0.116, (0.028, 0.028, 0.006), "main", "heart")
    for t in np.linspace(0, 1, 6):
        box(s, 0, 0.222 - 0.052 * t, 0.118, (0.045 * (1 - t) + 0.004, 0.007, 0.004), "main", "heart")
    return {"main": "#e8547a", "dark": "#8f2a4a"}


def pen(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-42)
    c = vec(0, 0.32, 0)

    def along(y0: float, y1: float, a: float, b: float, mat: str, group: str) -> None:
        s.tube(c + f @ vec(0, y0, 0), c + f @ vec(0, y1, 0), a, b, mat, "body", group)

    along(-0.24, 0.12, 0.050, 0.052, "main", "barrel")
    along(0.12, 0.36, 0.056, 0.050, "dark", "cap")
    along(-0.34, -0.24, 0.018, 0.050, "metal", "nose")
    along(-0.40, -0.34, 0.005, 0.016, "outline", "tip")
    along(0.105, 0.135, 0.059, 0.059, "gold", "ring")
    s.tube(
        c + f @ vec(0.054, 0.33, 0.02),
        c + f @ vec(0.062, 0.14, 0.02),
        0.013,
        0.013,
        "gold",
        "body",
        "clip",
    )
    return {"main": "#3a6ad0", "dark": "#24427f"}


def light_switch(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.30, 0, (0.180, 0.260, 0.022), "main", "plate")
    box(s, 0, 0.30, 0.024, (0.090, 0.140, 0.010), "dark", "well")
    box(s, 0, 0.350, 0.050, (0.080, 0.080, 0.022), "eye_white", "up", rot_x(-16))
    box(s, 0, 0.225, 0.036, (0.080, 0.062, 0.014), "eye_white", "down", rot_x(8))
    blob(s, 0, 0.405, 0.080, (0.014,) * 3, "green", "light")
    for y in (0.085, 0.515):
        blob(s, 0, y, 0.026, (0.018, 0.018, 0.008), "metal", f"screw{y}")
    return {"main": "#e4e6ee", "dark": "#8a90a4", "green": "#4ad860"}


def socket(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.26, 0, (0.200, 0.200, 0.022), "main", "plate")
    s.ellipsoid(vec(0, 0.26, 0.022), (0.145, 0.145, 0.012), "dark", "body", group="ring")
    s.ellipsoid(vec(0, 0.26, 0.030), (0.125, 0.125, 0.010), "main", "body", group="face")
    for x, y in ((-0.055, 0.275), (0.055, 0.275), (0.0, 0.215)):
        blob(s, x, y, 0.040, (0.022, 0.022, 0.006), "outline", f"hole{x}")
    return {"main": "#eceef4", "dark": "#a0a6b8"}


def cable(s: Scene, r: random.Random) -> Colours:
    for i in range(3):
        for a in np.linspace(0, 2 * np.pi, 46, endpoint=False):
            blob(
                s,
                0.225 * np.sin(a),
                0.032 + 0.044 * i,
                0.185 * np.cos(a),
                (0.030, 0.026, 0.030),
                "main",
                f"coil{i}",
            )
    chain(
        s,
        [
            vec(0.10 + 0.24 * t, 0.10 - 0.05 * t, 0.175 + 0.05 * np.sin(3 * t))
            for t in np.linspace(0, 1, 9)
        ],
        0.028,
        0.028,
        "main",
        "end",
    )
    box(s, 0.385, 0.052, 0.178, (0.056, 0.046, 0.046), "plug", "plug")
    for z in (0.156, 0.200):
        rod(s, (0.44, 0.055, z), (0.50, 0.055, z), 0.011, "metal", f"pin{z}")
    for x in (-0.12, 0.10):
        box(s, x, 0.080, 0.160, (0.018, 0.075, 0.045), "gold", f"tie{x}", rot_y(-30 * x / 0.12))
    return {"main": "#4a4a5e", "plug": "#7d8398"}


def matches(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.075, 0, (0.250, 0.062, 0.150), "main", "case")
    box(s, 0, 0.139, 0, (0.205, 0.003, 0.110), "band", "label")
    blob(s, 0, 0.145, 0, (0.050, 0.006, 0.070), "flame", "mark")
    box(s, 0, 0.075, 0.152, (0.250, 0.040, 0.004), "outline", "strip")
    box(s, 0.300, 0.068, 0, (0.080, 0.046, 0.132), "eye_white", "tray")
    for i, z in enumerate((-0.08, -0.03, 0.03, 0.08)):
        rod(s, (0.24, 0.118, z), (0.355, 0.118, z), 0.012, "stick", f"match{i}")
        blob(s, 0.365, 0.120, z, (0.022, 0.018, 0.018), "tip", f"tip{i}")
    s.tube(vec(-0.14, 0.17, 0.10), vec(0.10, 0.44, 0.08), 0.013, 0.013, "stick", "body", "lit")
    blob(s, 0.115, 0.500, 0.08, (0.044, 0.078, 0.044), "flame", "fire")
    blob(s, 0.115, 0.482, 0.100, (0.022, 0.042, 0.030), "flame_core", "fire")
    return {"main": "#c8323a", "band": "#f2d060", "stick": "#e8c890", "tip": "#a82a2a"}


def lighter(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.175, 0, (0.125, 0.175, 0.058), "main", "case")
    box(s, 0, 0.352, 0, (0.130, 0.010, 0.062), "metal", "seam")
    box(s, 0.02, 0.400, 0, (0.070, 0.045, 0.040), "gunmetal", "vent")
    for x in (-0.015, 0.015, 0.045):
        blob(s, x, 0.402, 0.042, (0.008, 0.012, 0.004), "outline", f"hole{x}")
    s.tube(vec(-0.080, 0.390, -0.024), vec(-0.080, 0.390, 0.024), 0.030, 0.030, "metal", "body", "wheel")
    box(s, 0.215, 0.420, 0, (0.090, 0.062, 0.058), "main", "lid", rot_z(-62))
    blob(s, 0.02, 0.535, 0, (0.044, 0.096, 0.040), "flame", "fire")
    blob(s, 0.02, 0.508, 0.020, (0.022, 0.050, 0.028), "flame_core", "fire")
    blob(s, 0, 0.185, 0.060, (0.050, 0.060, 0.008), "gold", "mark")
    return {"main": "#a8b4c8"}


# --- gym and games outdoors -------------------------------------------------------------------------
def dumbbell(s: Scene, r: random.Random) -> Colours:
    rod(s, (-0.36, 0.19, 0), (0.36, 0.19, 0), 0.030, "metal", "bar")
    for sign in (-1, 1):
        for x, w in ((0.17, 0.190), (0.235, 0.165), (0.295, 0.130)):
            for t in (-0.018, 0.0, 0.018):
                s.ellipsoid(
                    vec(sign * x + t, 0.19, 0),
                    (0.020, w, w),
                    "main",
                    "body",
                    group=f"disc{sign}{x}",
                    shade=(0.5, 1, 1),
                )
        s.ellipsoid(
            vec(sign * 0.375, 0.19, 0), (0.022, 0.046, 0.046), "gunmetal", "body", group=f"nut{sign}"
        )
    return {"main": "#4c4c62", "metal": "#c0cad8"}


def treadmill(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-5)
    s.box(vec(0, 0.075, -0.02), (0.200, 0.036, 0.400), "main", "body", f, "deck")
    s.box(vec(0, 0.112, -0.03), (0.145, 0.008, 0.360), "belt", "body", f, "belt")
    for z in np.linspace(-0.33, 0.24, 8):
        s.box(vec(0, 0.122 + 0.087 * z, z), (0.145, 0.004, 0.006), "line", "body", f, f"line{z:.2f}")
    s.ellipsoid(vec(0, 0.110, 0.330), (0.200, 0.066, 0.110), "main", "body", group="motor")
    for sign in (-1, 1):
        rod(s, (sign * 0.185, 0.12, 0.32), (sign * 0.185, 0.58, 0.24), 0.024, "gunmetal", f"post{sign}")
        rod(s, (sign * 0.185, 0.50, 0.25), (sign * 0.185, 0.47, 0.02), 0.022, "gunmetal", f"arm{sign}")
    s.box(vec(0, 0.610, 0.235), (0.205, 0.070, 0.026), "gunmetal", "body", rot_x(28), "console")
    s.box(vec(0, 0.618, 0.206), (0.120, 0.046, 0.006), "screen", "body", rot_x(28), "screen")
    return {"main": "#d8433a", "belt": "#34323f", "line": "#5c5a70", "screen": "#5ae0f0"}


def punching_bag(s: Scene, r: random.Random) -> Colours:
    for a, _ in spin(4, 1, 45):
        d = rot_y(a) @ vec(0, 0, 0.10)
        s.tube(vec(0, 0.90, 0), vec(d[0], 0.74, d[2]), 0.010, 0.010, "metal", "body", f"chain{a}")
    loop(s, vec(0, 0.925, 0), 0.030, 0.011, "metal", "ring")
    lathe(s, [(0.04, 0.110), (0.08, 0.145), (0.70, 0.145), (0.74, 0.115)], "main", "bag")
    for y in (0.17, 0.60):
        for dy in (-0.022, 0.0, 0.022):
            s.ellipsoid(vec(0, y + dy, 0), (0.150, 0.018, 0.150), "band", "body", group=f"tape{y}")
    for y in np.linspace(0.24, 0.53, 6):
        blob(s, 0.02, y, 0.146, (0.022, 0.006, 0.008), "eye_white", f"stitch{y:.2f}")
    return {"main": "#c8323a", "band": "#34323f"}


def volleyball_net(s: Scene, r: random.Random) -> Colours:
    for x in (-0.44, 0.44):
        rod(s, (x, 0, 0), (x, 0.62, 0), 0.022, "main", f"post{x}")
        s.ellipsoid(vec(x, 0.02, 0), (0.060, 0.022, 0.060), "gunmetal", "body", group=f"foot{x}")
    for y in (0.60, 0.29):
        box(s, 0, y, 0, (0.43, 0.018, 0.009), "eye_white", f"tape{y}")
    for x in np.linspace(-0.38, 0.38, 11):
        rod(s, (x, 0.29, 0), (x, 0.59, 0), 0.006, "net", "net")
    for y in np.linspace(0.35, 0.54, 4):
        rod(s, (-0.42, y, 0), (0.42, y, 0), 0.006, "net", "net")
    blob(s, 0.24, 0.10, 0.16, (0.100,) * 3, "ball", "ball")
    for a in (-30, 30, 90):
        for t in np.linspace(-1.2, 1.2, 12):
            d = rot_z(a) @ vec(0.101 * np.sin(t), 0.026, 0.101 * np.cos(t))
            s.ellipsoid(vec(0.24, 0.10, 0.16) + d * 0.99, (0.007,) * 3, "sky", "body", group="seam")
    return {"main": "#3f7fd0", "net": "#d0d6e4", "ball": "#ffd84a", "sky": "#2f6ac0"}


def shuttlecock(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-24)
    c = vec(0.10, 0.12, 0)
    s.ellipsoid(c, (0.095, 0.095, 0.095), "main", "body", f, "cork")
    s.ellipsoid(c + f @ vec(0, 0.060, 0), (0.099, 0.026, 0.099), "band", "body", f, "band")
    for a, _ in spin(12, 1):
        d = rot_y(a) @ vec(0, 0, 1)
        lo, hi = c + f @ (d * 0.080 + vec(0, 0.07, 0)), c + f @ (d * 0.215 + vec(0, 0.42, 0))
        s.tube(
            lo,
            hi,
            0.020,
            0.052,
            "eye_white" if int(a / 30) % 2 else "feather",
            "body",
            f"feather{a:.0f}",
            flat=0.5,
        )
    return {"main": "#f4e8d0", "band": "#d8323a", "feather": "#dde4f0"}


def dart(s: Scene, r: random.Random) -> Colours:
    f = rot_z(58)
    c = vec(0, 0.28, 0)

    def along(y0: float, y1: float, a: float, b: float, mat: str, group: str) -> None:
        s.tube(c + f @ vec(0, y0, 0), c + f @ vec(0, y1, 0), a, b, mat, "body", group)

    along(0.22, 0.42, 0.014, 0.002, "metal", "point")
    along(0.00, 0.22, 0.034, 0.024, "gold", "barrel")
    for y in (0.04, 0.09, 0.14):
        along(y, y + 0.015, 0.036, 0.036, "gunmetal", f"grip{y}")
    along(-0.20, 0.0, 0.014, 0.018, "outline", "shaft")
    for a in (0, 90):
        for t in np.linspace(0, 1, 10):
            w = 0.100 * min(1.0, 0.25 + t * 1.6)
            s.box(
                c + f @ vec(0, -0.12 - 0.22 * t, 0),
                (w, 0.014, 0.008),
                "main" if a == 0 else "band",
                "body",
                f @ rot_y(a + 20),
                f"flight{a}",
            )
    return {"main": "#d8323a", "band": "#f0ead8"}


def fishing_lure(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.34, 0), (0.230, 0.090, 0.070), "main", "body", group="body")
    s.ellipsoid(vec(-0.10, 0.310, 0.012), (0.120, 0.060, 0.066), "band", "body", group="belly")
    for t in np.linspace(0, 1, 8):
        blob(s, 0.22 + 0.10 * t, 0.34, 0, (0.016, 0.030 + 0.050 * t, 0.014), "band", "tail")
    blob(s, -0.140, 0.365, 0.062, (0.028, 0.028, 0.014), "eye_white", "eye")
    blob(s, -0.142, 0.365, 0.075, (0.014, 0.014, 0.008), "outline", "pupil")
    for x in (0.0, 0.055, 0.110):
        blob(s, x, 0.370, 0.066, (0.010, 0.040, 0.010), "outline", f"stripe{x}")
    for x in (-0.08, 0.17):
        chain(
            s,
            [
                vec(x + 0.062 * np.sin(t), 0.150 - 0.055 * np.cos(t) * -1, 0)
                for t in np.linspace(1.5, 4.9, 12)
            ],
            0.011,
            0.009,
            "metal",
            f"hook{x}",
        )
        rod(s, (x + 0.062, 0.155, 0), (x + 0.010, 0.270, 0), 0.010, "metal", f"hook{x}")
    loop(s, vec(-0.255, 0.35, 0), 0.026, 0.008, "metal", "eyelet")
    return {"main": "#f0702e", "band": "#ffe08a"}


# --- pets and the farm ------------------------------------------------------------------------------
def pet_collar(s: Scene, r: random.Random) -> Colours:
    for a in np.linspace(0, 2 * np.pi, 60, endpoint=False):
        for y in (0.21, 0.24, 0.27):
            blob(s, 0.250 * np.sin(a), y, 0.190 * np.cos(a), (0.022, 0.020, 0.022), "main", "band")
    for a in np.radians(np.arange(-100, 101, 25)):
        if abs(a) > 0.1:
            blob(
                s,
                0.268 * np.sin(a),
                0.24,
                0.208 * np.cos(a),
                (0.020, 0.020, 0.020),
                "metal",
                f"stud{a:.2f}",
            )
    loop(s, vec(0, 0.185, 0.215), 0.026, 0.010, "metal", "ring")
    for sign in (-1, 1):
        blob(s, sign * 0.055, 0.105, 0.225, (0.032, 0.032, 0.014), "gold", "tag")
        blob(s, sign * 0.055, 0.075, 0.225, (0.032, 0.032, 0.014), "gold", "tag")
    box(s, 0, 0.090, 0.225, (0.056, 0.026, 0.014), "gold", "tag")
    return {"main": "#d8323a"}


def pet_bowl(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.300), (0.14, 0.235)], "main", "bowl")
    s.ellipsoid(vec(0, 0.145, 0), (0.240, 0.018, 0.240), "main", "body", group="lip")
    s.ellipsoid(vec(0, 0.150, 0), (0.200, 0.030, 0.200), "food", "body", group="fill")
    for i in range(30):
        a, out = r.uniform(0, 6.28), 0.18 * r.random() ** 0.5
        blob(
            s,
            out * np.sin(a),
            0.180 + 0.03 * (1 - out / 0.18),
            out * np.cos(a),
            (0.028, 0.018, 0.028),
            ("food", "light")[i % 2],
            f"bit{i}",
        )
    s.tube(
        vec(-0.050, 0.075, 0.272), vec(0.050, 0.075, 0.272), 0.018, 0.018, "eye_white", "body", "bone"
    )
    for x in (-0.062, 0.062):
        for y in (0.060, 0.090):
            blob(s, x, y, 0.276, (0.022, 0.020, 0.014), "eye_white", "bone")
    return {"main": "#3f86d8", "food": "#8a5230", "light": "#b8783f"}


def feed_sack(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.110, 0), (0.230, 0.110, 0.150), "main", "body", group="sack")
    box(s, 0, 0.290, 0, (0.200, 0.200, 0.115), "main", "sack")
    for x in (-0.20, 0.20):
        s.tube(vec(x, 0.09, 0), vec(x, 0.50, 0), 0.075, 0.060, "main", "body", "sack", flat=1.6)
    box(s, 0, 0.530, 0, (0.235, 0.034, 0.060), "main", "neck")
    for x in np.linspace(-0.20, 0.20, 8):
        blob(s, x, 0.520, 0.062, (0.012, 0.018, 0.006), "band", f"stitch{x:.2f}")
    box(s, 0, 0.280, 0.118, (0.150, 0.115, 0.008), "band", "label")
    blob(s, 0, 0.260, 0.130, (0.050, 0.040, 0.008), "main", "paw")
    for x, y in ((-0.056, 0.310), (-0.020, 0.336), (0.020, 0.336), (0.056, 0.310)):
        blob(s, x, y, 0.130, (0.017, 0.020, 0.008), "main", f"toe{x}")
    return {"main": "#d8b070", "band": "#b8432f"}


# --- music, machines of the past and games ----------------------------------------------------------
def jukebox(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.270, 0, (0.230, 0.270, 0.140), "main", "case")
    for t in np.linspace(0, np.pi, 24):
        s.box(
            vec(0.105 * np.cos(t), 0.54 + 0.105 * np.sin(t), 0),
            (0.125, 0.125, 0.140),
            "main",
            "body",
            group="case",
        )
    for k, mat in ((0.215, "gold"), (0.180, "pink"), (0.148, "sky")):
        for t in np.linspace(0, np.pi, 34):
            blob(s, k * np.cos(t), 0.54 + k * np.sin(t), 0.146, (0.018, 0.018, 0.016), mat, f"arch{mat}")
        for sign in (-1, 1):
            box(s, sign * k, 0.310, 0.146, (0.016, 0.230, 0.014), mat, f"arch{mat}")
    box(s, 0, 0.560, 0.142, (0.125, 0.075, 0.006), "glass", "window")
    s.ellipsoid(vec(0, 0.545, 0.150), (0.082, 0.060, 0.008), "outline", "body", group="disc")
    blob(s, 0, 0.545, 0.158, (0.024, 0.018, 0.006), "red", "label")
    for x in np.linspace(-0.105, 0.105, 6):
        for y, mat in ((0.445, "eye_white"), (0.405, "gold")):
            box(s, x, y, 0.150, (0.014, 0.012, 0.008), mat, f"key{x:.2f}{y}")
    box(s, 0, 0.215, 0.142, (0.125, 0.140, 0.008), "gunmetal", "grille")
    for x in np.linspace(-0.09, 0.09, 5):
        box(s, x, 0.215, 0.152, (0.009, 0.130, 0.006), "gold", f"bar{x:.2f}")
    box(s, 0, 0.025, 0, (0.250, 0.026, 0.155), "outline", "foot")
    return {"main": "#a83a2a", "pink": "#ff6ab0", "sky": "#5ae0ff", "glass": "#fff0b0", "red": "#e0343a"}


def roulette(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.30), (0.05, 0.40), (0.13, 0.42)], "main", "bowl")
    s.ellipsoid(vec(0, 0.140, 0), (0.425, 0.020, 0.425), "main", "body", group="rim")
    s.ellipsoid(vec(0, 0.148, 0), (0.365, 0.018, 0.365), "dark", "body", group="track")
    for i in range(18):
        for k in (0.215, 0.250, 0.285):
            for da in (-5, 0, 5):
                d = rot_y(20 * i + da) @ vec(0, 0, k)
                blob(
                    s,
                    d[0],
                    0.162,
                    d[2],
                    (0.026, 0.010, 0.022),
                    "green" if i == 0 else ("red", "outline")[i % 2],
                    f"pocket{i}",
                )
    s.ellipsoid(vec(0, 0.165, 0), (0.185, 0.020, 0.185), "main", "body", group="cone")
    lathe(s, [(0.17, 0.060), (0.22, 0.026), (0.29, 0.020)], "gold", "spindle")
    blob(s, 0, 0.310, 0, (0.032,) * 3, "gold", "knob")
    for a in (45, 135):
        d = rot_y(a) @ vec(0, 0, 0.115)
        s.tube(vec(0, 0.235, 0) - d, vec(0, 0.235, 0) + d, 0.012, 0.012, "gold", "body", f"arm{a}")
    blob(s, 0.21, 0.185, 0.245, (0.024,) * 3, "eye_white", "ball")
    return {"main": "#8a4a28", "dark": "#5a2f1c", "red": "#d8283a", "green": "#2f9a4a"}


def snow_globe(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.235), (0.05, 0.240), (0.13, 0.190)], "main", "base")
    box(s, 0, 0.065, 0.228, (0.080, 0.026, 0.012), "gold", "plaque")
    c = vec(0, 0.345, 0)
    s.ellipsoid(c, (0.240,) * 3, "glass", "body", group="globe")
    for t in np.linspace(-1, 1, 15):  # what is inside, drawn on the front of the glass
        blob(
            s,
            0.165 * t,
            0.225 + 0.024 * np.cos(t * 1.5),
            0.200 - 0.055 * t * t,
            (0.030, 0.040, 0.012),
            "eye_white",
            "snow",
        )
    box(s, 0.055, 0.300, 0.232, (0.052, 0.046, 0.010), "red", "house")
    for t in np.linspace(0, 1, 6):
        box(
            s,
            0.055,
            0.352 + 0.048 * t,
            0.232,
            (0.072 * (1 - t) + 0.005, 0.006, 0.012),
            "eye_white",
            "roof",
        )
    box(s, 0.055, 0.285, 0.244, (0.014, 0.024, 0.004), "gold", "door")
    for y, w in ((0.285, 0.052), (0.330, 0.040), (0.372, 0.026)):
        blob(s, -0.078, y, 0.228, (w, 0.030, 0.012), "pine", f"tree{y}")
    for x, y in (
        (-0.13, 0.42),
        (-0.03, 0.47),
        (0.10, 0.46),
        (0.15, 0.39),
        (-0.01, 0.40),
        (0.04, 0.53),
        (-0.10, 0.50),
    ):
        z = float(np.sqrt(max(0.246**2 - x * x - (y - 0.345) ** 2, 0)))
        blob(s, x, y, z, (0.012,) * 3, "eye_white", f"flake{x}")
    return {"main": "#8a4a28", "glass": "#6cb4e8", "red": "#d8403a", "pine": "#2f8a4a"}


def music_box(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.110, 0, (0.230, 0.110, 0.170), "main", "case")
    box(s, 0, 0.222, 0, (0.205, 0.004, 0.145), "lining", "lining")
    box(s, 0, 0.360, -0.190, (0.230, 0.150, 0.022), "main", "lid", rot_x(-12))
    box(s, 0, 0.360, -0.162, (0.190, 0.115, 0.006), "sky", "mirror", rot_x(-12))
    s.ellipsoid(vec(0, 0.232, 0.02), (0.085, 0.012, 0.085), "gold", "body", group="stage")
    lathe(
        s,
        [(0, 0.012), (0.11, 0.012), (0.115, 0.085), (0.150, 0.030), (0.21, 0.026)],
        "pink",
        "dancer",
        vec(0, 0.24, 0.02),
    )
    blob(s, 0, 0.485, 0.02, (0.032, 0.036, 0.032), "skin", "head")
    blob(s, 0, 0.525, 0.012, (0.022, 0.020, 0.022), "hair", "bun")
    for sign in (-1, 1):
        chain(
            s,
            [
                vec(sign * 0.075 * np.sin(t), 0.44 + 0.075 * (1 - np.cos(t)), 0.02)
                for t in np.linspace(0.2, 2.5, 8)
            ],
            0.012,
            0.010,
            "skin",
            f"arm{sign}",
        )
    rod(s, (0.23, 0.11, 0), (0.30, 0.11, 0), 0.012, "gold", "crank")
    rod(s, (0.30, 0.11, 0), (0.30, 0.17, 0.03), 0.012, "gold", "crank")
    blob(s, 0.30, 0.185, 0.035, (0.022,) * 3, "gold", "knob")
    box(s, 0, 0.110, 0.172, (0.130, 0.052, 0.006), "gold", "trim")
    return {"main": "#8a3a5a", "lining": "#f0a0b8", "pink": "#ff9ac8", "sky": "#b8e4f8"}


def typewriter(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.055, 0.03, (0.270, 0.055, 0.235), "main", "base")
    box(s, 0, 0.155, -0.095, (0.250, 0.075, 0.110), "main", "case")
    for row, z in enumerate((0.215, 0.155, 0.095)):
        for x in np.linspace(-0.20, 0.20, 9):
            blob(
                s,
                x + 0.010 * row,
                0.128 + 0.026 * row,
                z,
                (0.018, 0.012, 0.018),
                "eye_white",
                f"key{row}{x:.2f}",
            )
    s.tube(vec(-0.30, 0.265, -0.13), vec(0.30, 0.265, -0.13), 0.044, 0.044, "outline", "body", "roller")
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.30, 0.265, -0.13),
            vec(sign * 0.345, 0.265, -0.13),
            0.034,
            0.034,
            "metal",
            "body",
            f"knob{sign}",
        )
    box(s, 0, 0.400, -0.165, (0.160, 0.140, 0.006), "eye_white", "paper", rot_x(-10))
    for y in (0.36, 0.40, 0.44, 0.48):
        box(
            s,
            -0.02,
            y,
            -0.150 - 0.17 * (y - 0.40),
            (0.110, 0.007, 0.004),
            "gunmetal",
            f"line{y}",
            rot_x(-10),
        )
    rod(s, (-0.29, 0.29, -0.11), (-0.36, 0.38, -0.06), 0.012, "metal", "lever")
    return {"main": "#3f7a78"}


def movie_camera(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.46, -0.03, (0.095, 0.110, 0.170), "main", "case")
    s.tube(vec(0, 0.46, 0.14), vec(0, 0.46, 0.27), 0.060, 0.078, "gunmetal", "body", "lens")
    s.ellipsoid(vec(0, 0.46, 0.276), (0.062, 0.062, 0.012), "glass", "body", group="glass")
    for z in (-0.13, 0.09):
        for k, mat in ((0.110, "gunmetal"), (0.060, "metal")):
            s.ellipsoid(
                vec(0, 0.665, z), (0.040 if k > 0.1 else 0.050, k, k), mat, "body", group=f"reel{z}{k}"
            )
        for a in range(0, 360, 72):
            d = rot_x(a) @ vec(0, 0.083, 0)
            blob(s, 0.040, 0.665 + d[1], z + d[2], (0.008, 0.016, 0.016), "outline", f"hole{z}{a}")
    box(s, 0.100, 0.50, -0.14, (0.020, 0.030, 0.050), "outline", "finder")
    blob(s, 0.098, 0.42, 0.06, (0.010, 0.018, 0.018), "red", "light")
    for turn, _ in spin(3, 1, 0):
        d = rot_y(turn) @ vec(0, 0, 0.22)
        s.tube(
            vec(0, 0.35, -0.03),
            vec(d[0], 0.0, d[2] - 0.03),
            0.020,
            0.016,
            "gunmetal",
            "body",
            f"leg{turn:.0f}",
        )
    return {"main": "#4c4c62", "glass": "#6fc0f0", "red": "#ff4a3a"}


def projector(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.140, 0, (0.250, 0.095, 0.180), "main", "case")
    box(s, 0, 0.238, -0.03, (0.150, 0.006, 0.090), "dark", "panel")
    for x in (-0.08, 0.0, 0.08):
        blob(s, x, 0.246, -0.03, (0.020, 0.008, 0.020), "eye_white", f"button{x}")
    s.tube(vec(0.10, 0.145, 0.17), vec(0.10, 0.145, 0.245), 0.076, 0.070, "dark", "body", "lens")
    s.ellipsoid(vec(0.10, 0.145, 0.250), (0.054, 0.054, 0.012), "glow", "body", group="glass")
    for x in (-0.17, -0.12, -0.07):
        box(s, x, 0.140, 0.182, (0.013, 0.055, 0.004), "dark", f"vent{x}")
    for x in (-0.18, 0.18):
        blob(s, x, 0.022, 0.11, (0.026, 0.026, 0.026), "dark", f"foot{x}")
    return {"main": "#dfe3ec", "dark": "#565c74", "glow": "#bdf4ff"}


def yoyo(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.22, 0)
    f = rot_y(-34)
    for z in (-0.060, 0.060):
        s.ellipsoid(c + f @ vec(0, 0, z), (0.210, 0.210, 0.052), "main", "body", f, f"half{z}")
    s.ellipsoid(c, (0.10, 0.10, 0.03), "eye_white", "body", f, "axle")
    s.ellipsoid(c + f @ vec(0, 0, 0.105), (0.125, 0.125, 0.012), "gold", "body", f, "ring")
    s.ellipsoid(c + f @ vec(0, 0, 0.114), (0.085, 0.085, 0.012), "main", "body", f, "face")
    chain(
        s,
        [vec(0.05 + 0.10 * np.sin(4 * t), 0.40 + 0.42 * t, 0) for t in np.linspace(0, 1, 14)],
        0.011,
        0.011,
        "eye_white",
        "string",
    )
    loop(s, vec(-0.055, 0.855, 0), 0.040, 0.011, "eye_white", "loop")
    return {"main": "#d8323a"}


def domino(s: Scene, r: random.Random) -> Colours:
    for i, (x, z, a, top, low) in enumerate(((-0.15, 0.02, 14, 3, 5), (0.16, 0.05, -12, 6, 2))):
        f = rot_z(a)
        c = vec(x, 0.28, z)
        s.box(c, (0.125, 0.245, 0.036), "main", "body", f, f"tile{i}")
        s.box(c + f @ vec(0, 0, 0.038), (0.105, 0.007, 0.004), "outline", "body", f, f"line{i}")
        for y, count in ((0.122, top), (-0.122, low)):
            spots = {
                2: [(-1, -1), (1, 1)],
                3: [(-1, -1), (0, 0), (1, 1)],
                5: [(-1, -1), (1, 1), (-1, 1), (1, -1), (0, 0)],
                6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)],
            }[count]
            for px, py in spots:
                s.ellipsoid(
                    c + f @ vec(0.060 * px, y + 0.066 * py, 0.038),
                    (0.020, 0.020, 0.008),
                    "outline",
                    "body",
                    f,
                    f"pip{i}{y}{px}{py}",
                )
    return {"main": "#f4f0e4"}


def toy_robot(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        box(s, sign * 0.075, 0.085, 0.01, (0.052, 0.085, 0.062), "dark", f"leg{sign}")
        box(s, sign * 0.080, 0.026, 0.03, (0.064, 0.026, 0.090), "band", f"foot{sign}")
        s.tube(
            vec(sign * 0.185, 0.37, 0),
            vec(sign * 0.225, 0.22, 0.05),
            0.034,
            0.030,
            "dark",
            "body",
            f"arm{sign}",
        )
        loop(s, vec(sign * 0.230, 0.175, 0.06), 0.032, 0.014, "band", f"claw{sign}", rot_y(90))
        blob(s, sign * 0.052, 0.560, 0.098, (0.030, 0.030, 0.014), "glow", f"eye{sign}")
        blob(s, sign * 0.140, 0.545, 0, (0.022, 0.042, 0.042), "band", f"ear{sign}")
    box(s, 0, 0.300, 0, (0.155, 0.135, 0.095), "main", "chest")
    box(s, 0, 0.545, 0, (0.125, 0.095, 0.090), "main", "head")
    rod(s, (0, 0.42, 0), (0, 0.47, 0), 0.050, "dark", "neck")
    box(s, 0, 0.490, 0.094, (0.060, 0.014, 0.006), "outline", "mouth")
    box(s, 0, 0.315, 0.098, (0.095, 0.062, 0.008), "eye_white", "panel")
    for x, mat in ((-0.052, "red"), (0.0, "band"), (0.052, "glow")):
        blob(s, x, 0.318, 0.110, (0.020, 0.020, 0.010), mat, f"button{x}")
    rod(s, (0, 0.63, 0), (0, 0.71, 0), 0.010, "dark", "antenna")
    blob(s, 0, 0.725, 0, (0.026,) * 3, "red", "bulb")
    for y in (0.27, 0.33):  # the key that winds it up
        blob(s, 0.0, y, -0.130, (0.012, 0.030, 0.030), "band", "key")
    return {"main": "#5ab0d8", "dark": "#4a5a78", "band": "#f2c43a", "glow": "#fff28a", "red": "#e8403a"}


# --- parties ----------------------------------------------------------------------------------------
def wreath(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.36, 0)
    for i in range(72):
        a = 2 * np.pi * i / 72
        k = 0.245 + r.uniform(-0.052, 0.052)
        s.ellipsoid(
            c + vec(k * np.sin(a), k * np.cos(a), r.uniform(-0.01, 0.03)),
            (0.062, 0.024, 0.024),
            "main" if i % 3 else "light",
            "body",
            rot_z(r.uniform(0, 180)),
            f"leaf{i}",
        )
    for i, a in enumerate(np.radians((40, 80, 125, 235, 280, 320))):
        blob(
            s,
            0.245 * np.sin(a),
            0.36 + 0.245 * np.cos(a),
            0.062,
            (0.034,) * 3,
            ("red", "gold")[i % 2],
            f"ball{i}",
        )
    for sign in (-1, 1):
        blob(s, sign * 0.085, 0.120, 0.070, (0.085, 0.050, 0.024), "red", f"bow{sign}", rot_z(18 * sign))
        s.tube(
            vec(sign * 0.02, 0.10, 0.07),
            vec(sign * 0.090, 0.0, 0.07),
            0.026,
            0.030,
            "red",
            "body",
            f"tail{sign}",
            flat=0.5,
        )
    blob(s, 0, 0.115, 0.090, (0.034, 0.034, 0.022), "gold", "knot")
    return {"main": "#2f8a44", "light": "#5cb850", "red": "#d8283a"}


def ghost_sheet(s: Scene, r: random.Random) -> Colours:
    lathe(
        s, [(0.06, 0.215), (0.25, 0.185), (0.42, 0.165), (0.52, 0.125), (0.58, 0.050)], "main", "sheet"
    )
    for a, spot in spin(11, 0.205):
        blob(
            s,
            spot[0],
            0.062 + 0.022 * (int(a / 32) % 2),
            spot[2],
            (0.056, 0.062, 0.050),
            "main",
            f"hem{a:.0f}",
        )
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.140, 0.34, 0.03),
            vec(sign * 0.285, 0.41, 0.09),
            0.066,
            0.040,
            "main",
            "body",
            f"arm{sign}",
        )
        blob(s, sign * 0.056, 0.430, 0.148, (0.030, 0.042, 0.016), "outline", f"eye{sign}")
    blob(s, 0, 0.345, 0.178, (0.032, 0.036, 0.014), "outline", "mouth")
    return {"main": "#eef0fa"}


def fireworks(s: Scene, r: random.Random) -> Colours:
    for i, (x, z, tall, mat) in enumerate(
        ((-0.17, 0.02, 0.30, "main"), (0.0, -0.05, 0.42, "band"), (0.17, 0.04, 0.34, "sky"))
    ):
        rod(s, (x, 0.0, z - 0.03), (x, tall, z - 0.03), 0.011, "wood", f"stick{i}")
        lathe(s, [(0, 0.056), (0.20, 0.056)], mat, f"tube{i}", vec(x, tall - 0.05, z))
        for y in (0.04, 0.12):
            s.ellipsoid(
                vec(x, tall - 0.05 + y, z),
                (0.060, 0.014, 0.060),
                "eye_white",
                "body",
                group=f"ring{i}{y}",
            )
        for t in np.linspace(0, 1, 7):
            w = 0.076 * (1 - t) + 0.004
            s.ellipsoid(
                vec(x, tall + 0.155 + 0.110 * t, z), (w, 0.014, w), "gold", "body", group=f"tip{i}"
            )
        chain(
            s,
            [
                vec(x + 0.05 * t, tall - 0.06 - 0.05 * np.sin(3 * t), z + 0.05)
                for t in np.linspace(0, 1, 5)
            ],
            0.008,
            0.008,
            "outline",
            f"fuse{i}",
        )
    for d in (vec(0.045, 0, 0), vec(0, 0.045, 0), vec(0.03, 0.03, 0), vec(0.03, -0.03, 0)):
        s.tube(
            vec(0.222, 0.27, 0.09) - d,
            vec(0.222, 0.27, 0.09) + d,
            0.010,
            0.010,
            "flame_core",
            "body",
            "spark",
        )
    return {"main": "#d8323a", "band": "#8a4ad0", "sky": "#3f9ae0"}


def confetti(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-38)
    foot = vec(-0.22, 0.05, 0)
    for t in np.linspace(0, 1, 20):
        w = 0.016 + 0.100 * t
        s.ellipsoid(
            foot + f @ vec(0, 0.34 * t, 0),
            (w, 0.016, w),
            ("main", "gold")[int(t * 7) % 2],
            "body",
            f,
            f"stripe{int(t * 7)}",
        )
    mouth = foot + f @ vec(0, 0.35, 0)
    s.ellipsoid(mouth, (0.100, 0.012, 0.100), "outline", "body", f, "mouth")
    for i in range(34):
        d = f @ rot_z(r.uniform(-34, 34)) @ vec(0, r.uniform(0.10, 0.42), 0)
        s.box(
            mouth + d + vec(0, 0, r.uniform(-0.05, 0.08)),
            (0.020, 0.012, 0.004),
            ("main", "gold", "sky", "green", "pink")[i % 5],
            "body",
            rot_z(r.uniform(0, 180)),
            f"bit{i}",
        )
    for a, mat in ((-16, "sky"), (14, "pink")):
        chain(
            s,
            [
                mouth + f @ rot_z(a) @ vec(0.026 * np.sin(16 * t), 0.40 * t, 0.03)
                for t in np.linspace(0, 1, 18)
            ],
            0.012,
            0.012,
            mat,
            f"ribbon{a}",
        )
    return {"main": "#d8323a", "sky": "#3fb0f0", "green": "#5ad05a", "pink": "#ff7ab8"}


# --- discs, tapes and paper -------------------------------------------------------------------------
def floppy(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.27, 0, (0.250, 0.250, 0.018), "main", "case")
    box(s, 0.02, 0.440, 0.018, (0.140, 0.078, 0.008), "metal", "shutter")
    box(s, 0.075, 0.440, 0.027, (0.034, 0.055, 0.004), "outline", "gap")
    box(s, 0, 0.150, 0.018, (0.185, 0.125, 0.008), "eye_white", "label")
    for y in (0.21, 0.16, 0.11):
        box(s, 0, y, 0.027, (0.150, 0.008, 0.003), "band", f"line{y}")
    return {"main": "#3a4a8f", "band": "#d8483a"}


def cassette(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.22, 0, (0.310, 0.200, 0.030), "main", "case")
    box(s, 0, 0.260, 0.030, (0.265, 0.125, 0.006), "label", "label")
    box(s, 0, 0.352, 0.037, (0.230, 0.012, 0.003), "gunmetal", "title")
    box(s, 0, 0.180, 0.037, (0.265, 0.022, 0.003), "band", "stripe")
    box(s, 0, 0.262, 0.037, (0.165, 0.054, 0.006), "outline", "window")
    for x in (-0.100, 0.100):
        blob(s, x, 0.262, 0.046, (0.044, 0.044, 0.008), "eye_white", f"reel{x}")
        blob(s, x, 0.262, 0.054, (0.020, 0.020, 0.006), "outline", f"hub{x}")
    for t in np.linspace(-1, 1, 9):
        box(s, 0.165 * t, 0.060, 0.034, (0.022, 0.036, 0.008), "dark", "foot")
    return {"main": "#4c4c62", "label": "#f2e2b0", "band": "#f0702e", "dark": "#34323f"}


def disc(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.28, 0)
    s.ellipsoid(c, (0.270, 0.270, 0.014), "main", "body", group="disc")
    for a, mat in ((30, "pink"), (48, "gold"), (66, "sky"), (210, "pink"), (228, "gold"), (246, "sky")):
        for k in np.linspace(0.10, 0.245, 8):
            d = rot_z(a) @ vec(0, k, 0.012)
            s.ellipsoid(c + d, (0.16 * k + 0.004, 0.014, 0.005), mat, "body", rot_z(a), f"shine{a}")
    s.ellipsoid(c + vec(0, 0, 0.012), (0.078, 0.078, 0.008), "eye_white", "body", group="ring")
    s.ellipsoid(c + vec(0, 0, 0.020), (0.036, 0.036, 0.006), "outline", "body", group="hole")
    return {"main": "#c8d0e0", "pink": "#f4a8d8", "gold": "#f8e8a0", "sky": "#a0e4f8"}


def remote_control(s: Scene, r: random.Random) -> Colours:
    f = rot_x(-24)
    c = vec(0, 0.32, 0)
    s.box(c, (0.105, 0.310, 0.034), "main", "body", f, "case")
    s.ellipsoid(c + f @ vec(0, 0.255, 0.036), (0.026, 0.026, 0.012), "red", "body", f, "power")
    for row in range(4):
        for x in (-0.056, 0.0, 0.056):
            s.ellipsoid(
                c + f @ vec(x, 0.175 - 0.058 * row, 0.036),
                (0.019, 0.019, 0.010),
                "eye_white",
                "body",
                f,
                f"key{row}{x}",
            )
    s.ellipsoid(c + f @ vec(0, -0.135, 0.036), (0.072, 0.072, 0.010), "gunmetal", "body", f, "pad")
    s.ellipsoid(c + f @ vec(0, -0.135, 0.046), (0.028, 0.028, 0.010), "eye_white", "body", f, "ok")
    for x, mat in ((-0.054, "red"), (0.0, "green"), (0.054, "sky")):
        s.ellipsoid(c + f @ vec(x, -0.255, 0.036), (0.018, 0.014, 0.010), mat, "body", f, f"colour{x}")
    return {"main": "#3b3a4c", "red": "#ff4a42", "green": "#5ad860", "sky": "#4aa8ff"}


def usb_stick(s: Scene, r: random.Random) -> Colours:
    f = rot_z(-36)
    c = vec(0, 0.26, 0)
    s.box(c + f @ vec(0, -0.07, 0), (0.092, 0.180, 0.040), "main", "body", f, "case")
    s.box(c + f @ vec(0, 0.180, 0), (0.066, 0.076, 0.026), "metal", "body", f, "plug")
    for x in (-0.030, 0.030):
        s.box(c + f @ vec(x, 0.200, 0.027), (0.014, 0.016, 0.004), "outline", "body", f, f"hole{x}")
    s.box(c + f @ vec(0, -0.10, 0.041), (0.056, 0.085, 0.004), "eye_white", "body", f, "label")
    s.ellipsoid(c + f @ vec(0, 0.065, 0.041), (0.016, 0.016, 0.008), "glow", "body", f, "light")
    return {"main": "#3f86d8", "glow": "#7dff8a"}


def paper_plane(s: Scene, r: random.Random) -> Colours:
    nose = vec(0, 0.20, 0.40)
    for sign in (-1, 1):
        for t in np.linspace(0, 1, 16):
            edge = vec(sign * (0.035 + 0.245 * t), 0.235 + 0.050 * t, -0.34)
            s.tube(
                nose,
                edge,
                0.007,
                0.018,
                "main" if sign > 0 else "shade",
                "body",
                f"wing{sign}",
                flat=0.6,
            )
            if t < 0.5:
                keel = vec(sign * 0.030 * (1 - 2 * t), 0.235 - 0.20 * t, -0.34 + 0.12 * t)
                s.tube(nose, keel, 0.006, 0.014, "shade", "body", f"keel{sign}")
    return {"main": "#f6f8fc", "shade": "#bcc8de"}


def paper_boat(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 13):
        half = 0.20 + 0.22 * t
        for sign in (-1, 1):
            box(
                s,
                0,
                0.012 + 0.17 * t,
                sign * (0.030 + 0.060 * np.sin(np.pi * 0.5 * t)),
                (half, 0.010, 0.012),
                "main" if sign > 0 else "shade",
                f"side{sign}",
            )
    for t in np.linspace(0, 1, 16):
        box(
            s,
            0,
            0.13 + 0.30 * t,
            0,
            (0.170 * (1 - t) + 0.004, 0.012, 0.045 * (1 - t) + 0.006),
            "main",
            "sail",
        )
    s.tube(vec(0, 0.42, 0.012), vec(0, 0.20, 0.052), 0.006, 0.006, "shade", "body", "crease")
    return {"main": "#f6f8fc", "shade": "#bcc8de"}


def origami(s: Scene, r: random.Random) -> Colours:
    """A folded crane."""
    for sign in (-1, 1):
        for t in np.linspace(0, 1, 14):
            z = 0.13 - 0.26 * t
            s.tube(
                vec(sign * 0.02, 0.20, z),
                vec(sign * 0.36, 0.44 - 0.02 * t, -0.02 + 0.05 * (0.5 - t)),
                0.014,
                0.006,
                "main" if t < 0.5 else "shade",
                "body",
                f"wing{sign}{t < 0.5}",
                flat=0.6,
            )
    for t in np.linspace(0, 1, 9):
        box(s, 0, 0.09 + 0.12 * t, 0, (0.018 + 0.030 * t, 0.010, 0.15 * t + 0.01), "main", "body")
    s.tube(vec(0, 0.17, 0.12), vec(0, 0.44, 0.32), 0.032, 0.013, "main", "body", "neck")
    s.tube(vec(0, 0.44, 0.32), vec(0, 0.38, 0.42), 0.016, 0.004, "shade", "body", "beak")
    s.tube(vec(0, 0.17, -0.12), vec(0, 0.46, -0.36), 0.032, 0.005, "main", "body", "tail")
    return {"main": "#e8483f", "shade": "#a82a34"}


HOMEWARE: list[tuple[str, str, float, Builder]] = [
    ("desk_lamp", r"\babajur(?:es)?\b|luminarias?\b|desk lamp|table lamp|\blamp ?shade", 0, desk_lamp),
    ("bunk_bed", r"\bbeliches?\b|\bbunk ?beds?\b", 34, bunk_bed),
    ("crib", r"\bbercos?\b|\bcribs?\b|\bcradle", 38, crib),
    (
        "desk",
        r"escrivaninhas?|mesas? de (?:escritorio|estudos?)|carteiras? escolar(?:es)?|\bdesks?\b",
        24,
        desk,
    ),
    ("curtain", r"\bcortinas?\b(?! de (?:fumaca|fogo))|\bcurtains?\b", 0, curtain),
    ("pillow", r"travesseiros?|\balmofadas?\b|\bpillows?\b|\bcushions?\b", 24, pillow),
    ("blanket", r"\bcobertor(?:es)?\b|\bmantas?\b|\bedredom|\bblankets?\b", 28, blanket),
    ("blender", r"liquidificador(?:es)?|\bblenders?\b", 0, blender),
    ("toaster", r"\btorradeiras?\b|\btoasters?\b", 26, toaster),
    ("coffee_maker", r"\bcafeteiras?\b|maquinas? de cafe|coffee (?:maker|machine)", 28, coffee_maker),
    (
        "drinking_glass",
        r"\bcopos?\b(?! de (?:cafe|suco|leite))|glass of water|drinking glass",
        0,
        drinking_glass,
    ),
    ("jug", r"\bjarras?\b|\bjarros?\b|\bjugs?\b|\bpitchers?\b", 0, jug),
    ("mop", r"\besfreg(?:ao|oes)\b|\bmops?\b", 0, mop),
    ("squeegee", r"\brodos?\b|squeegee", 14, squeegee),
    ("faucet", r"\btorneiras?\b|\bfaucets?\b", 40, faucet),
    ("nails", r"\bpregos?\b|\bnails\b", 0, nails),
    ("shopping_bag", r"\bsacolas?\b|shopping bags?", 24, shopping_bag),
    ("pen", r"\bcanetas?\b|\bpens?\b", 0, pen),
    ("light_switch", r"\binterruptor(?:es)?\b|light switch", 20, light_switch),
    ("socket", r"\btomadas?\b|power (?:socket|outlet)", 20, socket),
    (
        "cable",
        r"\bcabos?\b(?! de (?:aco|madeira|vassoura|guerra))|\bfio eletrico|power (?:cable|cord)",
        0,
        cable,
    ),
    ("matches", r"\bfosforos?\b|\bmatch ?(?:box|sticks?)\b", 24, matches),
    ("lighter", r"\bisqueiros?\b|\blighter\b", 20, lighter),
    ("dumbbell", r"\bhalter(?:es)?\b|\bdumbbells?\b|\bbarbells?\b", 28, dumbbell),
    (
        "treadmill",
        r"esteiras? (?:ergometrica|de (?:corrida|academia))|\besteiras?\b(?! rolante)|\btreadmills?\b",
        140,
        treadmill,
    ),
    ("punching_bag", r"sacos? de (?:pancadas?|boxe|areia de boxe)|punching bags?", 0, punching_bag),
    ("volleyball_net", r"redes? de volei|volleyball net", 24, volleyball_net),
    ("shuttlecock", r"\bpetecas?\b|\bshuttlecocks?\b", 0, shuttlecock),
    ("dart", r"\bdardos?\b|\bdarts?\b", 0, dart),
    ("fishing_lure", r"\biscas?\b|\banzo(?:l|is)\b|fishing (?:lure|hook|bait)", 0, fishing_lure),
    ("pet_collar", r"\bcoleiras?\b|(?:dog|cat|pet) collar", 0, pet_collar),
    (
        "pet_bowl",
        r"\bcomedouros?\b|tigelas? d[eo] (?:cachorro|gato|racao)|(?:dog|cat|pet) bowl",
        0,
        pet_bowl,
    ),
    (
        "feed_sack",
        r"sac[oa]s? de (?:racao|adubo|fertilizante|cimento|farinha)|"
        r"\bracao\b|(?:feed|flour) (?:sack|bag)",
        24,
        feed_sack,
    ),
    ("jukebox", r"\bjuke ?box", 24, jukebox),
    ("roulette", r"\broletas?\b|\broulette", 0, roulette),
    ("snow_globe", r"globos? de neve|snow ?globe", 0, snow_globe),
    ("music_box", r"caix(?:a|inha)s? de musica|music box", 26, music_box),
    ("typewriter", r"maquinas? de escrever|\btypewriter", 24, typewriter),
    (
        "movie_camera",
        r"\bfilmadoras?\b|cameras? de (?:cinema|filmar|video)|(?:movie|film|video) camera",
        40,
        movie_camera,
    ),
    ("projector", r"\bprojetor(?:es)?\b|\bprojectors?\b", 28, projector),
    ("yoyo", r"\bio.?ios?\b|\byo.?yos?\b", 0, yoyo),
    ("domino", r"\bdominos?\b|\bdominoes\b", 14, domino),
    ("toy_robot", r"robos? de (?:brinquedo|lata|corda)|toy robot", 24, toy_robot),
    ("wreath", r"\bguirlandas?\b|\bwreaths?\b", 0, wreath),
    ("ghost_sheet", r"fantasmas? de (?:pano|lencol)|sheet ghost", 14, ghost_sheet),
    ("fireworks", r"fogos? de artificio|\brojao|\brojoes|\bfireworks?\b", 0, fireworks),
    ("confetti", r"\bconfetes?\b|\bserpentinas?\b|\bconfetti\b|party popper", 0, confetti),
    ("floppy", r"\bdisquetes?\b|floppy", 24, floppy),
    ("cassette", r"fitas? (?:cassete|k7)|\bcassettes?\b", 20, cassette),
    ("disc", r"\bcds?\b|\bdvds?\b|blu.?ray|compact disc", 20, disc),
    ("remote_control", r"controles? remotos?|remote control", 20, remote_control),
    ("usb_stick", r"pen ?drives?|\busb\b", 18, usb_stick),
    ("paper_plane", r"avi(?:ao|oes|aozinho) de papel|paper (?:air)?plane", 48, paper_plane),
    ("paper_boat", r"barc(?:o|os|quinho) de papel|paper boat", 24, paper_boat),
    ("origami", r"\borigamis?\b|\btsurus?\b|paper crane", 50, origami),
]
