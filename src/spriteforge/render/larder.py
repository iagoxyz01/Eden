"""More to eat and drink: street food, Brazilian dishes, breakfast, sweets, fruit and greens.

Each builder faces +z. ``LARDER`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.kitchen import lathe, plate
from spriteforge.render.landmarks import Builder, Colours, spin
from spriteforge.render.oddments import chain
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec


def blob(
    s: Scene,
    x: float,
    y: float,
    z: float,
    radii: tuple[float, float, float],
    mat: str,
    group: str,
    rot: Vec | None = None,
) -> None:
    s.ellipsoid(vec(x, y, z), radii, mat, "body", rot, group)


def bowl(s: Scene, mat: str, r: float = 0.30, high: float = 0.20) -> None:
    lathe(s, [(0, r * 0.45), (0.03, r * 0.52), (high * 0.6, r * 0.90), (high, r)], mat, "bowl")
    s.ellipsoid(vec(0, high + 0.008, 0), (r + 0.012, 0.018, r + 0.012), mat, "body", group="lip")


def grains(
    s: Scene,
    r: random.Random,
    count: int,
    wide: float,
    y: float,
    high: float,
    mats: tuple[str, ...],
    size: float = 0.026,
) -> None:
    """A heap of small pieces, lower towards its edge."""
    for i in range(count):
        a, out = r.uniform(0, 2 * np.pi), wide * r.random() ** 0.5
        up = y + high * (1 - (out / wide) ** 2)
        blob(
            s,
            out * np.sin(a),
            up,
            out * np.cos(a),
            (size * 1.3, size, size),
            mats[i % len(mats)],
            f"grain{i}",
            rot_y(np.degrees(a) * 3),
        )


# --- street food and Brazilian dishes ---------------------------------------------------------------
def hot_dog(s: Scene, r: random.Random) -> Colours:
    for z in (-0.080, 0.080):
        s.tube(vec(-0.30, 0.115, z), vec(0.30, 0.115, z), 0.105, 0.105, "bun", "body", f"bun{z}")
    s.tube(vec(-0.36, 0.205, 0), vec(0.36, 0.205, 0), 0.072, 0.072, "main", "body", "sausage")
    wave = [vec(x, 0.282, 0.034 * np.sin(x * 26)) for x in np.linspace(-0.31, 0.31, 26)]
    chain(s, wave, 0.017, 0.017, "mustard", "mustard")
    return {"main": "#c8452f", "bun": "#e0a050", "mustard": "#ffd23a"}


def sausage(s: Scene, r: random.Random) -> Colours:
    for i, (z, y) in enumerate(((0.13, 0.085), (-0.09, 0.085), (0.02, 0.225))):
        spots = [vec(0.31 * t, y + 0.075 * t * t, z) for t in np.linspace(-1, 1, 11)]
        chain(s, spots, 0.078, 0.078, "main", f"link{i}")
        for sign in (-1, 1):
            blob(s, sign * 0.375, y + 0.105, z, (0.030, 0.018, 0.018), "tie", f"tie{i}{sign}")
        for x in (-0.14, 0.0, 0.14):
            blob(
                s,
                x,
                y + 0.072 + 0.075 * (x / 0.31) ** 2,
                z + 0.010,
                (0.010, 0.010, 0.046),
                "tie",
                f"mark{i}{x}",
                rot_y(24),
            )
    return {"main": "#b8452f", "tie": "#7a2a22"}


def bacon(s: Scene, r: random.Random) -> Colours:
    for i, z in enumerate((-0.13, 0.13)):
        for x in np.linspace(-0.36, 0.36, 30):
            y = 0.075 + 0.036 * np.sin(x * 22 + i * 2)
            for k, (at, half) in enumerate(
                ((-0.085, 0.024), (-0.035, 0.026), (0.015, 0.024), (0.065, 0.026))
            ):
                s.box(
                    vec(x, y, z + at),
                    (0.016, 0.018, half),
                    "main" if k % 2 == 0 else "fat",
                    "body",
                    group=f"strip{i}{k}",
                )
    return {"main": "#b83a2f", "fat": "#f2cbb0"}


def taco(s: Scene, r: random.Random) -> Colours:
    for a in np.linspace(-90, 90, 34):  # a folded half moon, open on top
        for k in np.linspace(0.12, 1, 7):
            up = rot_z(a) @ vec(0, 0.30 * k, 0)
            for sign in (-1, 1):
                blob(
                    s,
                    up[0] * 1.1,
                    0.02 + up[1],
                    sign * (0.030 + 0.055 * up[1] / 0.30),
                    (0.030, 0.030, 0.014),
                    "main",
                    f"shell{sign}",
                )
    for i, a in enumerate(np.linspace(-72, 72, 15)):
        up = rot_z(a) @ vec(0, 0.30, 0)
        blob(
            s,
            up[0] * 1.08,
            up[1] + 0.02,
            0,
            (0.044, 0.044, 0.050),
            ("lettuce", "tomato", "meat")[i % 3],
            f"fill{i}",
        )
    return {"main": "#f0b840", "lettuce": "#6cc04a", "tomato": "#e0402f", "meat": "#7a4428"}


def coxinha(s: Scene, r: random.Random) -> Colours:
    for i, (x, z, k) in enumerate(((-0.17, -0.06, 1.0), (0.17, -0.04, 1.0), (0.0, 0.17, 0.95))):
        lathe(
            s,
            [(0.0, 0.10 * k), (0.06, 0.150 * k), (0.15, 0.145 * k), (0.26, 0.070 * k), (0.36, 0.022)],
            "main",
            f"drop{i}",
            vec(x, 0.045, z),
        )
        for _ in range(16):  # crumbs
            a, y = r.uniform(0, 2 * np.pi), r.uniform(0.04, 0.24)
            w = float(np.interp(y, [0.0, 0.06, 0.15, 0.26], [0.10, 0.15, 0.145, 0.07])) * k
            blob(s, x + w * np.sin(a), 0.045 + y, z + w * np.cos(a), (0.013,) * 3, "crumb", f"crumb{i}")
    plate(s, 0.36)
    return {"main": "#d88a34", "crumb": "#f2b860"}


def brigadeiro(s: Scene, r: random.Random) -> Colours:
    for i, (x, z) in enumerate(((-0.19, -0.06), (0.19, -0.06), (0.0, 0.18))):
        for a, spot in spin(12, 0.135):
            blob(
                s,
                x + spot[0],
                0.060,
                z + spot[2],
                (0.034, 0.060, 0.020),
                "cup",
                f"cup{i}{int(a) // 30 % 2}",
                rot_y(a),
            )
        blob(s, x, 0.170, z, (0.140, 0.135, 0.140), "main", f"ball{i}")
        for k in range(26):
            d = np.array([r.gauss(0, 1), abs(r.gauss(0.4, 0.8)), r.gauss(0.3, 1)])
            d = d / np.linalg.norm(d) * 0.138
            s.ellipsoid(
                vec(x, 0.170, z) + d,
                (0.020, 0.010, 0.010),
                ("sprinkle", "outline")[k % 3 == 0],
                "body",
                rot_y(r.uniform(0, 180)),
                f"bit{i}{k}",
            )
    return {"main": "#5a3020", "sprinkle": "#8a5234", "cup": "#e8547a"}


def acai(s: Scene, r: random.Random) -> Colours:
    bowl(s, "rind", 0.30, 0.22)
    s.ellipsoid(vec(0, 0.225, 0), (0.285, 0.070, 0.285), "main", "body", group="cream")
    for i, x in enumerate((-0.17, -0.09, -0.01)):
        blob(s, x, 0.292, 0.10 + 0.02 * i, (0.060, 0.016, 0.060), "banana", f"slice{i}", rot_x(24))
        blob(s, x, 0.306, 0.104 + 0.02 * i, (0.020, 0.010, 0.020), "seed", f"core{i}", rot_x(24))
    grains(s, r, 30, 0.10, 0.285, 0.03, ("grain", "seed"), 0.017)
    for x, z in ((0.14, 0.12), (0.19, 0.02)):
        blob(s, x, 0.300, z, (0.046, 0.055, 0.046), "berry", f"berry{x}")
        blob(s, x, 0.350, z, (0.030, 0.012, 0.030), "leaf", f"cap{x}")
    return {
        "main": "#5a2a6e",
        "rind": "#8a5a38",
        "banana": "#ffe9a0",
        "seed": "#c89a4a",
        "grain": "#e8bc6a",
        "berry": "#e0343f",
        "leaf": "#5aa84a",
    }


def feijoada(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.22), (0.05, 0.30), (0.20, 0.31), (0.24, 0.29)], "clay", "pot")
    s.ellipsoid(vec(0, 0.245, 0), (0.310, 0.022, 0.310), "clay", "body", group="lip")
    for sign in (-1, 1):
        blob(s, sign * 0.335, 0.185, 0, (0.055, 0.024, 0.075), "clay", f"ear{sign}")
    s.ellipsoid(vec(0, 0.250, 0), (0.270, 0.024, 0.270), "main", "body", group="broth")
    grains(s, r, 44, 0.24, 0.262, 0.012, ("bean", "main"), 0.024)
    for i, (x, z) in enumerate(((-0.10, 0.06), (0.08, -0.08), (0.12, 0.10))):
        blob(
            s, x, 0.285, z, (0.062, 0.030, 0.044), ("meat", "sausage")[i % 2], f"meat{i}", rot_y(40 * i)
        )
    blob(s, -0.04, 0.295, -0.13, (0.060, 0.012, 0.030), "leaf", "bay", rot_y(20))
    return {
        "main": "#3a2228",
        "bean": "#5a323a",
        "clay": "#9a5234",
        "meat": "#c86a5a",
        "sausage": "#b0402f",
        "leaf": "#5aa84a",
    }


def rice(s: Scene, r: random.Random) -> Colours:
    bowl(s, "main", 0.30, 0.20)
    s.ellipsoid(vec(0, 0.205, 0), (0.270, 0.125, 0.270), "grain", "body", group="heap")
    grains(s, r, 60, 0.25, 0.225, 0.110, ("eye_white", "grain"), 0.016)
    for x in (0.02, 0.09):
        s.tube(
            vec(x, 0.27, 0.05), vec(x + 0.26, 0.56, -0.16), 0.016, 0.018, "wood", "sticks", f"stick{x}"
        )
    for z in np.linspace(-0.6, 0.6, 5):
        blob(
            s,
            0.262 * np.sin(z),
            0.125,
            0.262 * np.cos(z),
            (0.026, 0.026, 0.014),
            "eye_white",
            f"dot{z}",
            rot_y(np.degrees(z)),
        )
    return {"main": "#c8323a", "grain": "#f0ece2", "wood": "#9a5a34"}


def pasta(s: Scene, r: random.Random) -> Colours:
    plate(s)
    for i in range(16):
        a, tall = r.uniform(0, 360), r.uniform(0.06, 0.15)
        out = 0.27 * (1 - (tall - 0.06) * 6)
        spots = [
            vec(out * np.sin(t), tall + 0.016 * np.sin(4 * t + i), out * np.cos(t))
            for t in np.radians(a) + np.linspace(0, 4.2, 16)
        ]
        chain(s, spots, 0.021, 0.021, "main", f"strand{i % 4}")
    s.ellipsoid(vec(0, 0.165, 0), (0.150, 0.052, 0.150), "sauce", "body", group="sauce")
    for x, z in ((-0.06, 0.05), (0.07, 0.03), (0.0, -0.07)):
        blob(s, x, 0.225, z, (0.052,) * 3, "meat", f"meat{x}")
    for sign in (-1, 1):
        blob(
            s, sign * 0.030, 0.285, 0.02, (0.042, 0.012, 0.024), "leaf", f"basil{sign}", rot_z(24 * sign)
        )
    return {"main": "#f2cc62", "sauce": "#d0382a", "meat": "#7f4630", "leaf": "#5aa84a"}


def couscous(s: Scene, r: random.Random) -> Colours:
    plate(s, 0.36)
    lathe(s, [(0.04, 0.235), (0.16, 0.225), (0.25, 0.160), (0.29, 0.080)], "main", "dome")
    for _ in range(70):
        a, y = r.uniform(0, 2 * np.pi), r.uniform(0.06, 0.28)
        w = float(np.interp(y, [0.04, 0.16, 0.25, 0.29], [0.235, 0.225, 0.16, 0.08]))
        blob(s, w * np.sin(a), y, w * np.cos(a), (0.015,) * 3, "grain", "grain")
    s.box(vec(0.02, 0.310, 0), (0.060, 0.022, 0.044), "butter", "body", rot_y(20), "butter")
    s.tube(vec(0.09, 0.29, 0.06), vec(0.17, 0.16, 0.17), 0.020, 0.014, "butter", "body", "drip")
    return {"main": "#f0bc38", "grain": "#ffdc78", "butter": "#fff2b0"}


def tapioca(s: Scene, r: random.Random) -> Colours:
    plate(s)
    for a in np.linspace(0, 180, 30):  # a white pancake folded in two over its filling
        for k in np.linspace(0.1, 1, 7):
            x, z = 0.31 * k * np.cos(np.radians(a)), 0.27 * k * np.sin(np.radians(a)) - 0.10
            blob(s, x, 0.080, z, (0.036, 0.018, 0.036), "main", "under")
            blob(s, x, 0.150 - 0.030 * k * k, z - 0.012, (0.036, 0.018, 0.036), "main", "over")
        if 6 < a < 174:
            blob(
                s,
                0.305 * np.cos(np.radians(a)),
                0.108,
                0.265 * np.sin(np.radians(a)) - 0.10,
                (0.030, 0.026, 0.030),
                ("cheese", "coco")[int(a / 24) % 2],
                f"fill{int(a / 24)}",
            )
    for _ in range(12):
        turn, out = r.uniform(0.3, 2.8), r.uniform(0.2, 0.8)
        blob(
            s,
            0.3 * out * np.cos(turn),
            0.166 - 0.030 * out * out,
            0.26 * out * np.sin(turn) - 0.11,
            (0.020, 0.006, 0.014),
            "toast",
            "toast",
        )
    return {"main": "#f6f2e8", "cheese": "#ffcf4a", "coco": "#c8823a", "toast": "#dcb888"}


def pastel(s: Scene, r: random.Random) -> Colours:
    for sign, y, turn in ((-1, 0.070, 10), (1, 0.170, -16)):
        f = rot_y(turn) @ rot_z(4 * sign)
        s.box(vec(0, y, 0.02 * sign), (0.330, 0.018, 0.190), "main", "body", f, f"edge{sign}")
        s.ellipsoid(
            vec(0, y + 0.012, 0.02 * sign), (0.275, 0.060, 0.145), "main", "body", f, f"puff{sign}"
        )
        for x in np.linspace(-0.30, 0.30, 11):
            for z in (-0.172, 0.172):
                s.box(
                    vec(0, y + 0.020, 0.02 * sign) + f @ vec(x, 0, z),
                    (0.009, 0.006, 0.016),
                    "crust",
                    "body",
                    f,
                    f"fork{sign}",
                )
        for _ in range(7):
            at = f @ vec(r.uniform(-0.2, 0.2), 0.052, r.uniform(-0.08, 0.08))
            s.ellipsoid(
                vec(0, y + 0.010, 0.02 * sign) + at,
                (0.024, 0.014, 0.020),
                "bubble",
                "body",
                group=f"bubble{sign}",
            )
    return {"main": "#e8a444", "crust": "#b8702a", "bubble": "#ffc870"}


def cheese_bread(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.20), (0.10, 0.31), (0.12, 0.31)], "basket", "basket")
    for y in (0.03, 0.08):
        for a, spot in spin(18, 0.225 + 0.9 * y):
            blob(
                s,
                spot[0],
                y,
                spot[2],
                (0.034, 0.020, 0.014),
                "weave",
                f"weave{int(a / 20) % 2}{y}",
                rot_y(a),
            )
    for i, (x, y, z) in enumerate(
        (
            (-0.15, 0.17, 0.10),
            (0.14, 0.17, 0.11),
            (0.0, 0.17, -0.13),
            (-0.17, 0.17, -0.09),
            (0.17, 0.17, -0.08),
            (0.0, 0.20, 0.17),
            (0.0, 0.30, 0.02),
        )
    ):
        blob(s, x, y, z, (0.115, 0.098, 0.115), "main", f"bun{i}")
        for _ in range(4):
            a = r.uniform(-1.2, 1.2)
            blob(
                s,
                x + 0.075 * np.sin(a),
                y + 0.074,
                z + 0.055 * np.cos(a),
                (0.022, 0.012, 0.018),
                "toast",
                f"spot{i}",
            )
    return {"main": "#f4cc6a", "toast": "#cf8a34", "basket": "#9a6436", "weave": "#c08a50"}


def roast_chicken(s: Scene, r: random.Random) -> Colours:
    plate(s, 0.42)
    s.ellipsoid(vec(0, 0.190, -0.02), (0.210, 0.165, 0.270), "main", "body", group="body")
    s.ellipsoid(vec(0, 0.270, 0.02), (0.130, 0.095, 0.190), "main", "body", group="breast")
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.170, 0.160, 0.02),
            vec(sign * 0.125, 0.225, 0.270),
            0.105,
            0.045,
            "main",
            "legs",
            f"leg{sign}",
        )
        s.tube(
            vec(sign * 0.125, 0.225, 0.27),
            vec(sign * 0.105, 0.255, 0.365),
            0.024,
            0.022,
            "bone",
            "legs",
            f"bone{sign}",
        )
        for x in (-0.018, 0.018):
            blob(s, sign * 0.103 + x, 0.262, 0.378, (0.024, 0.022, 0.022), "bone", f"knob{sign}")
        blob(s, sign * 0.215, 0.200, -0.120, (0.050, 0.060, 0.120), "main", f"wing{sign}", rot_x(-20))
        blob(
            s, sign * 0.300, 0.080, 0.120, (0.065, 0.026, 0.095), "leaf", f"leaf{sign}", rot_y(30 * sign)
        )
    blob(s, 0.05, 0.352, 0.05, (0.040, 0.014, 0.080), "shine", "shine", rot_x(10))
    return {"main": "#c8742c", "bone": "#f4ead6", "leaf": "#5fae48", "shine": "#f2b45e"}


# --- breakfast and sweets ---------------------------------------------------------------------------
def pancakes(s: Scene, r: random.Random) -> Colours:
    plate(s)
    for i in range(4):
        x = (0.0, 0.02, -0.015, 0.01)[i]
        s.ellipsoid(
            vec(x, 0.080 + 0.056 * i, 0), (0.262, 0.032, 0.262), "crust", "body", group=f"side{i}"
        )
        s.ellipsoid(
            vec(x, 0.092 + 0.056 * i, 0), (0.244, 0.028, 0.244), "main", "body", group=f"cake{i}"
        )
    s.ellipsoid(vec(0.01, 0.286, 0), (0.190, 0.012, 0.180), "syrup", "body", group="syrup")
    for a, low in ((20, 0.12), (75, 0.18), (-40, 0.09), (150, 0.15)):
        d = rot_y(a) @ vec(0, 0, 1)
        s.tube(
            d * 0.17 + vec(0, 0.284, 0),
            d * 0.262 + vec(0, 0.255, 0),
            0.036,
            0.030,
            "syrup",
            "body",
            "syrup",
        )
        s.tube(
            d * 0.270 + vec(0, 0.255, 0),
            d * 0.275 + vec(0, low, 0),
            0.030,
            0.024,
            "syrup",
            "body",
            "syrup",
        )
    s.box(vec(0, 0.318, 0), (0.062, 0.028, 0.062), "butter", "body", rot_y(24), "butter")
    return {"main": "#f4c878", "crust": "#c07a34", "syrup": "#8f4318", "butter": "#fff0a0"}


def waffle(s: Scene, r: random.Random) -> Colours:
    plate(s, 0.40)
    s.box(vec(0, 0.085, 0), (0.262, 0.030, 0.262), "dark", "body", group="base")
    for k in np.linspace(-0.25, 0.25, 6):
        s.box(vec(k, 0.120, 0), (0.018, 0.022, 0.268), "main", "body", group="grid")
        s.box(vec(0, 0.120, k), (0.268, 0.022, 0.018), "main", "body", group="grid")
    for x, z in ((-0.05, 0.05), (0.10, -0.02), (0.0, -0.12), (0.12, 0.13)):
        s.ellipsoid(vec(x, 0.142, z), (0.070, 0.014, 0.056), "syrup", "body", group="syrup")
    s.ellipsoid(vec(-0.02, 0.185, -0.02), (0.085, 0.060, 0.085), "eye_white", "body", group="cream")
    blob(s, -0.02, 0.262, -0.02, (0.040, 0.044, 0.040), "berry", "berry")
    return {"main": "#eab054", "dark": "#b8722c", "syrup": "#8f4318", "berry": "#e0343f"}


def cupcake(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.150), (0.20, 0.215)], "cup", "cup")
    for a, _ in spin(18, 1):
        d = rot_y(a) @ vec(0, 0, 1)
        s.tube(
            d * 0.158 + vec(0, 0.01, 0),
            d * 0.222 + vec(0, 0.20, 0),
            0.012,
            0.014,
            "pleat",
            "body",
            "pleat",
        )
    for i, (y, w) in enumerate(((0.235, 0.240), (0.320, 0.185), (0.395, 0.125), (0.455, 0.065))):
        s.ellipsoid(vec(0, y, 0), (w, 0.056, w), "main", "body", group=f"swirl{i}")
    for k in range(30):
        a, y = r.uniform(0, 2 * np.pi), r.uniform(0.25, 0.44)
        w = float(np.interp(y, [0.235, 0.32, 0.395, 0.455], [0.235, 0.185, 0.125, 0.065])) + 0.008
        blob(
            s,
            w * np.sin(a),
            y + 0.02,
            w * np.cos(a),
            (0.018, 0.009, 0.009),
            ("gold", "sky", "eye_white")[k % 3],
            f"bit{k}",
            rot_y(k * 47),
        )
    blob(s, 0, 0.525, 0, (0.052, 0.052, 0.052), "cherry", "cherry")
    return {
        "main": "#ff9cc0",
        "cup": "#6a86d8",
        "pleat": "#93abf0",
        "cherry": "#d8263a",
        "sky": "#6fd0f0",
    }


def lollipop(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0.0, 0), vec(0, 0.42, 0), 0.020, 0.020, "eye_white", "body", "stick")
    c = vec(0, 0.56, 0)
    s.ellipsoid(c, (0.215, 0.215, 0.052), "main", "body", group="disc")
    for t in np.linspace(0.04, 1, 74):  # a spiral on its face
        a = t * 4.4 * np.pi
        s.ellipsoid(
            c + vec(0.190 * t * np.cos(a), 0.190 * t * np.sin(a), 0.052 * np.sqrt(1 - 0.72 * t * t)),
            (0.023, 0.023, 0.014),
            "eye_white",
            "body",
            group="spiral",
        )
    for sign in (-1, 1):
        blob(
            s, sign * 0.055, 0.315, 0.030, (0.052, 0.030, 0.014), "gold", f"bow{sign}", rot_z(18 * sign)
        )
    blob(s, 0, 0.315, 0.040, (0.018,) * 3, "gold", "knot")
    return {"main": "#f0426a"}


def pie(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.250), (0.12, 0.335)], "tin", "tin")
    s.ellipsoid(vec(0, 0.130, 0), (0.320, 0.050, 0.320), "fill", "body", group="fill")
    for k in np.linspace(-0.22, 0.22, 5):
        half = float(np.sqrt(0.315**2 - k * k))
        for f, name in ((rot_y(45), "a"), (rot_y(-45), "b")):
            s.tube(
                f @ vec(k, 0.176, -half),
                f @ vec(k, 0.176, half),
                0.027,
                0.027,
                "main",
                "body",
                f"{name}{k:.2f}",
                flat=1.0,
            )
    for a, spot in spin(26, 0.325):
        blob(
            s, spot[0], 0.160, spot[2], (0.046, 0.034, 0.040), "main", f"edge{int(a / 14) % 2}", rot_y(a)
        )
    return {"main": "#e2a04a", "fill": "#b8263a", "tin": "#a8b2c4"}


def honey(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.17), (0.05, 0.225), (0.24, 0.225), (0.32, 0.165)], "main", "jar")
    s.ellipsoid(vec(0, 0.345, 0), (0.190, 0.034, 0.190), "main", "body", group="lip")
    s.ellipsoid(vec(0, 0.362, 0), (0.158, 0.026, 0.158), "honey", "body", group="honey")
    s.box(vec(0, 0.165, 0.218), (0.100, 0.070, 0.012), "label", "body", group="label")
    blob(s, 0, 0.165, 0.234, (0.044, 0.034, 0.010), "honey", "bee")
    for x in (-0.012, 0.018):
        blob(s, x, 0.165, 0.243, (0.007, 0.030, 0.006), "outline", f"line{x}")
    for x, low in ((0.13, 0.20), (0.17, 0.27)):
        z = float(np.sqrt(0.185**2 - x * x)) + 0.018
        s.tube(vec(x, 0.36, z * 0.9), vec(x * 1.18, low, z * 1.2), 0.028, 0.030, "honey", "body", "drip")
    s.tube(vec(-0.03, 0.37, 0), vec(-0.21, 0.66, -0.03), 0.017, 0.017, "wood", "dipper", "stick")
    return {"main": "#d88a3a", "honey": "#ffbe2a", "label": "#fff0c8", "wood": "#9a6436"}


def tea(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.024, 0), (0.300, 0.022, 0.300), "main", "body", group="saucer")
    lathe(s, [(0.035, 0.090), (0.07, 0.130), (0.17, 0.195), (0.25, 0.205)], "main", "cup")
    s.ellipsoid(vec(0, 0.254, 0), (0.180, 0.014, 0.180), "drink", "body", group="tea")
    for t in np.linspace(-1.25, 1.25, 16):
        blob(s, 0.205 + 0.075 * np.cos(t), 0.165 + 0.066 * np.sin(t), 0, (0.018,) * 3, "main", "handle")
    s.tube(
        vec(-0.07, 0.262, 0.166), vec(-0.09, 0.13, 0.196), 0.007, 0.007, "eye_white", "body", "string"
    )
    s.box(vec(-0.09, 0.105, 0.194), (0.036, 0.040, 0.008), "tag", "body", rot_x(-18), "tag")
    for a in (-42, 0, 42):
        d = rot_y(a) @ vec(0, 0, 0.196)
        if a:
            blob(s, d[0], 0.185, d[2], (0.024, 0.024, 0.012), "band", f"flower{a}", rot_y(a))
    return {
        "main": "#f2f0ea",
        "drink": "#b8662a",
        "tag": "#6cae4a",
        "band": "#5a8ad0",
    }


def soda_can(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.120), (0.03, 0.150), (0.45, 0.150), (0.49, 0.118)], "main", "can")
    for y, w in ((0.010, 0.124), (0.497, 0.122)):
        s.ellipsoid(vec(0, y, 0), (w, 0.014, w), "metal", "body", group=f"rim{y}")
    blob(s, 0.0, 0.512, 0.030, (0.046, 0.007, 0.028), "gunmetal", "tab")
    for t in np.linspace(-1, 1, 26):
        a = 1.45 * t
        blob(
            s,
            0.150 * np.sin(a),
            0.245 + 0.075 * np.sin(2.6 * t),
            0.150 * np.cos(a),
            (0.016, 0.040, 0.012),
            "eye_white",
            "wave",
            rot_y(np.degrees(a)),
        )
    s.tube(vec(0.03, 0.50, 0.02), vec(0.07, 0.67, 0), 0.018, 0.018, "eye_white", "body", "straw")
    s.tube(vec(0.07, 0.67, 0), vec(0.18, 0.72, 0), 0.018, 0.018, "main", "body", "straw2")
    return {"main": "#d8283a"}


# --- fruit and greens -------------------------------------------------------------------------------
def peach(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        blob(s, sign * 0.075, 0.235, 0, (0.190, 0.225, 0.225), "main", f"half{sign}")
    blob(s, 0.16, 0.245, 0.110, (0.090, 0.120, 0.100), "blush", "blush")
    s.tube(vec(0, 0.43, 0), vec(0.02, 0.52, 0), 0.020, 0.016, "wood", "body", "stem")
    blob(s, 0.135, 0.505, 0, (0.125, 0.018, 0.060), "leaf", "leaf", rot_z(14))
    return {"main": "#ffb06a", "blush": "#f4705a", "leaf": "#5fae48"}


def mango(s: Scene, r: random.Random) -> Colours:
    turn = rot_z(-34)
    s.ellipsoid(vec(0, 0.225, 0), (0.200, 0.275, 0.185), "main", "body", turn, "body")
    s.ellipsoid(vec(-0.085, 0.310, 0.050), (0.120, 0.150, 0.135), "blush", "body", turn, "blush")
    s.ellipsoid(vec(0.120, 0.135, 0.055), (0.100, 0.085, 0.120), "green", "body", turn, "green")
    s.tube(vec(0.13, 0.43, 0), vec(0.17, 0.50, 0), 0.018, 0.015, "wood", "body", "stem")
    blob(s, 0.275, 0.475, 0, (0.115, 0.016, 0.046), "leaf", "leaf", rot_z(-18))
    return {"main": "#ffbc3a", "blush": "#ee5a3a", "green": "#c4c84a", "leaf": "#4f9a42"}


def melon(s: Scene, r: random.Random) -> Colours:
    blob(s, -0.05, 0.225, -0.06, (0.265, 0.225, 0.225), "main", "whole")
    for a in range(0, 180, 26):
        for t in np.linspace(-1.4, 1.4, 22):
            d = rot_x(a) @ vec(0, np.cos(t) * 0.228, 0)
            blob(
                s,
                -0.05 + 0.267 * np.sin(t),
                0.225 + d[1],
                -0.06 + d[2],
                (0.010, 0.009, 0.009),
                "net",
                "net",
            )
    for t in np.linspace(-1.35, 1.35, 21):  # a slice in front of it
        for k, mat in ((0.200, "main"), (0.172, "flesh"), (0.135, "flesh"), (0.100, "flesh")):
            blob(
                s,
                0.12 + k * 1.05 * np.sin(t),
                0.225 - k * np.cos(t),
                0.215,
                (0.024, 0.024, 0.040),
                mat,
                "rind" if k == 0.2 else "slice",
            )
    return {"main": "#d8d088", "net": "#f4eec0", "flesh": "#ffa858"}


def eggplant(s: Scene, r: random.Random) -> Colours:
    spots = [vec(-0.20 + 0.40 * t, 0.155 + 0.30 * t**1.5, 0) for t in np.linspace(0, 1, 14)]
    for t, at in zip(np.linspace(0, 1, 14), spots, strict=True):
        w = 0.155 - 0.080 * float(t) ** 1.2
        s.ellipsoid(at, (w, w, w), "main", "body", group="body")
    s.ellipsoid(vec(-0.22, 0.235, 0.110), (0.026, 0.055, 0.020), "shine", "body", rot_z(-20), "shine")
    for a in range(0, 360, 72):
        d = rot_z(-38) @ rot_y(a) @ vec(0.062, -0.030, 0)
        s.ellipsoid(vec(0.205, 0.470, 0) + d, (0.046, 0.046, 0.046), "leaf", "body", group="cap")
    s.tube(vec(0.21, 0.48, 0), vec(0.29, 0.60, 0), 0.030, 0.024, "leaf", "body", "stem")
    return {"main": "#5a2f82", "shine": "#a47ad0", "leaf": "#5a9a40"}


def garlic(s: Scene, r: random.Random) -> Colours:
    for a, spot in spin(7, 0.085):
        s.ellipsoid(
            vec(spot[0], 0.165, spot[2]), (0.098, 0.160, 0.098), "main", "body", group=f"clove{a:.0f}"
        )
        blob(s, spot[0] * 2.0, 0.150, spot[2] * 2.0, (0.010, 0.080, 0.010), "vein", f"vein{a:.0f}")
    lathe(s, [(0.26, 0.120), (0.33, 0.055), (0.46, 0.030)], "main", "neck")
    s.ellipsoid(vec(0.31, 0.070, 0.12), (0.060, 0.068, 0.100), "main", "body", rot_y(24), "loose")
    for x in (-0.03, 0.0, 0.03):
        s.tube(vec(x, 0.015, 0.06), vec(x * 1.8, 0.0, 0.10), 0.008, 0.006, "vein", "body", "root")
    return {"main": "#f4eef0", "vein": "#c8a0c0"}


def lettuce(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.200, 0), (0.190, 0.190, 0.190), "heart", "body", group="heart")
    for ring, (count, out, y, tilt) in enumerate(((9, 0.215, 0.130, 34), (7, 0.150, 0.215, 18))):
        for a, spot in spin(count, out, 20.0 * ring):
            f = rot_y(a) @ rot_x(tilt)
            at = vec(spot[0], y, spot[2])
            mat = "main" if ring == 0 else "light"
            s.ellipsoid(at, (0.110, 0.135, 0.026), mat, "leaves", f, f"leaf{ring}{a:.0f}")
            for k in np.linspace(-1, 1, 7):  # a ruffled edge
                s.ellipsoid(
                    at + f @ vec(0.100 * k, 0.130 * np.sqrt(1.05 - k * k), 0.014 * (-1) ** int(k * 3)),
                    (0.030, 0.026, 0.024),
                    mat,
                    "leaves",
                    f,
                    f"leaf{ring}{a:.0f}",
                )
            s.tube(
                at + f @ vec(0, -0.10, 0.026),
                at + f @ vec(0, 0.09, 0.028),
                0.012,
                0.006,
                "vein",
                "leaves",
                f"vein{ring}{a:.0f}",
            )
    return {"main": "#5fb83f", "light": "#8fd85a", "heart": "#c4ee8a", "vein": "#d8f4a8"}


def cabbage(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.235, 0), (0.235, 0.225, 0.235), "main", "body", group="ball")
    for a in (-64.0, -20.0, 24.0, 68.0):
        spots = [
            rot_y(a) @ vec(0, 0.235 + 0.228 * np.sin(t), 0.238 * np.cos(t))
            for t in np.linspace(-0.7, 1.4, 14)
        ]
        chain(s, spots, 0.014, 0.007, "vein", f"rib{a}")
    for a, spot in spin(6, 0.225, 30):
        f = rot_y(a) @ rot_x(48)
        s.ellipsoid(
            vec(spot[0], 0.095, spot[2]), (0.150, 0.150, 0.024), "leaf", "leaves", f, f"leaf{a:.0f}"
        )
        s.tube(
            vec(spot[0], 0.095, spot[2]) + f @ vec(0, -0.10, 0.026),
            vec(spot[0], 0.095, spot[2]) + f @ vec(0, 0.11, 0.026),
            0.013,
            0.007,
            "vein",
            "leaves",
            f"vein{a:.0f}",
        )
    return {"main": "#a8dc84", "leaf": "#62aa58", "vein": "#dcf4c0"}


def broccoli(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0.0, 0), vec(0, 0.24, 0), 0.075, 0.090, "stalk", "body", "stalk")
    for a, spot in spin(5, 0.15):
        s.tube(
            vec(0, 0.14, 0), vec(spot[0], 0.30, spot[2]), 0.050, 0.050, "stalk", "body", f"branch{a:.0f}"
        )
    heads = [(p[0], 0.355, p[2]) for _, p in spin(6, 0.175)] + [(0.0, 0.440, 0.0)]
    for i, (x, y, z) in enumerate(heads):
        s.ellipsoid(vec(x, y, z), (0.125, 0.105, 0.125), "main", "crown", group=f"head{i}")
        for _ in range(16):
            d = np.array([r.gauss(0, 1), abs(r.gauss(0.5, 0.8)), r.gauss(0, 1)])
            d = d / np.linalg.norm(d) * np.array([0.122, 0.104, 0.122])
            s.ellipsoid(
                vec(x, y, z) + d,
                (0.028,) * 3,
                ("main", "light")[r.random() > 0.6],
                "crown",
                group=f"bud{i}",
            )
    return {"main": "#3f8a3a", "light": "#6cb850", "stalk": "#b4d88a"}


LARDER: list[tuple[str, str, float, Builder]] = [
    ("hot_dog", r"cachorros?.quentes?|hot ?dogs?", 24, hot_dog),
    ("sausage", r"\bsalsichas?\b|linguicas?|\bsausages?\b", 24, sausage),
    ("bacon", r"\bbacon\b|\btoucinho", 24, bacon),
    ("taco", r"\btacos?\b(?! d[eo] )|\bburritos?\b", 24, taco),
    ("coxinha", r"\bcoxinhas?\b", 0, coxinha),
    ("brigadeiro", r"\bbrigadeiros?\b|\btrufas?\b", 0, brigadeiro),
    ("acai", r"\bacai\b", 0, acai),
    ("feijoada", r"\bfeijoada|\bfeij(?:ao|oes)\b|\bbeans\b", 0, feijoada),
    ("rice", r"\barroz\b|\brice\b", 0, rice),
    (
        "pasta",
        r"macarr(?:ao|onada)|espaguete|\blasanha|\bspaghetti|\bpasta\b(?! de)|\bnoodles?\b",
        0,
        pasta,
    ),
    ("couscous", r"\bcuscuz\b|\bcouscous\b", 0, couscous),
    ("tapioca", r"\btapiocas?\b", 0, tapioca),
    (
        "pastel",
        r"(?<!cor )(?<!cores )(?<!tom )(?<!tons )\bpaste(?:l|is)\b(?! colou?r)|\bempanadas?\b",
        0,
        pastel,
    ),
    ("cheese_bread", r"p(?:ao|aes|aezinhos) de queijo|cheese ?bread", 0, cheese_bread),
    (
        "roast_chicken",
        r"frangos? (?:assado|frito)s?|peru assado|(?:roast|fried) chicken",
        28,
        roast_chicken,
    ),
    ("pancakes", r"\bpanquecas?\b|\bpancakes?\b", 0, pancakes),
    ("waffle", r"\bwaffles?\b", 24, waffle),
    ("cupcake", r"\bcup ?cakes?\b|\bmuffins?\b|\bbolinhos?\b", 0, cupcake),
    ("lollipop", r"\bpirulitos?\b|\blollipops?\b", 14, lollipop),
    ("pie", r"\btortas?\b|\bpies?\b", 0, pie),
    ("honey", r"\bmel\b|\bhoney\b", 0, honey),
    ("tea", r"\bchas?\b|\btea\b(?! ?pot)", 0, tea),
    (
        "soda_can",
        r"\brefrigerantes?\b|\brefri\b|latas? de (?:refri\w*|cerveja|bebida)|\bsoda\b",
        0,
        soda_can,
    ),
    ("peach", r"\bpessegos?\b|\bpeach(?:es)?\b", 0, peach),
    ("mango", r"(?<!estilo )\bmangas?\b(?! (?:longa|curta|comprida|japones|d[eo]\b))|"
     r"\bmangos?\b", 0, mango),
    ("melon", r"\bmel(?:ao|oes)\b|\bmelons?\b", 0, melon),
    ("eggplant", r"\bberinjelas?\b|\beggplants?\b", 0, eggplant),
    ("garlic", r"\balhos?\b|\bgarlic", 0, garlic),
    ("lettuce", r"\balfaces?\b|\blettuces?\b", 0, lettuce),
    ("cabbage", r"\brepolhos?\b|\bcouves?\b|\bcabbages?\b", 0, cabbage),
    ("broccoli", r"\bbrocolis\b|\bcouve.?flor(?:es)?\b|\bbroccoli", 0, broccoli),
]
