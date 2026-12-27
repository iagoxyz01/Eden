"""A space base and what games hide in one: machines, energy, plants of other worlds, closed doors.

Each builder faces +z. ``OUTPOST`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.goods import loop
from spriteforge.render.homeware import box, rod
from spriteforge.render.kitchen import lathe
from spriteforge.render.landmarks import Builder, Colours, spin
from spriteforge.render.larder import blob
from spriteforge.render.loot import ring_flat
from spriteforge.render.oddments import chain
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec


def hazard(s: Scene, y: float, z: float, half: float, group: str, high: float = 0.020) -> None:
    """A strip of yellow and black."""
    for i, x in enumerate(np.linspace(-half, half, 9)):
        box(s, x, y, z, (half / 8, high, 0.006), "gold" if i % 2 == 0 else "outline", f"{group}{i}")


# --- power ------------------------------------------------------------------------------------------
def reactor(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.34), (0.10, 0.33), (0.13, 0.26)], "main", "base")
    lathe(s, [(0.14, 0.150), (0.62, 0.150)], "glow", "core")
    for y in (0.24, 0.38, 0.52):
        s.ellipsoid(vec(0, y, 0), (0.156, 0.022, 0.156), "eye_white", "body", group=f"pulse{y}")
    for a, spot in spin(4, 0.235, 45):
        s.tube(
            vec(spot[0], 0.10, spot[2]),
            vec(spot[0], 0.68, spot[2]),
            0.042,
            0.042,
            "main",
            "body",
            f"post{a}",
        )
        for y in (0.28, 0.48):
            s.ellipsoid(
                vec(spot[0], y, spot[2]), (0.050, 0.018, 0.050), "dark", "body", group=f"band{a}{y}"
            )
    lathe(s, [(0.65, 0.26), (0.70, 0.31), (0.78, 0.29), (0.84, 0.13)], "main", "top")
    s.ellipsoid(vec(0, 0.665, 0), (0.315, 0.016, 0.315), "dark", "body", group="seam")
    blob(s, 0, 0.870, 0, (0.046,) * 3, "red", "lamp")
    for a in np.linspace(-60, 60, 7):
        d = rot_y(a) @ vec(0, 0, 0.338)
        s.box(
            vec(d[0], 0.055, d[2]),
            (0.030, 0.026, 0.008),
            "gold" if int(a / 20) % 2 else "outline",
            "body",
            rot_y(a),
            f"mark{a:.0f}",
        )
    return {"main": "#7f8aa4", "dark": "#4f586e", "glow": "#4af0c8", "red": "#ff4a42"}


def generator(s: Scene, r: random.Random) -> Colours:
    for x in (-0.31, 0.31):
        for z in (-0.17, 0.17):
            rod(s, (x, 0.03, z), (x, 0.46, z), 0.018, "gunmetal", f"post{x}{z}")
        for y in (0.03, 0.46):
            rod(s, (x, y, -0.17), (x, y, 0.17), 0.018, "gunmetal", f"side{x}{y}")
    for z in (-0.17, 0.17):
        for y in (0.03, 0.46):
            rod(s, (-0.31, y, z), (0.31, y, z), 0.018, "gunmetal", f"rail{z}{y}")
    box(s, 0, 0.380, 0, (0.270, 0.055, 0.145), "main", "tank")
    blob(s, 0.10, 0.445, 0, (0.042, 0.020, 0.042), "outline", "cap")
    box(s, 0.13, 0.180, 0, (0.130, 0.120, 0.120), "dark", "engine")
    for y in (0.10, 0.15, 0.20, 0.25):
        box(s, 0.13, y, 0.122, (0.110, 0.009, 0.008), "metal", f"fin{y}")
    box(s, -0.14, 0.190, 0.02, (0.115, 0.115, 0.110), "eye_white", "panel")
    for x in (-0.19, -0.10):
        blob(s, x, 0.220, 0.132, (0.028, 0.028, 0.008), "outline", f"plug{x}")
    blob(s, -0.20, 0.135, 0.132, (0.015,) * 3, "red", "stop")
    blob(s, -0.14, 0.135, 0.132, (0.015,) * 3, "green", "go")
    return {"main": "#e8a82e", "dark": "#5a5a70", "red": "#e8403a", "green": "#4ad860"}


def control_console(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.170, -0.02, (0.360, 0.170, 0.130), "main", "desk")
    f = rot_x(28)
    s.box(vec(0, 0.360, 0.03), (0.370, 0.020, 0.165), "dark", "body", f, "top")

    def at(x: float, z: float) -> Vec:
        return vec(0, 0.360, 0.03) + f @ vec(x, 0.024, z)

    for i, x in enumerate(np.linspace(-0.30, -0.10, 5).tolist()):
        for k, z in enumerate((-0.09, -0.03, 0.03, 0.09)):
            s.box(
                at(x, z),
                (0.017, 0.010, 0.017),
                ("red", "gold", "green", "sky", "eye_white")[(i + 2 * k) % 5],
                "body",
                f,
                f"key{i}{k}",
            )
    for x in (0.0, 0.06, 0.12):
        s.box(at(x, 0.0), (0.008, 0.006, 0.100), "outline", "body", f, f"slot{x}")
        s.box(at(x, 0.07 - x), (0.022, 0.016, 0.018), "eye_white", "body", f, f"slider{x}")
    s.ellipsoid(at(0.26, 0.01), (0.056, 0.030, 0.056), "red", "body", f, "big")
    for x, w in ((-0.21, 0.135), (0.13, 0.185)):
        box(s, x, 0.600, -0.150, (w, 0.125, 0.020), "dark", f"case{x}", rot_x(-8))
        box(s, x, 0.602, -0.126, (w - 0.018, 0.105, 0.006), "screen", f"screen{x}", rot_x(-8))
    chain(
        s,
        [vec(-0.32 + 0.22 * t, 0.605 + 0.055 * np.sin(11 * t), -0.110) for t in np.linspace(0, 1, 20)],
        0.009,
        0.009,
        "green",
        "wave",
    )
    for i, tall in enumerate((0.05, 0.09, 0.07, 0.12, 0.15)):
        box(
            s,
            0.01 + 0.055 * i,
            0.520 + tall / 2,
            -0.112,
            (0.017, tall / 2 + 0.008, 0.006),
            "sky",
            f"bar{i}",
        )
    hazard(s, 0.050, 0.114, 0.33, "hazard")
    return {
        "main": "#7d879e",
        "dark": "#474e64",
        "screen": "#16304a",
        "red": "#ff463e",
        "green": "#5af07a",
        "sky": "#4ac8ff",
    }


def hologram(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.25), (0.05, 0.25), (0.10, 0.18)], "main", "base")
    s.ellipsoid(vec(0, 0.110, 0), (0.150, 0.014, 0.150), "eye_white", "body", group="lens")
    for a, spot in spin(8, 0.248):
        blob(s, spot[0], 0.038, spot[2], (0.020, 0.012, 0.020), "glow", f"led{a:.0f}")
    c = vec(0, 0.52, 0)
    for tilt in range(0, 180, 45):  # a globe of light
        loop(s, c, 0.215, 0.009, "glow", f"meridian{tilt}", rot_y(tilt + 12))
    for y in (-0.13, 0.0, 0.13):
        k = float(np.sqrt(0.215**2 - y * y))
        ring_flat(s, k, 0.52 + y, 0.010, "glow", f"parallel{y}")
    for a, spot in spin(6, 0.13, 30):
        s.tube(
            vec(spot[0], 0.13, spot[2]),
            vec(spot[0] * 1.5, 0.29, spot[2] * 1.5),
            0.006,
            0.004,
            "light",
            "body",
            f"ray{a:.0f}",
        )
    blob(s, 0, 0.52, 0, (0.062,) * 3, "light", "heart")
    return {"main": "#5a6278", "glow": "#3ae0ff", "light": "#c4f8ff"}


def force_field(s: Scene, r: random.Random) -> Colours:
    for x in (-0.36, 0.36):
        box(s, x, 0.040, 0, (0.075, 0.040, 0.095), "main", f"foot{x}")
        box(s, x, 0.380, 0, (0.044, 0.340, 0.050), "main", f"post{x}")
        for y in (0.18, 0.38, 0.58):
            box(s, x, y, 0.052, (0.022, 0.048, 0.006), "glow", f"lamp{x}{y}")
        blob(s, x, 0.745, 0, (0.050, 0.040, 0.050), "dark", f"cap{x}")
    for i, y in enumerate(np.linspace(0.12, 0.66, 10)):
        spots = [vec(x, y + 0.012 * np.sin(26 * x + i * 2), 0) for x in np.linspace(-0.31, 0.31, 24)]
        chain(s, spots, 0.017, 0.017, "glow" if i % 2 else "light", f"beam{i}")
    return {"main": "#7f8aa4", "dark": "#4f586e", "glow": "#5a8aff", "light": "#c0dcff"}


# --- machines ---------------------------------------------------------------------------------------
def robot_arm(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.190), (0.06, 0.190), (0.08, 0.130), (0.16, 0.120)], "dark", "base")
    joints = [vec(0, 0.19, 0), vec(-0.15, 0.50, 0), vec(0.17, 0.68, 0), vec(0.30, 0.47, 0)]
    for i, w in enumerate((0.062, 0.050, 0.038)):
        s.tube(joints[i], joints[i + 1], w, w * 0.86, "main", "body", f"arm{i}")
    for i, w in enumerate((0.096, 0.080, 0.064, 0.050)):
        s.ellipsoid(joints[i], (w, w, w * 0.95), "dark", "body", group=f"joint{i}")
        s.ellipsoid(
            joints[i] + vec(0, 0, w * 0.86), (w * 0.5, w * 0.5, 0.014), "metal", "body", group=f"bolt{i}"
        )
    for sign in (-1, 1):
        s.tube(
            joints[3],
            joints[3] + vec(sign * 0.062, -0.060, 0),
            0.022,
            0.020,
            "metal",
            "body",
            f"claw{sign}",
        )
        s.tube(
            joints[3] + vec(sign * 0.062, -0.060, 0),
            joints[3] + vec(sign * 0.032, -0.155, 0),
            0.020,
            0.012,
            "metal",
            "body",
            f"claw{sign}",
        )
    chain(
        s,
        [
            vec(0.09, 0.14, -0.03),
            vec(-0.02, 0.36, -0.08),
            vec(-0.06, 0.58, -0.06),
            vec(0.10, 0.70, -0.04),
        ],
        0.013,
        0.013,
        "outline",
        "hose",
    )
    return {"main": "#f0922a", "dark": "#4c5268"}


def cryo_tube(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.26), (0.10, 0.25), (0.13, 0.20)], "main", "base")
    lathe(s, [(0.14, 0.185), (0.68, 0.185)], "liquid", "tube")
    lathe(s, [(0.69, 0.20), (0.73, 0.25), (0.82, 0.24), (0.86, 0.10)], "main", "top")
    # Who sleeps inside, on the front of the glass.
    blob(s, 0, 0.560, 0.170, (0.056, 0.062, 0.030), "skin", "head")
    blob(s, 0, 0.605, 0.166, (0.060, 0.034, 0.030), "hair", "hair")
    s.tube(vec(0, 0.480, 0.166), vec(0, 0.350, 0.166), 0.070, 0.056, "suit", "body", "torso", flat=0.4)
    for sign in (-1, 1):
        s.tube(
            vec(sign * 0.075, 0.475, 0.158),
            vec(sign * 0.082, 0.330, 0.160),
            0.022,
            0.018,
            "suit",
            "body",
            f"arm{sign}",
            flat=0.5,
        )
        s.tube(
            vec(sign * 0.030, 0.340, 0.166),
            vec(sign * 0.032, 0.190, 0.166),
            0.030,
            0.022,
            "suit",
            "body",
            f"leg{sign}",
            flat=0.5,
        )
        blob(s, sign * 0.022, 0.556, 0.200, (0.012, 0.004, 0.004), "outline", f"eye{sign}")
    for x, y in ((-0.12, 0.30), (0.12, 0.42), (0.11, 0.24), (-0.11, 0.60), (0.09, 0.65)):
        blob(s, x, y, 0.150, (0.014,) * 3, "eye_white", f"bubble{y}")
    for x, mat in ((-0.06, "green"), (0.0, "gold"), (0.06, "red")):
        blob(s, x, 0.060, 0.252, (0.018, 0.018, 0.010), mat, f"led{x}")
    return {
        "main": "#8a94ac",
        "liquid": "#5ad0d8",
        "suit": "#e8ecf4",
        "red": "#ff4a42",
        "green": "#4af07a",
    }


def escape_pod(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0.10, 0.20), (0.16, 0.27), (0.40, 0.25), (0.58, 0.15), (0.66, 0.05)], "main", "hull")
    for y in (0.17, 0.42):
        w = float(np.interp(y, [0.16, 0.40, 0.58], [0.27, 0.25, 0.15])) + 0.007
        s.ellipsoid(vec(0, y, 0), (w, 0.020, w), "band", "body", group=f"band{y}")
    s.ellipsoid(vec(0, 0.310, 0.238), (0.112, 0.112, 0.036), "dark", "body", group="frame")
    s.ellipsoid(vec(0, 0.310, 0.256), (0.086, 0.086, 0.030), "glass", "body", group="window")
    blob(s, -0.028, 0.340, 0.284, (0.026, 0.018, 0.008), "eye_white", "shine")
    for a, spot in spin(4, 0.25, 45):
        s.tube(
            vec(spot[0], 0.18, spot[2]),
            vec(spot[0] * 1.35, 0.02, spot[2] * 1.35),
            0.022,
            0.020,
            "dark",
            "body",
            f"leg{a}",
        )
        blob(s, spot[0] * 1.38, 0.014, spot[2] * 1.38, (0.050, 0.014, 0.050), "dark", f"pad{a}")
    lathe(s, [(0.03, 0.130), (0.11, 0.090)], "dark", "nozzle")
    rod(s, (0, 0.66, 0), (0, 0.76, 0), 0.010, "dark", "antenna")
    blob(s, 0, 0.775, 0, (0.022,) * 3, "red", "lamp")
    return {
        "main": "#e8ebf2",
        "band": "#f0762e",
        "dark": "#4f586e",
        "glass": "#5ac8f4",
        "red": "#ff463e",
    }


def teleporter(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.40), (0.05, 0.39), (0.09, 0.33)], "main", "base")
    s.ellipsoid(vec(0, 0.096, 0), (0.285, 0.016, 0.285), "glow", "body", group="pad")
    ring_flat(s, 0.19, 0.114, 0.012, "light", "ring")
    for a, spot in spin(3, 0.34, 60):
        chain(
            s,
            [
                vec(spot[0] * k, y, spot[2] * k)
                for k, y in ((1.0, 0.08), (1.10, 0.28), (1.02, 0.46), (0.80, 0.56))
            ],
            0.042,
            0.024,
            "main",
            f"horn{a}",
        )
        blob(s, spot[0] * 0.78, 0.565, spot[2] * 0.78, (0.034,) * 3, "light", f"tip{a}")
    for i in range(13):  # columns of light
        d = rot_y(i * 137.5) @ vec(0, 0, 0.05 + 0.017 * i)
        tall = r.uniform(0.16, 0.46)
        s.tube(
            vec(d[0], 0.12, d[2]),
            vec(d[0], 0.12 + tall, d[2]),
            0.011,
            0.005,
            "light" if i % 2 else "glow",
            "body",
            f"ray{i}",
        )
    return {"main": "#5c6480", "glow": "#a04aff", "light": "#e8c8ff"}


# --- charges and passes -----------------------------------------------------------------------------
def plastic_charge(s: Scene, r: random.Random) -> Colours:
    for x in (-0.19, 0.0, 0.19):
        box(s, x, 0.095, 0, (0.088, 0.095, 0.165), "main", f"block{x}")
        box(s, x, 0.192, 0.05, (0.060, 0.003, 0.070), "gold", f"label{x}")
    for z in (-0.10, 0.12):
        box(s, 0, 0.100, z, (0.290, 0.103, 0.018), "outline", f"strap{z}")
    box(s, 0, 0.220, 0, (0.125, 0.030, 0.078), "gunmetal", "timer")
    box(s, 0, 0.252, 0, (0.092, 0.004, 0.046), "outline", "screen")
    for x in (-0.060, -0.022, 0.022, 0.060):
        box(s, x, 0.258, 0, (0.012, 0.003, 0.028), "red", f"digit{x}")
    for x, mat in ((-0.09, "red"), (0.09, "sky")):
        chain(
            s,
            [
                vec(x + np.sign(x) * 0.12 * t, 0.24 + 0.07 * np.sin(np.pi * t), 0.03)
                for t in np.linspace(0, 1, 9)
            ],
            0.012,
            0.012,
            mat,
            f"wire{x}",
        )
    return {"main": "#d8c8a0", "red": "#ff3a34", "sky": "#3f8ae8"}


def detonator(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.170, 0, (0.210, 0.170, 0.150), "main", "case")
    box(s, 0, 0.345, 0, (0.222, 0.016, 0.162), "dark", "lid")
    for y in (0.045, 0.295):
        box(s, 0, y, 0.152, (0.210, 0.016, 0.008), "dark", f"slat{y}")
    rod(s, (0, 0.34, 0), (0, 0.60, 0), 0.026, "metal", "plunger")
    s.tube(vec(-0.170, 0.615, 0), vec(0.170, 0.615, 0), 0.034, 0.034, "red", "body", "handle")
    blob(s, 0, 0.170, 0.152, (0.082, 0.082, 0.010), "gold", "sign")
    s.tube(vec(0.014, 0.225, 0.164), vec(-0.020, 0.170, 0.164), 0.011, 0.011, "outline", "body", "bolt")
    s.tube(vec(-0.020, 0.170, 0.164), vec(0.022, 0.170, 0.164), 0.011, 0.011, "outline", "body", "bolt")
    s.tube(vec(0.022, 0.170, 0.164), vec(-0.012, 0.115, 0.164), 0.011, 0.011, "outline", "body", "bolt")
    chain(
        s,
        [
            vec(0.20 + 0.20 * t, 0.20 - 0.185 * np.sin(1.6 * t), 0.05 + 0.08 * t)
            for t in np.linspace(0, 1, 11)
        ],
        0.013,
        0.013,
        "outline",
        "wire",
    )
    return {"main": "#a8683a", "dark": "#6b3f24", "red": "#d8323a"}


def keycard(s: Scene, r: random.Random) -> Colours:
    f = rot_z(16)
    c = vec(0, 0.28, 0)
    s.box(c, (0.300, 0.185, 0.012), "main", "body", f, "card")
    s.box(c + f @ vec(0, 0.110, 0.014), (0.300, 0.030, 0.003), "outline", "body", f, "stripe")
    s.box(c + f @ vec(-0.175, -0.045, 0.014), (0.085, 0.095, 0.003), "eye_white", "body", f, "photo")
    s.ellipsoid(c + f @ vec(-0.175, -0.015, 0.020), (0.036, 0.042, 0.004), "dark", "body", f, "head")
    s.ellipsoid(
        c + f @ vec(-0.175, -0.105, 0.020), (0.064, 0.034, 0.004), "dark", "body", f, "shoulders"
    )
    for y, w in ((0.030, 0.140), (-0.020, 0.110), (-0.060, 0.125)):
        s.box(c + f @ vec(-0.050 + w, y, 0.014), (w, 0.012, 0.003), "eye_white", "body", f, f"line{y}")
    s.box(c + f @ vec(0.215, -0.120, 0.014), (0.050, 0.036, 0.004), "gold", "body", f, "chip")
    return {"main": "#2f8ad8", "dark": "#3f4a68"}


def prism(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 24):
        half = 0.210 * (1 - t) + 0.006
        box(s, 0, 0.10 + 0.36 * t, 0, (half, 0.010, 0.070), "main", "glass")
        for sign in (-1, 1):
            box(
                s, sign * half, 0.10 + 0.36 * t, 0.030, (0.010, 0.010, 0.052), "eye_white", f"edge{sign}"
            )
    s.tube(vec(-0.46, 0.18, 0.05), vec(-0.10, 0.27, 0.05), 0.013, 0.013, "eye_white", "body", "ray")
    for i, mat in enumerate(("red", "flame", "gold", "green", "sky", "violet")):
        s.tube(
            vec(0.09, 0.300 - 0.012 * i, 0.075),
            vec(0.46, 0.330 - 0.060 * i, 0.075),
            0.010,
            0.030,
            mat,
            "body",
            f"ray{mat}",
            flat=0.4,
        )
    return {
        "main": "#b4dcf0",
        "red": "#ff4a42",
        "green": "#4ad860",
        "sky": "#3f9aff",
        "violet": "#9a4aff",
    }


def checkpoint(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.170), (0.05, 0.160), (0.08, 0.070)], "stone", "foot")
    rod(s, (0, 0.05, 0), (0, 0.84, 0), 0.022, "eye_white", "pole")
    blob(s, 0, 0.865, 0, (0.038,) * 3, "gold", "ball")
    for t in np.linspace(0, 1, 24):
        y = 0.70 + 0.022 * np.sin(5.5 * t)
        box(s, 0.024 + 0.36 * t, y, 0.022 * np.sin(5.5 * t), (0.012, 0.125, 0.011), "main", "flag")
    for t in np.linspace(0, 1, 9):  # a star on it
        for a in range(0, 360, 72):
            d = rot_z(a) @ vec(0, 0.062 * t, 0)
            w = 0.022 * (1 - t) + 0.004
            blob(s, 0.200 + d[0], 0.700 + d[1], 0.034, (w, w, 0.012), "gold", "star")
    return {"main": "#38b85a", "stone": "#8d8f9c"}


def save_point(s: Scene, r: random.Random) -> Colours:
    ring_flat(s, 0.33, 0.014, 0.020, "glow", "ring")
    ring_flat(s, 0.23, 0.014, 0.011, "light", "ring2")
    for a in range(0, 360, 45):
        d = rot_y(a) @ vec(0, 0.014, 0.280)
        s.ellipsoid(d, (0.018, 0.010, 0.034), "light", "body", rot_y(a), f"sign{a}")
    for t in np.linspace(-1, 1, 25):
        w = 0.112 * (1 - abs(t)) + 0.004
        for sign, mat in ((-1, "main"), (1, "light")):
            box(
                s,
                sign * w * 0.5,
                0.40 + 0.195 * t,
                0,
                (w * 0.52, 0.010, w * 0.8),
                mat,
                f"crystal{sign}",
                rot_y(20 * sign),
            )
    for x, y in ((-0.21, 0.30), (0.22, 0.24), (0.18, 0.52), (-0.17, 0.55), (0.0, 0.70)):
        for d in (vec(0.024, 0, 0), vec(0, 0.032, 0)):
            s.tube(vec(x, y, 0.04) - d, vec(x, y, 0.04) + d, 0.007, 0.007, "light", "body", f"spark{x}")
    return {"main": "#2f9ae8", "glow": "#4ac8ff", "light": "#c8f4ff"}


# --- plants -----------------------------------------------------------------------------------------
def carnivorous_plant(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.130), (0.17, 0.180)], "pot", "pot")
    s.ellipsoid(vec(0, 0.180, 0), (0.198, 0.026, 0.198), "pot", "body", group="lip")
    s.ellipsoid(vec(0, 0.196, 0), (0.158, 0.016, 0.158), "soil", "body", group="soil")
    chain(
        s,
        [vec(0.05 * np.sin(4 * t), 0.19 + 0.28 * t, 0) for t in np.linspace(0, 1, 9)],
        0.032,
        0.036,
        "leaf",
        "stem",
    )
    for sign in (-1, 1):
        for t in np.linspace(0, 1, 9):
            blob(
                s,
                sign * (0.03 + 0.25 * t),
                0.23 + 0.13 * np.sin(2.4 * t),
                0.03,
                (0.034, 0.018, 0.060 * np.sin(0.3 + 2.6 * t) + 0.008),
                "leaf",
                f"leaf{sign}",
            )
    c = vec(-0.02, 0.62, 0.0)
    for up in (True, False):
        f = rot_x(-30 if up else 24)
        s.ellipsoid(
            c + f @ vec(0, 0.050 if up else -0.050, 0.02),
            (0.185, 0.095, 0.175),
            "main",
            "head",
            f,
            f"jaw{up}",
        )
        for a in np.linspace(-70, 70, 8):
            d = f @ rot_y(a) @ vec(0, 0, 0.165)
            root = c + d + f @ vec(0, 0.018 if up else -0.018, 0.02)
            s.tube(
                root,
                root + vec(0, -0.062 if up else 0.062, 0.010),
                0.018,
                0.004,
                "eye_white",
                "head",
                f"tooth{up}{a:.0f}",
            )
    s.ellipsoid(c + vec(0, 0, 0.050), (0.150, 0.042, 0.125), "mouth", "head", group="mouth")
    for x, y, z in (
        (-0.10, 0.745, 0.05),
        (0.05, 0.760, 0.06),
        (0.11, 0.705, 0.08),
        (-0.02, 0.730, 0.12),
    ):
        blob(s, x, y, z, (0.028, 0.018, 0.026), "eye_white", f"spot{x}")
    return {
        "main": "#d8323f",
        "mouth": "#6a1a34",
        "leaf": "#4fae48",
        "pot": "#b8683a",
        "soil": "#5a3a28",
    }


def alien_plant(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.030, 0), (0.230, 0.036, 0.190), "soil", "body", group="soil")
    for i, (lean, tall, k) in enumerate(((0.0, 0.62, 0.105), (-0.23, 0.42, 0.076), (0.24, 0.46, 0.080))):
        spots = [
            vec(lean * t**1.6 + 0.03 * np.sin(6 * t + i), 0.03 + tall * t, 0.03 * i)
            for t in np.linspace(0, 1, 13)
        ]
        chain(s, spots, 0.040, 0.020, "main", f"stem{i}")
        top = spots[-1]
        s.ellipsoid(top, (k, k * 0.9, k), "glow", "body", group=f"bulb{i}")
        s.ellipsoid(
            top + vec(-k * 0.3, k * 0.35, k * 0.75),
            (k * 0.26, k * 0.2, k * 0.2),
            "eye_white",
            "body",
            group=f"shine{i}",
        )
        for a in range(0, 360, 60):
            d = rot_y(a) @ vec(0, 0, 1)
            chain(
                s,
                [
                    top
                    + d * k * (0.4 + 0.9 * t)
                    + vec(0, -k * 0.8 - 0.10 * np.sin(2.2 * t) + 0.05 * t, 0)
                    for t in np.linspace(0, 1, 6)
                ],
                0.020,
                0.008,
                "petal",
                f"petal{i}{a}",
            )
    for way, spot in spin(6, 0.15, 20):
        chain(
            s,
            [
                vec(spot[0] * (1 + 1.1 * t), 0.05 + 0.13 * np.sin(2.6 * t), spot[2] * (1 + 1.1 * t))
                for t in np.linspace(0, 1, 8)
            ],
            0.026,
            0.009,
            "main",
            f"frond{way:.0f}",
        )
    return {"main": "#6a3fa8", "glow": "#5affc0", "petal": "#ff5ab0", "soil": "#4a3a58"}


def alien_egg(s: Scene, r: random.Random) -> Colours:
    lathe(s, [(0, 0.13), (0.06, 0.20), (0.22, 0.235), (0.40, 0.175), (0.50, 0.090)], "main", "egg")
    for a in (0, 90, 180, 270):  # it opens in four flaps
        f = rot_y(a + 45)
        chain(
            s,
            [
                vec(0, 0.49 + 0.10 * np.sin(1.9 * t), 0) + f @ vec(0, 0, 0.05 + 0.13 * t)
                for t in np.linspace(0, 1, 7)
            ],
            0.055,
            0.020,
            "main",
            f"flap{a}",
        )
    s.ellipsoid(vec(0, 0.510, 0), (0.078, 0.030, 0.078), "glow", "body", group="inside")
    for a in range(0, 360, 36):
        spots = [
            rot_y(a)
            @ vec(
                0.014 * np.sin(9 * y),
                y,
                float(np.interp(y, [0.0, 0.06, 0.22, 0.40, 0.5], [0.13, 0.20, 0.235, 0.175, 0.09]))
                + 0.004,
            )
            for y in np.linspace(0.03, 0.42, 12)
        ]
        chain(s, spots, 0.018, 0.009, "vein", f"vein{a}")
    for x, y in ((-0.06, 0.24), (0.09, 0.32), (0.02, 0.15)):
        blob(s, x, y, 0.222 - 0.2 * abs(y - 0.22), (0.030, 0.038, 0.014), "glow", f"spot{x}")
    ring_flat(s, 0.21, 0.018, 0.050, "slime", "slime")
    return {"main": "#6f7a4a", "vein": "#46502f", "glow": "#c8ff5a", "slime": "#9ad83a"}


# --- doors, tills and buildings ---------------------------------------------------------------------
def iron_bars(s: Scene, r: random.Random) -> Colours:
    for x in np.linspace(-0.30, 0.30, 7):
        rod(s, (x, 0.02, 0), (x, 0.72, 0), 0.021, "main", f"bar{x:.2f}")
        s.tube(vec(x, 0.72, 0), vec(x, 0.82, 0), 0.030, 0.003, "main", "body", f"tip{x:.2f}")
    for y in (0.10, 0.40, 0.66):
        box(s, 0, y, 0, (0.350, 0.024, 0.026), "dark", f"rail{y}")
        for x in np.linspace(-0.30, 0.30, 7):
            blob(s, x, y, 0.030, (0.014, 0.014, 0.008), "metal", f"rivet{y}{x:.2f}")
    return {"main": "#7d8598", "dark": "#565e72"}


def turnstile(s: Scene, r: random.Random) -> Colours:
    box(s, -0.13, 0.260, 0, (0.095, 0.260, 0.240), "main", "case")
    box(s, -0.13, 0.530, 0, (0.105, 0.016, 0.250), "dark", "lid")
    box(s, -0.13, 0.390, 0.244, (0.060, 0.045, 0.006), "outline", "reader")
    blob(s, -0.13, 0.390, 0.254, (0.022, 0.022, 0.006), "green", "light")
    s.ellipsoid(vec(-0.020, 0.420, 0.05), (0.036, 0.074, 0.074), "dark", "body", group="hub")
    for a in (0, 120, 240):
        d = rot_x(a) @ vec(0, 0.055, 0)
        s.tube(
            vec(0.0, 0.420, 0.05) + d * 0.5,
            vec(0.24, 0.420, 0.05) + d * 4.4,
            0.023,
            0.023,
            "metal",
            "body",
            f"arm{a}",
        )
    hazard(s, 0.050, 0.244, 0.075, "hazard")
    return {"main": "#9aa4b8", "dark": "#545c70", "green": "#4af07a"}


def cash_register(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.075, 0.03, (0.260, 0.075, 0.220), "main", "drawer")
    box(s, 0, 0.080, 0.254, (0.235, 0.050, 0.008), "dark", "front")
    blob(s, 0, 0.080, 0.268, (0.034, 0.016, 0.012), "gold", "lock")
    box(s, 0, 0.215, -0.06, (0.235, 0.070, 0.130), "main", "case")
    f = rot_x(30)
    s.box(vec(0, 0.225, 0.095), (0.225, 0.016, 0.110), "dark", "body", f, "board")
    for i, x in enumerate(np.linspace(-0.165, 0.165, 6).tolist()):
        for k in range(4):
            s.box(
                vec(0, 0.225, 0.095) + f @ vec(x, 0.022, -0.070 + 0.047 * k),
                (0.021, 0.012, 0.016),
                "eye_white" if i < 4 else ("green", "red")[i - 4],
                "body",
                f,
                f"key{i}{k}",
            )
    rod(s, (0.10, 0.28, -0.12), (0.10, 0.42, -0.12), 0.026, "dark", "post")
    box(s, 0.06, 0.470, -0.11, (0.150, 0.056, 0.030), "main", "display")
    box(s, 0.06, 0.470, -0.077, (0.128, 0.036, 0.004), "outline", "screen")
    for x in (0.0, 0.05, 0.10, 0.15):
        box(s, x, 0.470, -0.070, (0.014, 0.024, 0.003), "green", f"digit{x}")
    box(s, -0.14, 0.360, -0.10, (0.062, 0.080, 0.006), "eye_white", "receipt", rot_x(-14))
    return {"main": "#c8ccd8", "dark": "#5c6278", "green": "#4ae06a", "red": "#e8483f"}


def pool_table(s: Scene, r: random.Random) -> Colours:
    for x in (-0.24, 0.24):
        for z in (-0.40, 0.40):
            s.tube(vec(x, 0.0, z), vec(x, 0.18, z), 0.030, 0.048, "wood", "body", f"leg{x}{z}")
    box(s, 0, 0.215, 0, (0.290, 0.045, 0.460), "wood", "frame")
    box(s, 0, 0.262, 0, (0.235, 0.004, 0.405), "main", "cloth")
    for x in (-0.262, 0.262):
        box(s, x, 0.276, 0, (0.028, 0.018, 0.460), "wood", f"side{x}")
    for z in (-0.432, 0.432):
        box(s, 0, 0.276, z, (0.290, 0.018, 0.028), "wood", f"end{z}")
    for x in (-0.240, 0.240):
        for z in (-0.410, 0.0, 0.410):
            blob(s, x, 0.288, z, (0.036, 0.012, 0.036), "outline", f"pocket{x}{z}")
    balls = [
        (0.0, -0.17),
        (-0.030, -0.225),
        (0.030, -0.225),
        (-0.060, -0.28),
        (0.0, -0.28),
        (0.060, -0.28),
        (0.02, 0.22),
    ]
    for i, (x, z) in enumerate(balls):
        mat = ("gold", "sky", "red", "violet", "outline", "flame", "eye_white")[i]
        blob(s, x, 0.292, z, (0.028,) * 3, mat, f"ball{i}")
    s.tube(vec(0.05, 0.300, 0.27), vec(0.17, 0.360, 0.56), 0.008, 0.014, "cue", "body", "cue")
    return {
        "main": "#2f9a58",
        "wood": "#8a4a28",
        "cue": "#e8c890",
        "sky": "#3f7fe0",
        "red": "#d8283a",
        "violet": "#7a3fb8",
    }


def toy_bricks(s: Scene, r: random.Random) -> Colours:
    for x, y, z, half, mat in (
        (-0.13, 0.065, 0.05, 0.20, "main"),
        (0.22, 0.065, 0.02, 0.10, "sky"),
        (0.02, 0.205, 0.03, 0.20, "gold"),
        (-0.06, 0.345, 0.03, 0.10, "green"),
    ):
        box(s, x, y, z, (half - 0.004, 0.064, 0.098), mat, f"brick{y}{x}")
        for dx in np.arange(-half + 0.05, half, 0.10):
            for dz in (-0.05, 0.05):
                for dy in (0.070, 0.082):
                    s.ellipsoid(
                        vec(x + dx, y + dy, z + dz),
                        (0.031, 0.012, 0.031),
                        mat,
                        "body",
                        group=f"stud{y}{x}{dx:.2f}{dz}",
                    )
    return {"main": "#d8323a", "sky": "#3f86e0", "green": "#3fb050"}


def apartment_block(s: Scene, r: random.Random) -> Colours:
    box(s, 0, 0.470, 0, (0.230, 0.430, 0.170), "main", "tower")
    box(s, 0, 0.055, 0, (0.260, 0.055, 0.200), "dark", "foot")
    box(s, 0, 0.910, 0, (0.245, 0.018, 0.185), "dark", "roof")
    for i, y in enumerate(np.linspace(0.19, 0.83, 7)):
        for x in (-0.150, 0.0, 0.150):
            box(
                s,
                x,
                y,
                0.172,
                (0.046, 0.030, 0.006),
                "lamp" if r.random() > 0.55 else "glass",
                f"pane{i}{x}",
            )
        for x in (-0.150, 0.150):
            box(s, x, y - 0.038, 0.192, (0.062, 0.009, 0.026), "dark", f"balcony{i}{x}")
            box(s, x, y - 0.020, 0.216, (0.062, 0.014, 0.004), "eye_white", f"guard{i}{x}")
        for sign in (-1, 1):
            for z in (-0.09, 0.05):
                box(
                    s,
                    sign * 0.232,
                    y,
                    z,
                    (0.005, 0.030, 0.034),
                    "lamp" if r.random() > 0.6 else "glass",
                    f"side{sign}{i}{z}",
                )
    box(s, 0, 0.055, 0.204, (0.050, 0.050, 0.006), "glass", "door")
    box(s, 0, 0.118, 0.225, (0.085, 0.010, 0.034), "band", "awning")
    box(s, -0.11, 0.965, -0.04, (0.060, 0.045, 0.050), "dark", "hut")
    s.tube(vec(0.10, 0.93, 0), vec(0.10, 1.02, 0), 0.055, 0.055, "band", "body", "tank")
    return {
        "main": "#d8a888",
        "dark": "#8a6a62",
        "glass": "#4a6a94",
        "lamp": "#ffe08a",
        "band": "#c8583f",
    }


OUTPOST: list[tuple[str, str, float, Builder]] = [
    (
        "reactor",
        r"\breator(?:es)?\b(?! nuclear)|nucleos? de energia|\breactors?\b|power core",
        0,
        reactor,
    ),
    ("generator", r"\bgerador(?:es)?\b|\bgenerators?\b", 26, generator),
    (
        "control_console",
        r"consoles? de (?:comando|controle)|mesas? de controle|control console|command console",
        20,
        control_console,
    ),
    ("hologram", r"\bhologramas?\b|\bholograms?\b", 0, hologram),
    (
        "force_field",
        r"campos? de (?:forca|energia)|barreiras? de energia|force ?field|energy barrier",
        20,
        force_field,
    ),
    ("robot_arm", r"bracos? (?:mecanico|robotico|robo)s?(?! d[eo] )|robot(?:ic)? arm", 0, robot_arm),
    (
        "cryo_tube",
        r"tubos? de (?:criogenia|clonagem|estase)|tanques? de (?:clonagem|clone)|cryo ?(?:tube|tank)|"
        r"clone tank",
        0,
        cryo_tube,
    ),
    (
        "escape_pod",
        r"capsulas? (?:de (?:escape|fuga|pouso)|espacia(?:l|is))|escape pod|space capsule",
        18,
        escape_pod,
    ),
    ("teleporter", r"tele(?:trans)?porta\w*|\bteleport\w*", 0, teleporter),
    (
        "plastic_charge",
        r"\bc-?4\b|explosivos? plasticos?|bombas? relogio|time bomb|plastic explosive",
        20,
        plastic_charge,
    ),
    ("detonator", r"\bdetonador(?:es)?\b|\bdetonators?\b", 26, detonator),
    (
        "keycard",
        r"cart(?:ao|oes) (?:de (?:acesso|credito|seguranca|identificacao)|magnetico)|\bcrachas?\b|"
        r"key ?card|access card|credit card",
        14,
        keycard,
    ),
    ("prism", r"\bprismas?\b|\bprisms?\b", 0, prism),
    (
        "save_point",
        r"(?:pontos?|cristal|cristais) de (?:salvamento|salvar)|save (?:point|crystal)",
        0,
        save_point,
    ),
    ("checkpoint", r"\bcheck ?points?\b|pontos? de controle", 0, checkpoint),
    (
        "carnivorous_plant",
        r"plantas? carnivoras?|dioneia|(?:carnivorous|piranha) plant|venus fly ?trap",
        14,
        carnivorous_plant,
    ),
    ("alien_egg", r"ovos? (?:de )?(?:alienigena|alien|extraterrestre)s?|alien eggs?", 0, alien_egg),
    (
        "alien_plant",
        r"(?:plantas?|flor(?:es)?) (?:alienigena|extraterrestre)s?|alien (?:plant|flower)",
        0,
        alien_plant,
    ),
    (
        "iron_bars",
        r"grades? de (?:ferro|prisao|cadeia|cela)|\bgrades?\b(?! de)|iron bars|prison bars",
        20,
        iron_bars,
    ),
    ("turnstile", r"\bcatracas?\b|\bturnstiles?\b", 24, turnstile),
    ("cash_register", r"caixas? registradoras?|cash register", 24, cash_register),
    ("pool_table", r"mesas? de (?:sinuca|bilhar)|\bsinuca\b|(?:pool|billiard) table", 56, pool_table),
    (
        "toy_bricks",
        r"(?:tijolos?|blocos?|pecas?) de (?:lego|montar|brinquedo)|\blegos?\b|toy (?:bricks|blocks)",
        24,
        toy_bricks,
    ),
    (
        "apartment_block",
        r"predios? (?:residencia(?:l|is)|de apartamentos?)|\bapartamentos?\b|"
        r"apartment (?:block|building)",
        26,
        apartment_block,
    ),
]
