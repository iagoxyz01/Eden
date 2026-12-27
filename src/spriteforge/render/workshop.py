"""Musical instruments, tools, sewing, cleaning, and what lies on a desk.

Each builder faces +z. ``WORKSHOP`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.goods import loop
from spriteforge.render.kitchen import lathe
from spriteforge.render.landmarks import Builder, Colours
from spriteforge.render.oddments import chain
from spriteforge.render.raster import Scene, rot_x, rot_y, rot_z, vec


# --- instruments ------------------------------------------------------------------------------------
def violin(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-32), vec(-0.08, 0.30, 0)
    for y, w, h in ((-0.10, 0.150, 0.135), (0.10, 0.120, 0.110), (0, 0.090, 0.10)):
        s.ellipsoid(c + f @ vec(0, y, 0), (w, h, 0.052), "main", "body", f, "case")
    s.tube(c + f @ vec(0, 0.14, 0.030), c + f @ vec(0, 0.50, 0.020), 0.024, 0.020, "outline", "body",
           "neck")
    s.ellipsoid(c + f @ vec(0, 0.535, 0.015), (0.034, 0.044, 0.030), "main", "body", f, "scroll")
    for sign in (-1, 1):
        s.tube(c + f @ vec(sign * 0.055, 0.035, 0.050), c + f @ vec(sign * 0.060, -0.050, 0.050), 0.009,
               0.009, "outline", "body", f"hole{sign}")
        s.ellipsoid(c + f @ vec(sign * 0.045, 0.49, 0.015), (0.024, 0.012, 0.012), "outline", "body", f,
                    f"peg{sign}")
        s.tube(c + f @ vec(sign * 0.008, -0.17, 0.062), c + f @ vec(sign * 0.008, 0.48, 0.046), 0.004,
               0.004, "eye_white", "body", "strings")
    s.box(c + f @ vec(0, -0.045, 0.056), (0.040, 0.010, 0.014), "bone", "body", f, "bridge")
    s.tube(vec(0.10, 0.03, 0.08), vec(0.37, 0.62, 0.08), 0.012, 0.010, "wood", "bow", "bow")
    s.tube(vec(0.135, 0.03, 0.08), vec(0.39, 0.60, 0.08), 0.006, 0.006, "eye_white", "bow", "hair")
    return {"main": "#b0602a"}


def drum_kit(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(0, 0.24, -0.09), vec(0, 0.24, 0.10), 0.23, 0.23, "main", "body", "bass")
    s.ellipsoid(vec(0, 0.24, 0.11), (0.205, 0.205, 0.014), "eye_white", "body", group="skin")
    s.ellipsoid(vec(0, 0.24, 0.122), (0.070, 0.070, 0.008), "gold", "body", group="mark")
    loop(s, vec(0, 0.24, 0.105), 0.225, 0.015, "metal", "rim")
    for x, y, z, w, h in ((-0.12, 0.50, 0.02, 0.105, 0.075), (0.12, 0.50, 0.02, 0.105, 0.075),
                          (-0.33, 0.27, 0.10, 0.120, 0.060), (0.34, 0.20, 0.08, 0.140, 0.130)):
        lathe(s, [(-h, w), (h, w)], "main", f"drum{x}", vec(x, y, z))
        s.ellipsoid(vec(x, y + h, z), (w * 1.05, 0.018, w * 1.05), "eye_white", "body", group=f"skin{x}")
        if y < 0.4:
            for a in (0, 120, 240):
                s.tube(vec(x, y - h, z), vec(x, 0, z) + rot_y(a) @ vec(0, 0, w), 0.011, 0.011, "metal",
                       "legs", f"leg{x}{a}")
    for x, y in ((-0.36, 0.66), (0.36, 0.70)):
        s.tube(vec(x, 0, -0.10), vec(x, y, -0.10), 0.012, 0.010, "metal", "legs", f"stand{x}")
        s.ellipsoid(vec(x, y, -0.10), (0.170, 0.014, 0.170), "gold", "body", rot_z(-14 if x > 0 else 14),
                    f"cymbal{x}")
    return {"main": "#c8302e"}


def flute(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-52), vec(0, 0.30, 0)
    s.tube(c + f @ vec(0, -0.44, 0), c + f @ vec(0, 0.44, 0), 0.044, 0.044, "main", "body", "tube")
    for y in (-0.42, -0.14, 0.30, 0.42):
        s.tube(c + f @ vec(0, y - 0.014, 0), c + f @ vec(0, y + 0.014, 0), 0.053, 0.053, "gold", "body",
               f"ring{y}")
    for y in (-0.34, -0.27, -0.20, -0.06, 0.01, 0.08):
        s.ellipsoid(c + f @ vec(0, y, 0.040), (0.021, 0.021, 0.014), "outline", "body", f, f"hole{y}")
    s.ellipsoid(c + f @ vec(0, 0.36, 0.040), (0.026, 0.034, 0.018), "outline", "body", f, "lip")
    return {"main": "#c08a4a"}


def accordion(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.box(vec(sign * 0.29, 0.30, 0), (0.085, 0.25, 0.13), "main", "body", rot_z(sign * -5),
              f"end{sign}")
    for i, x in enumerate(np.linspace(-0.19, 0.19, 13)):
        s.box(vec(x, 0.30 - 0.9 * x * x + 0.02, 0), (0.016, 0.215 if i % 2 else 0.190,
              0.115 if i % 2 else 0.09), "cape" if i % 2 else "outline", "body", group=f"fold{i % 2}")
    for i, y in enumerate(np.linspace(0.10, 0.50, 9)):
        s.box(vec(0.315, y, 0.136), (0.050, 0.019, 0.012), "eye_white", "body", rot_z(-5), f"key{i}")
        if i % 3 != 2 and i < 8:
            s.box(vec(0.293, y + 0.025, 0.148), (0.028, 0.009, 0.010), "outline", "body", rot_z(-5),
                  "sharp")
    for i in range(3):
        for k in range(5):
            s.ellipsoid(vec(-0.335 + 0.042 * i, 0.14 + 0.080 * k, 0.136), (0.014, 0.014, 0.010),
                        "eye_white", "body", group=f"b{i}{k}")
    for sign in (-1, 1):
        s.box(vec(sign * 0.29, 0.555, 0), (0.090, 0.012, 0.135), "gold", "body", rot_z(sign * -5),
              f"trim{sign}")
    return {"main": "#b8282e", "cape": "#e8c890"}


def tambourine(s: Scene, r: random.Random) -> Colours:
    f, c = rot_x(-24), vec(0, 0.34, 0)
    s.ellipsoid(c, (0.30, 0.30, 0.020), "bone", "body", f, "skin")
    for z in (-0.045, -0.015, 0.015):
        loop(s, c + f @ vec(0, 0, z), 0.305, 0.026, "main", "hoop", f)
    for k in range(6):
        at = c + f @ (rot_z(60 * k + 30) @ vec(0, 0.325, 0))
        for z in (-0.03, 0.01):
            s.ellipsoid(at + f @ vec(0, 0, z), (0.050, 0.050, 0.012), "gold", "body", f, f"jingle{k}{z}")
    s.ellipsoid(c + f @ vec(0, 0, 0.020), (0.110, 0.110, 0.008), "eye_white", "body", f, "shine")
    return {"main": "#a8502a"}


def berimbau(s: Scene, r: random.Random) -> Colours:
    spots = [vec(-0.22 + 0.24 * np.sin(np.pi * t), 0.02 + 0.92 * t, 0) for t in np.linspace(0, 1, 16)]
    chain(s, spots, 0.026, 0.018, "main", "bow")
    s.tube(spots[0], spots[-1], 0.007, 0.007, "metal", "body", "wire")
    for t, mat in ((2, "cape"), (13, "cape"), (8, "gold")):
        s.ellipsoid(spots[t], (0.034, 0.028, 0.034), mat, "body", group=f"band{t}")
    c = vec(0.10, 0.27, 0.06)
    s.ellipsoid(c, (0.125, 0.125, 0.115), "gourd", "body", group="gourd")
    s.ellipsoid(c + vec(0.075, 0, 0.060), (0.075, 0.095, 0.060), "outline", "body", rot_y(50), "mouth")
    s.tube(vec(0.20, 0.42, 0.10), vec(0.38, 0.72, 0.10), 0.013, 0.010, "wood", "body", "stick")
    return {"main": "#a8703a", "gourd": "#d89a4a", "cape": "#d8403a"}


def harp(s: Scene, r: random.Random) -> Colours:
    s.box(vec(-0.02, 0.035, 0), (0.21, 0.035, 0.11), "main", "body", group="foot")
    s.tube(vec(-0.20, 0.06, 0), vec(-0.22, 0.86, 0), 0.036, 0.030, "main", "body", "pillar")
    chain(s, [vec(0.18, 0.06, 0), vec(0.27, 0.36, 0), vec(0.30, 0.66, 0)], 0.080, 0.036, "main", "box")
    neck = [vec(-0.22, 0.88, 0), vec(-0.10, 0.90, 0), vec(0.04, 0.78, 0), vec(0.18, 0.70, 0),
            vec(0.30, 0.68, 0)]
    chain(s, neck, 0.044, 0.034, "main", "neck")
    for i, x in enumerate(np.linspace(-0.15, 0.22, 9)):
        top = float(np.interp(x, [p[0] for p in neck], [p[1] for p in neck]))
        low = 0.08 if x < 0.16 else 0.08 + 2.6 * (x - 0.16)
        s.tube(vec(x, top, 0.02), vec(x, low, 0.02), 0.006, 0.006, "cape" if i % 4 == 0 else "eye_white",
               "strings", f"string{i}")
    s.ellipsoid(vec(-0.25, 0.92, 0), (0.060, 0.060, 0.044), "main", "body", group="curl")
    return {"main": "#e0ac35", "cape": "#d8403a"}


def microphone(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-40), vec(0, 0.36, 0)
    s.tube(c + f @ vec(0, -0.42, 0), c + f @ vec(0, 0.14, 0), 0.044, 0.070, "main", "body", "grip")
    s.tube(c + f @ vec(0, 0.13, 0), c + f @ vec(0, 0.18, 0), 0.090, 0.098, "gold", "body", "ring")
    s.ellipsoid(c + f @ vec(0, 0.30, 0), (0.145, 0.150, 0.145), "metal", "body", f, "ball")
    for k in range(5):
        s.ellipsoid(c + f @ vec(0, 0.22 + 0.045 * k, 0),
                    (0.147 * (1 - ((0.22 + 0.045 * k - 0.30) / 0.17) ** 2) ** 0.5 + 0.004, 0.006, 0.149),
                    "gunmetal", "body", f, "mesh")
    s.box(c + f @ vec(0, -0.03, 0.058), (0.016, 0.034, 0.008), "flame", "body", f, "switch")
    return {"main": "#3b3f52", "metal": "#b4becc"}


def headphones(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 34):
        a = np.pi * (-0.05 + 1.10 * t)
        s.ellipsoid(vec(0.265 * np.cos(a), 0.34 + 0.28 * np.sin(a), 0), (0.030, 0.030, 0.046), "main",
                    "body", group="band")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.270, 0.24, 0.01), (0.062, 0.145, 0.125), "main", "body",
                    group=f"cup{sign}")
        s.ellipsoid(vec(sign * 0.205, 0.24, 0.01), (0.048, 0.130, 0.115), "outline", "body",
                    group=f"pad{sign}")
        s.ellipsoid(vec(sign * 0.312, 0.24, 0.03), (0.026, 0.066, 0.060), "glow", "body",
                    group=f"dot{sign}")
    return {"main": "#d8403a", "glow": "#ffd06a"}


# --- tools ------------------------------------------------------------------------------------------
def brick(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.13, 0), (0.33, 0.13, 0.17), "main", "body", group="brick")
    for x in (-0.19, 0, 0.19):
        s.ellipsoid(vec(x, 0.262, 0), (0.060, 0.008, 0.062), "outline", "body", group=f"hole{x}")
    return {"main": "#c0562f"}


def handsaw(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(28), vec(0, 0.32, 0)
    for t in np.linspace(0, 1, 40):
        w = 0.115 - 0.060 * t
        s.box(c + f @ vec(-0.16 + 0.56 * t, 0.045 - (0.115 - w), 0), (0.010, w, 0.010), "metal",
              "body", f, "blade")
    for i, x in enumerate(np.linspace(-0.14, 0.38, 14)):
        low = 0.045 - 0.115 + 0.0 * i
        s.box(c + f @ vec(x, low, 0), (0.014, 0.014, 0.010), "metal", "body", f @ rot_z(45), "teeth")
    loop(s, c + f @ vec(-0.265, 0.02, 0), 0.090, 0.040, "main", "grip", f)
    s.box(c + f @ vec(-0.165, 0.02, 0), (0.030, 0.105, 0.030), "main", "body", f, "grip")
    return {"main": "#b8662e", "metal": "#c0cad8"}


def drill(s: Scene, r: random.Random) -> Colours:
    s.tube(vec(-0.22, 0.46, 0), vec(0.08, 0.46, 0), 0.105, 0.098, "main", "body", "motor")
    s.tube(vec(0.08, 0.46, 0), vec(0.17, 0.46, 0), 0.075, 0.048, "gunmetal", "body", "chuck")
    s.tube(vec(0.17, 0.46, 0), vec(0.42, 0.46, 0), 0.019, 0.006, "metal", "body", "bit")
    for x in (0.21, 0.26, 0.31, 0.36):
        s.ellipsoid(vec(x, 0.46, 0), (0.008, 0.024, 0.022), "metal", "body", rot_z(24), f"twist{x}")
    s.tube(vec(-0.13, 0.42, 0), vec(-0.18, 0.14, 0), 0.062, 0.058, "main", "body", "grip")
    s.box(vec(-0.085, 0.31, 0), (0.024, 0.042, 0.030), "flame", "body", group="trigger")
    s.box(vec(-0.16, 0.085, 0), (0.125, 0.062, 0.082), "gunmetal", "body", group="battery")
    for x in (-0.20, -0.15, -0.10):
        s.box(vec(x, 0.47, 0.100), (0.012, 0.040, 0.008), "outline", "body", group=f"vent{x}")
    return {"main": "#f0b429"}


def shovel(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-140), vec(0, 0.42, 0)
    s.tube(c + f @ vec(0, -0.38, 0), c + f @ vec(0, 0.14, 0), 0.024, 0.024, "wood", "body", "shaft")
    s.tube(c + f @ vec(-0.080, -0.40, 0), c + f @ vec(0.080, -0.40, 0), 0.026, 0.026, "wood", "body",
           "grip")
    for t in np.linspace(0, 1, 18):
        w = 0.125 * (1 - max(0.0, (t - 0.40) / 0.62) ** 2) ** 0.5
        s.box(c + f @ vec(0, 0.13 + 0.31 * t, 0), (w, 0.012, 0.018), "main", "body", f, "blade")
    s.tube(c + f @ vec(0, 0.08, 0.012), c + f @ vec(0, 0.30, 0.012), 0.032, 0.012, "main", "body",
           "socket")
    return {"main": "#98a2b4"}


def wheelbarrow(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.105, 0.33), (0.034, 0.105, 0.105), "tyre", "wheels", group="wheel")
    s.ellipsoid(vec(0, 0.105, 0.33), (0.042, 0.050, 0.050), "metal", "wheels", group="hub")
    for t in np.linspace(0, 1, 12):
        s.box(vec(0, 0.17 + 0.19 * t, 0.04 + 0.03 * t), (0.13 + 0.09 * t, 0.012, 0.18 + 0.09 * t),
              "main", "body", group="tray")
    s.box(vec(0, 0.372, 0.07), (0.185, 0.012, 0.235), "soil", "body", group="load")
    s.ellipsoid(vec(0, 0.385, 0.07), (0.165, 0.070, 0.200), "soil", "body", group="load")
    for sign in (-1, 1):
        s.tube(vec(sign * 0.045, 0.105, 0.33), vec(sign * 0.17, 0.30, -0.42), 0.018, 0.018, "wood",
               "frame", f"arm{sign}")
        s.tube(vec(sign * 0.13, 0.20, -0.14), vec(sign * 0.15, 0.0, -0.18), 0.017, 0.015, "metal",
               "frame", f"leg{sign}")
        s.tube(vec(sign * 0.158, 0.283, -0.36), vec(sign * 0.172, 0.303, -0.44), 0.027, 0.027, "outline",
               "frame", f"grip{sign}")
    return {"main": "#3f9a5a", "soil": "#7a4e30"}


def cement_mixer(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.21, 0.085, -0.16), (0.030, 0.085, 0.085), "tyre", "wheels",
                    group=f"wheel{sign}")
        s.tube(vec(sign * 0.18, 0.085, -0.16), vec(sign * 0.20, 0.40, 0), 0.020, 0.020, "gunmetal",
               "frame", f"a{sign}")
        s.tube(vec(sign * 0.18, 0.0, 0.20), vec(sign * 0.20, 0.40, 0), 0.020, 0.020, "gunmetal", "frame",
               f"b{sign}")
    f, c = rot_x(38), vec(0, 0.42, 0)
    lathe(s, [(-0.22, 0.12), (-0.12, 0.225), (0.04, 0.235), (0.24, 0.125)], "main", "drum", c, f)
    s.ellipsoid(c + f @ vec(0, -0.03, 0), (0.246, 0.020, 0.246), "gunmetal", "body", f, "gear")
    s.ellipsoid(c + f @ vec(0, 0.250, 0), (0.138, 0.016, 0.138), "main", "body", f, "lip")
    s.ellipsoid(c + f @ vec(0, 0.262, 0), (0.108, 0.012, 0.108), "outline", "body", f, "mouth")
    s.ellipsoid(c + f @ vec(0, 0.268, 0.045), (0.066, 0.012, 0.050), "stone", "body", f, "cement")
    return {"main": "#f0852a", "stone": "#a8aebe"}


def scissors(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.36, 0)
    for sign in (-1, 1):
        f = rot_z(sign * 20)
        for t in np.linspace(0, 1, 20):
            s.box(c + f @ vec(sign * 0.012, 0.40 * t, sign * 0.012), (0.042 * (1 - 0.85 * t ** 2),
                  0.014, 0.012), "metal", "body", f, f"blade{sign}")
        s.tube(c, c + f @ vec(sign * 0.02, -0.14, 0), 0.034, 0.030, "main", "body", f"arm{sign}")
        for a in np.linspace(0, 2 * np.pi, 26):
            s.ellipsoid(c + f @ vec(sign * 0.035 + 0.075 * np.sin(a), -0.225 + 0.098 * np.cos(a), 0),
                        (0.028,) * 3, "main", "body", group=f"ring{sign}")
    s.ellipsoid(c + vec(0, 0, 0.030), (0.026, 0.026, 0.014), "gold", "body", group="pin")
    return {"main": "#d8403a", "metal": "#c8d2de"}


def needle(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-45), vec(0, 0.38, 0)
    s.tube(c + f @ vec(0, -0.46, 0), c + f @ vec(0, 0.34, 0), 0.006, 0.026, "metal", "body", "shaft")
    for sign in (-1, 1):
        s.tube(c + f @ vec(sign * 0.018, 0.33, 0), c + f @ vec(sign * 0.018, 0.44, 0), 0.014, 0.014,
               "metal", "body", "eye")
    s.ellipsoid(c + f @ vec(0, 0.45, 0), (0.030, 0.018, 0.016), "metal", "body", f, "eye")
    spots = [c + f @ vec(0, 0.39, 0)]
    for t in np.linspace(0, 1, 16):
        spots.append(vec(0.24 - 0.42 * t + 0.02, 0.62 - 0.40 * t + 0.10 * np.sin(9 * t), 0.05))
    chain(s, spots, 0.013, 0.013, "main", "thread")
    return {"main": "#d8403a", "metal": "#c8d2de"}


def yarn(s: Scene, r: random.Random) -> Colours:
    c = vec(-0.03, 0.26, 0)
    s.ellipsoid(c, (0.245,) * 3, "main", "body", group="ball")
    for i, f in enumerate((rot_z(30), rot_z(-40) @ rot_x(20), rot_x(75), rot_y(60) @ rot_z(10))):
        for k in (-0.07, 0, 0.07):
            w = (0.252 ** 2 - k * k) ** 0.5
            for a in range(0, 360, 12):
                s.ellipsoid(c + f @ vec(w * np.cos(np.radians(a)), w * np.sin(np.radians(a)), k),
                            (0.016,) * 3, "main" if (i + round(k * 100)) % 2 else "dark", "body",
                            group=f"wrap{i}{k}")
    chain(s, [vec(0.17, 0.12, 0.10), vec(0.28, 0.02, 0.15), vec(0.38, 0.03, 0.10), vec(0.44, 0.02,
          0.18)], 0.016, 0.014, "main", "tail")
    for sign in (-1, 1):
        s.tube(vec(sign * 0.02, 0.34, -0.12), vec(sign * 0.26, 0.68, -0.12), 0.014, 0.012, "wood",
               "needles", f"needle{sign}")
        s.ellipsoid(vec(sign * 0.265, 0.69, -0.12), (0.026,) * 3, "gold", "needles", group=f"knob{sign}")
    return {"main": "#e86a9a", "dark": "#b8406f"}


def vacuum(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(-0.16, 0.17, 0), (0.200, 0.155, 0.150), "main", "body", group="case")
    s.box(vec(-0.16, 0.30, 0), (0.070, 0.020, 0.024), "gunmetal", "body", group="grip")
    for sign in (-1, 1):
        s.ellipsoid(vec(-0.25, 0.085, sign * 0.140), (0.085, 0.085, 0.026), "tyre", "body",
                    group=f"wheel{sign}")
    s.ellipsoid(vec(-0.10, 0.19, 0.142), (0.052, 0.052, 0.014), "eye_white", "body", group="dial")
    chain(s, [vec(0.02, 0.20, 0), vec(0.10, 0.34, 0.02), vec(0.05, 0.56, 0.03), vec(0.14, 0.72, 0.03),
              vec(0.22, 0.66, 0.03)], 0.032, 0.030, "gunmetal", "hose")
    s.tube(vec(0.21, 0.69, 0.03), vec(0.36, 0.07, 0.05), 0.024, 0.024, "metal", "body", "pipe")
    s.box(vec(0.37, 0.040, 0.07), (0.060, 0.034, 0.130), "main", "body", group="head")
    return {"main": "#d8403a"}


def clothes_iron(s: Scene, r: random.Random) -> Colours:
    for y, mat, k in ((0.020, "metal", 1.0), (0.052, "eye_white", 0.97), (0.10, "main", 0.92),
                      (0.15, "main", 0.80), (0.19, "main", 0.66)):
        for t in np.linspace(0, 1, 22):
            w = 0.155 * k * (1 - t ** 2.2) ** 0.7 + 0.008
            s.box(vec(-0.32 * k + 0.68 * k * t, y, 0), (0.018, 0.024, w), mat, "body", group=f"{mat}{y}")
    chain(s, [vec(-0.18, 0.19, 0), vec(-0.21, 0.33, 0), vec(-0.05, 0.37, 0), vec(0.10, 0.31, 0),
              vec(0.14, 0.18, 0)], 0.036, 0.034, "main", "handle")
    s.ellipsoid(vec(0.02, 0.225, 0), (0.052, 0.022, 0.052), "gold", "body", group="dial")
    chain(s, [vec(-0.22, 0.32, 0), vec(-0.36, 0.38, 0), vec(-0.42, 0.24, 0), vec(-0.46, 0.06, 0)], 0.016,
          0.016, "outline", "cord")
    return {"main": "#3a8ac8"}


# --- the desk ---------------------------------------------------------------------------------------
def tablet(s: Scene, r: random.Random) -> Colours:
    f, c = rot_x(-16), vec(0, 0.29, 0)
    s.box(c, (0.38, 0.27, 0.022), "main", "body", f, "case")
    s.box(c + f @ vec(0, 0, 0.022), (0.335, 0.228, 0.004), "screen", "body", f, "screen")
    for i in range(4):
        for k in range(3):
            mat = ("flame", "gold", "leaf", "glow", "cape")[(i + 2 * k) % 5]
            s.box(c + f @ vec(-0.235 + 0.157 * i, 0.135 - 0.135 * k, 0.030), (0.042, 0.040, 0.004), mat,
                  "body", f, f"app{i}{k}")
    s.ellipsoid(c + f @ vec(0.358, 0, 0.024), (0.011, 0.011, 0.006), "metal", "body", f, "button")
    return {"main": "#2f3346", "screen": "#24407a", "leaf": "#5fc45a", "cape": "#b05ad8"}


def keyboard(s: Scene, r: random.Random) -> Colours:
    f, c = rot_x(14), vec(0, 0.07, 0)
    s.box(c, (0.46, 0.028, 0.185), "main", "body", f, "case")
    for k, z in enumerate((-0.120, -0.045, 0.030)):
        for i in range(11):
            mat = "flame" if (i, k) == (0, 0) else "gold" if i == 10 and k == 1 else "eye_white"
            s.box(c + f @ vec(-0.390 + 0.078 * i, 0.036, z), (0.030, 0.014, 0.027), mat, "body", f,
                  f"key{i}{k}")
    s.box(c + f @ vec(-0.02, 0.036, 0.110), (0.200, 0.014, 0.027), "eye_white", "body", f, "space")
    for x in (-0.33, 0.29, 0.38):
        s.box(c + f @ vec(x, 0.036, 0.110), (0.034, 0.014, 0.027), "metal", "body", f, f"side{x}")
    return {"main": "#3b3f52"}


def computer_mouse(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.075, 0.06), (0.175, 0.125, 0.255), "main", "body", group="shell")
    s.box(vec(0, 0.180, -0.07), (0.006, 0.030, 0.115), "outline", "body", rot_x(-16), "split")
    s.ellipsoid(vec(0, 0.190, -0.055), (0.026, 0.028, 0.052), "flame", "body", rot_x(-14), "wheel")
    s.box(vec(0, 0.170, 0.055), (0.140, 0.034, 0.006), "outline", "body", group="split")
    chain(s, [vec(0, 0.06, -0.19), vec(0.03, 0.05, -0.30), vec(-0.04, 0.05, -0.38), vec(0.02, 0.05,
          -0.48)], 0.017, 0.015, "outline", "cord")
    return {"main": "#dfe4ea"}


def clapperboard(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.24, 0), (0.35, 0.23, 0.022), "main", "body", group="slate")
    for angle, y, z in ((0, 0.505, 0.0), (17, 0.625, 0.0)):
        f = rot_z(angle)
        c = vec(-0.35, y, z) + f @ vec(0.35, 0, 0)
        s.box(c, (0.35, 0.040, 0.026), "main", "body", f, f"bar{angle}")
        for i in range(4):
            s.box(c + f @ vec(-0.255 + 0.175 * i, 0, 0.026), (0.036, 0.040, 0.004), "eye_white",
                  "body", f, f"stripe{angle}")
    s.ellipsoid(vec(-0.32, 0.555, 0.030), (0.030,) * 3, "gold", "body", group="hinge")
    for y in (0.34, 0.20):
        s.box(vec(0, y, 0.024), (0.30, 0.007, 0.004), "eye_white", "body", group="lines")
    for x, y, w in ((-0.18, 0.40, 0.080), (0.13, 0.40, 0.110), (-0.16, 0.27, 0.100), (0.15, 0.27, 0.070),
                    (-0.05, 0.11, 0.180)):
        s.box(vec(x, y, 0.024), (w, 0.014, 0.004), "bone", "body", group="text")
    return {"main": "#2f3346"}


def notebook(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-8), vec(0, 0.39, 0)
    s.box(c + f @ vec(0.012, -0.008, -0.024), (0.265, 0.345, 0.022), "eye_white", "body", f, "pages")
    s.box(c, (0.272, 0.355, 0.014), "main", "body", f, "cover")
    s.box(c + f @ vec(0.03, 0.13, 0.016), (0.150, 0.080, 0.005), "eye_white", "body", f, "label")
    for y in (0.155, 0.110):
        s.box(c + f @ vec(0.03, y, 0.023), (0.110, 0.008, 0.004), "outline", "body", f, "text")
    s.box(c + f @ vec(0.215, 0, 0.016), (0.016, 0.355, 0.006), "cape", "body", f, "band")
    for y in np.linspace(-0.30, 0.30, 9):
        s.ellipsoid(c + f @ vec(-0.275, y, 0), (0.040, 0.013, 0.036), "metal", "body", f, f"wire{y:.2f}")
    return {"main": "#3a8ac8", "cape": "#f0b429"}


def eraser(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(12), vec(0, 0.20, 0)
    s.box(c + f @ vec(-0.17, 0, 0), (0.17, 0.115, 0.130), "main", "body", f, "rubber")
    s.box(c + f @ vec(0.16, 0, 0), (0.17, 0.125, 0.140), "blue", "body", f, "sleeve")
    s.box(c + f @ vec(0.02, 0, 0), (0.028, 0.127, 0.142), "eye_white", "body", f, "stripe")
    for x, z in ((-0.38, 0.12), (-0.30, 0.19), (-0.22, 0.17)):
        s.ellipsoid(vec(x, 0.015, z), (0.030, 0.014, 0.018), "main", "body", group=f"crumb{x}")
    return {"main": "#f08aa4", "blue": "#3a68c4"}


def ruler(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(36), vec(0, 0.36, 0)
    s.box(c, (0.46, 0.085, 0.014), "main", "body", f, "ruler")
    for i, x in enumerate(np.linspace(-0.42, 0.42, 15)):
        h = 0.036 if i % 2 == 0 else 0.020
        s.box(c + f @ vec(x, 0.084 - h, 0.016), (0.007, h, 0.004), "outline", "body", f, "marks")
    s.ellipsoid(c + f @ vec(-0.41, -0.045, 0.014), (0.018, 0.018, 0.008), "outline", "body", f, "hole")
    return {"main": "#f0c04a"}


def calculator(s: Scene, r: random.Random) -> Colours:
    f, c = rot_x(-12), vec(0, 0.38, 0)
    s.box(c, (0.225, 0.36, 0.036), "main", "body", f, "case")
    s.box(c + f @ vec(0, 0.245, 0.038), (0.180, 0.070, 0.006), "screen", "body", f, "screen")
    for x in (0.03, 0.09, 0.145):
        s.box(c + f @ vec(x, 0.245, 0.046), (0.017, 0.040, 0.004), "outline", "body", f, f"digit{x}")
    for i in range(4):
        for k in range(4):
            mat = "flame" if i == 3 else "gold" if k == 3 and i == 2 else "eye_white"
            s.box(c + f @ vec(-0.147 + 0.098 * i, 0.095 - 0.118 * k, 0.042), (0.035, 0.040, 0.014), mat,
                  "body", f, f"key{i}{k}")
    return {"main": "#4a5468", "screen": "#b8d8a0", "flame": "#f08a3a"}


def newspaper(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-7), vec(0, 0.38, 0)
    s.box(c + f @ vec(0.022, -0.016, -0.030), (0.285, 0.350, 0.018), "shade", "body", f, "under")
    s.box(c, (0.285, 0.350, 0.018), "main", "body", f, "page")
    s.box(c + f @ vec(0, 0.275, 0.020), (0.235, 0.034, 0.004), "outline", "body", f, "title")
    s.box(c + f @ vec(0, 0.215, 0.020), (0.245, 0.006, 0.004), "outline", "body", f, "line")
    s.box(c + f @ vec(-0.115, 0.085, 0.020), (0.125, 0.095, 0.004), "photo", "body", f, "photo")
    s.ellipsoid(c + f @ vec(-0.115, 0.095, 0.026), (0.042, 0.046, 0.004), "bone", "body", f, "face")
    s.ellipsoid(c + f @ vec(-0.115, 0.020, 0.026), (0.070, 0.034, 0.004), "bone", "body", f, "bust")
    for x, high in ((-0.115, -0.06), (0.135, 0.17)):
        for y in np.arange(high, -0.31, -0.046):
            s.box(c + f @ vec(x, y, 0.020), (0.105, 0.008, 0.004), "ink", "body", f, "text")
    return {"main": "#e8e6dc", "shade": "#b8b6ac", "photo": "#6a7488", "ink": "#7a7e88"}


WORKSHOP: list[tuple[str, str, float, Builder]] = [
    ("violin", r"\bviolinos?\b|\brabeca|\bviolins?\b", 0, violin),
    ("drum_kit", r"bateria (?:musical|de musica)|drum ?(?:kit|set)", 14, drum_kit),
    ("flute", r"\bflautas?\b|\bflutes?\b|\bocarina", 0, flute),
    ("accordion", r"sanfonas?\b|acordeao|accordion", 16, accordion),
    ("tambourine", r"\bpandeiros?\b|tambourine", 0, tambourine),
    ("berimbau", r"berimbau", 0, berimbau), ("harp", r"\bharpas?\b|\bharps?\b", 0, harp),
    ("microphone", r"\bmicrofones?\b|\bmicrophone", 0, microphone),
    ("headphones", r"fones? de ouvido|\bheadphones?|\bheadset", 18, headphones),
    ("brick", r"^tijolos?\b|^bricks?\b", 28, brick),
    ("handsaw", r"\bserrotes?\b|\bserras?\b|hand ?saw", 0, handsaw),
    ("drill", r"\bfuradeiras?\b|\bdrills?\b", 14, drill),
    ("shovel", r"\bpas?\b(?! d[ea] (?:vento|turbina|helice))|\bshovel|\bspade\b", 0, shovel),
    ("wheelbarrow", r"carrinhos? de mao|wheel ?barrow", 58, wheelbarrow),
    ("cement_mixer", r"betoneira|cement mixer", 26, cement_mixer),
    ("scissors", r"\btesouras?\b|\bscissors", 0, scissors),
    ("needle", r"\bagulhas?\b|\bneedles?\b", 0, needle),
    ("yarn", r"novelos?\b|bolas? de la\b|\byarn", 0, yarn),
    ("vacuum", r"aspirador|vacuum cleaner", 10, vacuum),
    ("clothes_iron", r"ferros? de passar|clothes iron", 16, clothes_iron),
    ("tablet", r"\btablets?\b", 18, tablet), ("keyboard", r"\bteclados?\b|\bkeyboard", 14, keyboard),
    ("computer_mouse", r"mouse (?:de computador|sem fio)|^mouse$|computer mouse", 204, computer_mouse),
    ("clapperboard", r"claquete|clapper ?board", 16, clapperboard),
    ("notebook", r"\bcadernos?\b|\bnotebooks?\b", 16, notebook),
    ("eraser", r"\bborrachas?\b|\beraser", 24, eraser), ("ruler", r"\breguas?\b|\bruler", 0, ruler),
    ("calculator", r"calculadora|calculator", 18, calculator),
    ("newspaper", r"\bjorna(?:l|is)\b|newspaper", 12, newspaper),
]
