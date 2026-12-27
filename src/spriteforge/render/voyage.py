"""What sails and what flies: ships, small boats, aeroplanes and things that hang in the air.

Each builder points towards +z. ``VOYAGE`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random
from itertools import pairwise

import numpy as np

from spriteforge.render.goods import loop
from spriteforge.render.landmarks import Builder, Colours
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

SIDES = (-1, 1)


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


def hull(
    s: Scene,
    half: float,
    long: float,
    high: float,
    mat: str,
    low: str | None = None,
    deck: str = "deck",
    stern: float = 0.75,
    rise: float = 0.0,
    bow: float = 2.2,
) -> None:
    """A ship's body: a sharp bow at +z, a square stern, a deck on top and paint below the water."""
    for t in np.linspace(-1, 1, 33):
        wide = half * (1 - max(float(t), 0.0) ** bow) * (stern + (1 - stern) * min(1.0, (t + 1) * 1.6))
        wide = max(wide, 0.010)
        up = rise * max(float(t), 0.0) ** 2
        for k in range(5):
            f = k / 4
            s.box(
                vec(0, high * (0.10 + 0.80 * f) + up * f, long * float(t) * (0.90 + 0.10 * f)),
                (wide * (0.66 + 0.34 * f), high * 0.13, long / 24),
                low if low and f < 0.3 else mat,
                "hull",
                group="low" if low and f < 0.3 else "hull",
            )
        s.box(
            vec(0, high + up, long * float(t)),
            (wide * 0.90, 0.006, long / 24),
            deck,
            "hull",
            group="deck",
        )


def rail(s: Scene, half: float, back: float, front: float, y: float, mat: str = "eye_white") -> None:
    for sign in SIDES:
        s.tube(
            vec(sign * half, y, back),
            vec(sign * half, y, front),
            0.006,
            0.006,
            mat,
            "body",
            f"rail{sign}",
        )
        for z in np.linspace(back, front, 5):
            s.tube(
                vec(sign * half, y - 0.04, z),
                vec(sign * half, y, z),
                0.005,
                0.005,
                mat,
                "body",
                f"rail{sign}",
            )


def panes(
    s: Scene, half: float, y: float, z: float, long: float, count: int, front: float = 0.0
) -> None:
    """Dark windows on both sides, and on the face of a bridge when ``front`` is given."""
    for sign in SIDES:
        for at in np.linspace(z - long, z + long, count):
            box(
                s,
                sign * half,
                y,
                at,
                (0.004, 0.012, long / count * 0.55),
                "glass",
                f"pane{sign}{at:.2f}",
            )
    if front:
        box(s, 0, y, front, (half * 0.84, 0.013, 0.004), "glass", "front")


# --- ships ------------------------------------------------------------------------------------------
def warship(s: Scene, r: random.Random) -> Colours:
    hull(s, 0.115, 0.50, 0.110, "main", "red", rise=0.045)
    for z, y in ((0.255, 0.140), (-0.300, 0.140), (0.150, 0.180)):
        box(s, 0, y, z, (0.052, 0.026, 0.050), "dark", f"turret{z}", rot_x(0))
        way = 1 if z > 0 else -1
        for x in (-0.022, 0.022):
            s.tube(
                vec(x, y + 0.006, z + 0.04 * way),
                vec(x, y + 0.026, z + 0.165 * way),
                0.011,
                0.010,
                "gunmetal",
                "guns",
                f"gun{z}{x}",
            )
    box(s, 0, 0.150, -0.020, (0.080, 0.040, 0.170), "main", "house")
    box(s, 0, 0.215, 0.045, (0.062, 0.030, 0.062), "main", "bridge")
    panes(s, 0.063, 0.222, 0.045, 0.040, 3, 0.108)
    box(s, 0, 0.265, 0.040, (0.040, 0.022, 0.040), "dark", "tower")
    s.tube(vec(0, 0.28, 0.03), vec(0, 0.44, 0.02), 0.010, 0.006, "gunmetal", "body", "mast")
    s.tube(vec(-0.055, 0.38, 0.025), vec(0.055, 0.38, 0.025), 0.006, 0.006, "gunmetal", "body", "yard")
    s.ellipsoid(vec(0, 0.33, 0.045), (0.046, 0.018, 0.012), "metal", "body", group="radar")
    for z in (-0.065, -0.145):
        s.tube(vec(0, 0.18, z), vec(0, 0.29, z - 0.02), 0.032, 0.029, "main", "body", f"stack{z}")
        s.ellipsoid(vec(0, 0.292, z - 0.02), (0.031, 0.012, 0.031), "outline", "body", group=f"top{z}")
    return {
        "main": "#8d98aa",
        "dark": "#6c7689",
        "red": "#a83a3a",
        "deck": "#a5897a",
        "glass": "#2f3d58",
    }


def aircraft_carrier(s: Scene, r: random.Random) -> Colours:
    hull(s, 0.110, 0.50, 0.110, "main", "red", stern=0.9, bow=3)
    box(s, 0, 0.135, 0, (0.175, 0.014, 0.480), "runway", "runway")
    box(s, 0, 0.122, 0, (0.182, 0.010, 0.486), "main", "edge")
    box(s, 0, 0.151, 0.02, (0.006, 0.002, 0.430), "eye_white", "line")
    for z in np.linspace(-0.42, 0.42, 8):
        box(s, -0.075, 0.151, z, (0.005, 0.002, 0.030), "lamp", f"dash{z:.2f}", rot_y(0))
    box(s, 0.140, 0.200, -0.040, (0.034, 0.055, 0.095), "main", "island")
    box(s, 0.140, 0.262, -0.020, (0.030, 0.016, 0.052), "glass", "bridge")
    box(s, 0.140, 0.284, -0.030, (0.032, 0.008, 0.064), "main", "lid")
    s.tube(vec(0.14, 0.28, -0.06), vec(0.14, 0.42, -0.06), 0.009, 0.006, "gunmetal", "body", "mast")
    s.ellipsoid(vec(0.14, 0.36, -0.05), (0.040, 0.016, 0.010), "metal", "body", group="radar")
    for x, at in ((-0.100, 0.330), (0.060, 0.230), (-0.110, 0.070), (0.050, -0.250), (-0.110, -0.330)):
        c = vec(x, 0.170, at)
        s.tube(c - vec(0, 0, 0.055), c + vec(0, 0, 0.065), 0.016, 0.005, "jet", "planes", f"jet{at}")
        for sign in SIDES:
            s.tube(
                c,
                c + vec(sign * 0.055, 0, -0.036),
                0.018,
                0.007,
                "jet",
                "planes",
                f"wing{at}{sign}",
                flat=0.35,
            )
        s.tube(
            c - vec(0, 0, 0.045), c + vec(0, 0.032, -0.062), 0.010, 0.006, "red", "planes", f"tail{at}"
        )
    return {
        "main": "#8793a6",
        "red": "#b8403c",
        "runway": "#555b70",
        "deck": "#555b70",
        "glass": "#2f3d58",
        "jet": "#d5dae4",
        "lamp": "#ffd75a",
    }


def cargo_ship(s: Scene, r: random.Random) -> Colours:
    hull(s, 0.130, 0.50, 0.130, "main", "red", stern=0.9, rise=0.045, bow=3)
    colours = ("c1", "c2", "c3", "c4", "c5")
    for i, z in enumerate((-0.170, -0.045, 0.080, 0.205)):
        for x in (-0.078, 0.0, 0.078):
            tall = r.choice((2, 3, 3)) if i < 3 else 2
            for k in range(tall):
                if i == 3 and abs(x) > 0.05 and k:
                    continue
                box(s, x, 0.166 + 0.060 * k, z, (0.036, 0.028, 0.057), r.choice(colours), f"c{i}{x}{k}")
    box(s, 0, 0.260, -0.370, (0.100, 0.130, 0.060), "eye_white", "house")
    box(s, 0, 0.402, -0.350, (0.128, 0.024, 0.045), "eye_white", "bridge")
    box(s, 0, 0.404, -0.302, (0.118, 0.014, 0.004), "glass", "front")
    for y in (0.200, 0.260, 0.320):
        for sign in SIDES:
            box(s, sign * 0.102, y, -0.370, (0.004, 0.012, 0.040), "glass", f"pane{sign}{y}")
        box(s, 0, y, -0.308, (0.070, 0.012, 0.004), "glass", f"face{y}")
    s.tube(vec(0, 0.38, -0.44), vec(0, 0.52, -0.45), 0.040, 0.036, "red", "body", "stack")
    s.ellipsoid(vec(0, 0.522, -0.45), (0.038, 0.012, 0.038), "outline", "body", group="top")
    s.tube(vec(0, 0.17, 0.40), vec(0, 0.36, 0.40), 0.010, 0.007, "lamp", "body", "mast")
    return {
        "main": "#2f4a78",
        "red": "#b8403c",
        "deck": "#7a6a62",
        "glass": "#3f6a94",
        "c1": "#d8573a",
        "c2": "#3f8fc4",
        "c3": "#e8b33a",
        "c4": "#4f9a5a",
        "c5": "#a05a8a",
        "lamp": "#f0c23a",
    }


def cruise_ship(s: Scene, r: random.Random) -> Colours:
    hull(s, 0.120, 0.50, 0.120, "main", "blue", stern=0.85, rise=0.05, bow=2.6)
    for i, (half, back, front) in enumerate(
        ((0.104, -0.43, 0.27), (0.098, -0.40, 0.22), (0.090, -0.36, 0.17), (0.080, -0.30, 0.10))
    ):
        y = 0.155 + 0.060 * i
        box(s, 0, y, (back + front) / 2, (half, 0.028, (front - back) / 2), "main", f"deck{i}")
        box(
            s,
            0,
            y + 0.030,
            (back + front) / 2,
            (half + 0.008, 0.005, (front - back) / 2 + 0.008),
            "trim",
            f"edge{i}",
        )
        panes(
            s,
            half + 0.001,
            y + 0.002,
            (back + front) / 2,
            (front - back) / 2 - 0.03,
            12 - i,
            front + 0.001,
        )
    for z in (-0.09, -0.22):
        s.tube(vec(0, 0.36, z), vec(0, 0.50, z - 0.035), 0.044, 0.040, "red", "body", f"stack{z}")
        s.ellipsoid(vec(0, 0.503, z - 0.035), (0.042, 0.012, 0.042), "outline", "body", group=f"top{z}")
    s.ellipsoid(vec(0, 0.372, 0.03), (0.052, 0.010, 0.040), "pool", "body", group="pool")
    for sign in SIDES:
        for z in np.linspace(-0.30, 0.12, 5):
            s.ellipsoid(
                vec(sign * 0.116, 0.186, z),
                (0.016, 0.016, 0.034),
                "boat",
                "body",
                group=f"boat{sign}{z:.2f}",
            )
    s.tube(vec(0, 0.36, 0.09), vec(0, 0.48, 0.09), 0.008, 0.005, "metal", "body", "mast")
    return {
        "main": "#f3f3f6",
        "blue": "#2f5f9e",
        "red": "#d8483a",
        "trim": "#cfd6e2",
        "deck": "#c8a07a",
        "glass": "#3a5f8a",
        "pool": "#5fd0ea",
        "boat": "#f08a2e",
    }


def fishing_boat(s: Scene, r: random.Random) -> Colours:
    hull(s, 0.155, 0.42, 0.150, "main", "red", rise=0.075)
    box(s, 0, 0.250, 0.050, (0.090, 0.095, 0.085), "eye_white", "house")
    box(s, 0, 0.355, 0.050, (0.108, 0.014, 0.104), "red", "roof")
    panes(s, 0.092, 0.285, 0.050, 0.060, 2, 0.136)
    s.tube(vec(0, 0.17, -0.10), vec(0, 0.62, -0.10), 0.014, 0.010, "wood", "body", "mast")
    s.tube(vec(0, 0.30, -0.10), vec(0, 0.50, -0.42), 0.012, 0.009, "wood", "body", "boom")
    s.tube(vec(0, 0.61, -0.10), vec(0, 0.50, -0.42), 0.005, 0.005, "outline", "body", "stay")
    s.tube(vec(0, 0.61, -0.10), vec(0, 0.24, 0.40), 0.005, 0.005, "outline", "body", "stay")
    for t in np.linspace(0, 1, 7):  # a full net hangs from the boom
        k = 0.062 * float(np.sin(np.pi * (0.18 + 0.72 * t)))
        s.ellipsoid(vec(0, 0.46 - 0.16 * t, -0.40), (k, 0.022, k), "net", "body", group="net")
    for i, (x, z) in enumerate(((-0.07, -0.21), (0.06, -0.24), (0.0, -0.17))):
        box(s, x, 0.180, z, (0.040, 0.026, 0.034), "crate", f"crate{i}")
        s.ellipsoid(vec(x, 0.210, z), (0.030, 0.014, 0.024), "metal", "body", group=f"fish{i}")
    for sign in SIDES:
        for z in (0.12, -0.12):
            loop(s, vec(sign * 0.158, 0.105, z), 0.028, 0.011, "tyre", f"fender{sign}{z}", rot_y(90))
    s.ellipsoid(vec(0, 0.640, -0.10), (0.018,) * 3, "lamp", "body", group="lamp")
    return {
        "main": "#3f86b8",
        "red": "#d8573a",
        "deck": "#b98a5a",
        "glass": "#5f9fd0",
        "net": "#d8c08a",
        "crate": "#e8a23a",
        "wood": "#7f5230",
        "lamp": "#ffe58a",
        "tyre": "#34323f",
    }


def caravel(s: Scene, r: random.Random) -> Colours:
    hull(s, 0.145, 0.42, 0.170, "main", "dark", rise=0.050, stern=0.80)
    box(s, 0, 0.235, -0.330, (0.110, 0.060, 0.085), "main", "castle")
    box(s, 0, 0.300, -0.330, (0.116, 0.008, 0.092), "deck", "poop")
    for sign in SIDES:
        box(s, sign * 0.146, 0.150, -0.04, (0.006, 0.010, 0.330), "gold", f"trim{sign}")
        for x in (-0.05, 0.05):
            box(s, x, 0.245, -0.418, (0.026, 0.024, 0.004), "lamp", f"window{x}")
    s.tube(vec(0, 0.21, 0.38), vec(0, 0.33, 0.62), 0.014, 0.008, "wood", "body", "sprit")
    for z, tall, wide in ((0.10, 0.86, 0.185), (-0.24, 0.72, 0.130)):
        s.tube(vec(0, 0.17, z), vec(0, tall, z), 0.016, 0.010, "wood", "masts", f"mast{z}")
        rows = ((0.36, 0.60, 1.0), (0.63, 0.79, 0.72)) if z > 0 else ((0.42, 0.65, 1.0),)
        for low, up, k in rows:
            s.tube(
                vec(-wide * k, up, z + 0.01),
                vec(wide * k, up, z + 0.01),
                0.010,
                0.010,
                "wood",
                "masts",
                f"yard{z}{up}",
            )
            for t in np.linspace(0, 1, 10):
                y = low + (up - low) * float(t)
                belly = 0.018 + 0.075 * float(np.sin(np.pi * t))
                s.box(
                    vec(0, y, z + belly),
                    (wide * k * 1.02, (up - low) / 17, 0.010),
                    "sail",
                    "sails",
                    group=f"sail{z}{low}",
                )
            if low == 0.36:  # a red cross on the main sail
                for hx, hy in ((0.022, 0.085), (0.085, 0.022)):
                    s.box(vec(0, 0.48, z + 0.106), (hx, hy, 0.006), "cross", "sails", group="cross")
        s.box(vec(0, tall + 0.020, z - 0.045), (0.004, 0.020, 0.045), "cross", "sails", group=f"flag{z}")
    return {
        "main": "#9a6238",
        "dark": "#6b3f28",
        "deck": "#c89a62",
        "gold": "#e0b23a",
        "lamp": "#ffd75a",
        "wood": "#7f5230",
        "sail": "#f3ead6",
        "cross": "#c8323a",
    }


# --- small boats ------------------------------------------------------------------------------------
def rowboat(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 33):
        half = 0.155 * (1 - max(float(t), 0) ** 2.4) * (0.78 + 0.22 * min(1.0, (t + 1) * 1.5)) + 0.008
        up = 0.045 * max(float(t), 0) ** 2
        for sign in SIDES:  # the sides lean outwards, open between them
            for k in range(6):
                f = k / 5
                s.ellipsoid(
                    vec(sign * half * (0.62 + 0.38 * f), 0.040 + 0.120 * f + up * f, 0.40 * t),
                    (0.016, 0.020, 0.020),
                    "main" if k < 5 else "rim",
                    "hull",
                    group=f"plank{k // 2}{sign}",
                )
        s.box(vec(0, 0.042, 0.40 * t), (half * 0.64, 0.012, 0.018), "inside", "hull", group="floor")
    box(s, 0, 0.100, -0.392, (0.118, 0.060, 0.012), "main", "stern")
    for z in (-0.24, 0.0, 0.20):
        box(s, 0, 0.125, z, (0.140 - 0.05 * max(z, 0), 0.010, 0.036), "rim", f"bench{z}")
    for sign in SIDES:
        s.tube(
            vec(sign * 0.060, 0.240, -0.05),
            vec(sign * 0.360, 0.040, 0.02),
            0.012,
            0.012,
            "wood",
            "oars",
            f"oar{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.405, 0.015, 0.03),
            (0.062, 0.026, 0.034),
            "wood",
            "oars",
            rot_z(-34 * sign),
            f"blade{sign}",
        )
    return {"main": "#b06a3a", "rim": "#d8a06a", "inside": "#8a5230", "wood": "#e0bd8a"}


def speedboat(s: Scene, r: random.Random) -> Colours:
    hull(s, 0.150, 0.45, 0.130, "main", "eye_white", rise=0.040, bow=1.9)
    box(s, 0, 0.142, -0.115, (0.108, 0.010, 0.150), "inside", "cockpit")
    for sign in SIDES:
        s.tube(
            vec(sign * 0.128, 0.150, -0.38),
            vec(sign * 0.105, 0.155, 0.08),
            0.018,
            0.018,
            "eye_white",
            "body",
            f"edge{sign}",
        )
        box(s, sign * 0.050, 0.180, -0.080, (0.040, 0.030, 0.034), "seat", f"seat{sign}")
        box(s, sign * 0.050, 0.225, -0.115, (0.040, 0.040, 0.012), "seat", f"rest{sign}")
    box(s, 0, 0.180, -0.240, (0.095, 0.030, 0.034), "seat", "bench")
    box(s, 0, 0.200, 0.075, (0.110, 0.050, 0.008), "glass", "screen", rot_x(-42))
    for x in (-0.030, 0.030):
        box(s, x, 0.158, 0.215, (0.012, 0.004, 0.130), "eye_white", f"stripe{x}", rot_x(-4))
    box(s, 0, 0.190, -0.420, (0.046, 0.070, 0.036), "gunmetal", "motor")
    box(s, 0, 0.265, -0.420, (0.052, 0.018, 0.046), "outline", "cowl")
    for sign in SIDES:  # foam behind it
        for t in np.linspace(0, 1, 6):
            s.ellipsoid(
                vec(sign * (0.10 + 0.13 * t), 0.022, -0.36 - 0.16 * t),
                (0.040, 0.022, 0.044),
                "foam",
                "water",
                group=f"foam{sign}",
            )
    return {
        "main": "#d8323a",
        "deck": "#d8323a",
        "inside": "#4a4a62",
        "seat": "#f2ead8",
        "glass": "#6fc0e8",
        "foam": "#e8f6fc",
    }


def jet_ski(s: Scene, r: random.Random) -> Colours:
    hull(s, 0.115, 0.36, 0.110, "main", "eye_white", rise=0.050, bow=1.8)
    s.ellipsoid(vec(0, 0.165, 0.110), (0.082, 0.070, 0.150), "main", "body", group="cowl")
    s.ellipsoid(vec(0, 0.190, -0.130), (0.056, 0.050, 0.170), "seat", "body", group="saddle")
    box(s, 0, 0.225, 0.190, (0.060, 0.034, 0.006), "glass", "screen", rot_x(-36))
    s.tube(vec(0, 0.20, 0.105), vec(0, 0.295, 0.075), 0.020, 0.017, "gunmetal", "body", "stem")
    for sign in SIDES:
        s.tube(
            vec(0, 0.295, 0.075),
            vec(sign * 0.125, 0.310, 0.045),
            0.013,
            0.013,
            "gunmetal",
            "body",
            "bar",
        )
        s.ellipsoid(
            vec(sign * 0.135, 0.312, 0.040),
            (0.030, 0.018, 0.018),
            "outline",
            "body",
            group=f"grip{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.082, 0.150, 0.060), (0.016, 0.026, 0.130), "band", "body", group=f"band{sign}"
        )
        for t in np.linspace(0, 1, 6):
            s.ellipsoid(
                vec(sign * (0.07 + 0.13 * t), 0.024, -0.28 - 0.15 * t),
                (0.040, 0.024, 0.042),
                "foam",
                "water",
                group=f"foam{sign}",
            )
    for t in np.linspace(0, 1, 6):  # the jet of water
        s.ellipsoid(
            vec(0, 0.07 + 0.20 * t - 0.17 * t * t, -0.36 - 0.18 * t),
            (0.026 + 0.018 * t,) * 3,
            "foam",
            "water",
            group="spray",
        )
    return {
        "main": "#2f9ad0",
        "deck": "#2f9ad0",
        "seat": "#34323f",
        "band": "#f2c43a",
        "glass": "#8fd8f0",
        "foam": "#e8f6fc",
    }


def gondola(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 41):  # both ends curl up out of the water
        half = 0.085 * (1 - abs(float(t)) ** 2.6) + 0.008
        up = 0.030 + 0.150 * abs(float(t)) ** 3.4
        s.ellipsoid(vec(0, up + 0.030, 0.50 * t), (half, 0.040, 0.020), "main", "hull", group="hull")
        if abs(t) < 0.80:
            s.box(
                vec(0, up + 0.062, 0.50 * t), (half * 0.78, 0.006, 0.016), "inside", "hull", group="deck"
            )
            for sign in SIDES:
                s.ellipsoid(
                    vec(sign * half, up + 0.062, 0.50 * t),
                    (0.010, 0.010, 0.018),
                    "gold",
                    "hull",
                    group=f"rim{sign}",
                )
    for i in range(4):  # the iron comb at the bow
        box(s, 0, 0.225 + 0.026 * i, 0.520, (0.006, 0.008, 0.030), "metal", f"tooth{i}")
    s.tube(vec(0, 0.20, 0.495), vec(0, 0.34, 0.500), 0.013, 0.010, "metal", "body", "iron")
    for z in (-0.02, 0.13):
        box(s, 0, 0.115, z, (0.058, 0.022, 0.034), "seat", f"seat{z}")
    box(s, 0, 0.160, -0.060, (0.058, 0.044, 0.010), "seat", "rest")
    s.tube(vec(0.03, 0.42, -0.36), vec(0.24, 0.02, -0.12), 0.010, 0.010, "wood", "oars", "oar")
    s.ellipsoid(vec(0.262, 0.0, -0.095), (0.022, 0.060, 0.024), "wood", "oars", rot_z(26), "blade")
    return {
        "main": "#34323f",
        "inside": "#7a5038",
        "gold": "#e0b23a",
        "seat": "#c8323f",
        "wood": "#c89a62",
    }


def hovercraft(s: Scene, r: random.Random) -> Colours:
    for a in np.linspace(0, 2 * np.pi, 46, endpoint=False):  # the air cushion
        x, z = (
            0.205 * np.sign(np.sin(a)) * abs(np.sin(a)) ** 0.55,
            0.380 * np.sign(np.cos(a)) * abs(np.cos(a)) ** 0.55,
        )
        s.ellipsoid(vec(x, 0.060, z), (0.056, 0.060, 0.056), "skirt", "skirt", group="skirt")
    box(s, 0, 0.115, 0, (0.200, 0.022, 0.370), "main", "deck")
    box(s, 0, 0.195, 0.090, (0.125, 0.070, 0.155), "eye_white", "cabin")
    box(s, 0, 0.215, 0.248, (0.112, 0.034, 0.006), "glass", "front", rot_x(-8))
    panes(s, 0.127, 0.215, 0.090, 0.130, 4)
    box(s, 0, 0.272, 0.085, (0.132, 0.012, 0.165), "main", "roof")
    for sign in SIDES:
        c = vec(sign * 0.105, 0.260, -0.255)
        loop(s, c, 0.098, 0.020, "main", f"ring{sign}")
        for blade in (20, 80, 140):
            d = rot_z(blade) @ vec(0, 0.086, 0)
            s.tube(c - d, c + d, 0.013, 0.013, "gunmetal", "body", f"fan{sign}")
        s.ellipsoid(c, (0.024,) * 3, "lamp", "body", group=f"hub{sign}")
        s.tube(
            vec(sign * 0.105, 0.13, -0.255),
            vec(sign * 0.105, 0.17, -0.255),
            0.026,
            0.022,
            "gunmetal",
            "body",
            f"post{sign}",
        )
        box(s, sign * 0.105, 0.265, -0.345, (0.006, 0.080, 0.030), "main", f"rudder{sign}")
    return {"main": "#e8762e", "skirt": "#3d3b4c", "glass": "#5f9fd0", "lamp": "#f2c43a"}


# --- in the air -------------------------------------------------------------------------------------
def body(
    s: Scene,
    half: float,
    back: float,
    front: float,
    y: float,
    mat: str = "main",
    nose: float = 0.30,
    tail: float = 0.45,
    thin: float = 0.25,
) -> None:
    """A fuselage: round at the nose and drawn out towards the tail."""
    long = front - back
    for t in np.linspace(0, 1, 35):
        k = min(1.0, thin + (1 - thin) * float(t) / tail)
        if t > 1 - nose:
            k *= float(np.sqrt(max(1 - ((t - 1 + nose) / nose) ** 2, 0.004)))
        s.ellipsoid(
            vec(0, y + half * 0.35 * (1 - min(1.0, t / tail)), back + long * float(t)),
            (half * k, half * k, long / 26),
            mat,
            "body",
            group="body",
        )


def wing(
    s: Scene,
    root: Vec,
    tip: Vec,
    wide: tuple[float, float],
    mat: str,
    group: str,
    thick: float = 0.012,
) -> None:
    """Two flat halves mirrored at x = 0; ``wide`` is the depth along z at the root and at the tip."""
    for sign in SIDES:
        for t in np.linspace(0, 1, 15):
            at = root + (tip - root) * float(t)
            s.box(
                vec(sign * at[0], at[1], at[2]),
                (abs(tip[0] - root[0]) / 26, thick, wide[0] + (wide[1] - wide[0]) * float(t)),
                mat,
                "wings",
                group=f"{group}{sign}",
            )


def airliner(s: Scene, r: random.Random) -> Colours:
    y = 0.235
    body(s, 0.072, -0.50, 0.50, y, nose=0.16)
    wing(s, vec(0.05, y - 0.030, 0.08), vec(0.48, y + 0.010, -0.16), (0.105, 0.036), "metal", "wing")
    wing(s, vec(0.02, y + 0.030, -0.42), vec(0.17, y + 0.045, -0.49), (0.052, 0.024), "metal", "stab")
    for t in np.linspace(0, 1, 12):
        box(
            s, 0, y + 0.05 + 0.17 * t, -0.40 - 0.09 * t, (0.009, 0.010, 0.070 - 0.036 * t), "tail", "fin"
        )
    for sign in SIDES:
        c = vec(sign * 0.185, y - 0.062, 0.075)
        s.tube(
            c - vec(0, 0, 0.055), c + vec(0, 0, 0.050), 0.030, 0.034, "metal", "engines", f"eng{sign}"
        )
        s.ellipsoid(c + vec(0, 0, 0.056), (0.030, 0.030, 0.006), "outline", "engines", group=f"in{sign}")
        for z in np.linspace(-0.26, 0.32, 13):
            s.ellipsoid(
                vec(sign * 0.069, y + 0.020, z),
                (0.006, 0.010, 0.010),
                "glass",
                "body",
                group=f"w{sign}{z:.2f}",
            )
        s.tube(
            vec(sign * 0.071, y - 0.012, -0.34),
            vec(sign * 0.071, y - 0.012, 0.38),
            0.008,
            0.008,
            "tail",
            "body",
            f"line{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.026, y + 0.040, 0.425), (0.026, 0.018, 0.026), "glass", "body", group="cockpit"
        )
    return {"main": "#f0f2f6", "tail": "#d8483a", "glass": "#3a5f8a"}


def jet_fighter(s: Scene, r: random.Random) -> Colours:
    y = 0.215
    body(s, 0.058, -0.42, 0.52, y, nose=0.46, tail=0.2, thin=0.8)
    wing(s, vec(0.03, y, 0.04), vec(0.36, y - 0.004, -0.26), (0.200, 0.040), "main", "wing", 0.010)
    wing(s, vec(0.03, y, -0.36), vec(0.18, y, -0.46), (0.070, 0.030), "main", "stab", 0.009)
    for sign in SIDES:
        for t in np.linspace(0, 1, 9):
            box(
                s,
                sign * (0.052 + 0.036 * t),
                y + 0.04 + 0.13 * t,
                -0.33 - 0.075 * t,
                (0.007, 0.011, 0.062 - 0.026 * t),
                "dark",
                f"fin{sign}",
            )
        box(s, sign * 0.062, y - 0.006, 0.090, (0.026, 0.032, 0.120), "main", f"intake{sign}")
        box(s, sign * 0.062, y - 0.006, 0.212, (0.020, 0.024, 0.004), "outline", f"mouth{sign}")
        s.tube(
            vec(sign * 0.026, y, -0.42),
            vec(sign * 0.026, y, -0.455),
            0.028,
            0.024,
            "gunmetal",
            "body",
            f"nozzle{sign}",
        )
        s.tube(
            vec(sign * 0.026, y, -0.45),
            vec(sign * 0.026, y, -0.58),
            0.022,
            0.004,
            "flame",
            "fire",
            f"fire{sign}",
        )
        s.tube(
            vec(sign * 0.026, y, -0.45),
            vec(sign * 0.026, y, -0.52),
            0.013,
            0.003,
            "flame_core",
            "fire",
            f"fire{sign}",
        )
        s.tube(
            vec(sign * 0.23, y - 0.028, -0.20),
            vec(sign * 0.23, y - 0.028, 0.02),
            0.014,
            0.006,
            "eye_white",
            "body",
            f"missile{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.20, y + 0.012, -0.16),
            (0.028, 0.004, 0.028),
            "star",
            "body",
            group=f"mark{sign}",
        )
    s.ellipsoid(vec(0, y + 0.050, 0.210), (0.030, 0.034, 0.100), "glass", "body", group="canopy")
    return {"main": "#8c98ae", "dark": "#626d84", "glass": "#ffc85a", "star": "#d8483a"}


def biplane(s: Scene, r: random.Random) -> Colours:
    y = 0.240
    body(s, 0.062, -0.38, 0.30, y, nose=0.10, thin=0.3)
    for up, z in ((-0.045, 0.10), (0.135, 0.13)):
        wing(s, vec(0.0, y + up, z), vec(0.42, y + up, z), (0.066, 0.058), "band", f"wing{up}", 0.010)
    for sign in SIDES:
        for x in (0.10, 0.32):
            for z in (0.07, 0.16):
                s.tube(
                    vec(sign * x, y - 0.04, z),
                    vec(sign * x, y + 0.13, z),
                    0.007,
                    0.007,
                    "wood",
                    "wings",
                    f"strut{sign}{x}{z}",
                )
        s.tube(
            vec(sign * 0.05, y - 0.05, 0.16),
            vec(sign * 0.10, 0.06, 0.18),
            0.009,
            0.009,
            "gunmetal",
            "body",
            f"leg{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.115, 0.052, 0.18), (0.018, 0.052, 0.052), "tyre", "body", group=f"w{sign}"
        )
    wing(s, vec(0.0, y + 0.03, -0.34), vec(0.15, y + 0.03, -0.35), (0.046, 0.036), "band", "stab", 0.009)
    for t in np.linspace(0, 1, 7):
        box(
            s, 0, y + 0.04 + 0.11 * t, -0.35 - 0.02 * t, (0.008, 0.012, 0.048 - 0.016 * t), "band", "fin"
        )
    s.ellipsoid(vec(0, y, 0.300), (0.052, 0.052, 0.018), "gunmetal", "body", group="engine")
    s.ellipsoid(vec(0, y, 0.330), (0.020, 0.020, 0.024), "metal", "body", group="hub")
    d = rot_z(28) @ vec(0, 0.145, 0)
    s.tube(vec(0, y, 0.335) - d, vec(0, y, 0.335) + d, 0.016, 0.016, "wood", "prop", "prop")
    s.ellipsoid(vec(0, y + 0.050, -0.030), (0.036, 0.018, 0.050), "outline", "body", group="cockpit")
    s.ellipsoid(vec(0, y + 0.088, -0.040), (0.034, 0.036, 0.036), "leather", "pilot", group="pilot")
    s.ellipsoid(vec(0, y + 0.086, -0.012), (0.026, 0.012, 0.012), "glass", "pilot", group="goggles")
    return {"main": "#d8402f", "band": "#f0c24a", "wood": "#9a6236", "glass": "#8fd8f0"}


def seaplane(s: Scene, r: random.Random) -> Colours:
    y = 0.270
    body(s, 0.066, -0.42, 0.34, y, nose=0.14, thin=0.3)
    wing(s, vec(0.0, y + 0.085, 0.08), vec(0.46, y + 0.085, 0.07), (0.076, 0.054), "main", "wing", 0.012)
    wing(s, vec(0.0, y + 0.03, -0.38), vec(0.16, y + 0.03, -0.39), (0.046, 0.034), "main", "stab", 0.009)
    for t in np.linspace(0, 1, 7):
        box(
            s, 0, y + 0.04 + 0.13 * t, -0.38 - 0.03 * t, (0.008, 0.013, 0.056 - 0.022 * t), "band", "fin"
        )
    box(s, 0, y + 0.045, 0.100, (0.056, 0.032, 0.090), "glass", "cabin")
    for sign in SIDES:
        box(s, sign * 0.40, y + 0.087, 0.07, (0.050, 0.014, 0.060), "band", f"tip{sign}")
        for t in np.linspace(-1, 1, 19):  # floats
            k = 0.036 * (1 - max(t, 0) ** 3) * (0.5 + 0.5 * min(1.0, (t + 1) * 1.2)) + 0.004
            s.ellipsoid(
                vec(sign * 0.130, 0.050 + 0.03 * max(t, 0) ** 3, 0.02 + 0.27 * t),
                (k, k * 1.1, 0.022),
                "band",
                "floats",
                group=f"float{sign}",
            )
        for z in (0.12, -0.07):
            s.tube(
                vec(sign * 0.045, y - 0.04, z),
                vec(sign * 0.130, 0.080, z),
                0.010,
                0.010,
                "gunmetal",
                "body",
                f"leg{sign}{z}",
            )
        s.tube(
            vec(sign * 0.06, y - 0.03, 0.09),
            vec(sign * 0.24, y + 0.075, 0.08),
            0.008,
            0.008,
            "metal",
            "body",
            f"brace{sign}",
        )
    s.ellipsoid(vec(0, y, 0.350), (0.024, 0.024, 0.028), "band", "body", group="hub")
    d = rot_z(28) @ vec(0, 0.130, 0)
    s.tube(vec(0, y, 0.355) - d, vec(0, y, 0.355) + d, 0.015, 0.015, "outline", "prop", "prop")
    return {"main": "#f0f2f6", "band": "#e8762e", "glass": "#5f9fd0"}


def glider(s: Scene, r: random.Random) -> Colours:
    y = 0.20
    body(s, 0.040, -0.36, 0.34, y, nose=0.30, thin=0.3)
    wing(s, vec(0.0, y + 0.026, 0.08), vec(0.50, y + 0.060, 0.06), (0.046, 0.022), "main", "wing", 0.008)
    wing(
        s,
        vec(0.0, y + 0.115, -0.345),
        vec(0.13, y + 0.115, -0.350),
        (0.032, 0.020),
        "main",
        "stab",
        0.007,
    )
    for t in np.linspace(0, 1, 7):
        box(s, 0, y + 0.02 + 0.09 * t, -0.335 - 0.012 * t, (0.007, 0.010, 0.036), "band", "fin")
    s.ellipsoid(vec(0, y + 0.026, 0.190), (0.028, 0.030, 0.085), "glass", "body", group="canopy")
    for sign in SIDES:
        box(s, sign * 0.455, y + 0.058, 0.062, (0.036, 0.011, 0.028), "band", f"tip{sign}")
    return {"main": "#f3f3f6", "band": "#d8323a", "glass": "#5fb0e0"}


def helicopter(s: Scene, r: random.Random) -> Colours:
    y = 0.240
    s.ellipsoid(vec(0, y, 0.090), (0.120, 0.125, 0.200), "main", "body", group="body")
    s.ellipsoid(vec(0, y + 0.018, 0.160), (0.108, 0.098, 0.152), "glass", "body", group="glass")
    box(s, 0, y + 0.030, 0.200, (0.008, 0.098, 0.118), "main", "frame")
    s.tube(vec(0, y + 0.030, -0.06), vec(0, y + 0.085, -0.46), 0.058, 0.022, "main", "tail", "tail")
    for t in np.linspace(0, 1, 7):
        box(
            s,
            0,
            y + 0.08 + 0.12 * t,
            -0.44 - 0.040 * t,
            (0.008, 0.012, 0.040 - 0.010 * t),
            "band",
            "fin",
        )
    c = vec(0.030, y + 0.120, -0.470)
    for a in (25, 115):
        d = rot_x(a) @ vec(0, 0.075, 0)
        s.tube(c - d, c + d, 0.010, 0.010, "outline", "tail", "rotor")
    s.tube(vec(0, y + 0.10, 0.04), vec(0, y + 0.190, 0.04), 0.024, 0.018, "gunmetal", "body", "shaft")
    s.ellipsoid(vec(0, y + 0.200, 0.04), (0.036, 0.018, 0.036), "gunmetal", "rotor", group="hub")
    for a in (35, 125):
        turn = rot_y(a)
        s.box(vec(0, y + 0.205, 0.04), (0.450, 0.007, 0.024), "blade", "rotor", turn, f"blade{a}")
    for sign in SIDES:
        s.tube(
            vec(sign * 0.130, 0.030, -0.130),
            vec(sign * 0.130, 0.030, 0.270),
            0.014,
            0.014,
            "gunmetal",
            "skids",
            f"skid{sign}",
        )
        s.tube(
            vec(sign * 0.130, 0.030, 0.270),
            vec(sign * 0.130, 0.065, 0.310),
            0.014,
            0.012,
            "gunmetal",
            "skids",
            f"skid{sign}",
        )
        for z in (0.0, 0.18):
            s.tube(
                vec(sign * 0.130, 0.030, z),
                vec(sign * 0.070, 0.150, z),
                0.010,
                0.010,
                "gunmetal",
                "skids",
                f"leg{sign}{z}",
            )
        box(s, sign * 0.112, y - 0.040, -0.020, (0.010, 0.014, 0.090), "band", f"band{sign}")
    return {"main": "#d8432f", "band": "#f2ead8", "glass": "#7fc8ee", "blade": "#565c70"}


def hang_glider(s: Scene, r: random.Random) -> Colours:
    nose, y = vec(0, 0.52, 0.26), 0.52
    for sign in SIDES:
        for i in range(13):
            f = i / 12
            tip = vec(sign * 0.48 * f, y - 0.050 * f + 0.045 * np.sin(np.pi * f), 0.26 - 0.36 * f)
            back = vec(sign * 0.44 * f, y - 0.040 * f + 0.045 * np.sin(np.pi * f), -0.18 - 0.02 * f)
            s.tube(
                tip,
                back,
                0.022,
                0.016,
                "main" if (i // 3) % 2 == 0 else "band",
                "wing",
                f"panel{i // 3}{sign}",
                flat=0.35,
            )
        s.tube(nose, vec(sign * 0.48, y - 0.05, -0.10), 0.011, 0.011, "gunmetal", "wing", f"edge{sign}")
        s.tube(
            vec(0, y, 0.02), vec(sign * 0.10, 0.27, 0.06), 0.008, 0.008, "metal", "bar", f"down{sign}"
        )
        s.tube(
            vec(sign * 0.06, 0.375, 0.00),
            vec(sign * 0.085, 0.275, 0.06),
            0.018,
            0.015,
            "suit",
            "pilot",
            f"arm{sign}",
        )
    s.tube(vec(-0.10, 0.27, 0.06), vec(0.10, 0.27, 0.06), 0.009, 0.009, "metal", "bar", "bar")
    s.tube(vec(0, 0.375, 0.02), vec(0, 0.345, -0.34), 0.050, 0.024, "suit", "pilot", "body")
    s.tube(vec(0, 0.50, -0.06), vec(0, 0.40, -0.06), 0.006, 0.006, "outline", "bar", "strap")
    s.ellipsoid(vec(0, 0.395, 0.070), (0.044, 0.046, 0.048), "helmet", "pilot", group="head")
    return {"main": "#e8482f", "band": "#f2c43a", "suit": "#3f5f9e", "helmet": "#f2f0f4"}


def parachute(s: Scene, r: random.Random) -> Colours:
    for i in range(16):
        a = 2 * np.pi * i / 16
        for t in np.linspace(0.05, 1, 13):
            out = 0.36 * float(np.sin(t * np.pi / 2))
            y = 0.52 + 0.24 * float(np.cos(t * np.pi / 2))
            s.ellipsoid(
                vec(out * np.sin(a), y, out * np.cos(a)),
                (0.080 * float(t) + 0.012, 0.024, 0.080 * float(t) + 0.012),
                "main" if i // 2 % 2 else "eye_white",
                "canopy",
                group=f"panel{i // 2}",
            )
        if i % 2 == 0:
            s.tube(
                vec(0.36 * np.sin(a), 0.52, 0.36 * np.cos(a)),
                vec(0.05 * np.sin(a), 0.22, 0.05 * np.cos(a)),
                0.005,
                0.005,
                "outline",
                "lines",
                f"line{i}",
            )
    box(s, 0, 0.115, 0, (0.100, 0.095, 0.100), "wood", "crate")
    for sign in SIDES:
        for y in (0.035, 0.195):
            box(s, 0, y, sign * 0.102, (0.104, 0.014, 0.006), "leather", f"slat{sign}{y}")
            box(s, sign * 0.102, y, 0, (0.006, 0.014, 0.104), "leather", f"slatb{sign}{y}")
        box(s, sign * 0.050, 0.115, 0, (0.010, 0.099, 0.108), "strap", f"strap{sign}")
    return {"main": "#e0452f", "wood": "#b8834a", "leather": "#8a5a34", "strap": "#4f7a48"}


def space_shuttle(s: Scene, r: random.Random) -> Colours:
    y = 0.180
    body(s, 0.090, -0.38, 0.48, y, nose=0.28, tail=0.1, thin=0.9)
    for t in np.linspace(0, 1, 18):  # black tiles below
        box(s, 0, y - 0.075, -0.36 + 0.70 * t, (0.082, 0.018, 0.024), "tiles", "belly")
    s.ellipsoid(vec(0, y - 0.030, 0.440), (0.046, 0.034, 0.050), "tiles", "body", group="nose")
    wing(
        s,
        vec(0.05, y - 0.060, -0.05),
        vec(0.34, y - 0.060, -0.32),
        (0.260, 0.060),
        "main",
        "wing",
        0.012,
    )
    wing(
        s,
        vec(0.05, y - 0.078, -0.05),
        vec(0.35, y - 0.078, -0.32),
        (0.268, 0.064),
        "tiles",
        "under",
        0.008,
    )
    for t in np.linspace(0, 1, 11):
        box(
            s, 0, y + 0.08 + 0.19 * t, -0.28 - 0.12 * t, (0.010, 0.012, 0.088 - 0.044 * t), "main", "fin"
        )
    for x, up in ((0, 0.040), (-0.042, -0.030), (0.042, -0.030)):
        s.tube(
            vec(x, y + up, -0.40), vec(x, y + up, -0.46), 0.026, 0.036, "gunmetal", "body", f"bell{x}"
        )
        s.tube(vec(x, y + up, -0.46), vec(x, y + up, -0.60), 0.028, 0.005, "flame", "fire", f"fire{x}")
        s.tube(
            vec(x, y + up, -0.46), vec(x, y + up, -0.54), 0.016, 0.004, "flame_core", "fire", f"fire{x}"
        )
    for sign in SIDES:
        s.ellipsoid(
            vec(sign * 0.030, y + 0.062, 0.345), (0.030, 0.016, 0.030), "glass", "body", group="screen"
        )
        s.ellipsoid(
            vec(sign * 0.055, y + 0.075, -0.300),
            (0.040, 0.036, 0.100),
            "main",
            "body",
            group=f"pod{sign}",
        )
        box(s, sign * 0.086, y + 0.012, 0.12, (0.008, 0.008, 0.080), "band", f"band{sign}")
    return {"main": "#f0f2f6", "tiles": "#3a3b50", "glass": "#3a5f8a", "band": "#d8483a"}


def alien_ship(s: Scene, r: random.Random) -> Colours:
    """Grown rather than built: a carapace, claws ahead and eyes that glow."""
    y = 0.210
    for t in np.linspace(-1, 1, 19):
        k = float(np.sqrt(max(1 - t * t, 0.02)))
        s.ellipsoid(
            vec(0, y + 0.030 * k, 0.30 * t - 0.04),
            (0.150 * k + 0.02, 0.090 * k + 0.01, 0.036),
            "main",
            "body",
            group=f"plate{int((t + 1) * 2.4)}",
        )
    for sign in SIDES:
        spots = [
            vec(sign * 0.10, y, -0.10),
            vec(sign * 0.30, y + 0.06, -0.06),
            vec(sign * 0.36, y + 0.02, 0.16),
            vec(sign * 0.20, y - 0.02, 0.40),
        ]
        for i, (one, two) in enumerate(pairwise(spots)):
            s.tube(one, two, 0.060 - 0.014 * i, 0.046 - 0.018 * i, "main", "claws", f"claw{sign}")
        s.tube(
            vec(sign * 0.08, y + 0.05, -0.20),
            vec(sign * 0.24, y + 0.16, -0.44),
            0.040,
            0.006,
            "dark",
            "claws",
            f"spine{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.050, y + 0.052, 0.200),
            (0.030, 0.026, 0.036),
            "glow",
            "body",
            group=f"eye{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.300, y + 0.095, -0.04),
            (0.026, 0.018, 0.026),
            "glow",
            "claws",
            group=f"spot{sign}",
        )
        s.ellipsoid(
            vec(sign * 0.055, y, -0.340), (0.040, 0.034, 0.030), "glow", "body", group=f"jet{sign}"
        )
    s.ellipsoid(vec(0, y + 0.105, -0.060), (0.056, 0.036, 0.095), "glow", "body", group="dome")
    return {"main": "#7a4aa8", "dark": "#4f2f78", "glow": "#9dff5a"}


VOYAGE: list[tuple[str, str, float, Builder]] = [
    ("aircraft_carrier", r"porta.?avi(?:ao|oes)|aircraft carrier", 38, aircraft_carrier),
    (
        "warship",
        r"(?:navios?|barcos?|fragatas?) (?:de guerra|militar)|encouracad[oa]|\bfragatas?\b|destroier|"
        r"\bcruzador|battleship|warship|\bdestroyer|\bfrigate",
        50,
        warship,
    ),
    (
        "cargo_ship",
        r"(?:navios?|barcos?) (?:cargueiro|de carga|petroleiro|de containers?)|\bcargueiros?\b|"
        r"cargo ship|container ship|freighter",
        50,
        cargo_ship,
    ),
    (
        "cruise_ship",
        r"(?:navios?|barcos?) (?:de cruzeiro|de passageiros)|\btransatlantico|\bnavios?\b(?! pirata)|"
        r"cruise ship|ocean liner|\bships?\b",
        52,
        cruise_ship,
    ),
    (
        "fishing_boat",
        r"(?:barcos?|navios?) (?:de pesca|pesqueiro)|\btraineiras?|fishing boat|trawler",
        48,
        fishing_boat,
    ),
    ("caravel", r"caravelas?|\bnaus?\b|barco a vela antigo|\bcaravel", 42, caravel),
    (
        "rowboat",
        r"(?:barcos?|botes?) a remos?|\bbotes?\b(?! a vela| salva)|row ?boat|\bdinghy",
        40,
        rowboat,
    ),
    ("speedboat", r"\blanchas?\b|speed ?boat|motor ?boat", 46, speedboat),
    ("jet_ski", r"\bjet.?skis?\b|moto aquatica", 48, jet_ski),
    ("gondola", r"\bgondolas?\b(?! lift)", 50, gondola),
    ("hovercraft", r"hovercraft|aerobarco|aerodeslizador", 40, hovercraft),
    (
        "airliner",
        r"avi(?:ao|oes) (?:comercia(?:l|is)|de passageiros|de linha)|\bjumbos?\b|airliner|"
        r"passenger plane",
        36,
        airliner,
    ),
    (
        "jet_fighter",
        r"\bcacas?\b(?! ?-?(?:ao|niquel|niqueis|fantasma))|avi(?:ao|oes) (?:de caca|a jato|de guerra)|"
        r"jet ?fighter|fighter jet|\bjatos?\b",
        38,
        jet_fighter,
    ),
    ("biplane", r"\bbiplanos?|\bbiplanes?", 32, biplane),
    ("seaplane", r"hidroavi(?:ao|oes)|sea ?plane", 34, seaplane),
    ("glider", r"\bplanador(?:es)?\b|sailplane|\bgliders?\b(?<!hang glider)", 30, glider),
    ("helicopter", r"helicopteros?|\bhelicopters?", 46, helicopter),
    ("hang_glider", r"\basas?.?deltas?|hang ?glider|\bparapentes?", 26, hang_glider),
    ("parachute", r"paraquedas|parachutes?", 14, parachute),
    ("space_shuttle", r"onibus espacia(?:l|is)|space shuttle", 40, space_shuttle),
    (
        "alien_ship",
        r"naves? (?:alienigena|alien|extraterrestre)s?|alien (?:ship|spaceship|craft)",
        30,
        alien_ship,
    ),
]
