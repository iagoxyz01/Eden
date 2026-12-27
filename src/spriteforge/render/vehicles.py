"""Cars and other things on wheels. They point towards +z, so a direction's yaw turns them."""

from __future__ import annotations

import random

import numpy as np

from spriteforge.render.raster import Scene, rot_x, rot_z, vec
from spriteforge.render.things import Builder, Colours

GLASS = "#5f9fd0"


def road_wheel(s: Scene, x: float, y: float, z: float, r: float, wide: float = 0.45) -> None:
    side = float(np.sign(x))
    name = f"w{side}{z}"
    for t in (-0.5, 0.0, 0.5):
        s.ellipsoid(vec(x + r * wide * t, y, z), (r * wide * 0.7, r, r), "tyre", "wheels", group=name)
    s.ellipsoid(vec(x + side * r * wide * 0.95, y, z), (r * 0.16, r * 0.55, r * 0.55), "metal", "wheels",
                group=name + "hub")


def bodywork(
    s: Scene, half: float, long: float, y: float, high: float, mat: str, group: str, square: float = 4.0,
    taper: float = 0.0, layer: str = "body",
) -> None:
    """A body with round corners: cross-sections along z that narrow at both ends."""
    for t in np.linspace(-1, 1, 25):
        w = half * (1 - abs(t) ** square) ** (1 / square) * (1 - taper * max(t, 0)) + 0.012
        s.box(vec(0, y, long * t), (w, high * (1 - 0.25 * abs(t) ** square), long / 20), mat, layer,
              group=group)


def cabin(s: Scene, half: float, front: float, back: float, y: float, high: float, roof: str) -> None:
    """Windows all round under a roof that is shorter than they are."""
    middle, long = (front + back) / 2, (front - back) / 2
    for t in np.linspace(0, 1, 6):
        inset = 0.045 * t
        s.box(vec(0, y + high * t, middle - 0.012 * t), (half - inset * 0.7, high / 9,
                                                         long - inset * 1.7),
              "glass", "cabin", group="glass")
    s.box(vec(0, y + high + 0.010, middle - 0.014), (half - 0.036, 0.014, long - 0.088), roof, "cabin",
          group="roof")
    for sign in (-1, 1):  # a streak of light over the windscreen
        s.box(vec(sign * half * 0.42, y + high * 0.55, front - 0.034), (0.012, 0.008, 0.026), "shine",
              "cabin", rot_x(38), "glass")


def lights(s: Scene, x: float, y: float, front: float, back: float) -> None:
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * x, y, front), (0.036, 0.024, 0.034), "lamp", "lights", group=f"f{sign}")
        s.box(vec(sign * x, y, back), (0.040, 0.020, 0.018), "brake", "lights", group=f"b{sign}")


COMMON = {"glass": GLASS, "shine": "#d8f0fa", "lamp": "#ffe58a", "brake": "#e8413c", "tyre": "#2f2d3a"}


def saloon(s: Scene, mat: str = "main", roof: str = "main") -> None:
    for x in (-0.195, 0.195):
        for z in (-0.27, 0.27):
            road_wheel(s, x, 0.085, z, 0.085)
    bodywork(s, 0.20, 0.46, 0.145, 0.060, mat, "body")
    bodywork(s, 0.17, 0.42, 0.205, 0.020, mat, "bonnet", 5)
    cabin(s, 0.165, 0.14, -0.27, 0.215, 0.075, roof)
    lights(s, 0.135, 0.175, 0.435, -0.452)
    for sign in (-1, 1):
        s.box(vec(sign * 0.215, 0.215, 0.10), (0.022, 0.014, 0.014), mat, "body", group=f"mirror{sign}")


def car(s: Scene, r: random.Random) -> Colours:
    saloon(s)
    for x in (-0.040, 0.040):
        for z, y, long in ((0.29, 0.228, 0.125), (-0.075, 0.317, 0.115), (-0.35, 0.228, 0.055)):
            s.box(vec(x, y, z), (0.020, 0.005, long), "eye_white", "stripes", group="stripe")
    s.box(vec(0, 0.275, -0.43), (0.185, 0.010, 0.040), "main", "wing", group="wing")
    for x in (-0.15, 0.15):
        s.box(vec(x, 0.245, -0.43), (0.010, 0.030, 0.020), "gunmetal", "wing", group="wingleg")
    return {"main": "#d23b3b", **COMMON}


def police(s: Scene, r: random.Random) -> Colours:
    saloon(s, "main", "eye_white")
    for sign in (-1, 1):
        s.box(vec(sign * 0.202, 0.150, -0.05), (0.008, 0.050, 0.16), "eye_white", "body",
              group=f"door{sign}")
    s.box(vec(0, 0.330, -0.07), (0.105, 0.012, 0.030), "gunmetal", "siren", group="bar")
    s.box(vec(-0.060, 0.346, -0.07), (0.042, 0.016, 0.026), "brake", "siren", group="red")
    s.box(vec(0.060, 0.346, -0.07), (0.042, 0.016, 0.026), "blue", "siren", group="blue")
    return {"main": "#2f3550", **COMMON, "blue": "#4aa3ff"}


def taxi(s: Scene, r: random.Random) -> Colours:
    saloon(s)
    for i, z in enumerate(np.linspace(-0.26, 0.22, 13)):
        for sign in (-1, 1):
            s.box(vec(sign * 0.205, 0.165 + 0.022 * (i % 2), z), (0.006, 0.011, 0.020), "outline",
                  "body",
                  group="check")
    s.box(vec(0, 0.340, -0.07), (0.060, 0.022, 0.026), "eye_white", "sign", group="sign")
    return {"main": "#f2bd32", **COMMON}


def racer(s: Scene, r: random.Random) -> Colours:
    """An open-wheel single-seater."""
    for x in (-0.20, 0.20):
        road_wheel(s, x, 0.090, 0.28, 0.080, 0.55)
        road_wheel(s, x * 1.02, 0.095, -0.29, 0.095, 0.70)
        for z in (0.28, -0.29):
            s.tube(vec(x, 0.10, z), vec(x * 0.2, 0.12, z - 0.05), 0.012, 0.012, "gunmetal", "body",
                   f"axle{x}{z}")
    for t in np.linspace(0, 1, 22):
        w = 0.040 + 0.055 * np.sin(np.pi * min(1.0, (1 - t) * 1.25)) + 0.015 * (1 - t)
        s.box(vec(0, 0.13 + 0.03 * (1 - t), -0.38 + 0.84 * t), (w, 0.045 + 0.02 * (1 - t), 0.026),
              "main",
              "body", group="nose")
    for sign in (-1, 1):
        s.box(vec(sign * 0.095, 0.115, -0.06), (0.058, 0.050, 0.13), "main", "body", group=f"pod{sign}")
        s.box(vec(sign * 0.095, 0.120, 0.075), (0.045, 0.034, 0.010), "outline", "body", group="intake")
    s.box(vec(0, 0.08, 0.455), (0.21, 0.012, 0.045), "eye_white", "wings", group="front")
    s.box(vec(0, 0.255, -0.42), (0.17, 0.014, 0.050), "eye_white", "wings", group="rear")
    for sign in (-1, 1):
        s.box(vec(sign * 0.17, 0.22, -0.42), (0.010, 0.055, 0.060), "main", "wings", group=f"end{sign}")
        s.box(vec(sign * 0.21, 0.09, 0.455), (0.010, 0.026, 0.055), "main", "wings", group=f"tip{sign}")
    s.ellipsoid(vec(0, 0.175, 0.03), (0.060, 0.020, 0.085), "outline", "body", group="cockpit")
    s.ellipsoid(vec(0, 0.220, 0.005), (0.050, 0.052, 0.055), "helmet", "driver")
    s.ellipsoid(vec(0, 0.222, 0.036), (0.040, 0.020, 0.030), "outline", "driver", group="visor")
    s.box(vec(0, 0.215, -0.12), (0.030, 0.045, 0.075), "main", "body", group="airbox")
    return {"main": "#d8333a", **COMMON, "helmet": "#f5c73a"}


def kart(s: Scene, r: random.Random) -> Colours:
    for x in (-0.22, 0.22):
        road_wheel(s, x, 0.085, 0.26, 0.085, 0.8)
        road_wheel(s, x, 0.100, -0.26, 0.100, 0.9)
    bodywork(s, 0.15, 0.36, 0.10, 0.035, "main", "body", 5)
    s.ellipsoid(vec(0, 0.13, 0.34), (0.19, 0.055, 0.095), "main", "body", group="bumper")
    s.box(vec(0, 0.165, 0.33), (0.06, 0.030, 0.045), "eye_white", "body", group="number")
    s.box(vec(0, 0.17, -0.12), (0.105, 0.060, 0.060), "leather", "seat")
    s.box(vec(0, 0.27, -0.19), (0.105, 0.100, 0.026), "leather", "seat", group="back")
    s.tube(vec(0, 0.13, 0.20), vec(0, 0.27, 0.08), 0.014, 0.014, "metal", "wheel", "column")
    for a in np.linspace(0, 360, 20):
        s.ellipsoid(vec(0, 0.275, 0.075) + rot_x(-45) @ rot_z(a) @ vec(0, 0.062, 0), (0.015,) * 3,
                    "outline", "wheel", group="rim")
    s.box(vec(0, 0.15, -0.33), (0.095, 0.060, 0.050), "gunmetal", "engine")
    for x in (-0.055, 0.055):
        s.tube(vec(x, 0.18, -0.36), vec(x, 0.21, -0.45), 0.024, 0.028, "metal", "engine", f"pipe{x}")
    return {"main": "#3f86d8", **COMMON}


def truck(s: Scene, r: random.Random) -> Colours:
    for x in (-0.19, 0.19):
        for z in (-0.36, -0.19, 0.31):
            road_wheel(s, x, 0.09, z, 0.09)
    s.box(vec(0, 0.12, -0.02), (0.16, 0.028, 0.44), "gunmetal", "frame")
    s.box(vec(0, 0.32, -0.15), (0.205, 0.17, 0.315), "bone", "cargo")
    for z in np.linspace(-0.40, 0.10, 6):  # ribs of the box
        s.box(vec(0, 0.32, z), (0.212, 0.176, 0.010), "bone", "cargo", group=f"rib{z:.2f}")
    s.box(vec(0, 0.22, -0.15), (0.209, 0.022, 0.318), "main", "cargo", group="band")
    s.box(vec(0, 0.21, 0.31), (0.195, 0.095, 0.115), "main", "cabin", group="cab")
    s.box(vec(0, 0.335, 0.29), (0.180, 0.050, 0.085), "glass", "cabin", group="glass")
    s.box(vec(0, 0.395, 0.275), (0.175, 0.016, 0.070), "main", "cabin", group="roof")
    s.box(vec(0, 0.200, 0.430), (0.115, 0.045, 0.010), "gunmetal", "cabin", group="grille")
    s.box(vec(0, 0.110, 0.430), (0.200, 0.026, 0.020), "metal", "cabin", group="bumper")
    lights(s, 0.155, 0.165, 0.428, -0.468)
    return {"main": "#d9a52e", **COMMON}


def ambulance(s: Scene, r: random.Random) -> Colours:
    for x in (-0.19, 0.19):
        for z in (-0.28, 0.28):
            road_wheel(s, x, 0.09, z, 0.09)
    s.box(vec(0, 0.27, -0.12), (0.205, 0.17, 0.33), "main", "body", group="box")
    s.box(vec(0, 0.19, 0.29), (0.19, 0.09, 0.145), "main", "body", group="cab")
    s.box(vec(0, 0.325, 0.235), (0.176, 0.050, 0.060), "glass", "cabin", rot_x(-16), "glass")
    s.box(vec(0, 0.20, -0.02), (0.209, 0.022, 0.43), "brake", "body", group="band")
    for a, b in ((0.095, 0.032), (0.032, 0.095)):
        s.box(vec(0, 0.444, -0.16), (a, 0.006, b), "brake", "body", group="cross")
        for sign in (-1, 1):
            s.box(vec(sign * 0.208, 0.33, -0.16), (0.006, a * 0.62, b * 0.62), "brake", "body",
                  group="cross")
    for x, mat in ((-0.10, "brake"), (0.10, "blue")):
        s.ellipsoid(vec(x, 0.455, 0.16), (0.045, 0.030, 0.030), mat, "siren", group=mat)
    lights(s, 0.145, 0.170, 0.430, -0.452)
    return {"main": "#eef1f4", **COMMON, "blue": "#4aa3ff"}


def bus(s: Scene, r: random.Random) -> Colours:
    for x in (-0.18, 0.18):
        for z in (-0.30, 0.28):
            road_wheel(s, x, 0.085, z, 0.085)
    bodywork(s, 0.195, 0.47, 0.18, 0.105, "main", "body", 9)
    bodywork(s, 0.198, 0.465, 0.325, 0.052, "glass", "glass", 9, layer="windows")
    for z in np.linspace(-0.38, 0.36, 8):
        s.box(vec(0, 0.325, z), (0.205, 0.054, 0.014), "main", "body", group=f"post{z:.2f}")
    bodywork(s, 0.198, 0.468, 0.400, 0.028, "main", "roof", 9)
    for z in (-0.22, 0.16):
        s.box(vec(0, 0.435, z), (0.085, 0.014, 0.070), "bone", "roof", group=f"hatch{z}")
    s.box(vec(0, 0.215, -0.02), (0.209, 0.014, 0.42), "bone", "body", group="band")
    lights(s, 0.140, 0.155, 0.462, -0.470)
    return {"main": "#f0a732", **COMMON}


def tractor(s: Scene, r: random.Random) -> Colours:
    for x in (-0.22, 0.22):
        road_wheel(s, x, 0.20, -0.20, 0.20, 0.42)
        road_wheel(s, x * 0.82, 0.11, 0.27, 0.11, 0.45)
        for a in np.arange(0, 360, 24):
            s.box(vec(x, 0.20, -0.20) + rot_x(float(a)) @ vec(0, 0.195, 0), (0.060, 0.014, 0.018),
                  "tyre",
                  "wheels", rot_x(float(a)), f"lug{a}")
        s.ellipsoid(vec(x * 1.42, 0.20, -0.20), (0.012, 0.085, 0.085), "rim", "wheels", group=f"rim{x}")
        s.ellipsoid(vec(x * 1.05, 0.11, 0.27), (0.014, 0.050, 0.050), "rim", "wheels", group=f"rf{x}")
        s.box(vec(x * 0.93, 0.415, -0.20), (0.072, 0.014, 0.135), "main", "body", group=f"mud{x}")
    s.box(vec(0, 0.25, 0.16), (0.095, 0.095, 0.21), "main", "body", group="hood")
    s.box(vec(0, 0.24, 0.378), (0.075, 0.070, 0.010), "gunmetal", "body", group="grille")
    s.box(vec(0, 0.13, 0.05), (0.080, 0.050, 0.32), "gunmetal", "body", group="frame")
    s.tube(vec(0.055, 0.33, 0.24), vec(0.055, 0.52, 0.24), 0.020, 0.018, "gunmetal", "pipe")
    s.box(vec(0, 0.29, -0.23), (0.080, 0.030, 0.060), "leather", "seat")
    s.box(vec(0, 0.36, -0.29), (0.080, 0.070, 0.016), "leather", "seat", group="back")
    for x in (-0.13, 0.13):
        for z in (-0.33, -0.04):
            s.tube(vec(x, 0.30, z), vec(x, 0.60, z), 0.013, 0.013, "gunmetal", "cabin", f"post{x}{z}")
    s.box(vec(0, 0.615, -0.185), (0.165, 0.016, 0.185), "main", "cabin", group="roof")
    for x in (-0.055, 0.055):
        s.ellipsoid(vec(x, 0.285, 0.380), (0.022, 0.022, 0.014), "lamp", "lights", group=f"l{x}")
    return {"main": "#3f9a4a", **COMMON, "rim": "#f2c230"}


VEHICLES: list[tuple[str, str, Builder]] = [
    ("police_car", r"(?:carro|viatura)s? (?:d[ae] )?policia\w*|\bviatura|police car", police),
    ("racer", r"carros? de (?:corrida|formula)|formula (?:1|um)\b|\bf1\b|race car|racing car", racer),
    ("taxi", r"\btaxi", taxi), ("ambulance", r"ambulanc", ambulance), ("bus", r"\bonibus|\bbus\b", bus),
    ("tractor", r"\btrator|\btractor", tractor), ("kart", r"\bkarts?\b", kart),
    ("truck", r"caminhao|caminhoes|\btruck", truck),
    ("car", r"\bcarros?\b|\bcar\b|automovel", car),
]
