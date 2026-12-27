"""Clothes, shoes, hats, masks and jewels on their own, as an inventory shows them.

Each builder faces +z. ``WARDROBE`` turns it to the angle at which it is shown.
"""

from __future__ import annotations

import random
from itertools import pairwise

import numpy as np

from spriteforge.render.goods import loop, round_wall
from spriteforge.render.kitchen import lathe
from spriteforge.render.landmarks import Builder, Colours
from spriteforge.render.oddments import chain
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Profile = list[tuple[float, float]]
TORSO: Profile = [(0.10, 0.190), (0.30, 0.180), (0.52, 0.205), (0.62, 0.185), (0.66, 0.110)]


def drape(s: Scene, profile: Profile, mat: str, group: str, deep: float = 0.085, x: float = 0,
          folds: float = 0) -> None:
    """Flat cloth from pairs of height and half width, bottom first; ``folds`` waves its lower edge."""
    ys, ws = [p[0] for p in profile], [p[1] for p in profile]
    for y in np.linspace(ys[0], ys[-1], max(6, int((ys[-1] - ys[0]) / 0.016))):
        w = float(np.interp(y, ys, ws))
        s.ellipsoid(vec(x, y, 0), (w, 0.022, deep), mat, "body", group=group, shade=(1, 0.2, 1))
        if folds:
            loose = 1 - (y - ys[0]) / (ys[-1] - ys[0])
            for k in np.linspace(-0.8, 0.8, 5):
                s.ellipsoid(vec(x + k * w, y, deep * 0.62), (w * 0.12, 0.022,
                            deep * folds * loose + 0.012),
                            mat, "body", group=f"{group}fold{k:.1f}", shade=(1, 0.2, 1))


def sleeves(s: Scene, mat: str, long: float, ra: float = 0.074, rb: float = 0.062, lean: float = 30,
            cuff: str | None = None) -> None:
    for sign in (-1, 1):
        a = vec(sign * 0.175, 0.590, 0)
        b = a + rot_z(sign * lean) @ vec(0, -long, 0)
        s.tube(a, b, ra, rb, mat, "sleeves", f"sleeve{sign}")
        if cuff:
            s.tube(b + (a - b) * 0.10, b, rb + 0.007, rb + 0.007, cuff, "sleeves", f"cuff{sign}")


def buttons(s: Scene, mat: str, low: float, high: float, count: int, x: float = 0,
            z: float = 0.092) -> None:
    for i, y in enumerate(np.linspace(low, high, count)):
        s.ellipsoid(vec(x, y, z), (0.014, 0.014, 0.008), mat, "body", group=f"button{i}")


def lapels(s: Scene, mat: str, low: float = 0.38, inside: str = "eye_white") -> None:
    """An open collar with what is worn below."""
    for t in np.linspace(0, 1, 12):
        s.box(vec(0, low + (0.655 - low) * t, 0.086), (0.008 + 0.070 * t, 0.014, 0.010), inside, "body",
              group="inside")
    for sign in (-1, 1):
        s.tube(vec(sign * 0.018, low, 0.098), vec(sign * 0.105, 0.650, 0.080), 0.018, 0.036, mat, "body",
               f"lapel{sign}", flat=0.5)


# --- shirts, coats and dresses ----------------------------------------------------------------------
def t_shirt(s: Scene, r: random.Random) -> Colours:
    drape(s, TORSO, "main", "shirt")
    sleeves(s, "main", 0.17, 0.090, 0.092, 48)
    loop(s, vec(0, 0.655, 0.02), 0.088, 0.018, "trim", "collar", rot_x(66))
    s.ellipsoid(vec(0, 0.655, 0.02), (0.076, 0.016, 0.056), "outline", "body", group="neck")
    return {"main": "#3a8ac8", "trim": "#e4e8f0"}


def shirt(s: Scene, r: random.Random) -> Colours:
    drape(s, TORSO, "main", "shirt")
    sleeves(s, "main", 0.42, 0.078, 0.056, 24, "main")
    s.box(vec(0, 0.36, 0.084), (0.018, 0.26, 0.008), "main", "body", group="placket")
    buttons(s, "metal", 0.15, 0.56, 5)
    for sign in (-1, 1):
        s.box(vec(sign * 0.052, 0.640, 0.066), (0.056, 0.022, 0.022), "main", "body", rot_z(sign * 30),
              f"collar{sign}")
    s.box(vec(0.095, 0.47, 0.082), (0.044, 0.048, 0.008), "main", "body", group="pocket")
    s.ellipsoid(vec(0, 0.668, 0.0), (0.066, 0.016, 0.050), "outline", "body", group="neck")
    return {"main": "#e8ecf4"}


def jersey(s: Scene, r: random.Random) -> Colours:
    drape(s, TORSO, "main", "shirt")
    sleeves(s, "main", 0.17, 0.090, 0.092, 48, "trim")
    loop(s, vec(0, 0.655, 0.02), 0.088, 0.018, "trim", "collar", rot_x(66))
    s.ellipsoid(vec(0, 0.655, 0.02), (0.076, 0.016, 0.056), "outline", "body", group="neck")
    s.tube(vec(-0.045, 0.24, 0.084), vec(-0.045, 0.46, 0.090), 0.020, 0.020, "trim", "body", "one")
    s.tube(vec(-0.045, 0.46, 0.090), vec(-0.085, 0.42, 0.088), 0.018, 0.016, "trim", "body", "one")
    loop(s, vec(0.060, 0.35, 0.088), 0.060, 0.019, "trim", "zero")
    s.ellipsoid(vec(0.11, 0.56, 0.088), (0.024, 0.028, 0.008), "gold", "body", group="badge")
    return {"main": "#f0c82a", "trim": "#2f8a4a"}


def jacket(s: Scene, r: random.Random) -> Colours:
    drape(s, [(0.12, 0.185), (0.30, 0.190), (0.52, 0.215), (0.62, 0.190), (0.66, 0.110)], "main",
          "coat", 0.10)
    sleeves(s, "main", 0.42, 0.086, 0.064, 24, "dark")
    s.box(vec(0, 0.135, 0), (0.195, 0.026, 0.106), "dark", "body", group="hem")
    s.box(vec(0, 0.35, 0.100), (0.010, 0.215, 0.008), "metal", "body", group="zip")
    for sign in (-1, 1):
        s.box(vec(sign * 0.115, 0.27, 0.100), (0.044, 0.010, 0.008), "metal", "body", rot_z(sign * 40),
              f"pocket{sign}")
        s.tube(vec(sign * 0.020, 0.52, 0.112), vec(sign * 0.105, 0.655, 0.070), 0.030, 0.044, "dark",
               "body",
               f"lapel{sign}", flat=0.5)
    s.ellipsoid(vec(0, 0.655, 0.02), (0.066, 0.016, 0.056), "outline", "body", group="neck")
    return {"main": "#6a4030", "dark": "#43261f"}


def coat(s: Scene, r: random.Random) -> Colours:
    drape(s, [(0.0, 0.255), (0.30, 0.185), (0.52, 0.210), (0.62, 0.190), (0.66, 0.110)], "main",
          "coat", 0.10)
    sleeves(s, "main", 0.42, 0.086, 0.070, 22, "dark")
    lapels(s, "dark", 0.42, "cape")
    s.box(vec(0, 0.20, 0.100), (0.008, 0.20, 0.010), "outline", "body", group="split")
    buttons(s, "gold", 0.18, 0.40, 4, 0.050, 0.104)
    buttons(s, "gold", 0.18, 0.40, 4, -0.050, 0.104)
    s.box(vec(0, 0.315, 0), (0.190, 0.020, 0.106), "dark", "body", group="belt")
    return {"main": "#b08a5a", "dark": "#7a5a38", "cape": "#8a3038"}


def suit(s: Scene, r: random.Random) -> Colours:
    drape(s, [(0.10, 0.200), (0.30, 0.178), (0.52, 0.212), (0.62, 0.195), (0.66, 0.110)], "main", "coat")
    sleeves(s, "main", 0.42, 0.080, 0.060, 22)
    lapels(s, "dark", 0.34)
    s.tube(vec(0, 0.625, 0.100), vec(0, 0.42, 0.104), 0.016, 0.030, "cape", "body", "tie", flat=0.5)
    s.ellipsoid(vec(0, 0.635, 0.102), (0.024, 0.020, 0.014), "cape", "body", group="knot")
    buttons(s, "gold", 0.22, 0.31, 2)
    s.box(vec(0.125, 0.49, 0.090), (0.034, 0.012, 0.008), "eye_white", "body", rot_z(12), "handkerchief")
    return {"main": "#343a52", "dark": "#232738", "cape": "#c8303a"}


def dress(s: Scene, r: random.Random) -> Colours:
    drape(s, [(0.0, 0.330), (0.20, 0.235), (0.36, 0.120), (0.50, 0.158), (0.58, 0.150)], "main",
          "dress", 0.12,
          folds=0.5)
    s.ellipsoid(vec(0, 0.365, 0), (0.134, 0.028, 0.124), "trim", "body", group="sash")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.042, 0.370, 0.122), (0.040, 0.026, 0.018), "trim", "body",
                    rot_z(sign * 20), f"bow{sign}")
        s.ellipsoid(vec(sign * 0.165, 0.560, 0), (0.070, 0.062, 0.070), "main", "body",
                    group=f"puff{sign}")
        s.tube(vec(sign * 0.090, 0.570, 0.04), vec(sign * 0.090, 0.640, 0.0), 0.030, 0.026, "main",
               "body",
               f"strap{sign}")
    return {"main": "#d8487a", "trim": "#ffd2e2"}


def skirt(s: Scene, r: random.Random) -> Colours:
    drape(s, [(0.02, 0.330), (0.24, 0.245), (0.42, 0.160)], "main", "skirt", 0.13, folds=0.5)
    s.box(vec(0, 0.440, 0), (0.158, 0.028, 0.110), "trim", "body", group="band")
    s.ellipsoid(vec(0.09, 0.440, 0.112), (0.018, 0.018, 0.010), "gold", "body", group="button")
    return {"main": "#8a4ac8", "trim": "#5a2f8a"}


def trousers(s: Scene, r: random.Random, low: float = 0.0, flare: float = 0.078) -> Colours:
    for sign in (-1, 1):
        drape(s, [(low, flare), (0.34, 0.088), (0.50, 0.098)], "main", f"leg{sign}", 0.082, sign * 0.090)
        s.box(vec(sign * 0.090, low + 0.018, 0), (flare + 0.006, 0.020, 0.086), "trim", "body",
              group=f"hem{sign}")
        s.box(vec(sign * 0.120, 0.555, 0.088), (0.038, 0.010, 0.006), "trim", "body", rot_z(sign * 28),
              f"pocket{sign}")
    drape(s, [(0.44, 0.184), (0.62, 0.166)], "main", "hips", 0.092)
    s.box(vec(0, 0.635, 0), (0.172, 0.028, 0.096), "leather", "body", group="belt")
    s.box(vec(0, 0.635, 0.098), (0.036, 0.032, 0.008), "gold", "body", group="buckle")
    s.box(vec(0, 0.55, 0.092), (0.006, 0.060, 0.006), "trim", "body", group="fly")
    return {"main": "#3a5a98", "trim": "#28406f"}


def shorts(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        drape(s, [(0.0, 0.140), (0.20, 0.118)], "main", f"leg{sign}", 0.100, sign * 0.128)
        s.box(vec(sign * 0.130, 0.018, 0), (0.146, 0.018, 0.104), "trim", "body", group=f"hem{sign}")
        s.box(vec(sign * 0.160, 0.255, 0.104), (0.050, 0.010, 0.006), "trim", "body", rot_z(sign * 32),
              f"pocket{sign}")
    drape(s, [(0.17, 0.246), (0.34, 0.205)], "main", "hips", 0.104)
    s.box(vec(0, 0.350, 0), (0.210, 0.024, 0.108), "trim", "body", group="band")
    for sign in (-1, 1):
        s.tube(vec(0, 0.345, 0.112), vec(sign * 0.034, 0.235, 0.114), 0.009, 0.009, "eye_white", "body",
               f"lace{sign}")
    return {"main": "#3f9a86", "trim": "#2a6a62"}


def trunks(s: Scene, r: random.Random) -> Colours:
    """Swimming briefs laid out flat."""
    for t in np.linspace(0, 1, 16):
        s.box(vec(0, 0.03 + 0.25 * t, 0), (0.060 + 0.225 * t ** 0.8, 0.012, 0.040), "main", "body",
              group="cloth")
    s.box(vec(0, 0.295, 0), (0.290, 0.022, 0.044), "trim", "body", group="band")
    for sign in (-1, 1):
        s.box(vec(sign * 0.215, 0.215, 0.036), (0.016, 0.066, 0.012), "trim", "body", rot_z(sign * -8),
              f"stripe{sign}")
        s.tube(vec(0, 0.29, 0.046), vec(sign * 0.030, 0.20, 0.046), 0.008, 0.008, "eye_white", "body",
               f"lace{sign}")
    return {"main": "#2a6fc0", "trim": "#f0c84a"}


def pyjamas(s: Scene, r: random.Random) -> Colours:
    """A striped shirt over its trousers."""
    for sign in (-1, 1):
        drape(s, [(-0.26, 0.082), (0.14, 0.092)], "main", f"leg{sign}", 0.074, sign * 0.092)
        for x in (0.055, 0.125):
            s.box(vec(sign * x, -0.08, 0.070), (0.010, 0.170, 0.010), "trim", "body",
                  group=f"line{sign}{x}")
        s.box(vec(sign * 0.092, -0.255, 0), (0.090, 0.016, 0.080), "trim", "body", group=f"hem{sign}")
    drape(s, TORSO, "main", "shirt", 0.092)
    sleeves(s, "main", 0.40, 0.080, 0.062, 26, "trim")
    for x in (-0.130, -0.065, 0.065, 0.130):
        s.box(vec(x, 0.34, 0.086), (0.010, 0.215, 0.010), "trim", "body", group=f"stripe{x}")
    buttons(s, "eye_white", 0.17, 0.54, 4, 0, 0.098)
    for sign in (-1, 1):
        s.box(vec(sign * 0.056, 0.636, 0.070), (0.062, 0.024, 0.024), "trim", "body", rot_z(sign * 30),
              f"collar{sign}")
    s.ellipsoid(vec(0, 0.668, 0.0), (0.066, 0.016, 0.050), "outline", "body", group="neck")
    return {"main": "#a8c8ec", "trim": "#4a72b8"}


def overalls(s: Scene, r: random.Random) -> Colours:
    trousers(s, r)
    drape(s, [(0.60, 0.150), (0.80, 0.115)], "main", "bib", 0.080)
    s.box(vec(0, 0.715, 0.080), (0.060, 0.042, 0.010), "trim", "body", group="pocket2")
    for sign in (-1, 1):
        chain(s, [vec(sign * 0.095, 0.79, 0.070), vec(sign * 0.105, 0.91, 0.02), vec(sign * 0.10, 0.80,
              -0.08)],
              0.022, 0.022, "main", f"strap{sign}")
        s.ellipsoid(vec(sign * 0.095, 0.785, 0.092), (0.020, 0.020, 0.010), "gold", "body",
                    group=f"clip{sign}")
    return {"main": "#3a6ab0", "trim": "#28487a", "leather": "#28487a"}


def lab_coat(s: Scene, r: random.Random) -> Colours:
    drape(s, [(0.0, 0.235), (0.30, 0.190), (0.52, 0.208), (0.62, 0.190), (0.66, 0.110)], "main",
          "coat", 0.095)
    sleeves(s, "main", 0.42, 0.082, 0.066, 22)
    lapels(s, "main", 0.42, "sky")
    s.box(vec(0, 0.20, 0.096), (0.006, 0.20, 0.008), "outline", "body", group="split")
    buttons(s, "outline", 0.16, 0.38, 3, 0.030, 0.098)
    for sign in (-1, 1):
        s.box(vec(sign * 0.125, 0.20, 0.094), (0.050, 0.052, 0.008), "main", "body",
              group=f"pocket{sign}")
    s.box(vec(0.110, 0.49, 0.092), (0.044, 0.044, 0.008), "main", "body", group="pocket")
    for x, mat in ((0.095, "cape"), (0.120, "sky")):
        s.box(vec(x, 0.545, 0.096), (0.007, 0.024, 0.006), mat, "body", group=f"pen{x}")
    return {"main": "#eef2f6", "sky": "#5aa0d8", "cape": "#d8403a"}


def kimono(s: Scene, r: random.Random) -> Colours:
    drape(s, [(0.0, 0.210), (0.30, 0.185), (0.52, 0.205), (0.62, 0.190), (0.66, 0.110)], "main", "robe")
    for sign in (-1, 1):  # wide sleeves that hang
        for t in np.linspace(0, 1, 13):
            s.box(vec(sign * (0.17 + 0.24 * t), 0.565 - 0.03 * t - 0.055 * t, 0), (0.014,
                  0.058 + 0.070 * t, 0.058),
                  "main", "sleeves", group=f"sleeve{sign}")
        s.box(vec(sign * 0.418, 0.480, 0), (0.010, 0.128, 0.062), "trim", "sleeves", group=f"edge{sign}")
    s.tube(vec(-0.080, 0.655, 0.070), vec(0.055, 0.36, 0.092), 0.026, 0.026, "trim", "body", "fold1")
    s.tube(vec(0.080, 0.655, 0.070), vec(-0.010, 0.47, 0.090), 0.026, 0.026, "trim", "body", "fold2")
    s.box(vec(0, 0.315, 0), (0.194, 0.050, 0.098), "obi", "body", group="obi")
    s.box(vec(0, 0.315, 0.004), (0.196, 0.010, 0.100), "gold", "body", group="cord")
    s.box(vec(0.055, 0.13, 0.088), (0.008, 0.13, 0.008), "trim", "body", group="hem")
    for x, y in ((-0.10, 0.12), (0.12, 0.18), (-0.13, 0.50), (-0.05, 0.05)):
        s.ellipsoid(vec(x, y, 0.088), (0.030, 0.030, 0.008), "trim", "body", group=f"flower{x}")
    return {"main": "#b83250", "trim": "#f8d8dc", "obi": "#2f3a6a"}


def robe(s: Scene, r: random.Random) -> Colours:
    drape(s, [(0.0, 0.290), (0.30, 0.190), (0.52, 0.205), (0.62, 0.180), (0.66, 0.110)], "main",
          "robe", 0.11,
          folds=0.4)
    sleeves(s, "main", 0.38, 0.080, 0.112, 34, "gold")
    s.box(vec(0, 0.345, 0), (0.190, 0.022, 0.110), "gold", "body", group="belt")
    s.box(vec(0, 0.17, 0.120), (0.034, 0.17, 0.010), "gold", "body", group="stole")
    loop(s, vec(0, 0.655, 0.0), 0.110, 0.044, "main", "hood", rot_x(70))
    s.ellipsoid(vec(0, 0.560, 0.098), (0.030, 0.036, 0.016), "glow", "body", group="gem")
    for x, y in ((-0.14, 0.12), (0.15, 0.20), (-0.11, 0.24), (0.12, 0.07)):
        s.ellipsoid(vec(x, y, 0.130), (0.018, 0.018, 0.008), "gold", "body", group=f"star{x}")
    return {"main": "#4a4ab0", "glow": "#7fe8f8"}


def tunic(s: Scene, r: random.Random) -> Colours:
    drape(s, [(0.02, 0.240), (0.30, 0.170), (0.52, 0.200), (0.62, 0.185), (0.66, 0.110)], "main",
          "tunic")
    sleeves(s, "main", 0.20, 0.088, 0.090, 44, "trim")
    s.box(vec(0, 0.325, 0), (0.178, 0.026, 0.096), "leather", "body", group="belt")
    s.ellipsoid(vec(0, 0.325, 0.098), (0.034, 0.034, 0.012), "gold", "body", group="buckle")
    s.ellipsoid(vec(0, 0.040, 0), (0.246, 0.024, 0.094), "trim", "body", group="hem")
    s.tube(vec(0, 0.64, 0.072), vec(0, 0.50, 0.092), 0.034, 0.008, "outline", "body", "neck")
    for y in (0.60, 0.55):
        s.box(vec(0, y, 0.098), (0.034, 0.007, 0.006), "bone", "body", rot_z(18), "lace")
    return {"main": "#4a8a4a", "trim": "#c8b060"}


def bikini(s: Scene, r: random.Random) -> Colours:
    """Both pieces laid out flat, as a shop shows them."""
    for sign in (-1, 1):
        for t in np.linspace(0, 1, 12):
            s.box(vec(sign * 0.105, 0.42 + 0.15 * t, 0), (0.090 * (1 - t) + 0.010, 0.010, 0.022),
                  "main", "body",
                  group=f"cup{sign}")
        s.ellipsoid(vec(sign * 0.105, 0.455, 0.022), (0.016, 0.016, 0.008), "trim", "body",
                    group=f"dot{sign}")
        s.tube(vec(sign * 0.105, 0.57, 0), vec(sign * 0.030, 0.74, 0), 0.010, 0.010, "trim", "body",
               f"string{sign}")
        s.tube(vec(sign * 0.19, 0.42, 0), vec(sign * 0.33, 0.39, 0), 0.010, 0.010, "trim", "body",
               f"side{sign}")
        s.ellipsoid(vec(sign * 0.215, 0.235, 0.010), (0.040, 0.020, 0.012), "trim", "body",
                    rot_z(sign * 24), f"bow{sign}")
    for t in np.linspace(0, 1, 14):
        s.box(vec(0, 0.07 + 0.17 * t, 0), (0.035 + 0.165 * t ** 1.6, 0.010, 0.022), "main", "body",
              group="low")
    return {"main": "#f0587a", "trim": "#fff0c8"}


# --- shoes ------------------------------------------------------------------------------------------
def pair(s: Scene) -> tuple[Vec, Vec]:
    return vec(-0.13, 0, 0.04), vec(0.14, 0, -0.04)


def sneakers(s: Scene, r: random.Random) -> Colours:
    for i, at in enumerate(pair(s)):
        s.ellipsoid(at + vec(0, 0.038, 0), (0.098, 0.040, 0.240), "eye_white", "body", group=f"sole{i}")
        s.ellipsoid(at + vec(0, 0.105, 0.055), (0.088, 0.072, 0.168), "main", "body", group=f"shoe{i}")
        s.ellipsoid(at + vec(0, 0.145, -0.110), (0.088, 0.110, 0.105), "main", "body", group=f"shoe{i}")
        s.ellipsoid(at + vec(0, 0.225, -0.120), (0.066, 0.038, 0.078), "outline", "body", group=f"in{i}")
        s.ellipsoid(at + vec(0, 0.070, 0.175), (0.080, 0.050, 0.070), "eye_white", "body",
                    group=f"toe{i}")
        for k in range(3):
            s.box(at + vec(0, 0.192 - 0.018 * k, -0.010 + 0.050 * k), (0.052, 0.010, 0.012),
                  "eye_white", "body",
                  rot_x(24), f"lace{i}{k}")
        for sign in (-1, 1):
            s.tube(at + vec(sign * 0.090, 0.075, 0.04), at + vec(sign * 0.090, 0.150, -0.09), 0.014,
                   0.022,
                   "eye_white", "body", f"stripe{i}{sign}")
    return {"main": "#d8342e"}


def slippers(s: Scene, r: random.Random) -> Colours:
    for i, at in enumerate(pair(s)):
        for z, w in ((-0.14, 0.078), (-0.05, 0.080), (0.05, 0.092), (0.13, 0.094)):
            s.ellipsoid(at + vec(0, 0.030, z), (w, 0.030, 0.100), "main", "body", group=f"sole{i}")
            s.ellipsoid(at + vec(0, 0.050, z), (w * 0.86, 0.018, 0.088), "pale", "body", group=f"top{i}")
        for sign in (-1, 1):
            chain(s, [at + vec(0, 0.065, 0.16), at + vec(sign * 0.040, 0.125, 0.08),
                      at + vec(sign * 0.084, 0.060, -0.02)], 0.020, 0.022, "main", f"strap{i}{sign}")
    return {"main": "#2f8ac8", "pale": "#e8f0f8"}


def sandals(s: Scene, r: random.Random) -> Colours:
    for i, at in enumerate(pair(s)):
        for z, w in ((-0.14, 0.078), (-0.05, 0.078), (0.05, 0.090), (0.13, 0.090)):
            s.ellipsoid(at + vec(0, 0.028, z), (w, 0.028, 0.100), "wood", "body", group=f"sole{i}")
        for z, high in ((0.13, 0.095), (0.03, 0.120), (-0.13, 0.190)):
            for a in np.linspace(-90, 90, 13):
                d = vec(0.086 * np.sin(np.radians(a)), 0.045 + (high - 0.045) * np.cos(np.radians(a)), z)
                s.ellipsoid(at + d, (0.020, 0.018, 0.024), "main", "body", group=f"strap{i}{z}")
        s.ellipsoid(at + vec(0.050, 0.110, 0.045), (0.018, 0.018, 0.012), "gold", "body",
                    group=f"buckle{i}")
    return {"main": "#a8683a", "wood": "#7a4a2c"}


def dress_shoes(s: Scene, r: random.Random) -> Colours:
    for i, at in enumerate(pair(s)):
        s.ellipsoid(at + vec(0, 0.022, 0.03), (0.084, 0.022, 0.230), "wood", "body", group=f"sole{i}")
        s.box(at + vec(0, 0.022, -0.155), (0.066, 0.024, 0.055), "wood", "body", group=f"heel{i}")
        s.ellipsoid(at + vec(0, 0.080, 0.075), (0.078, 0.056, 0.170), "main", "body", group=f"shoe{i}")
        s.ellipsoid(at + vec(0, 0.110, -0.110), (0.074, 0.084, 0.105), "main", "body", group=f"shoe{i}")
        s.ellipsoid(at + vec(0, 0.172, -0.115), (0.054, 0.030, 0.074), "outline", "body", group=f"in{i}")
        s.ellipsoid(at + vec(-0.026, 0.118, 0.140), (0.022, 0.012, 0.044), "eye_white", "body",
                    group=f"shine{i}")
        for k in range(2):
            s.box(at + vec(0, 0.150 - 0.012 * k, 0.0 + 0.040 * k), (0.036, 0.007, 0.010), "gold", "body",
                  rot_x(20), f"lace{i}{k}")
    return {"main": "#4a2a22", "wood": "#2a1a1c"}


def high_heels(s: Scene, r: random.Random) -> Colours:
    for i, at in enumerate(pair(s)):
        spots = [(0.200, 0.035, 0.040), (0.13, 0.040, 0.062), (0.05, 0.065, 0.058),
                 (-0.04, 0.125, 0.044), (-0.12, 0.185, 0.046), (-0.17, 0.205, 0.046)]
        for (z, y, w), (zz, yy, ww) in pairwise(spots):
            for t in np.linspace(0, 1, 6):
                s.ellipsoid(at + vec(0, y + (yy - y) * t, z + (zz - z) * t),
                            (w + (ww - w) * t, 0.022, 0.034), "main", "body", group=f"sole{i}")
        s.ellipsoid(at + vec(0, 0.065, 0.145), (0.064, 0.044, 0.080), "main", "body", group=f"toe{i}")
        for t in np.linspace(0, 1, 8):
            for sign in (-1, 1):
                s.ellipsoid(at + vec(sign * (0.056 - 0.012 * t), 0.075 + 0.160 * t, 0.09 - 0.24 * t),
                            (0.016, 0.034, 0.026), "main", "body", group=f"side{i}{sign}")
        s.ellipsoid(at + vec(0, 0.240, -0.185), (0.046, 0.048, 0.022), "main", "body", group=f"back{i}")
        s.tube(at + vec(0, 0.195, -0.180), at + vec(0, 0.0, -0.170), 0.030, 0.013, "main", "body",
               f"heel{i}")
    return {"main": "#d2283c"}


def socks(s: Scene, r: random.Random) -> Colours:
    for i, (x, z) in enumerate(((-0.13, 0.0), (0.13, -0.05))):
        at = vec(x, 0, z)
        s.tube(at + vec(0, 0.50, -0.06), at + vec(0, 0.14, -0.06), 0.078, 0.070, "main", "body",
               f"leg{i}")
        s.ellipsoid(at + vec(0, 0.085, 0.045), (0.072, 0.070, 0.150), "main", "body", group=f"leg{i}")
        s.ellipsoid(at + vec(0, 0.080, 0.150), (0.062, 0.056, 0.062), "trim", "body", group=f"toe{i}")
        s.ellipsoid(at + vec(0, 0.095, -0.100), (0.060, 0.062, 0.046), "trim", "body", group=f"heel{i}")
        for y in (0.49, 0.41, 0.35):
            s.tube(at + vec(0, y, -0.06), at + vec(0, y - 0.006, -0.06), 0.082, 0.082, "trim", "body",
                   f"band{i}{y}")
    return {"main": "#eef0f4", "trim": "#d8403a"}


# --- around the neck --------------------------------------------------------------------------------
def scarf(s: Scene, r: random.Random) -> Colours:
    for y, w in ((0.52, 0.215), (0.58, 0.200)):
        for a in range(0, 360, 10):
            d = rot_y(a) @ vec(0, 0, w)
            s.ellipsoid(vec(d[0], y + 0.02 * np.cos(np.radians(a)), d[2] * 0.72), (0.060, 0.052,
                        0.056), "main",
                        "body", group=f"ring{y}")
    for i, (x, low) in enumerate(((-0.08, 0.06), (0.07, 0.16))):
        for k, y in enumerate(np.linspace(low, 0.50, 14)):
            s.box(vec(x, y, 0.185 + 0.02 * i), (0.066, 0.018, 0.024), "trim" if k % 5 in (1,
                  2) else "main",
                  "body", group=f"end{i}{k % 5 in (1, 2)}")
        for dx in np.linspace(-0.05, 0.05, 5):
            s.tube(vec(x + dx, low, 0.185 + 0.02 * i), vec(x + dx, low - 0.055, 0.185), 0.009, 0.007,
                   "trim",
                   "body", f"fringe{i}")
    return {"main": "#c8303a", "trim": "#ffe0a0"}


def necktie(s: Scene, r: random.Random) -> Colours:
    s.box(vec(0, 0.74, 0), (0.050, 0.044, 0.032), "main", "body", group="knot")
    for t in np.linspace(0, 1, 34):
        w = 0.034 + 0.062 * t if t < 0.84 else 0.086 * (1 - (t - 0.84) / 0.17) + 0.004
        mat = "trim" if round(t * 33) % 8 in (4, 5) else "main"
        s.box(vec(0, 0.69 - 0.66 * t, 0), (w, 0.012, 0.020), mat, "body", rot_z(14), f"tie{mat}")
    loop(s, vec(0, 0.86, -0.02), 0.100, 0.020, "main", "loop", rot_x(30))
    return {"main": "#2f4a98", "trim": "#e8b838"}


def bow_tie(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        for t in np.linspace(0, 1, 16):
            s.box(vec(sign * (0.04 + 0.30 * t), 0.25, 0), (0.014, 0.055 + 0.115 * t ** 0.8,
                  0.030 + 0.02 * t),
                  "main", "body", group=f"wing{sign}")
        s.tube(vec(sign * 0.06, 0.25, 0.040), vec(sign * 0.21, 0.27, 0.052), 0.018, 0.004, "dark",
               "body",
               f"fold{sign}")
    s.box(vec(0, 0.25, 0.01), (0.056, 0.070, 0.052), "main", "body", group="knot")
    return {"main": "#d2283c", "dark": "#8a1a34"}


# --- hats and helmets -------------------------------------------------------------------------------
def brim(s: Scene, r_out: float, mat: str = "main", curl: float = 0.0) -> None:
    for w in np.linspace(0.12, r_out, 8):
        for a in range(0, 360, 12):
            d = rot_y(a) @ vec(0, 0, w)
            up = curl * (w / r_out) ** 3 * abs(np.sin(np.radians(a))) ** 1.5
            s.ellipsoid(vec(d[0], 0.05 + up, d[2]), (0.052, 0.018, 0.052), mat, "body", group="brim",
                        shade=(0.4, 1, 0.4))


def straw_hat(s: Scene, r: random.Random) -> Colours:
    brim(s, 0.36)
    lathe(s, [(0.05, 0.205), (0.20, 0.180), (0.26, 0.10)], "main", "crown")
    round_wall(s, 0.060, 0.110, 0.212, 0.206, "cape", "band")
    for k in range(18):
        d = rot_y(20 * k) @ vec(0, 0.045, 0.385)
        s.tube(d, d * 1.10, 0.010, 0.004, "main", "body", "straw")
    for y in (0.15, 0.20):
        loop(s, vec(0, y, 0), 0.196 - 0.2 * (y - 0.1), 0.007, "dark", f"weave{y}", rot_x(90))
    return {"main": "#e8c060", "dark": "#b88a34", "cape": "#c8303a"}


def cowboy_hat(s: Scene, r: random.Random) -> Colours:
    brim(s, 0.37, curl=0.13)
    lathe(s, [(0.05, 0.185), (0.26, 0.150)], "main", "crown")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.072, 0.275, 0), (0.084, 0.056, 0.140), "main", "body", group="crown")
    s.ellipsoid(vec(0, 0.300, 0.02), (0.030, 0.020, 0.120), "dark", "body", group="dent")
    round_wall(s, 0.070, 0.115, 0.190, 0.184, "dark", "band")
    s.ellipsoid(vec(0, 0.095, 0.190), (0.030, 0.030, 0.012), "gold", "body", group="star")
    return {"main": "#a06a3a", "dark": "#5a3420"}


def pirate_hat(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.15, 0), (0.210, 0.170, 0.190), "main", "body", group="crown")
    for t in np.linspace(-1, 1, 33):  # the brim stands up in front
        high = 0.20 * (1 - abs(t) ** 1.7) + 0.030
        s.box(vec(0.40 * t, 0.07 + high * 0.75 + 0.05 * abs(t), 0.215 * (1 - t * t) ** 0.5), (0.020,
              high, 0.016),
              "main", "body", rot_y(50 * t), "front")
        s.ellipsoid(vec(0.40 * t, 0.07 + high * 1.75 + 0.05 * abs(t), 0.215 * (1 - t * t) ** 0.5),
                    (0.022, 0.016, 0.022), "gold", "body", group="edge")
    s.ellipsoid(vec(0, 0.265, 0.236), (0.066, 0.060, 0.022), "eye_white", "body", group="skull")
    s.box(vec(0, 0.200, 0.236), (0.036, 0.022, 0.018), "eye_white", "body", group="skull")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.026, 0.262, 0.258), (0.017, 0.019, 0.008), "outline", "body",
                    group=f"eye{sign}")
        s.tube(vec(-0.095, 0.155 - 0.022 * sign, 0.236), vec(0.095, 0.155 + 0.022 * sign, 0.236),
               0.012, 0.012,
               "eye_white", "body", f"bone{sign}")
    return {"main": "#2f3042"}


def top_hat(s: Scene, r: random.Random) -> Colours:
    brim(s, 0.31, curl=0.05)
    lathe(s, [(0.05, 0.190), (0.25, 0.178), (0.46, 0.200)], "main", "crown")
    s.ellipsoid(vec(0, 0.465, 0), (0.196, 0.018, 0.196), "main", "body", group="top")
    round_wall(s, 0.070, 0.140, 0.196, 0.190, "cape", "band")
    return {"main": "#2f3246", "cape": "#c8303a"}


def beret(s: Scene, r: random.Random) -> Colours:
    round_wall(s, 0.04, 0.085, 0.215, 0.225, "dark", "band")
    s.ellipsoid(vec(0.035, 0.145, 0), (0.330, 0.088, 0.300), "main", "body", rot_z(-9), "cloth")
    s.ellipsoid(vec(0.020, 0.185, 0), (0.230, 0.066, 0.215), "main", "body", rot_z(-9), "cloth")
    s.tube(vec(0.03, 0.24, 0), vec(0.045, 0.30, 0), 0.016, 0.013, "main", "body", "tip")
    return {"main": "#c8303a", "dark": "#7a1a2c"}


def moto_helmet(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.32, -0.01), (0.265, 0.275, 0.290), "main", "body", group="shell")
    s.box(vec(0, 0.135, 0.09), (0.185, 0.085, 0.175), "main", "body", group="chin")
    s.ellipsoid(vec(0, 0.145, 0.20), (0.185, 0.090, 0.100), "main", "body", group="chin")
    s.ellipsoid(vec(0, 0.335, 0.115), (0.232, 0.108, 0.185), "outline", "body", group="frame")
    s.ellipsoid(vec(0, 0.338, 0.135), (0.222, 0.090, 0.180), "glass", "body", group="visor")
    s.ellipsoid(vec(-0.09, 0.375, 0.285), (0.048, 0.018, 0.022), "eye_white", "body", rot_z(12), "shine")
    for t in np.linspace(0, 1, 16):
        a = np.radians(10 + 115 * t)
        s.ellipsoid(vec(0, 0.32 + 0.278 * np.sin(a), 0.292 * np.cos(a) - 0.01), (0.046, 0.022, 0.026),
                    "eye_white", "body", group="stripe")
    for x in (-0.06, 0, 0.06):
        s.box(vec(x, 0.135, 0.292), (0.018, 0.026, 0.008), "outline", "body", group=f"vent{x}")
    return {"main": "#d8342e", "glass": "#4a78a8"}


def viking_helmet(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.17, 0), (0.250, 0.250, 0.250), "main", "body", group="dome")
    round_wall(s, 0.10, 0.175, 0.262, 0.262, "gold", "band")
    for t in np.linspace(0, 1, 14):
        a = np.radians(20 + 140 * t)
        s.ellipsoid(vec(0, 0.17 + 0.254 * np.sin(a), 0.254 * np.cos(a)), (0.032, 0.022, 0.022), "gold",
                    "body",
                    group="ridge")
    s.box(vec(0, 0.055, 0.262), (0.030, 0.090, 0.014), "gold", "body", group="nose")
    for a in range(-60, 61, 30):
        s.ellipsoid(rot_y(a) @ vec(0, 0.138, 0.268), (0.016, 0.016, 0.010), "metal", "body",
                    group=f"rivet{a}")
    for sign in (-1, 1):
        chain(s, [vec(sign * 0.23, 0.20, 0), vec(sign * 0.36, 0.23, 0.02), vec(sign * 0.43, 0.35, 0.03),
                  vec(sign * 0.41, 0.52, 0.02)], 0.066, 0.008, "bone", f"horn{sign}")
        s.ellipsoid(vec(sign * 0.245, 0.205, 0), (0.030, 0.078, 0.078), "gold", "body",
                    group=f"ring{sign}")
    return {"main": "#98a2b4"}


# --- masks ------------------------------------------------------------------------------------------
def gas_mask(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.38, 0), (0.225, 0.270, 0.160), "main", "body", group="face")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.098, 0.425, 0.125), (0.094, 0.094, 0.044), "metal", "body",
                    rot_y(sign * 16), f"rim{sign}")
        s.ellipsoid(vec(sign * 0.100, 0.425, 0.148), (0.070, 0.070, 0.034), "glass", "body",
                    rot_y(sign * 16), f"glass{sign}")
        s.ellipsoid(vec(sign * 0.120, 0.452, 0.180), (0.018, 0.014, 0.008), "eye_white", "body",
                    group=f"shine{sign}")
        s.tube(vec(sign * 0.115, 0.215, 0.10), vec(sign * 0.215, 0.145, 0.20), 0.066, 0.072,
               "gunmetal", "body",
               f"filter{sign}")
        s.ellipsoid(vec(sign * 0.222, 0.140, 0.207), (0.056, 0.056, 0.024), "metal", "body",
                    rot_y(sign * 42) @ rot_x(25), f"cap{sign}")
        s.box(vec(sign * 0.225, 0.50, -0.03), (0.030, 0.022, 0.10), "leather", "body", rot_z(sign * -20),
              f"strap{sign}")
    s.tube(vec(0, 0.235, 0.12), vec(0, 0.205, 0.215), 0.064, 0.056, "gunmetal", "body", "mouth")
    return {"main": "#4d5a48", "glass": "#7fc8a8"}


def theatre_masks(s: Scene, r: random.Random) -> Colours:
    for x, y, z, mat, up in ((0.14, 0.30, -0.08, "sad", -1), (-0.12, 0.42, 0.08, "main", 1)):
        c, f = vec(x, y, z), rot_z(10 if up > 0 else -14)
        s.ellipsoid(c + f @ vec(0, 0.04, 0), (0.195, 0.195, 0.060), mat, "body", f, f"face{up}")
        s.ellipsoid(c + f @ vec(0, -0.10, 0), (0.140, 0.170, 0.056), mat, "body", f, f"face{up}")
        for sign in (-1, 1):
            for t in np.linspace(-1, 1, 7):
                s.ellipsoid(c + f @ vec(sign * 0.080 + 0.044 * t, 0.055 + up * 0.026 * (1 - t * t),
                            0.058),
                            (0.014, 0.018, 0.010), "outline", "body", group=f"eye{up}{sign}")
        for t in np.linspace(-1, 1, 15):
            s.ellipsoid(c + f @ vec(0.090 * t, -0.125 + up * 0.052 * (t * t) - 0.02 * up, 0.054),
                        (0.014, 0.030 * (1.1 - abs(t)) + 0.006, 0.012), "outline", "body",
                         group=f"mouth{up}")
    return {"main": "#f0c050", "sad": "#7a9ad8"}


def carnival_mask(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(-1, 1, 45):
        high = 0.115 * (1 - abs(t) ** 3) + 0.035 - 0.035 * np.exp(-(t / 0.10) ** 2)
        s.box(vec(0.33 * t, 0.28 + 0.075 * abs(t) ** 1.5, 0.06 * (1 - t * t)), (0.012, high, 0.024),
              "main",
              "body", group="mask")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.145, 0.290, 0.075), (0.072, 0.040, 0.020), "gold", "body",
                    rot_z(sign * 14), f"rim{sign}")
        s.ellipsoid(vec(sign * 0.145, 0.290, 0.086), (0.054, 0.026, 0.018), "outline", "body",
                    rot_z(sign * 14), f"eye{sign}")
        s.ellipsoid(vec(sign * 0.265, 0.36, 0.050), (0.020, 0.026, 0.014), "glow", "body",
                    group=f"gem{sign}")
    for i, (a, long) in enumerate(((-34, 0.27), (-17, 0.36), (0, 0.42), (17, 0.36), (34, 0.27))):
        f = rot_z(-a)
        s.ellipsoid(vec(0, 0.36, 0.02) + f @ vec(0, long * 0.55, 0), (0.044, long * 0.55, 0.016),
                    ("cape", "gold", "glow", "gold", "cape")[i], "feathers", f, f"feather{i}")
    s.ellipsoid(vec(0, 0.375, 0.085), (0.036, 0.040, 0.020), "cape", "body", group="jewel")
    s.tube(vec(0.31, 0.30, 0), vec(0.36, 0.0, 0), 0.014, 0.014, "gold", "body", "stick")
    return {"main": "#8a3ab8", "cape": "#e0407a", "glow": "#40c8c0"}


def ninja_mask(s: Scene, r: random.Random) -> Colours:
    s.ellipsoid(vec(0, 0.34, 0), (0.230, 0.280, 0.220), "main", "body", group="hood")
    s.box(vec(0, 0.395, 0.170), (0.170, 0.046, 0.045), "skin", "body", group="face")
    s.ellipsoid(vec(0, 0.480, 0.055), (0.215, 0.070, 0.180), "main", "body", group="brow")
    s.box(vec(0, 0.505, 0.205), (0.120, 0.042, 0.016), "metal", "body", rot_x(-16), "plate")
    for x in (-0.095, 0.095):
        s.ellipsoid(vec(x, 0.505, 0.224), (0.011, 0.011, 0.007), "gunmetal", "body", group=f"rivet{x}")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.078, 0.392, 0.214), (0.038, 0.022, 0.012), "eye_white", "body",
                    rot_z(sign * 10), f"eye{sign}")
        s.ellipsoid(vec(sign * 0.070, 0.392, 0.226), (0.014, 0.020, 0.008), "outline", "body",
                    group=f"pupil{sign}")
        chain(s, [vec(0.19, 0.46, -0.10), vec(0.33, 0.44 + 0.04 * sign, -0.12),
                  vec(0.43, 0.33 + 0.07 * sign, -0.12)], 0.030, 0.022, "cape", f"tail{sign}")
    for y in (0.29, 0.22):
        s.ellipsoid(vec(0, y, 0.165), (0.150, 0.012, 0.060), "dark", "body", rot_z(7), f"fold{y}")
    return {"main": "#33394f", "dark": "#1f2334", "cape": "#c8303a"}


# --- jewels and bags --------------------------------------------------------------------------------
def tiara(s: Scene, r: random.Random) -> Colours:
    for a in np.linspace(-105, 105, 44):
        d = rot_y(float(a)) @ vec(0, 0, 0.27)
        s.ellipsoid(vec(d[0], 0.07, d[2]), (0.026, 0.026, 0.026), "main", "body", group="band")
    peaks = [(0.0, 0.30, 0.044), (-24.0, 0.215, 0.032), (24.0, 0.215, 0.032), (-46.0, 0.145, 0.026),
             (46.0, 0.145, 0.026)]
    for turn, high, w in peaks:
        top = rot_y(turn) @ vec(0, 0.07 + high, 0.27)
        for side in (-11, 11):
            s.tube(rot_y(turn + side) @ vec(0, 0.07, 0.27), top, 0.020, 0.013, "main", "body",
                   f"peak{turn}")
        s.ellipsoid(rot_y(turn) @ vec(0, 0.07 + high * 0.36, 0.285), (w, w * 1.35, 0.024), "glow",
                    "body", rot_y(turn), f"gem{turn}")
        s.ellipsoid(top, (w * 0.62,) * 3, "eye_white", "body", group=f"pearl{turn}")
    return {"main": "#d6dee8", "glow": "#5ac8f0"}


def earrings(s: Scene, r: random.Random) -> Colours:
    for sign, y in ((-1, 0.40), (1, 0.36)):
        x = sign * 0.16
        loop(s, vec(x, y + 0.16, 0), 0.052, 0.014, "main", f"hook{sign}")
        s.ellipsoid(vec(x, y + 0.08, 0), (0.040, 0.034, 0.030), "main", "body", group=f"cap{sign}")
        s.ellipsoid(vec(x, y - 0.07, 0), (0.092, 0.105, 0.060), "main", "body", group=f"frame{sign}")
        s.tube(vec(x, y + 0.04, 0), vec(x, y - 0.06, 0), 0.026, 0.080, "main", "body", f"frame{sign}")
        s.ellipsoid(vec(x, y - 0.07, 0.054), (0.066, 0.080, 0.050), "glow", "body", group=f"gem{sign}")
        s.ellipsoid(vec(x - 0.022, y - 0.040, 0.100), (0.016, 0.020, 0.010), "eye_white", "body",
                    group=f"shine{sign}")
    return {"main": "#e8b838", "glow": "#3fb87a"}


def bracelet(s: Scene, r: random.Random) -> Colours:
    for y in (0.13, 0.19):
        for a in range(0, 360, 9):
            d = rot_y(a) @ vec(0, 0, 0.29)
            s.ellipsoid(vec(d[0], y, d[2] * 0.8), (0.036, 0.034, 0.034), "main", "body",
                        group=f"band{y}")
    for a in range(-90, 91, 30):
        d = rot_y(a) @ vec(0, 0, 0.32)
        s.ellipsoid(vec(d[0], 0.16, d[2] * 0.8), (0.036, 0.042, 0.026), "glow", "body", rot_y(a),
                    f"gem{a}")
    return {"main": "#e8b838", "glow": "#d8324a"}


def pocket_watch(s: Scene, r: random.Random) -> Colours:
    c = vec(-0.03, 0.26, 0)
    s.ellipsoid(c, (0.235, 0.235, 0.050), "main", "body", group="case")
    s.ellipsoid(c + vec(0, 0, 0.024), (0.190, 0.190, 0.040), "eye_white", "body", group="face")
    for k in range(12):
        s.box(c + rot_z(30 * k) @ vec(0, 0.150, 0.062), (0.008, 0.020 if k % 3 == 0 else 0.010, 0.006),
              "outline", "body", rot_z(30 * k), "marks")
    for a, long in ((-60, 0.120), (35, 0.085)):
        s.tube(c + vec(0, 0, 0.066), c + rot_z(a) @ vec(0, long, 0.066), 0.012, 0.008, "outline", "body",
               f"hand{a}")
    s.tube(c + vec(0, 0.225, 0), c + vec(0, 0.275, 0), 0.034, 0.034, "main", "body", "crown")
    loop(s, c + vec(0, 0.320, 0), 0.048, 0.014, "main", "ring")
    for i, t in enumerate(np.linspace(0, 1, 13)):
        s.ellipsoid(vec(0.02 + 0.34 * t, 0.62 + 0.12 * np.sin(np.pi * t) - 0.34 * t * t, 0),
                    (0.024, 0.016, 0.018), "main" if i % 2 else "gunmetal", "chain", rot_z(-40 * t),
                    f"link{i % 2}")
    return {"main": "#e8b838"}


def handbag(s: Scene, r: random.Random) -> Colours:
    for t in np.linspace(0, 1, 18):
        w = 0.285 - 0.060 * t
        s.box(vec(0, 0.02 + 0.32 * t, 0), (w, 0.013, 0.120 - 0.045 * t), "main", "body", group="bag")
    s.box(vec(0, 0.295, 0.030), (0.235, 0.062, 0.076), "dark", "body", rot_x(-6), "flap")
    s.box(vec(0, 0.245, 0.112), (0.040, 0.030, 0.012), "gold", "body", group="lock")
    for t in np.linspace(0, 1, 26):
        a = np.pi * t
        s.ellipsoid(vec(0.150 * np.cos(a), 0.355 + 0.215 * np.sin(a), 0), (0.020,) * 3, "dark", "body",
                    group="handle")
    for x in (-0.15, 0.15):
        s.ellipsoid(vec(x, 0.360, 0.02), (0.028, 0.028, 0.020), "gold", "body", group=f"ring{x}")
    return {"main": "#b8405a", "dark": "#7a2440"}


def wallet(s: Scene, r: random.Random) -> Colours:
    f, c = rot_z(-6), vec(0, 0.24, 0)
    for i, x in enumerate((-0.12, 0.05)):
        s.box(c + f @ vec(x, 0.17 + 0.03 * i, -0.020), (0.150, 0.080, 0.008), "note", "body",
              f @ rot_z(4 * i),
              f"note{i}")
        s.ellipsoid(c + f @ vec(x, 0.205 + 0.03 * i, -0.010), (0.034, 0.030, 0.006), "eye_white",
                    "body", f,
                    f"mark{i}")
    s.box(c, (0.32, 0.20, 0.044), "main", "body", f, "case")
    for x in np.linspace(-0.28, 0.28, 13):
        for y in (-0.175, 0.175):
            s.box(c + f @ vec(x, y, 0.046), (0.012, 0.005, 0.004), "gold", "body", f, "stitch")
    s.box(c + f @ vec(0.25, 0, 0.040), (0.090, 0.052, 0.018), "dark", "body", f, "tab")
    s.ellipsoid(c + f @ vec(0.215, 0, 0.060), (0.024, 0.024, 0.010), "gold", "body", f, "snap")
    return {"main": "#8a5230", "dark": "#5a3420", "note": "#6fb878"}


# --- wings, armour parts and the shop ---------------------------------------------------------------
def angel_wings(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        for row, (count, long, w, z) in enumerate(((8, 0.46, 0.050, 0.0), (7, 0.30, 0.050, 0.03),
                                                   (6, 0.13, 0.046, 0.06))):
            for k in range(count):
                t = k / (count - 1)
                root = vec(sign * (0.05 + 0.27 * t), 0.44 + 0.24 * np.sin(np.pi * (0.10 + 0.55 * t)), z)
                f = rot_z(sign * (6 + 48 * t))
                s.ellipsoid(root + f @ vec(0, -long * (0.55 + 0.25 * t), 0), (w,
                            long * (0.60 + 0.28 * t), 0.014),
                            "main" if row != 1 else "pale", "body", f, f"feather{sign}{row}{k}")
        chain(s, [vec(sign * 0.04, 0.46, 0.07), vec(sign * 0.13, 0.62, 0.07), vec(sign * 0.25, 0.70,
              0.07),
                  vec(sign * 0.35, 0.64, 0.07)], 0.046, 0.034, "main", f"arm{sign}")
    return {"main": "#f4f6fa", "pale": "#d0dcec"}


def demon_wings(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        root, wrist = vec(sign * 0.05, 0.36, 0), vec(sign * 0.23, 0.72, 0)
        tips = [vec(sign * 0.47, 0.54, 0), vec(sign * 0.42, 0.28, 0), vec(sign * 0.27, 0.13, 0),
                vec(sign * 0.09, 0.14, 0)]
        for i, (a, b) in enumerate(pairwise(tips)):
            for t in np.linspace(0, 1, 9):  # skin between two fingers, cut in an arc
                edge = a * (1 - t) + b * t
                edge = edge + (wrist - edge) * 0.30 * np.sin(np.pi * t)
                s.tube(wrist, edge, 0.018, 0.026, "main", "body", f"skin{sign}{i}")
        s.tube(root, wrist, 0.040, 0.030, "dark", "body", f"arm{sign}")
        for i, tip in enumerate(tips):
            s.tube(wrist + vec(0, 0, 0.03), tip + vec(0, 0, 0.03), 0.021, 0.009, "dark", "body",
                   f"bone{sign}{i}")
        s.tube(wrist, wrist + vec(sign * 0.02, 0.12, 0), 0.028, 0.004, "bone", "body", f"claw{sign}")
    return {"main": "#a82a3c", "dark": "#4a1a30"}


def knee_pads(s: Scene, r: random.Random) -> Colours:
    for i, x in enumerate((-0.16, 0.16)):
        for y in (0.09, 0.39):
            s.tube(vec(x, y - 0.026, -0.03), vec(x, y + 0.026, -0.03), 0.118, 0.118, "outline", "body",
                   f"strap{i}{y}")
        s.ellipsoid(vec(x, 0.24, 0), (0.130, 0.205, 0.105), "dark", "body", group=f"pad{i}")
        s.ellipsoid(vec(x, 0.25, 0.055), (0.100, 0.130, 0.084), "main", "body", group=f"cap{i}")
        for y in (0.21, 0.29):
            s.ellipsoid(vec(x, y, 0.115), (0.072, 0.010, 0.026), "dark", "body", group=f"line{i}{y}")
    return {"main": "#d8a030", "dark": "#3b4058"}


def pauldrons(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        for k in range(4):
            f = rot_z(sign * (-10 - 16 * k))
            s.ellipsoid(vec(sign * (0.17 + 0.045 * k), 0.36 - 0.075 * k, 0), (0.150 - 0.008 * k, 0.092,
                        0.140),
                        "main", "body", f, f"plate{sign}{k}")
            s.ellipsoid(vec(sign * (0.205 + 0.050 * k), 0.325 - 0.078 * k, 0.020), (0.125, 0.018, 0.142),
                        "gold", "body", f, f"edge{sign}{k}")
        s.tube(vec(sign * 0.15, 0.42, 0), vec(sign * 0.21, 0.60, 0), 0.046, 0.005, "gold", "body",
               f"spike{sign}")
        s.ellipsoid(vec(sign * 0.18, 0.37, 0.130), (0.034, 0.034, 0.020), "cape", "body",
                    group=f"gem{sign}")
    s.tube(vec(-0.10, 0.30, 0.05), vec(0.10, 0.30, 0.05), 0.022, 0.022, "leather", "body", "strap")
    return {"main": "#98a2b4", "cape": "#c8303a"}


def gauntlets(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        at, f = vec(sign * 0.17, 0, 0), rot_z(sign * -6)
        lathe(s, [(0.0, 0.130), (0.05, 0.118), (0.24, 0.080)], "main", f"cuff{sign}", at, f)
        s.ellipsoid(at + f @ vec(0, 0.022, 0), (0.138, 0.022, 0.138), "gold", "body", f, f"edge{sign}")
        s.ellipsoid(at + f @ vec(0, 0.325, 0), (0.098, 0.095, 0.060), "main", "body", f, f"hand{sign}")
        s.box(at + f @ vec(0, 0.335, 0.052), (0.070, 0.050, 0.016), "gold", "body", f, f"plate{sign}")
        for k in range(4):
            x = -0.069 + 0.046 * k
            for j, (y, w) in enumerate(((0.425, 0.027), (0.475, 0.025), (0.522 - 0.012 * abs(k - 1.5),
                    0.022))):
                s.ellipsoid(at + f @ vec(x, y, 0), (w, 0.032, 0.032), "main", "body", f,
                            f"finger{sign}{k}{j}")
        s.tube(at + f @ vec(-sign * 0.085, 0.300, 0.02), at + f @ vec(-sign * 0.150, 0.410, 0.03),
               0.032, 0.024,
               "main", "body", f"thumb{sign}")
    return {"main": "#a0aabc"}


def hand_fan(s: Scene, r: random.Random) -> Colours:
    c = vec(0, 0.08, 0)
    for i, a in enumerate(np.linspace(-72, 72, 25)):
        f = rot_z(-float(a))
        s.box(c + f @ vec(0, 0.325, 0.006 * (i % 2)), (0.027, 0.170, 0.010),
              "main" if i % 2 else "pale", "body",
              f, f"leaf{i % 2}")
        s.box(c + f @ vec(0, 0.480, 0.010), (0.028, 0.014, 0.012), "gold", "body", f, "edge")
        if i % 3 == 0:
            s.tube(c, c + f @ vec(0, 0.20, 0), 0.010, 0.012, "wood", "body", f"rib{i}")
    for turn, w in ((-34.0, 0.040), (0.0, 0.054), (34.0, 0.040)):
        s.ellipsoid(c + rot_z(-turn) @ vec(0, 0.35, 0.024), (w, w, 0.012), "flower", "body",
                    group=f"flower{turn}")
        s.ellipsoid(c + rot_z(-turn) @ vec(0, 0.35, 0.036), (w * 0.4, w * 0.4, 0.010), "gold", "body",
                    group=f"heart{turn}")
    s.ellipsoid(c, (0.030, 0.030, 0.022), "gold", "body", group="pin")
    return {"main": "#c8303a", "pale": "#e0505a", "flower": "#ffe4ec"}


def mannequin(s: Scene, r: random.Random) -> Colours:
    for a in (0, 120, 240):
        s.tube(vec(0, 0.10, 0), rot_y(a) @ vec(0, 0, 0.19), 0.020, 0.016, "wood", "stand", f"foot{a}")
    s.tube(vec(0, 0.05, 0), vec(0, 0.36, 0), 0.022, 0.022, "wood", "stand", "post")
    drape(s, [(0.34, 0.165), (0.42, 0.178), (0.54, 0.126), (0.70, 0.178), (0.80, 0.160), (0.84,
          0.070)], "main",
          "torso", 0.115)
    s.tube(vec(0, 0.83, 0), vec(0, 0.92, 0), 0.056, 0.050, "main", "body", "neck")
    s.ellipsoid(vec(0, 0.930, 0), (0.054, 0.024, 0.054), "wood", "body", group="cap")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.172, 0.755, 0), (0.026, 0.056, 0.056), "wood", "body",
                    group=f"arm{sign}")
    s.box(vec(0, 0.60, 0.118), (0.006, 0.21, 0.006), "seam", "body", group="seam")
    return {"main": "#d8b88a", "seam": "#8a6238"}


def hanger(s: Scene, r: random.Random) -> Colours:
    for sign in (-1, 1):
        s.tube(vec(0, 0.24, 0), vec(sign * 0.33, 0.06, 0), 0.036, 0.026, "main", "body", "bar")
    s.tube(vec(-0.33, 0.06, 0), vec(0.33, 0.06, 0), 0.020, 0.020, "main", "body", "low")
    s.tube(vec(0, 0.25, 0), vec(0, 0.35, 0), 0.015, 0.015, "metal", "body", "hook")
    for a in np.radians(np.arange(-90, 136, 9)):
        s.ellipsoid(vec(0.062 * np.cos(a), 0.41 + 0.062 * np.sin(a), 0), (0.016,) * 3, "metal", "body",
                    group="hook")
    return {"main": "#b87a44"}


def fedora(s: Scene, r: random.Random) -> Colours:
    brim(s, 0.33, curl=0.05)
    lathe(s, [(0.05, 0.190), (0.24, 0.165)], "main", "crown")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.066, 0.240, 0), (0.092, 0.062, 0.150), "main", "body", group="crown")
    s.ellipsoid(vec(0, 0.285, 0.03), (0.022, 0.018, 0.115), "dark", "body", group="dent")
    round_wall(s, 0.070, 0.130, 0.196, 0.190, "dark", "band")
    s.ellipsoid(vec(0.165, 0.130, 0.105), (0.022, 0.062, 0.014), "cape", "body", rot_z(-22), "feather")
    return {"main": "#8a6a4a", "dark": "#3f2e2c", "cape": "#d8403a"}


WARDROBE: list[tuple[str, str, float, Builder]] = [
    ("jersey", r"camis(?:a|eta)s? (?:de|do) (?:futebol|time|brasil|selecao)|soccer (?:jersey|shirt)",
     0, jersey),
    ("t_shirt", r"\bcamisetas?\b|\bregatas?\b|t-?shirt", 0, t_shirt),
    ("shirt", r"\bcamisas?\b|\bshirts?\b|\bblusas?\b", 0, shirt),
    ("pyjamas", r"\bpijamas?\b|\bp[yj]+amas\b", 0, pyjamas),
    ("jacket", r"\bjaquetas?\b|\bjackets?\b|\bmoletom", 0, jacket),
    ("coat", r"\bcasacos?\b|\bsobretudos?\b|\bcoats?\b", 0, coat),
    ("suit", r"\bternos?\b|\bpaletos?\b|\bsmoking|\btuxedo", 0, suit),
    ("dress", r"\bvestidos?\b|\bdress(?:es)?\b(?! shoes?)", 0, dress),
    ("skirt", r"\bsaias?\b|\bskirts?\b", 0, skirt),
    ("trousers", r"\bcalcas?\b|\btrousers\b|\bpants\b|\bjeans\b", 0, trousers),
    ("shorts", r"\bbermudas?\b|\bshorts?\b(?! (?:sword|bow|staff))|\bcalcao\b", 0, shorts),
    ("trunks", r"\bsungas?\b|swim(?:ming)? (?:trunks|briefs)", 0, trunks),
    ("overalls", r"\bmacac(?:ao|oes)\b|jardineiras?\b|\boveralls\b", 0, overalls),
    ("lab_coat", r"\bjalecos?\b|lab coat", 0, lab_coat),
    ("kimono", r"\bkimonos?\b|\bquimonos?\b", 0, kimono),
    ("robe", r"\brobes?\b|\bbatinas?\b", 0, robe), ("tunic", r"\btunicas?\b|\btunics?\b", 0, tunic),
    ("bikini", r"\bbiquinis?\b|\bbikinis?\b|\bmaios?\b", 0, bikini),
    ("sneakers", r"(?<!raquete de )(?<!quadra de )(?<!rede de )\btenis\b(?! de mesa)"
     r"|\bsneakers?\b|\bchuteiras?\b", 34, sneakers),
    ("slippers", r"\bchinelos?\b|\bslippers?\b|flip ?flops?", 34, slippers),
    ("sandals", r"\bsandalias?\b|\bsandals?\b", 34, sandals),
    ("high_heels", r"saltos? altos?|\bhigh heels?", 48, high_heels),
    ("dress_shoes", r"\bsapatos?\b|(?:\bdress )?\bshoes?\b", 34, dress_shoes),
    ("socks", r"\bmeias?\b(?!.?(?:lua|noite))|\bsocks?\b", 48, socks),
    ("scarf", r"\bcachecol|\bscar(?:f|ves)\b", 0, scarf),
    ("bow_tie", r"gravatas? borboletas?|\bbow ?tie", 0, bow_tie),
    ("necktie", r"\bgravatas?\b|\bneck ?ties?\b", 0, necktie),
    ("straw_hat", r"chapeus? de palha|straw hat", 0, straw_hat),
    ("cowboy_hat", r"chapeus? de (?:cowboy|vaqueiro|cangaceiro)|cowboy hat", 0, cowboy_hat),
    ("pirate_hat", r"chapeus? (?:de )?pirata|pirate hat", 0, pirate_hat),
    ("top_hat", r"\bcartolas?\b|\btop hat", 0, top_hat), ("beret", r"\bboinas?\b|\bberet", 0, beret),
    ("moto_helmet", r"capacetes? (?:de (?:moto\w*|corrida|piloto)|fechado)|motorcycle helmet", 24,
     moto_helmet),
    ("viking_helmet", r"(?:capacete|elmo)s? (?:de )?viking|viking helmet", 14, viking_helmet),
    ("gas_mask", r"mascaras? de gas|gas mask", 0, gas_mask),
    ("theatre_masks", r"mascaras? de teatro|theat(?:er|re) mask", 0, theatre_masks),
    ("ninja_mask", r"mascaras? (?:de )?ninja|ninja mask", 14, ninja_mask),
    ("carnival_mask", r"\bmascaras?\b|carnival mask", 0, carnival_mask),
    ("tiara", r"\btiaras?\b|\bdiademas?\b", 14, tiara),
    ("earrings", r"\bbrincos?\b|\bearrings?\b", 0, earrings),
    ("bracelet", r"\bpulseiras?\b|\bbraceletes?\b|\bbracelets?\b", 0, bracelet),
    ("pocket_watch", r"relogios? de bolso|pocket watch", 0, pocket_watch),
    ("handbag", r"\bbolsas?\b(?! de moedas)|\bhandbag|\bpurse\b", 20, handbag),
    ("wallet", r"\bcarteiras?\b|\bwallet", 0, wallet),
    ("angel_wings", r"asas? (?:de )?(?:anjo|angelica\w*)|angel wings", 0, angel_wings),
    ("demon_wings", r"asas? (?:de )?(?:demonio|morcego|dragao|diabo)|(?:demon|bat|dragon) wings", 0,
     demon_wings),
    ("knee_pads", r"joelheiras?\b|knee ?pads?", 0, knee_pads),
    ("pauldrons", r"ombreiras?\b|pauldrons?", 0, pauldrons),
    ("gauntlets", r"\bmanoplas?\b|gauntlets?", 0, gauntlets),
    ("hand_fan", r"\bleques?\b|hand fan", 0, hand_fan),
    ("hanger", r"\bcabides?\b|\bhanger\b", 0, hanger),
    ("fedora", r"\bchapeus?\b(?!.*\b(?:mag[oa]|brux[oa]|feiticeir[oa]))|\bfedora", 0, fedora),
    ("mannequin", r"\bmanequi(?:m|ns)\b|mannequin", 18, mannequin),
]
