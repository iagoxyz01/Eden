"""Animals of the savanna and the forest, two dinosaurs, a snail and the elementals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.beasts import FEATURES, Shape, round_ears, thin_tail, walker
from spriteforge.animation.creatures import _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]

SHAPES = {
    "rhino": Shape(0.26, 0.205, 0.195, 0.17, 0.072, (0.130, 0.130, 0.140), (0.06, 0.24), (0.15, 0.088)),
    "hippo": Shape(0.26, 0.220, 0.200, 0.12, 0.074, (0.135, 0.125, 0.130), (0.08, 0.23), (0.15, 0.120)),
    "giraffe": Shape(0.20, 0.120, 0.125, 0.36, 0.036, (0.078, 0.080, 0.095), (0.44, 0.13),
                     (0.12, 0.052)),
    "zebra": Shape(0.24, 0.135, 0.140, 0.29, 0.040, (0.092, 0.100, 0.112), (0.25, 0.17), (0.15, 0.060)),
    "capybara": Shape(0.23, 0.160, 0.160, 0.10, 0.042, (0.112, 0.112, 0.120), (0.12, 0.19),
                      (0.12, 0.086)),
    "jaguar": Shape(0.25, 0.140, 0.135, 0.21, 0.054, (0.142, 0.130, 0.125), (0.14, 0.19), (0.12, 0.076)),
    "panda": Shape(0.22, 0.200, 0.190, 0.14, 0.076, (0.160, 0.148, 0.140), (0.15, 0.18), (0.12, 0.070)),
    "triceratops": Shape(0.27, 0.200, 0.190, 0.17, 0.070, (0.130, 0.125, 0.135), (0.05, 0.25),
                         (0.15, 0.066)),
}


def _on(mid: Vec, wide: float, deep: float, long: float, around: float, along: float) -> Vec:
    """A point of the trunk: ``around`` in degrees from the top, ``along`` from -1 to 1."""
    a, round_ = np.radians(around), (1 - 0.45 * along * along) ** 0.5
    return mid + vec(wide * round_ * np.sin(a), deep * round_ * np.cos(a), long * along)


def _pointed_ears(s: Scene, head: Vec, f: Vec, k: Shape, tall: float) -> None:
    for sign in (-1, 1):
        low = head + f @ vec(sign * k.head[0] * 0.62, k.head[1] * 0.72, -0.03)
        s.tube(low, low + f @ vec(sign * 0.030, tall, -0.01), 0.034, 0.010, "skin", "head", f"ear{sign}")


def _rhino(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    _pointed_ears(s, head, f, k, 0.080)
    for ahead, tall, r in ((0.205, 0.190, 0.044), (0.110, 0.090, 0.034)):
        low = head + f @ vec(0, 0.030, ahead)
        s.tube(low, low + f @ vec(0, tall, 0.045), r, 0.006, "bone", "horns", f"horn{ahead}")
    for t in (-0.62, 0.52):  # the folds of the hide
        for a in np.linspace(-100, 100, 15):
            s.ellipsoid(_on(mid, wide, deep, k.long, a, t), (0.022, 0.022, 0.018), "hair", "body",
                        group="fold")
    thin_tail(s, p, mid + vec(0, deep * 0.3, -k.long * 1.10), 0.02, 0.07, 0.018, "hair")


def _hippo(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.036, 0.72)
    for sign in (-1, 1):
        s.ellipsoid(head + f @ vec(sign * 0.058, -0.004, 0.225), (0.026, 0.020, 0.018), "hair", "face",
                    f,
                    "nostril")
        if p["draw"] > 0.3:
            low = head + f @ vec(sign * 0.075, -0.130, 0.190)
            s.tube(low, low + f @ vec(0, 0.075, 0.010), 0.022, 0.010, "bone", "teeth", f"tusk{sign}")
    thin_tail(s, p, mid + vec(0, deep * 0.2, -k.long * 1.12), 0.01, 0.05, 0.020)


def _giraffe(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    _pointed_ears(s, head, f, k, 0.030)
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.034, 0.070, -0.01)
        tip = low + f @ vec(sign * 0.008, 0.080, -0.01)
        s.tube(low, tip, 0.015, 0.014, "skin", "head", f"horn{sign}")
        s.ellipsoid(tip, (0.022,) * 3, "hair", "head", group=f"horn{sign}")
    for i, along in enumerate((-0.85, -0.42, 0.02, 0.46, 0.86)):
        for j, around in enumerate((-96, -52, 0, 52, 96)):
            if (i + j) % 2 == 0 or around == 0:
                at = _on(mid, wide, deep, k.long, around, along)
                s.ellipsoid(at, (0.040, 0.040, 0.040), "hair", "body", group="spots")
    chest = mid + vec(0, 0.05, k.long * 0.75)
    for i, t in enumerate(np.linspace(0.12, 0.86, 6)):
        at = chest + (head - chest) * t
        for sign in (-1, 1):
            if (i + (sign > 0)) % 2:
                s.ellipsoid(at + vec(sign * 0.058 * (1.25 - 0.5 * t), 0, 0.012), (0.026, 0.036, 0.032),
                            "hair", "body", group="spots")
        s.ellipsoid(at + vec(0, 0.02, -0.075 * (1.2 - 0.45 * t)), (0.020, 0.045, 0.026), "hair", "mane",
                    group="mane")
    thin_tail(s, p, mid + vec(0, deep * 0.4, -k.long * 1.1), -0.12, 0.06, 0.017, "hair")


def _zebra(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    _pointed_ears(s, head, f, k, 0.085)
    for t in (-0.90, -0.52, -0.14, 0.24, 0.62):
        for a in np.linspace(-118, 118, 19):
            s.ellipsoid(_on(mid, wide, deep, k.long, a, t - 0.05 * abs(a) / 118),
                        (0.020, 0.020, 0.022), "hair", "body", group="stripes")
    chest = mid + vec(0, 0.02, k.long * 0.75)
    for t in np.linspace(0.30, 0.84, 3):
        at, r = chest + (head - chest) * t, 0.108 - 0.030 * t
        for a in np.linspace(-130, 130, 13):
            turn = np.radians(a)
            s.ellipsoid(at + f @ vec(r * np.sin(turn), 0.4 * r * np.cos(turn), -r * 0.7 * np.cos(turn)),
                        (0.018, 0.018, 0.018), "hair", "body", group="stripes")
    for i, t in enumerate(np.linspace(0, 1, 8)):  # a brush of a mane
        at = chest + (head + f @ vec(0, 0.09, -0.02) - chest) * t + vec(0, 0.075, -0.085 * (1 - 0.4 * t))
        s.ellipsoid(at, (0.024, 0.050, 0.036), "hair", "mane", group=f"lock{i // 2}")
    s.ellipsoid(head + f @ vec(0, -0.035, 0.195), (0.054, 0.048, 0.034), "hair", "head", f, "muzzle")
    thin_tail(s, p, mid + vec(0, deep * 0.4, -k.long * 1.1), -0.16, 0.07, 0.020, "hair")


def _capybara(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
              deep: float) -> None:
    round_ears(s, head, f, k, 0.030, 0.70)
    s.box(head + f @ vec(0, -0.022, 0.150), (0.066, 0.066, 0.052), "belly", "head", f, "muzzle")
    s.ellipsoid(head + f @ vec(0, 0.018, 0.200), (0.034, 0.022, 0.014), "eye", "face", f, "nose")
    s.ellipsoid(mid + vec(0, deep * 0.30, -k.long * 0.15), (wide * 0.92, deep * 0.82, k.long * 0.95),
                "hair", "body", group="trunk")


def _jaguar(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.044)
    for i, along in enumerate((-0.90, -0.55, -0.20, 0.15, 0.50, 0.84)):
        for around in ((-100, -58, -18, 18, 58, 100) if i % 2 else (-80, -38, 0, 38, 80)):
            s.ellipsoid(_on(mid, wide, deep, k.long, around, along), (0.024, 0.024, 0.026), "hair",
                        "body", group="spots")
    for sign in (-1, 0, 1):
        s.ellipsoid(head + f @ vec(sign * 0.060, 0.112 - 0.022 * abs(sign), 0.045), (0.018,) * 3, "hair",
                    "head", f, "spots")
    thin_tail(s, p, mid + vec(0, deep * 0.45, -k.long * 1.05), 0.12, 0.24, 0.028, "hair")


def _panda(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    for prim in s.prims:
        if prim.layer.startswith("leg_"):
            prim.material = "hair"
    for sign in (-1, 1):
        s.ellipsoid(head + f @ vec(sign * 0.122, 0.118, -0.02), (0.056, 0.056, 0.034), "hair", "head", f,
                    f"ear{sign}")
        a = np.radians(sign * 34)  # the dark patch round the eye, with a light in it
        at = head + f @ vec(0.150 * np.sin(a), 0.028, 0.130 * np.cos(a))
        s.ellipsoid(at, (0.044, 0.054, 0.034), "hair", "face", f, f"patch{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(at + f @ vec(sign * 0.012, 0.010, 0.030), (0.015, 0.019, 0.014), "eye_white",
                        "face", f, f"patch{sign}")
    for a in np.linspace(-115, 115, 17):  # the dark band over the shoulders
        for along in (0.40, 0.58):
            s.ellipsoid(_on(mid, wide, deep, k.long, a, along), (0.034, 0.034, 0.040), "hair", "body",
                        group="band")
    s.ellipsoid(mid + vec(0, 0.03, -k.long * 1.05), (0.052, 0.050, 0.044), "skin", "tail")


def _triceratops(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
                 deep: float) -> None:
    back = f @ rot_x(-28)
    s.ellipsoid(head + f @ vec(0, 0.090, -0.070), (0.215, 0.185, 0.034), "hair", "frill", back, "frill")
    for a in np.linspace(-105, 105, 9):  # the frill is edged with short spikes
        turn = np.radians(a)
        at = head + f @ vec(0, 0.090, -0.070) + back @ vec(0.212 * np.sin(turn), 0.180 * np.cos(turn), 0)
        s.ellipsoid(at, (0.026,) * 3, "bone", "frill", group="edge")
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.070, 0.090, 0.050)
        s.tube(low, low + f @ vec(sign * 0.035, 0.135, 0.170), 0.032, 0.006, "bone", "horns",
               f"horn{sign}")
    low = head + f @ vec(0, 0.010, 0.185)
    s.tube(low, low + f @ vec(0, 0.080, 0.045), 0.030, 0.008, "bone", "horns", "horn0")
    root = mid + vec(0, 0, -k.long * 0.95)
    wag = 0.10 * np.sin(p["sway"] / 7) + 0.05 * _stride(p)
    for t in np.linspace(0, 1, 10):
        r = 0.110 * (1 - t) + 0.016
        s.ellipsoid(root + vec(wag * t * t, -0.10 * t, -0.28 * t), (r, r, r), "skin", "tail",
                    group="tail")


def _trex(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike = b_bulk(spec), max(p["draw"], 0)
    mid = vec(0, 0.36 + p["bob"], -0.02)
    f = rot_x(-14 + 0.5 * p["lean"] + 16 * strike)
    for t in np.linspace(-1, 1, 7):
        r = (0.140 - 0.018 * abs(t)) * bulk
        s.ellipsoid(mid + f @ vec(0, 0, 0.15 * t), (r, r * 1.08, 0.10), "skin", "body", f, "trunk")
        s.ellipsoid(mid + f @ vec(0, -0.040, 0.15 * t), (r * 0.76, r * 0.88, 0.09), "belly", "body", f,
                    "trunk")
    for side, sign in (("r", -1), ("l", 1)):
        hip = mid + vec(sign * 0.105 * bulk, -0.02, -0.05)
        swing = np.radians(p[f"leg_{side}"] * 0.8)
        s.ellipsoid(hip, (0.074, 0.115, 0.105), "skin", f"leg_{side}", group=f"thigh{sign}")
        knee = hip + vec(0.02 * sign, -0.14 * np.cos(swing), 0.07 + 0.14 * np.sin(swing))
        lift = 0.05 * max(p[f"knee_{side}"] / 60, 0)
        foot = vec(knee[0], 0.030 + lift, knee[2] - 0.05 + 0.08 * np.sin(swing))
        s.tube(hip, knee, 0.078, 0.050, "skin", f"leg_{side}", f"thigh{sign}")
        s.tube(knee, foot, 0.046, 0.034, "skin", f"leg_{side}", f"shin{sign}")
        s.ellipsoid(foot + vec(0, -0.006, 0.050), (0.058, 0.026, 0.080), "skin", f"leg_{side}",
                    group=f"foot{sign}")
        for x in (-0.034, 0, 0.034):
            s.ellipsoid(foot + vec(x, -0.012, 0.125), (0.014, 0.014, 0.020), "bone", f"leg_{side}",
                        group=f"claw{sign}")
        arm = mid + f @ vec(sign * 0.112 * bulk, 0.030, 0.165)
        hand = arm + f @ vec(sign * 0.012, -0.070 + 0.03 * strike, 0.065)
        s.tube(arm, hand, 0.028, 0.018, "skin", f"arm_{side}", f"arm{sign}")
        s.ellipsoid(hand + vec(0, -0.010, 0.014), (0.016,) * 3, "bone", f"arm_{side}",
                    group=f"arm{sign}")
    chest = mid + f @ vec(0, 0.04, 0.13)
    head = chest + vec(0, 0.250 - 0.08 * strike, 0.120 + 0.09 * strike)
    s.tube(chest, head, 0.118, 0.090, "skin", "body", "trunk")
    nod = rot_x(p["head"] * 0.7 + 4)
    s.box(head + nod @ vec(0, 0.012, 0.045), (0.098, 0.078, 0.110), "skin", "head", nod, "skull")
    s.ellipsoid(head + nod @ vec(0, 0.030, -0.030), (0.112, 0.104, 0.100), "skin", "head", nod, "skull")
    s.box(head + nod @ vec(0, -0.004, 0.170), (0.078, 0.054, 0.080), "skin", "head", nod, "snout")
    gap = nod @ rot_x(10 + 32 * strike)
    s.box(head + gap @ vec(0, -0.092, 0.110), (0.070, 0.026, 0.115), "belly", "head", gap, "jaw")
    s.box(head + nod @ vec(0, -0.066, 0.110), (0.064, 0.020, 0.110), "gape", "mouth", nod, "gape")
    for i, z in enumerate((0.110, 0.160, 0.210, 0.245)):
        for sign in (-1, 1):
            top = head + nod @ vec(sign * (0.066 if i < 3 else 0.030), -0.048, z)
            s.tube(top, top + nod @ vec(0, -0.042, 0), 0.016, 0.004, "bone", "teeth", f"tooth{i}{sign}")
    for sign in (-1, 1):
        s.ellipsoid(head + nod @ vec(sign * 0.034, 0.040, 0.248), (0.014, 0.012, 0.012), "eye", "face",
                    nod, "snout")
        s.ellipsoid(head + nod @ vec(sign * 0.082, 0.096, 0.050), (0.032, 0.022, 0.050), "hair", "head",
                    nod, f"brow{sign}")
    _creature_eyes(s, head + nod @ vec(0, 0.022, 0.025), nod, (0.106, 0.085, 0.112), p, 0.022, 0.030, 46,
                   20)
    wag = 0.10 * np.sin(p["sway"] / 7) + 0.07 * _stride(p)
    root = mid + f @ vec(0, 0.02, -0.14)
    for i, t in enumerate(np.linspace(0, 1, 13)):
        r = 0.120 * (1 - t) ** 0.9 + 0.014
        at = root + vec(wag * np.sin(2.4 * t), 0.02 - 0.06 * t, -0.36 * t)
        s.ellipsoid(at, (r, r, r), "skin", "tail", group="tail")
        if i % 2 == 0:
            s.ellipsoid(at + vec(0, r * 0.95, 0), (0.026, 0.020, 0.024), "hair", "tail", group="ridge")
    for t in np.linspace(-0.8, 1, 5):
        s.ellipsoid(mid + f @ vec(0, 0.150, 0.15 * t), (0.030, 0.024, 0.030), "hair", "body", f, "ridge")
    return _end(s, p, head, mid, tip=-84)


def _kangaroo(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike = b_bulk(spec), max(p["draw"], 0)
    up = abs(_stride(p)) * (1 - _dead(p))
    hips = vec(0, 0.24 + p["bob"] + 0.11 * up, -0.05)
    f = rot_x(16 + 22 * up + 0.5 * p["lean"] - 14 * strike)
    chest = hips + f @ vec(0, 0.230, 0.02)
    s.ellipsoid(hips, (0.128 * bulk, 0.140, 0.130), "skin", "body", f, "trunk")
    s.tube(hips, chest, 0.120 * bulk, 0.088, "skin", "body", "trunk")
    s.ellipsoid(hips + f @ vec(0, 0.06, 0.055), (0.092 * bulk, 0.160, 0.092), "belly", "body", f,
                "trunk")
    head = chest + vec(0, 0.150, 0.070)
    nod = rot_x(p["head"] * 0.7)
    s.tube(chest, head, 0.074, 0.058, "skin", "body", "trunk")
    s.ellipsoid(head, (0.080, 0.080, 0.092), "skin", "head", nod, "skull")
    s.tube(head + nod @ vec(0, -0.018, 0.05), head + nod @ vec(0, -0.030, 0.130), 0.052, 0.034, "belly",
           "head", "muzzle")
    s.ellipsoid(head + nod @ vec(0, -0.016, 0.162), (0.022, 0.018, 0.014), "eye", "face", nod, "muzzle")
    for sign in (-1, 1):
        low = head + nod @ vec(sign * 0.042, 0.060, -0.02)
        tip = low + nod @ vec(sign * 0.045, 0.150, -0.02)
        s.tube(low, tip, 0.034, 0.012, "skin", "head", f"ear{sign}")
        s.tube(low + vec(0, 0.03, 0.02), tip + vec(0, -0.03, 0.012), 0.018, 0.006, "belly", "head",
               f"ear{sign}")
        arm = chest + f @ vec(sign * 0.092, -0.01, 0.035)
        punch = strike if sign < 0 else 0.35 * strike
        hand = arm + vec(sign * 0.012, -0.105 + 0.12 * punch, 0.060 + 0.13 * punch)
        s.tube(arm, hand, 0.034, 0.024, "skin", f"arm{sign}", f"arm{sign}")
        s.ellipsoid(hand, (0.028,) * 3, "hair", f"arm{sign}", group=f"hand{sign}")
        thigh = hips + vec(sign * 0.105 * bulk, -0.03, 0.02)
        s.ellipsoid(thigh, (0.070, 0.120, 0.120), "skin", f"leg{sign}", rot_x(-25), f"thigh{sign}")
        heel = vec(sign * 0.105 * bulk, 0.032 + 0.10 * up, -0.08 - 0.10 * up)
        s.tube(thigh + vec(0, -0.06, -0.04), heel, 0.048, 0.030, "skin", f"leg{sign}", f"shin{sign}")
        s.tube(heel, heel + vec(0, -0.010 - 0.06 * up, 0.200), 0.034, 0.028, "hair", f"leg{sign}",
               f"foot{sign}")
    _creature_eyes(s, head, nod, (0.082, 0.080, 0.094), p, 0.018, 0.030, 44, 18)
    for t in np.linspace(0, 1, 12):  # it leans on its tail
        r = 0.070 * (1 - t) + 0.022
        at = hips + vec(0.04 * np.sin(p["sway"] / 7) * t, -0.05, -0.08) + vec(
            0, (-0.16 + 0.10 * up) * np.sin(1.6 * t), -0.34 * t)
        s.ellipsoid(vec(at[0], max(at[1], r), at[2]), (r, r, r), "skin", "tail", group="tail")
    return _end(s, p, head, hips, tip=-84)


def _snail(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    creep = 0.030 * _stride(p)
    for t in np.linspace(0, 1, 12):  # the foot
        r = 0.082 * np.sin(np.pi * (0.16 + 0.70 * t)) + 0.012
        s.ellipsoid(vec(0, r * 0.62, -0.26 + (0.46 + creep) * t), (r * 1.05 * bulk, r * 0.62, r), "skin",
                    "body", group="foot")
    neck = vec(0, 0.050, 0.17 + creep)
    head = neck + vec(0, 0.115 * (1 - 0.7 * down) + p["bob"], 0.070 + 0.10 * strike)
    s.tube(neck, head, 0.070, 0.062, "skin", "body", "foot")
    s.ellipsoid(head, (0.074, 0.066, 0.070), "skin", "head", group="skull")
    for sign in (-1, 1):
        low = head + vec(sign * 0.034, 0.045, 0.01)
        tip = low + vec(sign * (0.035 + 0.008 * np.sin(p["sway"] / 6)), 0.125 * (1 - 0.6 * down), 0.03)
        s.tube(low, tip, 0.018, 0.015, "skin", "head", f"stalk{sign}")
        s.ellipsoid(tip, (0.032,) * 3, "eye_white", "face", group=f"eye{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(tip + vec(sign * 0.006, 0, 0.022), (0.016, 0.020, 0.014), "eye", "face",
                        group=f"eye{sign}")
    c = vec(0, 0.215 + 0.5 * p["bob"], -0.075)
    s.ellipsoid(c, (0.112 * bulk, 0.165, 0.165), "hair", "shell", group="shell")
    for sign in (-1, 1):  # the coil on both faces of the shell
        for t in np.linspace(0, 1, 34):
            a, r = 4.6 * np.pi * t, 0.135 * (1 - t) + 0.008
            out = 0.112 * bulk * (1 - (r / 0.165) ** 2) ** 0.5
            s.ellipsoid(c + vec(sign * out, r * np.sin(a), r * np.cos(a)), (0.012, 0.019, 0.019),
                        "belly",
                        "shell", group=f"coil{sign}")
    for a in np.linspace(-70, 200, 14):  # and over its back
        turn = np.radians(a)
        s.ellipsoid(c + vec(0, 0.162 * np.sin(turn), -0.162 * np.cos(turn)), (0.026, 0.016, 0.016),
                    "belly", "shell", group="coil")
    return _end(s, p, head, c, tip=88)


def _flamingo(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.42 + p["bob"], -0.03)
    f = rot_x(-10 + 0.6 * p["lean"])
    s.ellipsoid(c, (0.108 * bulk, 0.110, 0.165), "skin", "body", f, "trunk")
    s.tube(c + f @ vec(0, 0.02, -0.12), c + f @ vec(0, 0.0, -0.225), 0.066, 0.016, "hair", "tail",
           "tail")
    for sign in (-1, 1):
        flap = rot_z(sign * (8 + 0.6 * abs(p["wing"]) * strike)) @ f
        s.ellipsoid(c + f @ vec(sign * 0.090 * bulk, 0.018, -0.02), (0.030, 0.082, 0.140), "hair",
                    f"wing{sign}", flap, f"wing{sign}")
    base = c + f @ vec(0, 0.040, 0.130)
    for t in np.linspace(0, 1, 16):  # the neck is an S
        at = base + vec(0, 0.300 * t, 0.075 * np.sin(2 * np.pi * t) + 0.055 * t + 0.10 * strike * t)
        s.ellipsoid(at, (0.034,) * 3, "skin", "body", group="neck")
    head = base + vec(0, 0.305, 0.075 + 0.10 * strike)
    s.ellipsoid(head, (0.050, 0.050, 0.060), "skin", "head", group="skull")
    bend = head + vec(0, -0.018, 0.100)
    s.tube(head + vec(0, -0.008, 0.04), bend, 0.032, 0.026, "belly", "face", "beak")
    s.tube(bend, bend + vec(0, -0.058, 0.022), 0.026, 0.008, "eye", "face", "tip")
    if p["eyes"] > 0.5:
        for sign in (-1, 1):
            s.ellipsoid(head + vec(sign * 0.045, 0.010, 0.020), (0.012, 0.018, 0.016), "eye", "face",
                        group="skull")
    for side, sign in (("r", -1), ("l", 1)):
        swing = np.radians(p[f"leg_{side}"]) * (1 - down)
        hip = c + vec(sign * 0.045, -0.080, 0)
        fold = max(p[f"knee_{side}"], 0) / 60
        knee = hip + vec(0, -0.150 * np.cos(swing), 0.150 * np.sin(swing))
        foot = vec(knee[0], 0.018 + 0.09 * fold, knee[2] + 0.10 * np.sin(swing) - 0.07 * fold)
        s.tube(hip, knee, 0.018, 0.016, "belly", f"leg{sign}", f"leg{sign}")
        s.ellipsoid(knee, (0.021,) * 3, "hair", f"leg{sign}", group=f"leg{sign}")
        s.tube(knee, foot, 0.015, 0.014, "belly", f"leg{sign}", f"leg{sign}")
        s.ellipsoid(foot + vec(0, -0.004, 0.028), (0.034, 0.012, 0.042), "belly", f"leg{sign}",
                    group=f"foot{sign}")
    return _end(s, p, head, c, tip=-88)


def _elemental(spec: CharacterSpec, p: Pose) -> Posed:
    """A torso of fire, water, wind or earth over a whirl, with loose fists."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    float_ = 0.03 * np.sin(p["sway"] / 5) * (1 - down) + p["bob"]
    c = vec(0, 0.42 * (1 - 0.55 * down) + float_, 0)
    f = rot_x(0.7 * p["lean"]) @ rot_y(0.6 * p["twist"])
    turn = p["sway"] / 5 + 3 * _stride(p)
    for i, t in enumerate(np.linspace(0, 1, 9)):  # the whirl below
        wide = 0.045 + 0.105 * t
        at = vec(0.030 * np.sin(turn + 4 * t), 0.035 + (c[1] - 0.10) * t, 0.030 * np.cos(turn + 4 * t))
        s.ellipsoid(at, (wide * bulk, 0.036, wide), "hair" if i % 3 == 0 else "skin", "body",
                    rot_z(9 * np.sin(turn + t)), f"whirl{i}")
    s.ellipsoid(c + f @ vec(0, 0.09, 0), (0.172 * bulk, 0.140, 0.120), "skin", "body", f, "trunk")
    s.ellipsoid(c + f @ vec(0, 0.085, 0.075), (0.082, 0.082, 0.062), "belly", "body", f, "core")
    head = c + f @ vec(0, 0.285, 0.035)
    nod = f @ rot_x(p["head"])
    s.ellipsoid(head, (0.104, 0.104, 0.100), "skin", "head", nod, "skull")
    for i, x in enumerate((-0.070, -0.026, 0.026, 0.070)):  # what rises from the head
        tall = 0.135 + 0.055 * (i in (1, 2)) + 0.022 * np.sin(turn * 2 + 2 * i)
        low = head + nod @ vec(x, 0.050, -0.02)
        s.tube(low, low + nod @ vec(x * 0.7 + 0.02 * np.sin(turn + i), tall * (1 - 0.6 * down), -0.04),
               0.046, 0.006, "hair" if i % 2 else "skin", "head", f"plume{i}")
    if p["eyes"] > 0.5:
        for sign in (-1, 1):
            s.ellipsoid(head + nod @ vec(sign * 0.044, 0.004, 0.090), (0.026, 0.020, 0.018), "belly",
                        "face", nod @ rot_z(sign * 18), f"eye{sign}")
    joints = {}
    for side, sign in (("r", -1), ("l", 1)):
        sh = c + f @ vec(sign * 0.205 * bulk, 0.130, 0)
        arm = f @ rot_z(sign * (16 + 0.5 * p[f"arm_{side}_out"])) @ rot_x(-p[f"arm_{side}"])
        fist = sh + arm @ vec(0, -0.205 - 0.03 * strike, 0.03)
        s.ellipsoid(sh, (0.080, 0.074, 0.074), "hair", f"arm_{side}", group=f"shoulder{sign}")
        for part in (0.38, 0.62):
            s.ellipsoid(sh + (fist - sh) * part, (0.040,) * 3, "skin", f"arm_{side}",
                        group=f"drop{sign}{part}")
        big = 0.076 + 0.018 * strike
        s.ellipsoid(fist, (big, big, big), "skin", f"arm_{side}", arm, f"fist{sign}")
        s.ellipsoid(fist + vec(0, 0.012, 0.045), (big * 0.5, big * 0.5, big * 0.5), "belly",
                    f"arm_{side}",
                    group=f"fist{sign}")
        joints.update({f"shoulder_{side}": sh, f"wrist_{side}": fist})
    return _end(s, {**p, "draw": 0}, head, c, tip=0, joints=joints)


FEATURES.update({"rhino": _rhino, "hippo": _hippo, "giraffe": _giraffe, "zebra": _zebra,
                 "capybara": _capybara, "jaguar": _jaguar, "panda": _panda,
                 "triceratops": _triceratops})
WILD: dict[str, Builder] = {
    **{kind: walker(kind, shape) for kind, shape in SHAPES.items()},
    "trex": _trex, "kangaroo": _kangaroo, "snail": _snail, "flamingo": _flamingo,
    "elemental": _elemental,
}
