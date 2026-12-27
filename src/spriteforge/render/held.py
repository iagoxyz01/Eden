"""What people carry in the free hand: toys, tools of a trade, food, music. +z is ahead of the chest."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np

from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Holder = Callable[[Scene, Vec, Vec], None]
LAYER = "off_hand"
# How the arm goes to show them: shoulder, elbow and how far out.
SHOWN = {"umbrella": (24, 92, 4), "flag": (34, 70, 14), "tray": (30, 96, 16), "kite": (52, 60, 14),
         "balloon": (26, 62, 14), "magnifier": (42, 78, 0), "camera": (44, 100, -22),
         "paintbrush": (30, 82, 8), "microphone": (36, 118, -10), "phone": (34, 92, 0),
         "ice_cream": (32, 92, 4), "harp": (30, 78, -4), "drum": (22, 70, -16), "gift": (26, 74, -12),
         "bread": (28, 74, -4), "hen": (28, 76, -18), "gourd": (28, 86, 0), "syringe": (30, 80, 6),
         "volleyball": (26, 74, -4), "football": (26, 74, -4), "fish": (24, 62, 10),
         "cane": (20, 34, 8), "wand": (44, 74, 14), "violin": (58, 52, 4), "accordion": (24, 84, -12),
         "lollipop": (32, 96, 2), "pizza": (30, 94, 10), "scissors": (34, 82, 6), "dog": (26, 30, 12),
         "notebook": (34, 72, -10), "riot_shield": (34, 62, 2), "bell": (34, 78, 8),
         "carrot": (30, 90, 2), "net": (22, 34, 14)}


def _ball(s: Scene, at: Vec, r: float, mat: str, group: str) -> None:
    s.ellipsoid(at, (r, r, r), mat, LAYER, group=group)


def _umbrella(s: Scene, hand: Vec, f: Vec) -> None:
    top = hand + f @ vec(-0.13, 0.66, -0.10)
    s.tube(hand - vec(0, 0.05, 0), top, 0.012, 0.012, "wood", LAYER, "stick")
    for i in range(8):  # panels in two colours, like a dome
        turn = f @ rot_y(45 * i)
        for t in np.linspace(0, 1, 7):
            a = np.radians(8 + 74 * t)
            s.ellipsoid(top + turn @ vec(0, 0.150 * np.cos(a) - 0.150, 0.250 * np.sin(a)),
                        (0.022 + 0.074 * np.sin(a), 0.020, 0.034), "toy" if i % 2 else "eye_white",
                        LAYER, turn @ rot_x(74 * t), f"panel{i % 2}")
    s.tube(top, top + vec(0, 0.05, 0), 0.012, 0.005, "wood", LAYER, "tip")


def _balloon(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(0.10, 0.52, -0.02)
    s.tube(hand, c - vec(0, 0.10, 0), 0.007, 0.007, "eye_white", LAYER, "string")
    s.ellipsoid(c, (0.092, 0.110, 0.092), "toy", LAYER, group="balloon")
    s.tube(c - vec(0, 0.105, 0), c - vec(0, 0.130, 0), 0.012, 0.024, "toy", LAYER, "knot")
    s.ellipsoid(c + f @ vec(-0.030, 0.045, 0.070), (0.020, 0.028, 0.014), "eye_white", LAYER,
                group="balloon")


def _kite(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(0.14, 0.50, -0.04)
    turn = f @ rot_y(42) @ rot_z(-22)
    s.tube(hand, c, 0.007, 0.007, "eye_white", LAYER, "string")
    for t in np.linspace(-1, 1, 15):  # a diamond of four pieces
        wide = 0.135 * (1 - abs(t))
        for sign in (-1, 1):
            s.box(c + turn @ vec(sign * wide / 2, 0.165 * t, 0), (wide / 2 + 0.004, 0.014, 0.014),
                  "toy" if (t > 0) == (sign > 0) else "gold", LAYER, turn, f"cloth{sign}{t > 0}")
    low = c - turn @ vec(0, 0.165, 0)
    for i in range(1, 4):
        at = low + f @ vec(0.030 * (-1) ** i, -0.045 * i, 0)
        s.tube(low if i == 1 else at + f @ vec(-0.060 * (-1) ** i, 0.045, 0), at, 0.007, 0.007,
               "eye_white", LAYER, "string")
        s.ellipsoid(at, (0.026, 0.014, 0.012), "toy" if i % 2 else "gold", LAYER, group=f"bow{i}")


def _flag(s: Scene, hand: Vec, f: Vec) -> None:
    top, turn = hand + vec(0, 0.80, 0), f @ rot_y(42)  # it blows back, so no view sees only its edge
    s.tube(hand - vec(0, 0.14, 0), top, 0.014, 0.014, "wood", LAYER, "pole")
    _ball(s, top + vec(0, 0.012, 0), 0.022, "gold", "knob")
    for t in np.linspace(0, 1, 10):
        at = top + turn @ vec(0.020 + 0.200 * t, -0.080 - 0.012 * np.sin(6 * t), 0.02 * np.sin(5 * t))
        s.box(at, (0.014, 0.070, 0.014), "toy", LAYER, turn, "cloth")
        s.box(at, (0.014, 0.017, 0.018), "eye_white", LAYER, turn, "band")


def _tray(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(0.02, 0.050, 0.03)
    s.ellipsoid(c, (0.120, 0.014, 0.120), "metal", LAYER, group="tray")
    s.ellipsoid(c + vec(0, 0.010, 0), (0.096, 0.010, 0.096), "eye_white", LAYER, group="cloth")
    s.tube(c + f @ vec(-0.045, 0.01, 0), c + f @ vec(-0.045, 0.095, 0), 0.026, 0.030, "potion", LAYER,
           "glass")
    s.ellipsoid(c + f @ vec(0.040, 0.020, 0.010), (0.048, 0.036, 0.048), "crust", LAYER, group="cake")
    _ball(s, c + f @ vec(0.040, 0.062, 0.010), 0.018, "cape", "cherry")


def _magnifier(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(0, 0.135, 0.03)
    s.tube(hand - vec(0, 0.03, 0), c - vec(0, 0.055, 0), 0.018, 0.016, "wood", LAYER, "handle")
    for i in range(16):
        a = 2 * np.pi * i / 16
        _ball(s, c + f @ vec(0.066 * np.sin(a), 0.066 * np.cos(a), 0), 0.016, "gold", "rim")
    s.ellipsoid(c, (0.058, 0.058, 0.010), "glow", LAYER, f, "glass")


def _camera(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(-0.045, 0.030, 0.045)
    s.box(c, (0.078, 0.050, 0.034), "gunmetal", LAYER, f, "body")
    s.box(c + f @ vec(0, 0.030, 0), (0.080, 0.014, 0.036), "metal", LAYER, f, "top")
    s.tube(c + f @ vec(0, -0.004, 0.03), c + f @ vec(0, -0.004, 0.085), 0.038, 0.040, "outline", LAYER,
           "lens")
    s.ellipsoid(c + f @ vec(0, -0.004, 0.088), (0.028, 0.028, 0.012), "glow", LAYER, f, "glass")
    s.box(c + f @ vec(0.045, 0.058, 0), (0.020, 0.014, 0.018), "eye_white", LAYER, f, "flashlight")


def _paintbrush(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(0.015, 0.02, 0.05)  # a palette, with a brush through it
    turn = f @ rot_x(-38)
    s.ellipsoid(c, (0.115, 0.086, 0.016), "crust", LAYER, turn, "palette")
    for i, mat in enumerate(("cape", "gold", "leaf", "shield", "eye_white")):
        a = np.radians(-70 + 48 * i)
        s.ellipsoid(c + turn @ vec(0.074 * np.sin(a), 0.052 * np.cos(a), 0.016), (0.022, 0.020, 0.012),
                    mat, LAYER, turn, f"paint{i}")
    s.tube(hand, hand + f @ vec(0.10, 0.17, 0.02), 0.012, 0.010, "wood", LAYER, "brush")
    s.tube(hand + f @ vec(0.10, 0.17, 0.02), hand + f @ vec(0.125, 0.215, 0.025), 0.022, 0.008, "cape",
           LAYER, "hair")


def _bread(s: Scene, hand: Vec, f: Vec) -> None:
    c, way = hand + f @ vec(0, 0.03, 0.04), f @ rot_z(-28)
    for t in np.linspace(-1, 1, 11):
        r = float(0.044 * (1 - 0.55 * t * t) ** 0.5)
        s.ellipsoid(c + way @ vec(0, 0.155 * t, 0), (r, 0.030, r), "crust", LAYER, way, "loaf")
    for cut in (-0.55, 0.0, 0.55):
        s.ellipsoid(c + way @ vec(0, 0.155 * cut, 0.034), (0.030, 0.011, 0.014), "straw", LAYER,
                    way @ rot_z(26), f"cut{cut}")


def _syringe(s: Scene, hand: Vec, f: Vec) -> None:
    way = f @ rot_x(50)
    s.tube(hand + way @ vec(0, 0.02, 0), hand + way @ vec(0, 0.13, 0), 0.030, 0.030, "eye_white", LAYER,
           "barrel")
    s.tube(hand + way @ vec(0, 0.03, 0.012), hand + way @ vec(0, 0.09, 0.012), 0.027, 0.027, "potion",
           LAYER, "dose")
    s.tube(hand + way @ vec(0, 0.13, 0), hand + way @ vec(0, 0.20, 0), 0.008, 0.005, "metal", LAYER,
           "needle")
    s.tube(hand + way @ vec(0, 0.02, 0), hand - way @ vec(0, 0.05, 0), 0.010, 0.010, "metal", LAYER,
           "plunger")
    s.ellipsoid(hand - way @ vec(0, 0.055, 0), (0.028, 0.010, 0.028), "metal", LAYER, way, "thumb")


def _harp(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(0.0, 0.05, 0.06)
    s.tube(c + f @ vec(-0.09, -0.12, 0), c + f @ vec(-0.10, 0.18, 0), 0.020, 0.018, "gold", LAYER,
           "post")
    path = [c + f @ vec(-0.10 + 0.20 * t, 0.18 - 0.075 * np.sin(np.pi * t) + 0.02 * t, 0)
            for t in np.linspace(0, 1, 8)]
    for a, b in pairwise(path):
        s.tube(a, b, 0.018, 0.018, "gold", LAYER, "neck")
    s.tube(path[-1], c + f @ vec(-0.09, -0.12, 0), 0.026, 0.032, "gold", LAYER, "body")
    for t in (0.25, 0.45, 0.65, 0.82):
        low = path[-1] + (c + f @ vec(-0.09, -0.12, 0) - path[-1]) * (1 - t)
        s.tube(path[round(t * 7)], low, 0.006, 0.006, "eye_white", LAYER, "strings")


def _microphone(s: Scene, hand: Vec, f: Vec) -> None:
    way = f @ rot_x(-16)
    s.tube(hand - way @ vec(0, 0.05, 0), hand + way @ vec(0, 0.07, 0), 0.016, 0.024, "outline", LAYER,
           "grip")
    _ball(s, hand + way @ vec(0, 0.105, 0), 0.040, "metal", "head")


def _phone(s: Scene, hand: Vec, f: Vec) -> None:
    turn = f @ rot_x(24)
    s.box(hand + f @ vec(0, 0.055, 0.02), (0.038, 0.066, 0.010), "outline", LAYER, turn, "case")
    for side in (-1, 1):
        s.box(hand + f @ vec(0, 0.055, 0.02) + turn @ vec(0, 0.004, 0.009 * side), (0.028, 0.050, 0.006),
              "glow" if side < 0 else "toy", LAYER, turn, f"face{side}")


def _ice_cream(s: Scene, hand: Vec, f: Vec) -> None:
    s.tube(hand - vec(0, 0.045, 0) + f @ vec(0, 0, 0.03), hand + f @ vec(0, 0.065, 0.03), 0.008, 0.042,
           "crust", LAYER, "cone")
    _ball(s, hand + f @ vec(0, 0.095, 0.03), 0.050, "blush", "scoop1")
    _ball(s, hand + f @ vec(0, 0.158, 0.03), 0.040, "eye_white", "scoop2")
    _ball(s, hand + f @ vec(0.004, 0.202, 0.03), 0.016, "cape", "cherry")


def _drum(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(-0.10, -0.045, 0.06)
    s.tube(c - vec(0, 0.065, 0), c + vec(0, 0.055, 0), 0.105, 0.105, "toy", LAYER, "shell")
    s.ellipsoid(c + vec(0, 0.068, 0), (0.098, 0.014, 0.098), "eye_white", LAYER, group="skin")
    for y in (-0.060, 0.052):
        for i in range(18):
            a = 2 * np.pi * i / 18
            _ball(s, c + vec(0.104 * np.sin(a), y, 0.104 * np.cos(a)), 0.015, "gold", "hoop")
    for x in (-0.05, 0.04):
        s.tube(c + f @ vec(x, 0.085, 0.02), c + f @ vec(x * 2.6, 0.175, -0.03), 0.010, 0.010, "wood",
               LAYER, f"stick{x}")


def _gift(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(-0.03, 0.03, 0.05)
    s.box(c, (0.078, 0.066, 0.066), "toy", LAYER, f, "box")
    s.box(c, (0.018, 0.069, 0.069), "gold", LAYER, f, "ribbon")
    s.box(c, (0.081, 0.069, 0.016), "gold", LAYER, f, "ribbon")
    for sign in (-1, 1):
        s.ellipsoid(c + f @ vec(sign * 0.030, 0.085, 0), (0.030, 0.020, 0.016), "gold", LAYER,
                    f @ rot_z(sign * 24), f"bow{sign}")


def _hen(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(-0.03, 0.045, 0.05)
    s.ellipsoid(c, (0.092, 0.066, 0.064), "eye_white", LAYER, f, "trunk")
    s.tube(c + f @ vec(-0.075, 0.01, 0), c + f @ vec(-0.125, 0.065, -0.01), 0.040, 0.014, "eye_white",
           LAYER, "tail")
    head = c + f @ vec(0.082, 0.088, 0.01)
    s.tube(c + f @ vec(0.05, 0.01, 0), head, 0.044, 0.034, "eye_white", LAYER, "neck")
    _ball(s, head, 0.038, "eye_white", "head")
    s.ellipsoid(head + f @ vec(0, 0.040, 0), (0.026, 0.020, 0.010), "cape", LAYER, f, "comb")
    s.tube(head + f @ vec(0.02, 0, 0.02), head + f @ vec(0.062, -0.006, 0.03), 0.016, 0.005, "gold",
           LAYER, "beak")
    _ball(s, head + f @ vec(0.014, 0.008, 0.034), 0.011, "outline", "eye")
    s.ellipsoid(c + f @ vec(-0.01, 0.006, 0.055), (0.052, 0.034, 0.018), "straw", LAYER, f, "wing")


def _gourd(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(0, 0.030, 0.045)
    s.ellipsoid(c, (0.050, 0.054, 0.050), "wood", LAYER, group="gourd")
    s.tube(c + vec(0, 0.03, 0), c + vec(0, 0.062, 0), 0.034, 0.040, "wood", LAYER, "gourd")
    s.ellipsoid(c + vec(0, 0.066, 0), (0.038, 0.014, 0.038), "leaf", LAYER, group="herb")
    s.tube(c + vec(0, 0.05, 0), c + f @ vec(0.045, 0.135, -0.02), 0.009, 0.009, "metal", LAYER, "straw")


def _volleyball(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(0.0, 0.055, 0.045)
    _ball(s, c, 0.084, "eye_white", "ball")
    for turn, mat in ((0, "toy"), (60, "gold"), (120, "toy")):  # curved bands
        for a in np.linspace(0, 2 * np.pi, 20, endpoint=False):
            s.ellipsoid(c + f @ rot_z(turn) @ rot_y(26) @ vec(0.076 * np.sin(a), 0, 0.076 * np.cos(a)),
                        (0.012, 0.012, 0.012), mat, LAYER, group="ball")


def _football(s: Scene, hand: Vec, f: Vec) -> None:
    c, way = hand + f @ vec(0.0, 0.050, 0.045), f @ rot_x(64)
    s.ellipsoid(c, (0.058, 0.098, 0.058), "wood", LAYER, way, "ball")
    for y in (-0.055, 0.055):
        s.ellipsoid(c + way @ vec(0, y, 0), (0.050, 0.009, 0.050), "eye_white", LAYER, way, f"ring{y}")
    s.box(c + f @ vec(0, 0.055, 0), (0.008, 0.010, 0.030), "eye_white", LAYER, f, "lace")


def _fish(s: Scene, hand: Vec, f: Vec) -> None:
    s.tube(hand, hand - vec(0, 0.045, 0), 0.007, 0.007, "eye_white", LAYER, "line")
    c = hand - vec(0, 0.135, 0)
    s.ellipsoid(c, (0.046, 0.092, 0.030), "toy", LAYER, f, "body")
    s.ellipsoid(c + f @ vec(0.012, -0.01, 0.010), (0.030, 0.070, 0.024), "metal", LAYER, f, "body")
    for sign in (-1, 1):
        s.tube(c - vec(0, 0.08, 0), c + f @ vec(sign * 0.045, -0.140, 0), 0.022, 0.010, "toy", LAYER,
               "tail")
    _ball(s, c + f @ vec(0.012, 0.055, 0.026), 0.011, "outline", "eye")


def _cane(s: Scene, hand: Vec, f: Vec) -> None:
    foot = vec(hand[0], 0.012, hand[2]) + f @ vec(0.01, 0, 0.03)
    s.tube(hand, foot, 0.016, 0.013, "wood", LAYER, "stick")
    for t in np.linspace(0, 1, 7):
        a = np.pi * t
        _ball(s, hand + f @ vec(0, 0.030 + 0.030 * np.sin(a), 0.034 * np.cos(a)), 0.018, "wood", "crook")
    _ball(s, foot, 0.018, "outline", "tip")


def _wand(s: Scene, hand: Vec, f: Vec) -> None:
    way = f @ rot_x(34) @ rot_z(-16)
    s.tube(hand - way @ vec(0, 0.05, 0), hand + way @ vec(0, 0.17, 0), 0.013, 0.012, "outline", LAYER,
           "wand")
    s.tube(hand + way @ vec(0, 0.17, 0), hand + way @ vec(0, 0.225, 0), 0.015, 0.012, "eye_white", LAYER,
           "end")


def _violin(s: Scene, hand: Vec, f: Vec) -> None:
    """Under the chin: the hand is at the end of the neck, the bow lies across the strings."""
    tail = hand + f @ vec(-0.09, 0.035, -0.20)
    way = tail - hand
    s.tube(hand - way * 0.18, hand + way * 0.55, 0.013, 0.015, "outline", LAYER, "neck")
    _ball(s, hand - way * 0.20, 0.020, "wood", "scroll")
    for t, r in ((0.46, 0.058), (0.68, 0.048), (0.94, 0.074)):
        s.ellipsoid(hand + way * t, (r, 0.028, r * 1.05), "case", LAYER, f, "body")
    s.tube(hand + way * 0.3 + vec(0, 0.026, 0), hand + way * 0.95 + vec(0, 0.026, 0), 0.006, 0.006,
           "eye_white", LAYER, "strings")
    mid = hand + way * 0.58 + vec(0, 0.040, 0)
    s.tube(mid + f @ vec(-0.17, -0.03, 0.09), mid + f @ vec(0.10, 0.03, -0.03), 0.009, 0.007, "wood",
           LAYER,
           "bow")


def _accordion(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(-0.115, 0.005, 0.035)
    for i, x in enumerate(np.linspace(-0.075, 0.075, 5)):
        s.box(c + f @ vec(x, 0, 0), (0.0195, 0.070 if i % 2 else 0.078, 0.048),
              "eye_white" if i % 2 else "outline", LAYER, f, f"fold{i % 2}")
    for sign in (-1, 1):
        s.box(c + f @ vec(sign * 0.115, 0, 0), (0.024, 0.086, 0.056), "toy", LAYER, f, f"end{sign}")
        s.box(c + f @ vec(sign * 0.115, 0, 0.058), (0.010, 0.066, 0.006), "eye_white", LAYER, f,
              f"keys{sign}")


def _carrot(s: Scene, hand: Vec, f: Vec) -> None:
    low, top = hand - vec(0, 0.05, 0), hand + f @ vec(0, 0.10, 0.02)
    s.tube(low, top, 0.014, 0.044, "flame", LAYER, "root")
    for side in (-1, 0, 1):
        end = top + f @ vec(0.02 * side, 0.09, 0.045 * side)
        s.tube(top, end, 0.018, 0.008, "leaf", LAYER, "leaves")


def _lollipop(s: Scene, hand: Vec, f: Vec) -> None:
    turn = f @ rot_y(24)
    c = hand + f @ vec(0, 0.135, 0.02)
    s.tube(hand - vec(0, 0.03, 0), c, 0.008, 0.008, "eye_white", LAYER, "stick")
    s.ellipsoid(c, (0.076, 0.076, 0.022), "toy", LAYER, turn, "candy")
    for i in range(9):  # one white turn on each face
        a, r = 0.7 * i, 0.004 + 0.0062 * i
        for side in (-1, 1):
            s.ellipsoid(c + turn @ vec(r * np.cos(a), r * np.sin(a), 0.018 * side), (0.009, 0.009,
                        0.008),
                        "eye_white", LAYER, turn, "swirl")


def _pizza(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(-0.02, 0.045, 0.045)
    for i in range(2):
        s.box(c + vec(0, 0.040 * i, 0), (0.115, 0.018, 0.105), "eye_white", LAYER, f, f"box{i}")
    s.ellipsoid(c + vec(0, 0.058, 0), (0.066, 0.006, 0.060), "toy", LAYER, f, "print")
    s.box(c + vec(0, 0.040, 0) + f @ vec(0, 0, 0.105), (0.050, 0.010, 0.004), "toy", LAYER, f, "word")


def _scissors(s: Scene, hand: Vec, f: Vec) -> None:
    c = hand + f @ vec(0, 0.055, 0.02)
    for sign in (-1, 1):
        way = f @ rot_z(sign * 17)
        s.tube(c, c + way @ vec(0, 0.135, 0), 0.016, 0.005, "metal", LAYER, f"blade{sign}")
        for a in np.linspace(0, 2 * np.pi, 9)[:-1]:
            _ball(s, c + way @ vec(0.024 * np.cos(a), -0.055 + 0.024 * np.sin(a), 0), 0.010, "toy",
                  f"loop{sign}")
    _ball(s, c, 0.012, "gold", "screw")


def _dog(s: Scene, hand: Vec, f: Vec) -> None:
    """A small dog on a lead, on the ground beside whoever holds it."""
    k = 1.35
    c = vec(hand[0], 0, hand[2]) + f @ vec(0.15, 0, 0.16)
    c[1] = 0.130 * k

    def part(x: float, y: float, z: float, size: tuple[float, float, float], mat: str,
             group: str) -> None:
        s.ellipsoid(c + f @ vec(x * k, y * k, z * k), (size[0] * k, size[1] * k, size[2] * k), mat,
                    LAYER, f,
                    group)

    part(0, 0, 0, (0.052, 0.054, 0.105), "crust", "trunk")
    part(0, -0.022, 0, (0.044, 0.040, 0.088), "eye_white", "chest")
    for x in (-0.034, 0.034):
        for z in (-0.070, 0.070):
            s.tube(c + f @ vec(x * k, -0.02 * k, z * k), c + f @ vec(x * k, -0.110 * k, z * k), 0.028,
                   0.026,
                   "crust", LAYER, f"leg{x}{z}")
    part(0, 0.090, 0.110, (0.056, 0.052, 0.054), "crust", "head")
    part(0, 0.074, 0.162, (0.028, 0.024, 0.034), "eye_white", "muzzle")
    part(0, 0.084, 0.196, (0.013, 0.013, 0.013), "outline", "nose")
    for side in (-1, 1):
        part(0.052 * side, 0.094, 0.106, (0.018, 0.042, 0.026), "wood", f"ear{side}")
        part(0.024 * side, 0.104, 0.156, (0.011, 0.011, 0.011), "outline", "eye")
    part(0, 0.052, 0.082, (0.046, 0.016, 0.044), "toy", "collar")
    s.tube(c + f @ vec(0, 0.04, -0.12), c + f @ vec(0, 0.155, -0.182), 0.024, 0.012, "crust", LAYER,
           "tail")
    s.tube(hand, c + f @ vec(0, 0.07, 0.11), 0.007, 0.007, "toy", LAYER, "lead")


def _net(s: Scene, hand: Vec, f: Vec) -> None:
    """The net of a gladiator, gathered in the hand and open below, with weights on its edge."""
    top = hand + f @ vec(0.02, 0.01, 0.02)
    ring = [top + f @ vec(0.150 * np.sin(a), -0.225 + 0.030 * np.sin(2 * a), 0.120 * np.cos(a))
            for a in np.linspace(0, 2 * np.pi, 11)]
    for i, (one, two) in enumerate(pairwise(ring)):
        s.tube(top, one, 0.012, 0.010, "straw", LAYER, "cord")
        s.tube(one, two, 0.012, 0.012, "straw", LAYER, "edge")
        half, next_half = top + (one - top) * 0.58, top + (two - top) * 0.58
        s.tube(half, next_half, 0.010, 0.010, "straw", LAYER, "edge")
        if i % 2 == 0:
            s.ellipsoid(one, (0.022,) * 3, "gunmetal", LAYER, group=f"weight{i}")
    s.ellipsoid(top, (0.036, 0.032, 0.036), "straw", LAYER, group="knot")


def _notebook(s: Scene, hand: Vec, f: Vec) -> None:
    """Open, its screen towards whoever holds it and its lid towards the viewer."""
    c = hand + f @ vec(-0.055, 0.030, 0.050)
    s.box(c, (0.105, 0.010, 0.070), "gunmetal", LAYER, f, "keys")
    lid = f @ rot_x(18)
    middle = c + f @ vec(0, 0, 0.070) + lid @ vec(0, 0.070, 0)
    s.box(middle, (0.105, 0.070, 0.010), "gunmetal", LAYER, lid, "lid")
    s.box(middle - lid @ vec(0, 0, 0.008), (0.090, 0.056, 0.006), "glow", LAYER, lid, "screen")
    s.ellipsoid(middle + lid @ vec(0, 0, 0.010), (0.020, 0.020, 0.006), "glow", LAYER, lid, "mark")


def _riot_shield(s: Scene, hand: Vec, f: Vec) -> None:
    frame = f @ rot_y(14)
    c = hand + frame @ vec(-0.03, -0.015, 0.075)
    for x in (-0.085, 0, 0.085):  # it curves around the body
        bent = frame @ rot_y(190 * x)
        at = c - frame @ vec(-x, 0, 2.2 * x * x)
        s.box(at, (0.050, 0.205, 0.014), "gunmetal", LAYER, bent, "plate")
    s.box(c + frame @ vec(0, 0.115, 0.012), (0.080, 0.040, 0.010), "glow", LAYER, frame, "window")
    s.box(c + frame @ vec(0, -0.045, 0.014), (0.085, 0.020, 0.010), "eye_white", LAYER, frame, "band")


def _bell(s: Scene, hand: Vec, f: Vec) -> None:
    s.tube(hand + f @ vec(0, -0.02, 0), hand + f @ vec(0, 0.055, 0.01), 0.016, 0.016, "wood", LAYER,
           "handle")
    top = hand + f @ vec(0, -0.030, 0)
    for t in np.linspace(0, 1, 6):
        r = 0.038 + 0.042 * float(t) ** 2
        s.ellipsoid(top - f @ vec(0, 0.095 * t, 0), (r, 0.020, r), "gold", LAYER, f, "bell")
    s.ellipsoid(top - f @ vec(0, 0.115, 0), (0.024,) * 3, "outline", LAYER, group="clapper")


HELD: dict[str, Holder] = {
    "umbrella": _umbrella, "balloon": _balloon, "kite": _kite, "flag": _flag, "tray": _tray,
    "magnifier": _magnifier, "camera": _camera, "paintbrush": _paintbrush, "bread": _bread,
    "syringe": _syringe, "harp": _harp, "microphone": _microphone, "phone": _phone,
    "ice_cream": _ice_cream, "drum": _drum, "gift": _gift, "hen": _hen, "gourd": _gourd,
    "volleyball": _volleyball, "football": _football, "fish": _fish, "cane": _cane, "wand": _wand,
    "violin": _violin, "accordion": _accordion, "lollipop": _lollipop, "pizza": _pizza,
    "scissors": _scissors, "dog": _dog, "net": _net, "notebook": _notebook,
    "riot_shield": _riot_shield, "bell": _bell, "carrot": _carrot,
}
