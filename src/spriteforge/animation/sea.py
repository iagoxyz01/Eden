"""Animals of the sea. All but the seal swim over the ground point, as the fish does."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.creatures import _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]


def _afloat(p: Pose, up: float) -> float:
    return (up + p["bob"] * 2 + p["lift"]) * (1 - _dead(p))


def _beat(p: Pose) -> float:
    return float(np.sin(p["sway"] / 6)) * 0.6 + 0.7 * _stride(p)


def _cetacean(whale: bool) -> Builder:
    """A whale with a wide jaw and a spout, or a dolphin with a beak and a tall fin."""

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
        beat = _beat(p) * (1 - down)
        f = rot_x(p["lean"] * 0.5 + (0 if whale else -10 * beat))
        c = vec(0, 0.25, 0.02)
        girth, low = (0.200, -0.34) if whale else (0.122, -0.31)

        def at(x: float, y: float, z: float) -> Vec:  # the tail swings up and down
            return c + f @ vec(x, y + 0.30 * beat * max(-z - 0.05, 0) ** 1.4, z)

        for z in np.linspace(low, 0.20, 14):
            t = (z - low) / (0.20 - low)
            r = float(0.030 + (girth - 0.030) * np.sin(np.pi / 2 * min(1.18 * t, 1)) ** 1.3) * bulk
            s.ellipsoid(at(0, 0, float(z)), (r, r * (0.86 if whale else 1), 0.055), "skin", "body", f,
                        "trunk", (1, 1, 0.25))
            if t > 0.25:
                s.ellipsoid(at(0, -r * 0.30, float(z)), (r * 0.90, r * 0.68, 0.055), "belly", "body", f,
                            "under", (1, 1, 0.25))
        head = at(0, 0, 0.22)
        if whale:
            s.ellipsoid(head, (0.195 * bulk, 0.170, 0.130), "skin", "head", f, "trunk")
            s.ellipsoid(at(0, -0.062 - 0.03 * strike, 0.225), (0.186 * bulk, 0.108, 0.128), "belly",
                        "head", f, "under")
            for x in (-0.09, -0.03, 0.03, 0.09):  # grooves under the jaw
                s.tube(at(x, -0.110, 0.325 - 0.25 * abs(x)), at(x, -0.155, 0.16), 0.010, 0.008, "hair",
                       "head", f"groove{x}")
            _creature_eyes(s, head, f, (0.200 * bulk, 0.165, 0.132), p, 0.022, 0.032, 62, -4)
            spout = 0.06 + 0.16 * strike
            for turn in (-34, 0, 34):
                root = at(0, 0.150, 0.13)
                s.tube(root, root + rot_z(turn) @ vec(0, spout, 0), 0.020, 0.030, "glow", "spout",
                       f"jet{turn}")
        else:
            s.ellipsoid(head, (0.112 * bulk, 0.108, 0.105), "skin", "head", f, "trunk")
            for y, tilt, mat in ((-0.030, -10 * strike, "skin"), (-0.052, 14 * strike, "belly")):
                s.tube(at(0, y, 0.27), at(0, y, 0.27) + f @ rot_x(tilt) @ vec(0, -0.006, 0.120), 0.046,
                       0.024, mat, "head", f"beak{y}", flat=0.6, rot=f)
            _creature_eyes(s, head, f, (0.114 * bulk, 0.110, 0.107), p, 0.022, 0.032, 56, 4)
            for t in np.linspace(0, 1, 7):  # the fin on its back, swept behind
                s.ellipsoid(at(0, 0.105 + 0.110 * float(t), -0.01 - 0.085 * float(t) ** 1.4),
                            (0.016, 0.026, 0.056 * (1 - 0.78 * float(t))), "hair", "fin", f, "fin")
        for sign in (-1, 1):
            out = f @ rot_z(sign * (-28 + 22 * beat)) @ rot_y(sign * 34)
            root = at(sign * girth * 0.80 * bulk, -girth * 0.45, 0.10)
            long = 0.120 if whale else 0.085
            s.ellipsoid(root + out @ vec(sign * long * 0.8, 0, 0), (long, 0.020, 0.048), "hair",
                        f"flipper{sign}", out, f"flipper{sign}")
            fluke = f @ rot_x(-26 * beat) @ rot_y(sign * 32)
            s.ellipsoid(at(0, 0, low - 0.02) + fluke @ vec(sign * 0.085, 0, -0.02),
                        (0.108, 0.018, 0.048), "hair", "tail", fluke, f"fluke{sign}")
        return _end(s, p, head, c, tip=180, lift=_afloat(p, 0.12))

    return build


def _jellyfish(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    pulse = 0.09 * np.sin(p["sway"] / 5) + 0.10 * _stride(p)
    f = rot_x(0.7 * p["lean"])
    c = vec(0, 0.42 * (1 - 0.55 * down), 0)
    wide, tall = 0.215 * bulk * (1 + pulse), 0.185 * (1 - pulse)
    s.ellipsoid(c + f @ vec(0, 0.04, 0), (wide, tall, wide), "skin", "body", f, "bell")
    s.ellipsoid(c + f @ vec(0, 0.095, 0.02), (wide * 0.66, tall * 0.76, wide * 0.66), "belly", "body", f,
                "gleam")
    for i in range(12):  # the scalloped hem
        a = 2 * np.pi * i / 12
        s.ellipsoid(c + f @ vec(wide * 0.88 * np.sin(a), -0.035, wide * 0.88 * np.cos(a)),
                    (0.054, 0.042, 0.054), "hair", "body", f, f"hem{i % 2}")
    for i in range(9):  # long threads, which stretch to sting
        a = 2 * np.pi * i / 9
        inner = i % 3 == 0
        root = c + f @ vec(wide * 0.58 * np.sin(a), -0.05, wide * 0.58 * np.cos(a))
        long = (0.24 if inner else 0.32) * (1 - 0.6 * down) * (1 - pulse)
        for t in np.linspace(0, 1, 11):
            wave = 0.030 * np.sin(5 * t + p["sway"] / 4 + 1.7 * i) * t
            at = root + vec(wave + 0.05 * np.sin(a) * t, -long * t, wave * 0.6 + 0.24 * strike * t * t
                            + 0.05 * np.cos(a) * t)
            r = (0.034 if inner else 0.021) * (1 - 0.6 * t)
            s.ellipsoid(at, (r, 0.026, r), "belly" if inner else "hair", f"thread{i}",
                        group=f"thread{i}")
    _creature_eyes(s, c + f @ vec(0, 0.03, 0), f, (wide * 1.0, tall, wide * 1.0), p, 0.032, 0.048, 24, 2)
    return _end(s, p, c, c, tip=0, lift=_afloat(p, 0.06))


def _starfish(spec: CharacterSpec, p: Pose) -> Posed:
    """It stands on two of its arms, a little tilted back, and walks from one to the other."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    rock = 13 * _stride(p) + 3 * np.sin(p["sway"] / 6)
    f = rot_x(-16 + 0.8 * p["lean"] - 58 * down) @ rot_z(rock + 72 * strike)
    c = vec(0, 0.26, 0)
    s.ellipsoid(c, (0.150 * bulk, 0.150, 0.088), "skin", "body", f, "disc")
    for i in range(5):
        a = np.radians(72 * i)
        way = vec(np.sin(a), np.cos(a), 0)
        for t in np.linspace(0, 1, 9):
            r = 0.092 * (1 - 0.66 * t)
            at = c + f @ (way * (0.08 + 0.205 * t) * vec(bulk, 1, 1) + vec(0, 0, -0.012 * t))
            s.ellipsoid(at, (r, r, r * 0.84), "skin", f"arm{i}", f, "disc")
            if t > 0.2 and round(t * 8) % 2 == 0:  # bumps down each arm
                s.ellipsoid(at + f @ vec(0, 0, r * 0.66), (r * 0.40,) * 3, "belly", f"arm{i}",
                            group=f"bump{i}")
            s.ellipsoid(at - f @ vec(0, 0, r * 0.34), (r * 0.94, r * 0.94, r * 0.66), "hair", f"arm{i}",
                        f, "back")
    face = f @ rot_z(-72 * strike)
    _creature_eyes(s, c + f @ vec(0, 0.01, 0), face, (0.150, 0.140, 0.092), p, 0.028, 0.044, 22, 10)
    s.ellipsoid(c + face @ vec(0, -0.046, 0.088), (0.038, 0.014 + 0.016 * strike, 0.016), "gape", "face",
                face, "mouth")
    return _end(s, {**p, "draw": 0.5 * strike}, c, c, tip=0)


def _seahorse(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    f = rot_x(0.7 * p["lean"] + 5 * _beat(p))
    c = vec(0, 0.36, -0.02)
    path = []
    for t in np.linspace(0, 1, 15):  # the trunk: chest out, narrow at both ends
        r = 0.042 + 0.066 * float(np.sin(np.pi * min(0.18 + 0.72 * t, 1)))
        path.append((vec(0, 0.170 - 0.340 * t, 0.055 * np.sin(np.pi * t)), r * bulk))
    for i, (at, r) in enumerate(path):
        s.ellipsoid(c + f @ at, (r, 0.030, r), "hair" if i % 3 == 2 else "skin", "body", f,
                    f"ring{i % 3 == 2}")
        s.ellipsoid(c + f @ (at + vec(0, 0, r * 0.42)), (r * 0.66, 0.030, r * 0.66), "belly", "body", f,
                    "belly")
    end = path[-1][0]
    for t in np.linspace(0, 1, 18):  # the tail curls forward into a ring
        a, out = 3.5 * np.pi * t ** 0.85, 0.082 * (1 - 0.70 * t)
        thin = 0.044 - 0.028 * t
        s.ellipsoid(c + f @ (end + vec(0, -0.09 * min(1, 2.4 * t) - out * np.sin(a),
                                       0.085 - out * np.cos(a) - 0.01)), (thin,) * 3, "skin", "tail",
                    group="tail")
    head = c + f @ vec(0, 0.215, 0.050)
    nod = f @ rot_x(8 + p["head"] - 14 * strike)
    s.tube(c + f @ vec(0, 0.140, -0.005), head, 0.056, 0.062, "skin", "body", "neck")
    s.ellipsoid(head, (0.072, 0.074, 0.088), "skin", "head", nod, "skull")
    tip = head + nod @ vec(0, -0.030, 0.195)
    s.tube(head + nod @ vec(0, -0.014, 0.05), tip, 0.040, 0.026, "skin", "head", "snout")
    s.ellipsoid(tip, (0.034, 0.034, 0.018), "belly", "head", nod, "lip")
    if strike > 0.3 and not down:
        for i in range(3):
            s.ellipsoid(tip + nod @ vec(0.02 * (i - 1), 0.02 * i, 0.06 + 0.07 * i * strike),
                        (0.026 - 0.005 * i,) * 3, "glow", "spout", group=f"bubble{i}")
    for i, (y, z) in enumerate(((0.092, 0.030), (0.100, -0.020), (0.070, -0.066), (0.020, -0.090))):
        low = head + nod @ vec(0, y * 0.6, z * 0.7)
        s.tube(low, head + nod @ vec(0, y * 1.40, z * 1.55), 0.028, 0.007, "gold", "head", f"crown{i}")
    flap = 20 * np.sin(p["sway"] / 2)
    s.ellipsoid(c + f @ vec(0, 0.010, -0.095), (0.014, 0.074, 0.056), "gold", "fin", f @ rot_y(flap),
                "fin")
    _creature_eyes(s, head, nod, (0.074, 0.076, 0.090), p, 0.024, 0.034, 58, 14)
    return _end(s, p, head, c, tip=-84, lift=_afloat(p, 0.05))


def _seal(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    hop = abs(_stride(p))
    rise = (0.20 + 0.05 * strike) * (1 - 0.7 * down)
    base = vec(0, 0.095 + p["bob"], 0)

    def spine(t: float) -> Vec:  # from the hind flippers up to the neck, arched in a hop
        return base + vec(0, rise * max(t - 0.45, 0) ** 1.5 * 2.2 + 0.05 * hop * np.sin(np.pi * t),
                          -0.30 + 0.46 * t)

    for t in np.linspace(0, 1, 15):
        r = (0.040 + 0.098 * float(np.sin(np.pi * min(0.10 + 0.66 * t, 1)))) * bulk
        s.ellipsoid(spine(float(t)), (r, r * 0.92, 0.062), "skin", "body", group="trunk")
        if t > 0.45:
            s.ellipsoid(spine(float(t)) + vec(0, -0.022, r * 0.34), (r * 0.78, r * 0.80, 0.060), "belly",
                        "body", group="chest")
    for i, (along, x, y) in enumerate(((0.35, 0.05, 0.8), (0.48, -0.06, 0.8), (0.60, 0.04, 0.85),
                                   (0.24, -0.02, 0.75))):
        s.ellipsoid(spine(along) + vec(x, 0.110 * y, 0), (0.026, 0.020, 0.028), "hair", "body",
                    group=f"spot{i}")
    neck = spine(1.0)
    f = rot_x(p["head"] * 0.6 - 10 * strike)
    head = neck + vec(0, 0.110 * (1 - 0.6 * down), 0.050)
    s.tube(neck, head, 0.092 * bulk, 0.090, "skin", "body", "trunk")
    s.ellipsoid(head, (0.108, 0.100, 0.104), "skin", "head", f, "skull")
    for sign in (-1, 1):
        cheek = head + f @ vec(sign * 0.030, -0.034, 0.094)
        s.ellipsoid(cheek, (0.040, 0.034, 0.040), "belly", "head", f, "cheeks")
        for up in (-0.014, 0.010):
            s.tube(cheek + f @ vec(sign * 0.022, up, 0.02), cheek + f @ vec(sign * 0.095, up * 2.2, 0.0),
                   0.007, 0.005, "eye_white", "face", f"whisker{sign}{up}")
        step = 0.06 * _stride(p) * sign
        shoulder = spine(0.80) + vec(sign * 0.090 * bulk, -0.03, 0)
        hand = vec(sign * 0.225, 0.020, float(shoulder[2]) + 0.050 + step)
        s.tube(shoulder, hand, 0.044, 0.030, "hair", f"flipper{sign}", flat=0.7, rot=np.eye(3))
        s.ellipsoid(hand + vec(sign * 0.018, -0.002, 0.012), (0.054, 0.016, 0.040), "hair",
                    f"flipper{sign}", group=f"hand{sign}")
        fin = rot_y(sign * 24)
        s.ellipsoid(spine(0) + vec(sign * 0.045, 0.02 * hop, -0.075), (0.036, 0.016, 0.080), "hair",
                    "tail", fin, f"hind{sign}")
    s.ellipsoid(head + f @ vec(0, -0.010, 0.128), (0.026, 0.018, 0.016), "eye", "face", f, "nose")
    if strike > 0.3:
        s.ellipsoid(head + f @ vec(0, -0.068, 0.092), (0.038, 0.026 * strike, 0.030), "gape", "face", f,
                    "gape")
    _creature_eyes(s, head, f, (0.110, 0.102, 0.106), p, 0.028, 0.040, 36, 14)
    return _end(s, p, head, neck, tip=-84)


SEA: dict[str, Builder] = {
    "whale": _cetacean(True), "dolphin": _cetacean(False), "jellyfish": _jellyfish,
    "starfish": _starfish, "seahorse": _seahorse, "seal": _seal,
}
