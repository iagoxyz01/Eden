"""Apes, reptiles, birds, insects and living things of snow and pumpkin.

They take the same pose and materials as the animals of ``creatures`` and ``beasts``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.creatures import ONE, _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, _limb, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]


def _ape(big: bool) -> Builder:
    """A gorilla walks on its knuckles; a monkey is slight, with round ears and a long tail."""
    chest_r = 0.205 if big else 0.115
    arm_r = 0.074 if big else 0.040
    head_r = (0.130, 0.128, 0.122) if big else (0.132, 0.122, 0.118)

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        r = chest_r * b_bulk(spec)
        strike = max(p["draw"], 0)
        hips = vec(0, 0.24 + p["bob"], -0.10)
        chest = hips + rot_x(0.4 * p["lean"]) @ vec(0, 0.17 + 0.10 * strike, 0.17 - 0.06 * strike)
        for t in np.linspace(0, 1, 6):
            size = r * (0.78 + 0.26 * t)
            s.ellipsoid(hips + (chest - hips) * t, (size, size * 0.92, size * 0.80), "skin", "body",
                        group="trunk")
        s.ellipsoid(chest + vec(0, -0.02, r * 0.42), (r * 0.78, r * 0.70, r * 0.52), "belly", "body",
                    group="bib")
        for index, (sign, phase) in enumerate(((-1, "r"), (1, "l"))):
            _, foot, _ = _limb(
                s, hips + vec(sign * r * 0.62, -0.02, 0), ONE, p[f"leg_{phase}"] * 0.8,
                -p[f"knee_{phase}"] * 0.6 - 10, sign * 10, 0.21, (arm_r * 1.25, arm_r, arm_r * 0.9),
                ("skin", "skin"), f"leg_{index}")
            s.ellipsoid(foot + vec(0, 0, 0.035), (arm_r * 0.95, arm_r * 0.55, arm_r * 1.5), "belly",
                        f"leg_{index}", group=f"foot{sign}")
            other = p["leg_l"] if sign < 0 else p["leg_r"]
            shoulder = chest + vec(sign * r * 0.92, 0.03, 0.02)
            swing = other * 0.55 * (1 - strike) + 125 * strike * (1 if sign < 0 or big else 0.4)
            _, hand, _ = _limb(
                s, shoulder, ONE, swing + 8, 14 * (1 - strike) + 30 * strike, sign * 10, 0.36,
                (arm_r * 1.15, arm_r, arm_r * 1.05), ("skin", "skin"), f"arm_{index}")
            s.ellipsoid(hand, (arm_r * 1.15,) * 3, "belly", f"arm_{index}", group=f"hand{sign}")
        nod = rot_x(p["head"] * 0.6 + p["lean"] * 0.4)
        head = chest + vec(0, r * 0.72 + 0.075, r * 0.40 + 0.03)
        s.ellipsoid(head, head_r, "skin", "head", nod, "skull")
        s.ellipsoid(head + nod @ vec(0, -0.018, 0.052), (0.098, 0.088, 0.086), "belly", "head", nod,
                    "face")
        s.ellipsoid(head + nod @ vec(0, -0.055, 0.100), (0.070, 0.046, 0.052), "belly", "head", nod,
                    "muzzle")
        if big:
            s.tube(head + nod @ vec(-0.075, 0.048, 0.098), head + nod @ vec(0.075, 0.048, 0.098),
                   0.024, 0.024,
                   "skin", "head", "brow")
            s.ellipsoid(head + nod @ vec(0, 0.095, -0.03), (0.062, 0.070, 0.085), "skin", "head", nod,
                        "crest")
        if strike > 0.3:
            s.ellipsoid(head + nod @ vec(0, -0.068, 0.135), (0.044, 0.030 * strike, 0.018), "gape",
                        "face", nod,
                        "gape")
        for sign in (-1, 1):
            ear = 0.024 if big else 0.046
            s.ellipsoid(head + nod @ vec(sign * (head_r[0] + ear * 0.5), 0.0, -0.01), (ear, ear * 1.1,
                                                                                       ear * 0.6),
                        "belly", "head", nod, f"ear{sign}")
        _creature_eyes(s, head, nod, (0.108, 0.100, 0.142), p, 0.018, 0.030, 26, 12)
        if not big:
            wave = 0.05 * np.sin(p["sway"] / 6)
            for t in np.linspace(0, 1, 14):
                a = 4.4 * t
                s.ellipsoid(hips + vec(wave * t, -0.02 + 0.26 * t + 0.05 * np.sin(a),
                                       -0.13 - 0.12 * np.sin(a * 0.7)),
                            (0.024,) * 3, "skin", "tail", group="tail")
        return _end(s, {**p, "draw": 0}, head, chest, tip=-84)

    return build


def _crocodile(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike = b_bulk(spec), max(p["draw"], 0)
    wave = 0.05 * _stride(p) + 0.02 * np.sin(p["sway"] / 7)
    mid = vec(0, 0.13 + p["bob"], 0)
    for t in np.linspace(-1, 1, 8):
        r = (0.130 - 0.030 * t * t) * bulk
        at = mid + vec(wave * np.sin(2 * t), 0, 0.19 * t)
        s.ellipsoid(at, (r * 1.10, r * 0.74, 0.070), "skin", "body", group="trunk")
        s.ellipsoid(at - vec(0, 0.030, 0), (r * 0.98, r * 0.60, 0.070), "belly", "body", group="under")
    for t in np.linspace(0, 1, 15):  # the tail, with a ridge of scales
        r = 0.090 * (1 - t) + 0.014
        at = mid + vec(-wave * 3.0 * np.sin(2.4 * t), -0.05 * t, -0.20 - 0.36 * t)
        s.ellipsoid(at, (r, r * 0.86, r), "skin", "tail", group="tail")
        if round(t * 14) % 2 == 0:
            s.tube(at + vec(0, r * 0.6, 0), at + vec(0, r + 0.030, -0.01), 0.020, 0.005, "hair", "tail",
                   f"scale{t:.2f}")
    for z in (-0.15, -0.07, 0.01, 0.09):
        for sign in (-1, 1):
            at = mid + vec(sign * 0.045, 0.084 * bulk, z)
            s.tube(at, at + vec(0, 0.040, -0.01), 0.022, 0.006, "hair", "body", f"s{z}{sign}")
    for index, (z, sign, phase) in enumerate(((0.13, -1, "r"), (0.13, 1, "l"), (-0.14, -1, "l"),
                                              (-0.14, 1, "r"))):
        step = p[f"leg_{phase}"] / 60
        hip = mid + vec(sign * 0.10 * bulk, -0.02, z)
        foot = vec(sign * 0.205 * bulk, 0.022 + 0.03 * max(step, 0), z + 0.02 + 0.09 * step)
        s.tube(hip, foot, 0.048, 0.034, "skin", f"leg_{index}")
        s.ellipsoid(foot + vec(0, 0, 0.025), (0.040, 0.020, 0.045), "skin", f"leg_{index}",
                    group=f"foot{index}")
    head = mid + vec(wave, 0.045 + 0.03 * strike, 0.29 + 0.03 * strike)
    up, down = rot_x(-24 * strike), rot_x(14 * strike)
    s.ellipsoid(head, (0.098, 0.066, 0.090), "skin", "head", group="skull")
    s.tube(head + up @ vec(0, 0.008, 0.04), head + up @ vec(0, 0.0, 0.215), 0.070, 0.050, "skin",
           "head", "snout",
           flat=0.55, rot=up)
    s.tube(head + down @ vec(0, -0.034, 0.03), head + down @ vec(0, -0.034, 0.205), 0.062, 0.042,
           "belly", "head",
           "jaw", flat=0.45, rot=down)
    if strike > 0.3:
        s.tube(head + vec(0, -0.012, 0.05), head + vec(0, -0.012, 0.16), 0.050, 0.034, "gape", "face",
               "gape",
               flat=0.4, rot=ONE)
    for sign in (-1, 1):
        for i in range(3):
            tooth = head + up @ vec(sign * 0.050, -0.018, 0.09 + 0.045 * i)
            s.tube(tooth, tooth - up @ vec(0, 0.030, 0), 0.012, 0.004, "bone", "face", f"tooth{sign}{i}")
        eye = head + vec(sign * 0.056, 0.058, 0.01)
        s.ellipsoid(eye, (0.034, 0.034, 0.036), "skin", "head", group=f"brow{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(eye + vec(sign * 0.012, 0.008, 0.018), (0.022, 0.024, 0.022), "eye", "face",
                        group=f"brow{sign}")
    return _end(s, p, head, mid, tip=180)


def _bird(kind: str) -> Builder:
    """A bird on the wing: an owl with a round face, an eagle, a phoenix with a tail of fire."""
    owl, phoenix = kind == "owl", kind == "phoenix"

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        bulk, strike = b_bulk(spec), max(p["draw"], 0)
        up = 0.30 * (1 - _dead(p))
        lean = rot_x(20 + 0.5 * p["lean"] + 14 * strike)
        c = vec(0, 0.15 + up + p["bob"], 0)
        size = 0.135 if owl else 0.112
        s.ellipsoid(c, (size * bulk, size * 1.30, size * 1.02 * bulk), "skin", "body", lean, "trunk")
        s.ellipsoid(c + lean @ vec(0, -0.015, 0.045), (size * 0.78, size * 1.08, size * 0.72), "belly",
                    "body",
                    lean, "bib")
        nod = rot_x(p["head"] * 0.6)
        head = c + lean @ vec(0, size * 1.32, 0.03) + vec(0, 0, 0.07 * strike)
        r = 0.132 if owl else 0.092
        s.ellipsoid(head, (r, r * 0.92, r * 0.94), "skin" if owl or phoenix else "hair", "head", nod,
                    "skull")
        if owl:
            for sign in (-1, 1):
                s.ellipsoid(head + nod @ vec(sign * 0.054, 0, 0.080), (0.062, 0.068, 0.046), "belly",
                            "head", nod,
                            f"disc{sign}")
                tuft = head + nod @ vec(sign * 0.080, 0.075, 0)
                s.tube(tuft, tuft + nod @ vec(sign * 0.030, 0.075, 0), 0.036, 0.008, "hair", "head",
                       f"tuft{sign}")
        if phoenix:
            for i, x in enumerate((-0.03, 0, 0.03)):
                s.tube(head + vec(x, 0.07, -0.02), head + vec(x * 2.4, 0.17 - 0.03 * (i != 1), -0.06),
                       0.026,
                       0.008, "flame", "head", f"crest{i}")
        beak = head + nod @ vec(0, -0.012, r * 0.90)
        s.tube(beak, beak + nod @ vec(0, -0.040, 0.060 if not owl else 0.025), 0.030, 0.008, "gold",
               "face",
               "beak")
        if kind == "toucan":  # a pale throat, and a beak as long as its body with a dark tip
            s.ellipsoid(c + lean @ vec(0, size * 0.86, 0.062), (0.074, 0.074, 0.058), "belly", "head",
                        nod, "throat")
            for i, along in enumerate(np.linspace(0, 1, 9)):
                s.ellipsoid(beak + nod @ vec(0, 0.006 - 0.050 * along * along, 0.185 * along),
                            (0.034 - 0.010 * along, 0.050 - 0.026 * along, 0.024),
                            "eye" if i > 6 else "gold", "face", nod, f"bill{i > 6}")
        eye = (r * 1.05, r, r * (1.20 if owl else 1.04))
        _creature_eyes(s, head, nod, eye, p, 0.028 if owl else 0.018, 0.040 if owl else 0.028,
                       26 if owl else 40, 10)
        beat = p["wing"] if abs(p["wing"]) > 1 else 40 * np.sin(np.pi * _stride(p))
        for sign in (-1, 1):
            a = np.radians((12 + 0.8 * beat) * (1 - _dead(p)) + 10 * _dead(p))
            out = vec(sign * np.cos(a), np.sin(a), 0)
            root = c + lean @ vec(sign * size * 0.75, size * 0.50, -0.07)
            out = out + vec(0, 0, -0.30)
            s.tube(root, root + out * 0.32, 0.044, 0.022, "wing", f"wing{sign}", "arm")
            for i in range(7):  # long feathers, longest near the tip
                t = (i + 0.5) / 7
                at = root + out * 0.34 * t
                tip = at + vec(sign * 0.05 * t, -0.035, -0.11 - 0.09 * np.sin(np.pi * (0.25 + 0.6 * t)))
                s.tube(at, tip, 0.038, 0.020, "flame" if phoenix and i % 2 else "wing", f"wing{sign}",
                       f"feather{i}")
            claw = c + lean @ vec(sign * 0.045, -size * 1.15, 0.02) + vec(0, 0, 0.10 * strike)
            s.tube(c + lean @ vec(sign * 0.045, -size * 0.8, 0.02), claw, 0.026, 0.018, "gold",
                   f"leg{sign}")
            s.ellipsoid(claw + vec(0, -0.006, 0.018), (0.028, 0.016, 0.034), "gold", f"leg{sign}",
                        group=f"claw{sign}")
        drift = 0.04 * np.sin(p["sway"] / 6)
        for i, x in enumerate((-0.05, 0, 0.05)):
            base = c + lean @ vec(x * 0.6, -size * 0.9, -0.04)
            long = 0.30 if phoenix else 0.13
            s.tube(base, base + vec(x * 1.5 + drift, -0.05, -long), 0.040, 0.026,
                   "flame" if phoenix else "wing",
                   "tail", f"plume{i}")
            if phoenix:
                s.ellipsoid(base + vec(x * 1.5 + drift, -0.05, -long), (0.034,) * 3, "flame_core",
                            "tail",
                            group=f"tip{i}")
        return _end(s, p, head, c, tip=180)

    return build


def _insect(flies: bool) -> Builder:
    """An ant, or a bee with wings, stripes and a sting."""

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        bulk, strike = b_bulk(spec), max(p["draw"], 0)
        c = vec(0, (0.36 if flies else 0.17) * (1 - 0.7 * _dead(p)) + p["bob"], 0.02)
        s.ellipsoid(c, (0.092 * bulk, 0.090, 0.092), "hair" if flies else "skin", "body", group="chest")
        rear = c + vec(0, 0.0, -0.19) + (vec(0, -0.10, 0.12) * strike if flies else 0)
        tilt = rot_x(18 if not flies else -20 - 40 * strike)
        for i, t in enumerate(np.linspace(-1, 1, 7)):
            r = 0.128 * (1 - 0.55 * t * t) ** 0.5 * bulk
            s.ellipsoid(rear + tilt @ vec(0, 0, -0.115 * t), (r, r * 0.94, 0.034),
                        "hair" if flies and i % 2 else "skin", "tail", tilt,
                        f"ring{i}" if flies else "bulb")
        if flies:
            sting = rear + tilt @ vec(0, 0, -0.115)
            s.tube(sting, sting + tilt @ vec(0, 0, -0.085), 0.026, 0.005, "eye", "tail", "sting")
        head = c + vec(0, 0.045, 0.145)
        s.ellipsoid(head, (0.110, 0.098, 0.092), "skin", "head", group="skull")
        for sign in (-1, 1):
            if p["eyes"] > 0.5:
                s.ellipsoid(head + vec(sign * 0.066, 0.018, 0.050), (0.040, 0.052, 0.038), "eye", "face",
                            group=f"eye{sign}")
                s.ellipsoid(head + vec(sign * 0.072, 0.038, 0.080), (0.014,) * 3, "eye_white", "face",
                            group=f"eye{sign}")
            root = head + vec(sign * 0.035, 0.080, 0.03)
            bend = root + vec(sign * 0.045, 0.085, 0.03)
            s.tube(root, bend, 0.014, 0.012, "hair", "head", f"feeler{sign}")
            s.tube(bend, bend + vec(sign * 0.030, 0.020, 0.075), 0.012, 0.014, "hair", "head",
                   f"feeler{sign}")
            if not flies:
                jaw = head + vec(sign * 0.045, -0.050, 0.070)
                s.tube(jaw, jaw + vec(-sign * (0.03 - 0.05 * strike), -0.01, 0.075), 0.024, 0.007,
                       "hair", "face",
                       f"jaw{sign}")
            for i, turn in enumerate((52, 90, 130)):
                step = _stride(p) * (1 if (i + (sign > 0)) % 2 else -1)
                a = np.radians(turn - 16 * step)
                way = vec(sign * np.sin(a), 0, np.cos(a))
                if flies:
                    s.tube(c + way * 0.07 - vec(0, 0.05, 0), c + way * 0.12 - vec(0, 0.17, 0), 0.018,
                           0.010,
                           "hair", f"leg{sign}{i}")
                    continue
                knee = c + way * 0.20 + vec(0, 0.055 + 0.03 * max(step, 0), 0)
                s.tube(c + way * 0.06, knee, 0.024, 0.020, "hair", f"leg{sign}{i}")
                s.tube(knee, vec(0, 0.014 + 0.04 * max(step, 0), c[2]) + way * 0.31, 0.020, 0.010,
                       "hair",
                       f"leg{sign}{i}")
            if flies:
                beat = np.radians(28 + 0.7 * p["wing"] * (1 - _dead(p)))
                f = rot_z(sign * np.degrees(beat)) @ rot_y(sign * 22)
                for size, back in ((0.150, 0.0), (0.105, -0.09)):
                    at = c + vec(sign * 0.03, 0.075, back) + f @ vec(sign * size, 0, -0.02)
                    s.ellipsoid(at, (size, 0.012, size * 0.46), "wing", f"wing{sign}", f, f"wing{back}")
        return _end(s, p, head, c, tip=180)

    return build


def _snowman(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, hop = b_bulk(spec), abs(_stride(p)) * (1 - _dead(p))
    f = rot_x(p["lean"] * 0.7) @ rot_z(5 * _stride(p))
    low = vec(0, 0.17 + p["bob"] + 0.05 * hop, 0)
    s.ellipsoid(low, (0.205 * bulk, 0.180, 0.200 * bulk), "skin", "body", group="low")
    mid = low + f @ vec(0, 0.225, 0)
    s.ellipsoid(mid, (0.155 * bulk, 0.140, 0.150 * bulk), "skin", "body", group="mid")
    head = mid + f @ vec(0, 0.205, 0.01)
    nod = f @ rot_x(p["head"] * 0.6)
    s.ellipsoid(head, (0.128, 0.120, 0.122), "skin", "head", nod, "skull")
    s.ellipsoid(mid + f @ vec(0, 0.105, 0), (0.118, 0.034, 0.116), "scarf", "body", f, "scarf")
    s.tube(mid + f @ vec(0.06, 0.09, 0.10), mid + f @ vec(0.08, -0.05, 0.15), 0.034, 0.030, "scarf",
           "body", "end")
    for y in (0.045, -0.035):
        s.ellipsoid(mid + f @ vec(0, y, 0.146 * bulk), (0.020, 0.020, 0.014), "eye", "body", f,
                    f"button{y}")
    s.tube(head + nod @ vec(0, -0.010, 0.110), head + nod @ vec(0, -0.022, 0.225), 0.030, 0.007,
           "gold", "face",
           "carrot")
    s.ellipsoid(head + nod @ vec(0, 0.082, 0), (0.155, 0.020, 0.155), "hat", "headgear", nod, "brim")
    s.tube(head + nod @ vec(0, 0.085, 0), head + nod @ vec(0, 0.215, -0.01), 0.098, 0.096, "hat",
           "headgear",
           "top")
    s.ellipsoid(head + nod @ vec(0, 0.112, 0), (0.102, 0.022, 0.102), "scarf", "headgear", nod, "band")
    for sign in (-1, 1):
        lift = np.radians(24 + 0.35 * p["arm_r" if sign < 0 else "arm_l"])
        root = mid + f @ vec(sign * 0.13 * bulk, 0.03, 0.02)
        end = root + f @ vec(sign * 0.20 * np.cos(lift), 0.20 * np.sin(lift),
                             0.09 + 0.10 * max(p["draw"], 0))
        s.tube(root, end, 0.019, 0.014, "wood", f"arm{sign}", "stick")
        for x, y in ((0.03, 0.055), (0.06, 0.0)):
            s.tube(end, end + f @ vec(sign * x, y, 0.01), 0.012, 0.007, "wood", f"arm{sign}", f"twig{y}")
    _creature_eyes(s, head, nod, (0.130, 0.122, 0.124), p, 0.020, 0.028, 26, 14)
    return _end(s, p, head, mid, tip=-84)


def _pumpkin(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike = b_bulk(spec), max(p["draw"], 0)
    hop = abs(_stride(p)) * (1 - _dead(p))
    f = rot_x(p["lean"] * 0.6) @ rot_z(6 * _stride(p))
    c = vec(0, 0.29 + p["bob"] + 0.05 * hop, 0)
    for i in range(10):  # ribs
        way = rot_y(36 * i) @ vec(0, 0, 1)
        s.ellipsoid(c + f @ (way * 0.120 * bulk), (0.110 * bulk, 0.168, 0.110 * bulk), "skin", "body", f,
                    f"rib{i % 2}")
    s.tube(c + f @ vec(0, 0.15, 0), c + f @ vec(0.03, 0.25, -0.02), 0.038, 0.028, "hair", "head", "stem")
    leaf = c + f @ vec(0.03, 0.165, 0.02)
    s.tube(leaf, leaf + f @ vec(0.12, -0.02, 0.03), 0.042, 0.014, "hair", "head", "leaf", flat=0.4,
           rot=f)
    out = 0.222 * bulk
    for sign in (-1, 1):
        for t in np.linspace(0, 1, 4):  # slanting eyes
            at = f @ rot_y(sign * (36 - 18 * t)) @ vec(0, 0.060 - 0.040 * t, out - 0.008)
            s.ellipsoid(c + at, (0.026, 0.024, 0.020), "glow", "face", f, "carved")
        leg = vec(sign * 0.080, 0.13, 0)
        step = _stride(p) * sign
        foot = vec(sign * 0.095, 0.026 + 0.05 * max(step, 0) + p["bob"], 0.02 + 0.08 * step)
        s.tube(leg, foot, 0.040, 0.036, "hair", f"leg{sign}")
        s.ellipsoid(foot + vec(0, 0, 0.025), (0.042, 0.026, 0.058), "hair", f"leg{sign}",
                    group=f"foot{sign}")
        lift = np.radians(-30 + 0.5 * p["arm_r" if sign < 0 else "arm_l"])
        root = c + f @ vec(sign * out * 0.85, 0.0, 0.02)
        hand = root + f @ vec(sign * 0.12, 0.12 * np.sin(lift), 0.07 + 0.14 * strike)
        s.tube(root, hand, 0.030, 0.026, "hair", f"arm{sign}", "vine")
        for x in (-0.02, 0.02):
            s.tube(hand, hand + f @ vec(x + sign * 0.03, 0.01, 0.055), 0.018, 0.007, "hair",
                   f"arm{sign}",
                   f"thorn{x}")
    for i in range(9):  # a grin of teeth that opens to bite
        a = -44 + 11 * i
        dip = 0.030 * (abs(a) / 44) ** 2
        open_ = 0.020 + 0.026 * strike - 0.010 * (i % 2)
        s.ellipsoid(c + f @ rot_y(a) @ vec(0, -0.070 + dip, out - 0.010), (0.026, open_, 0.020),
                    "glow", "face",
                    f, "carved")
    return _end(s, p, c, c, tip=-84)


CRITTERS: dict[str, Builder] = {
    "gorilla": _ape(True), "monkey": _ape(False), "crocodile": _crocodile, "owl": _bird("owl"),
    "eagle": _bird("eagle"), "phoenix": _bird("phoenix"), "toucan": _bird("toucan"),
    "bee": _insect(True), "ant": _insect(False),
    "snowman": _snowman, "pumpkin": _pumpkin,
}
