"""Monsters that are not an animal: spirits, germs, loose hands and skulls, food and rocks that walk."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np

from spriteforge.animation import creatures
from spriteforge.animation.beasts import FEATURES, Shape, walker
from spriteforge.animation.beasts import SHAPES as BEARS
from spriteforge.animation.creatures import _dead, _end, _grazer, _stride
from spriteforge.animation.myths import _feathered
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]
GOLDEN = 2.399963  # the angle that spreads points evenly over a ball


def _hover(p: Pose, up: float) -> float:
    return float((up + 0.025 * np.sin(p["sway"] / 5)) * (1 - _dead(p)))


def _stare(
    s: Scene,
    p: Pose,
    at: Vec,
    f: Vec,
    apart: float,
    size: float,
    white: str = "eye_white",
    cross: bool = True,
) -> None:
    """Two eyes that look straight ahead, with angry lids."""
    for sign in (-1, 1):
        eye = at + f @ vec(sign * apart, 0, 0)
        if p["eyes"] < 0.5:
            s.box(eye, (size, 0.010, 0.020), "eye", "face", f, f"eye{sign}")
            continue
        s.ellipsoid(eye, (size, size * 1.2, size * 0.6), white, "face", f, f"eye{sign}")
        s.ellipsoid(
            eye + f @ vec(-sign * size * 0.15, -size * 0.10, size * 0.45),
            (size * 0.55, size * 0.75, size * 0.4),
            "eye",
            "face",
            f,
            f"eye{sign}",
        )
        if cross:
            s.box(
                eye + f @ vec(0, size * 1.10, size * 0.35),
                (size * 1.15, size * 0.26, size * 0.4),
                "eye",
                "face",
                f @ rot_z(sign * 20),
                f"brow{sign}",
            )


def _mouth(s: Scene, p: Pose, at: Vec, f: Vec, wide: float) -> None:
    strike = max(p["draw"], 0)
    s.ellipsoid(at, (wide, 0.014 + 0.034 * strike, 0.026), "gape", "face", f, "mouth")
    for sign in (-1, 1):
        s.tube(
            at + f @ vec(sign * wide * 0.5, 0.014 + 0.026 * strike, 0.014),
            at + f @ vec(sign * wide * 0.5, -0.020, 0.018),
            0.013,
            0.004,
            "bone",
            "face",
            f"tooth{sign}",
        )


# --- great beasts -----------------------------------------------------------------------------------
def _wyvern(spec: CharacterSpec, p: Pose) -> Posed:
    """A dragon on two legs, whose wings are its arms."""
    posed = creatures._dragon(spec, p)
    s = posed.scene
    s.prims[:] = [q for q in s.prims if q.layer not in ("leg_0", "leg_1")]
    tail = [q.center for q in s.prims if q.layer == "tail"]
    if tail:  # a barb at the end of its tail
        for sign in (-1, 0, 1):
            s.tube(
                tail[-1],
                tail[-1] + vec(sign * 0.055, 0.045, -0.060 - 0.02 * (sign == 0)),
                0.024,
                0.005,
                "hair",
                "tail",
                f"barb{sign}",
            )
    return posed


def _sea_serpent(spec: CharacterSpec, p: Pose) -> Posed:
    """A long body that comes out of the water in arches."""
    s = Scene()
    bulk, strike, live = b_bulk(spec), max(p["draw"], 0), 1 - _dead(p)
    turn = p["sway"] / 7 + 2.0 * _stride(p)
    path = []
    for t in np.linspace(0, 1, 44).tolist():
        r = (0.026 + 0.062 * min(3.0 * t, 1)) * bulk
        wave = float(np.sin(4.6 * np.pi * t + 0.4 * np.sin(turn)))
        y = 0.115 * max(wave, 0) * live + r * 0.55
        if wave < -0.15 and live > 0.5 and t < 0.9:
            y = -0.2
        path.append((vec(0.055 * np.sin(5 * t + turn), y, -0.48 + 0.62 * t), r))
    for i, (at, r) in enumerate(path):
        if at[1] < 0:
            continue
        s.ellipsoid(at, (r, r, r * 0.8), "skin", "body", group="trunk")
        s.ellipsoid(
            at - vec(0, r * 0.35, 0), (r * 0.90, r * 0.76, r * 0.8), "belly", "body", group="under"
        )
        if i % 2 == 0:
            s.tube(
                at + vec(0, r * 0.8, 0),
                at + vec(0, r + 0.050, -0.03),
                0.026,
                0.006,
                "hair",
                "fin",
                f"spine{i}",
            )
    neck, r = path[-1][0], path[-1][1]
    neck = vec(neck[0], max(neck[1], r * 0.6), neck[2])
    head = neck + vec(0, (0.330 - 0.10 * strike) * live + 0.03, 0.090 + 0.13 * strike)
    for t in np.linspace(0, 1, 12).tolist():
        at = neck + (head - neck) * vec(t, np.sin(np.pi / 2 * t), t * t)
        s.ellipsoid(at, (0.082 * bulk, 0.082, 0.076), "skin", "body", group="trunk")
        s.ellipsoid(
            at + vec(0, -0.010, 0.028), (0.062 * bulk, 0.070, 0.062), "belly", "body", group="under"
        )
    f = rot_x(8 + p["head"] * 0.6 - 8 * strike)
    s.ellipsoid(head, (0.104, 0.090, 0.110), "skin", "head", f, "skull")
    s.tube(
        head + f @ vec(0, -0.006, 0.07),
        head + f @ vec(0, -0.012, 0.185),
        0.070,
        0.050,
        "skin",
        "head",
        "snout",
    )
    s.tube(
        head + f @ vec(0, -0.055, 0.05),
        head + f @ rot_x(30 * strike) @ vec(0, -0.062, 0.165),
        0.056,
        0.038,
        "belly",
        "head",
        "jaw",
    )
    for sign in (-1, 1):
        for i, (y, z) in enumerate(((0.085, -0.10), (0.020, -0.12), (-0.045, -0.10))):  # fins like ears
            low = head + f @ vec(sign * 0.080, 0.4 * y, -0.02)
            s.tube(
                low,
                low + f @ vec(sign * 0.115, y, z * 0.7),
                0.032,
                0.010,
                "hair" if i != 1 else "gold",
                "head",
                f"frill{sign}{i}",
            )
        s.tube(
            head + f @ vec(sign * 0.040, -0.030, 0.20),
            head + f @ vec(sign * 0.110, -0.075, 0.215),
            0.011,
            0.005,
            "gold",
            "head",
            f"barb{sign}",
        )
    _creature_eyes(s, head, f, (0.106, 0.092, 0.112), p, 0.024, 0.030, 42, 24)
    return _end(s, {**p, "draw": strike * 0.4}, head, vec(0, 0.12, 0), tip=0)


def _sphinx(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    """The head of a pharaoh, with its striped cloth, on a lion with wings."""
    s.ellipsoid(head + f @ vec(0, 0.040, -0.030), (0.132, 0.112, 0.118), "gold", "head", f, "cloth")
    for i, y in enumerate((0.055, 0.010, -0.035, -0.080, -0.125, -0.165)):
        for sign in (-1, 1):
            s.ellipsoid(
                head + f @ vec(sign * (0.108 + 0.012 * i), y, -0.020),
                (0.044, 0.024, 0.058),
                "cloth" if i % 2 else "gold",
                "head",
                f,
                f"cloth{i % 2}",
            )
    s.ellipsoid(head + f @ vec(0, 0.098, 0.052), (0.092, 0.026, 0.060), "cloth", "head", f, "band")
    s.tube(
        head + f @ vec(0, 0.095, 0.095),
        head + f @ vec(0, 0.160, 0.115),
        0.020,
        0.016,
        "gold",
        "head",
        "cobra",
    )
    s.box(head + f @ vec(0, -0.115, 0.085), (0.020, 0.046, 0.018), "cloth", "head", f, "beard")
    s.ellipsoid(head + f @ vec(0, -0.020, 0.104), (0.016, 0.022, 0.018), "belly", "face", f, "nose")
    s.box(head + f @ vec(0, -0.058, 0.094), (0.026, 0.007, 0.010), "gape", "face", f, "lips")
    s.ellipsoid(
        mid + vec(0, 0.02, k.long * 0.95),
        (wide * 0.86, deep * 0.74, 0.066),
        "cloth",
        "body",
        group="collar",
    )
    for sign in (-1, 1):
        _feathered(s, p, mid + vec(sign * wide * 0.6, deep * 0.75, k.long * 0.2), sign, 0.30)
    root = mid + vec(0, deep * 0.4, -k.long * 1.02)
    wave = 0.05 * np.sin(p["sway"] / 7)
    for t in np.linspace(0, 1, 11).tolist():
        s.ellipsoid(
            root + vec(wave * t, 0.17 * t**1.5, -0.16 * np.sin(1.6 * t)),
            (0.026 + 0.022 * (t > 0.85),) * 3,
            "gold" if t > 0.85 else "skin",
            "tail",
            group=f"tail{t > 0.85}",
        )


def _naga(spec: CharacterSpec, p: Pose) -> Posed:
    """A person down to the waist, and a snake below."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    turn = 1.4 * _stride(p) + p["sway"] / 14
    c = vec(0, 0.360 * (1 - 0.6 * down) + p["bob"], 0.02)
    f = rot_x(0.7 * p["lean"]) @ rot_y(0.6 * p["twist"])
    for i, t in enumerate(np.linspace(0, 1, 40).tolist()):  # one coil on the floor, then up to the waist
        r = (0.022 + 0.078 * min(1.6 * t, 1)) * (0.6 + 0.4 * bulk)
        a = 2.5 * np.pi * t + 0.6 * np.sin(turn) - 1.2
        out = 0.235 * (1 - t) ** 0.6
        rise = max(t - 0.72, 0) / 0.28
        at = vec(
            out * np.sin(a), r * 0.85 + (c[1] - 0.05 - r) * rise, out * np.cos(a) - 0.03 * (1 - rise)
        )
        s.ellipsoid(
            at,
            (r, r, r),
            "hair" if i % 6 in (4, 5) else "skin",
            "body",
            group=f"coil{i % 6 in (4, 5)}{i // 14}",
        )
        if t > 0.74:
            s.ellipsoid(
                at + vec(0, 0, 0.028), (r * 0.72, r * 0.8, r * 0.9), "belly", "body", group="under"
            )
    s.ellipsoid(c + f @ vec(0, -0.005, 0), (0.100 * bulk, 0.036, 0.084), "gold", "body", f, "belt")
    s.tube(c, c + f @ vec(0, 0.135, 0), 0.078 * bulk, 0.110 * bulk, "belly", "body", "trunk")
    s.ellipsoid(c + f @ vec(0, 0.125, 0.020), (0.118 * bulk, 0.052, 0.082), "cloth", "body", f, "top")
    head = c + f @ vec(0, 0.285, 0.020)
    nod = f @ rot_x(p["head"])
    s.tube(c + f @ vec(0, 0.15, 0), head, 0.040, 0.038, "belly", "body", "neck")
    s.ellipsoid(head, (0.094, 0.102, 0.094), "belly", "head", nod, "skull")
    for sign in (-1, 1):  # the hood of a cobra behind its head
        s.ellipsoid(
            head + nod @ vec(sign * 0.075, -0.020, -0.050),
            (0.092, 0.130, 0.030),
            "skin",
            "hood",
            nod @ rot_z(-sign * 12),
            "hood",
        )
        s.ellipsoid(
            head + nod @ vec(sign * 0.095, -0.015, -0.028),
            (0.044, 0.080, 0.018),
            "hair",
            "hood",
            nod @ rot_z(-sign * 12),
            f"mark{sign}",
        )
    s.ellipsoid(head + nod @ vec(0, 0.058, -0.012), (0.098, 0.060, 0.092), "skin", "head", nod, "cap")
    s.ellipsoid(head + nod @ vec(0, 0.062, 0.084), (0.020, 0.024, 0.014), "gold", "head", nod, "gem")
    _creature_eyes(s, head, nod, (0.096, 0.104, 0.096), p, 0.020, 0.030, 28, 0)
    joints = {}
    for side, sign in (("r", -1), ("l", 1)):
        sh = c + f @ vec(sign * 0.128 * bulk, 0.128, 0)
        arm = f @ rot_z(sign * (16 + 0.5 * p[f"arm_{side}_out"])) @ rot_x(-p[f"arm_{side}"])
        elbow = sh + arm @ vec(0, -0.110, 0)
        fist = elbow + arm @ rot_x(-34 - 30 * strike) @ vec(0, -0.110, 0)
        s.tube(sh, elbow, 0.040, 0.032, "belly", f"arm_{side}", f"arm{sign}")
        s.tube(elbow, fist, 0.032, 0.026, "belly", f"arm_{side}", f"fore{sign}")
        s.ellipsoid(
            elbow + (fist - elbow) * 0.6,
            (0.038, 0.030, 0.038),
            "gold",
            f"arm_{side}",
            arm,
            f"cuff{sign}",
        )
        for x in (-0.018, 0.0, 0.018):  # claws
            s.tube(
                fist,
                fist + arm @ rot_x(-34) @ vec(x, -0.062, 0.012),
                0.016,
                0.005,
                "skin",
                f"arm_{side}",
                f"claw{sign}",
            )
        joints.update({f"shoulder_{side}": sh, f"wrist_{side}": fist})
    return _end(s, {**p, "draw": 0.5 * p["draw"]}, head, c, tip=0, joints=joints)


def _stalker(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    """A hunter from space: a long smooth head without eyes, two rows of teeth, a whip of a tail."""
    strike = max(p["draw"], 0)
    for t in np.linspace(0, 1, 11).tolist():
        r = 0.082 - 0.030 * abs(2 * t - 0.8)
        s.ellipsoid(
            head + f @ vec(0, 0.030 + 0.075 * t, 0.10 - 0.33 * t),
            (r, r * 0.86, 0.044),
            "skin",
            "head",
            f,
            "crown",
        )
        s.ellipsoid(
            head + f @ vec(0, 0.066 + 0.075 * t, 0.10 - 0.33 * t),
            (r * 0.42, r * 0.56, 0.044),
            "hair",
            "head",
            f,
            "shine",
        )
    s.ellipsoid(
        head + f @ vec(0, -0.044 - 0.030 * strike, 0.110),
        (0.062, 0.032 + 0.018 * strike, 0.070),
        "belly",
        "head",
        f,
        "jaw",
    )
    s.ellipsoid(
        head + f @ vec(0, -0.022, 0.120),
        (0.056, 0.024 + 0.020 * strike, 0.066),
        "gape",
        "face",
        f,
        "gape",
    )
    for x in (-0.042, -0.015, 0.015, 0.042):
        top = head + f @ vec(x, -0.004, 0.172 - 6 * x * x)
        s.tube(top, top + f @ vec(0, -0.040, 0.004), 0.012, 0.004, "bone", "face", f"tooth{x}")
    if strike > 0.4 and not _dead(p):
        s.tube(
            head + f @ vec(0, -0.030, 0.14),
            head + f @ vec(0, -0.036, 0.16 + 0.13 * strike),
            0.024,
            0.030,
            "belly",
            "face",
            "tongue",
        )
    for i, t in enumerate(np.linspace(-0.8, 0.9, 6).tolist()):  # ribs and spines
        s.tube(
            mid + vec(0, deep * 0.8, k.long * t),
            mid + vec(0, deep * 0.9 + 0.075, k.long * t - 0.05),
            0.024,
            0.006,
            "hair",
            "body",
            f"spine{i}",
        )
        for a in np.linspace(-105, 105, 11):
            turn = np.radians(float(a))
            s.ellipsoid(
                mid + vec(wide * np.sin(turn), deep * np.cos(turn), k.long * t),
                (0.014, 0.014, 0.014),
                "hair",
                "body",
                group="ribs",
            )
    root = mid + vec(0, deep * 0.2, -k.long)
    wave = 0.09 * np.sin(p["sway"] / 6) + 0.06 * _stride(p)
    end = root
    for i, t in enumerate(np.linspace(0, 1, 16).tolist()):
        end = root + vec(
            wave * np.sin(2.6 * t), (0.24 + 0.12 * strike) * t**1.5, -0.30 * np.sin(1.7 * t)
        )
        s.ellipsoid(
            end,
            (0.034 - 0.014 * t,) * 3,
            "hair" if i % 3 == 0 else "skin",
            "tail",
            group=f"joint{i % 3 == 0}",
        )
    s.tube(end, end + vec(0, 0.120, 0.030 + 0.05 * strike), 0.034, 0.005, "bone", "tail", "blade")


# --- what floats ------------------------------------------------------------------------------------
def _brain(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    strike = max(p["draw"], 0)
    pulse = (1 + 0.03 * np.sin(p["sway"] / 4) + 0.08 * strike) * (0.75 + 0.25 * b_bulk(spec))
    c = vec(0, 0.22 + _hover(p, 0.17) + p["bob"], 0)
    f = rot_x(0.6 * p["lean"])
    for sign in (-1, 1):
        half = c + f @ vec(sign * 0.082 * pulse, 0.02, -0.02)
        s.ellipsoid(
            half, (0.118 * pulse, 0.142 * pulse, 0.192 * pulse), "skin", "body", f, f"half{sign}"
        )
        for i in range(22):  # folds, as short worms laid over each half
            y = 1 - 1.35 * (i + 0.5) / 22
            a = GOLDEN * i
            ring = (1 - y * y) ** 0.5
            way = vec(ring * np.sin(a), y, ring * np.cos(a))
            if sign * way[0] < -0.25:
                continue
            at = half + f @ (way * vec(0.116, 0.140, 0.190) * pulse)
            swirl = vec(np.cos(a * 1.7), 0.5 * np.sin(a * 2.3), np.sin(a * 1.7))
            side = f @ (swirl - way * float(swirl @ way)) * 0.034
            s.tube(
                at - side,
                at + side,
                0.023,
                0.023,
                "belly" if i % 2 else "skin",
                "body",
                f"fold{sign}{i}",
                steps=4,
            )
    s.tube(
        c + f @ vec(0, -0.10, -0.06), c + f @ vec(0, -0.225, -0.03), 0.046, 0.026, "hair", "tail", "stem"
    )
    for i in range(5):  # nerves that trail
        a = 2 * np.pi * i / 5 + 0.3
        wave = np.sin(p["sway"] / 5 + 1.7 * i + 2 * _stride(p))
        low = c + f @ vec(0.060 * np.sin(a), -0.13, 0.060 * np.cos(a) - 0.03)
        s.tube(
            low,
            low + vec(0.045 * np.sin(a) + 0.030 * wave, -0.130, 0.05 * np.cos(a) + 0.13 * strike),
            0.018,
            0.006,
            "hair",
            "tail",
            f"nerve{i}",
        )
    _stare(s, p, c + f @ vec(0, -0.030, 0.184 * pulse), f, 0.072, 0.050)
    if strike > 0.3 and not _dead(p):  # rings of thought
        for i, z in enumerate((0.27, 0.36)):
            for a in np.linspace(0, 2 * np.pi, 13)[:-1]:
                r = (0.060 + 0.045 * i) * strike
                s.ellipsoid(
                    c + vec(r * np.sin(a), 0.02 + r * np.cos(a), z),
                    (0.013,) * 3,
                    "glow",
                    "spark",
                    group=f"ring{i}",
                )
    return _end(s, p, c, c, tip=180)


def _flying_skull(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    strike, down = max(p["draw"], 0), _dead(p)
    c = vec(0, 0.20 + _hover(p, 0.17) + p["bob"], 0.02 + 0.06 * strike)
    f = rot_x(0.6 * p["lean"] + p["head"] * 0.5 - 6 * strike)
    if not down:
        for i in range(9):  # it burns behind, and the flames lick upward
            a = np.radians(-100 + 200 * i / 8)
            root = c + f @ vec(0.130 * np.sin(a), 0.06 + 0.105 * np.cos(a), -0.095)
            lick = 0.150 + 0.045 * np.sin(p["sway"] / 2.5 + 2.1 * i)
            end = root + vec(0.030 * np.sin(a), lick, -0.075 - 0.06 * abs(_stride(p)))
            s.tube(root, end, 0.046, 0.006, "flame", "fire", f"flame{i % 2}")
            s.tube(
                root + vec(0, 0, 0.022),
                root + (end - root) * 0.6 + vec(0, 0, 0.022),
                0.024,
                0.005,
                "flame_core",
                "fire",
                f"core{i % 2}",
            )
    s.ellipsoid(c + f @ vec(0, 0.035, 0), (0.160, 0.145, 0.158), "skin", "head", f, "skull")
    s.box(c + f @ vec(0, -0.075, 0.070), (0.098, 0.050, 0.080), "skin", "head", f, "skull")
    gap = f @ rot_x(8 + 30 * strike)
    s.box(c + gap @ vec(0, -0.155, 0.070), (0.086, 0.026, 0.074), "belly", "head", gap, "jaw")
    for sign in (-1, 1):
        s.ellipsoid(
            c + f @ vec(sign * 0.064, 0.012, 0.128),
            (0.046, 0.050, 0.036),
            "outline",
            "face",
            f,
            f"socket{sign}",
        )
        if p["eyes"] > 0.5:
            s.ellipsoid(
                c + f @ vec(sign * 0.060, 0.008, 0.156),
                (0.019, 0.021, 0.016),
                "glow",
                "face",
                f,
                f"socket{sign}",
            )
        s.tube(
            c + f @ vec(sign * 0.012, -0.030, 0.158),
            c + f @ vec(sign * 0.020, -0.052, 0.152),
            0.012,
            0.010,
            "outline",
            "face",
            "nose",
        )
    for x in (-0.066, -0.040, -0.013, 0.013, 0.040, 0.066):
        s.box(c + f @ vec(x, -0.128, 0.150), (0.009, 0.020, 0.012), "bone", "face", f, f"tooth{x}")
    return _end(s, p, c, c, tip=180)


def _virus(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    strike, down = max(p["draw"], 0), _dead(p)
    r = 0.150 * (0.7 + 0.3 * b_bulk(spec)) * (1 + 0.03 * np.sin(p["sway"] / 4))
    c = vec(0, 0.22 + _hover(p, 0.14) + p["bob"], 0)
    f = rot_x(0.6 * p["lean"])
    spin = f @ rot_z(26 * _stride(p) + 5 * np.sin(p["sway"] / 6))
    s.ellipsoid(c, (r, r, r), "skin", "body", f, "ball")
    for i in range(24):  # a crown of knobs
        y = 1 - 2 * (i + 0.5) / 24
        a = GOLDEN * i
        ring = (1 - y * y) ** 0.5
        way = spin @ vec(ring * np.sin(a), y, ring * np.cos(a))
        if way[2] > 0.78 and abs(way[1]) < 0.55:
            continue  # its face stays clear
        long = (0.062 + 0.045 * strike + 0.008 * np.sin(p["sway"] / 3 + i)) * (1 - 0.6 * down)
        s.tube(c + way * r * 0.92, c + way * (r + long), 0.017, 0.013, "hair", "body", f"knob{i}")
        s.ellipsoid(c + way * (r + long), (0.030,) * 3, "gold", "body", group=f"tip{i}")
    for x, y in ((-0.5, 0.60), (0.45, 0.66), (0.70, -0.30), (-0.68, -0.28)):
        z = max(1 - x * x - y * y, 0) ** 0.5
        s.ellipsoid(c + f @ (vec(x, y, z) * r), (0.028, 0.026, 0.024), "hair", "body", f, "spots")
    _stare(s, p, c + f @ vec(0, 0.018, r * 0.93), f, 0.056, 0.038)
    _mouth(s, p, c + f @ vec(0, -0.062, r * 0.92), f, 0.050)
    return _end(s, p, c, c, tip=180)


def _germ(spec: CharacterSpec, p: Pose) -> Posed:
    """A capsule that swims with its whips."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.21 + _hover(p, 0.05) + p["bob"], 0.02)
    f = rot_x(0.5 * p["lean"])
    turn = p["sway"] / 5 + 2.5 * _stride(p)
    for t in np.linspace(-1, 1, 13).tolist():
        r = 0.132 * bulk * (1 - 0.62 * t**4)
        s.ellipsoid(
            c + f @ vec(0.022 * np.sin(2.2 * t + turn), 0, 0.170 * t),
            (r, r, 0.046),
            "skin",
            "body",
            group="trunk",
        )
        s.ellipsoid(
            c + f @ vec(0.022 * np.sin(2.2 * t + turn), 0.030, 0.170 * t),
            (r * 0.62, r * 0.80, 0.046),
            "belly",
            "body",
            group="shine",
        )
    for i in range(30):  # hairs all round
        t = -0.9 + 1.7 * i / 29
        a = GOLDEN * i
        r = 0.130 * bulk * (1 - 0.62 * t**4)
        way = f @ vec(np.sin(a), np.cos(a), 0)
        low = c + f @ vec(0, 0, 0.170 * t) + way * r
        s.tube(
            low,
            low + way * 0.055 + vec(0.02 * np.sin(turn + i), 0, -0.03),
            0.013,
            0.006,
            "hair",
            "body",
            f"hair{i % 5}",
        )
    for sign in (-1, 0, 1):
        root = c + f @ vec(sign * 0.05, 0, -0.17)
        for t in np.linspace(0, 1, 13).tolist():
            s.ellipsoid(
                root
                + vec(
                    sign * 0.075 * t + 0.045 * t * np.sin(7 * t - 2 * turn + sign),
                    0.03 * t * np.cos(7 * t - 2 * turn) - 0.05 * down * t,
                    -0.24 * t,
                ),
                (0.017 - 0.008 * t,) * 3,
                "hair",
                "tail",
                group=f"whip{sign}",
            )
    face = c + f @ vec(0.022 * np.sin(2.2 + turn), 0.018, 0.196 + 0.02 * strike)
    _stare(s, p, face, f, 0.052, 0.038)
    _mouth(s, p, face + f @ vec(0, -0.068, -0.012), f, 0.044)
    return _end(s, p, face, c, tip=180)


def _wisp(spec: CharacterSpec, p: Pose) -> Posed:
    """A flame with eyes and nothing under it."""
    s = Scene()
    strike, live = max(p["draw"], 0), 1 - 0.7 * _dead(p)
    c = vec(0, 0.17 + _hover(p, 0.15) + p["bob"], 0)
    sway = 0.035 * np.sin(p["sway"] / 4)
    size = (1 + 0.16 * strike) * (0.75 + 0.25 * b_bulk(spec))
    for mat, k, z in (("skin", 1.0, 0.0), ("hair", 0.74, 0.082), ("belly", 0.48, 0.122)):
        for t in np.linspace(0, 1, 13).tolist():  # a drop drawn up into a point
            r = 0.150 * size * k * float(np.sin(np.pi * (0.30 + 0.68 * t))) ** 0.9
            s.ellipsoid(
                c
                + vec(
                    sway * 2.6 * t * t,
                    (0.31 * t * live - 0.02) * (0.55 + 0.45 * k),
                    z * (1 - 0.6 * t) - 0.05 * abs(_stride(p)) * t,
                ),
                (r, 0.040, r * 0.9),
                mat,
                "body",
                group=mat,
            )
    for i in range(5):
        a = 2 * np.pi * i / 5 + p["sway"] / 8
        lick = 0.020 * np.sin(p["sway"] / 3 + 2 * i)
        root = c + vec(0.105 * size * np.sin(a), 0.045, 0.105 * size * np.cos(a) - 0.02)
        s.tube(
            root,
            root + vec(0.055 * np.sin(a), 0.125 * live + lick, 0.030 * np.cos(a)),
            0.046,
            0.007,
            "skin",
            "body",
            f"lick{i}",
        )
        far = c + vec(
            0.21 * np.sin(a + 1), 0.12 + 0.13 * ((i * 0.37 + p["sway"] / 60) % 1), 0.13 * np.cos(a)
        )
        s.ellipsoid(far, (0.014,) * 3, "hair", "spark", group=f"spark{i}")
    f = rot_x(0)
    for sign in (-1, 1):
        if p["eyes"] > 0.5:
            s.ellipsoid(
                c + vec(sign * 0.050, 0.040, 0.186 * size),
                (0.022, 0.036, 0.020),
                "eye",
                "face",
                f,
                f"eye{sign}",
            )
    s.ellipsoid(
        c + vec(0, -0.022, 0.182 * size),
        (0.026, 0.012 + 0.024 * strike, 0.016),
        "eye",
        "face",
        f,
        "mouth",
    )
    return _end(s, p, c, c, tip=0)


def _storm_cloud(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    strike, live, bulk = max(p["draw"], 0), 1 - _dead(p), 0.75 + 0.25 * b_bulk(spec)
    c = vec(0, 0.24 + _hover(p, 0.17) + p["bob"], 0)
    puff = 1 + 0.04 * np.sin(p["sway"] / 5) + 0.08 * strike
    for i, (x, y, z, r) in enumerate(
        (
            (0, 0, 0, 0.140),
            (-0.13, -0.02, 0.01, 0.108),
            (0.13, -0.02, 0.0, 0.112),
            (-0.065, 0.085, -0.03, 0.108),
            (0.070, 0.095, -0.02, 0.114),
            (0.215, -0.045, -0.02, 0.070),
            (-0.215, -0.045, -0.02, 0.068),
            (0.0, 0.02, -0.11, 0.115),
            (0.09, -0.02, -0.10, 0.090),
            (-0.09, -0.02, -0.10, 0.090),
        )
    ):
        at = c + vec(x * bulk + 0.03 * _stride(p) * (1 if i % 2 else -1) * 0.5, y, z) * vec(
            puff, 1, puff
        )
        s.ellipsoid(at, (r * bulk, r * 0.86, r * bulk), "skin", "body", group=f"puff{i}")
        s.ellipsoid(
            at - vec(0, r * 0.42, -0.004),
            (r * bulk * 0.93, r * 0.52, r * bulk * 0.93),
            "hair",
            "body",
            group="shade",
        )
    f = rot_x(0.5 * p["lean"])
    _stare(s, p, c + f @ vec(0, 0.010, 0.142 * bulk * puff), f, 0.062, 0.040)
    _mouth(s, p, c + f @ vec(0, -0.064, 0.128 * bulk * puff), f, 0.048)
    if live > 0.4:
        for sign, x in ((-1, -0.115), (1, 0.105)):  # lightning, and rain beside it
            low = c + vec(x, -0.105, 0.03)
            long = 0.055 + 0.055 * strike + 0.012 * np.sin(p["sway"] / 2 + sign)
            one = low + vec(-0.030, -long, 0.01)
            two = one + vec(0.042, 0.010, 0)
            s.tube(low, one, 0.022, 0.018, "glow", "spark", f"bolt{sign}")
            s.tube(one, two, 0.018, 0.018, "glow", "spark", f"bolt{sign}")
            s.tube(
                two, two + vec(-0.036, -long * 1.15, 0.01), 0.020, 0.004, "glow", "spark", f"bolt{sign}"
            )
        for i, x in enumerate((-0.18, -0.03, 0.03, 0.18)):
            fall = (p["sway"] / 26 + 0.31 * i) % 1
            drop = c + vec(x, -0.115 - 0.12 * fall, -0.02)
            s.tube(drop, drop + vec(0, -0.036, 0), 0.011, 0.007, "water", "spark", f"drop{i}")
    return _end(s, p, c, c, tip=0)


def _giant_hand(spec: CharacterSpec, p: Pose) -> Posed:
    """A loose glove that floats, points and closes to hit."""
    s = Scene()
    strike, down, bulk = float(np.clip(p["draw"], 0, 1)), _dead(p), 0.8 + 0.2 * b_bulk(spec)
    c = vec(0, 0.23 + _hover(p, 0.10) + p["bob"], -0.02)
    f = rot_x(0.6 * p["lean"] + 24 * strike + 60 * down) @ rot_z(5 * np.sin(p["sway"] / 6))
    for x in (-0.07, 0.0, 0.07):
        s.ellipsoid(c + f @ vec(x * bulk, 0, 0), (0.076 * bulk, 0.125, 0.062), "skin", "body", f, "palm")
    s.ellipsoid(c + f @ vec(0, -0.118, 0), (0.112 * bulk, 0.040, 0.076), "cloth", "body", f, "cuff")
    s.ellipsoid(c + f @ vec(0, -0.150, 0), (0.124 * bulk, 0.026, 0.086), "gold", "body", f, "rim")
    curl = 14 + 70 * strike + 12 * abs(_stride(p)) + 40 * down
    for i, (x, long) in enumerate(((-0.108, 0.130), (-0.038, 0.155), (0.036, 0.148), (0.106, 0.115))):
        wave = 7 * np.sin(p["sway"] / 5 + 0.9 * i)
        a = f @ rot_z(-60 * x) @ rot_x(curl * 0.8 + wave)
        root = c + f @ vec(x * bulk, 0.095, 0.0)
        bend = root + a @ vec(0, long * 0.55, 0)
        end = bend + a @ rot_x(curl) @ vec(0, long * 0.50, 0)
        s.tube(root, bend, 0.042, 0.039, "skin", f"finger{i}", f"finger{i}")
        s.tube(bend, end, 0.039, 0.033, "skin", f"finger{i}", f"finger{i}")
        s.ellipsoid(
            bend + a @ vec(0, 0, -0.020),
            (0.026, 0.020, 0.026),
            "belly",
            f"finger{i}",
            group=f"finger{i}",
        )
    root = c + f @ vec(0.125 * bulk, -0.030, 0.030)  # the thumb
    bend = root + f @ rot_z(-52 + 40 * strike) @ vec(0, 0.095, 0.030 + 0.05 * strike)
    s.tube(root, bend, 0.048, 0.040, "skin", "thumb", "thumb")
    s.tube(
        bend,
        bend + f @ rot_z(-14 + 50 * strike) @ vec(0, 0.075, 0.026 + 0.05 * strike),
        0.040,
        0.032,
        "skin",
        "thumb",
        "thumb",
    )
    back = c + f @ vec(0, 0.010, -0.052)  # a seal on its back
    s.ellipsoid(back, (0.050, 0.050, 0.022), "gold", "body", f, "seal")
    s.ellipsoid(back + f @ vec(0, 0, -0.014), (0.026, 0.030, 0.016), "glow", "body", f, "gem")
    return _end(s, p, c, c, tip=0)


def _shade(spec: CharacterSpec, p: Pose) -> Posed:
    """A shadow that stands up from its own pool, with long arms and eyes of light."""
    s = Scene()
    strike, down, bulk = max(p["draw"], 0), _dead(p), b_bulk(spec)
    tall = (0.52 + 0.05 * strike) * (1 - 0.80 * down) + p["bob"]
    sway = 0.045 * np.sin(p["sway"] / 7) + 0.05 * _stride(p)
    for i in range(9):  # the pool, with a ragged edge
        a = 2 * np.pi * i / 9 + 0.1 * np.sin(p["sway"] / 6)
        far = 0.150 + 0.035 * (i % 2) + 0.05 * down
        s.ellipsoid(
            vec(far * np.sin(a), 0.014, far * np.cos(a)),
            (0.080, 0.014, 0.070),
            "skin",
            "pool",
            group="pool",
        )
    s.ellipsoid(vec(0, 0.016, 0), (0.185, 0.018, 0.175), "skin", "pool", group="pool")
    head = vec(0, 0, 0)
    for t in np.linspace(0, 1, 16).tolist():
        r = (
            0.150
            - 0.105 * np.sin(np.pi / 2 * min(1.7 * t, 1))
            + 0.062 * float(np.exp(-(((t - 0.66) / 0.17) ** 2)))
        ) * bulk
        head = vec(sway * t * t * 1.6, 0.03 + tall * 0.86 * t, 0.10 * strike * t * t)
        s.ellipsoid(head, (r, 0.040, r * 0.72), "skin", "body", group="trunk")
    f = rot_x(p["head"] * 0.6 + 6 * strike)
    head = head + vec(0, 0.030, 0.012)
    s.ellipsoid(head, (0.094, 0.090, 0.086), "skin", "head", f, "skull")
    for i, x in enumerate((-0.062, -0.022, 0.022, 0.062)):  # it smokes above
        lick = 0.02 * np.sin(p["sway"] / 3 + 2 * i)
        s.tube(
            head + f @ vec(x, 0.062, -0.01),
            head + f @ vec(x * 1.7 + lick, 0.155 - abs(x), -0.045),
            0.034,
            0.006,
            "hair",
            "head",
            f"smoke{i}",
        )
    for sign in (-1, 1):
        if p["eyes"] > 0.5:
            s.ellipsoid(
                head + f @ vec(sign * 0.044, 0.008, 0.088),
                (0.034, 0.024, 0.018),
                "glow",
                "face",
                f @ rot_z(sign * 22),
                f"eye{sign}",
            )
        sh = head + vec(sign * 0.105 * bulk, -0.135 * (1 - down), 0)
        reach = vec(sign * (0.110 - 0.05 * strike), -0.125 + 0.17 * strike, 0.050 + 0.12 * strike) * (
            1 - 0.5 * down
        )
        elbow = sh + reach
        hand = elbow + vec(-sign * 0.015, -0.110 + 0.12 * strike, 0.055 + 0.12 * strike) * (
            1 - 0.5 * down
        )
        layer = f"arm_{'l' if sign > 0 else 'r'}"
        s.tube(sh, elbow, 0.034, 0.024, "skin", layer, f"arm{sign}")
        s.tube(elbow, hand, 0.024, 0.024, "skin", layer, f"arm{sign}")
        for i, x in enumerate((-0.028, 0.0, 0.028)):
            s.tube(
                hand,
                hand + vec(x * 1.4, -0.075 + 0.05 * strike, 0.030 + 0.05 * strike),
                0.016,
                0.004,
                "hair",
                layer,
                f"claw{sign}{i}",
            )
    if strike > 0.3:
        s.ellipsoid(
            head + f @ vec(0, -0.040, 0.074),
            (0.040 * strike, 0.016 * strike, 0.014),
            "glow",
            "face",
            f,
            "grin",
        )
    return _end(s, {**p, "fall": 0}, head, vec(0, 0.25, 0), tip=0, lift=0)


# --- what grows out of the floor --------------------------------------------------------------------
def _tentacle(spec: CharacterSpec, p: Pose) -> Posed:
    """One arm of something larger, which rises, waves and slaps down."""
    s = Scene()
    strike, down, bulk = float(np.clip(p["draw"], 0, 1)), _dead(p), 0.7 + 0.3 * b_bulk(spec)
    for i in range(9):  # the broken floor round it
        a = 2 * np.pi * i / 9
        s.ellipsoid(
            vec(0.175 * np.sin(a), 0.026, 0.165 * np.cos(a)),
            (0.052, 0.034, 0.048),
            "wood" if i % 2 else "boots",
            "rubble",
            rot_y(40 * i),
            f"stone{i}",
        )
    s.ellipsoid(vec(0, 0.012, 0), (0.155, 0.016, 0.145), "outline", "rubble", group="hole")
    at, lean, side = vec(0, 0, 0), 0.0, 0.0
    wave = p["sway"] / 8 + 1.6 * _stride(p)
    count = 26
    for i in range(count):
        t = i / (count - 1)
        r = (0.112 * (1 - t) ** 0.75 + 0.020) * bulk
        s.ellipsoid(at, (r, r * 0.9, r), "skin", "body", group="arm")
        way = rot_z(side) @ rot_x(lean)
        if i % 2 and i > 1:  # suckers on the inner side
            for sign in (-1, 1):
                s.ellipsoid(
                    at + way @ vec(sign * r * 0.42, 0, r * 0.84),
                    (r * 0.30, r * 0.30, r * 0.26),
                    "belly",
                    "body",
                    way,
                    f"sucker{sign}{i}",
                )
        elif i % 4 == 0:
            s.ellipsoid(
                at + way @ vec(0, 0, -r * 0.82),
                (r * 0.42, r * 0.38, r * 0.3),
                "hair",
                "body",
                way,
                f"spot{i}",
            )
        lean += (3.2 + 11 * strike * t + 13 * max(t - 0.72, 0) / 0.28 * (1 - strike) + 7 * down) * (
            1 if t > 0.15 else 0
        )
        side = 24 * np.sin(wave + 3.0 * t) * t * (1 - 0.7 * strike)
        at = at + rot_z(side) @ rot_x(lean) @ vec(0, 0.030, 0)
        at[1] = max(at[1], 0.03)
    return _end(s, {**p, "fall": 0}, at, vec(0, 0.2, 0), tip=0, lift=0)


def _cocoon(spec: CharacterSpec, p: Pose) -> Posed:
    """Something moves inside; when it strikes a crack opens and shines."""
    s = Scene()
    strike, down, bulk = max(p["draw"], 0), _dead(p), 0.8 + 0.2 * b_bulk(spec)
    beat = 1 + 0.035 * np.sin(p["sway"] / 3) + 0.06 * strike
    f = rot_z(6 * np.sin(p["sway"] / 4) + 9 * _stride(p)) @ rot_x(0.5 * p["lean"])
    top = vec(0, 0, 0)
    for i, t in enumerate(np.linspace(0, 1, 15).tolist()):
        r = 0.175 * float(np.sin(np.pi * (0.16 + 0.76 * t))) ** 0.85 * bulk * beat
        top = f @ vec(0.012 * np.sin(5 * t), 0.045 + 0.46 * t * (1 - 0.45 * down), 0)
        s.ellipsoid(
            top, (r, 0.034, r * 0.92), "hair" if i % 3 == 2 else "skin", "body", f, f"ring{i % 3 == 2}"
        )
    for i in range(5):  # threads wound across it
        a = 1.25 * i
        path = [
            f
            @ vec(
                0.176 * bulk * beat * np.sin(a + 2.2 * t) * np.sin(np.pi * (0.2 + 0.7 * t)),
                0.07 + 0.40 * t * (1 - 0.45 * down),
                0.165 * bulk * beat * np.cos(a + 2.2 * t) * np.sin(np.pi * (0.2 + 0.7 * t)),
            )
            for t in np.linspace(0, 1, 9).tolist()
        ]
        for one, two in pairwise(path):
            s.tube(one, two, 0.015, 0.015, "belly", "body", f"thread{i}", steps=3)
    for i in range(7):  # and glued to the floor
        a = 2 * np.pi * i / 7
        s.tube(
            f @ vec(0.10 * np.sin(a), 0.075, 0.10 * np.cos(a)),
            vec(0.225 * np.sin(a), 0.010, 0.215 * np.cos(a)),
            0.028,
            0.010,
            "belly",
            "body",
            f"root{i}",
        )
    glow = 0.5 + 0.5 * np.sin(p["sway"] / 3)
    r = 0.165 * bulk * beat
    for i, y in enumerate((0.150, 0.215, 0.280, 0.340)):
        s.ellipsoid(
            f @ vec(0.022 * (-1) ** i, y * (1 - 0.4 * down), r * 0.96),
            (0.020 + 0.008 * glow + 0.030 * strike, 0.042, 0.020),
            "glow" if not down else "gape",
            "face",
            f @ rot_z(16 * (-1) ** i),
            "crack",
        )
    s.ellipsoid(top + f @ vec(0, 0.030, 0), (0.030, 0.050, 0.030), "hair", "body", f, "tip")
    return _end(s, p, top, vec(0, 0.25, 0), tip=-84)


# --- things with legs -------------------------------------------------------------------------------
def _on_legs(kind: str) -> Builder:
    """A round body with a face, two short legs in boots and, for most, two arms."""

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        bulk, strike, down = 0.75 + 0.25 * b_bulk(spec), max(p["draw"], 0), _dead(p)
        step = _stride(p)
        f = rot_z(6 * step) @ rot_x(p["lean"] * 0.8 + 14 * strike)
        c = vec(0, 0.290 + p["bob"] + 0.02 * abs(step), 0)
        front, high = 0.150 * bulk, 0.02  # where its face is
        if kind == "carrot":
            for i, t in enumerate(np.linspace(0, 1, 14).tolist()):  # wide shoulders, a point below
                r = (0.040 + 0.108 * float(np.sin(np.pi / 2 * min(1.35 * t, 1)))) * bulk
                s.ellipsoid(
                    c + f @ vec(0, -0.170 + 0.330 * t, 0),
                    (r, 0.032, r),
                    "hair" if i in (4, 8, 11) else "skin",
                    "body",
                    f,
                    f"ring{i in (4, 8, 11)}",
                )
            for i in range(6):
                a = 2 * np.pi * i / 6 + 0.2
                root = c + f @ vec(0.02 * np.sin(a), 0.165, 0.02 * np.cos(a))
                wave = 0.02 * np.sin(p["sway"] / 5 + i)
                end = root + f @ vec(0.095 * np.sin(a) + wave, 0.145 + 0.03 * (i % 2), 0.085 * np.cos(a))
                s.tube(root, end, 0.020, 0.034, "leaf", "leaves", f"leaf{i}")
            front, high = 0.140 * bulk, 0.065
        elif kind == "potato":
            s.ellipsoid(c, (0.160 * bulk, 0.172, 0.150 * bulk), "skin", "body", f, "ball")
            s.ellipsoid(
                c + f @ vec(0.022, 0.075, 0),
                (0.128 * bulk, 0.115, 0.122 * bulk),
                "skin",
                "body",
                f,
                "ball",
            )
            for x, y, z in (
                (-0.095, 0.105, 0.080),
                (0.115, -0.075, 0.075),
                (0.02, 0.120, -0.110),
                (-0.10, -0.03, -0.105),
                (0.115, 0.05, -0.080),
                (-0.09, -0.105, 0.075),
            ):
                s.ellipsoid(
                    c + f @ vec(x * bulk, y, z * bulk), (0.024, 0.017, 0.024), "hair", "body", f, "spots"
                )
            for sign in (-1, 1):  # sprouts
                low = c + f @ vec(0.02 + sign * 0.02, 0.180, -0.01)
                s.tube(
                    low,
                    low + f @ vec(sign * 0.032, 0.062, 0),
                    0.015,
                    0.020,
                    "leaf",
                    "leaves",
                    f"leaf{sign}",
                )
        elif kind == "tomato":
            s.ellipsoid(c, (0.185 * bulk, 0.158, 0.180 * bulk), "skin", "body", f, "ball")
            for i in range(6):
                a = 2 * np.pi * i / 6
                root = c + f @ vec(0, 0.150, 0)
                bend = root + f @ vec(0.080 * np.sin(a), 0.012, 0.080 * np.cos(a))
                s.tube(root, bend, 0.026, 0.024, "leaf", "leaves", f"leaf{i}")
                s.tube(
                    bend,
                    bend + f @ vec(0.045 * np.sin(a), -0.030, 0.045 * np.cos(a)),
                    0.022,
                    0.005,
                    "leaf",
                    "leaves",
                    f"leaf{i}",
                )
            s.tube(
                c + f @ vec(0, 0.15, 0),
                c + f @ vec(0.015, 0.220, -0.01),
                0.020,
                0.016,
                "leaf",
                "leaves",
                "stalk",
            )
            front, high = 0.176 * bulk, 0.015
        elif kind == "egg":
            for t in np.linspace(-1, 1, 13).tolist():
                r = 0.152 * (1 - 0.95 * t * t) ** 0.5 * (1 - 0.16 * t) * bulk
                s.ellipsoid(c + f @ vec(0, 0.185 * t, 0), (r, 0.038, r), "skin", "body", f, "shell")
            for a in np.linspace(0, 2 * np.pi, 13)[:-1]:  # a crack that runs round it
                up = 0.078 + (0.024 if round(a / (np.pi / 6)) % 2 else -0.010)
                r = 0.139 * bulk
                s.ellipsoid(
                    c + f @ vec(r * np.sin(a), up, r * np.cos(a)),
                    (0.022, 0.016, 0.022),
                    "hair",
                    "body",
                    group="crack",
                )
            for x, y, z in (
                (-0.095, 0.115, 0.05),
                (0.125, -0.02, 0.07),
                (0.05, 0.05, -0.13),
                (-0.12, -0.05, -0.07),
            ):
                s.ellipsoid(
                    c + f @ vec(x * bulk, y, z * bulk),
                    (0.026, 0.026, 0.026),
                    "belly",
                    "body",
                    f,
                    "spots",
                )
            high = -0.012
        elif kind == "bomb":
            s.ellipsoid(c, (0.172 * bulk, 0.170, 0.172 * bulk), "skin", "body", f, "ball")
            s.ellipsoid(
                c + f @ vec(-0.075, 0.095, 0.075), (0.040, 0.032, 0.036), "belly", "body", f, "shine"
            )
            s.tube(
                c + f @ vec(0, 0.145, 0), c + f @ vec(0, 0.195, 0), 0.056, 0.056, "hair", "body", "neck"
            )
            one, two = c + f @ vec(0.03, 0.250, 0), c + f @ vec(0.085, 0.275, 0.01)
            s.tube(c + f @ vec(0, 0.19, 0), one, 0.016, 0.015, "wood", "fuse", "fuse")
            s.tube(one, two, 0.015, 0.014, "wood", "fuse", "fuse")
            if not down:
                beat = 0.030 + 0.010 * np.sin(p["sway"] / 1.7) + 0.030 * strike
                s.ellipsoid(two, (beat,) * 3, "flame", "fire", group="spark")
                s.ellipsoid(
                    two + vec(0, 0, 0.014), (beat * 0.6,) * 3, "flame_core", "fire", group="spark1"
                )
                for i in range(4):
                    a = 2 * np.pi * i / 4 + p["sway"] / 3
                    s.tube(
                        two,
                        two + vec(1.9 * beat * np.cos(a), 1.9 * beat * np.sin(a), 0),
                        0.012,
                        0.004,
                        "flame_core",
                        "fire",
                        f"ray{i}",
                    )
            front = 0.170 * bulk
        else:  # a boulder of flat faces, with moss
            for i, (x, y, z, w, h, d, turn) in enumerate(
                (
                    (0, 0, 0, 0.140, 0.125, 0.125, 0),
                    (0.05, 0.05, -0.01, 0.110, 0.105, 0.110, 26),
                    (-0.06, -0.02, -0.01, 0.105, 0.110, 0.108, -24),
                    (0.0, 0.03, -0.05, 0.110, 0.110, 0.090, 45),
                )
            ):
                s.box(
                    c + f @ vec(x * bulk, y, z),
                    (w * bulk, h, d),
                    "skin" if i != 1 else "belly",
                    "body",
                    f @ rot_y(turn) @ rot_z(turn * 0.4),
                    f"rock{i}",
                )
            for x, y, z, r in (
                (-0.05, 0.135, 0.02, 0.066),
                (0.06, 0.160, -0.03, 0.058),
                (0.13, 0.08, 0.06, 0.036),
            ):
                s.ellipsoid(c + f @ vec(x, y, z), (r, 0.024, r * 0.9), "hair", "body", f, "moss")
            front, high = 0.138, 0.020
        face = c + f @ vec(0, high, front)
        _stare(s, p, face, f, 0.052, 0.036, cross=kind != "egg")
        _mouth(s, p, face + f @ vec(0, -0.064, -0.010), f, 0.044)
        for side, sign in (("r", -1), ("l", 1)):
            swing = np.radians(p[f"leg_{side}"]) * (1 - down)
            hip = c + f @ vec(sign * 0.064, -0.125, 0)
            fold = max(p[f"knee_{side}"], 0) / 60
            foot = vec(hip[0] + sign * 0.012, 0.034 + 0.07 * fold, hip[2] + 0.13 * np.sin(swing))
            s.tube(hip, foot, 0.028, 0.024, "pants", f"leg_{side}", f"leg{sign}")
            s.ellipsoid(
                foot + vec(0, -0.004, 0.024),
                (0.052, 0.034, 0.072),
                "boots",
                f"leg_{side}",
                group=f"boot{sign}",
            )
            if kind == "egg":
                continue
            sh = c + f @ vec(sign * (0.150 if kind != "tomato" else 0.176) * bulk, 0.010, 0)
            raise_ = np.radians(18 + 0.7 * abs(p[f"arm_{side}"]) + 70 * strike)
            hand = sh + f @ vec(sign * 0.055, -0.095 * np.cos(raise_), 0.100 * np.sin(raise_))
            s.tube(
                sh,
                hand,
                0.024,
                0.022,
                "pants" if kind != "rock" else "belly",
                f"arm_{side}",
                f"arm{sign}",
            )
            s.ellipsoid(
                hand,
                (0.040, 0.038, 0.040) if kind != "rock" else (0.056, 0.052, 0.056),
                "gloves" if kind != "rock" else "skin",
                f"arm_{side}",
                group=f"hand{sign}",
            )
        return _end(s, p, face, c, tip=-84)

    return build


def _owlbear(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    """The face of an owl on the body of a bear."""
    for sign in (-1, 1):
        at = head + f @ vec(sign * 0.062, 0.006, 0.108)
        s.ellipsoid(at, (0.074, 0.080, 0.048), "belly", "head", f, f"disc{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(
                at + f @ vec(0, 0.004, 0.036), (0.040, 0.044, 0.024), "gold", "face", f, f"disc{sign}"
            )
            s.ellipsoid(
                at + f @ vec(0, 0.004, 0.056), (0.018, 0.026, 0.014), "eye", "face", f, f"disc{sign}"
            )
        low = head + f @ vec(sign * 0.090, 0.100, -0.01)
        s.tube(
            low, low + f @ vec(sign * 0.062, 0.115, -0.01), 0.044, 0.008, "hair", "head", f"tuft{sign}"
        )
    beak = head + f @ vec(0, -0.026, 0.135)
    s.tube(beak, beak + f @ vec(0, -0.062, 0.060), 0.036, 0.008, "boots", "face", "beak")
    for i, t in enumerate(np.linspace(-0.55, 1.0, 5).tolist()):  # feathers over its shoulders
        for a in np.linspace(-100, 100, 7 + i % 2):
            turn = np.radians(float(a))
            low = mid + vec(wide * 0.98 * np.sin(turn), deep * (1.02 * np.cos(turn) + 0.04), k.long * t)
            s.tube(
                low,
                low + vec(0.02 * np.sin(turn), -0.010, -0.055),
                0.036,
                0.012,
                "belly" if i == 4 else "hair",
                "body",
                f"feather{i % 2}",
            )
    s.ellipsoid(mid + vec(0, 0.03, -k.long * 1.02), (0.05, 0.05, 0.045), "skin", "tail")


def _winged_pig(
    s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: creatures.Grazer, wide: float, deep: float
) -> None:
    creatures._pig(s, p, mid, head, f, k, wide, deep)
    for sign in (-1, 1):
        _feathered(s, p, mid + vec(sign * wide * 0.6, deep * 0.8, k.long * 0.2), sign, 0.26)


def _long_dragon(spec: CharacterSpec, p: Pose) -> Posed:
    """The dragon of the East: a long body that swims in the air, with a mane, antlers and whiskers."""
    s = Scene()
    bulk, strike, down = 0.7 + 0.3 * b_bulk(spec), max(p["draw"], 0), _dead(p)
    turn = p["sway"] / 6 + 2.2 * _stride(p)
    path = []
    for t in np.linspace(0, 1, 40).tolist():
        r = (0.022 + 0.056 * min(2.4 * t, 1)) * bulk
        at = vec(
            0.120 * np.sin(7.5 * t + turn) * (1 - 0.7 * t),
            (0.26 + 0.085 * np.sin(6.2 * t + 0.6 * turn) + 0.15 * t * t) * (1 - 0.8 * down) + 0.03,
            -0.50 + 0.72 * t,
        )
        path.append((at, r))
    for i, (at, r) in enumerate(path):
        s.ellipsoid(at, (r, r, r), "skin", "body", group="trunk")
        s.ellipsoid(
            at - vec(0, r * 0.38, 0),
            (r * 0.82, r * 0.76, r * 0.9),
            "belly",
            "body",
            group=f"scale{i // 2 % 2}",
        )
        if i % 2 == 0:
            s.tube(
                at + vec(0, r * 0.7, 0),
                at + vec(0, r + 0.038, -0.030),
                0.024,
                0.006,
                "hair",
                "mane",
                f"crest{i}",
            )
    for i, at_ in enumerate((12, 27)):  # short legs with claws
        at, r = path[at_]
        for sign in (-1, 1):
            step = 0.03 * _stride(p) * (1 if (i + (sign > 0)) % 2 else -1)
            foot = at + vec(sign * (r + 0.050), -0.105, 0.035 + step + 0.08 * strike * i)
            s.tube(at + vec(sign * r * 0.6, 0, 0), foot, 0.034, 0.024, "skin", f"leg{sign}{i}")
            for x in (-0.016, 0.0, 0.016):
                s.tube(
                    foot,
                    foot + vec(x, -0.022, 0.034),
                    0.013,
                    0.004,
                    "gold",
                    f"leg{sign}{i}",
                    f"claw{sign}{i}",
                )
    for x in (-0.055, 0.0, 0.055):  # a tuft at the end
        s.tube(
            path[0][0],
            path[0][0] + vec(x, 0.045 - abs(x) * 0.4, -0.095),
            0.030,
            0.006,
            "hair",
            "tail",
            f"tuft{x}",
        )
    head = path[-1][0] + vec(0, 0.055, 0.080 + 0.05 * strike)
    f = rot_x(6 + p["head"] * 0.6 - 8 * strike)
    s.tube(path[-1][0], head, 0.078 * bulk, 0.074, "skin", "body", "trunk")
    for i in range(8):  # the mane
        a = np.radians(-125 + 250 * i / 7)
        low = head + f @ vec(0.076 * np.sin(a), 0.066 * np.cos(a), -0.035)
        s.tube(
            low,
            low + f @ vec(0.085 * np.sin(a), 0.070 * np.cos(a), -0.080),
            0.036,
            0.007,
            "hair",
            "mane",
            f"lock{i % 3}",
        )
    s.ellipsoid(head, (0.094, 0.082, 0.098), "skin", "head", f, "skull")
    s.tube(
        head + f @ vec(0, -0.008, 0.06),
        head + f @ vec(0, -0.010, 0.180),
        0.064,
        0.052,
        "skin",
        "head",
        "snout",
    )
    s.tube(
        head + f @ vec(0, -0.052, 0.05),
        head + f @ rot_x(30 * strike) @ vec(0, -0.058, 0.155),
        0.050,
        0.036,
        "belly",
        "head",
        "jaw",
    )
    s.tube(
        head + f @ vec(0, -0.075, 0.10),
        head + f @ vec(0, -0.155, 0.085),
        0.030,
        0.006,
        "hair",
        "head",
        "beard",
    )
    for sign in (-1, 1):
        s.ellipsoid(
            head + f @ vec(sign * 0.030, 0.024, 0.220),
            (0.020, 0.018, 0.018),
            "gold",
            "face",
            f,
            f"nose{sign}",
        )
        low = head + f @ vec(sign * 0.044, 0.066, -0.02)
        bend = low + f @ vec(sign * 0.030, 0.095, -0.045)
        s.tube(low, bend, 0.020, 0.015, "gold", "horns", f"horn{sign}")
        s.tube(
            bend,
            bend + f @ vec(sign * 0.045, 0.045, -0.035),
            0.014,
            0.005,
            "gold",
            "horns",
            f"horn{sign}",
        )
        s.tube(
            bend,
            bend + f @ vec(-sign * 0.006, 0.065, 0.010),
            0.013,
            0.005,
            "gold",
            "horns",
            f"horn{sign}",
        )
        for t in np.linspace(0, 1, 11).tolist():  # whiskers that trail
            s.ellipsoid(
                head
                + f
                @ vec(
                    sign * (0.050 + 0.150 * t), -0.012 + 0.045 * np.sin(5 * t + turn), 0.190 - 0.10 * t
                ),
                (0.012 - 0.004 * t,) * 3,
                "gold",
                "head",
                group=f"whisker{sign}",
            )
    _creature_eyes(s, head, f, (0.096, 0.084, 0.100), p, 0.024, 0.030, 40, 24)
    if strike > 0.6 and not down:
        for t in np.linspace(0, 1, 7).tolist():
            at = head + f @ vec(0, -0.04 - 0.05 * t, 0.22 + 0.15 * t)
            s.ellipsoid(at, (0.028 + 0.038 * t,) * 3, "flame", "flash", group="flash")
            s.ellipsoid(
                at + vec(0, 0.01, 0.02), (0.014 + 0.024 * t,) * 3, "flame_core", "flash", group="core"
            )
    return _end(s, {**p, "draw": 0}, head, vec(0, 0.25, 0), tip=180)


def _squid(spec: CharacterSpec, p: Pose) -> Posed:
    """A pointed mantle with two fins, big eyes, eight arms and two long ones that strike."""
    s = Scene()
    bulk, strike, down = 0.75 + 0.25 * b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.27 + _hover(p, 0.07) + p["bob"], 0)
    f = rot_x(-10 + 0.5 * p["lean"] - 14 * strike)
    pulse = 1 + 0.05 * np.sin(p["sway"] / 4) + 0.06 * _stride(p)
    for t in np.linspace(0, 1, 13).tolist():
        r = (0.120 * (1 - t**1.8) + 0.012) * bulk * pulse
        s.ellipsoid(
            c + f @ vec(0, 0.03 + 0.310 * t, -0.03 * t),
            (r, 0.036, r * 0.94),
            "skin",
            "body",
            f,
            "mantle",
        )
    for x, y, z in (
        (0.05, 0.14, 0.095),
        (-0.06, 0.20, 0.070),
        (0.02, 0.26, 0.055),
        (0.05, 0.16, -0.09),
        (-0.04, 0.22, -0.075),
    ):
        s.ellipsoid(
            c + f @ vec(x * bulk, y, z * bulk), (0.020, 0.024, 0.018), "hair", "body", f, "spots"
        )
    s.ellipsoid(
        c + f @ vec(0, -0.020, 0), (0.104 * bulk, 0.070, 0.098 * bulk), "skin", "head", f, "face"
    )
    s.ellipsoid(
        c + f @ vec(0, 0.040, 0),
        (0.126 * bulk * pulse, 0.024, 0.120 * bulk * pulse),
        "hair",
        "body",
        f,
        "rim",
    )
    for sign in (-1, 1):
        fin = f @ rot_z(sign * (-26 + 14 * np.sin(p["sway"] / 4 + 2 * _stride(p))))
        s.ellipsoid(
            c + f @ vec(sign * 0.050, 0.265, -0.03) + fin @ vec(sign * 0.062, 0, 0),
            (0.084, 0.056, 0.016),
            "hair",
            f"fin{sign}",
            fin,
            f"fin{sign}",
        )
        eye = c + f @ vec(sign * 0.076 * bulk, -0.014, 0.066)
        s.ellipsoid(eye, (0.044, 0.046, 0.036), "eye_white", "face", f, f"eye{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(
                eye + f @ vec(sign * 0.004, 0, 0.026),
                (0.024, 0.030, 0.016),
                "eye",
                "face",
                f,
                f"eye{sign}",
            )
        for t in np.linspace(0, 1, 14).tolist():  # the two that strike
            at = c + f @ vec(
                sign * (0.040 + 0.05 * np.sin(3 * t)),
                -0.06 - 0.20 * t * (1 - strike),
                0.06 + (0.05 + 0.32 * strike) * t,
            )
            s.ellipsoid(
                at,
                (0.017 if t < 0.85 else 0.034,) * 3,
                "belly" if t >= 0.85 else "skin",
                f"whip{sign}",
                group=f"whip{sign}{t >= 0.85}",
            )
    for i in range(8):
        a = 2 * np.pi * (i + 0.5) / 8
        for t in np.linspace(0, 1, 10).tolist():
            wave = np.sin(p["sway"] / 5 + 1.9 * i + 3 * t + 2 * _stride(p))
            out = 0.060 + 0.065 * t + 0.022 * wave * t + 0.10 * down * t
            at = c + f @ vec(out * np.sin(a), -0.065 - 0.185 * t * (1 - 0.7 * down), out * np.cos(a))
            s.ellipsoid(
                at,
                (0.034 * (1 - 0.72 * t),) * 3,
                "belly" if i % 2 and t > 0.6 else "skin",
                f"arm{i}",
                group=f"arm{i}",
            )
    return _end(s, {**p, "draw": 0}, c, c, tip=180)


def _clownfish(spec: CharacterSpec, p: Pose) -> Posed:
    """The common fish with three white bands."""
    from spriteforge.animation.sidefoes import SIDE_FOES

    posed = SIDE_FOES["fish"](spec, p)
    s = posed.scene
    body = [q for q in s.prims if q.layer == "body" and q.material in ("skin", "belly")]
    low, high = (pick(float(q.center[2]) for q in body) for pick in (min, max))
    for q in body:
        t = (float(q.center[2]) - low) / max(high - low, 1e-6)
        if min(abs(t - 0.12), abs(t - 0.5), abs(t - 0.88)) < 0.09:
            q.material, q.group = "eye_white", "band"
    return posed


FEATURES.update({"sphinx": _sphinx, "stalker": _stalker, "owlbear": _owlbear})
creatures.SHAPES["winged_pig"] = creatures.SHAPES["pig"]
creatures._FEATURES["winged_pig"] = _winged_pig
SHAPES = {
    "owlbear": BEARS["bear"],
    "sphinx": Shape(
        0.24,
        0.132,
        0.132,
        0.20,
        0.052,
        (0.104, 0.112, 0.100),
        (0.23, 0.14),
        (0.0, 0.0),
        (0.018, 0.024, 28),
    ),
    "stalker": Shape(
        0.21,
        0.092,
        0.100,
        0.24,
        0.034,
        (0.072, 0.066, 0.080),
        (0.10, 0.17),
        (0.0, 0.0),
        (0.004, 0.004, 40),
    ),
}
ODDITIES: dict[str, Builder] = {
    **{kind: walker(kind, shape) for kind, shape in SHAPES.items()},
    "wyvern": _wyvern,
    "sea_serpent": _sea_serpent,
    "naga": _naga,
    "brain": _brain,
    "flying_skull": _flying_skull,
    "virus": _virus,
    "germ": _germ,
    "wisp": _wisp,
    "storm_cloud": _storm_cloud,
    "giant_hand": _giant_hand,
    "shade": _shade,
    "tentacle": _tentacle,
    "cocoon": _cocoon,
    "winged_pig": _grazer("winged_pig"),
    "long_dragon": _long_dragon,
    "squid": _squid,
    "clownfish": _clownfish,
    **{
        f"living_{kind}": _on_legs(kind)
        for kind in ("carrot", "potato", "tomato", "egg", "bomb", "rock")
    },
}
