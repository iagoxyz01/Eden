"""Monsters of dungeons and legends: things that should not move, spirits and winged beasts."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np

from spriteforge.animation import creatures
from spriteforge.animation.beasts import FEATURES, Shape, _lion, walker
from spriteforge.animation.creatures import _dead, _end, _grazer, _stride
from spriteforge.animation.myths import _feathered
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]


def _hover(p: Pose, up: float) -> float:
    return float((up + 0.025 * np.sin(p["sway"] / 5)) * (1 - _dead(p)))


# --- beasts with wings ------------------------------------------------------------------------------
def _pegasus(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: creatures.Grazer, wide: float,
             deep: float) -> None:
    creatures._horse(s, p, mid, head, f, k, wide, deep)
    for sign in (-1, 1):
        _feathered(s, p, mid + vec(sign * wide * 0.65, deep * 0.75, k.long * 0.30), sign, 0.36)


def _manticore(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
               deep: float) -> None:
    before = len(s.prims)
    _lion(s, p, mid, head, f, k, wide, deep)
    s.prims[before:] = [q for q in s.prims[before:] if q.layer != "tail"]
    strike, live = max(p["draw"], 0), 1 - _dead(p)
    beat = p["wing"] if abs(p["wing"]) > 1 else 20 * np.sin(np.pi * _stride(p))
    for sign in (-1, 1):  # the wings of a bat: an arm, three fingers and skin between them
        root = mid + vec(sign * wide * 0.6, deep * 0.75, k.long * 0.25)
        a = np.radians((48 + 0.7 * beat + 12 * strike) * live)
        elbow = root + vec(sign * 0.17 * np.cos(a), 0.05 + 0.17 * np.sin(a), -0.04)
        s.tube(root, elbow, 0.034, 0.026, "hair", f"wing{sign}", "bone0")
        ends = [elbow + vec(sign * x, y * live, z) for x, y, z in
                ((0.19, 0.02, -0.06), (0.13, -0.09, -0.15), (0.03, -0.12, -0.19))]
        for i, end in enumerate(ends):
            s.tube(elbow, end, 0.020, 0.008, "hair", f"wing{sign}", f"bone{i + 1}")
        corners = [*ends, root + vec(0, -0.02, -0.12)]
        for one, two in pairwise(corners):
            for t in np.linspace(0.2, 0.9, 6):
                s.tube(elbow + (one - elbow) * t, elbow + (two - elbow) * t, 0.022, 0.022, "wing",
                       f"wing{sign}", "skin", steps=5)
    base = mid + vec(0, deep * 0.4, -k.long)
    at = base
    for i, t in enumerate(np.linspace(0, 1, 9)):  # the tail of a scorpion, over the back
        turn = np.pi * 1.05 * t
        at = base + vec(0.03 * np.sin(p["sway"] / 6) * t, 0.21 * (1 - np.cos(turn)),
                        -0.15 * np.sin(turn) + 0.10 * strike * t)
        s.ellipsoid(at, (0.044 - 0.010 * t,) * 3, "hair" if i % 2 else "gape", "tail", group=f"joint{i}")
    s.ellipsoid(at + vec(0, 0.01, 0.03), (0.050, 0.048, 0.054), "gape", "tail", group="bulb")
    s.tube(at + vec(0, 0.0, 0.07), at + vec(0, -0.075, 0.125), 0.024, 0.005, "eye", "tail", "sting")


def _basilisk(spec: CharacterSpec, p: Pose) -> Posed:
    """The king of snakes: a snake with a crest of spines and a crown."""
    posed = creatures._snake(spec, p)
    s, live = posed.scene, 1 - _dead(p)
    head = posed.anchors["head"]
    f = rot_x(12 * p["draw"] + p["head"])
    for i, x in enumerate((-0.075, -0.040, 0.0, 0.040, 0.075)):
        low = head + f @ vec(x, 0.075, -0.015 - 0.2 * abs(x))
        s.tube(low, low + f @ vec(x * 0.7, 0.115 - 0.5 * abs(x), -0.02), 0.026, 0.006, "gold", "head",
               f"crest{i}")
    for sign in (-1, 1):  # frills beside the head, spread when it strikes
        for i in range(4):
            low = head + f @ vec(sign * 0.090, 0.02 - 0.03 * i, -0.03)
            spread = 0.09 + 0.05 * max(p["draw"], 0)
            s.tube(low, low + f @ vec(sign * spread * live, 0.07 - 0.045 * i, -0.05), 0.030, 0.012,
                   "gape" if i % 2 else "gold", "head", f"frill{sign}{i}")
    ridge = [q.center for q in s.prims if q.layer == "body" and q.group.startswith("b")]
    for i in range(3, len(ridge), 3):
        s.tube(ridge[i] + vec(0, 0.05, 0), ridge[i] + vec(0, 0.125, -0.03), 0.026, 0.006, "gold",
               "body", f"spine{i}")
    return posed


# --- spirits ----------------------------------------------------------------------------------------
def _spirit(banshee: bool) -> Builder:
    """A banshee, all hair and scream, or a hooded wraith that drags its chain."""

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
        f = rot_x(0.8 * p["lean"] + 6 * strike)
        cloth = "belly" if banshee else "skin"
        base, tall = vec(0, 0.10, 0), 0.50 * (1 - 0.55 * down)
        drift = 0.05 * np.sin(p["sway"] / 7) + 0.08 * _stride(p)
        neck = base + f @ vec(0, tall, 0)
        for t in np.linspace(0, 1, 12):  # a gown that widens, then fades in rags
            r = (0.080 + 0.115 * t ** 0.8) * bulk
            s.ellipsoid(neck + (base - neck) * t + vec(drift * t * t, 0, -0.10 * t * t),
                        (r, 0.048, r * 0.84), cloth, "body", f, "gown", shade=(1, 0.2, 1))
        for i in range(9):
            a = 2 * np.pi * i / 9
            low = base + vec(0.165 * np.sin(a) + drift, 0.0, 0.135 * np.cos(a) - 0.10)
            wave = 0.03 * np.sin(p["sway"] / 4 + 2 * i)
            s.tube(low, low + vec(0.02 * np.sin(a) + wave, -0.10 - 0.05 * (i % 2), -0.04), 0.058, 0.010,
                   cloth if i % 2 else "hair" if not banshee else "belly", "body", f"rag{i % 2}")
        head = neck + f @ vec(0, 0.125, 0.015)
        nod = f @ rot_x(p["head"] * 0.6 - 10 * strike)
        s.ellipsoid(head, (0.118, 0.128, 0.112), "skin" if banshee else "outline", "head", nod, "skull")
        if banshee:
            for i, a in enumerate(np.radians(np.linspace(70, 290, 9))):  # long hair that floats
                out = vec(np.sin(a), 0, np.cos(a))
                wave = 0.05 * np.sin(p["sway"] / 5 + 1.7 * i)
                top = head + nod @ (out * 0.075 + vec(0, 0.075, 0))
                mid = head + out * 0.150 + vec(wave * 0.4, -0.05, -0.02)
                s.tube(top, mid, 0.056, 0.050, "hair", "hair", f"lock{i % 3}")
                s.tube(mid, mid + vec(0.05 * out[0] + wave, -0.21, -0.09), 0.050, 0.012, "hair", "hair",
                       f"lock{i % 3}")
            s.ellipsoid(head + nod @ vec(0, 0.060, -0.020), (0.128, 0.092, 0.112), "hair", "hair", nod,
                        "cap")
            s.ellipsoid(head + nod @ vec(0, -0.062, 0.092), (0.030, 0.030 + 0.030 * strike, 0.026),
                        "gape", "face", nod, "gape")
            _creature_eyes(s, head, nod, (0.120, 0.130, 0.114), p, 0.026, 0.038, 30, 6)
        else:
            for t in np.linspace(0, 1, 10):  # the hood, open at the front
                a = np.radians(35 + 290 * t)
                s.ellipsoid(head + nod @ vec(0.100 * np.sin(a), 0.115 * np.cos(a) * 0.9 + 0.01, 0.020),
                            (0.052, 0.056, 0.085), "skin", "hood", nod, "hood")
            s.ellipsoid(head + nod @ vec(0, 0.02, -0.045), (0.142, 0.150, 0.110), "skin", "hood", nod,
                        "hood")
            s.tube(head + nod @ vec(0, 0.13, -0.04), head + nod @ vec(0, 0.17, -0.14), 0.060, 0.012,
                   "skin", "hood", "tip")
            for sign in (-1, 1):
                if p["eyes"] > 0.5:
                    s.ellipsoid(head + nod @ vec(sign * 0.045, 0.0, 0.106), (0.024, 0.022, 0.020),
                                "glow", "face", nod, "light")
        for sign in (-1, 1):
            shoulder = neck + f @ vec(sign * 0.090 * bulk, -0.035, 0)
            elbow = shoulder + f @ vec(sign * 0.115, -0.105 + 0.10 * strike, 0.060)
            hand = elbow + f @ vec(sign * (0.03 - 0.06 * strike), 0.02 + 0.09 * strike, 0.135)
            layer = f"arm_{'l' if sign > 0 else 'r'}"
            s.tube(shoulder, elbow, 0.052, 0.050, cloth, layer, f"sleeve{sign}")
            s.tube(elbow, hand, 0.044, 0.056 if not banshee else 0.034, cloth if not banshee else "skin",
                   layer, f"cuff{sign}")
            for i in (-1, 0, 1):
                s.tube(hand, hand + f @ vec(0.030 * i, -0.030, 0.062), 0.019, 0.008,
                       "skin" if banshee else "bone", layer, f"claw{sign}{i}")
            if banshee:
                continue
            link = hand + vec(0, -0.03, 0)
            for i in range(6 if sign > 0 else 4):  # links of the chain, one flat and one on its edge
                swing = 0.02 * np.sin(p["sway"] / 5 + i)
                s.ellipsoid(link + vec(swing * i * 0.5 - sign * 0.010 * i, -0.048 * i, -0.012 * i),
                            (0.030, 0.032, 0.012) if i % 2 else (0.013, 0.032, 0.028), "metal",
                            layer, group=f"link{sign}{i}")
        return _end(s, p, head, (neck + base) / 2, lift=_hover(p, 0.06))

    return build


# --- things that should not move --------------------------------------------------------------------
def _cactus(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    f = rot_z(5 * _stride(p)) @ rot_x(p["lean"] * 0.7 + 8 * strike)
    foot = vec(0, 0.09 + max(p["bob"], 0), 0)
    tall = 0.50 + 0.6 * min(p["bob"], 0)
    for sign, side in ((-1, "r"), (1, "l")):  # two stumps to walk on
        step = _stride(p) * sign
        s.ellipsoid(vec(sign * 0.085, 0.045 + 0.05 * max(step, 0), 0.07 * step), (0.070, 0.050, 0.085),
                    "hair", f"leg_{side}", group=f"foot{sign}")

    def rib(center: Vec, r: float, length: float, layer: str, name: str, count: int = 9) -> None:
        for t in np.linspace(0, 1, max(4, int(length * 16))):
            round_ = float(np.sqrt(max(1 - (2 * t - 1) ** 6, 0.12)))
            wide = r * round_
            s.ellipsoid(center + f @ vec(0, length * (t - 0.5), 0), (wide, 0.05, wide * 0.94), "skin",
                        layer, f, name, shade=(1, 0.2, 1))
        for i in range(count):
            a = 2 * np.pi * i / count + 0.35
            way = vec(np.sin(a), 0, np.cos(a) * 0.94)
            for level in (-0.28, 0.0, 0.28):
                at = center + f @ (way * r * 0.97 + vec(0, length * level, 0))
                s.tube(at, at + f @ (way * 0.045 + vec(0, 0.012, 0)), 0.012, 0.004, "bone", layer,
                       f"{name}thorn")

    trunk = foot + f @ vec(0, tall / 2, 0)
    rib(trunk, 0.175 * bulk, tall, "body", "trunk")
    for sign in (-1, 1):
        low = trunk + f @ vec(sign * 0.150 * bulk, -0.02 + 0.05 * sign, 0.01)
        bend = low + f @ vec(sign * 0.125, 0.0, 0.10 * strike)
        s.tube(low, bend, 0.062, 0.066, "skin", f"arm{sign}", f"arm{sign}")
        hand = bend + f @ vec(sign * (0.02 - 0.05 * strike), 0.155 + 0.02 * np.sin(p["sway"] / 5 + sign),
                              0.02 + 0.16 * strike)
        s.tube(bend, hand, 0.066, 0.058, "skin", f"arm{sign}", f"arm{sign}")
        for along in (0.2, 0.55, 0.9):
            for x in (-1, 1):
                at = bend + (hand - bend) * along + f @ vec(x * 0.058, 0, 0.012)
                s.tube(at, at + f @ vec(x * 0.040, 0.01, 0.01), 0.012, 0.004, "bone", f"arm{sign}",
                       f"arm{sign}thorn")
    face = trunk + f @ vec(0, 0.085, 0)
    _creature_eyes(s, face, f, (0.176 * bulk, 0.14, 0.168 * bulk), p, 0.034, 0.050, 26, 4)
    s.ellipsoid(face + f @ vec(0, -0.105, 0.160 * bulk), (0.060, 0.018 + 0.040 * strike, 0.024), "gape",
                "face", f, "gape")
    for gap in (-0.030, 0.030):
        s.ellipsoid(face + f @ vec(gap, -0.094, 0.178 * bulk), (0.012, 0.014, 0.012), "eye_white",
                    "face", f, "teeth")
    top = trunk + f @ vec(0.02, tall / 2 + 0.01, 0)
    for i in range(6):  # its flower
        a = 2 * np.pi * i / 6
        s.ellipsoid(top + f @ vec(0.050 * np.sin(a), 0.016, 0.050 * np.cos(a)), (0.036, 0.022, 0.036),
                    "blush", "flower", f, f"petal{i % 2}")
    s.ellipsoid(top + f @ vec(0, 0.034, 0), (0.026, 0.020, 0.026), "gold", "flower", f, "heart")
    return _end(s, p, face, trunk, tip=-86 if down else 0)


def _grimoire(spec: CharacterSpec, p: Pose) -> Posed:
    """A book that flies open, its covers for wings, with an eye on each page and a tongue."""
    s = Scene()
    strike, down = max(p["draw"], 0), _dead(p)
    f = rot_x(-24 + 0.8 * p["lean"] + 40 * strike + 24 * down)
    c = vec(0, 0.32 * (1 - 0.8 * down), 0)
    beat = p["wing"] if abs(p["wing"]) > 1 else 10 * np.sin(p["sway"] / 4) + 16 * _stride(p)
    s.tube(c + f @ vec(0, -0.19, -0.045), c + f @ vec(0, 0.19, -0.045), 0.036, 0.036, "hair", "body",
           "spine")
    for sign in (-1, 1):
        wing = f @ rot_y(-sign * (12 + 0.6 * beat * (1 - down)))
        root = c + f @ vec(sign * 0.012, 0, -0.030)
        s.box(root + wing @ vec(sign * 0.165, 0, -0.012), (0.165, 0.215, 0.016), "skin", f"cover{sign}",
              wing, f"cover{sign}")
        for x, y in ((0.300, 0.185), (0.300, -0.185)):  # brass on the corners
            s.box(root + wing @ vec(sign * x, y, -0.010), (0.036, 0.036, 0.023), "gold", f"cover{sign}",
                  wing, f"corner{sign}{y}")
        for i in range(3):  # pages that lift one from another
            page = wing @ rot_y(-sign * (4 + 6 * i * (1 - down)))
            s.box(root + page @ vec(sign * 0.142, 0, 0.018 + 0.010 * i), (0.142, 0.192, 0.007), "belly",
                  f"page{sign}", page, f"page{i}")
        for y in (0.125, -0.075, -0.125):  # its lines of writing
            s.box(root + page @ vec(sign * 0.150, y, 0.048), (0.090, 0.010, 0.004), "hair",
                  f"page{sign}", page, f"line{y}")
        at = root + page @ vec(sign * 0.145, 0.030, 0.050)
        if p["eyes"] > 0.5:
            s.ellipsoid(at, (0.066, 0.058, 0.020), "eye_white", "face", page, f"ball{sign}")
            s.ellipsoid(at + page @ vec(-sign * 0.012, -0.004, 0.018), (0.032, 0.042, 0.014), "glow",
                        "face", page, f"ball{sign}")
            s.ellipsoid(at + page @ vec(-sign * 0.012, -0.004, 0.030), (0.014, 0.030, 0.010), "eye",
                        "face", page, f"ball{sign}")
        else:
            s.box(at, (0.062, 0.010, 0.012), "eye", "face", page, f"ball{sign}")
        for i in range(4):  # teeth along the edges of the pages
            tooth = root + page @ vec(sign * (0.06 + 0.06 * i), -0.190, 0.030)
            s.tube(tooth, tooth + f @ vec(0, -0.050, 0.022), 0.018, 0.005, "bone", f"page{sign}",
                   f"tooth{sign}{i}")
    tongue = c + f @ vec(0, -0.130, 0.020)  # the ribbon is its tongue
    for t in np.linspace(0, 1, 9):
        s.ellipsoid(tongue + vec(0.05 * np.sin(4 * t + p["sway"] / 4) * t, -0.21 * t * (1 - down),
                                 0.05 * t + 0.16 * strike * t),
                    (0.030, 0.022, 0.014), "blush", "tongue", group="tongue")
    return _end(s, p, c + f @ vec(0, 0.10, 0), c, lift=_hover(p, 0.12))


def _living_blade(spec: CharacterSpec, p: Pose) -> Posed:
    """A sword that holds itself up, an eye in its guard, and cuts by swinging its whole body."""
    s = Scene()
    strike, down = max(p["draw"], 0), _dead(p)
    f = rot_x(0.6 * p["lean"] + 62 * strike + 84 * down) @ rot_z(
        5 * np.sin(p["sway"] / 6) + 8 * _stride(p))
    c = vec(0, 0.36, 0)
    guard = c + f @ vec(0, -0.075, 0)
    for t in np.linspace(0, 1, 14):  # the blade points up, with a groove along it
        wide = 0.092 * (1 - 0.35 * t) * (1 if t < 0.86 else (1 - t) / 0.14 + 0.08)
        at = guard + f @ vec(0, 0.03 + 0.50 * t, 0)
        s.ellipsoid(at, (wide, 0.034, 0.026), "metal", "blade", f, "blade", shade=(1, 0.1, 1))
        if t < 0.80:
            s.ellipsoid(at + f @ vec(0, 0, 0.010), (0.020, 0.034, 0.018), "glow", "blade", f, "rune")
            s.ellipsoid(at - f @ vec(0, 0, 0.010), (0.020, 0.034, 0.018), "glow", "blade", f, "rune")
    for sign in (-1, 1):  # a guard like two horns
        bend = guard + f @ vec(sign * 0.165, -0.010, 0)
        s.tube(guard, bend, 0.046, 0.040, "gold", "guard", f"guard{sign}")
        s.tube(bend, bend + f @ vec(sign * 0.045, 0.105, 0), 0.040, 0.008, "gold", "guard",
               f"guard{sign}")
    grip = guard + f @ vec(0, -0.170, 0)
    for i, t in enumerate(np.linspace(0.12, 0.9, 7)):
        s.ellipsoid(guard + (grip - guard) * t, (0.038, 0.022, 0.038), "skin" if i % 2 else "hair",
                    "grip", f, f"grip{i % 2}")
    s.ellipsoid(grip, (0.054, 0.050, 0.054), "gold", "grip", f, "pommel")
    look = f @ rot_y(-18 * float(np.sin(np.radians(p["yaw"]))))
    s.ellipsoid(guard, (0.092, 0.080, 0.060), "skin", "eye", f, "lid")
    for side in (1, -1):  # an eye on each face, so that it sees behind it
        s.ellipsoid(guard + look @ vec(0, 0, side * 0.042), (0.070, 0.058, 0.032), "eye_white", "face",
                    look, f"ball{side}")
        if p["eyes"] > 0.5:
            s.ellipsoid(guard + look @ vec(0, 0, side * 0.068), (0.026, 0.044, 0.014), "eye", "face",
                        look, f"ball{side}")
    for i in range(5):  # rags of dark smoke that trail behind
        a = p["sway"] / 5 + 1.3 * i
        at = grip + vec(0.045 * np.sin(a), 0.03 - 0.035 * i, -0.04 - 0.045 * i)
        s.ellipsoid(at, ((0.044 - 0.006 * i) * (1 - down) + 0.004,) * 3, "wing", "smoke",
                    group=f"smoke{i % 2}")
    return _end(s, p, guard, c, lift=_hover(p, 0.08))


def _gel_cube(spec: CharacterSpec, p: Pose) -> Posed:
    """A cube of jelly with the bones of whoever came before still inside it."""
    s = Scene()
    strike, down = max(p["draw"], 0), _dead(p)
    squash = 0.10 * np.sin(p["sway"] / 5) * 0.4 + 0.14 * _stride(p) * 0.5 + 0.55 * down - 0.10 * strike
    half = 0.215 * (0.6 + 0.4 * b_bulk(spec))
    wide, tall = half * (1 + 0.5 * squash), half * (1 - squash)
    c = vec(0, tall, 0.10 * strike)
    f = rot_x(4 * _stride(p))
    s.box(c, (wide, tall, wide), "skin", "body", f, "cube")
    for x in (-1.0, 1.0):  # bright edges
        for z in (-1.0, 1.0):
            s.tube(c + f @ vec(x * wide * 0.97, -tall * 0.92, z * wide * 0.97),
                   c + f @ vec(x * wide * 0.97, tall * 0.95, z * wide * 0.97), 0.022, 0.022, "belly",
                   "body", f"edge{x}{z}")
        s.tube(c + f @ vec(x * wide * 0.95, tall * 0.98, -wide * 0.95),
               c + f @ vec(x * wide * 0.95, tall * 0.98, wide * 0.95), 0.022, 0.022, "belly", "body",
               f"rim{x}")
        s.tube(c + f @ vec(-wide * 0.95, tall * 0.98, x * wide * 0.95),
               c + f @ vec(wide * 0.95, tall * 0.98, x * wide * 0.95), 0.022, 0.022, "belly", "body",
               f"brim{x}")
    bob = 0.02 * np.sin(p["sway"] / 6)
    for turn, name in ((0, "a"), (90, "b"), (180, "c"), (270, "d")):  # seen through every side
        g = f @ rot_y(turn)
        out = wide * 1.0
        if name in "ac":  # a skull in front, bones behind
            skull = c + g @ vec(-wide * 0.30, tall * 0.02 + bob - 0.05, out)
            s.ellipsoid(skull, (0.066, 0.062, 0.016), "bone", "inside", g, f"skull{name}")
            s.box(skull + g @ vec(0, -0.062, 0), (0.036, 0.022, 0.014), "bone", "inside", g,
                  f"skull{name}")
            for x in (-0.026, 0.026):
                s.ellipsoid(skull + g @ vec(x, 0, 0.012), (0.017, 0.021, 0.010), "outline", "inside", g,
                            f"hole{name}")
        else:
            low = c + g @ vec(-wide * 0.45, -tall * 0.35 - bob, out)
            high = c + g @ vec(wide * 0.25, tall * 0.20 - bob, out)
            s.tube(low, high, 0.018, 0.018, "bone", "inside", f"bone{name}")
            for end in (low, high):
                s.ellipsoid(end, (0.032, 0.030, 0.018), "bone", "inside", g, f"bone{name}")
        for i, (x, y, r) in enumerate(((0.45, 0.45, 0.026), (0.55, -0.35, 0.034), (0.10, -0.62, 0.020))):
            s.ellipsoid(c + g @ vec(wide * x, tall * y + bob * (1 + i), out), (r, r, 0.012), "belly",
                        "inside", g, f"bubble{name}{i}")
    eyes = c + f @ vec(0, tall * 0.42, 0)
    for sign in (-1, 1):
        at = eyes + f @ vec(sign * wide * 0.36, 0, wide)
        if p["eyes"] > 0.5:
            s.ellipsoid(at, (0.034, 0.048, 0.022), "eye", "face", f, f"eye{sign}")
            s.ellipsoid(at + f @ vec(-0.010, 0.016, 0.016), (0.012, 0.014, 0.010), "eye_white", "face",
                        f, f"eye{sign}")
        else:
            s.box(at, (0.040, 0.012, 0.018), "eye", "face", f, f"eye{sign}")
    return _end(s, p, eyes, c)


creatures.SHAPES["pegasus"] = creatures.SHAPES["horse"]
creatures._FEATURES["pegasus"] = _pegasus
FEATURES["manticore"] = _manticore

HAUNTS: dict[str, Builder] = {
    "pegasus": _grazer("pegasus"),
    "manticore": walker("manticore", Shape(0.24, 0.138, 0.135, 0.21, 0.054, (0.128, 0.126, 0.118),
                                           (0.16, 0.18), (0.12, 0.072))),
    "basilisk": _basilisk, "banshee": _spirit(True), "wraith": _spirit(False), "cactus": _cactus,
    "grimoire": _grimoire, "living_blade": _living_blade, "gel_cube": _gel_cube,
}
