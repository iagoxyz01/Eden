"""Creatures of legend: griffin, cerberus, chimera, giant worm and the genie of a lamp."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.beasts import FEATURES, Shape, _lion, thin_tail, walker
from spriteforge.animation.creatures import CREATURES, _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]

SHAPES = {
    "griffin": Shape(0.24, 0.132, 0.135, 0.21, 0.052, (0.112, 0.112, 0.116), (0.23, 0.13), (0.0, 0.0),
                     (0.024, 0.032, 44)),
    "cerberus": Shape(0.23, 0.155, 0.145, 0.19, 0.056, (0.108, 0.102, 0.108), (0.20, 0.20),
                      (0.13, 0.060), (0.022, 0.030, 36)),
    "chimera": Shape(0.24, 0.138, 0.135, 0.21, 0.054, (0.128, 0.126, 0.118), (0.14, 0.20),
                     (0.12, 0.072)),
}


def _feathered(s: Scene, p: Pose, root: Vec, sign: int, long: float) -> None:
    """A wing of long feathers, folded up at rest and beaten in a step or a strike."""
    beat = p["wing"] if abs(p["wing"]) > 1 else 22 * np.sin(np.pi * _stride(p))
    a = np.radians((44 + 0.7 * beat + 14 * max(p["draw"], 0)) * (1 - _dead(p)))
    out = vec(sign * np.cos(a), np.sin(a), -0.42)
    s.tube(root, root + out * long, 0.050, 0.026, "wing", f"wing{sign}", "arm")
    for i in range(8):
        t = (i + 0.5) / 8
        at = root + out * long * t
        tip = at + vec(sign * 0.03 * t, -0.065, -0.11 - 0.10 * float(np.sin(np.pi * (0.25 + 0.6 * t))))
        s.tube(at, tip, 0.040, 0.020, "belly" if i % 3 == 2 else "wing", f"wing{sign}", f"feather{i}")


def _griffin(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
             deep: float) -> None:
    chest = mid + vec(0, 0.02, k.long * 0.75)
    for t in np.linspace(0, 1, 6):  # white feathers from the chest to the crown
        at = chest + (head - chest) * t
        s.ellipsoid(at, (0.122 - 0.012 * t, 0.112, 0.112), "hair", "head", group="hood")
    for i, x in enumerate((-0.072, 0.0, 0.072)):
        low = chest + vec(x, -0.045, 0.080)
        s.tube(low, low + vec(0, -0.075, 0.004), 0.044, 0.012, "hair", "head", f"bib{i}")
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.070, 0.082, -0.030)
        s.tube(low, low + f @ vec(sign * 0.030, 0.090, -0.040), 0.032, 0.008, "hair", "head",
               f"tuft{sign}")
        _feathered(s, p, mid + vec(sign * wide * 0.65, deep * 0.72, k.long * 0.35), sign, 0.30)
    _creature_eyes(s, head, f, (0.124, 0.118, 0.124), p, 0.024, 0.032, 42, 12)
    beak = head + f @ vec(0, -0.014, 0.100)
    s.tube(beak, beak + f @ vec(0, -0.010, 0.066), 0.044, 0.032, "gold", "face", "beak")
    s.tube(beak + f @ vec(0, -0.010, 0.066), beak + f @ vec(0, -0.064, 0.086), 0.030, 0.008, "gold",
           "face", "beak")
    for prim in s.prims:
        if prim.layer in ("leg_0", "leg_1") and prim.group.startswith("paw"):
            prim.material = "gold"  # the talons of an eagle in front
    thin_tail(s, p, mid + vec(0, deep * 0.4, -k.long), -0.06, 0.18, 0.026)
    s.ellipsoid(mid + vec(0.08 * np.sin(p["sway"] / 7), deep * 0.4 - 0.08, -k.long - 0.19),
                (0.050, 0.058, 0.050), "belly", "tail", group="tuft")


def _cerberus(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
              deep: float) -> None:
    strike = max(p["draw"], 0)
    chest = mid + vec(0, 0.02, k.long * 0.70)
    for side in (-1, 0, 1):
        turn = f @ rot_y(side * 34) @ rot_x(6 * abs(side) * np.sin(p["sway"] / 6 + side))
        at = head + vec(side * 0.200, -0.045 * abs(side), -0.060 * abs(side))
        if side:  # the walker has drawn the one in the middle
            s.tube(chest + vec(side * 0.06, 0, 0), at, deep * 0.66, k.head[0] * 0.78, "skin", "body",
                   "neck", steps=6)
            s.ellipsoid(at, k.head, "skin", f"head{side}", turn, "skull")
            nose = at + turn @ vec(0, -0.033, 0.130)
            s.tube(at + turn @ vec(0, -0.026, 0.045), nose, 0.060, 0.048, "belly", f"head{side}",
                   "muzzle")
            s.ellipsoid(nose + turn @ vec(0, 0.021, 0.043), (0.026, 0.020, 0.018), "outline",
                        f"head{side}", turn, "nose")
            _creature_eyes(s, at, turn, (k.head[0] * 1.02, k.head[1], k.head[2] * 1.02), p, *k.eyes, 16)
        for sign in (-1, 1):
            low = at + turn @ vec(sign * 0.064, 0.074, -0.02)
            s.tube(low, low + turn @ vec(sign * 0.028, 0.092, -0.022), 0.038, 0.008, "hair",
                   f"head{side}", f"ear{side}{sign}")
            tooth = at + turn @ vec(sign * 0.034, -0.066 - 0.022 * strike, 0.142)
            s.tube(tooth, tooth - turn @ vec(0, 0.034, 0), 0.012, 0.004, "bone", f"head{side}",
                   f"fang{side}{sign}")
        neck = chest + (at - chest) * 0.62
        for a in (-62, -20, 20, 62):  # a collar of studs
            way = np.radians(a)
            stud = neck + turn @ vec(0.098 * np.sin(way), -0.006, 0.092 * np.cos(way))
            s.ellipsoid(stud, (0.024, 0.026, 0.020), "gold", f"head{side}", group=f"stud{side}")
    for z in np.linspace(-0.8, 0.5, 6):  # raised fur
        low = mid + vec(0, deep * 0.80, k.long * z)
        s.tube(low, low + vec(0, 0.066, -0.045), 0.040, 0.008, "hair", "body", f"fur{z:.1f}")
    thin_tail(s, p, mid + vec(0, deep * 0.4, -k.long), 0.16, 0.18, 0.034, "hair")


def _chimera(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
             deep: float) -> None:
    before = len(s.prims)
    _lion(s, p, mid, head, f, k, wide, deep)
    s.prims[before:] = [q for q in s.prims[before:] if q.layer != "tail"]
    # The goat that grows from its back.
    root = mid + vec(0.02, deep * 0.55, -k.long * 0.30)
    goat = root + vec(0.03, 0.235, 0.055 + 0.03 * max(p["draw"], 0))
    turn = rot_y(18) @ rot_x(6 * np.sin(p["sway"] / 6))
    s.tube(root, goat, 0.080, 0.058, "bone", "goat", "goatneck", steps=6)
    s.ellipsoid(goat, (0.064, 0.066, 0.076), "bone", "goat", turn, "goat")
    s.tube(goat, goat + turn @ vec(0, -0.040, 0.105), 0.050, 0.034, "bone", "goat", "goat")
    _creature_eyes(s, goat, turn, (0.066, 0.068, 0.078), p, 0.018, 0.024, 50, 12)
    for sign in (-1, 1):
        low = goat + turn @ vec(sign * 0.032, 0.050, -0.02)
        bend = low + turn @ vec(sign * 0.030, 0.082, -0.050)
        s.tube(low, bend, 0.022, 0.017, "outline", "goat", f"horn{sign}")
        s.tube(bend, bend + turn @ vec(sign * 0.030, 0.010, -0.070), 0.017, 0.006, "outline", "goat",
               f"horn{sign}")
    # The snake that is its tail.
    base = mid + vec(0, deep * 0.3, -k.long)
    for t in np.linspace(0, 1, 16):
        at = base + vec(0.07 * np.sin(5 * t + p["sway"] / 6) * t, 0.250 * t ** 1.3,
                        -0.215 * np.sin(2.4 * t))
        s.ellipsoid(at, (0.040 - 0.012 * t,) * 3, "wing", "snake", group="snake")
    look = rot_y(180 - 40 * np.sin(p["sway"] / 9))
    s.ellipsoid(at, (0.052, 0.040, 0.064), "wing", "snake", look, "snakehead")
    _creature_eyes(s, at, look, (0.053, 0.041, 0.065), p, 0.014, 0.018, 48, 26)


def _worm(spec: CharacterSpec, p: Pose) -> Posed:
    """It comes up out of the ground in an arch, covered in spines, with four jaws round its teeth."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    sway = 0.05 * np.sin(p["sway"] / 6) + 0.09 * _stride(p)
    tall = (0.50 + 0.05 * _stride(p) - 0.12 * strike) * (1 - 0.72 * down)
    ahead = 0.14 + 0.16 * strike + 0.12 * down
    path = []
    for t in np.linspace(0, 1, 18):
        path.append(vec(sway * np.sin(2.6 * t), 0.02 + tall * np.sin(np.pi * 0.62 * t) + p["bob"] * t,
                        -0.10 + ahead * t + 0.16 * t * t))
    for i, at in enumerate(path):
        r = (0.128 - 0.010 * np.cos(i * np.pi / 3) + 0.012 * (i > 14)) * bulk
        way = path[min(i + 1, 17)] - path[max(i - 1, 0)]
        s.ellipsoid(at, (r, r, r), "hair" if i % 3 == 2 else "skin", "body", group=f"ring{i // 3}")
        s.ellipsoid(at + np.cross(way / np.linalg.norm(way), vec(-1, 0, 0)) * r * 0.34, (r * 0.76,) * 3,
                    "belly", "body", group="belly")
    for i in range(2, 17, 3):  # plates with a spine on each side and one on the back
        at, way = path[i], path[i + 1] - path[i - 1]
        back = np.cross(way / np.linalg.norm(way), vec(1, 0, 0))
        for out in (back, vec(0.94, 0.2, 0), vec(-0.94, 0.2, 0)):
            low = at + out * 0.105 * bulk
            s.tube(low, low + out * 0.115 + vec(0, -0.030, 0), 0.044, 0.006, "gold", "body",
                   f"spine{i}{out[0]:.0f}")
    head = path[-1]
    f = rot_x(8 + p["head"] + 16 * strike)
    s.ellipsoid(head + f @ vec(0, 0, 0.050), (0.150 * bulk, 0.150, 0.075), "gape", "head", f, "maw")
    for i in range(10):
        a = 2 * np.pi * i / 10
        rim = head + f @ vec(0.098 * bulk * np.sin(a), 0.098 * np.cos(a), 0.105)
        s.tube(rim, rim + f @ vec(-0.050 * np.sin(a), -0.050 * np.cos(a), 0.022), 0.020, 0.005, "bone",
               "head", f"tooth{i}")
    for i in range(4):  # four jaws that open like petals
        a = np.pi / 4 + np.pi / 2 * i
        spread = 0.150 + 0.085 * strike
        root = head + f @ vec(0.120 * bulk * np.sin(a), 0.120 * np.cos(a), 0.030)
        bend = head + f @ vec(spread * bulk * np.sin(a), spread * np.cos(a), 0.140)
        tip = head + f @ vec(spread * 0.72 * bulk * np.sin(a), spread * 0.72 * np.cos(a), 0.235)
        s.tube(root, bend, 0.072, 0.056, "skin", "head", f"jaw{i}")
        s.tube(bend, tip, 0.056, 0.010, "gold", "head", f"hook{i}")
    for sign in (-1, 1):
        if p["eyes"] > 0.5:
            for back_ in (-0.010, -0.075):
                s.ellipsoid(head + f @ vec(sign * 0.112, 0.082, back_), (0.024, 0.028, 0.026), "glow",
                            "face", f, f"eye{sign}{back_}")
    for i in range(11):  # the earth that it throws up
        a = 2 * np.pi * i / 11
        r = 0.050 + 0.016 * (i % 3)
        s.ellipsoid(vec(0.185 * bulk * np.sin(a), 0.020, -0.08 + 0.175 * np.cos(a)), (r, r * 0.72, r),
                    "wood", "earth", group=f"clod{i}")
    return _end(s, {**p, "draw": 0}, head, path[8], tip=0)


def _genie(spec: CharacterSpec, p: Pose) -> Posed:
    """A broad chest over a tail of smoke, with a topknot, a beard and gold on its arms."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.42 * (1 - 0.55 * down) + 0.02 * np.sin(p["sway"] / 5) + p["bob"], 0)
    f = rot_x(0.7 * p["lean"]) @ rot_y(0.6 * p["twist"])
    turn = p["sway"] / 6 + 1.6 * _stride(p)
    for t in np.linspace(0, 1, 15):  # smoke that narrows to the lamp
        out = 0.075 * (1 - t) * np.sin(np.pi * t * 0.9 + 0.3)
        at = vec(out * np.sin(turn + 4.5 * t), 0.022 + (c[1] - 0.05) * t, -0.06 * (1 - t) + out
                 * np.cos(turn + 4.5 * t))
        r = 0.022 + 0.108 * t ** 1.2
        s.ellipsoid(at, (r * bulk, 0.034, r), "hair" if t < 0.45 else "skin", "body",
                    group=f"smoke{t < 0.45}")
    s.ellipsoid(c + f @ vec(0, 0.0, 0), (0.128 * bulk, 0.036, 0.106), "cloth", "body", f, "sash")
    s.ellipsoid(c + f @ vec(0, 0.105, 0), (0.158 * bulk, 0.112, 0.102), "skin", "body", f, "trunk")
    for sign in (-1, 1):
        s.ellipsoid(c + f @ vec(sign * 0.060 * bulk, 0.125, 0.070), (0.064, 0.050, 0.040), "skin",
                    "body", f, f"chest{sign}")
    head = c + f @ vec(0, 0.295, 0.030)
    nod = f @ rot_x(p["head"])
    s.ellipsoid(head, (0.100, 0.106, 0.098), "skin", "head", nod, "skull")
    s.tube(head + nod @ vec(0, -0.075, 0.070), head + nod @ vec(0, -0.165, 0.085), 0.036, 0.008, "eye",
           "head", "beard")
    s.ellipsoid(head + nod @ vec(0, 0.100, -0.02), (0.044, 0.026, 0.044), "gold", "head", nod, "ring")
    s.tube(head + nod @ vec(0, 0.115, -0.02), head + nod @ vec(0.02 * np.sin(turn), 0.190, -0.100),
           0.036, 0.012, "eye", "head", "knot")
    _creature_eyes(s, head, nod, (0.102, 0.108, 0.100), p, 0.022, 0.034, 30, 6)
    joints = {}
    for side, sign in (("r", -1), ("l", 1)):
        ear = head + nod @ vec(sign * 0.098, -0.020, 0.0)
        s.ellipsoid(ear, (0.020, 0.028, 0.020), "gold", "head", group=f"ear{sign}")
        sh = c + f @ vec(sign * 0.185 * bulk, 0.150, 0)
        arm = f @ rot_z(sign * (24 + 0.5 * p[f"arm_{side}_out"])) @ rot_x(-p[f"arm_{side}"])
        elbow = sh + arm @ vec(0, -0.125, 0)
        fist = elbow + arm @ rot_x(-40 - 30 * strike) @ vec(0, -0.125, 0)
        s.ellipsoid(sh, (0.064, 0.060, 0.062), "skin", f"arm_{side}", group=f"arm{sign}")
        s.tube(sh, elbow, 0.056, 0.044, "skin", f"arm_{side}", f"arm{sign}")
        s.tube(elbow, fist, 0.046, 0.036, "skin", f"arm_{side}", f"fore{sign}")
        s.ellipsoid(elbow + (fist - elbow) * 0.72, (0.050, 0.034, 0.050), "gold", f"arm_{side}", arm,
                    f"cuff{sign}")
        s.ellipsoid(fist, (0.050 + 0.01 * strike,) * 3, "skin", f"arm_{side}", group=f"fist{sign}")
        if strike > 0.3:
            s.ellipsoid(fist + f @ vec(0, 0, 0.075), (0.050 * strike,) * 3, "glow", "spark",
                        group=f"spark{sign}")
        joints.update({f"shoulder_{side}": sh, f"wrist_{side}": fist})
    return _end(s, {**p, "draw": 0}, head, c, tip=0, joints=joints)


def _tongue(s: Scene, at: Vec, size: float, turn: float, name: str) -> None:
    """A flame that leans with the time ``turn``."""
    lean = vec(0.35 * np.sin(turn), 0, 0.35 * np.cos(1.3 * turn)) * size
    s.tube(at, at + vec(0, 1.9 * size, 0) + lean, size * 0.62, size * 0.10, "flame", "fire", name)
    s.tube(at, at + vec(0, 1.0 * size, 0) + lean * 0.5, size * 0.36, size * 0.08, "flame_core", "fire",
           name + "c")


def _fire_snake(spec: CharacterSpec, p: Pose) -> Posed:
    """Boitatá: a snake that burns along its back."""
    posed = CREATURES["snake"](spec, p)
    spine = [q for q in posed.scene.prims if q.layer in ("body", "tail") and q.material == "skin"]
    live = 1 - 0.6 * _dead(p)
    for i, q in enumerate(spine[::3]):
        top = float(max(q.radii))
        _tongue(posed.scene, q.center + vec(0, top * 0.6, 0), max(top, 0.03) * 0.8 * live,
                p["sway"] / 2 + 1.9 * i + 3 * _stride(p), f"t{i}")
    return posed


def _fire_mule(spec: CharacterSpec, p: Pose) -> Posed:
    """Mula sem cabeça: fire comes out of the neck."""
    posed = CREATURES["horse"](spec, p)
    s = posed.scene
    s.prims = [q for q in s.prims if q.layer not in ("head", "face", "mane")]
    neck, live = posed.anchors["head"], 1 - 0.6 * _dead(p)
    s.ellipsoid(neck, (0.075, 0.060, 0.075), "flame_core", "fire", group="heart")
    for i in range(9):
        turn = 2 * np.pi * i / 8
        out = 0.055 * (i < 8)
        _tongue(s, neck + vec(out * np.sin(turn), -0.02, out * np.cos(turn)),
                (0.085 + 0.045 * (i == 8) + 0.03 * max(p["draw"], 0)) * live, p["sway"] / 2 + 1.7 * i,
                f"n{i}")
    for i, at in enumerate((0.62, 0.36)):  # and out of the crest
        _tongue(s, posed.anchors["chest"] + (neck - posed.anchors["chest"]) * at + vec(0, 0.09, -0.05),
                0.055 * live, p["sway"] / 2 + i, f"m{i}")
    return posed


FEATURES.update({"griffin": _griffin, "cerberus": _cerberus, "chimera": _chimera})
MYTHS: dict[str, Builder] = {
    **{kind: walker(kind, shape) for kind, shape in SHAPES.items()}, "worm": _worm, "genie": _genie,
    "fire_snake": _fire_snake, "fire_mule": _fire_mule,
}
