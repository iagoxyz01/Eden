"""Wild animals and pets, each with the silhouette that tells it apart at the size of a sprite.

The same pose that moves a person moves them, as in ``creatures``: the front is +z, ``skin`` is the
main colour, ``hair`` the second one and ``belly`` the soft parts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from spriteforge.animation.creatures import ONE, _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, _limb, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, vec

Builder = Callable[[CharacterSpec, Pose], Posed]


@dataclass(frozen=True)
class Shape:
    long: float  # half the length of the trunk
    wide: float
    deep: float  # half its height
    leg: float
    thick: float
    head: tuple[float, float, float]
    at: tuple[float, float]  # the head, up and ahead from the chest
    muzzle: tuple[float, float]  # how far it sticks out, and how thick it is
    eyes: tuple[float, float, float] = (0.022, 0.036, 34)  # width, height and angle


SHAPES = {
    "bear": Shape(0.24, 0.200, 0.190, 0.17, 0.076, (0.150, 0.140, 0.135), (0.14, 0.20), (0.13, 0.080)),
    "cat": Shape(0.17, 0.095, 0.095, 0.17, 0.036, (0.140, 0.125, 0.120), (0.16, 0.14), (0.10, 0.058),
                 (0.026, 0.042, 32)),
    "lion": Shape(0.24, 0.135, 0.135, 0.22, 0.054, (0.130, 0.130, 0.120), (0.17, 0.17), (0.13, 0.076)),
    "tiger": Shape(0.25, 0.140, 0.135, 0.21, 0.054, (0.142, 0.130, 0.125), (0.14, 0.19), (0.12, 0.076)),
    "elephant": Shape(0.25, 0.225, 0.215, 0.23, 0.080, (0.165, 0.170, 0.150), (0.16, 0.24), (0.0, 0.0),
                      (0.022, 0.034, 42)),
    "rat": Shape(0.18, 0.115, 0.110, 0.07, 0.030, (0.098, 0.090, 0.105), (0.04, 0.18), (0.15, 0.050)),
    "camel": Shape(0.24, 0.150, 0.140, 0.33, 0.044, (0.082, 0.082, 0.110), (0.27, 0.25), (0.14, 0.058)),
    "dog": Shape(0.19, 0.108, 0.110, 0.19, 0.040, (0.118, 0.112, 0.110), (0.16, 0.17), (0.13, 0.062),
                 (0.024, 0.038, 34)),
    "squirrel": Shape(0.13, 0.088, 0.095, 0.08, 0.030, (0.104, 0.098, 0.100), (0.14, 0.12),
                      (0.09, 0.046), (0.026, 0.040, 40)),
    "deer": Shape(0.21, 0.105, 0.115, 0.32, 0.032, (0.090, 0.095, 0.100), (0.28, 0.16), (0.14, 0.050)),
}


PLAIN_NOSES = ("rat", "deer", "rhino", "hippo", "triceratops", "zebra", "giraffe",
               "armadillo", "moose", "bison", "tapir", "antelope", "stegosaurus", "ankylosaurus",
               "brachiosaurus")  # one colour
GRAZERS = ("deer", "rhino", "zebra", "giraffe", "triceratops", "capybara", "armadillo", "koala",
           "sloth", "anteater", "griffin", "moose", "hamster",
           "bison", "tapir", "antelope", "stegosaurus", "ankylosaurus", "brachiosaurus",
           "beaver")  # these do not bite

SNEAKS = ("cat", "tiger", "lion", "jaguar", "panther", "lynx")  # these walk low


def walker(kind: str, shape: Shape | None = None) -> Builder:
    k = shape or SHAPES[kind]
    pads = "hair" if kind in ("bear", "deer") else "belly" if kind in ("dog", "rat",
                                                                       "elephant", "rhino") else "skin"

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        bulk = b_bulk(spec)
        wide, deep = k.wide * bulk, k.deep * (0.5 + 0.5 * bulk)
        crouch = 0.03 * abs(_stride(p)) if kind in SNEAKS else 0.0
        mid = vec(0, k.leg + deep * 0.75 + p["bob"] - crouch, 0)
        for t in np.linspace(-1, 1, 7):
            hump = 0.10 * np.cos(np.pi * t / 1.4) if kind in ("bear", "elephant", "rat") else 0.05 * t
            s.ellipsoid(mid + vec(0, deep * hump, k.long * 0.62 * t),
                        (wide * (1 + 0.5 * hump), deep * (1 + hump), k.long * 0.52), "skin", "body",
                        group="trunk", shade=(1, 1, 0.5))
        for index, (at, sign, phase) in enumerate((
                (0.72, -1, "r"), (0.72, 1, "l"), (-0.76, -1, "l"), (-0.76, 1, "r"))):
            top = mid + vec(sign * wide * 0.55, -deep * 0.45, k.long * at)
            swipe = 55 * max(p["draw"], 0) if index == 0 and kind in ("bear", "lion", "tiger",
                                                                      "cat", "jaguar", "panda",
                                                                      "panther", "lynx") else 0
            _, foot, shin = _limb(
                s, top, ONE, p[f"leg_{phase}"] * 0.8 + swipe, -p[f"knee_{phase}"] * 0.6, 0,
                k.leg + deep * 0.12, (k.thick * 1.25, k.thick, k.thick * 0.88), ("skin", "skin"),
                f"leg_{index}")
            s.ellipsoid(foot + shin @ vec(0, 0, k.thick * 0.35),
                        (k.thick * 1.08, k.thick * 0.66, k.thick * 1.35), pads, f"leg_{index}", shin,
                        f"paw{index}")
        chest = mid + vec(0, 0.02, k.long * 0.75)
        strike = max(p["draw"], 0)
        nod = rot_x(p["head"] * 0.6 - 500 * min(p["bob"], 0) + p["lean"] * 0.6 + 5 * strike)
        head = chest + nod @ vec(0, k.at[0], k.at[1] + 0.03)
        s.tube(chest, head - nod @ vec(0, 0, 0.03), deep * 0.74, k.head[0] * 0.80, "skin", "body",
               "neck", steps=6)
        s.ellipsoid(head, k.head, "skin", "head", nod, "skull")
        far, size = k.muzzle
        if size:
            nose = head + nod @ vec(0, -k.head[1] * 0.32, far)
            s.tube(head + nod @ vec(0, -k.head[1] * 0.26, k.head[2] * 0.4), nose, size,
                   size * (0.8 if kind != "rat" else 0.45), "skin" if kind in PLAIN_NOSES else "belly",
                   "head", "muzzle")
            s.ellipsoid(nose + nod @ vec(0, size * 0.35, size * 0.72), (size * 0.42, size * 0.32, 0.018),
                        "belly" if kind == "rat" else "hair" if kind in PLAIN_NOSES[2:] else "eye",
                        "face", nod,
                        "muzzle")
            if strike > 0.3 and kind not in GRAZERS:  # the open mouth, with teeth
                s.ellipsoid(nose + nod @ vec(0, -size * 0.75, size * 0.25),
                            (size * 0.72, size * 0.55 * strike, size * 0.60), "gape", "face", nod,
                            "gape")
        wide_eye, tall_eye, angle = k.eyes
        _creature_eyes(s, head, nod, (k.head[0] * 1.02, k.head[1], k.head[2] * 1.02), p, wide_eye,
                       tall_eye, angle, 16)
        FEATURES[kind](s, p, mid, head, nod, k, wide, deep)
        return _end(s, p, head, mid, tip=-84)

    return build


def round_ears(s: Scene, head: Vec, f: Vec, k: Shape, size: float, out: float = 0.80) -> None:
    for sign in (-1, 1):
        at = head + f @ vec(sign * k.head[0] * out, k.head[1] * 0.80, -0.02)
        s.ellipsoid(at, (size, size, size * 0.5), "skin", "head", f, f"ear{sign}")
        s.ellipsoid(at + f @ vec(0, -size * 0.1, size * 0.36), (size * 0.58, size * 0.58, size * 0.25),
                    "belly", "head", f, f"ear{sign}")


def thin_tail(s: Scene, p: Pose, root: Vec, rise: float, back: float, size: float,
              tip: str = "skin") -> None:
    """A long thin tail that hangs, then curls up, and swings with the gait."""
    wave = 0.05 * np.sin(p["sway"] / 7) + 0.04 * _stride(p)
    for t in np.linspace(0, 1, 12):
        at = root + vec(wave * t * 1.6, rise * (t ** 1.6) - 0.04 * np.sin(np.pi * t),
                        -back * np.sin(1.5 * t))
        s.ellipsoid(at, (size,) * 3, tip if t > 0.80 else "skin", "tail", group="tail")


def _bear(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.055)
    s.ellipsoid(mid + vec(0, 0.03, -k.long * 1.02), (0.05, 0.05, 0.045), "skin", "tail")


def _cat(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.082, 0.075, -0.01)
        s.tube(low, low + f @ vec(sign * 0.028, 0.105, 0), 0.056, 0.010, "skin", "head", f"ear{sign}")
        s.tube(low + f @ vec(0, 0.01, 0.03), low + f @ vec(sign * 0.020, 0.070, 0.022), 0.030, 0.008,
               "belly", "head", f"ear{sign}")
    for t in (-0.6, 0.0, 0.6):  # stripes over the back
        s.ellipsoid(mid + vec(0, deep * 0.34, k.long * t), (wide * 0.92, deep * 0.80, 0.020), "hair",
                    "body", group="trunk")
    thin_tail(s, p, mid + vec(0, deep * 0.4, -k.long), 0.24, 0.16, 0.030, "hair")


def _lion(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    for i in range(14):  # the mane, a ring of locks behind the face
        a = 2 * np.pi * i / 14
        at = head + f @ vec(0.155 * np.sin(a), 0.150 * np.cos(a) - 0.01, -0.055)
        s.ellipsoid(at, (0.062, 0.062, 0.075), "hair", "mane", f, f"lock{i % 3}")
    s.ellipsoid(head + f @ vec(0, -0.03, -0.12), (0.165, 0.175, 0.10), "hair", "mane", f, "back")
    round_ears(s, head, f, k, 0.040, 0.72)
    thin_tail(s, p, mid + vec(0, deep * 0.4, -k.long), -0.10, 0.18, 0.026)
    end = mid + vec(0.05 * np.sin(p["sway"] / 7) * 1.6, deep * 0.4 - 0.12, -k.long - 0.19)
    s.ellipsoid(end, (0.050, 0.058, 0.050), "hair", "tail", group="tuft")


def _tiger(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.046, 0.76)
    for t in (-0.95, -0.55, -0.15, 0.25, 0.65):
        for sign in (-1, 1):
            s.ellipsoid(mid + vec(sign * wide * 0.40, deep * 0.24, k.long * t),
                        (wide * 0.66, deep * 0.86, 0.020), "hair", "body", group="trunk")
    for y in (0.62, 0.86):
        s.ellipsoid(head + f @ vec(0, k.head[1] * y, 0.03), (0.055, 0.016, k.head[2] * 0.72), "hair",
                    "head", f, "skull")
    thin_tail(s, p, mid + vec(0, deep * 0.4, -k.long), 0.10, 0.22, 0.034, "hair")


def _elephant(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
              deep: float) -> None:
    flap = 0.03 * np.sin(p["sway"] / 6)
    for sign in (-1, 1):
        at = head + f @ vec(sign * 0.235, -0.01, -0.06 + flap)
        s.ellipsoid(at, (0.125, 0.165, 0.035), "skin", "ears", f, f"ear{sign}")
        s.ellipsoid(at + f @ vec(0, -0.01, 0.018), (0.088, 0.120, 0.028), "belly", "ears", f,
                    f"ear{sign}")
        tusk = head + f @ vec(sign * 0.075, -0.115, 0.10)
        s.tube(tusk, tusk + f @ vec(sign * 0.015, -0.03, 0.10), 0.026, 0.020, "bone", "head",
               f"tusk{sign}")
        s.tube(tusk + f @ vec(sign * 0.015, -0.03, 0.10), tusk + f @ vec(sign * 0.015, 0.03, 0.17),
               0.020,
               0.007, "bone", "head", f"tusk{sign}")
    raised = max(p["draw"], 0)
    at = head + f @ vec(0, -0.03, 0.13)
    swing = 0.035 * np.sin(p["sway"] / 7) + 0.03 * _stride(p)
    for i in range(10):  # the trunk hangs, and swings up to strike
        t = i / 9
        s.ellipsoid(at, (0.062 - 0.028 * t,) * 3, "skin", "nose", group="nose")
        a = np.radians(-72 + 34 * t + raised * (70 + 45 * t))
        at = at + f @ vec(swing * t * 0.4, 0.034 * np.sin(a), 0.034 * np.cos(a))
    thin_tail(s, p, mid + vec(0, deep * 0.3, -k.long), -0.16, 0.10, 0.018, "hair")


def _rat(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.058, 0.85)
    for sign in (-1, 1):
        s.ellipsoid(head + f @ vec(sign * 0.012, -0.085, 0.165), (0.012, 0.024, 0.010), "eye_white",
                    "face",
                    f, "teeth")
    wave = 0.07 * np.sin(p["sway"] / 6) + 0.05 * _stride(p)
    for t in np.linspace(0, 1, 13):  # bare and pink, along the floor
        s.ellipsoid(mid + vec(wave * np.sin(3.2 * t), -deep * 0.55 * min(1, 2 * t) + 0.02,
                              -k.long - 0.25 * t),
                    (0.024 - 0.012 * t,) * 3, "belly", "tail", group="tail")


def _deer(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.040, 0.080, -0.03)
        bend, top = low + f @ vec(sign * 0.085, 0.10, -0.03), low + f @ vec(sign * 0.095, 0.22, 0.01)
        s.tube(low, bend, 0.018, 0.015, "bone", "horns", f"antler{sign}")
        s.tube(bend, top, 0.015, 0.008, "bone", "horns", f"antler{sign}")
        s.tube(bend, bend + f @ vec(sign * 0.075, 0.06, 0.02), 0.014, 0.008, "bone", "horns",
               f"antler{sign}")
        ear = head + f @ vec(sign * 0.070, 0.050, -0.04)
        s.tube(ear, ear + f @ vec(sign * 0.095, 0.020, -0.01), 0.034, 0.012, "skin", "head",
               f"ear{sign}")
    s.ellipsoid(mid + vec(0, -deep * 0.35, 0), (wide * 0.92, deep * 0.72, k.long * 1.02), "belly",
                "body",
                group="trunk")
    s.ellipsoid(mid + vec(0, deep * 0.35, -k.long * 1.12), (0.040, 0.058, 0.040), "belly", "tail")
    for x, z in ((0.55, 0.3), (0.6, -0.25), (0.35, -0.65), (0.3, 0.05)):  # the spots of its back
        for sign in (-1, 1):
            s.ellipsoid(mid + vec(sign * wide * x, deep * 0.72, k.long * z), (0.022, 0.020, 0.022),
                        "belly",
                        "body", group="trunk")


def _camel(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    for z in (-0.12, 0.10):
        s.ellipsoid(mid + vec(0, deep * 1.05, z), (0.088, 0.115, 0.088), "skin", "body",
                    group=f"hump{z}")
        s.ellipsoid(mid + vec(0, deep * 1.05 + 0.075, z), (0.052, 0.050, 0.052), "hair", "body",
                    group=f"tuft{z}")
    round_ears(s, head, f, k, 0.028, 0.85)
    thin_tail(s, p, mid + vec(0, deep * 0.2, -k.long), -0.18, 0.09, 0.018, "hair")


def _dog(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    flop = 0.012 * np.sin(p["sway"] / 5) + 0.02 * abs(_stride(p))
    for sign in (-1, 1):  # ears that hang
        low = head + f @ vec(sign * 0.088, 0.070, -0.015)
        s.tube(low, low + f @ vec(sign * (0.050 + flop), -0.120, 0.012), 0.046, 0.032, "hair", "head",
               f"ear{sign}")
    s.ellipsoid(mid + vec(0, deep * 0.35, -k.long * 0.25), (wide * 0.88, deep * 0.80, k.long * 0.46),
                "hair", "body", group="trunk")
    s.ellipsoid(mid + vec(0, -deep * 0.10, k.long * 0.95), (wide * 0.70, deep * 0.72, 0.070), "belly",
                "body", group="trunk")
    neck = mid + (head - mid) * 0.72
    s.ellipsoid(neck + vec(0, 0.0, 0.02), (0.100, 0.030, 0.098), "scarf", "collar", f, "collar")
    s.ellipsoid(neck + f @ vec(0, -0.040, 0.110), (0.022,) * 3, "gold", "collar", group="tag")
    wag = 0.09 * np.sin(p["sway"] / 2.5) * (1 - _dead(p))
    root = mid + vec(0, deep * 0.45, -k.long * 1.05)
    s.tube(root, root + vec(wag, 0.150, -0.090), 0.036, 0.018, "skin", "tail", "tail")


def _squirrel(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
              deep: float) -> None:
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.058, 0.080, -0.01)
        s.tube(low, low + f @ vec(sign * 0.020, 0.075, 0), 0.034, 0.008, "skin", "head", f"ear{sign}")
    s.ellipsoid(mid + vec(0, -deep * 0.25, k.long * 0.6), (wide * 0.72, deep * 0.80, 0.075), "belly",
                "body", group="trunk")
    sway = 0.035 * np.sin(p["sway"] / 6) + 0.02 * _stride(p)
    for t in np.linspace(0, 1, 15):  # a plume as big as the body, curled over the back
        a = np.radians(-150 + 215 * t)
        at = mid + vec(sway * t, 0.190 + 0.155 * np.sin(a), -k.long - 0.080 + 0.105 * np.cos(a) * (
            1 if t > 0.5 else 0.6))
        r = 0.045 + 0.052 * np.sin(np.pi * min(1, 0.15 + 0.8 * t))
        s.ellipsoid(at, (r * 0.92, r, r), "hair", "tail", group="tail")


FEATURES = {"dog": _dog, "squirrel": _squirrel, "camel": _camel, "bear": _bear, "cat": _cat,
             "lion": _lion, "tiger": _tiger,
             "elephant": _elephant,
             "rat": _rat, "deer": _deer}


def _hop(p: Pose) -> float:
    """How far into a leap it is, from 0 to 1: hoppers have no steps."""
    return abs(_stride(p)) * (1 - _dead(p))


def _rabbit(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, up = b_bulk(spec), _hop(p)
    c = vec(0, 0.17 + p["bob"] + 0.12 * up, -0.03)
    stretch = 1 + 0.30 * up
    s.ellipsoid(c, (0.150 * bulk, 0.150 * bulk, 0.175 * stretch), "skin", "body", rot_x(-18), "trunk")
    s.ellipsoid(c + vec(0, -0.01, -0.185 * stretch), (0.066, 0.066, 0.058), "belly", "tail")
    nod = rot_x(p["head"] * 0.6 + p["lean"] * 0.5)
    head = c + vec(0, 0.165, 0.135 + 0.05 * up)
    s.ellipsoid(head, (0.130, 0.118, 0.122), "skin", "head", nod, "skull")
    s.ellipsoid(head + nod @ vec(0, -0.045, 0.092), (0.068, 0.048, 0.050), "belly", "head", nod,
                "muzzle")
    s.ellipsoid(head + nod @ vec(0, -0.022, 0.142), (0.022, 0.016, 0.014), "blush", "face", nod,
                "muzzle")
    fold = 0.10 * up + 0.015 * np.sin(p["sway"] / 6)
    for sign in (-1, 1):
        low = head + nod @ vec(sign * 0.055, 0.085, -0.02)
        tip = low + nod @ vec(sign * 0.045, 0.235 - fold * 0.8, -0.03 - fold * 1.4)
        s.tube(low, tip, 0.046, 0.030, "skin", "ears", f"ear{sign}", flat=0.6, rot=nod)
        s.tube(low + nod @ vec(0, 0.03, 0.022), tip + nod @ vec(0, -0.03, 0.018), 0.024, 0.014, "blush",
               "ears", f"ear{sign}")
        s.ellipsoid(vec(sign * 0.105, 0.045 + p["bob"] + 0.07 * up, -0.02 - 0.17 * up),
                    (0.054, 0.046, 0.115), "skin", f"leg{sign}", rot_x(40 * up), f"foot{sign}")
        s.ellipsoid(c + vec(sign * 0.070, -0.125 + 0.05 * up, 0.125 + 0.10 * up), (0.040, 0.052, 0.048),
                    "belly", f"arm{sign}", group=f"paw{sign}")
    _creature_eyes(s, head, nod, (0.132, 0.120, 0.124), p, 0.024, 0.044, 42, 12)
    return _end(s, p, head, c, tip=-84)


def _frog(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, up = b_bulk(spec), _hop(p)
    strike = max(p["draw"], 0)
    c = vec(0, 0.14 + p["bob"] + 0.16 * up, 0)
    f = rot_x(-14 - 12 * up)
    s.ellipsoid(c, (0.205 * bulk, 0.130, 0.195), "skin", "body", f, "trunk")
    puff = 1 + 0.10 * np.sin(p["sway"] / 5) + 0.12 * p["squash"]
    s.ellipsoid(c + f @ vec(0, -0.040, 0.050), (0.175 * bulk * puff, 0.098 * puff, 0.160 * puff),
                "belly", "body", f,
                "chin")
    head = c + f @ vec(0, 0.085, 0.115)
    s.ellipsoid(head, (0.168, 0.085, 0.110), "skin", "head", f, "skull")
    s.ellipsoid(head + f @ vec(0, -0.040, 0.025), (0.164, 0.014 + 0.05 * strike, 0.098), "gape",
                "face", f,
                "mouth")
    if strike > 0.3 and not _dead(p):  # the tongue
        s.tube(head + f @ vec(0, -0.04, 0.08), head + f @ vec(0, -0.02, 0.08 + 0.30 * strike), 0.022,
               0.018,
               "blush", "flash", "tongue")
        s.ellipsoid(head + f @ vec(0, -0.02, 0.08 + 0.30 * strike), (0.036,) * 3, "blush", "flash",
                    group="tongue")
    for sign in (-1, 1):
        eye = head + f @ vec(sign * 0.095, 0.075, 0.015)
        s.ellipsoid(eye, (0.060, 0.060, 0.055), "skin", "head", f, f"brow{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(eye + f @ vec(sign * 0.012, 0.010, 0.030), (0.043, 0.044, 0.034), "eye_white",
                        "face",
                        f, f"brow{sign}")
            s.ellipsoid(eye + f @ vec(sign * 0.012, 0.010, 0.056), (0.024, 0.032, 0.014), "eye",
                        "face", f,
                        f"brow{sign}")
        hip = c + f @ vec(sign * 0.155, -0.02, -0.10)
        knee = hip + vec(sign * 0.085, 0.045 - 0.10 * up, 0.08 - 0.16 * up)
        foot = vec(sign * 0.225, 0.028 + p["bob"] + 0.05 * up, 0.02 - 0.32 * up)
        s.tube(hip, knee, 0.066, 0.050, "skin", f"leg{sign}", f"thigh{sign}")
        s.tube(knee, foot, 0.044, 0.030, "skin", f"leg{sign}", f"shin{sign}")
        s.ellipsoid(foot + vec(sign * 0.01, -0.006, 0.045), (0.055, 0.020, 0.070), "hair", f"leg{sign}",
                    group=f"foot{sign}")
        hand = c + vec(sign * 0.150, -0.105, 0.155 + 0.06 * up)
        s.tube(c + f @ vec(sign * 0.13, -0.03, 0.10), hand, 0.036, 0.028, "skin", f"arm{sign}",
               f"arm{sign}")
        s.ellipsoid(hand + vec(0, 0, 0.02), (0.042, 0.020, 0.044), "hair", f"arm{sign}",
                    group=f"hand{sign}")
        for z in (-0.10, 0.0):
            s.ellipsoid(c + f @ vec(sign * 0.085, 0.108 - abs(z) * 0.22, z), (0.034, 0.022, 0.034),
                        "hair",
                        "body", f, "trunk")
    return _end(s, p, head, c, tip=180)


def _penguin(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, step = b_bulk(spec), _stride(p)
    roll = np.eye(3)
    a = np.radians(9 * step)  # it waddles
    roll[0, 0], roll[0, 1], roll[1, 0], roll[1, 1] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
    f = roll @ rot_x(p["lean"] * 0.8)
    base = vec(0, 0.05 + p["bob"], 0)
    c = base + f @ vec(0, 0.235, 0)
    s.ellipsoid(c, (0.180 * bulk, 0.225, 0.170 * bulk), "skin", "body", f, "trunk")
    s.ellipsoid(c + f @ vec(0, -0.020, 0.055), (0.145 * bulk, 0.190, 0.130 * bulk), "belly", "body", f,
                "bib")
    nod = f @ rot_x(p["head"] * 0.6)
    head = c + f @ vec(0, 0.285, 0.015)
    s.ellipsoid(head, (0.145, 0.135, 0.135), "skin", "head", nod, "skull")
    for sign in (-1, 1):
        s.ellipsoid(head + nod @ vec(sign * 0.052, -0.012, 0.070), (0.070, 0.082, 0.072), "belly",
                    "head",
                    nod, "mask")
        raised = 14 + 26 * abs(step) + 70 * max(p["draw"], 0) + 60 * _dead(p)
        r = np.radians(raised)
        shoulder = c + f @ vec(sign * 0.160 * bulk, 0.115, 0)
        s.tube(shoulder, shoulder + f @ vec(sign * 0.225 * np.sin(r), -0.225 * np.cos(r), 0.02), 0.050,
               0.022, "skin", f"wing{sign}", f"wing{sign}")
        s.ellipsoid(vec(sign * 0.085, 0.030 + p["bob"] + 0.05 * max(sign * step, 0),
                        0.055 + sign * step * 0.07),
                    (0.062, 0.028, 0.085), "gold", f"leg{sign}", group=f"foot{sign}")
    s.tube(head + nod @ vec(0, -0.030, 0.115), head + nod @ vec(0, -0.040, 0.205), 0.034, 0.010, "gold",
           "face", "beak")
    _creature_eyes(s, head, nod, (0.148, 0.137, 0.142), p, 0.022, 0.034, 30, 10)
    return _end(s, p, head, c, tip=-84)


BEASTS: dict[str, Builder] = {
    **{kind: walker(kind) for kind in SHAPES}, "rabbit": _rabbit, "frog": _frog, "penguin": _penguin,
}
