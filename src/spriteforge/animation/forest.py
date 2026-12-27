"""Animals of the woods and the fields: small walkers, two lizards, an ostrich and a dragonfly."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.beasts import FEATURES, Shape, round_ears, walker
from spriteforge.animation.creatures import _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]

SHAPES = {
    "armadillo": Shape(0.20, 0.140, 0.125, 0.07, 0.036, (0.074, 0.072, 0.090), (0.01, 0.21),
                       (0.14, 0.044), (0.018, 0.028, 44)),
    "raccoon": Shape(0.18, 0.125, 0.120, 0.11, 0.040, (0.134, 0.114, 0.112), (0.13, 0.16),
                     (0.11, 0.050)),
    "skunk": Shape(0.17, 0.112, 0.108, 0.09, 0.036, (0.104, 0.096, 0.100), (0.10, 0.16), (0.11, 0.046)),
    "otter": Shape(0.21, 0.108, 0.104, 0.10, 0.042, (0.112, 0.096, 0.104), (0.11, 0.17), (0.09, 0.064)),
    "koala": Shape(0.14, 0.138, 0.138, 0.10, 0.054, (0.158, 0.142, 0.126), (0.15, 0.11), (0.0, 0.0),
                   (0.024, 0.034, 32)),
    "sloth": Shape(0.18, 0.128, 0.130, 0.13, 0.048, (0.124, 0.116, 0.104), (0.10, 0.17), (0.08, 0.050)),
    "anteater": Shape(0.23, 0.112, 0.128, 0.15, 0.050, (0.072, 0.072, 0.096), (0.02, 0.21), (0.0, 0.0),
                      (0.016, 0.024, 58)),
}


def _drift(p: Pose) -> float:
    return float(0.04 * np.sin(p["sway"] / 6) + 0.03 * _stride(p))


def _plume(s: Scene, p: Pose, root: Vec, rise: float, back: float, size: float,
           coat: Callable[[int], str], steps: int = 12) -> None:
    """A thick tail, held up or straight behind, thickest past its middle."""
    for i, t in enumerate(np.linspace(0, 1, steps)):
        r = size * (0.45 + 0.55 * float(np.sin(np.pi * min(0.10 + 0.80 * t, 1))))
        s.ellipsoid(root + vec(_drift(p) * 1.8 * t, rise * t ** 1.4, -back * float(np.sin(1.5 * t))),
                    (r, r, r), coat(i), "tail", group=f"tail{coat(i)}{i // 2}")


def _armadillo(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
               deep: float) -> None:
    for i, along in enumerate(np.linspace(-1.12, 0.98, 10)):  # the plates, with a dark seam each
        r = (1 - 0.42 * along * along) ** 0.5
        s.ellipsoid(mid + vec(0, deep * 0.16, k.long * along), (wide * 1.13 * r, deep * 1.10 * r, 0.034),
                    "hair" if i % 2 else "skin", "body", group=f"plate{i}")
    s.ellipsoid(head + f @ vec(0, 0.030, -0.010), (0.076, 0.060, 0.088), "hair", "head", f, "cap")
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.036, 0.060, -0.045)
        s.tube(low, low + f @ vec(sign * 0.022, 0.095, -0.015), 0.030, 0.016, "belly", "head",
               f"ear{sign}")
    root = mid + vec(0, -deep * 0.1, -k.long * 1.15)
    for i, t in enumerate(np.linspace(0, 1, 9)):
        s.ellipsoid(root + vec(_drift(p) * 1.6 * t, -0.07 * t, -0.24 * t), (0.040 - 0.026 * t,) * 3,
                    "hair" if i % 2 else "skin", "tail", group="tail")


def _light(s: Scene, p: Pose, at: Vec, f: Vec, sign: int) -> None:
    """The gleam of an eye that sits in dark fur."""
    if p["eyes"] > 0.5:
        s.ellipsoid(at + f @ vec(sign * 0.010, 0.010, 0.030), (0.016, 0.019, 0.014), "eye_white", "face",
                    f, f"patch{sign}")


def _raccoon(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
             deep: float) -> None:
    round_ears(s, head, f, k, 0.044, 0.74)
    for sign in (-1, 1):
        a = np.radians(sign * 36)
        at = head + f @ vec(k.head[0] * np.sin(a), 0.020, k.head[2] * np.cos(a))
        s.ellipsoid(at, (0.056, 0.036, 0.032), "hair", "face", f @ rot_z(sign * -18), f"patch{sign}")
        s.ellipsoid(at + f @ vec(0, 0.048, -0.016), (0.044, 0.018, 0.026), "belly", "face", f,
                    f"brow{sign}")
        _light(s, p, at, f, sign)
    for prim in s.prims:
        if prim.group.startswith("paw"):
            prim.material = "hair"
    _plume(s, p, mid + vec(0, deep * 0.35, -k.long * 1.0), 0.16, 0.24, 0.078,
           lambda i: "hair" if i // 2 % 2 else "skin")


def _skunk(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.032, 0.74)
    s.ellipsoid(head + f @ vec(0, 0.060, 0.036), (0.022, 0.044, 0.068), "belly", "head", f, "blaze")
    for sign in (-1, 1):
        a = np.radians(sign * 34)
        _light(s, p, head + f @ vec(k.head[0] * np.sin(a), 0.022, k.head[2] * np.cos(a)), f, sign)
    for t in np.linspace(-1, 1.1, 9):
        s.ellipsoid(mid + vec(0, deep * (0.86 - 0.16 * t * t), k.long * t), (0.048, 0.034, 0.044),
                    "belly", "body", group="stripe")
    for i, t in enumerate(np.linspace(0, 1, 13)):  # a plume over the back, white down its middle
        a = np.radians(-150 + 200 * t)
        at = mid + vec(_drift(p) * t, 0.200 + 0.165 * np.sin(a), -k.long - 0.070 + 0.090 * np.cos(a))
        r = 0.045 + 0.052 * float(np.sin(np.pi * min(1, 0.15 + 0.8 * t)))
        s.ellipsoid(at, (r, r, r), "skin", "tail", group="tail")
        if i > 2:
            s.ellipsoid(at + vec(0, 0.012, -r * 0.5), (r * 0.5, r * 0.9, r * 0.62), "belly", "tail",
                        group="tailstripe")


def _otter(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.026, 0.82)
    for t in np.linspace(-0.7, 1.05, 7):
        s.ellipsoid(mid + vec(0, -deep * 0.28, k.long * t), (wide * 0.86, deep * 0.78, 0.060), "belly",
                    "body", group="under")
    s.ellipsoid((mid + head) / 2 + vec(0, 0.0, 0.085), (0.072, 0.085, 0.060), "belly", "body",
                group="under")
    root = mid + vec(0, 0, -k.long)
    for t in np.linspace(0, 1, 11):  # as thick as the body where it starts
        s.ellipsoid(root + vec(_drift(p) * 2 * t, -0.05 * t, -0.29 * t), (0.078 * (1 - t) + 0.018,) * 3,
                    "skin", "tail", group="tail")


def _koala(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    for sign in (-1, 1):
        ear = head + f @ vec(sign * 0.160, 0.075, -0.02)
        s.ellipsoid(ear, (0.080, 0.082, 0.042), "skin", "head", f, f"ear{sign}")
        s.ellipsoid(ear + f @ vec(sign * 0.004, -0.008, 0.026), (0.050, 0.054, 0.028), "belly", "head",
                    f, f"ear{sign}")
    s.ellipsoid(head + f @ vec(0, -0.070, 0.060), (0.092, 0.056, 0.076), "belly", "head", f, "skull")
    s.ellipsoid(head + f @ vec(0, -0.014, 0.128), (0.038, 0.056, 0.030), "hair", "face", f, "nose")
    s.ellipsoid(mid + vec(0, -0.01, k.long * 0.95), (wide * 0.72, deep * 0.78, 0.066), "belly", "body",
                group="bib")


def _sloth(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    s.ellipsoid(head + f @ vec(0, -0.006, 0.038), (0.104, 0.092, 0.080), "belly", "head", f, "mask")
    for sign in (-1, 1):
        a = np.radians(sign * 36)
        at = head + f @ vec(k.head[0] * 0.98 * np.sin(a), 0.012, k.head[2] * 1.10 * np.cos(a))
        s.ellipsoid(at, (0.050, 0.026, 0.030), "hair", "face", f @ rot_z(sign * -28), f"patch{sign}")
        _light(s, p, at, f, sign)
    for x, drop in ((-0.07, 0.05), (0.0, 0.075), (0.07, 0.05)):  # a shaggy fringe
        root = head + f @ vec(x, 0.105, 0.030)
        s.tube(root, root + f @ vec(x * 0.3, -drop, 0.066), 0.034, 0.010, "skin", "head", f"lock{x}")
    for paw in [q for q in s.prims if q.group.startswith("paw")]:
        for x in (-0.026, 0.0, 0.026):  # the hooks that it hangs from
            low = paw.center + vec(x, 0.0, 0.040)
            s.tube(low, low + vec(0, -0.014, 0.078), 0.014, 0.006, "bone", paw.layer,
                   f"claw{paw.group}{x}")


def _anteater(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
              deep: float) -> None:
    round_ears(s, head, f, k, 0.024, 0.80)
    for i, t in enumerate(np.linspace(0, 1, 9)):  # one long bent snout
        s.ellipsoid(head + f @ vec(0, -0.012 - 0.085 * t * t, 0.060 + 0.200 * t),
                    (0.052 - 0.028 * t,) * 3, "skin", "head", group="snout")
        if i == 8:
            s.ellipsoid(head + f @ vec(0, -0.092, 0.282), (0.020, 0.018, 0.014), "eye", "face", f,
                        "nose")
    if p["draw"] > 0.3:
        tip = head + f @ vec(0, -0.102, 0.280)
        s.tube(tip, tip + f @ vec(0, -0.030, 0.060 * p["draw"]), 0.012, 0.009, "gape", "face", "tongue")
    for sign in (-1, 1):  # the dark sash with a pale edge
        for t in np.linspace(0, 1, 9):
            at = mid + vec(sign * wide * (0.98 - 0.12 * t), deep * (-0.55 + 1.15 * t),
                           k.long * (0.95 - 1.25 * t))
            s.ellipsoid(at, (0.024, 0.044 - 0.022 * t, 0.044 - 0.022 * t), "hair", "body",
                        group=f"sash{sign}")
            s.ellipsoid(at + vec(-sign * 0.006, 0.036 - 0.016 * t, 0.018), (0.020, 0.018, 0.022),
                        "belly", "body", group=f"edge{sign}")
    root = mid + vec(0, deep * 0.2, -k.long * 0.95)
    for i, t in enumerate(np.linspace(0, 1, 11)):  # a tail like a broom
        r = 0.05 + 0.085 * float(np.sin(np.pi * min(0.10 + 0.72 * t, 1)))
        s.ellipsoid(root + vec(_drift(p) * 1.6 * t, 0.05 * np.sin(2.6 * t) - 0.06 * t, -0.32 * t),
                    (r * 0.62, r, 0.050), "hair", "tail", group=f"tail{i // 3}")


# --- lizards ----------------------------------------------------------------------------------------
def _lizard(chameleon: bool) -> Builder:
    """A lizard close to the ground, or a chameleon with a coiled tail and a long tongue."""

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
        wave = 0.05 * _stride(p) + 0.02 * np.sin(p["sway"] / 7)
        tall = 0.20 if chameleon else 0.115
        mid = vec(0, tall + p["bob"], 0)
        for i, t in enumerate(np.linspace(-1, 1, 9)):
            r = (0.118 - 0.040 * t * t) * bulk
            deep, wide = (r * 1.15, r * 0.80) if chameleon else (r * 0.76, r * 0.98)
            at = mid + vec(wave * np.sin(2 * t), 0.03 * (1 - t * t) if chameleon else 0, 0.18 * t)
            s.ellipsoid(at, (wide, deep, 0.055), "hair" if i % 3 == 1 else "skin", "body",
                        group=f"band{i % 3 == 1}")
            s.ellipsoid(at - vec(0, deep * 0.34, 0), (wide * 0.88, deep * 0.74, 0.055), "belly", "body",
                        group="under")
            low = at + vec(0, deep * 0.90, 0)  # the crest along the back
            s.tube(low, low + vec(0, 0.052 if not chameleon else 0.034, -0.022), 0.022, 0.005, "gold",
                   "body", f"crest{i}")
        root = mid + vec(-wave, 0, -0.19)
        for i, t in enumerate(np.linspace(0, 1, 18 if chameleon else 14)):
            r = 0.062 * (1 - t) + 0.016
            if chameleon:  # a spiral that hangs behind
                a, out = 4.6 * np.pi * t ** 0.8, 0.105 * (1 - 0.72 * t)
                at = root + vec(wave * t, -out * (1 - np.cos(a)) * 0.9, -0.055 - 0.10 * min(1, 3 * t)
                                - out * np.sin(a) * 0.6)
            else:
                at = root + vec(-wave * 3.4 * np.sin(2.6 * t), -0.055 * t, -0.40 * t)
            s.ellipsoid(at, (r, r, r), "hair" if i % 4 == 3 else "skin", "tail", group="tail")
        for index, (z, sign, phase) in enumerate(((0.12, -1, "r"), (0.12, 1, "l"), (-0.13, -1, "l"),
                                                  (-0.13, 1, "r"))):
            step = p[f"leg_{phase}"] / 60
            hip = mid + vec(sign * 0.075 * bulk, -0.02, z)
            foot = vec(sign * (0.115 if chameleon else 0.185) * bulk, 0.022 + 0.03 * max(step, 0),
                       z + 0.03 + 0.09 * step)
            knee = (hip + foot) / 2 + vec(sign * 0.045, 0.035, 0)
            s.tube(hip, knee, 0.038, 0.028, "skin", f"leg_{index}")
            s.tube(knee, foot, 0.028, 0.022, "skin", f"leg_{index}")
            s.ellipsoid(foot + vec(0, 0, 0.022), (0.038, 0.016, 0.040), "skin", f"leg_{index}",
                        group=f"foot{index}")
        f = rot_x(p["head"] * 0.5 - 12 * strike)
        head = mid + vec(wave, 0.05 if chameleon else 0.055, 0.265 + 0.03 * strike)
        s.tube(mid + vec(wave * 0.8, 0.01, 0.15), head, 0.072, 0.070, "skin", "body", "neck")
        s.ellipsoid(head, (0.090, 0.074, 0.098), "skin", "head", f, "skull")
        s.ellipsoid(head + f @ vec(0, -0.006, 0.072), (0.064, 0.050, 0.070), "skin", "head", f, "skull")
        s.ellipsoid(head + f @ vec(0, -0.040, 0.044), (0.066, 0.036, 0.088), "belly", "head", f, "jaw")
        if chameleon:
            s.tube(head + f @ vec(0, 0.02, 0), head + f @ vec(0, 0.110, -0.100), 0.072, 0.020, "skin",
                   "head", "casque")
            for sign in (-1, 1):  # eyes on turrets
                eye = head + f @ vec(sign * 0.082, 0.026, 0.040)
                s.ellipsoid(eye, (0.040, 0.044, 0.044), "gold", "head", f, f"turret{sign}")
                if p["eyes"] > 0.5:
                    s.ellipsoid(eye + f @ vec(sign * 0.024, 0.0, 0.026), (0.018, 0.022, 0.020), "eye",
                                "face", f, f"turret{sign}")
        else:
            _creature_eyes(s, head, f, (0.092, 0.076, 0.100), p, 0.024, 0.030, 52, 28)
        if strike > 0.25 and not down:
            tip = head + f @ vec(0, -0.018, 0.13)
            end = tip + f @ vec(0, 0, (0.20 if chameleon else 0.08) * strike)
            s.tube(tip, end, 0.014, 0.014, "gape", "face", "tongue")
            s.ellipsoid(end, (0.026,) * 3 if chameleon else (0.016,) * 3, "gape", "face", group="tongue")
        return _end(s, p, head, mid, tip=180 if not chameleon else -84)

    return build


def _ostrich(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.36 + p["bob"], -0.03)
    f = rot_x(0.6 * p["lean"] - 6)
    s.ellipsoid(c, (0.150 * bulk, 0.138, 0.195), "skin", "body", f, "trunk")
    for i, x in enumerate((-0.07, 0.0, 0.07)):  # white plumes behind
        low = c + f @ vec(x, 0.045, -0.160)
        s.tube(low, low + f @ vec(x * 0.9 + _drift(p), 0.030 + 0.02 * (i == 1), -0.100), 0.054, 0.034,
               "belly", "tail", f"plume{i}")
    for sign in (-1, 1):
        flap = rot_z(sign * (6 + 0.7 * abs(p["wing"]) * strike)) @ f
        s.ellipsoid(c + f @ vec(sign * 0.128 * bulk, 0.012, -0.02), (0.036, 0.094, 0.150), "skin",
                    f"wing{sign}", flap, f"wing{sign}")
        s.ellipsoid(c + f @ vec(sign * 0.132 * bulk, -0.036, -0.115), (0.036, 0.050, 0.070), "belly",
                    f"wing{sign}", flap, f"tip{sign}")
    base = c + f @ vec(0, 0.055, 0.140)
    ahead = 0.085 + 0.13 * strike
    for t in np.linspace(0, 1, 14):  # a bare neck, almost straight
        at = base + vec(0, (0.275 - 0.07 * strike) * t, 0.040 * np.sin(np.pi * t) + ahead * t * t)
        s.ellipsoid(at, (0.042 - 0.010 * t,) * 3, "hair", "body", group="neck")
    s.ellipsoid(base, (0.070, 0.036, 0.062), "belly", "body", group="ruff")
    head = base + vec(0, 0.295 - 0.07 * strike, ahead + 0.012)
    nod = rot_x(p["head"] * 0.5)
    s.ellipsoid(head, (0.060, 0.052, 0.068), "hair", "head", nod, "skull")
    s.tube(head + nod @ vec(0, -0.010, 0.045), head + nod @ vec(0, -0.022, 0.130), 0.036, 0.018, "gold",
           "face", "beak", flat=0.6, rot=nod)
    _creature_eyes(s, head, nod, (0.062, 0.054, 0.070), p, 0.020, 0.026, 48, 22)
    for side, sign in (("r", -1), ("l", 1)):
        swing = np.radians(p[f"leg_{side}"]) * (1 - down)
        hip = c + vec(sign * 0.072, -0.075, 0)
        fold = max(p[f"knee_{side}"], 0) / 60
        knee = hip + vec(0, -0.120 * np.cos(swing), 0.130 * np.sin(swing) + 0.01)
        foot = vec(knee[0], 0.020 + 0.09 * fold, knee[2] + 0.10 * np.sin(swing) - 0.07 * fold)
        s.tube(hip, knee, 0.056, 0.028, "hair", f"leg{sign}", f"leg{sign}")
        s.tube(knee, foot, 0.024, 0.020, "hair", f"leg{sign}", f"leg{sign}")
        for x in (-0.018, 0.020):
            s.ellipsoid(foot + vec(x, -0.004, 0.032), (0.020, 0.016, 0.046), "gold", f"leg{sign}",
                        group=f"foot{sign}")
    return _end(s, p, head, c, tip=-88)


def _dragonfly(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.36 * (1 - 0.8 * down) + p["bob"], 0.08)
    f = rot_x(8 + 0.5 * p["lean"] + 12 * strike)
    s.ellipsoid(c, (0.076 * bulk, 0.078, 0.098), "skin", "body", f, "chest")
    curl = 0.05 * np.sin(p["sway"] / 6)
    for i, t in enumerate(np.linspace(0, 1, 12)):  # a needle of a body
        at = c + f @ vec(curl * t, 0.02 * np.sin(3 * t) - 0.10 * strike * t * t, -0.08 - 0.36 * t)
        r = 0.040 - 0.016 * np.sin(np.pi * min(1.6 * t, 1)) if t < 0.85 else 0.034
        s.ellipsoid(at, (r, r, 0.026), "hair" if i % 3 == 2 else "skin", "tail", f, f"ring{i % 3 == 2}")
    head = c + f @ vec(0, 0.020, 0.120)
    s.ellipsoid(head, (0.066, 0.060, 0.056), "hair", "head", f, "skull")
    for sign in (-1, 1):  # eyes as big as its head
        eye = head + f @ vec(sign * 0.052, 0.022, 0.026)
        s.ellipsoid(eye, (0.054, 0.058, 0.054), "eye", "head", f, f"eye{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(eye + f @ vec(sign * 0.012, 0.026, 0.036), (0.016, 0.018, 0.016), "eye_white",
                        "face", f, f"eye{sign}")
        for i, z in enumerate((0.05, 0.0, -0.05)):
            s.tube(c + f @ vec(sign * 0.030, -0.05, z), c + f @ vec(sign * 0.075, -0.13, z + 0.03),
                   0.014, 0.008, "hair", f"leg{sign}{i}")
        for back, sweep, long in ((0.030, 16, 0.185), (-0.050, -14, 0.170)):  # two pairs of wings
            beat = (6 + 0.45 * p["wing"] * (1 if back > 0 else -1)) * (1 - down)
            turn = f @ rot_z(sign * beat) @ rot_y(-sign * sweep)
            at = c + f @ vec(sign * 0.03, 0.062, back) + turn @ vec(sign * long, 0, 0)
            s.ellipsoid(at, (long, 0.011, 0.046), "wing", f"wing{sign}{back}", turn, f"wing{back}")
            s.ellipsoid(at + turn @ vec(sign * long * 0.78, 0.008, 0.014), (0.024, 0.010, 0.014), "hair",
                        f"wing{sign}{back}", turn, f"mark{back}")
    return _end(s, p, head, c, tip=180)


FEATURES.update({"armadillo": _armadillo, "raccoon": _raccoon, "skunk": _skunk, "otter": _otter,
                 "koala": _koala, "sloth": _sloth, "anteater": _anteater})
FOREST: dict[str, Builder] = {
    **{kind: walker(kind, shape) for kind, shape in SHAPES.items()},
    "lizard": _lizard(False), "chameleon": _lizard(True), "ostrich": _ostrich, "dragonfly": _dragonfly,
}
