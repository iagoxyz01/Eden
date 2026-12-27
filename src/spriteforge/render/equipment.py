"""Weapons and off-hand items. Local -y points from the grip towards the business end."""

from __future__ import annotations

import itertools
from itertools import pairwise

import numpy as np

from spriteforge.render.held import HELD
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

GUNS = frozenset({"pistol", "rifle", "flamethrower", "bazooka", "arm_cannon", "hose",
                  "crossbow"})
ONE_HANDED_GUNS = frozenset({"pistol", "arm_cannon"})
BOWS = frozenset({"bow", "slingshot"})  # held up by the left hand and pulled by the right one
WEAPON_REACH = {"whip": 0.53, "rolling_pin": 0.40,
                "arm_cannon": 0.13, "crossbow": 0.34, "arm_blade": 0.42,
                "nunchaku": 0.40, "frying_pan": 0.38,
                "hose": 0.26, "hockey_stick": 0.52,
                "pistol": 0.17, "rifle": 0.40, "flamethrower": 0.36, "bazooka": 0.40, "chainsaw": 0.40,
                "halberd": 0.56, "racket": 0.46,
                "greatsword": 0.62, "trident": 0.56, "katana": 0.50,
                "fishing_rod": 0.46, "scepter": 0.30,
                "golf_club": 0.50, "bat": 0.44,
                "pipe": 0.40, "wrench": 0.34, "crowbar": 0.40, "bottle": 0.24}


def add_flash(s: Scene, tip: Vec, ahead: Vec, up: Vec, size: float) -> None:
    """A muzzle flash: a long tongue, two short ones and a white-hot heart."""
    for side, long in ((0.0, 2.1), (0.85, 1.15), (-0.85, 1.15)):
        reach = ahead + up * side
        reach = reach / np.linalg.norm(reach) * size * long
        s.tube(tip, tip + reach, size * 0.42, 0.008, "flame", "flash", "flash")
        s.tube(tip, tip + reach * 0.62, size * 0.27, 0.006, "flame_core", "flash", "flash")
    s.ellipsoid(tip, (size * 0.45,) * 3, "flame_core", "flash", group="flash")


def add_fire(
    s: Scene, tip: Vec, ahead: Vec, up: Vec, size: float,
    mats: tuple[str, str] = ("flame", "flame_core"),
) -> None:
    """A jet of fire, or of water, that widens and breaks up into puffs."""
    for i in range(9):
        t = i / 8
        at = tip + ahead * size * (0.25 + 2.6 * t) + up * size * 0.45 * np.sin(i * 2.3) * t
        r = size * (0.30 + 0.62 * t) * (1 - 0.30 * (i == 8))
        s.ellipsoid(at, (r,) * 3, mats[0], "flash", group="flash")
        if i < 7:
            s.ellipsoid(at + up * r * 0.3, (r * 0.62,) * 3, mats[1], "flash", group="flash")


def add_crown(s: Scene, at: Vec, f: Vec, r: float) -> None:
    """A king's crown standing on ``at``."""
    for i in range(12):
        turn = f @ rot_y(i * 30)
        tall = 0.55 if i % 2 else 0.95
        s.ellipsoid(at + turn @ vec(0, r * tall * 0.5, r * 0.88), (r * 0.27, r * tall * 0.62, r * 0.13),
                    "gold", "headgear", turn, "crown")
    s.ellipsoid(at + f @ vec(0, r * 0.12, 0), (r * 1.04, r * 0.17, r * 1.04), "gold", "headgear", f,
                "ring")
    for side in (-38, 0, 38):
        d = f @ rot_y(side)
        s.ellipsoid(at + d @ vec(0, r * 0.14, r * 1.02), (r * 0.13, r * 0.13, r * 0.07), "cape",
                    "headgear", d, "jewel")


def add_weapon(
    s: Scene, kind: str, hand: Vec, f: Vec, draw: float = 0.0, string_hand: Vec | None = None,
    flash: float = 0.0, layer: str = "weapon",
) -> None:

    def at(x: float, y: float, z: float = 0.0) -> Vec:
        return hand + f @ vec(x, -y, z)

    def shaft(a: float, b: float, r: float = 0.019, mat: str = "wood") -> None:
        s.tube(at(0, a), at(0, b), r, r, mat, layer, "shaft")

    if kind in ("sword", "dagger"):
        length = 0.42 if kind == "sword" else 0.22
        width = 0.034 if kind == "sword" else 0.027
        shaft(-0.06, 0.05, 0.020, "leather")
        s.ellipsoid(at(0, -0.075), (0.026,) * 3, "gold", layer, f, "pommel")
        s.box(at(0, 0.05), (0.085 if kind == "sword" else 0.055, 0.018, 0.026), "gold", layer, f,
              "guard")
        # Two mirrored bevels give the blade a lit and a shaded edge from any angle.
        for sign in (-1, 1):
            s.box(at(sign * width * 0.45, 0.06 + length * 0.45), (width * 0.55, length * 0.45, 0.012),
                  "metal", layer, f @ rot_y(sign * 38), "blade")
        s.tube(at(0, 0.06 + length * 0.86), at(0, 0.06 + length), width * 0.85, 0.006, "metal", layer,
               "blade", flat=0.5, rot=f)
    elif kind == "katana":
        shaft(-0.10, 0.05, 0.019, "leather")
        s.ellipsoid(at(0, 0.055), (0.045, 0.012, 0.045), "gold", layer, f, "guard")
        for a, b in itertools.pairwise(np.linspace(0, 1, 8)):  # one edge and a slight curve
            s.tube(at(0, 0.06 + 0.44 * a, 0.055 * a * a), at(0, 0.06 + 0.44 * b, 0.055 * b * b), 0.026,
                   0.026 if b < 1 else 0.006, "metal", layer, "blade", flat=0.5, rot=f)
    elif kind == "greatsword":
        shaft(-0.12, 0.06, 0.024, "leather")
        s.ellipsoid(at(0, -0.14), (0.034,) * 3, "gold", layer, f, "pommel")
        s.box(at(0, 0.07), (0.125, 0.024, 0.032), "gold", layer, f, "guard")
        for sign in (-1, 1):
            s.box(at(sign * 0.030, 0.33), (0.038, 0.25, 0.017), "metal", layer, f @ rot_y(sign * 34),
                  "blade")
        s.tube(at(0, 0.56), at(0, 0.68), 0.056, 0.006, "metal", layer, "blade", flat=0.5, rot=f)
    elif kind == "scythe":
        shaft(-0.30, 0.40, 0.020)
        for a, b in itertools.pairwise(np.linspace(0, 1, 9)):
            one, two = (at(0.36 * t, 0.40 + 0.05 * np.sin(np.pi * t * 0.6) - 0.20 * t * t) for t in (a,
                                                                                                     b))
            s.tube(one, two, 0.046 * (1 - a) + 0.008, 0.046 * (1 - b) + 0.006, "metal", layer, "blade",
                   flat=0.45, rot=f)
        s.ellipsoid(at(0, 0.39), (0.032, 0.040, 0.032), "gold", layer, f, "band")
    elif kind == "mace":
        shaft(-0.10, 0.26, 0.019, "leather")
        s.ellipsoid(at(0, 0.32), (0.072,) * 3, "metal", layer, f, "ball")
        for x, y, z in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0.7, 0.6, 0),
                        (-0.7, 0.6, 0), (0.7, -0.6, 0), (-0.7, -0.6, 0)):
            s.tube(at(0.06 * x, 0.32 + 0.06 * y, 0.06 * z), at(0.115 * x, 0.32 + 0.115 * y, 0.115 * z),
                   0.022, 0.005, "metal", layer, f"spike{x}{y}{z}")
    elif kind == "trident":
        shaft(-0.28, 0.40, 0.018, "gold")
        s.box(at(0, 0.41), (0.088, 0.018, 0.020), "metal", layer, f, "bar")
        for x, top in ((-0.08, 0.55), (0, 0.60), (0.08, 0.55)):
            s.tube(at(x, 0.41), at(x, top), 0.022, 0.006, "metal", layer, f"prong{x}")
    elif kind == "club":
        s.tube(at(0, -0.10), at(0, 0.34), 0.022, 0.066, "wood", layer, "shaft")
        s.ellipsoid(at(0, 0.35), (0.068, 0.045, 0.068), "wood", layer, f, "shaft")
        for i in range(9):
            a = np.radians(i * 137)
            s.ellipsoid(at(0.058 * np.sin(a), 0.16 + 0.022 * i, 0.058 * np.cos(a)), (0.018,) * 3, "bone",
                        layer, f, f"stud{i}")
    elif kind == "bat":
        s.ellipsoid(at(0, -0.12), (0.028, 0.012, 0.028), "wood", layer, f, "knob")
        s.tube(at(0, -0.11), at(0, 0.05), 0.017, 0.019, "leather", layer, "grip")
        s.tube(at(0, 0.05), at(0, 0.22), 0.020, 0.044, "wood", layer, "shaft")
        s.tube(at(0, 0.22), at(0, 0.42), 0.044, 0.046, "wood", layer, "shaft")
    elif kind == "hockey_stick":
        shaft(-0.20, 0.44, 0.017, "wood")
        shaft(-0.20, -0.10, 0.023, "outline")
        s.tube(at(0, 0.44), at(0.15, 0.485), 0.026, 0.024, "eye_white", layer, "blade", flat=0.6, rot=f)
    elif kind == "golf_club":
        s.tube(at(0, -0.10), at(0, 0.06), 0.020, 0.018, "leather", layer, "grip")
        shaft(0.06, 0.45, 0.012, "metal")
        s.tube(at(0, 0.45), at(0.085, 0.475, 0.02), 0.028, 0.034, "gunmetal", layer, "head")
    elif kind == "pipe":
        shaft(-0.12, 0.36, 0.024, "metal")
        s.tube(at(0, 0.34), at(0.075, 0.37), 0.030, 0.030, "metal", layer, "elbow")
        s.tube(at(0, 0.27), at(0, 0.32), 0.034, 0.034, "gunmetal", layer, "joint")
    elif kind == "wrench":
        shaft(-0.12, 0.22, 0.023, "metal")
        s.box(at(0, 0.24), (0.062, 0.034, 0.024), "metal", layer, f, "jaw")
        for sign in (-1, 1):
            s.box(at(sign * 0.048, 0.30), (0.020, 0.046, 0.024), "metal", layer, f, "jaw")
        s.box(at(0, 0.18), (0.034, 0.018, 0.030), "gunmetal", layer, f, "screw")
    elif kind == "crowbar":
        shaft(-0.12, 0.32, 0.019, "cape")
        s.tube(at(0, 0.32), at(0.055, 0.39), 0.020, 0.020, "cape", layer, "shaft")
        s.tube(at(0.055, 0.39), at(0.115, 0.35), 0.020, 0.012, "metal", layer, "claw")
    elif kind == "bottle":
        s.tube(at(0, -0.08), at(0, 0.03), 0.018, 0.020, "shield", layer, "neck")
        s.tube(at(0, 0.03), at(0, 0.09), 0.020, 0.048, "shield", layer, "shaft")
        s.tube(at(0, 0.09), at(0, 0.17), 0.048, 0.048, "shield", layer, "shaft")
        for x, top in ((-0.036, 0.24), (0.0, 0.21), (0.036, 0.26)):  # the broken edge
            s.tube(at(x, 0.16), at(x, top), 0.018, 0.004, "shield", layer, f"shard{x}")
    elif kind == "axe":
        shaft(-0.12, 0.34)
        for t in np.linspace(0, 1, 6):
            s.ellipsoid(at(0.02 + 0.13 * t, 0.27), (0.024, 0.045 + 0.075 * t, 0.018), "metal", layer,
                        f, "blade", (0, 0.4, 0.6))
        s.ellipsoid(at(-0.04, 0.27), (0.045, 0.035, 0.022), "metal", layer, f, "blade")
    elif kind == "hammer":
        shaft(-0.10, 0.30)
        s.box(at(0, 0.32), (0.115, 0.062, 0.062), "metal", layer, f, "blade")
        s.box(at(0, 0.32), (0.035, 0.066, 0.066), "gold", layer, f, "band")
    elif kind == "pickaxe":
        shaft(-0.12, 0.32)
        for sign in (-1, 1):
            s.tube(at(0, 0.33), at(sign * 0.12, 0.30), 0.034, 0.028, "metal", layer, "blade")
            s.tube(at(sign * 0.12, 0.30), at(sign * 0.20, 0.23), 0.028, 0.007, "metal", layer,
                   "blade")
    elif kind == "spear":
        shaft(-0.28, 0.42, 0.017)
        s.tube(at(0, 0.42), at(0, 0.58), 0.045, 0.005, "metal", layer, "blade", flat=0.45, rot=f)
        s.ellipsoid(at(0, 0.41), (0.03, 0.022, 0.03), "cape", layer, f, "band")
    elif kind == "skull_staff":  # the light is in the eyes of a skull
        shaft(-0.30, 0.34, 0.021)
        s.ellipsoid(at(0, 0.415), (0.074, 0.070, 0.076), "bone", layer, f, "skull")
        s.box(at(0, 0.345, 0.030), (0.040, 0.022, 0.040), "bone", layer, f, "jaw")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.036, 0.415, 0.058), (0.026, 0.024, 0.024), "glow", layer, f, "eyes")
            s.tube(at(sign * 0.055, 0.46), at(sign * 0.105, 0.54), 0.020, 0.007, "bone", layer,
                   f"horn{sign}")
    elif kind == "staff":
        shaft(-0.30, 0.34, 0.021)
        s.ellipsoid(at(0, 0.42), (0.065,) * 3, "glow", layer, f, "orb")
        for sign in (-1, 1):
            s.tube(at(0, 0.32), at(sign * 0.075, 0.40), 0.022, 0.018, "wood", layer, "claw")
            s.tube(at(sign * 0.075, 0.40), at(sign * 0.055, 0.48), 0.018, 0.008, "wood", layer,
                   "claw")
    elif kind == "racket":
        shaft(-0.07, 0.14, 0.021, "leather")
        for a in np.linspace(0, 2 * np.pi, 26, endpoint=False):
            s.ellipsoid(at(0.100 * np.sin(a), 0.300 - 0.140 * np.cos(a)), (0.021,) * 3, "cape", layer,
                        group="hoop")
        for t in np.linspace(-0.8, 0.8, 5):
            side, half = 0.100 * t, 0.130 * (1 - t * t) ** 0.5
            s.tube(at(side, 0.300 - half), at(side, 0.300 + half), 0.007, 0.007, "eye_white", layer,
                   "strings")
            side, half = 0.130 * t, 0.094 * (1 - t * t) ** 0.5
            s.tube(at(-half, 0.300 + side), at(half, 0.300 + side), 0.007, 0.007, "eye_white", layer,
                   "strings")
    elif kind == "bazooka":
        tip = WEAPON_REACH[kind]
        s.tube(at(0, -0.24, 0.060), at(0, tip - 0.09, 0.060), 0.050, 0.050, "armyware", layer, "tube")
        s.tube(at(0, -0.24, 0.060), at(0, -0.30, 0.060), 0.050, 0.068, "gunmetal", layer, "bell")
        s.tube(at(0, tip - 0.12, 0.060), at(0, tip - 0.09, 0.060), 0.060, 0.060, "gunmetal", layer,
               "muzzle")
        s.tube(at(0, tip - 0.09, 0.060), at(0, tip, 0.060), 0.046, 0.008, "fuel", layer, "rocket")
        s.box(at(0, 0.0, -0.01), (0.020, 0.022, 0.045), "gunmetal", layer, f, "grip")
        if flash > 0.05:
            add_flash(s, at(0, tip, 0.060), f @ vec(0, -1, 0), f @ vec(0, 0, 1), 0.13 * flash)
            add_flash(s, at(0, -0.30, 0.060), f @ vec(0, 1, 0), f @ vec(0, 0, 1), 0.08 * flash)
    elif kind == "chainsaw":
        s.box(at(0, 0.055), (0.050, 0.070, 0.044), "fuel", layer, f, "motor")
        s.box(at(0.0, 0.03, 0.052), (0.014, 0.060, 0.012), "gunmetal", layer, f, "handle")
        s.box(at(0, 0.25), (0.040, 0.140, 0.012), "metal", layer, f, "bar")
        s.ellipsoid(at(0, 0.39), (0.040, 0.030, 0.012), "metal", layer, f, "bar")
        for i in range(7):
            for turn in (-1, 1):
                s.box(at(turn * 0.046, 0.14 + 0.040 * i), (0.010, 0.012, 0.016), "gunmetal", layer, f,
                      "chain")
    elif kind == "halberd":
        shaft(-0.34, 0.42, 0.020)
        s.tube(at(0, 0.44), at(0, 0.58), 0.030, 0.004, "metal", layer, "tip", flat=0.5, rot=f)
        for y in np.linspace(0.31, 0.45, 6):  # an axe on one side, a hook on the other
            s.box(at(0.030 + 0.034 * (1 - abs(y - 0.38) * 5), y), (0.050, 0.015, 0.011), "metal", layer,
                  f,
                  "blade")
        s.tube(at(-0.02, 0.38), at(-0.105, 0.35), 0.026, 0.006, "metal", layer, "hook")
        s.ellipsoid(at(0, 0.29), (0.032, 0.022, 0.032), "cape", layer, f, "tassel")
    elif kind == "flamethrower":
        tip = WEAPON_REACH[kind]
        s.tube(at(0, -0.06, 0.035), at(0, tip, 0.035), 0.030, 0.024, "gunmetal", layer, "barrel")
        s.tube(at(0, tip - 0.05, 0.035), at(0, tip, 0.035), 0.040, 0.046, "metal", layer, "nozzle")
        s.tube(at(0, -0.02, -0.040), at(0, 0.15, -0.040), 0.046, 0.046, "fuel", layer, "tank")
        s.box(at(0, 0.0, -0.01), (0.020, 0.022, 0.045), "gunmetal", layer, f, "grip")
        s.ellipsoid(at(0, tip + 0.015, 0.035), (0.020,) * 3, "flame_core", layer, group="pilot")
        if flash > 0.05:
            add_fire(s, at(0, tip, 0.035), f @ vec(0, -1, 0), f @ vec(0, 0, 1), 0.085 * flash)
    elif kind == "arm_cannon":  # it takes the place of the hand and swallows the forearm
        tip = WEAPON_REACH[kind]
        s.tube(at(0, -0.11), at(0, tip - 0.03), 0.052, 0.074, "armor", layer, "tube")
        s.tube(at(0, tip - 0.06), at(0, tip), 0.082, 0.082, "gunmetal", layer, "muzzle")
        s.ellipsoid(at(0, tip), (0.054, 0.020, 0.054), "glow", layer, f, "mouth")
        s.ellipsoid(at(0, -0.02), (0.070, 0.016, 0.070), "gold", layer, f, "ring")
        if flash > 0.05:
            add_flash(s, at(0, tip + 0.02), f @ vec(0, -1, 0), f @ vec(0, 0, 1), 0.10 * flash)
    elif kind == "nunchaku":  # two sticks, the second one swinging from a chain
        s.tube(at(0, -0.10), at(0, 0.13), 0.026, 0.024, "wood", layer, "stick")
        s.ellipsoid(at(0, 0.12), (0.030, 0.014, 0.030), "gold", layer, f, "cap")
        for i in range(4):
            s.ellipsoid(at(0.006 + 0.016 * i, 0.148 + 0.014 * i, 0.010 * i), (0.013,) * 3, "metal",
                        layer, f, "chain")
        s.tube(at(0.065, 0.205, 0.04), at(0.13, 0.40, 0.07), 0.024, 0.026, "wood", layer, "end")
        s.ellipsoid(at(0.068, 0.212, 0.042), (0.030, 0.018, 0.030), "gold", layer, f, "cap2")
    elif kind == "rolling_pin":
        shaft(-0.08, 0.42, 0.020)
        s.tube(at(0, 0.08), at(0, 0.35), 0.046, 0.046, "straw", layer, "roll")
    elif kind == "whip":
        shaft(-0.07, 0.11, 0.021, "leather")
        out = float(np.clip((draw - 0.3) / 0.7, 0, 1))
        if out > 0:  # it flies out, with a wave that dies at the hand
            line = [at(0, 0.11 + 0.42 * out * t, 0.055 * np.sin(6.5 * t + 0.6) * t * (1.6 - out))
                    for t in np.linspace(0, 1, 15)]
        else:  # rolled up under the fist
            low = hand + vec(0.02, -0.095, 0)
            line = [at(0, 0.11)] + [low + 0.075 * vec(0.25 * np.sin(a), np.cos(a), np.sin(a))
                                    for a in np.linspace(0.6, 4.2 * np.pi, 26)]
        for i, (near, far) in enumerate(pairwise(line)):
            thick = 0.019 - 0.009 * i / len(line)
            s.tube(near, far, thick, thick, "leather", layer, "lash")
    elif kind == "slingshot":  # the fork stands up from the fist, and the band goes to the other hand
        up = 1 if float((f @ vec(0, 1, 0))[1]) >= 0 else -1

        def fork(x: float, y: float, z: float = 0.0) -> Vec:
            return hand + f @ vec(x, up * y, z)

        s.tube(fork(0, -0.07), fork(0, 0.09), 0.024, 0.022, "wood", layer, "fork")
        ends = [fork(0.06 * side, 0.20, 0.055 * side) for side in (-1, 1)]
        pouch = fork(0, 0.13, -0.07)
        if draw > 0.5 and string_hand is not None:
            pouch = string_hand
        for end in ends:
            s.tube(fork(0, 0.08), end, 0.022, 0.020, "wood", layer, "fork")
            s.tube(end, pouch, 0.010, 0.010, "cape", layer, "band")
        s.ellipsoid(pouch, (0.030,) * 3, "outline", layer, group="pouch")
    elif kind == "frying_pan":
        shaft(-0.08, 0.17, 0.019, "leather")
        s.ellipsoid(at(0, 0.28), (0.112, 0.112, 0.030), "gunmetal", layer, f, "pan")
        s.ellipsoid(at(0, 0.28, 0.018), (0.086, 0.086, 0.022), "outline", layer, f, "inside")
    elif kind == "hose":
        tip = WEAPON_REACH[kind]
        s.tube(at(0, -0.02, 0.02), at(0, tip, 0.02), 0.030, 0.020, "gold", layer, "nozzle")
        s.tube(at(0, tip - 0.03, 0.02), at(0, tip, 0.02), 0.030, 0.030, "metal", layer, "lip")
        spots = [at(0, -0.02, 0.02), at(0.03, -0.12, -0.03), at(0.06, -0.20, -0.15),
                 at(0.05, -0.27, -0.27)]
        for near, far in pairwise(spots):
            s.tube(near, far, 0.032, 0.032, "eye_white", layer, "hose")
        if flash > 0.05:
            add_fire(s, at(0, tip, 0.02), f @ vec(0, -1, 0), f @ vec(0, 0, 1), 0.080 * flash,
                     ("water", "eye_white"))
    elif kind == "crossbow":  # like a gun: +z is its top
        shaft(-0.16, 0.26, 0.026)
        s.box(at(0, -0.15, -0.005), (0.022, 0.050, 0.036), "wood", layer, f, "stock")
        s.box(at(0, 0.0, -0.025), (0.014, 0.018, 0.036), "gunmetal", layer, f, "grip")
        loose = flash > 0.05
        nock = at(0, 0.20 if loose else 0.03, 0.030)
        for sign in (-1, 1):
            bend = [at(sign * 0.175 * t, 0.25 - 0.085 * t * t, 0.020) for t in np.linspace(0, 1, 6)]
            for one, two in itertools.pairwise(bend):
                s.tube(one, two, 0.022, 0.017, "metal", layer, f"limb{sign}")
            s.tube(bend[-1], nock, 0.007, 0.007, "eye_white", layer, "string")
        s.ellipsoid(at(0, 0.28, 0.0), (0.030, 0.016, 0.024), "metal", layer, f, "stirrup")
        if not loose:
            s.tube(nock, at(0, 0.31, 0.034), 0.010, 0.010, "gold", layer, "bolt")
            s.tube(at(0, 0.29, 0.034), at(0, 0.35, 0.034), 0.022, 0.004, "metal", layer, "point")
    elif kind == "arm_blade":  # a blade in the place of the hand
        s.tube(at(0, -0.10), at(0, 0.02), 0.050, 0.062, "gunmetal", layer, "cuff")
        s.ellipsoid(at(0, 0.02), (0.066, 0.018, 0.066), "glow", layer, f, "ring")
        for a, b in itertools.pairwise(np.linspace(0, 1, 7)):
            s.tube(at(0, 0.03 + 0.39 * a, 0.05 * a * a), at(0, 0.03 + 0.39 * b, 0.05 * b * b),
                   0.056 * (1 - 0.55 * a), 0.056 * (1 - 0.55 * b) if b < 1 else 0.006, "metal", layer,
                   "blade", flat=0.4, rot=f)
    elif kind in GUNS:
        # Local y runs along the barrel; +z is the top of the gun.
        long = kind == "rifle"
        tip = WEAPON_REACH[kind]
        s.tube(at(0, 0, 0.045), at(0, tip, 0.045), 0.024 if long else 0.022, 0.018,
               "gunmetal" if long else "metal", layer, "barrel")
        s.box(at(0, 0.08 if long else 0.05, 0.035), (0.026, 0.11 if long else 0.07, 0.032), "gunmetal",
              layer, f, "body")
        s.box(at(0, 0.0, -0.01), (0.020, 0.022, 0.045), "gunmetal", layer, f, "grip")
        if long:
            s.box(at(0, -0.11, 0.025), (0.022, 0.085, 0.036), "wood", layer, f, "stock")
            s.box(at(0, 0.235, 0.035), (0.026, 0.055, 0.028), "wood", layer, f, "forend")
            s.box(at(0, 0.12, -0.030), (0.018, 0.026, 0.06), "gunmetal", layer, f, "magazine")
        if flash > 0.05:
            add_flash(s, at(0, tip, 0.045), f @ vec(0, -1, 0), f @ vec(0, 0, 1), 0.10 * flash)
    elif kind == "laser_sword":
        shaft(-0.09, 0.06, 0.024, "gunmetal")
        s.ellipsoid(at(0, 0.065), (0.036, 0.018, 0.036), "metal", layer, f, "guard")
        s.tube(at(0, 0.08), at(0, 0.48), 0.036, 0.030, "glow", layer, "blade")
        s.tube(at(0, 0.10, 0.018), at(0, 0.46, 0.018), 0.019, 0.016, "eye_white", layer, "heart")
    elif kind == "lute":  # held across the belly
        s.ellipsoid(at(0, 0.02, 0.02), (0.088, 0.108, 0.078), "wood", layer, f, "bowl")
        s.ellipsoid(at(0, 0.03, 0.090), (0.026, 0.028, 0.016), "outline", layer, f, "hole")
        s.tube(at(0, 0.10, 0.03), at(0, 0.34, 0.03), 0.020, 0.017, "leather", layer, "neck")
        s.ellipsoid(at(0, 0.36, 0.02), (0.034, 0.038, 0.022), "leather", layer, f, "head")
    elif kind == "scepter":
        shaft(-0.12, 0.24, 0.020, "gold")
        s.ellipsoid(at(0, 0.29), (0.056,) * 3, "cape", layer, f, "jewel")
        s.ellipsoid(at(0, 0.24), (0.050, 0.020, 0.050), "gold", layer, f, "cup")
        s.ellipsoid(at(0, 0.355), (0.022,) * 3, "gold", layer, f, "top")
    elif kind == "broom":
        shaft(-0.30, 0.26, 0.018)
        s.tube(at(0, 0.27), at(0, 0.50), 0.034, 0.092, "straw", layer, "brush", flat=0.6, rot=f)
        s.ellipsoid(at(0, 0.29), (0.046, 0.018, 0.036), "cape", layer, f, "band")
    elif kind == "hoe":
        shaft(-0.16, 0.36, 0.019)
        s.tube(at(0, 0.36), at(0.10, 0.37), 0.022, 0.022, "metal", layer, "blade")
        s.box(at(0.135, 0.31), (0.018, 0.075, 0.065), "metal", layer, f, "blade")
    elif kind == "fishing_rod":
        shaft(-0.12, 0.04, 0.024, "leather")
        s.tube(at(0, 0.02), at(0, 0.46), 0.018, 0.009, "wood", layer, "rod")
        s.ellipsoid(at(0, 0.06, -0.035), (0.030,) * 3, "metal", layer, f, "reel")
        end = at(0, 0.46)
        low = vec(end[0], max(0.05, end[1] - 0.42), end[2])
        s.tube(end, low, 0.006, 0.006, "eye_white", "line", "line")
        s.ellipsoid(low, (0.030, 0.034, 0.030), "cape", "line", group="float")
        s.ellipsoid(low - vec(0, 0.016, 0), (0.031, 0.020, 0.031), "eye_white", "line", group="low")
    elif kind == "watering_can":
        # Its frame is that of the chest, tipped forward by ``draw``: +z is ahead.
        c = at(0.05, 0.10, 0.06)
        s.tube(c - f @ vec(0, 0.055, 0), c + f @ vec(0, 0.050, 0), 0.080, 0.072, "metal", layer, "can")
        s.tube(hand, c + f @ vec(0, 0.06, 0), 0.018, 0.018, "metal", layer, "handle")
        rose = c + f @ vec(0, 0.055, 0.21)
        s.tube(c + f @ vec(0, -0.02, 0.05), rose, 0.026, 0.020, "metal", layer, "spout")
        s.ellipsoid(rose, (0.044, 0.024, 0.036), "metal", layer, f, "rose")
        for i in range(8 if draw > 0.2 else 0):
            fall = (i * 0.37 + draw * 0.9) % 1
            s.ellipsoid(rose + vec(0.034 * np.sin(i * 2.4), -0.04 - rose[1] * 0.8 * fall,
                                   0.03 + 0.07 * fall), (0.012, 0.026, 0.012), "water", "line",
                        group=f"drop{i}")
    elif kind == "bow":
        points = [at(0, u * 0.27 * (1 - 0.06 * draw), -0.12 * u * u * (1 + 0.5 * draw))
                  for u in np.linspace(-1, 1, 13)]
        for start, stop in itertools.pairwise(points):
            s.tube(start, stop, 0.020, 0.020, "wood", layer, "bow", steps=3)
        nock = (points[0] + points[-1]) / 2
        if draw > 0.5 and string_hand is not None:
            nock = string_hand
            s.tube(nock, hand + (hand - nock) * 0.25, 0.010, 0.010, "wood", layer, "arrow")
            s.ellipsoid(hand + (hand - nock) * 0.3, (0.022,) * 3, "metal", layer, f, "arrow")
        for end in (points[0], points[-1]):
            s.tube(end, nock, 0.005, 0.005, "eye_white", layer, "string")


def add_off_hand(s: Scene, kind: str, hand: Vec, f: Vec, chest: Vec) -> None:
    layer = "off_hand"
    if kind in HELD:
        HELD[kind](s, hand, chest)
    elif kind == "shield":
        frame = chest @ rot_y(32)
        c = hand + frame @ vec(0.015, 0.035, 0.055)
        s.ellipsoid(c, (0.140, 0.165, 0.030), "metal", layer, frame, "rim")
        s.ellipsoid(c + frame @ vec(0, 0, 0.012), (0.112, 0.137, 0.034), "shield", layer, frame,
                    "face")
        s.box(c + frame @ vec(0, 0.0, 0.034), (0.019, 0.098, 0.012), "gold", layer, frame, "emblem")
        s.box(c + frame @ vec(0, 0.025, 0.034), (0.070, 0.019, 0.012), "gold", layer, frame,
              "emblem")
    elif kind == "hook":  # in the place of the hand
        s.tube(hand + f @ vec(0, 0.05, 0), hand - f @ vec(0, 0.02, 0), 0.046, 0.054, "leather", layer,
               "cup")
        bend = [hand + f @ vec(0, -0.075 - 0.052 * np.sin(np.radians(bow)), 0.050 - 0.050 * np.cos(
            np.radians(bow))) for bow in range(0, 211, 30)]
        s.tube(hand - f @ vec(0, 0.02, 0), bend[0], 0.018, 0.018, "metal", layer, "hook")
        for i, (start, stop) in enumerate(itertools.pairwise(bend)):
            s.tube(start, stop, 0.018, 0.018 if i < 5 else 0.006, "metal", layer, "hook")
    elif kind == "torch":
        up = chest @ rot_z(-14) @ rot_x(16)
        s.tube(hand - up @ vec(0, 0.08, 0), hand + up @ vec(0, 0.16, 0), 0.018, 0.024, "wood", layer)
        top = hand + up @ vec(0, 0.20, 0)
        s.tube(top, top + vec(0, 0.10, 0), 0.055, 0.012, "flame", layer, "flame")
        s.tube(top - vec(0, 0.01, -0.03), top + vec(0, 0.05, 0.03), 0.032, 0.01, "flame_core", layer,
               "flame")
    elif kind == "lantern":
        c = hand - vec(0, 0.12, 0) + chest @ vec(0.01, 0, 0.03)
        s.tube(hand, c + vec(0, 0.07, 0), 0.012, 0.012, "gunmetal", layer, "handle")
        s.ellipsoid(c, (0.064, 0.066, 0.064), "flame_core", layer, group="light")
        s.ellipsoid(c + vec(0, 0.064, 0), (0.066, 0.022, 0.066), "gunmetal", layer, group="lid")
        s.ellipsoid(c - vec(0, 0.064, 0), (0.066, 0.018, 0.066), "gunmetal", layer, group="base")
        for a in range(4):
            side = rot_y(45 + 90 * a) @ vec(0, 0, 0.060)
            s.tube(c + side - vec(0, 0.05, 0), c + side + vec(0, 0.05, 0), 0.006, 0.006, "gunmetal",
                   layer, f"bar{a}")
    elif kind == "basket":
        c = hand - vec(0, 0.11, 0) + chest @ vec(0.03, 0, 0.04)
        for i, y in enumerate((-0.045, 0, 0.040)):
            s.ellipsoid(c + vec(0, y, 0), (0.074 + 0.009 * i, 0.028, 0.074 + 0.009 * i), "straw", layer,
                        group=f"weave{i}")
        for i, (x, z) in enumerate(((-0.03, 0.02), (0.035, 0.0), (0.0, -0.035), (0.0, 0.045))):
            s.ellipsoid(c + vec(x, 0.065, z), (0.032,) * 3, "cape" if i % 2 else "leaf", layer,
                        group=f"fruit{i}")
        s.tube(hand, c + chest @ vec(0.075, 0.05, 0), 0.013, 0.013, "leather", layer, "arc")
        s.tube(hand, c + chest @ vec(-0.075, 0.05, 0), 0.013, 0.013, "leather", layer, "arc")
    elif kind == "teddy":
        c = hand - vec(0, 0.075, 0) + chest @ vec(0.03, 0, 0.05)
        s.ellipsoid(c, (0.056, 0.062, 0.050), "teddy", layer, chest, "trunk")
        s.ellipsoid(c + chest @ vec(0, 0.085, 0.005), (0.056, 0.050, 0.050), "teddy", layer, chest,
                    "head")
        s.ellipsoid(c + chest @ vec(0, 0.072, 0.045), (0.026, 0.022, 0.020), "straw", layer, chest,
                    "nose")
        for sign in (-1, 1):
            s.ellipsoid(c + chest @ vec(sign * 0.046, 0.128, 0), (0.024, 0.024, 0.018), "teddy", layer,
                        chest, f"ear{sign}")
            s.ellipsoid(c + chest @ vec(sign * 0.036, -0.058, 0.025), (0.026, 0.028, 0.034), "teddy",
                        layer,
                        chest, f"foot{sign}")
    elif kind == "flowers":
        s.tube(hand - vec(0, 0.07, 0), hand + chest @ vec(0, 0.08, 0.03), 0.018, 0.045, "leaf", layer,
               "stems")
        for i, (x, y, z) in enumerate(((0, 0.15, 0.04), (-0.055, 0.12, 0.05), (0.055, 0.12, 0.05),
                                       (0, 0.10, 0.09), (0, 0.12, -0.02))):
            s.ellipsoid(hand + chest @ vec(x, y, z), (0.036,) * 3, "cape" if i % 2 else "blush", layer,
                        group=f"flower{i}")
    elif kind == "sack":
        c = hand - vec(0, 0.13, 0) + chest @ vec(0.03, 0, 0.02)
        s.ellipsoid(c, (0.092, 0.088, 0.086), "straw", layer, group="sack")
        s.tube(c + vec(0, 0.06, 0), hand, 0.040, 0.022, "straw", layer, "neck")
        s.ellipsoid(c + vec(0, 0.082, 0), (0.040, 0.014, 0.040), "leather", layer, group="rope")
    elif kind == "ball":
        c = hand + chest @ vec(0.03, -0.055, 0.05)
        s.ellipsoid(c, (0.082,) * 3, "ball", layer, group="ball")
        for x, y, z in ((0, 0, 1), (0.8, 0.45, 0.4), (-0.8, 0.45, 0.4), (0, 0.95, -0.2), (0.7, -0.5,
                                                                                          -0.5),
                        (-0.6, 0.1, -0.8)):
            s.ellipsoid(c + chest @ vec(x, y, z) * 0.062, (0.030,) * 3, "outline", layer, group="patch")
    elif kind == "basketball":
        c = hand + chest @ vec(0.03, -0.055, 0.05)
        s.ellipsoid(c, (0.088,) * 3, "basketball", layer, group="ball")
        for angle in np.linspace(0, 2 * np.pi, 22, endpoint=False):
            u, v = 0.081 * np.sin(angle), 0.081 * np.cos(angle)
            for seam in (vec(u, v, 0), vec(u, 0, v)):
                s.ellipsoid(c + chest @ rot_y(28) @ seam, (0.010,) * 3, "outline", layer, group="ball")
    elif kind == "case":
        c = hand - vec(0, 0.095, 0) + chest @ vec(0.02, 0, 0.02)
        s.box(c, (0.034, 0.066, 0.095), "case", layer, chest, "box")
        for z in (0.045, -0.045):
            s.box(c + chest @ vec(0, 0, z), (0.037, 0.069, 0.010), "gold", layer, chest, "strap")
        s.tube(c + chest @ vec(0, 0.070, -0.035), hand, 0.012, 0.012, "outline", layer, "handle")
        s.tube(c + chest @ vec(0, 0.070, 0.035), hand, 0.012, 0.012, "outline", layer, "handle")
    elif kind == "bucket":
        c = hand - vec(0, 0.135, 0) + chest @ vec(0.02, 0, 0.03)
        s.tube(c - vec(0, 0.055, 0), c + vec(0, 0.050, 0), 0.056, 0.076, "metal", layer, "pail")
        s.ellipsoid(c + vec(0, 0.056, 0), (0.066, 0.014, 0.066), "eye_white", layer, group="milk")
        for turn in (-1, 1):
            s.tube(c + chest @ vec(turn * 0.070, 0.05, 0), hand, 0.009, 0.009, "gunmetal", layer, "arc")
    elif kind == "potion":
        c = hand + chest @ vec(0.01, 0.045, 0.045)
        s.ellipsoid(c, (0.056, 0.054, 0.056), "potion", layer, group="flask")
        s.tube(c + vec(0, 0.045, 0), c + vec(0, 0.090, 0), 0.022, 0.022, "eye_white", layer, "neck")
        s.ellipsoid(c + vec(0, 0.100, 0), (0.024, 0.018, 0.024), "wood", layer, group="cork")
        s.ellipsoid(c + chest @ vec(-0.018, 0.018, 0.044), (0.014, 0.018, 0.010), "eye_white", layer,
                    group="flask")
    elif kind == "grenade":
        c = hand + chest @ vec(0.0, 0.025, 0.045)
        s.ellipsoid(c, (0.046, 0.058, 0.046), "armyware", layer, group="shell")
        s.box(c + chest @ vec(0, 0.062, 0), (0.020, 0.016, 0.020), "metal", layer, chest, "cap")
        s.tube(c + chest @ vec(0.02, 0.07, 0), c + chest @ vec(0.055, 0.02, 0), 0.010, 0.010, "metal",
               layer, "lever")
    elif kind == "skull":
        c = hand + chest @ vec(0.0, 0.055, 0.045)
        s.ellipsoid(c, (0.062, 0.060, 0.062), "bone", layer, chest, "skull")
        s.box(c + chest @ vec(0, -0.052, 0.020), (0.034, 0.022, 0.034), "bone", layer, chest, "jaw")
        for turn in (-1, 1):
            s.ellipsoid(c + chest @ vec(turn * 0.026, -0.006, 0.054), (0.018, 0.020, 0.014), "outline",
                        layer, chest, "skull")
    elif kind == "mug":
        c = hand + chest @ vec(0.0, 0.020, 0.050)
        s.tube(c - vec(0, 0.045, 0), c + vec(0, 0.040, 0), 0.044, 0.044, "wood", layer, "mug")
        s.ellipsoid(c + vec(0, 0.052, 0), (0.050, 0.024, 0.050), "eye_white", layer, group="foam")
    elif kind == "surfboard":  # upright under the arm
        c = hand + chest @ vec(0.075, 0.03, -0.02)
        for t in np.linspace(-1, 1, 13):
            wide = 0.105 * (1 - t * t) ** 0.5 + 0.012
            s.ellipsoid(c + vec(0, 0.29 * t, 0), (0.022, 0.045, wide), "board", layer, chest, "board")
        for t in np.linspace(-0.9, 0.9, 12):
            s.ellipsoid(c + vec(0, 0.29 * t, 0), (0.026, 0.034, 0.018), "cape", layer, chest, "stripe")
    elif kind == "book":
        frame = chest @ rot_x(-28)
        c = hand + frame @ vec(-0.01, 0.03, 0.05)
        s.box(c, (0.085, 0.105, 0.028), "cape", layer, frame, "cover")
        s.box(c + frame @ vec(0.012, 0, 0), (0.085, 0.092, 0.018), "eye_white", layer, frame,
              "pages")
        s.box(c + frame @ vec(0, 0, 0.03), (0.026, 0.032, 0.006), "gold", layer, frame, "emblem")
