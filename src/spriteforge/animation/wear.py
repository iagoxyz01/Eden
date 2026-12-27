"""Haircuts, hats, faces, wings and clothes that go on top of the plain human body of ``rig``.

Every piece is solid and fixed to the frame of its body part, so it is the same from all directions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

At = Callable[[float, float, float], Vec]
Pose = dict[str, float]


# --- head ---------------------------------------------------------------------------------------
def add_hair(s: Scene, kind: str, at: At, f: Vec, r: float, p: Pose, hat: bool) -> None:
    """What a haircut adds to the short hair. ``hat`` leaves out what would come through it."""
    if kind == "mohawk" and not hat:
        for a in np.linspace(-48, 128, 15):
            y, z = np.cos(np.radians(a)), -np.sin(np.radians(a))
            tall = 0.30 + 0.24 * np.sin(np.radians((a + 48) / 176 * 180))
            s.ellipsoid(at(0, 0.02 + (0.92 + tall * 0.6) * y, (0.92 + tall * 0.6) * z),
                        (r * 0.17, r * tall, r * 0.26), "hair", "hair", f @ rot_x(-a), "mohawk")
    elif kind in ("flame", "crystal") and not hat:  # tongues of fire that lick up, or shards of ice
        fire = kind == "flame"
        tongues = ((0, 0.35, 0.72), (0.52, 0.05, 0.62), (-0.52, 0.05, 0.62), (0, -0.30, 1.0),
                   (0.46, -0.52, 0.74), (-0.46, -0.52, 0.74), (0, -0.85, 0.80))
        for i, (x, z, tall) in enumerate(tongues):
            lick = 0.16 * np.sin(p["sway"] / 4 + 2.1 * i) if fire else 0.0
            low = at(x, 0.45 - 0.35 * max(-z - 0.4, 0), z)
            tip = at(x * 1.25 + lick, 0.80 + tall, z * 1.35 - 0.34 + lick)
            s.tube(low, tip, r * (0.42 if fire else 0.30), r * 0.05, "hair", "hair", f"tongue{i}")
            if fire:
                s.tube(low + f @ vec(0, 0.05 * r, 0.10 * r), low + (tip - low) * 0.62, r * 0.27,
                       r * 0.05, "glow", "hair", f"heart{i}")
    elif kind == "snakes":
        for i, turn in enumerate(np.linspace(0, 360, 11, endpoint=False)):
            a, high = np.radians(turn), 0.75 + 0.35 * (i % 2)
            x, z = np.sin(a), np.cos(a)
            if z > 0.55:
                x, high = 1.3 * x, 1.05  # the brow stays free
            wave = 0.14 * np.sin(p["sway"] / 5 + 2 * i)
            low, bend = at(0.62 * x, 0.55, 0.55 * z - 0.15), at(1.22 * x + wave, high + 0.15,
                                                                1.1 * z - 0.2)
            tip = at(1.62 * x - wave, high - 0.12, 1.45 * z - 0.05)
            s.tube(low, bend, r * 0.20, r * 0.17, "hair", "hair", f"snake{i}")
            s.tube(bend, tip, r * 0.17, r * 0.15, "hair", "hair", f"snake{i}")
            s.ellipsoid(tip, (r * 0.22, r * 0.18, r * 0.22), "hair", "hair", f, f"snake{i}")
            s.ellipsoid(tip + f @ vec(0.05 * r * x, 0.13 * r, 0.15 * r), (r * 0.07,) * 3, "eye", "hair",
                        f,
                        f"snake{i}")
    elif kind == "afro" and not hat:
        s.ellipsoid(at(0, 0.52, -0.36), (r * 1.42, r * 1.18, r * 1.24), "hair", "hair", f, "afro")
        for i in range(22):
            side, up = np.radians(i * 137.5), np.radians(-20 + 100 * (i / 22))
            d = vec(np.sin(side) * np.cos(up), np.sin(up), np.cos(side) * np.cos(up))
            if d[2] < 0.45 or d[1] > 0.6:
                s.ellipsoid(at(1.28 * d[0], 0.54 + 1.06 * d[1], -0.36 + 1.10 * d[2]), (r * 0.32,) * 3,
                            "hair", "hair", f, f"curl{i}")
    elif kind == "bun":
        s.ellipsoid(at(0, 0.98 if not hat else 0.1, -0.62 if not hat else -1.15), (r * 0.42,) * 3,
                    "hair", "hair", f, "bun")
    elif kind == "twintails":
        drift, up = p["sway"] / 60, p["gust"]
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 1.02, 0.34, -0.22), (r * 0.20,) * 3, "cape", "hair", f, f"tie{sign}")
            bend = at(sign * 1.52, 1.1 * up - 0.45, -0.42 - drift)
            s.tube(at(sign * 1.12, 0.30, -0.26), bend, r * 0.27, r * 0.29, "hair", "hair", f"tail{sign}")
            s.tube(bend, at(sign * 1.40, 2.5 * up - 1.15, -0.45 - drift * 1.6),
                   r * 0.29, r * 0.08, "hair", "hair", f"tail{sign}")
    elif kind == "braid":
        drift, up = p["sway"] / 60, p["gust"]
        for i, t in enumerate(np.linspace(0, 1, 6)):
            s.ellipsoid(at(0.10 * (-1) ** i, -0.25 - (1.5 - 2.3 * up) * t,
                           -1.02 - (drift + 0.7 * up) * t),
                        (r * (0.30 - 0.10 * t), r * 0.22, r * 0.24), "hair", "hair", f, f"plait{i}")
        s.ellipsoid(at(0, 2.6 * up - 1.95, -1.02 - drift - 0.7 * up), (r * 0.15, r * 0.12, r * 0.15),
                    "cape", "hair", f, "tie")


def add_headgear(s: Scene, kind: str, at: At, f: Vec, r: float, p: Pose) -> None:
    back = f @ rot_x(-14)  # hats sit a little back, so that the eyes show from above
    if kind == "cowboy_hat":
        for x in np.linspace(-1, 1, 9):  # the brim curls up at the sides
            s.ellipsoid(at(1.40 * x, 0.48 + 0.34 * x * x, -0.12),
                        (r * 0.28, r * 0.10, r * 1.30 * np.sqrt(1.12 - x * x)), "hat", "headgear",
                        back, "brim")
        s.ellipsoid(at(0, 0.84, -0.16), (r * 0.84, r * 0.62, r * 0.88), "hat", "headgear", back, "crown")
        s.ellipsoid(at(0, 0.60, -0.14), (r * 0.90, r * 0.12, r * 0.94), "leather", "headgear", back,
                    "band")
    elif kind == "pirate_hat":
        s.ellipsoid(at(0, 0.74, -0.22), (r * 1.06, r * 0.62, r * 1.0), "hat", "headgear", back, "crown")
        for a in np.linspace(-90, 90, 15):  # the front and the back flap, turned up
            x, z = np.sin(np.radians(a)), np.cos(np.radians(a))
            for sign in (1, -1):
                s.ellipsoid(at(1.42 * x, 0.86 + 0.26 * z, -0.22 + sign * 0.92 * z),
                            (r * 0.22, r * (0.30 + 0.30 * z), r * 0.13), "hat", "headgear", back,
                            f"flap{sign}")
                s.ellipsoid(at(1.44 * x, 1.10 + 0.52 * z, -0.22 + sign * 0.95 * z),
                            (r * 0.19, r * 0.07, r * 0.13), "gold", "headgear", back, f"edge{sign}")
        s.ellipsoid(at(0, 1.14, 0.84), (r * 0.24, r * 0.21, r * 0.10), "bone", "headgear", back, "skull")
        s.box(at(0, 0.94, 0.84), (r * 0.13, r * 0.09, r * 0.10), "bone", "headgear", back, "skull")
    elif kind == "bandana":
        s.ellipsoid(at(0, 0.30, -0.10), (r * 1.13, r * 0.84, r * 1.05), "cape", "headgear", f, "cloth",
                    (1, 0.6, 1))
        for sign in (-1, 1):
            s.tube(at(sign * 0.08, 0.12, -1.05), at(sign * 0.32, -0.45, -1.42 - p["sway"] / 60),
                   r * 0.17, r * 0.08, "cape", "headgear", f"knot{sign}")
    elif kind == "kabuto":
        s.ellipsoid(at(0, 0.44, -0.16), (r * 1.13, r * 0.88, r * 1.06), "armor", "headgear", f, "bowl")
        for i, y in enumerate((0.10, -0.16, -0.42)):  # plates that guard the neck
            for turn in range(60, 301, 20):
                x, z = np.sin(np.radians(turn)), np.cos(np.radians(turn))
                wide = 1.16 + 0.12 * i
                s.ellipsoid(at(wide * x, y, -0.08 + wide * z), (r * 0.28, r * 0.13, r * 0.10), "cape",
                            "headgear", f @ rot_y(turn), f"plate{i}")
        s.ellipsoid(at(0, 0.56, 0.86), (r * 0.74, r * 0.10, r * 0.22), "armor", "headgear", f, "peak")
        s.ellipsoid(at(0, 0.80, 0.90), (r * 0.17,) * 3, "gold", "headgear", f, "crest")
        for sign in (-1, 1):
            s.tube(at(0, 0.80, 0.90), at(sign * 0.80, 0.90, 0.96), r * 0.12, r * 0.13, "gold",
                   "headgear", f"horn{sign}")
            s.tube(at(sign * 0.80, 0.90, 0.96), at(sign * 0.88, 1.84, 0.76), r * 0.13, r * 0.03,
                   "gold", "headgear", f"horn{sign}")
    elif kind == "viking_helmet":
        s.ellipsoid(at(0, 0.44, -0.14), (r * 1.13, r * 0.90, r * 1.10), "metal", "headgear", f, "bowl",
                    (1, 0.8, 1))
        s.ellipsoid(at(0, 0.46, -0.12), (r * 1.17, r * 0.12, r * 1.08), "gold", "headgear", f, "band")
        s.box(at(0, 0.12, 1.00), (r * 0.08, r * 0.24, r * 0.08), "gold", "headgear", f, "nose")
        for sign in (-1, 1):
            s.tube(at(sign * 1.02, 0.48, 0), at(sign * 1.62, 0.78, 0.30), r * 0.28, r * 0.22, "bone",
                   "headgear", f"horn{sign}")  # forward too, so that they show from the side
            s.tube(at(sign * 1.62, 0.78, 0.30), at(sign * 1.66, 1.62, 0.62), r * 0.22, r * 0.04, "bone",
                   "headgear", f"horn{sign}")
    elif kind == "cangaceiro_hat":  # leather, the brim turned up in front and behind like a half moon
        s.ellipsoid(at(0, 0.66, -0.12), (r * 0.98, r * 0.56, r * 0.98), "hat", "headgear", back, "crown")
        for a in np.linspace(-90, 90, 13):
            across, high = float(np.sin(np.radians(a))), float(np.cos(np.radians(a)))
            for sign, tall in ((1, 0.44), (-1, 0.26)):
                s.ellipsoid(at(1.30 * across, 0.62 + tall * high, -0.12 + sign * 0.96 * high ** 0.5),
                            (r * 0.25, r * (0.22 + tall * high), r * 0.15), "hat", "headgear",
                            back @ rot_x(sign * 10), f"flap{sign}")
        for side, up in ((0.0, 0.98), (-0.60, 0.80), (0.60, 0.80)):  # the stars sewn on the front
            s.ellipsoid(at(side, up, 1.04), (r * 0.17, r * 0.17, r * 0.13), "gold", "headgear", back,
                        f"star{side}")
        s.ellipsoid(at(0, 0.42, -0.10), (r * 1.08, r * 0.12, r * 1.08), "leather", "headgear", back,
                    "band")
    elif kind == "top_hat":
        s.ellipsoid(at(0, 0.60, -0.14), (r * 1.34, r * 0.10, r * 1.28), "hat", "headgear", back, "brim",
                    (0.3, 1, 0.3))
        for y in np.linspace(0.66, 2.02, 12):  # a little wider at the top
            s.ellipsoid(at(0, y, -0.18), (r * (0.72 + 0.09 * y), r * 0.12, r * (0.70 + 0.09 * y)), "hat",
                        "headgear", back, "crown", (1, 0.15, 1))
        s.ellipsoid(at(0, 0.80, -0.17), (r * 0.90, r * 0.12, r * 0.88), "cape", "headgear", back, "band",
                    (1, 0.15, 1))
    elif kind == "chef_hat":
        s.ellipsoid(at(0, 0.62, -0.10), (r * 0.96, r * 0.42, r * 0.92), "eye_white", "headgear", back,
                    "band", (1, 0, 1))
        for i in range(7):
            a = np.radians(i * 60)
            far = 0.0 if i == 6 else 0.55
            s.ellipsoid(at(far * np.sin(a), 1.25, -0.16 + far * np.cos(a)), (r * 0.60, r * 0.52,
                                                                             r * 0.60),
                        "eye_white", "headgear", back, f"puff{i}")
    elif kind == "goggles":
        s.ellipsoid(at(0, 0.52, 0), (r * 1.10, r * 0.12, r * 1.04), "leather", "headgear", f, "band")
        for sign in (-1, 1):
            c = at(sign * 0.36, 0.72, 0.84)
            s.ellipsoid(c, (r * 0.31, r * 0.29, r * 0.15), "gold", "headgear", f, f"rim{sign}")
            s.ellipsoid(c + f @ vec(0, 0, r * 0.09), (r * 0.20, r * 0.19, r * 0.12), "glow",
                        "headgear", f,
                        f"lens{sign}")


    elif kind == "space_helmet":
        s.ellipsoid(at(0, 0.08, -0.10), (r * 1.26, r * 1.20, r * 1.18), "armor", "headgear", f, "shell")
        s.ellipsoid(at(0, 0.04, 0.42), (r * 0.98, r * 0.80, r * 0.84), "visor", "headgear", f, "visor")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 1.22, 0.02, -0.10), (r * 0.16, r * 0.34, r * 0.34), "cape",
                        "headgear", f, f"side{sign}")
        s.ellipsoid(at(-0.36, 0.34, 1.10), (r * 0.17, r * 0.13, r * 0.08), "eye_white", "headgear", f,
                    "visor")
    elif kind == "police_cap":
        s.ellipsoid(at(0, 0.62, -0.14), (r * 1.06, r * 0.34, r * 1.02), "hat", "headgear", back, "band")
        s.ellipsoid(at(0, 0.92, -0.10), (r * 1.26, r * 0.26, r * 1.18), "hat", "headgear", back, "top")
        s.ellipsoid(at(0, 0.52, 0.86), (r * 0.72, r * 0.09, r * 0.34), "outline", "headgear", back,
                    "peak")
        s.ellipsoid(at(0, 0.82, 0.96), (r * 0.17, r * 0.19, r * 0.12), "gold", "headgear", back, "badge")
    elif kind == "nurse_cap":
        s.box(at(0, 0.90, 0.16), (r * 0.62, r * 0.30, r * 0.22), "eye_white", "headgear", back, "cap")
        s.box(at(0, 0.92, 0.40), (r * 0.20, r * 0.07, r * 0.04), "cape", "headgear", back, "cross")
        s.box(at(0, 0.92, 0.40), (r * 0.07, r * 0.20, r * 0.04), "cape", "headgear", back, "cross")
    elif kind == "beanie":
        s.ellipsoid(at(0, 0.52, -0.08), (r * 1.08, r * 0.62, r * 1.06), "hat", "headgear", back, "cap")
        s.ellipsoid(at(0, 0.44, -0.02), (r * 1.14, r * 0.20, r * 1.12), "hat", "headgear", back, "roll")
        s.ellipsoid(at(0, 1.18, -0.10), (r * 0.26,) * 3, "eye_white", "headgear", group="pompom")
    elif kind == "jester_hat":
        s.ellipsoid(at(0, 0.50, -0.08), (r * 1.08, r * 0.58, r * 1.06), "hat", "headgear", back, "cap")
        s.ellipsoid(at(0, 0.30, -0.02), (r * 1.13, r * 0.14, r * 1.11), "gold", "headgear", back, "rim")
        for i, (side, rear) in enumerate(((-1.0, 0.15), (1.0, 0.15), (0.0, -1.0))):
            mat = ("cloth", "gold", "cape")[i]
            mid, end = at(0.95 * side, 1.25, 0.95 * rear), at(1.75 * side, 0.72, 1.75 * rear)
            s.tube(at(0.45 * side, 0.72, 0.45 * rear), mid, r * 0.44, r * 0.30, mat, "headgear",
                   f"horn{i}")
            s.tube(mid, end, r * 0.30, r * 0.12, mat, "headgear", f"horn{i}")
            s.ellipsoid(end, (r * 0.20,) * 3, "eye_white", "headgear", group=f"bell{i}")
    elif kind == "feathers":
        s.ellipsoid(at(0, 0.44, 0), (r * 1.07, r * 0.15, r * 1.07), "leather", "headgear", back, "band")
        for i, a in enumerate(np.linspace(-1.25, 1.25, 7)):
            low, top = at(0.80 * np.sin(a), 0.62, 0.20 - 0.35 * abs(a)), at(
                1.55 * np.sin(a), 0.95 + 0.95 * np.cos(a), -0.35 - 0.35 * abs(a))
            s.tube(low, top, r * 0.17, r * 0.15, "eye_white" if i % 2 else "cape", "headgear",
                   f"feather{i}")
            s.ellipsoid(top, (r * 0.15,) * 3, "outline", "headgear", group=f"feather{i}")
    elif kind == "antlers":
        for sign in (-1, 1):
            low, mid, top = at(sign * 0.45, 0.80, 0), at(sign * 0.95, 1.35, -0.05), at(sign * 0.90,
                                                                                       2.0, 0)
            s.tube(low, mid, r * 0.14, r * 0.11, "bone", "headgear", f"antler{sign}")
            s.tube(mid, top, r * 0.11, r * 0.05, "bone", "headgear", f"antler{sign}")
            s.tube(mid, at(sign * 1.45, 1.70, 0.05), r * 0.10, r * 0.05, "bone", "headgear",
                   f"antler{sign}")


def add_face(s: Scene, kind: str, at: At, f: Vec, r: float, p: Pose) -> None:
    """The head of an animal on the body of a person: a muzzle, ears and horns around the same eyes."""
    if kind == "bull":
        s.ellipsoid(at(0, -0.44, 0.78), (r * 0.62, r * 0.42, r * 0.60), "belly", "head", f, "muzzle")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.24, -0.36, 1.32), (r * 0.10, r * 0.09, r * 0.08), "outline",
                        "head", f,
                        "muzzle")
            s.tube(at(sign * 0.90, 0.16, -0.10), at(sign * 1.46, 0.02, -0.12), r * 0.24, r * 0.10,
                   "skin", "head", f"ear{sign}")
            s.tube(at(sign * 0.62, 0.62, 0), at(sign * 1.36, 0.78, 0.08), r * 0.27, r * 0.21, "bone",
                   "head", f"horn{sign}")
            s.tube(at(sign * 1.36, 0.78, 0.08), at(sign * 1.46, 1.52, 0.30), r * 0.21, r * 0.04, "bone",
                   "head", f"horn{sign}")
        for turn in range(0, 360, 45):
            x, y = np.sin(np.radians(turn)), np.cos(np.radians(turn))
            s.ellipsoid(at(0.15 * x, -0.62 + 0.15 * y, 1.36),
                        (r * 0.06,) * 3, "gold", "head", f, "ring")
        s.ellipsoid(at(0, 0.72, 0.12), (r * 0.52, r * 0.34, r * 0.56), "hair", "hair", f, "tuft")
    elif kind == "lizard":
        s.ellipsoid(at(0, -0.30, 0.80), (r * 0.56, r * 0.34, r * 0.78), "skin", "head", f, "muzzle")
        s.ellipsoid(at(0, -0.52, 0.70), (r * 0.50, r * 0.22, r * 0.74), "belly", "head", f, "jaw")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.18, -0.12, 1.46), (r * 0.07,) * 3, "outline", "head", f, "muzzle")
        for a in np.linspace(-20, 130, 6):
            y, z = np.cos(np.radians(a)), -np.sin(np.radians(a))
            s.tube(at(0, 0.80 * y, 0.80 * z), at(0, 1.42 * y, 1.42 * z - 0.12), r * 0.24, r * 0.05,
                   "hair",
                   "head", f"spine{a:.0f}")
    elif kind == "fish":  # wide lips, gills and a crest of spines
        s.ellipsoid(at(0, -0.40, 0.78), (r * 0.58, r * 0.34, r * 0.48), "belly", "head", f, "muzzle")
        s.ellipsoid(at(0, -0.40, 1.16), (r * 0.44, r * 0.09, r * 0.16), "outline", "head", f, "mouth")
        for sign in (-1, 1):
            for i in range(3):  # an ear like a fin
                s.tube(at(sign * 0.84, -0.05, 0), at(sign * 1.50, 0.45 - 0.42 * i, -0.30), r * 0.20,
                       r * 0.06, "hair", "head", f"fin{sign}")
            for i in range(2):
                s.ellipsoid(at(sign * 0.86, -0.42 - 0.02 * i, 0.42 - 0.24 * i),
                            (r * 0.06, r * 0.20, r * 0.05), "hair", "head", f, f"gill{sign}{i}")
        for a in np.linspace(-35, 125, 9):
            y, z = float(np.cos(np.radians(a))), -float(np.sin(np.radians(a)))
            s.ellipsoid(at(0, 1.10 * y, 1.10 * z), (r * 0.08, r * 0.34, r * 0.24), "hair", "head",
                        f @ rot_x(-float(a)), "crest")
    elif kind == "frog":  # a wide mouth under two big eyes that stand on the head
        s.ellipsoid(at(0, -0.34, 0.42), (r * 0.92, r * 0.44, r * 0.72), "skin", "head", f, "muzzle")
        s.ellipsoid(at(0, -0.56, 0.42), (r * 0.86, r * 0.32, r * 0.70), "belly", "head", f, "jaw")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.12, -0.10, 1.12), (r * 0.05,) * 3, "outline", "head", f, "muzzle")
            s.ellipsoid(at(sign * 0.56, 0.78, 0.26), (r * 0.36,) * 3, "skin", "head", f, f"brow{sign}")
            if p["eyes"] > 0.5:
                s.ellipsoid(at(sign * 0.66, 0.82, 0.46), (r * 0.26,) * 3, "eye_white", "face", f,
                            f"brow{sign}")
                s.ellipsoid(at(sign * 0.74, 0.82, 0.64), (r * 0.12, r * 0.18, r * 0.12), "outline",
                            "face", f, f"brow{sign}")
    elif kind == "turtle":  # a bald head with a beak
        s.ellipsoid(at(0, -0.30, 0.62), (r * 0.58, r * 0.40, r * 0.62), "skin", "head", f, "muzzle")
        s.tube(at(0, -0.24, 0.98), at(0, -0.40, 1.34), r * 0.30, r * 0.12, "belly", "head", "beak")
        s.ellipsoid(at(0, -0.60, 0.56), (r * 0.48, r * 0.18, r * 0.56), "belly", "head", f, "jaw")
    elif kind == "crocodile":  # a long flat snout, teeth on its edge, eyes on top
        s.ellipsoid(at(0, -0.16, 1.02), (r * 0.44, r * 0.20, r * 0.92), "skin", "head", f, "muzzle")
        s.ellipsoid(at(0, -0.02, 1.76), (r * 0.26, r * 0.17, r * 0.18), "skin", "head", f, "muzzle")
        s.ellipsoid(at(0, -0.50, 0.92), (r * 0.40, r * 0.17, r * 0.90), "belly", "head", f, "jaw")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.12, 0.13, 1.82), (r * 0.06,) * 3, "outline", "head", f, "muzzle")
            s.ellipsoid(at(sign * 0.44, 0.66, 0.42), (r * 0.26, r * 0.28, r * 0.28), "skin", "head", f,
                        f"brow{sign}")
            lid = 0.19 if p["eyes"] > 0.5 else 0.03
            s.ellipsoid(at(sign * 0.54, 0.66, 0.60), (r * 0.17, r * lid, r * 0.17), "eye", "face", f,
                        f"brow{sign}")
            s.ellipsoid(at(sign * 0.58, 0.66, 0.74), (r * 0.07, r * 0.8 * lid, r * 0.07), "outline",
                        "face", f, f"brow{sign}")
            for z in (0.86, 1.22, 1.58):
                s.tube(at(sign * 0.36, -0.28, z), at(sign * 0.38, -0.52, z), r * 0.09, r * 0.02,
                       "eye_white", "head", f"tooth{sign}{z}")
        for turn in (20, 58, 96, 134):  # low scutes along the neck
            nape = vec(0, np.cos(np.radians(turn)), -np.sin(np.radians(turn)))
            s.tube(at(*(0.84 * nape)), at(*(1.18 * nape)), r * 0.20, r * 0.06, "hair", "head",
                   f"scute{turn}")
    elif kind in ("wolf", "cat", "tiger", "jaguar"):
        long = 0.78 if kind == "wolf" else 0.46
        s.ellipsoid(at(0, -0.36, 0.56 + long * 0.42), (r * 0.44, r * 0.30, r * long), "belly", "head", f,
                    "muzzle")
        s.ellipsoid(at(0, -0.20, 0.62 + long * 1.36), (r * 0.15, r * 0.12, r * 0.10), "outline",
                    "head", f,
                    "nose")
        for sign in (-1, 1):
            s.tube(at(sign * 0.56, 0.60, -0.08), at(sign * 0.74, 1.52, -0.12), r * 0.36, r * 0.05,
                   "skin",
                   "head", f"ear{sign}")
            s.tube(at(sign * 0.57, 0.66, 0.10), at(sign * 0.72, 1.28, 0.02), r * 0.20, r * 0.04, "belly",
                   "head", f"inner{sign}")
            s.ellipsoid(at(sign * 0.92, -0.34, 0.10), (r * 0.30, r * 0.40, r * 0.36), "skin", "head", f,
                        f"cheek{sign}")

            def on_head(around: float, up: float, out: float, sign: int = sign) -> Vec:
                """A place on the head, by the angle from the nose and the height above it."""
                rise, back = float(np.radians(up)), float(np.radians(around))
                return at(sign * np.sin(back) * np.cos(rise) * out, np.sin(rise) * out,
                          np.cos(back) * np.cos(rise) * out)

            if kind == "tiger":
                for i, (here, there) in enumerate((
                        ((150, 46, 1.04), (84, 42, 1.14)), ((150, 18, 1.06), (92, 16, 1.22)),
                        ((140, -14, 1.14), (92, -14, 1.32)), ((20, 72, 1.0), (24, 48, 1.02)))):
                    s.tube(on_head(*here), on_head(*there), r * 0.15, r * 0.07, "hair", "head",
                           f"stripe{sign}{i}")
            elif kind == "jaguar":
                for i, (here, size) in enumerate((
                        ((66, 40, 1.10), 0.15), ((112, 42, 1.08), 0.17), ((88, 14, 1.18), 0.16),
                        ((130, 12, 1.10), 0.18), ((92, -18, 1.30), 0.15), ((132, -20, 1.14), 0.17))):
                    s.ellipsoid(on_head(*here), (r * size,) * 3, "hair", "head", f, f"spot{sign}{i}")
    elif kind in ("bear", "lion", "mouse", "rabbit"):
        long = {"bear": 0.50, "lion": 0.54, "mouse": 0.62, "rabbit": 0.34}[kind]
        thick = 0.30 if kind in ("mouse", "rabbit") else 0.46
        s.ellipsoid(at(0, -0.36, 0.56 + long * 0.42), (r * thick, r * thick * 0.72, r * long), "belly",
                    "head", f, "muzzle")
        s.ellipsoid(at(0, -0.22, 0.60 + long * 1.38), (r * 0.15, r * 0.12, r * 0.10), "outline", "head",
                    f, "nose")
        for sign in (-1, 1):
            if kind == "rabbit":  # tall, and swept back so that the pair shows from the side
                s.tube(at(sign * 0.36, 0.72, -0.05), at(sign * 0.52, 1.95, -0.30 - 0.22 * sign),
                       r * 0.25, r * 0.15, "skin", "head", f"ear{sign}")
                s.tube(at(sign * 0.38, 0.86, 0.14), at(sign * 0.52, 1.80, -0.10 - 0.22 * sign), r * 0.13,
                       r * 0.08, "belly", "head", f"inner{sign}")
                continue
            size = {"bear": 0.33, "lion": 0.27, "mouse": 0.56}[kind]
            x, y = (0.92, 0.88) if kind == "mouse" else (0.70, 0.82)
            s.ellipsoid(at(sign * x, y, -0.10), (r * size, r * size, r * 0.22), "skin", "head",
                        f @ rot_y(sign * 38), f"ear{sign}")
            s.ellipsoid(at(sign * x, y, 0.06), (r * size * 0.62, r * size * 0.62, r * 0.16), "belly",
                        "head", f @ rot_y(sign * 38), f"inner{sign}")
        if kind == "lion":
            for i in range(14):
                around = i * 2 * np.pi / 14
                s.ellipsoid(at(1.02 * np.sin(around), 0.02 + 1.02 * np.cos(around), -0.22),
                            (r * 0.36, r * 0.36, r * 0.40), "hair", "hair", f, f"mane{i}")
            s.ellipsoid(at(0, -0.06, -0.52), (r * 1.10, r * 1.16, r * 0.74), "hair", "hair", f, "mane")
    elif kind == "pig":
        s.tube(at(0, -0.30, 0.70), at(0, -0.30, 1.24), r * 0.40, r * 0.36, "belly", "head", "muzzle")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.14, -0.28, 1.58), (r * 0.08, r * 0.12, r * 0.06), "outline",
                        "head", f,
                        "muzzle")
            s.tube(at(sign * 0.60, 0.62, 0.10), at(sign * 1.02, 0.96, 0.52), r * 0.34, r * 0.08, "skin",
                   "head", f"ear{sign}")
            s.tube(at(sign * 0.34, -0.62, 1.0), at(sign * 0.46, -0.26, 1.22), r * 0.11, r * 0.03, "bone",
                   "head", f"tusk{sign}")
    elif kind == "bird":
        s.tube(at(0, -0.26, 0.80), at(0, -0.40, 1.62), r * 0.32, r * 0.05, "gold", "head", "beak")
        for i, a in enumerate(np.linspace(-30, 90, 5)):
            y, z = np.cos(np.radians(a)), -np.sin(np.radians(a))
            s.tube(at(0, 0.82 * y, 0.82 * z), at(0, 1.50 * y, 1.50 * z - 0.25), r * 0.26, r * 0.06,
                   "hair",
                   "head", f"crest{i}")


    elif kind == "robot":
        s.box(at(0, 0.10, 0), (r * 0.94, r * 0.90, r * 0.90), "armor", "head", f, "skull")
        s.box(at(0, -0.02, 0.88), (r * 0.76, r * 0.36, r * 0.12), "gunmetal", "head", f, "screen")
        s.box(at(0, -0.62, 0.90), (r * 0.42, r * 0.07, r * 0.08), "gunmetal", "head", f, "mouth")
        if p["eyes"] > 0.5:
            for sign in (-1, 1):
                s.box(at(sign * 0.36, -0.02, 1.00), (r * 0.17, r * 0.21, r * 0.08), "glow", "face", f,
                      "eye")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 1.02, 0, 0), (r * 0.18, r * 0.34, r * 0.34), "gunmetal", "head", f,
                        f"ear{sign}")
        s.tube(at(0, 0.95, -0.1), at(0, 1.42, -0.1), r * 0.09, r * 0.07, "gunmetal", "head", "antenna")
        s.ellipsoid(at(0, 1.52, -0.1), (r * 0.17,) * 3, "cape", "head", f, "tip")
    elif kind == "cyclops":
        s.ellipsoid(at(0, 0.02, 1.02), (r * 0.42, r * 0.40, r * 0.22), "eye_white", "face", f, "eye")
        if p["eyes"] > 0.5:
            s.ellipsoid(at(0, 0.0, 1.20), (r * 0.20, r * 0.24, r * 0.12), "eye", "face", f, "eye")
        s.ellipsoid(at(0, 0.52, 0.72), (r * 0.62, r * 0.16, r * 0.28), "skin", "head", f, "brow")
        s.tube(at(0, 0.62, 0.55), at(0, 1.25, 0.95), r * 0.20, r * 0.04, "bone", "head", "horn")
        for sign in (-1, 1):
            s.tube(at(sign * 0.88, 0, 0), at(sign * 1.42, 0.22, -0.25), r * 0.22, r * 0.06, "skin",
                   "head", f"ear{sign}")
            s.tube(at(sign * 0.26, -0.70, 0.76), at(sign * 0.28, -0.42, 0.92), r * 0.09, r * 0.03,
                   "bone", "head", f"tusk{sign}")
    elif kind == "alien":
        s.ellipsoid(at(0, 0.36, -0.08), (r * 1.16, r * 1.08, r * 1.12), "skin", "head", f, "skull")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.46, -0.04, 0.90), (r * 0.22, r * 0.40, r * 0.16), "eye", "face",
                        f @ rot_z(sign * 24), f"eye{sign}")
            s.tube(at(sign * 0.40, 1.25, 0.1), at(sign * 0.62, 1.85, 0.2), r * 0.09, r * 0.07, "skin",
                   "head", f"feeler{sign}")
            s.ellipsoid(at(sign * 0.63, 1.92, 0.2), (r * 0.16,) * 3, "skin", "head", f, f"tip{sign}")


def add_extras(
    s: Scene, extras: list[Any], at: At, f: Vec, r: float, p: Pose, neck: Vec, chest: Vec,
    wide: float, deep: float, dish: bool = True,
) -> None:
    if "glasses" in extras:
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.40, -0.12, 0.90), (r * 0.30, r * 0.26, r * 0.12), "outline",
                        "headgear", f, "frame")
            s.ellipsoid(at(sign * 0.40, -0.12, 0.96), (r * 0.21, r * 0.18, r * 0.12), "glow", "headgear",
                        f, f"lens{sign}")
            s.tube(at(sign * 0.66, -0.08, 0.72), at(sign * 1.0, -0.04, -0.05), r * 0.06, r * 0.06,
                   "outline", "headgear", "frame")
    if "torn" in extras:  # the skin shows through the holes, and the hem hangs in rags
        holes = ((0.45, -0.075, 0.80, 0.42, 0.040), (-0.45, -0.185, 0.80, 0.42, 0.034),
                 (0.84, -0.200, 0.05, 0.30, 0.048), (-0.84, -0.115, 0.05, 0.30, 0.044),
                 (0.25, -0.120, -0.80, 0.46, 0.040))
        for i, (x, y, z, w, h) in enumerate(holes):
            s.ellipsoid(neck + chest @ vec(x * wide, y, z * deep), (wide * w, h, deep * 0.44), "skin",
                        "body", chest @ rot_z(24 - 17 * i), f"hole{i}")
    if "eyepatch" in extras:
        s.ellipsoid(at(-0.40, -0.12, 0.90), (r * 0.27, r * 0.29, r * 0.14), "outline", "headgear", f,
                    "patch")
        s.tube(at(-0.30, 0.10, 0.96), at(0.92, 0.40, 0.20), r * 0.06, r * 0.06, "outline", "headgear",
               "patch")
    if "mask" in extras:
        s.ellipsoid(at(0, -0.50, 0.14), (r * 0.98, r * 0.42, r * 0.92), "mask", "headgear", f, "mask")
    if "gas_mask" in extras:
        s.ellipsoid(at(0, -0.24, 0.24), (r * 0.98, r * 0.72, r * 0.86), "gunmetal", "headgear", f,
                    "mask")
        s.tube(at(0, -0.52, 0.95), at(0, -0.60, 1.36), r * 0.32, r * 0.30, "outline", "headgear",
               "filter")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 0.40, -0.06, 1.02), (r * 0.27, r * 0.27, r * 0.12), "glow",
                        "headgear", f, f"lens{sign}")
    if "pipe" in extras:
        s.tube(at(0.22, -0.52, 0.86), at(0.52, -0.66, 1.42), r * 0.09, r * 0.09, "wood", "head", "stem")
        s.ellipsoid(at(0.55, -0.52, 1.50), (r * 0.19, r * 0.24, r * 0.19), "wood", "head", f, "bowl")
        s.ellipsoid(at(0.55, -0.28, 1.50), (r * 0.12, r * 0.07, r * 0.12), "flame", "head", f, "ember")
    if "headphones" in extras:
        for i in range(13):
            a = np.radians(-84 + 14 * i)
            s.ellipsoid(at(1.10 * np.sin(a), 0.18 + 1.02 * np.cos(a), -0.05), (r * 0.12,) * 3, "outline",
                        "headgear", f, "band")
        for sign in (-1, 1):
            s.ellipsoid(at(sign * 1.06, -0.06, 0.0), (r * 0.22, r * 0.36, r * 0.34), "toy", "headgear",
                        f, f"cup{sign}")
    if "obi" in extras:  # the collar crosses over the chest, above a wide sash with a knot behind
        for i, sign in enumerate((1, -1)):
            s.tube(neck + chest @ vec(sign * wide * 0.52, 0.0, deep * 0.80),
                   neck + chest @ vec(-sign * wide * 0.34, -0.135, deep * (1.12 + 0.06 * i)),
                   0.018, 0.018, "eye_white", "body", f"fold{sign}")
        s.ellipsoid(neck - chest @ vec(0, 0.215, 0), (wide * 1.10, 0.056, deep * 1.14), "scarf", "body",
                    chest, "obi", (1, 0.1, 1))
        for sign in (-1, 1):
            s.ellipsoid(neck + chest @ vec(sign * 0.052, -0.200, -deep * 1.22), (0.058, 0.042, 0.032),
                        "scarf", "body", chest @ rot_z(sign * 16), f"knot{sign}")
    if "shawl" in extras:
        for t in np.linspace(0, 1, 6):
            s.ellipsoid(neck - chest @ vec(0, 0.015 + 0.115 * t, 0),
                        (wide * (0.80 + 0.62 * t), 0.034, deep * (1.02 + 0.40 * t)), "scarf", "body",
                        chest, "shawl", (1, 0.3, 1))
        s.ellipsoid(neck - chest @ vec(0, 0.045, -deep * 1.16), (0.024,) * 3, "gold", "body", chest,
                    "pin")
    if "tutu" in extras:
        for i in range(24):
            turn = chest @ rot_y(15 * i)
            s.ellipsoid(neck - chest @ vec(0, 0.262, 0) + turn @ vec(0, 0.010 * (-1) ** i, 0.120),
                        (0.040, 0.020, 0.110), "eye_white" if i % 2 else "cloth", "body", turn,
                        f"frill{i % 2}")
    if "shell" in extras:  # the shell of a turtle, and a dish of water on the head
        back = neck + chest @ vec(0, -0.150, -deep * 1.35)
        s.ellipsoid(back, (wide * 1.22, 0.175, deep * 0.62), "leather", "backpack", chest, "rim")
        s.ellipsoid(back - chest @ vec(0, 0, deep * 0.30), (wide * 1.02, 0.148, deep * 0.72), "cape",
                    "backpack", chest, "dome")
        for x, y in ((0, 0), (-0.62, 0.45), (0.62, 0.45), (-0.62, -0.45), (0.62, -0.45)):
            s.ellipsoid(back + chest @ vec(x * wide, y * 0.145, -deep * (0.96 - 0.25 * abs(x))),
                        (wide * (0.30 if dish else 0.17), 0.040 if dish else 0.026, 0.020), "leather",
                        "backpack", chest, f"plate{x}{y}")
        s.ellipsoid(neck + chest @ vec(0, -0.150, deep * 0.55), (wide * 0.80, 0.135, deep * 0.62),
                    "stripe", "body", chest, "plastron")
        if dish:
            for i in range(10):
                a = 2 * np.pi * i / 10
                s.ellipsoid(at(0.70 * np.sin(a), 0.84, 0.70 * np.cos(a)), (r * 0.27, r * 0.15, r * 0.27),
                            "outline", "headgear", f, f"lock{i % 2}")
            s.ellipsoid(at(0, 0.98, 0), (r * 0.54, r * 0.12, r * 0.54), "glow", "headgear", f, "water")
    if "fox_tails" in extras:  # five that can be told apart, spread like a fan
        root = neck + chest @ vec(0, -0.300, -deep * 0.95)
        for i, spread in enumerate((-58, -29, 0, 29, 58)):
            sway = 5 * np.sin(p["sway"] / 9 + i)
            fan = chest @ rot_z(spread + sway)
            for t in np.linspace(0, 1, 11):
                size = 0.030 + 0.048 * float(np.sin(np.pi * min(0.12 + 0.76 * t, 1)))
                s.ellipsoid(root + fan @ vec(0, 0.36 * t ** 1.3, 0) - chest @ vec(
                    0, 0, 0.15 * np.sin(2.2 * t)), (size,) * 3, "eye_white" if t > 0.72 else "hair",
                    "tail", group=f"tail{i}")
    if "crutches" in extras:
        for sign in (-1, 1):
            top = neck + chest @ vec(sign * wide * 1.42, -0.095, 0.01)
            foot = vec(top[0], 0.012, top[2] + 0.05) + chest @ vec(sign * 0.045, 0, 0)
            s.tube(top, foot, 0.014, 0.012, "wood", "body", f"crutch{sign}")
            s.ellipsoid(top, (0.024, 0.020, 0.052), "leather", "body", chest, f"pad{sign}")
            s.ellipsoid(foot, (0.020,) * 3, "outline", "body", group=f"tip{sign}")
    long = 0.30
    if "tie" in extras:
        s.tube(neck + chest @ vec(0, -0.035, deep * 1.12), neck + chest @ vec(0, -0.18, deep * 1.20),
               0.020, 0.030, "tie", "body", "tie")
    if "stripes" in extras:
        for i in range(3):
            s.ellipsoid(neck - chest @ vec(0, 0.070 + 0.090 * i, 0), (wide * 1.07, 0.026, deep * 1.10),
                        "stripe", "body", chest, f"stripe{i}", (1, 0.12, 1))
    if "apron" in extras:
        for t in np.linspace(0.15, 1.25, 9):
            s.ellipsoid(neck - chest @ vec(0, long * t, -deep * (0.45 + 0.24 * t)),
                        (wide * (0.55 + 0.30 * min(t, 1)), 0.030, deep * 0.72), "eye_white", "body",
                        chest, "apron", (1, 0.1, 1))
    if "parrot" in extras:
        c = neck + chest @ vec(-wide * 1.42, 0.055, 0.02)
        nod = chest @ rot_x(6 * np.sin(p["sway"] / 5))
        s.ellipsoid(c, (0.042, 0.066, 0.046), "parrot", "parrot", nod, "body")
        s.ellipsoid(c + nod @ vec(0, 0.072, 0.010), (0.040, 0.040, 0.042), "parrot", "parrot", nod,
                    "head")
        s.tube(c + nod @ vec(0, 0.070, 0.045), c + nod @ vec(0, 0.045, 0.072), 0.018, 0.008, "gold",
               "parrot",
               "beak")
        s.tube(c - nod @ vec(0, 0.03, 0.03), c - nod @ vec(0, 0.15, 0.07), 0.028, 0.014, "parrot_wing",
               "parrot", "tail")
        for sign in (-1, 1):
            s.ellipsoid(c + nod @ vec(sign * 0.036, -0.004, -0.012), (0.016, 0.050, 0.036),
                        "parrot_wing",
                        "parrot", nod, f"wing{sign}")
            s.ellipsoid(c + nod @ vec(sign * 0.030, 0.082, 0.030), (0.012, 0.014, 0.012), "eye",
                        "parrot",
                        group="eye")
    if "scarf" in extras:
        s.ellipsoid(neck + chest @ vec(0, 0.005, 0.01), (wide * 0.74, 0.048, deep * 1.12), "scarf",
                    "body",
                    chest, "scarf")
        drift = p["sway"] / 90
        s.tube(neck + chest @ vec(0.05, -0.01, -deep), neck + chest @ vec(0.09, -0.20,
                                                                          -deep - 0.05 - drift),
               0.042, 0.034, "scarf", "cape", "tail")


# --- body ---------------------------------------------------------------------------------------
def add_wings(s: Scene, kind: str, neck: Vec, frame: Vec, deep: float, p: Pose) -> None:
    """Folded beside the back when still; they open with the pose."""
    lift = p["wing"] * 0.5 + abs(p["sway"]) * 0.4
    if kind == "butterfly":  # two pairs of thin round wings with a pale heart, shut and open again
        for sign in (-1, 1):
            w = frame @ rot_y(sign * (52 - lift))
            root = neck + frame @ vec(sign * 0.03, -0.09, -deep * 1.0)
            for name, out, high, long, wide, tilt in (("fore", 0.165, 0.110, 0.180, 0.092, 36),
                                                      ("rear", 0.115, -0.090, 0.125, 0.074, -34)):
                turn = w @ rot_z(sign * tilt)
                at = root + w @ vec(sign * out, high, -0.02)
                layer = f"wing_{'l' if sign > 0 else 'r'}"
                s.ellipsoid(at, (long, wide, 0.014), "wing", layer, turn, layer + name)
                s.ellipsoid(at + turn @ vec(sign * 0.045, 0, 0), (long * 0.48, wide * 0.52, 0.020),
                            "eye_white", layer, turn, layer + name + "heart")
        return
    for sign in (-1, 1):
        w = frame @ rot_y(sign * 34) @ rot_z(sign * (8 + lift))
        root = neck + frame @ vec(sign * 0.045, -0.07, -deep * 0.95)
        elbow = root + w @ vec(sign * 0.17, 0.13, -0.03)
        tip = elbow + w @ vec(sign * 0.17, -0.05, -0.03)
        layer = f"wing_{'l' if sign > 0 else 'r'}"
        rows = 10 if kind == "bat" else 7
        for i, t in enumerate(np.linspace(0.06, 1, rows)):
            on = root + (elbow - root) * min(t * 2, 1) + (tip - elbow) * max(t * 2 - 1, 0)
            if kind == "bat":
                drop = 0.17 * (1 - 0.35 * t) * (0.70 + 0.30 * abs(np.cos(t * 3 * np.pi)))
                s.ellipsoid(on + w @ vec(0, -drop * 0.8, 0), (0.030, drop, 0.012), "wing", layer, w,
                            layer + "skin")
            else:
                drop = 0.10 + 0.10 * np.sin(np.pi * (0.25 + 0.6 * t))
                s.ellipsoid(on + w @ vec(sign * 0.02 * t, -drop * 0.85, -0.004 * i), (0.034, drop,
                                                                                      0.014),
                            "wing", layer, w @ rot_z(sign * 14 * t), f"{layer}{i}")
        bone = "skin" if kind == "bat" else "wing"
        s.tube(root, elbow, 0.026, 0.024, bone, layer, layer)
        s.tube(elbow, tip, 0.024, 0.010, bone, layer, layer)


def add_belly(s: Scene, size: float, at: Vec, frame: Vec, wide: float, deep: float, mat: str) -> None:
    s.ellipsoid(at + frame @ vec(0, 0, deep * 0.55 * size),
                (wide * (1 + 0.42 * size), wide * (0.80 + 0.30 * size), deep * (1 + 0.80 * size)), mat,
                "body", frame, "torso")


def add_clothes(
    s: Scene, outfit: str, hips: Vec, neck: Vec, root: Vec, chest: Vec, wide: float, deep: float,
    legs: float, p: Pose,
) -> None:
    """The parts of a dress, a coat or overalls that the plain torso does not have."""
    long = float(np.linalg.norm(neck - hips))
    stride = abs(p["leg_r"] - p["leg_l"]) / 60
    sway = root @ rot_x(-p["sway"] * 0.25)
    if outfit in ("dress", "skirt"):
        depth = legs * (0.66 if outfit == "dress" else 0.46)
        cloth = "cloth" if outfit == "dress" else "pants"
        for t in np.linspace(0, 1, 9):
            spread = 0.84 + 0.86 * t**0.8
            s.ellipsoid(hips + sway @ vec(0, 0.03 - depth * t, 0),
                        (wide * spread, 0.040, deep * spread * (1.06 + 0.25 * stride * t)), cloth,
                        "body", root, "skirt", (1, 0, 1))
        s.ellipsoid(hips + sway @ vec(0, 0.018 - depth, 0),
                    (wide * 1.70, 0.022, deep * 1.72 * (1.06 + 0.25 * stride)), "trim", "body", root,
                    "hem", (1, 0, 1))
        s.ellipsoid(hips + root @ vec(0, long * 0.14, 0), (wide * 0.92, 0.030, deep * 1.04), "cape",
                    "body", root, "sash")
    elif outfit == "coat":
        depth = legs * 0.70
        for t in np.linspace(0, 1, 7):
            spread = 0.98 + 0.26 * t
            for sign in (-1, 1):  # two tails, open in front
                s.ellipsoid(hips + sway @ vec(sign * wide * 0.46 * spread, 0.02 - depth * t,
                                              -deep * 0.18),
                            (wide * 0.56 * spread, 0.040, deep * spread * (1.02 + 0.3 * stride * t)),
                            "cloth", "body", root, f"tail{sign}", (1, 0, 1))
        for t in np.linspace(0.08, 0.92, 8):  # the shirt between the lapels
            s.ellipsoid(hips + (neck - hips) * t + chest @ vec(0, 0, deep * 0.84),
                        (wide * (0.16 + 0.26 * t), long * 0.10, deep * 0.24), "inner", "body", chest,
                        "shirt", (1, 0.2, 1))
    elif outfit == "overalls":
        for t in np.linspace(0, 0.52, 5):
            s.ellipsoid(hips + (neck - hips) * t, (wide * (0.98 + 0.05 * t), long * 0.14, deep * 1.07),
                        "cloth", "body", chest, "bib", (1, 0.1, 1))
        for sign in (-1, 1):
            for z in (1, -1):
                s.tube(hips + (neck - hips) * 0.50 + chest @ vec(sign * wide * 0.52, 0, z * deep * 0.95),
                       neck + chest @ vec(sign * wide * 0.56, -long * 0.02, z * deep * 0.25), 0.022,
                       0.022, "cloth", "body", f"strap{sign}")
            s.ellipsoid(hips + (neck - hips) * 0.54 + chest @ vec(sign * wide * 0.52, 0, deep * 1.06),
                        (0.020,) * 3, "gold", "body", chest, "button")
