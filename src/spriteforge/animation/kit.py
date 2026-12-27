"""What goes on top of the clothes: packs, veils, machine parts, camouflage and enchanted blades.

``at`` gives points around the head in units of its radius, ``chest`` the frame of the chest.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.render.raster import Scene, Vec, rot_z, vec

At = Callable[[float, float, float], Vec]


def add_kit(
    s: Scene, extras: list[str], at: At, f: Vec, r: float, sway: float, neck: Vec, chest: Vec,
    wide: float, deep: float,
) -> None:
    if "veil" in extras:  # a net that hangs from the brim of the hat, with the face behind it
        for i in range(1, 8):  # none before the eyes
            a = 2 * np.pi * i / 8
            x, z = 1.16 * float(np.sin(a)), 1.16 * float(np.cos(a))
            s.tube(at(x, 0.30, z), at(x * 0.94, -0.92, z * 0.94), r * 0.05, r * 0.05, "mesh",
                   "headgear", "net")
        for y in (-0.98,):
            for i in range(30):
                a = 2 * np.pi * i / 30
                s.ellipsoid(at(1.12 * np.sin(a), y, 1.12 * np.cos(a)), (r * 0.13, r * 0.07, r * 0.13),
                            "mesh", "headgear", f, "net")
    back = neck + chest @ vec(0, -0.150, -deep * 1.45)
    if "jetpack" in extras:
        for sign in (-1, 1):
            tank = back + chest @ vec(sign * wide * 0.60, 0, 0)
            s.tube(tank - chest @ vec(0, 0.105, 0), tank + chest @ vec(0, 0.085, 0), wide * 0.40,
                   wide * 0.40, "cape", "backpack", f"tank{sign}")
            s.ellipsoid(tank + chest @ vec(0, 0.110, 0), (wide * 0.38, 0.045, wide * 0.38), "metal",
                        "backpack", chest, f"nose{sign}")
            low = tank - chest @ vec(0, 0.125, 0)
            s.tube(low, low - chest @ vec(0, 0.040, 0), wide * 0.22, wide * 0.36, "gunmetal",
                   "backpack", f"nozzle{sign}")
            long = 0.135 + 0.035 * float(np.sin(sway * 1.7 + sign))
            tip = low - chest @ vec(0, 0.045 + long, 0)
            s.tube(low - chest @ vec(0, 0.040, 0), tip, wide * 0.32, 0.008, "flame", "backpack", "fire")
            heart = chest @ vec(0, 0, 0.012)
            s.tube(low - chest @ vec(0, 0.036, 0) - heart, low + (tip - low) * 0.66 - heart,
                   wide * 0.20, 0.006, "flame_core", "backpack", "fire")
        s.box(back + chest @ vec(0, 0, 0.012), (wide * 0.40, 0.055, 0.020), "gunmetal", "backpack",
              chest, "frame")
    if "air_tank" in extras:
        s.tube(back - chest @ vec(0, 0.115, 0), back + chest @ vec(0, 0.090, 0), wide * 0.52,
               wide * 0.52, "boots", "backpack", "tank")
        s.ellipsoid(back + chest @ vec(0, 0.100, 0), (wide * 0.50, 0.045, wide * 0.50), "boots",
                    "backpack", chest, "tank")
        s.tube(back + chest @ vec(0, 0.130, 0), back + chest @ vec(0, 0.180, 0), 0.020, 0.024,
               "metal", "backpack", "valve")
        for y in (-0.060, 0.045):
            s.ellipsoid(back + chest @ vec(0, y, 0), (wide * 0.56, 0.014, wide * 0.56), "outline",
                        "backpack", chest, f"band{y}")
        s.tube(back + chest @ vec(0, 0.160, 0), at(0.92, -0.45, 0.10), 0.016, 0.016, "outline",
               "headgear", "hose")
        s.tube(at(0.92, -0.45, 0.10), at(0.26, -0.55, 0.96), 0.016, 0.016, "outline", "headgear",
               "hose")
        s.ellipsoid(at(0, -0.55, 0.98), (r * 0.30, r * 0.20, r * 0.18), "outline", "headgear", f,
                    "mouth")
    if "ghillie" in extras:  # leaves and strips of cloth from head to knee
        rng = np.random.default_rng(7)
        for i in range(46):
            a, high = rng.uniform(0, 2 * np.pi), rng.uniform(-0.40, 0.02)
            out = 1.20 - 0.35 * (high > -0.05)
            root = neck + chest @ vec(wide * out * np.sin(a), high, deep * out * np.cos(a))
            turn = chest @ rot_z(float(rng.uniform(-28, 28)))
            s.ellipsoid(root, (0.022, 0.052, 0.022), ("leaf", "hat", "straw")[i % 3], "body", turn,
                        f"strip{i % 5}")
        for i in range(34):
            a, up = rng.uniform(0, 2 * np.pi), rng.uniform(0.05, 1.0)
            flat = float(np.sqrt(1 - up * up))
            if up < 0.45 and np.cos(a) > 0.45:
                continue  # the face stays free
            s.ellipsoid(at(1.10 * flat * np.sin(a), 1.10 * up, 1.10 * flat * np.cos(a)),
                        (r * 0.18, r * 0.30, r * 0.18), ("leaf", "hat", "straw")[i % 3], "headgear",
                        f @ rot_z(float(rng.uniform(-40, 40))), f"leaf{i % 5}")
    if "cyborg" in extras:  # half of the face is metal, with a lens that glows
        s.ellipsoid(at(0.44, -0.08, 0.42), (r * 0.60, r * 0.78, r * 0.62), "armor", "headgear", f,
                    "plate")
        s.ellipsoid(at(0.40, -0.12, 0.98), (r * 0.25, r * 0.25, r * 0.12), "gunmetal", "headgear", f,
                    "socket")
        s.ellipsoid(at(0.40, -0.12, 1.08), (r * 0.16, r * 0.16, r * 0.10), "lens", "headgear", f, "lens")
        s.tube(at(0.95, 0.0, 0.0), at(1.18, 0.0, 0.0), r * 0.24, r * 0.20, "gunmetal", "headgear", "ear")
        s.ellipsoid(neck + chest @ vec(0, -0.110, deep * 1.02), (0.034, 0.034, 0.020), "lens", "body",
                    chest, "core")


def enchant(s: Scene, sway: float, fire: bool) -> None:
    """Colour the blade, or the wood of a bow, and let flames or sparks come off it."""
    parts = [p for p in s.prims if p.layer == "weapon"]
    blade = [p for p in parts if p.material in ("metal", "glow")] or [
        p for p in parts if p.material == "wood"]
    for prim in blade:
        prim.material = "enchant"
    if not blade:
        return
    spots = [p.center for p in blade]
    axis = max((b - a for a in spots for b in spots), key=lambda gap: float(np.linalg.norm(gap)))
    middle = (np.max(spots, axis=0) + np.min(spots, axis=0)) / 2
    long = float(np.linalg.norm(axis))
    axis = axis if long < 0.16 else axis * 1.15
    for i in range(7 if fire else 4):
        t = (i + 0.5) / (7 if fire else 4) - 0.5
        drift = float(np.sin(sway * 0.9 + 2.3 * i))
        at = middle + axis * t + vec(0.020 * drift, 0.030, 0.016 * np.cos(2.1 * i))
        if fire:
            tall = 0.070 + 0.026 * drift
            s.tube(at, at + vec(0.012 * drift, tall, 0), 0.028, 0.006, "enchant", "weapon", f"flame{i}")
            s.tube(at + vec(0, 0.004, 0.012), at + vec(0, tall * 0.6, 0.012), 0.015, 0.005, "flame_core",
                   "weapon", f"flame{i}")
        else:
            s.ellipsoid(at + vec(0.045 * (-1) ** i, 0.012 * drift, 0), (0.014,) * 3, "eye_white",
                        "weapon", group=f"spark{i}")


def crawling(p: dict[str, float]) -> dict[str, float]:
    """On hands and knees: the trunk level, the head up, one arm with the opposite knee."""
    step = p["leg_r"]
    return {**p, "lean": 80.0, "head": -92.0, "twist": 0.0, "bob": 0.0, "lift": 0.0, "leg_out": 6.0,
            "leg_r": 0.55 * step, "leg_l": 0.55 * p["leg_l"], "knee_r": 88.0, "knee_l": 88.0,
            "arm_r": 80 - 0.5 * step, "arm_l": 80 - 0.5 * p["leg_l"], "elbow_r": 0.0, "elbow_l": 0.0,
            "arm_r_out": 6.0, "arm_l_out": 6.0}
