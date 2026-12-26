"""Enemies for games seen from the side: mushroom, shell walker, turret, drone and fish.

Each one reads the same pose as a person, so every clip of a genre works for it: legs step, ``wing``
flaps, ``draw`` attacks, ``flash`` fires and ``fall`` ends the body.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.rig import Pose, Posed, _creature_eyes, _finish, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.equipment import add_crown, add_flash
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec


def _gone(p: Pose) -> float:
    return float(np.clip(p["fall"] / 88, 0, 1))


def _hop(p: Pose) -> float:
    return abs(p["leg_r"] - p["leg_l"]) / 60


def _feet(s: Scene, p: Pose, f: Vec, apart: float, up: float, size: float, mat: str) -> None:
    """Two stubby feet that step with the legs of the pose."""
    for side, sign in (("r", -1), ("l", 1)):
        step = np.radians(p[f"leg_{side}"])
        lift = max(p[f"knee_{side}"], 0) / 90 * size * 1.1
        at = f @ vec(sign * apart, up + lift, float(np.sin(step)) * size * 2.6)
        s.ellipsoid(at, (size * 0.85, size * 0.7, size * 1.3), mat, f"leg_{side}", f)


def _mushroom(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead, bulk = Scene(), _gone(p), b_bulk(spec)
    f = rot_x(p["lean"] * 0.6 + 70 * dead)
    sq = 1 - 0.20 * float(np.clip(p["squash"], -1, 1.3))
    body = vec(0, 0.22, 0)
    s.ellipsoid(f @ body, (0.19 * bulk, 0.20 * sq, 0.18 * bulk), "bone", "body", f)
    top = body + vec(0, 0.20 * sq + 0.02 * p["draw"], 0)
    wide = (0.33 + 0.03 * (1 - sq)) * bulk
    cap = f @ rot_x(-p["sway"] * 0.12)
    s.ellipsoid(f @ (top + vec(0, 0.03, 0)), (wide, 0.075, wide * 0.94), "skin", "head", cap, "cap")
    s.ellipsoid(f @ (top + vec(0, 0.07, 0)), (wide * 0.94, 0.21 * sq, wide * 0.88), "skin", "head",
                cap, "cap")
    for turn, up, size in ((20, 28, 0.075), (95, 22, 0.085), (160, 34, 0.06), (235, 25, 0.08),
                           (300, 32, 0.07), (60, 66, 0.06)):
        d = rot_y(turn) @ rot_x(-up) @ vec(0, 0, 1)
        s.ellipsoid(f @ (top + vec(0, 0.07, 0)) + cap @ (d * vec(wide, 0.21 * sq, wide) * 0.92),
                    (size, size * 0.8, size), "eye_white", "head", cap, "spots")
    _creature_eyes(s, f @ body, f, (0.185 * bulk, 0.195, 0.175 * bulk), p, 0.042, 0.066, 26, 8)
    s.box(f @ (body + vec(0, -0.075, 0.165 * bulk)), (0.06, 0.012 + 0.03 * p["draw"], 0.02),
          "outline", "body", f, "body")
    for sign in (-1, 1):
        s.box(f @ (body + vec(sign * 0.035, -0.063, 0.178 * bulk)), (0.011, 0.02, 0.012), "eye_white",
              "body", f, "body")
    if spec.equipment.headgear == "crown":
        add_crown(s, f @ (top + vec(0, 0.07, 0)) + cap @ vec(0, 0.19 * sq, 0), cap, 0.15)
    _feet(s, p, f, 0.095, 0.03, 0.07, "boots")
    return _finish(Posed(s, {"head": f @ top, "chest": f @ body}), p["lift"] * 2 + 0.02 * _hop(p))


def _shell(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead, bulk = Scene(), _gone(p), b_bulk(spec)
    f = rot_x(p["lean"] * 0.3) @ rot_z(180 * dead)
    c = vec(0, 0.21, 0)
    tuck = float(np.clip(p["draw"], 0, 1))  # it attacks by rolling into its shell
    s.ellipsoid(c, (0.25 * bulk, 0.20, 0.29 * bulk), "cloth", "body", f, "dome")
    s.ellipsoid(c + f @ vec(0, -0.075, 0), (0.27 * bulk, 0.055, 0.32 * bulk), "belly", "body", f,
                "rim")
    for turn, up in ((0, 82), (0, 38), (180, 38), (90, 40), (270, 40), (45, 12), (135, 12),
                     (225, 12), (315, 12)):
        d = f @ rot_y(turn) @ rot_x(-up) @ vec(0, 0, 1)
        base = c + d * vec(0.23 * bulk, 0.18, 0.26 * bulk)
        s.tube(base, base + d * (0.11 + 0.03 * tuck), 0.047, 0.006, "bone", "spikes", f"p{turn}{up}")
    reach = 0.12 * (1 - tuck)
    head = c + f @ vec(0, 0.0 + 0.02 * p["bob"], 0.24 * bulk + reach)
    s.tube(c + f @ vec(0, -0.03, 0.2), head, 0.07, 0.075, "skin", "head", "neck")
    s.ellipsoid(head, (0.105, 0.10, 0.12), "skin", "head", f, "skull")
    s.ellipsoid(head + f @ vec(0, -0.03, 0.085), (0.075, 0.05, 0.07), "belly", "head", f, "skull")
    _creature_eyes(s, head, f, (0.103, 0.098, 0.118), p, 0.026, 0.044, 42, 26)
    for z in (-0.17, 0.15):
        flip = 1 if z > 0 else -1
        q = {**p, "leg_r": p["leg_r"] * 0.6 * flip, "leg_l": p["leg_l"] * 0.6 * flip}
        part = Scene()
        _feet(part, q, np.eye(3), 0.15 * bulk, 0.045, 0.055, "skin")
        for prim in part.prims:
            prim.center = f @ (prim.center + vec(0, -0.0, z) - c) + c
            prim.layer = prim.group = f"{prim.layer}{'f' if z > 0 else 'b'}"
        s.prims += part.prims
    s.tube(c + f @ vec(0, -0.07, -0.28 * bulk), c + f @ vec(0, -0.05, -0.41 * bulk), 0.04, 0.008,
           "skin", "tail")
    return _finish(Posed(s, {"head": head, "chest": c}), p["lift"] * 2)


def _hedgehog(spec: CharacterSpec, p: Pose) -> Posed:
    """A coat of spines swept back over a pale face with a pointed snout."""
    s, dead, bulk = Scene(), _gone(p), b_bulk(spec)
    f = rot_x(p["lean"] * 0.4) @ rot_z(180 * dead)
    c = vec(0, 0.23, 0)
    curl = float(np.clip(p["draw"], 0, 1))  # it attacks with its spines on end
    s.ellipsoid(c + f @ vec(0, -0.03, 0.03), (0.19 * bulk, 0.15, 0.25 * bulk), "belly", "body", f)
    s.ellipsoid(c + f @ vec(0, 0.02, -0.03), (0.215 * bulk, 0.175, 0.25 * bulk), "hair", "body", f,
                "coat")
    for row, (up, count) in enumerate(((8, 9), (32, 8), (56, 6), (80, 3))):
        for n in range(count):
            turn = 55 + 250 * (n + 0.5 * (row % 2)) / max(count - 1, 1)  # open towards the face
            if up == 80:
                turn = 60 + 120 * n
            d = rot_y(turn) @ rot_x(-up) @ vec(0, 0, 1)
            base = c + f @ (vec(0, 0.02, -0.03) + d * vec(0.20 * bulk, 0.16, 0.23 * bulk))
            swept = d + vec(0, 0.25, -0.75 * (1 - curl))
            out = f @ (swept / np.linalg.norm(swept))
            s.tube(base, base + out * (0.13 + 0.03 * curl), 0.050, 0.006, "hair", "spikes",
                   f"p{row}{n}")
    head = c + f @ vec(0, -0.02 + 0.02 * p["bob"], 0.25 * bulk - 0.05 * curl)
    s.ellipsoid(head, (0.125, 0.120, 0.115), "skin", "head", f, "skull")
    snout = head + f @ vec(0, -0.030, 0.165)
    s.tube(head + f @ vec(0, -0.025, 0.05), snout, 0.075, 0.026, "skin", "head", "skull")
    s.ellipsoid(snout + f @ vec(0, 0.008, 0.016), (0.030, 0.028, 0.026), "outline", "head", f, "nose")
    for sign in (-1, 1):
        s.ellipsoid(head + f @ vec(sign * 0.090, 0.100, -0.015), (0.038, 0.042, 0.022), "belly", "head",
                    f, f"ear{sign}")
    _creature_eyes(s, head, f, (0.123, 0.118, 0.113), p, 0.026, 0.044, 40, 22)
    for z in (-0.13, 0.13):
        flip = 1 if z > 0 else -1
        q = {**p, "leg_r": p["leg_r"] * 0.6 * flip, "leg_l": p["leg_l"] * 0.6 * flip}
        part = Scene()
        _feet(part, q, np.eye(3), 0.11 * bulk, 0.045, 0.048, "skin")
        for prim in part.prims:
            prim.center = f @ (prim.center + vec(0, 0, z) - c) + c
            prim.layer = prim.group = f"{prim.layer}{'f' if z > 0 else 'b'}"
        s.prims += part.prims
    return _finish(Posed(s, {"head": head, "chest": c}), p["lift"] * 2)


def _turret(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead = Scene(), _gone(p)
    for a in range(0, 360, 90):  # legs with claws that hold the floor
        d = rot_y(a + 45) @ vec(0, 0, 1)
        s.tube(vec(0, 0.17, 0), d * 0.20 + vec(0, 0.12, 0), 0.035, 0.03, "gunmetal", "leg_r", f"a{a}")
        s.tube(d * 0.20 + vec(0, 0.12, 0), d * 0.27 + vec(0, 0.02, 0), 0.034, 0.022, "metal", "leg_r",
               f"b{a}")
    s.ellipsoid(vec(0, 0.17, 0), (0.13, 0.05, 0.13), "gunmetal", "body", group="ring")
    aim = p["aim"] - 88 if p["draw"] > 0.2 else 0.0
    f = rot_x(-float(np.clip(aim, -20, 70)) + 34 * dead + p["lean"] * 0.35)
    kick = -0.05 * p["flash"]
    c = vec(0, 0.33 - 0.06 * dead - 0.03 * max(p["squash"], 0), 0)
    s.ellipsoid(c, (0.165, 0.14, 0.175), "armor", "head", f, "dome")
    s.ellipsoid(c + f @ vec(0, -0.02, 0), (0.172, 0.035, 0.182), "cape", "head", f, "band")
    lit = "glow" if p["eyes"] > 0.5 else "outline"
    s.ellipsoid(c + f @ vec(-0.085, 0.045, 0.135), (0.045, 0.045, 0.03), lit, "head", f, "lens")
    s.ellipsoid(c + f @ vec(0.085, 0.045, 0.135), (0.045, 0.045, 0.03), lit, "head", f, "lens")
    muzzle = c + f @ vec(0, -0.03, 0.37 + kick)
    s.tube(c + f @ vec(0, -0.03, 0.12 + kick), muzzle, 0.05, 0.042, "gunmetal", "weapon", "barrel")
    for back in (0.06, 0.045, 0.03):
        s.ellipsoid(muzzle - f @ vec(0, 0, back), (0.064, 0.064, 0.014), "metal", "weapon", f, "muzzle")
    s.tube(c + f @ vec(0, 0.12, -0.05), c + f @ vec(0, 0.24, -0.09), 0.012, 0.01, "metal", "head",
           "antenna")
    s.ellipsoid(c + f @ vec(0, 0.25, -0.09), (0.024,) * 3, "flame", "head", f, "tip")
    fire = max(p["flash"], p["charge"] * 0.7)
    if fire > 0.05:
        add_flash(s, muzzle, f @ vec(0, 0, 1), f @ vec(0, 1, 0), 0.11 * fire)
    return _finish(Posed(s, {"head": c, "chest": c, "weapon_tip": muzzle}), 0)


def _drone(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead = Scene(), _gone(p)
    f = rot_x(p["lean"] * 0.8 + 25 * dead) @ rot_z(28 * dead)
    c = vec(0, 0.24, 0)
    s.ellipsoid(c, (0.19, 0.15, 0.19), "armor", "body", f, "hull")
    s.ellipsoid(c + f @ vec(0, -0.02, 0), (0.197, 0.028, 0.197), "gunmetal", "body", f, "seam")
    s.ellipsoid(c + f @ vec(0, 0.0, 0.13), (0.10, 0.095, 0.085), "outline", "body", f, "socket")
    lit = "glow" if p["eyes"] > 0.5 else "gunmetal"
    s.ellipsoid(c + f @ vec(0, 0.0, 0.18), (0.058 + 0.02 * p["draw"],) * 3, lit, "head", f, "lens")
    beat = float(np.cos(np.radians(p["wing"] * 4)))
    for sign in (-1, 1):
        arm = c + f @ vec(sign * 0.17, 0.06, -0.02)
        hub = c + f @ vec(sign * 0.29, 0.15, -0.02)
        s.tube(arm, hub, 0.028, 0.024, "gunmetal", "body", f"arm{sign}")
        s.ellipsoid(hub, (0.036, 0.042, 0.036), "cape", "body", f, f"hub{sign}")
        spin = f @ rot_y(90 * beat * (1 - dead) + 45 * sign)
        s.box(hub + f @ vec(0, 0.05, 0), (0.17, 0.010, 0.026), "metal",
              f"wing_{'l' if sign > 0 else 'r'}", spin)
        s.tube(c + f @ vec(sign * 0.08, -0.12, 0.03), c + f @ vec(sign * 0.10, -0.21, 0.07), 0.022,
               0.016, "gunmetal", "body", f"claw{sign}")
    gun = c + f @ vec(0, -0.13, 0.10)
    s.tube(gun, gun + f @ vec(0, -0.02, 0.13), 0.032, 0.024, "gunmetal", "weapon")
    tip = gun + f @ vec(0, -0.02, 0.14)
    fire = max(p["flash"], p["draw"] if p["draw"] > 0.9 else 0, p["charge"] * 0.7)
    if fire > 0.05:
        s.ellipsoid(tip + f @ vec(0, 0, 0.03), (0.055 * fire,) * 3, "glow", "flash", f)
    return _finish(Posed(s, {"head": c, "chest": c, "weapon_tip": tip}),
                   (0.30 + p["bob"] * 2.5 + p["lift"] * 0.6 + 0.02 * beat) * (1 - dead))


def _fish(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead, bulk = Scene(), _gone(p), b_bulk(spec)
    beat = float(np.sin(np.radians(p["sway"] * 4 + (p["leg_r"] - p["leg_l"]) * 1.6)))
    f = rot_x(p["lean"] * 0.5) @ rot_z(180 * dead)
    c = vec(0, 0.24, 0)
    bite = float(np.clip(p["draw"], 0, 1))

    def at(x: float, y: float, z: float) -> Vec:
        bend = 0.22 * beat * max(-z, 0) ** 1.5  # the tail swings, the head stays
        return c + f @ vec(x + bend, y, z)

    for z in np.linspace(-0.27, 0.20, 12):
        t = (z + 0.27) / 0.47
        r = float(0.035 + 0.15 * np.sin(np.pi * min(t * 0.62 + 0.06, 1))) * bulk
        s.ellipsoid(at(0, 0, float(z)), (r * 0.62, r, 0.05), "skin", "body", f, "body", (1, 1, 0.25))
        s.ellipsoid(at(0, -r * 0.42, float(z)), (r * 0.52, r * 0.62, 0.05), "belly", "body", f, "body",
                    (1, 1, 0.25))
    s.ellipsoid(at(0, 0.035 * (1 + bite), 0.23), (0.095 * bulk, 0.10, 0.13), "skin", "head", f, "body")
    s.ellipsoid(at(0, -0.06 - 0.05 * bite, 0.22), (0.085 * bulk, 0.045, 0.13), "belly", "head",
                f @ rot_x(24 * bite), "jaw")
    if bite > 0.15:
        s.ellipsoid(at(0, -0.02, 0.27), (0.07 * bulk, 0.045 * bite, 0.08), "outline", "head", f, "maw")
    for i, tooth in enumerate((0.24, 0.29, 0.335)):
        for sign in (-1, 1):
            s.tube(at(sign * (0.075 - 0.018 * i), -0.01, tooth), at(sign * (0.075 - 0.018 * i),
                   -0.055, tooth), 0.016, 0.005, "eye_white", "head", "teeth")
    for up in (-1, 1):  # tail fin
        s.tube(at(0, 0, -0.27), at(0, 0.15 * up, -0.42), 0.035, 0.018, "wing", "tail", "tail",
               flat=0.5, rot=f)
        s.tube(at(0, 0, -0.30), at(0, 0.08 * up, -0.40), 0.03, 0.02, "wing", "tail", "tail", flat=0.5,
               rot=f)
    for t in np.linspace(0, 1, 6):  # back fin
        s.ellipsoid(at(0, 0.15 * bulk, -0.10 + 0.15 * float(t)), (0.014, 0.04 + 0.055 * float(t), 0.03),
                    "wing", "wing_l", f @ rot_x(-30), "fin")
    flap = f @ rot_z(18 * beat)
    for sign in (-1, 1):
        s.ellipsoid(at(sign * 0.10 * bulk, -0.06, 0.06), (0.018, 0.035, 0.085), "wing", "wing_r",
                    flap @ rot_y(-sign * 28) @ rot_x(28), f"side{sign}")
    _creature_eyes(s, at(0, 0.05, 0.22), f, (0.098 * bulk, 0.09, 0.12), p, 0.030, 0.044, 62, 14)
    return _finish(Posed(s, {"head": at(0, 0, 0.22), "chest": c}),
                   (0.22 + p["bob"] * 2 + p["lift"]) * (1 - dead))


SIDE_FOES: dict[str, Callable[[CharacterSpec, Pose], Posed]] = {
    "mushroom": _mushroom, "hedgehog": _hedgehog, "shell": _shell, "turret": _turret, "drone": _drone,
    "fish": _fish,
}
