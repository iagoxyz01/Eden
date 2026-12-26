"""Bosses for games seen from the side: a walking war machine and a battleship.

They read the same pose as everyone else, so every clip works: ``draw`` attacks, ``flash`` fires,
``charge`` lights the core and ``fall`` breaks them down.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.rig import Pose, Posed, _finish, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.equipment import add_flash
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec


def _gone(p: Pose) -> float:
    return float(np.clip(p["fall"] / 88, 0, 1))


def _mecha(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead, bulk = Scene(), _gone(p), b_bulk(spec)
    crouch = 0.05 * float(np.clip(p["squash"], 0, 1.4)) + 0.20 * dead
    f = rot_x(p["lean"] * 0.5 + 24 * dead) @ rot_y(p["twist"] * 0.4) @ rot_z(9 * dead)
    hips = vec(0, 0.40 - crouch, 0)
    for side, sign in (("r", -1), ("l", 1)):
        swing, knee = np.radians(p[f"leg_{side}"] * 0.9), max(p[f"knee_{side}"], 0) / 90
        hip = hips + vec(sign * 0.17 * bulk, 0, 0)
        foot = vec(sign * 0.20 * bulk, 0.05 + 0.16 * knee, 0.34 * float(np.sin(swing)))
        mid = (hip + foot) / 2 + vec(sign * 0.02, 0.05, -0.13 - 0.05 * crouch)  # bird-like legs
        name = f"leg_{side}"
        s.ellipsoid(hip, (0.075, 0.085, 0.085), "gunmetal", name, group="hip")
        s.tube(hip, mid, 0.070, 0.058, "armor", name, "thigh")
        s.ellipsoid(mid, (0.066,) * 3, "gunmetal", name, group="knee")
        s.tube(mid, foot + vec(0, 0.03, -0.01), 0.046, 0.055, "gunmetal", name, "shin")
        s.box(foot + vec(0, -0.015, 0.035), (0.082, 0.035, 0.125), "armor", name, group="foot")
        for toe in (-0.045, 0.045):
            s.box(foot + vec(toe, -0.022, 0.175), (0.027, 0.027, 0.04), "gunmetal", name, group="toe")
    s.ellipsoid(hips, (0.16 * bulk, 0.075, 0.13), "gunmetal", "body", group="waist")
    c = hips + f @ vec(0, 0.24, 0.02)
    s.ellipsoid(c, (0.25 * bulk, 0.19, 0.23), "armor", "body", f, "hull")
    s.box(c + f @ vec(0, -0.10, 0.02), (0.19 * bulk, 0.06, 0.17), "armor", "body", f, "hull")
    s.ellipsoid(c + f @ vec(0, -0.03, 0), (0.256 * bulk, 0.026, 0.236), "cape", "body", f, "stripe")
    hot = max(p["charge"], p["flash"], 0.35 * p["draw"])
    lit = "glow" if p["eyes"] > 0.5 and dead < 0.8 else "outline"
    s.ellipsoid(c + f @ vec(0, -0.075, 0.185), (0.085, 0.07, 0.05), "gunmetal", "body", f, "socket")
    s.ellipsoid(c + f @ vec(0, -0.075, 0.215), (0.045 + 0.02 * hot, 0.045 + 0.02 * hot, 0.04), lit,
                "body", f, "core")
    head = c + f @ vec(0, 0.17, 0.10)
    s.ellipsoid(head, (0.115, 0.085, 0.125), "gunmetal", "head", f, "skull")
    s.box(head + f @ vec(0, 0.012, 0.112), (0.082, 0.021, 0.022), lit, "head", f, "visor")
    s.box(head + f @ vec(0, 0.065, 0.02), (0.085, 0.024, 0.10), "armor", "head", f, "brow")
    for sign in (-1, 1):
        s.tube(head + f @ vec(sign * 0.09, 0.05, 0), head + f @ vec(sign * 0.17, 0.17, -0.06), 0.024,
               0.007, "bone", "head", f"horn{sign}")
    tip = c
    for side, sign in (("r", -1), ("l", 1)):
        root = c + f @ vec(sign * 0.29 * bulk, 0.07, 0)
        name = f"arm_{side}"
        s.ellipsoid(root, (0.095, 0.105, 0.12), "armor", name, f, "pauldron")
        s.ellipsoid(root + f @ vec(0, 0.02, 0), (0.099, 0.024, 0.124), "cape", name, f, "band")
        # A gun arm that points where the pose aims, or swings with a blow.
        raise_ = 60 * p["draw"] if p["draw"] > 0.2 else 0.3 * p[f"arm_{side}"]
        aim = float(np.clip(p["aim"] - 88, -30, 80)) if p["draw"] > 0.2 else 0.0
        g = f @ rot_x(66 - raise_ + 18 * dead - aim)
        kick = -0.05 * p["flash"]
        s.tube(root, root + g @ vec(0, 0, 0.17 + kick), 0.052, 0.056, "gunmetal", name, "elbow")
        s.ellipsoid(root + g @ vec(0, 0, 0.21 + kick), (0.078, 0.078, 0.11), "armor", name, g, "housing")
        end = root + g @ vec(0, 0, 0.43 + kick)
        s.tube(root + g @ vec(0, 0, 0.28 + kick), end, 0.044, 0.040, "gunmetal", name, "barrel")
        s.ellipsoid(end, (0.056, 0.056, 0.022), "metal", name, g, "muzzle")
        if p["flash"] > 0.05:
            add_flash(s, end, g @ vec(0, 0, 1), g @ vec(0, 1, 0), 0.10 * p["flash"])
        tip = end if sign < 0 else tip
        pod = c + f @ vec(sign * 0.17 * bulk, 0.21, -0.12)
        s.box(pod, (0.062, 0.058, 0.085), "metal", "body", f @ rot_x(-16), f"pod{sign}")
        for x, y in ((-0.027, -0.024), (0.027, -0.024), (-0.027, 0.024), (0.027, 0.024)):
            s.ellipsoid(pod + f @ rot_x(-16) @ vec(x, y, 0.086), (0.018, 0.018, 0.012), "cape", "body",
                        f, f"tube{sign}{x}{y}")
    return _finish(Posed(s, {"head": head, "chest": c, "weapon_tip": tip}), p["lift"] * 1.2)


def _battleship(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead, bulk = Scene(), _gone(p), b_bulk(spec)
    f = rot_x(p["lean"] * 0.25 + 20 * dead) @ rot_z(14 * dead)
    c = vec(0, 0.32, 0)

    def at(x: float, y: float, z: float) -> Vec:
        return c + f @ vec(x * bulk, y, z)

    for z in np.linspace(-0.36, 0.34, 17):  # a long hull, tall at the back and sharp in front
        t = (float(z) + 0.36) / 0.70
        r = 0.155 * (1 - 0.62 * t ** 2.2)
        s.ellipsoid(at(0, 0.02 * t, float(z)), (r * 1.15 * bulk, r, 0.045), "armor", "body", f, "hull",
                    (1, 1, 0.25))
        s.ellipsoid(at(0, -r * 0.55, float(z)), (r * 0.95 * bulk, r * 0.60, 0.045), "gunmetal", "body",
                    f, "keel", (1, 1, 0.25))
    s.tube(at(0, 0.02, 0.30), at(0, 0.0, 0.50), 0.055, 0.010, "metal", "body", "ram")
    for deck, w, h in ((-0.20, 0.10, 0.075), (-0.22, 0.075, 0.15), (-0.24, 0.05, 0.215)):  # bridge
        s.box(at(0, 0.10 + h * 0.5, deck), (w * bulk, h * 0.5 + 0.02, 0.10 - 0.02 * (h > 0.1)), "metal",
              "head", f, f"deck{h}")
    lit = "glow" if p["eyes"] > 0.5 and dead < 0.8 else "outline"
    for h in (0.175, 0.245):
        s.box(at(0, h, -0.215), (0.080 * bulk, 0.012, 0.105 - 0.2 * (h - 0.175)), lit, "head", f,
              "windows")
    s.tube(at(0, 0.30, -0.26), at(0, 0.42, -0.30), 0.012, 0.007, "metal", "head", "mast")
    s.ellipsoid(at(0, 0.43, -0.30), (0.018,) * 3, "flame", "head", f, "beacon")
    s.box(at(0, 0.03, -0.02), (0.186 * bulk, 0.024, 0.20), "cape", "body", f, "stripe")
    hot = max(p["charge"], p["draw"], p["flash"])
    for sign in (-1, 1):
        core = at(sign * 0.13, -0.035, 0.14)
        s.ellipsoid(core, (0.06, 0.062, 0.075), "gunmetal", "body", f, f"socket{sign}")
        size = 0.036 + 0.018 * hot
        s.ellipsoid(core + f @ vec(sign * 0.045, 0, 0.01), (size, size, size * 1.1), lit, "body", f,
                    f"core{sign}")
        s.tube(at(sign * 0.13, 0.0, -0.18), at(sign * 0.34, -0.10, -0.33), 0.055, 0.02, "armor",
               "wing_l" if sign > 0 else "wing_r", "fin", flat=0.5, rot=f)
        burn = (0.10 + 0.035 * float(np.sin(np.radians(p["wing"] * 4)))) * (1 - dead)
        pipe = at(sign * 0.085, -0.01, -0.38)
        s.tube(at(sign * 0.085, -0.01, -0.30), pipe, 0.066, 0.056, "gunmetal", "body", f"engine{sign}")
        if burn > 0.02:
            s.tube(pipe, pipe - f @ vec(0, 0, burn * 1.5), 0.046, 0.010, "flame", "flame", "jet")
            s.tube(pipe, pipe - f @ vec(0, 0, burn * 0.8), 0.028, 0.008, "flame_core", "flame", "jet")
    tip = c
    aim = float(np.clip(p["aim"] - 88, -20, 60)) if p["draw"] > 0.2 else 0.0
    for along, y, up in ((0.03, 0.155, 1), (0.19, 0.115, 1), (-0.05, -0.165, -1)):  # gun turrets
        base, g = at(0, y, along), f @ rot_x(-aim * up)
        s.ellipsoid(base, (0.062, 0.042, 0.066), "metal", "weapon", f, f"turret{along}")
        for x in (-0.024, 0.024):
            end = base + g @ vec(x, 0.012 * up, 0.17 - 0.03 * p["flash"])
            s.tube(base + g @ vec(x, 0.012 * up, 0.03), end, 0.017, 0.015, "gunmetal", "weapon",
                   f"gun{along}{x}")
        if p["flash"] > 0.05:
            add_flash(s, end, g @ vec(0, 0, 1), g @ vec(0, 1, 0), 0.065 * p["flash"])
        tip = end
    return _finish(Posed(s, {"head": at(0, 0.2, -0.2), "chest": c, "weapon_tip": tip}),
                   (0.12 + p["bob"] * 1.5 + p["lift"] * 0.4) * (1 - dead))


BOSSES: dict[str, Callable[[CharacterSpec, Pose], Posed]] = {
    "mecha": _mecha, "battleship": _battleship}
