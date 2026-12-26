"""Large monsters for the end of a stage: a hydra, a living tree and a scorpion.

They follow the rules of ``creatures``: the front is +z, ``draw`` strikes and ``fall`` tips over.
"""

from __future__ import annotations

import numpy as np

from spriteforge.animation.creatures import Builder, _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, _limb, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

ONE = np.eye(3)


def _hydra_head(s: Scene, p: Pose, root: Vec, side: int, strike: float) -> Vec:
    """One neck and its head. They sway apart, and the middle one bites furthest."""
    sway = 0.03 * np.sin(np.radians(p["sway"] * 4 + 120 * side))
    # Each at its own height and depth, so that three heads show from the sides too.
    ahead = 0.20 - 0.09 * side + (0.10 if side == 0 else 0.05) * strike
    up = (0.42 if side == 0 else 0.28 + 0.05 * side) - 0.12 * strike - p["lean"] / 400
    head = root + vec(side * (0.25 - 0.06 * strike) + sway, up, ahead)
    f = rot_y(side * 24 * (1 - strike)) @ rot_x(10 + p["head"] - 12 * strike)
    layer = f"neck{side}"
    for t in np.linspace(0, 1, 11):
        at = root + (head - root) * vec(np.sin(np.pi / 2 * t), np.sin(np.pi / 2 * t), t * t)
        r = 0.082 - 0.026 * t
        s.ellipsoid(at, (r, r, r), "skin", layer, group="neck")
        s.ellipsoid(at + vec(0, -0.010, 0.018), (r * 0.74, r * 0.8, r * 0.9), "belly", layer,
                    group=f"n{round(t * 5)}")
        if round(t * 10) % 3 == 1:
            s.tube(at + vec(0, r * 0.4, -r * 0.7), at + vec(0, r + 0.02, -r - 0.05), 0.028, 0.006,
                   "hair", layer, f"s{t:.2f}")
    s.ellipsoid(head, (0.080, 0.074, 0.090), "skin", layer, f, "skull")
    s.tube(head + f @ vec(0, -0.005, 0.06), head + f @ vec(0, -0.015, 0.150), 0.058, 0.045, "skin",
           layer, "snout")
    jaw = f @ rot_x(30 * strike)
    s.tube(head + f @ vec(0, -0.045, 0.05), head + jaw @ vec(0, -0.050, 0.135), 0.045, 0.032, "belly",
           layer, "jaw")
    for sign in (-1, 1):
        crest = head + f @ vec(sign * 0.050, 0.050, -0.04)
        s.tube(crest, crest + f @ vec(sign * 0.045, 0.080, -0.08), 0.026, 0.006, "hair", layer,
               f"fin{sign}")
        s.tube(head + f @ vec(sign * 0.030, -0.035, 0.150), head + f @ vec(sign * 0.030, -0.075, 0.155),
               0.012, 0.005, "bone", layer, f"fang{sign}")
    _creature_eyes(s, head, f, (0.079, 0.073, 0.088), p, 0.018, 0.027, 40, 22)
    return head


def _venom(s: Scene, start: Vec, way: Vec, power: float, beat: float, drop: float = 0.10) -> None:
    """A spray of poison that widens as it flies."""
    if power < 0.5:
        return
    for i in range(9):
        t = (i + 0.5) / 9 * (0.55 + 0.45 * power)
        side = 0.045 * t * np.sin(i * 2.4 + beat)
        at = start + way * 0.30 * t + vec(side, 0.03 * np.cos(i * 1.7 + beat) * t - drop * t * t, 0)
        size = 0.020 + 0.036 * t
        s.ellipsoid(at, (size,) * 3, "venom", "flash", group="venom")
        s.ellipsoid(at + vec(0, size * 0.4, size * 0.4), (size * 0.5,) * 3, "venom_core", "flash",
                    group="drop")


def _roots(s: Scene, power: float) -> None:
    """Roots that break out of the ground around whoever stands in front."""
    if power < 0.3:
        return
    for i, turn in enumerate((-52, -26, 0, 26, 52)):
        way = rot_y(turn) @ vec(0, 0, 1)
        foot = way * (0.40 + 0.05 * (i % 2))
        tall = power * (0.34 - 0.05 * (i % 2))
        bend = foot + way * 0.05 + vec(0, tall * 0.6, 0)
        s.tube(foot, bend, 0.044, 0.032, "skin", "flash", f"spike{i}")
        s.tube(bend, bend - way * 0.05 + vec(0, tall * 0.4, 0), 0.032, 0.006, "skin", "flash",
               f"spike{i}")
        for sign in (-1, 1):  # the broken ground
            s.ellipsoid(foot + rot_y(turn) @ vec(sign * 0.055, 0.012, 0), (0.036, 0.022, 0.034), "pants",
                        "flash", group=f"earth{i}{sign}")


def _hydra(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    mid = vec(0, 0.24 + p["bob"], -0.06)
    for t in np.linspace(-1, 1, 7):
        r = (0.185 - 0.035 * abs(t)) * bulk
        at = mid + vec(0, 0.02 * t, 0.17 * t)
        s.ellipsoid(at, (r * 1.12, r, 0.11), "skin", "body", group="trunk", shade=(1, 1, 0.45))
        s.ellipsoid(at - vec(0, 0.040, -0.01), (r * 0.92, r * 0.84, 0.10), "belly", "body",
                    group=f"scale{t:.1f}", shade=(1, 1, 0.45))
    for index, (z, sign, phase) in enumerate(((0.14, -1, "r"), (0.14, 1, "l"), (-0.17, -1, "l"),
                                              (-0.17, 1, "r"))):
        top = mid + vec(sign * 0.17 * bulk, -0.03, z)
        s.ellipsoid(top, (0.075, 0.09, 0.09), "skin", f"leg_{index}")
        _, foot, shin = _limb(s, top, ONE, p[f"leg_{phase}"] * 0.7, -p[f"knee_{phase}"] * 0.6,
                              sign * 12, 0.19, (0.062, 0.052, 0.048), ("skin", "skin"), f"leg_{index}")
        for x in (-0.034, 0, 0.034):
            s.ellipsoid(foot + shin @ vec(x, -0.008, 0.055), (0.016, 0.016, 0.026), "bone",
                        f"leg_{index}", shin, f"claw{index}")
    strike = max(p["draw"], 0)
    chest = mid + vec(0, 0.07, 0.13)
    heads = [_hydra_head(s, p, chest + vec(0.075 * side, 0, -0.03 * abs(side)), side, strike)
             for side in (-1, 1, 0)]
    if not _dead(p):
        for side, head in zip((-1, 1, 0), heads, strict=True):
            way = rot_y(side * 24) @ vec(0, -0.10, 1)
            _venom(s, head + way * 0.17, way, p["charge"], side)
    wag = 0.12 * np.sin(p["sway"] / 7) + 0.05 * _stride(p)
    root = mid + vec(0, 0, -0.20)
    for t in np.linspace(0, 1, 14):
        at = root + vec(wag * np.sin(2.6 * t), -0.16 * t + 0.10 * t * t, -0.30 * t)
        r = 0.105 * (1 - t) + 0.018
        s.ellipsoid(at, (r, r, r), "skin", "tail", shade=(1, 1, 0.5))
        if round(t * 13) % 3 == 1:
            s.tube(at + vec(0, r * 0.7, 0), at + vec(0, r + 0.04, -0.03), 0.028, 0.006, "hair", "tail",
                   f"t{t:.2f}")
    for z in (-0.16, -0.05, 0.06):
        s.tube(mid + vec(0, 0.15 * bulk, z), mid + vec(0, 0.24 * bulk, z - 0.03), 0.036, 0.006, "hair",
               "body", f"b{z}")
    return _end(s, {**p, "draw": 0}, heads[-1], mid, tip=-80)


def _treant(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    lean = rot_x(p["lean"] * 0.6) @ rot_y(p["twist"] * 0.6)
    hips = vec(0, 0.24 + p["bob"], 0)
    for side, sign in (("r", -1), ("l", 1)):
        leg = rot_x(-p[f"leg_{side}"] * 0.7)
        knee = hips + vec(sign * 0.10, -0.02, 0) + leg @ vec(sign * 0.02, -0.10, 0)
        foot = knee + leg @ rot_x(p[f"knee_{side}"] * 0.5) @ vec(0, -0.10, 0)
        s.tube(hips + vec(sign * 0.08, 0, 0), knee, 0.080, 0.062, "skin", f"leg_{side}")
        s.tube(knee, foot, 0.062, 0.058, "skin", f"leg_{side}")
        for turn in (-50, 0, 50, 180):  # roots for toes
            way = rot_y(turn) @ vec(0, 0, 1)
            s.tube(foot, foot + way * 0.11 + vec(0, -0.030, 0), 0.040, 0.014, "skin", f"leg_{side}",
                   f"root{side}{turn}")
    top = hips + lean @ vec(0, 0.36, 0)
    s.tube(hips - vec(0, 0.02, 0), top, 0.165 * bulk, 0.125 * bulk, "skin", "body", "trunk", rot=lean)
    for turn, low, high in ((-150, 0.02, 0.30), (-100, 0.10, 0.34), (-58, 0.00, 0.16), (62, 0.04, 0.20),
                            (105, 0.0, 0.26), (155, 0.12, 0.34), (180, 0.02, 0.18)):
        way = rot_y(turn) @ vec(0, 0, 1)
        wide = (0.158 - 0.04 * low / 0.36) * bulk
        s.tube(hips + lean @ (way * wide + vec(0, low, 0)),
               hips + lean @ (way * (wide - 0.012) + vec(0, high, 0)), 0.013, 0.009, "pants", "body",
               f"bark{turn}")
    s.ellipsoid(hips + lean @ vec(0.0, 0.015, 0.02), (0.170 * bulk, 0.045, 0.160 * bulk), "hair", "body",
                lean, "moss")
    look = lean @ rot_x(p["head"] * 0.5) @ rot_y(p["head_turn"] * 0.5)
    face = hips + lean @ vec(0, 0.23, 0)
    out = 0.142 * bulk
    for sign in (-1, 1):
        s.ellipsoid(face + look @ vec(sign * 0.060, 0.030, out - 0.018), (0.042, 0.040, 0.030), "pants",
                    "body", look, f"socket{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(face + look @ vec(sign * 0.060, 0.026, out + 0.010), (0.022, 0.024, 0.014),
                        "eye",
                        "face", look, "eye")
        s.tube(face + look @ vec(sign * 0.018, 0.062, out + 0.008),
               face + look @ vec(sign * 0.105, 0.092, out - 0.030), 0.018, 0.012, "skin", "body",
               f"brow{sign}")
    s.tube(face + look @ vec(0, 0.03, out), face + look @ vec(0, -0.030, out + 0.045), 0.022, 0.018,
           "skin", "body", "nose")
    gape = 0.016 + 0.030 * max(p["draw"], 0)
    s.ellipsoid(face + look @ vec(0, -0.078, out + 0.004), (0.070, gape, 0.018), "pants", "body", look,
                "mouth")
    crown = top + lean @ vec(0, 0.10, -0.03)
    for i, (x, y, z, r) in enumerate((
            (0, 0.10, -0.02, 0.17), (-0.18, 0.02, 0.0, 0.13), (0.18, 0.03, -0.01, 0.13),
            (0.02, 0.02, -0.17, 0.14), (-0.10, 0.12, 0.09, 0.10), (0.11, 0.11, 0.08, 0.10),
            (-0.12, 0.10, -0.12, 0.12), (0.13, 0.10, -0.12, 0.12))):
        s.ellipsoid(crown + lean @ vec(x, y, z), (r, r * 0.82, r), "hair", "head", lean, f"leaf{i}")
    for x, y, z in ((-0.20, 0.09, 0.09), (0.13, 0.19, 0.10), (0.24, 0.02, 0.09), (-0.05, 0.22, 0.10),
                    (-0.17, 0.12, -0.20), (0.15, 0.16, -0.20)):
        s.ellipsoid(crown + lean @ vec(x, y, z), (0.026,) * 3, "belly", "head", group="fruit")
    joints = {}
    for side, sign in (("r", -1), ("l", 1)):
        spread = 20 + p[f"arm_{side}_out"] * 0.7 * (1 - _dead(p))
        frame = lean @ rot_z(sign * spread) @ rot_x(-p[f"arm_{side}"])
        sh = hips + lean @ vec(sign * 0.14 * bulk, 0.29, 0)
        elbow = sh + frame @ vec(0, -0.17, 0)
        fore = frame @ rot_x(-min(p[f"elbow_{side}"], 95) * 0.6)
        hand = elbow + fore @ vec(0, -0.17, 0)
        layer = f"arm_{side}"
        s.tube(sh, elbow, 0.058, 0.046, "skin", layer, layer)
        s.tube(elbow, hand, 0.050, 0.062, "skin", layer, layer)
        for x, z in ((-0.040, 0.02), (0.0, 0.045), (0.040, 0.02), (0.0, -0.035)):
            s.tube(hand, hand + fore @ vec(x * 1.4, -0.105, z * 1.4), 0.028, 0.010, "skin", layer,
                   f"twig{side}{x}{z}")
        s.ellipsoid(elbow + fore @ vec(sign * 0.045, 0.01, 0), (0.045, 0.04, 0.045), "hair", layer,
                    group=f"tuft{side}")
        joints.update({f"shoulder_{side}": sh, f"elbow_{side}": elbow, f"wrist_{side}": hand})
    if not _dead(p):
        _roots(s, min(p["charge"], 1.0))
    return _end(s, {**p, "draw": 0}, face, hips, tip=-86, joints=joints)


def _scorpion(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    c = vec(0, 0.17 + p["bob"], 0.04)
    for i, t in enumerate(np.linspace(-1, 1, 6)):
        r = (0.165 - 0.045 * abs(t - 0.2)) * bulk
        s.ellipsoid(c + vec(0, 0.012 * t, 0.17 * t), (r, r * 0.66, 0.062), "skin", "body",
                    group=f"plate{i}")
    head = c + vec(0, 0.015, 0.20)
    s.ellipsoid(head, (0.115, 0.075, 0.075), "skin", "head", group="skull")
    if p["eyes"] > 0.5:
        for x, y in ((0.035, 0.050), (0.078, 0.030)):
            for sign in (-1, 1):
                s.ellipsoid(head + vec(sign * x, y, 0.050), (0.020, 0.020, 0.018), "eye", "face",
                            group="skull")
    strike = max(p["draw"], 0)
    for sign in (-1, 1):
        s.tube(head + vec(sign * 0.030, -0.025, 0.055), head + vec(sign * 0.018, -0.050, 0.110), 0.026,
               0.012, "hair", "face", f"jaw{sign}")
        for i, turn in enumerate((62, 92, 122, 150)):
            step = _stride(p) * (1 if (i + (sign > 0)) % 2 else -1)
            a = np.radians(turn - 14 * step)
            way = vec(sign * np.sin(a), 0, np.cos(a))
            reach = 1 - 0.45 * _dead(p)
            knee = c + way * 0.29 * reach + vec(0, 0.085 + 0.03 * max(step, 0), 0)
            s.tube(c + way * 0.12, knee, 0.028, 0.024, "hair", f"leg{sign}{i}")
            s.tube(knee, c + way * 0.40 * reach + vec(0, -c[1] + 0.02 + 0.04 * max(step, 0), 0), 0.024,
                   0.010, "hair", f"leg{sign}{i}")
        lift = 0.10 * strike + 0.03 * (sign * _stride(p) > 0)
        elbow = c + vec(sign * 0.29, 0.03 + lift * 0.5, 0.22)
        claw = c + vec(sign * (0.23 - 0.05 * strike), 0.05 + lift, 0.38 + 0.03 * strike)
        s.tube(c + vec(sign * 0.12, 0, 0.17), elbow, 0.034, 0.036, "skin", f"claw{sign}", f"arm{sign}")
        s.tube(elbow, claw, 0.036, 0.046, "skin", f"claw{sign}", f"arm{sign}")
        s.ellipsoid(claw + vec(0, 0.01, 0.02), (0.075, 0.062, 0.085), "skin", f"claw{sign}",
                    group=f"palm{sign}")
        gape = 0.030 + 0.030 * strike
        for side in (-1, 1):
            s.tube(claw + vec(side * 0.040, 0.012, 0.06), claw + vec(side * gape, 0.012, 0.18),
                   0.036 if side == sign else 0.026, 0.008, "hair", f"claw{sign}", f"tip{sign}{side}")
    swing = 0.035 * np.sin(p["sway"] / 7) + 0.02 * _stride(p)
    rear = c + vec(0, 0.02, -0.18)
    limp = 1 - 0.75 * _dead(p)
    size = 0.0
    sting, last = rear, rear
    for i in range(7):  # the tail curls over the back, and whips forward to sting
        a = np.radians(-60 + i * (31 + 5 * strike))
        size = 0.074 - 0.005 * i
        last = sting
        sting = sting + vec(swing * i / 3, 0.093 * np.cos(np.radians(-60) - a + np.radians(75)) * limp,
                            0.088 * np.sin(a) * (1 + 0.35 * strike * (i > 3)))
        s.ellipsoid(sting, (size, size * 0.95, size), "skin", "tail", group=f"tail{i}")
    s.ellipsoid(sting + vec(0, 0.02, 0.05), (0.066, 0.062, 0.070), "belly", "tail", group="bulb")
    aim = (sting - last) / max(float(np.linalg.norm(sting - last)), 1e-6)
    s.tube(sting + vec(0, 0.01, 0.10), sting + vec(0, -0.075, 0.15) + aim * 0.02, 0.034, 0.007, "hair",
           "tail", "sting")
    if not _dead(p):
        _venom(s, sting + vec(0, -0.03, 0.12), vec(0, -0.3, 1.0), p["charge"], 0.0, 0.20)
    return _end(s, p, head, c, tip=180)


GIANTS: dict[str, Builder] = {"hydra": _hydra, "treant": _treant, "scorpion": _scorpion}
