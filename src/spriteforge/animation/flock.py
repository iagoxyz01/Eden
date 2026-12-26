"""A duck, a turkey, a peacock and an octopus, moved by the same poses as the other animals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.creatures import ONE, _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, _limb, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]


def _legs(s: Scene, p: Pose, c: Vec, wide: float, drop: float, long: float, web: bool) -> None:
    for sign in (-1, 1):
        _, foot, shin = _limb(
            s, c + vec(sign * wide, -drop, 0), ONE, p["leg_r" if sign < 0 else "leg_l"], -10, 0, long,
            (0.026, 0.020, 0.018), ("gold", "gold"), f"leg{sign}")
        if web:
            s.ellipsoid(foot + shin @ vec(0, -0.004, 0.035), (0.050, 0.014, 0.062), "gold",
                        f"leg{sign}", shin, f"foot{sign}")
        else:
            for turn in (-32, 0, 32):
                s.tube(foot, foot + shin @ rot_y(turn) @ vec(0, -0.01, 0.075), 0.016, 0.010, "gold",
                       f"leg{sign}", f"foot{sign}")


def _wings(s: Scene, p: Pose, c: Vec, f: Vec, out: float, size: tuple[float, float, float]) -> None:
    flap = 55 * max(p["draw"], 0) + 35 * _dead(p) + max(p["wing"] - 45, 0)
    for sign in (-1, 1):
        w = f @ rot_z(sign * flap)
        s.ellipsoid(c + f @ vec(sign * out, 0.03, -0.01) + w @ vec(sign * 0.015, -0.03, -0.03), size,
                    "wing", f"wing{sign}", w)


def _duck(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, step = b_bulk(spec), _stride(p)
    f = rot_z(7 * step) @ rot_x(p["lean"] * 0.8 + 26 * p["draw"])  # it waddles
    c = vec(0, 0.215 + p["bob"], 0)
    s.ellipsoid(c, (0.150 * bulk, 0.130, 0.215), "skin", "body", f, "trunk")
    s.ellipsoid(c + f @ vec(0, 0.015, 0.110), (0.125 * bulk, 0.125, 0.110), "skin", "body", f, "trunk")
    s.tube(c + f @ vec(0, 0.03, -0.16), c + f @ vec(0, 0.13, -0.285), 0.085, 0.018, "skin", "tail",
           "tail", flat=0.55, rot=f)
    head = c + f @ vec(0, 0.255 + 2.0 * p["bob"], 0.150 + 0.02 * step)
    s.tube(c + f @ vec(0, 0.07, 0.13), head, 0.082, 0.070, "hair", "body", "neck")
    s.ellipsoid(c + f @ vec(0, 0.145, 0.145), (0.086, 0.022, 0.084), "belly", "body", f, "ring")
    s.ellipsoid(head, (0.108, 0.104, 0.108), "hair", "head", f, "skull")
    gape = 0.022 * max(p["draw"], 0)
    for up, long in ((gape, 0.120), (-gape - 0.012, 0.100)):  # a broad flat bill
        s.ellipsoid(head + f @ vec(0, -0.022 + up, 0.128), (0.056, 0.016, long * 0.62), "gold", "head",
                    f, f"bill{up > 0}")
    _creature_eyes(s, head, f, (0.108, 0.104, 0.108), p, 0.020, 0.032, 46, 16)
    _wings(s, p, c, f, 0.135 * bulk, (0.034, 0.082, 0.150))
    _legs(s, p, c, 0.070, 0.095, 0.095, True)
    return _end(s, p, head, c, tip=-88)


def _peacock(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    f = rot_x(p["lean"] * 0.8 + 18 * p["draw"])
    c = vec(0, 0.255 + p["bob"], 0.05)
    root = c + f @ vec(0, 0.02, -0.12)
    spread = 1 - 0.7 * _dead(p)
    sway = 2.0 * np.sin(p["sway"] / 7)
    for long, count, wide in ((0.40, 11, 0.058), (0.28, 9, 0.050)):  # two rows of eyes on the fan
        for i in range(count):
            a = np.radians((-84 + 168 * i / (count - 1)) * spread + sway)
            way = f @ vec(np.sin(a), np.cos(a), -0.24 if long > 0.3 else -0.16)
            end, group = root + way * long, f"plume{long}{i}"
            s.tube(root, end, 0.020, wide, "hair", "tail", group)
            s.ellipsoid(end, (wide, wide, 0.026), "hair", "tail", group=group)
            s.ellipsoid(end + vec(0, 0, 0.016), (wide * 0.62, wide * 0.62, 0.024), "gold", "tail",
                        group=group)
            s.ellipsoid(end + vec(0, 0, 0.026), (wide * 0.34, wide * 0.34, 0.022), "skin", "tail",
                        group=group)
    s.ellipsoid(c, (0.120 * bulk, 0.125, 0.165), "skin", "body", f, "trunk")
    head = c + f @ vec(0, 0.300 + 2.0 * p["bob"], 0.150 + 0.03 * _stride(p))
    s.tube(c + f @ vec(0, 0.05, 0.09), head, 0.080, 0.046, "skin", "body", "trunk")
    s.ellipsoid(head, (0.070, 0.068, 0.072), "skin", "head", f, "skull")
    for sign in (-1, 0, 1):
        tip = head + f @ vec(sign * 0.040, 0.145, -0.015)
        s.tube(head + f @ vec(0, 0.05, 0), tip, 0.008, 0.008, "hair", "head", f"crest{sign}")
        s.ellipsoid(tip, (0.018,) * 3, "hair", "head", group=f"crest{sign}")
    s.tube(head + f @ vec(0, -0.01, 0.055), head + f @ vec(0, -0.03, 0.125), 0.026, 0.007, "belly",
           "head", "beak")
    _creature_eyes(s, head, f, (0.071, 0.069, 0.073), p, 0.017, 0.024, 46, 14)
    _wings(s, p, c, f, 0.112 * bulk, (0.030, 0.078, 0.125))
    _legs(s, p, c, 0.055, 0.105, 0.150, False)
    return _end(s, p, head, c, tip=-88)


def _turkey(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    f = rot_x(p["lean"] * 0.8 + 22 * p["draw"])
    c = vec(0, 0.285 + p["bob"], 0.03)
    root = c + f @ vec(0, 0.03, -0.13)
    spread = 1 - 0.55 * _dead(p)
    sway = 2.5 * np.sin(p["sway"] / 7)
    for i in range(11):  # the tail, an open fan with a pale rim
        a = np.radians((-88 + 17.6 * i) * spread + sway)
        way = f @ vec(np.sin(a), np.cos(a), -0.28)
        s.tube(root, root + way * 0.285, 0.022, 0.050, "wing", "tail", f"plume{i}")
        s.ellipsoid(root + way * 0.255, (0.044, 0.044, 0.028), "hair", "tail", group=f"plume{i}")
        s.ellipsoid(root + way * 0.315, (0.038, 0.038, 0.026), "belly", "tail", group=f"rim{i}")
    s.ellipsoid(c, (0.185 * bulk, 0.180, 0.195), "skin", "body", f, "trunk")
    s.ellipsoid(c + f @ vec(0, 0.0, 0.085), (0.150 * bulk, 0.160, 0.130), "skin", "body", f, "chest")
    peck = 0.03 * _stride(p)
    head = c + f @ vec(0, 0.270 + 2.0 * p["bob"], 0.170 + peck)
    s.tube(c + f @ vec(0, 0.09, 0.13), head, 0.058, 0.046, "gape", "body", "neck")
    s.ellipsoid(head, (0.076, 0.078, 0.080), "comb", "head", f, "skull")
    s.tube(head + f @ vec(0, -0.01, 0.065), head + f @ vec(0, -0.035, 0.135), 0.030, 0.008, "gold",
           "head", "beak")
    s.tube(head + f @ vec(0, -0.035, 0.080), head + f @ vec(0.012, -0.150, 0.082), 0.026, 0.020, "gape",
           "head", "wattle")
    _creature_eyes(s, head, f, (0.076, 0.078, 0.080), p, 0.017, 0.025, 48, 14)
    _wings(s, p, c, f, 0.165 * bulk, (0.040, 0.105, 0.135))
    _legs(s, p, c, 0.075, 0.140, 0.140, False)
    return _end(s, p, head, c, tip=-88)


def _octopus(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    step = _stride(p)
    pulse = 1 + 0.035 * np.sin(p["sway"] / 5) + 0.10 * p["squash"]
    f = rot_x(p["lean"] * 0.6 - 10)
    c = vec(0, 0.200 * (1 - 0.35 * down) + p["bob"] + 0.03 * abs(step), 0)
    dome = c + f @ vec(0, 0.165, -0.045)
    s.ellipsoid(dome, (0.200 * bulk * pulse, 0.215 / pulse, 0.205 * bulk * pulse), "skin", "body", f,
                "dome")
    s.ellipsoid(c + vec(0, 0.02, 0), (0.165 * bulk, 0.100, 0.160 * bulk), "skin", "body", f, "face")
    for x, y, z, r in ((0.10, 0.12, 0.07, 0.034), (-0.12, 0.09, 0.02, 0.030), (0.02, 0.19, -0.02, 0.036),
                       (-0.06, 0.16, -0.11, 0.030), (0.12, 0.10, -0.12, 0.032)):
        s.ellipsoid(dome + f @ vec(x * bulk, y, z), (r, r * 0.8, r), "hair", "body", f, "dome")
    for i in range(8):  # each arm lies on the floor, curls up at its tip and swings in turn
        turn = np.radians(22.5 + 45 * i)
        front = i in (0, 7)
        lift = strike if front else 0.0
        wave = np.sin(p["sway"] / 5 + i * 1.9) * 0.5 + step * (1 if i % 2 else -1)
        at = c + vec(np.sin(turn) * 0.10, -0.03, np.cos(turn) * 0.10)
        for k in range(12):
            t = k / 11
            a = turn + 0.45 * wave * t * (1 - lift)
            reach = 0.030 * (1 - 0.35 * t)
            fall = -0.030 * (1 - 1.9 * t) if t < 0.95 else 0.024
            aim = vec(np.sin(a) * reach, fall * (1 - lift) + 0.012 * lift * (0.5 - t), np.cos(a) * reach
                      + 0.020 * lift)
            r = 0.054 * (1 - 0.68 * t)
            at = at + aim
            at[1] = max(at[1], r * 0.8)
            s.ellipsoid(at, (r,) * 3, "skin", f"arm{i}", group=f"arm{i}")
            if k % 2 and k > 2:  # suckers, seen when the arm rises
                s.ellipsoid(at + vec(0, -r * 0.55, 0) * (1 - lift) + vec(0, 0, r * 0.75) * lift,
                            (r * 0.5, r * 0.6, r * 0.5), "belly", f"arm{i}", group=f"arm{i}")
    if p["eyes"] > 0.5:
        for sign in (-1, 1):
            eye = c + f @ vec(sign * 0.082 * bulk, 0.070, 0.150)
            s.ellipsoid(eye, (0.050, 0.054, 0.036), "eye_white", "face", f, f"eye{sign}")
            s.ellipsoid(eye + f @ vec(0, -0.004, 0.026), (0.024, 0.034, 0.016), "eye", "face", f,
                        f"eye{sign}")
    return _end(s, p, dome, c, tip=180)


FLOCK: dict[str, Builder] = {"duck": _duck, "turkey": _turkey, "peacock": _peacock, "octopus": _octopus}
