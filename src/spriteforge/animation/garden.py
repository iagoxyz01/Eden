"""Small creatures of the garden, and a chest that bites."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.creatures import _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]


def _butterfly(spec: CharacterSpec, p: Pose) -> Posed:
    """Upright, like a fairy, so that the wings show from the front, the back and the side."""
    s = Scene()
    down = _dead(p)
    c = vec(0, 0.38 * (1 - 0.72 * down) + p["bob"] + 0.02 * np.sin(p["sway"] / 5), 0)
    f = rot_x(0.5 * p["lean"] + 14 + 24 * max(p["draw"], 0))
    for i, t in enumerate(np.linspace(0.08, -0.16, 7)):
        r = 0.044 - 0.014 * abs(i - 2) / 4
        s.ellipsoid(c + f @ vec(0, t, 0), (r, 0.030, r), "hair", "body", f, "trunk")
    head = c + f @ vec(0, 0.135, 0.012)
    s.ellipsoid(head, (0.066, 0.062, 0.060), "hair", "head", f, "skull")
    beat = np.radians(np.clip(26 + 0.6 * p["wing"] + 26 * _stride(p), 4, 62) * (1 - down) + 8 * down)
    for sign in (-1, 1):
        if p["eyes"] > 0.5:
            s.ellipsoid(head + f @ vec(sign * 0.034, 0.004, 0.046), (0.022, 0.026, 0.020), "eye_white",
                        "face", f, f"eye{sign}")
        feeler = head + f @ vec(sign * 0.022, 0.045, 0)
        tip = feeler + f @ vec(sign * 0.055, 0.090, 0.03)
        s.tube(feeler, tip, 0.012, 0.010, "hair", "head", f"feeler{sign}")
        s.ellipsoid(tip, (0.018,) * 3, "hair", "head", group=f"feeler{sign}")
        w = f @ rot_y(sign * np.degrees(beat))  # both wings close behind the back
        for name, out, high, wide, long in (("fore", 0.185, 0.095, 0.180, 0.130),
                                            ("rear", 0.140, -0.110, 0.130, 0.110)):
            at = c + w @ vec(sign * out, high, -0.02)
            turn = w @ rot_z(sign * (26 if name == "fore" else -30))
            layer = f"wing{sign}"
            s.ellipsoid(at, (wide, long, 0.016), "hair", layer, turn, name)
            s.ellipsoid(at - turn @ vec(sign * 0.014, 0, 0), (wide * 0.82, long * 0.78, 0.026), "skin",
                        layer, turn, name)
            s.ellipsoid(at + turn @ vec(sign * wide * 0.30, 0, 0), (wide * 0.30, long * 0.34, 0.032),
                        "belly", layer, turn, name)
    return _end(s, p, head, c, tip=90)


def _caterpillar(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    step = _stride(p)
    count = 7
    at = vec(0, 0, 0)
    for i in range(count):  # a hump runs along the body as it crawls
        z = 0.20 - 0.105 * i
        hump = 0.075 * max(0.0, np.sin(2.4 * step + i * 1.15)) * (1 - down) + 0.012 * np.sin(
            p["sway"] / 6 + i)
        r = (0.100 - 0.006 * i) * bulk
        at = vec(0.018 * np.sin(i * 1.4 + step), r + hump + max(p["bob"], 0), z)
        s.ellipsoid(at, (r, r, r * 0.88), "skin" if i % 2 else "hair", "body", group=f"ring{i}")
        s.ellipsoid(at + vec(0, r * 0.86, 0), (r * 0.30, r * 0.30, r * 0.30), "gold", "body",
                    group=f"ring{i}")
        for sign in (-1, 1):
            s.ellipsoid(vec(at[0] + sign * r * 0.62, 0.024 + hump * 0.8, z), (0.026, 0.026, 0.028),
                        "belly", f"leg{sign}", group=f"foot{i}{sign}")
    head = vec(0, 0.200 + 0.06 * strike + p["bob"], 0.285 + 0.07 * strike) * vec(1, 1 - 0.4 * down, 1)
    f = rot_x(p["head"] * 0.6)
    s.ellipsoid(head, (0.128 * bulk, 0.122, 0.118), "skin", "head", f, "skull")
    s.ellipsoid(head + f @ vec(0, -0.045, 0.098), (0.040, 0.012 + 0.03 * strike, 0.020), "gape", "face",
                f,
                "skull")
    for sign in (-1, 1):
        root = head + f @ vec(sign * 0.055, 0.095, 0)
        tip = root + f @ vec(sign * 0.045, 0.110, 0.015)
        s.tube(root, tip, 0.016, 0.014, "hair", "head", f"horn{sign}")
        s.ellipsoid(tip, (0.027,) * 3, "gold", "head", group=f"horn{sign}")
    _creature_eyes(s, head, f, (0.130 * bulk, 0.124, 0.120), p, 0.026, 0.042, 34, 14)
    return _end(s, p, head, vec(0, 0.12, 0), tip=180)


def _mimic(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    strike, down = max(p["draw"], 0), _dead(p)
    hop = abs(_stride(p)) * (1 - down)
    f = rot_x(p["lean"] * 0.5 - 8 * hop)
    low = vec(0, 0.045 + 0.075 * hop + max(p["bob"], 0), 0.08 * strike)
    c = low + f @ vec(0, 0.110, 0)
    s.box(c, (0.225, 0.105, 0.155), "skin", "body", f, "chest")
    for x in (-0.205, 0.205):
        s.box(c + f @ vec(x, 0, 0), (0.026, 0.112, 0.163), "gold", "body", f, f"iron{x}")
    s.box(c + f @ vec(0, -0.095, 0), (0.230, 0.018, 0.162), "gold", "body", f, "foot")
    s.box(c + f @ vec(0, 0.106, 0), (0.198, 0.012, 0.130), "gape", "mouth", f, "gape")
    wide = np.radians((24 + 5 * np.sin(p["sway"] / 6) + 38 * strike + 10 * hop) * (1 - down) + 3 * down)
    lid = f @ rot_x(-np.degrees(wide))
    hinge = c + f @ vec(0, 0.112, -0.150)
    for t in np.linspace(-1, 1, 11):  # the round lid opens at the back
        z = 0.150 + 0.150 * t
        s.box(hinge + lid @ vec(0, 0.022 + 0.045 * (1 - t * t) ** 0.5, z),
              (0.222, 0.022 + 0.045 * (1 - t * t) ** 0.5, 0.020), "skin", "lid", lid, "lid")
        for x in (-0.203, 0.203):
            s.box(hinge + lid @ vec(x, 0.024 + 0.048 * (1 - t * t) ** 0.5, z),
                  (0.026, 0.026 + 0.048 * (1 - t * t) ** 0.5, 0.020), "gold", "lid", lid, f"band{x}")
    s.box(hinge + lid @ vec(0, 0.012, 0.300), (0.036, 0.036, 0.016), "gold", "lid", lid, "lock")
    for i, x in enumerate(np.linspace(-0.165, 0.165, 6)):
        tooth = c + f @ vec(x, 0.105, 0.140)
        s.tube(tooth, tooth + f @ vec(0, 0.062, 0.004), 0.024, 0.004, "bone", "teeth", f"low{i}")
        fang = hinge + lid @ vec(x + 0.012, 0.004, 0.288)
        s.tube(fang, fang + lid @ vec(0, -0.062, 0.004), 0.024, 0.004, "bone", "teeth", f"high{i}")
    if p["eyes"] > 0.5 and not down:
        for sign in (-1, 1):  # two lights in the dark of the chest
            s.ellipsoid(hinge + f @ vec(sign * 0.078, 0.058, 0.165), (0.034, 0.030, 0.026), "eye",
                        "face", f, f"eye{sign}")
    tongue = c + f @ vec(0.02, 0.115, 0.09)
    for u in np.linspace(0, 1, 9):
        sway = 0.03 * np.sin(p["sway"] / 5 + 3 * u)
        drop = 0.030 * np.sin(np.pi * u) - 0.105 * u * (1 - strike)
        s.ellipsoid(tongue + f @ vec(sway * u, drop, 0.05 + (0.10 + 0.20 * strike) * u),
                    (0.046 - 0.014 * u, 0.016, 0.034), "blush", "tongue", f, "tongue")
    return _end(s, p, c, c, tip=-20)


GARDEN: dict[str, Builder] = {"butterfly": _butterfly, "caterpillar": _caterpillar, "mimic": _mimic}
