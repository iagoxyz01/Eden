"""Machines of war that move and fire, and the insects with a hard shell.

They follow the rules of ``creatures``: the front is +z, ``draw`` strikes and ``fall`` breaks them. A
machine does not tip over. It sinks, its gun droops and it burns.
"""

from __future__ import annotations

import numpy as np

from spriteforge.animation.creatures import Builder, _dead, _end, _stride
from spriteforge.animation.rig import Pose, Posed, _finish, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.equipment import add_flash
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

ONE = np.eye(3)


def _phase(p: Pose) -> float:
    """How far the walk has come, from 0 to 1. The knees tell the way out from the way back."""
    return float(np.arctan2((p["knee_r"] - p["knee_l"]) / 45, _stride(p)) / (2 * np.pi)) % 1


def _shot(p: Pose) -> float:
    return float(max(p["flash"], np.clip((p["draw"] - 0.6) / 0.4, 0, 1)))


def _breath(p: Pose) -> float:
    """What makes a body breathe makes a waiting machine shake, from 0 to 1."""
    return float(np.clip(-p["bob"] / 0.03, 0, 1))


def _rock(posed: Posed, p: Pose) -> Posed:
    """A blow or a shot tips a cart back on its wheels."""
    posed.move(rot_x(0.35 * float(np.clip(p["lean"], -30, 10)) * (1 - _dead(p))), vec(0, 0, 0))
    return _finish(posed, 0)


def _burn(s: Scene, at: Vec, dead: float, beat: float) -> None:
    if dead < 0.4:
        return
    for i in range(5):
        x, z = 0.07 * np.sin(2.4 * i), 0.07 * np.cos(2.4 * i)
        up = (0.10 + 0.05 * np.sin(beat + 1.7 * i)) * dead
        s.tube(at + vec(x, 0, z), at + vec(x * 0.5, up + 0.05, z * 0.5), 0.050, 0.012, "flame", "fire",
               f"f{i}")
    s.ellipsoid(at + vec(0, 0.04, 0.06), (0.040, 0.055, 0.040), "flame_core", "fire", group="core")


def _tank(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead, roll = Scene(), _dead(p), _phase(p)
    shot = _shot(p) * (1 - dead)
    long, high = 0.31, 0.085
    for sign in (-1, 1):
        x = sign * 0.235
        for z in np.linspace(-0.26, 0.26, 5):  # the wheels inside the track
            s.ellipsoid(vec(x + sign * 0.030, 0.085, z), (0.050, 0.062, 0.062), "metal", f"track{sign}",
                        group=f"w{sign}{z:.2f}")
        around = 4 * long + 2 * np.pi * high
        for i in range(22):  # its shoes run round the wheels
            at = float((i + 2 * roll) / 22 % 1) * around
            up, on = 0.0, 0.0
            if at < 2 * long:
                up, on = 2 * high, long - at
            elif at < 2 * long + np.pi * high:
                bend = (at - 2 * long) / high
                up, on = high + high * float(np.cos(bend)), -long - high * float(np.sin(bend))
            elif at < 4 * long + np.pi * high:
                up, on = 0.0, -long + (at - 2 * long - np.pi * high)
            else:
                bend = (at - 4 * long - np.pi * high) / high
                up, on = high - high * float(np.cos(bend)), long + high * float(np.sin(bend))
            s.ellipsoid(vec(x, up + 0.012, on), (0.074, 0.020, 0.034),
                        "outline" if i % 2 else "gunmetal", f"track{sign}", group=f"s{sign}{i % 2}")
        s.box(vec(x, 0.200, 0.0), (0.085, 0.014, 0.335), "armor", "body", group=f"guard{sign}")
    rock = rot_x(-5 * shot + 3 * _stride(p) * 0.4)
    s.box(vec(0, 0.165, 0), (0.165, 0.070, 0.300), "armor", "body", rock, "hull")
    s.box(vec(0, 0.175, 0.300), (0.165, 0.050, 0.040), "armor", "body", rot_x(-38), "nose")
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.13, 0.200, 0.325), (0.026, 0.026, 0.020), "flame_core", "body",
                    group=f"light{sign}")
        s.tube(vec(sign * 0.10, 0.22, -0.30), vec(sign * 0.10, 0.27, -0.35), 0.028, 0.030, "gunmetal",
               "body", f"pipe{sign}")
    # The engine shakes what stands on the tracks.
    c = vec(0.03 * dead, 0.300 - 0.03 * dead + _breath(p) * 0.014, -0.035 - 0.030 * shot)
    f = rot_z(-10 * dead) @ rot_y(24 * dead) @ rot_x(9 * dead)
    s.ellipsoid(c, (0.170, 0.085, 0.185), "armor", "turret", f, "dome", (1, 0.8, 1))
    s.ellipsoid(c + f @ vec(0, -0.045, 0), (0.176, 0.026, 0.192), "gunmetal", "turret", f, "ring")
    s.box(c + f @ vec(0, 0.005, 0.165), (0.072, 0.052, 0.034), "gunmetal", "turret", f, "mantlet")
    muzzle = c + f @ vec(0, 0.015, 0.545 - 0.07 * shot)
    s.tube(c + f @ vec(0, 0.005, 0.14), muzzle, 0.036, 0.030, "armor", "gun", "barrel")
    s.tube(muzzle - f @ vec(0, 0, 0.05), muzzle, 0.046, 0.046, "gunmetal", "gun", "brake")
    s.ellipsoid(c + f @ vec(0.065, 0.085, -0.045), (0.060, 0.026, 0.060), "gunmetal", "turret", f,
                "hatch")
    s.ellipsoid(c + f @ vec(-0.100, 0.052, 0.075), (0.036, 0.036, 0.020), "cape", "turret",
                f @ rot_x(-40), "badge")
    s.tube(c + f @ vec(-0.09, 0.05, -0.12), c + f @ vec(-0.10 - 0.02 * _breath(p), 0.25, -0.17), 0.009,
           0.007, "metal", "turret", "aerial")
    if shot > 0.05:
        add_flash(s, muzzle, f @ vec(0, 0, 1), f @ vec(0, 1, 0), 0.12 * shot)
    _burn(s, c + vec(0, 0.05, -0.05), dead, p["sway"])
    return _finish(Posed(s, {"head": c, "chest": c, "weapon_tip": muzzle}), 0)


def _helicopter(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead = Scene(), _dead(p)
    air = 1 - dead
    shot = _shot(p) * air
    pace = abs(_stride(p))
    f = rot_x((4 + 7 * pace) * air) @ rot_z(16 * dead)
    c = vec(0, 0.17 + (0.20 + 0.015 * np.sin(p["sway"] / 6)) * air, 0.06)
    s.ellipsoid(c, (0.140, 0.130, 0.225), "armor", "body", f, "hull")
    s.ellipsoid(c + f @ vec(0, 0.030, 0.110), (0.118, 0.095, 0.125), "visor", "body", f, "glass")
    s.tube(c + f @ vec(0, 0.095, 0.02), c + f @ vec(0, 0.030, 0.235), 0.014, 0.012, "armor", "body",
           "rib")
    s.ellipsoid(c + f @ vec(0, -0.055, 0.0), (0.143, 0.030, 0.205), "gunmetal", "body", f, "belly")
    s.tube(c + f @ vec(0, 0.035, -0.17), c + f @ vec(0, 0.075, -0.52), 0.062, 0.026, "armor", "tail",
           "boom")
    s.tube(c + f @ vec(0, 0.045, -0.36), c + f @ vec(0, 0.057, -0.41), 0.050, 0.044, "cape", "tail",
           "band")
    s.box(c + f @ vec(0, 0.145, -0.52), (0.012, 0.075, 0.036), "armor", "tail", f @ rot_x(-20), "fin")
    s.box(c + f @ vec(0, 0.075, -0.45), (0.105, 0.010, 0.030), "armor", "tail", f, "plane")
    beat = float(p["wing"] * 4 + p["sway"] * 9)
    hub = c + f @ vec(0, 0.200, -0.01)
    s.tube(c + f @ vec(0, 0.11, -0.01), hub, 0.030, 0.022, "gunmetal", "rotor", "mast")
    turn = f @ rot_y(beat * air + 30)
    for i in range(4):
        blade = turn @ rot_y(90 * i)
        droop = 0.05 * dead
        s.tube(hub, hub + blade @ vec(0, -droop, 0.44 - 0.14 * dead * (i % 2)), 0.024, 0.020,
               "gunmetal", "rotor", f"blade{i}", flat=0.4)
        s.tube(hub + blade @ vec(0, -droop * 0.85, 0.375), hub + blade @ vec(0, -droop * 0.95, 0.42),
               0.026, 0.024, "gold", "rotor", f"tip{i}", flat=0.4)
    s.ellipsoid(hub, (0.040, 0.026, 0.040), "metal", "rotor", f, "hub")
    back = c + f @ vec(0.030, 0.120, -0.53)
    for i in range(3):
        a = np.radians(beat * 1.7 + 120 * i)
        s.tube(back, back + f @ vec(0, 0.085 * np.cos(a), 0.085 * np.sin(a)), 0.014, 0.012, "metal",
               "tail", f"small{i}")
    muzzle = c
    for sign in (-1, 1):  # the skids and a rocket pod on each side
        rail = c + f @ vec(sign * 0.125, -0.175, 0)
        s.tube(rail + f @ vec(0, 0, -0.17), rail + f @ vec(0, 0.012, 0.20), 0.016, 0.016, "gunmetal",
               "skids", f"rail{sign}")
        for z in (-0.09, 0.10):
            s.tube(c + f @ vec(sign * 0.08, -0.09, z), rail + f @ vec(0, 0, z), 0.012, 0.012, "gunmetal",
                   "skids", f"strut{sign}{z}")
        pod = c + f @ vec(sign * 0.195, -0.045, -0.02)
        s.tube(c + f @ vec(sign * 0.12, -0.02, -0.02), pod, 0.018, 0.018, "armor", "pods", f"arm{sign}")
        muzzle = pod + f @ vec(0, 0, 0.125 - 0.02 * shot)
        s.tube(pod - f @ vec(0, 0, 0.09), muzzle, 0.044, 0.042, "gunmetal", "pods", f"pod{sign}")
        s.ellipsoid(muzzle, (0.030, 0.030, 0.012), "flame", "pods", f, f"mouth{sign}")
        if shot > 0.05:
            add_flash(s, muzzle, f @ vec(0, 0, 1), f @ vec(0, 1, 0), 0.085 * shot)
    _burn(s, c + vec(0, 0.08, -0.06), dead, p["sway"])
    return _finish(Posed(s, {"head": c, "chest": c, "weapon_tip": muzzle}), 0.20 * air)


def _cart_wheels(s: Scene, x: float, at: tuple[float, ...], r: float, spin: float) -> None:
    for sign in (-1, 1):
        for z in at:
            c, name = vec(sign * x, r, z), f"{sign}{z}"
            for a in np.linspace(0, 2 * np.pi, 18, endpoint=False):
                s.ellipsoid(c + vec(0, (r - 0.016) * np.cos(a), (r - 0.016) * np.sin(a)),
                            (0.026, 0.024, 0.024), "wood", "wheels", group="rim" + name)
            for i in range(3):
                turn = spin + np.pi * i / 3
                way = vec(0, np.cos(turn), np.sin(turn)) * (r - 0.02)
                s.tube(c - way, c + way, 0.014, 0.014, "leather", "wheels", "spoke" + name)
            s.ellipsoid(c, (0.036, 0.030, 0.030), "metal", "wheels", group="hub" + name)


def _catapult(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead = Scene(), _dead(p)
    pull = float(np.clip(p["draw"], -0.4, 1)) * (1 - dead)
    _cart_wheels(s, 0.225, (-0.23, 0.23), 0.105, 2 * np.pi * _phase(p) / 3)
    for sign in (-1, 1):
        x = sign * 0.160
        s.box(vec(x, 0.150, 0), (0.028, 0.036, 0.350), "armor", "frame", group=f"beam{sign}")
        top = vec(x, 0.420 - 0.16 * dead, 0.06)
        s.tube(vec(x, 0.16, 0.25), top, 0.028, 0.026, "armor", "frame", f"a{sign}")
        s.tube(vec(x, 0.16, -0.12), top, 0.028, 0.026, "armor", "frame", f"b{sign}")
        s.ellipsoid(top, (0.036, 0.036, 0.036), "metal", "frame", group=f"bolt{sign}")
    for z in (-0.31, 0.0, 0.31):
        s.box(vec(0, 0.150, z), (0.165, 0.028, 0.028), "armor", "frame", group=f"c{z}")
    s.tube(vec(-0.17, 0.42 - 0.16 * dead, 0.06), vec(0.17, 0.42 - 0.16 * dead, 0.06), 0.032, 0.032,
           "armor", "frame", "bar")
    s.tube(vec(-0.15, 0.21, -0.02), vec(0.15, 0.21, -0.02), 0.042, 0.042, "leather", "frame", "rope")
    # Laid back it waits, and it flies up to the padded bar.
    a = np.radians(-62 + 11 * _breath(p) * (1 - dead) + 66 * max(pull, 0) + 14 * min(pull, 0))
    root = vec(0, 0.21, -0.02)
    way = vec(0, np.cos(a), np.sin(a))
    cup = root + way * 0.46
    s.tube(root, cup, 0.032, 0.024, "wood", "arm", "arm")
    s.ellipsoid(cup, (0.090, 0.045, 0.090), "leather", "arm", rot_x(float(np.degrees(a)) * 0.6), "cup")
    if dead < 0.5:
        loose = pull > 0.75
        stone = cup + (vec(0, 0.17, 0.20) if loose else vec(0, 0.060, 0.0) + way * 0.02)
        s.ellipsoid(stone, (0.074,) * 3, "metal", "shot", group="stone")
        s.ellipsoid(stone + vec(0.02, 0.03, 0.03), (0.050,) * 3, "metal", "shot", group="stone2")
    _burn(s, vec(0, 0.17, 0), dead, p["sway"])
    return _rock(Posed(s, {"head": cup, "chest": root, "weapon_tip": cup}), p)


def _ballista(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead = Scene(), _dead(p)
    pull = float(np.clip(p["draw"], 0, 1)) * (1 - dead)
    _cart_wheels(s, 0.190, (-0.05,), 0.130, 2 * np.pi * _phase(p) / 3)
    s.tube(vec(-0.18, 0.13, -0.05), vec(0.18, 0.13, -0.05), 0.024, 0.024, "armor", "frame", "axle")
    for sign in (-1, 1):
        s.tube(vec(0, 0.17, -0.05), vec(sign * 0.07, 0.03, -0.40), 0.026, 0.022, "armor", "frame",
               f"trail{sign}")
    s.tube(vec(0, 0.13, -0.05), vec(0, 0.29, -0.02), 0.045, 0.036, "armor", "frame", "post")
    f = rot_x(-8 + 9 * _breath(p) * (1 - dead) + 26 * dead)
    c = vec(0, 0.31 - 0.05 * dead, 0)
    s.box(c, (0.042, 0.030, 0.330), "armor", "stock", f, "stock")
    s.box(c + f @ vec(0, 0.034, 0.02), (0.018, 0.010, 0.300), "metal", "stock", f, "groove")
    nock = c + f @ vec(0, 0.052, -0.27 + 0.34 * pull)
    for sign in (-1, 1):
        spring = c + f @ vec(sign * 0.075, 0.01, 0.235)
        s.tube(spring - f @ vec(0, 0.065, 0), spring + f @ vec(0, 0.085, 0), 0.034, 0.034, "leather",
               "bow", f"spring{sign}")
        for y in (-0.070, 0.090):
            s.ellipsoid(spring + f @ vec(0, y, 0), (0.042, 0.016, 0.042), "metal", "bow", f,
                        f"ring{sign}{y}")
        tip = spring + f @ vec(sign * 0.235, 0.02, -0.105 + 0.10 * pull)
        s.tube(spring, tip, 0.030, 0.018, "wood", "bow", f"arm{sign}")
        s.tube(tip, nock, 0.008, 0.008, "eye_white", "bow", f"string{sign}")
    head = nock + f @ vec(0, 0, 0.46)
    if dead < 0.5:
        s.tube(nock, head, 0.016, 0.016, "wood", "shot", "bolt")
        s.tube(head, head + f @ vec(0, 0, 0.09), 0.038, 0.005, "metal", "shot", "point")
        for sign in (-1, 1):
            s.box(nock + f @ vec(sign * 0.022, 0.012, 0.05), (0.020, 0.006, 0.045), "cape", "shot", f,
                  f"vane{sign}")
    _burn(s, vec(0, 0.20, 0), dead, p["sway"])
    return _rock(Posed(s, {"head": c, "chest": c, "weapon_tip": head}), p)


def _legs(s: Scene, p: Pose, c: Vec, turns: tuple[int, ...], reach: float, rise: float,
          mats: tuple[str, str], thick: float) -> None:
    """Jointed legs on both sides, which step in two groups."""
    gait, curl = _stride(p), _dead(p)
    for sign in (-1, 1):
        for i, turn in enumerate(turns):
            step = gait * (1 if (i + (sign > 0)) % 2 else -1)
            a = np.radians(turn - 15 * step)
            way = vec(sign * np.sin(a), 0, np.cos(a))
            far = reach * (1 - 0.35 * curl)
            up = 0.045 * max(step, 0)
            knee = c + way * far * 0.60 + vec(0, rise * (1 - curl) + up, 0)
            foot = c + way * far + vec(0, -c[1] + 0.015 + up + 0.20 * curl, 0)
            layer = f"leg{sign}{i}"
            s.tube(c + way * far * 0.22, knee, thick, thick * 0.9, mats[0], layer, layer)
            s.ellipsoid(knee, (thick * 1.25,) * 3, mats[1], layer, group=layer + "k")
            s.tube(knee, foot, thick * 0.9, thick * 0.4, mats[1], layer, layer + "s")


def _beetle(spec: CharacterSpec, p: Pose) -> Posed:
    s, bulk = Scene(), b_bulk(spec)
    c = vec(0, 0.18 + p["bob"], -0.05)
    spots = spec.appearance.rig == "ladybug"
    open_ = float(np.clip(p["draw"], 0, 1))
    _legs(s, p, c + vec(0, -0.03, 0.03), (48, 92, 138), 0.33, 0.06, ("hair", "hair"), 0.028)
    s.ellipsoid(c + vec(0, -0.02, 0), (0.185 * bulk, 0.10, 0.245), "hair", "body", group="belly")
    for sign in (-1, 1):  # the two halves of the shell part as it strikes
        f = rot_z(-sign * 10 * open_) @ rot_y(sign * 9 * open_)
        at = c + vec(sign * (0.082 + 0.02 * open_) * bulk, 0.035 + 0.01 * open_, -0.015)
        s.ellipsoid(at, (0.125 * bulk, 0.135, 0.250), "skin", "shell", f, f"half{sign}")
        for z, x in ((0.10, 0.045), (-0.04, 0.070), (-0.15, 0.030)) if spots else ():
            y = 0.132 * (1 - (x / 0.13) ** 2 - (z / 0.26) ** 2) ** 0.5
            s.ellipsoid(at + f @ vec(sign * x, y, z), (0.036, 0.016, 0.038), "hair", "shell", f,
                        f"dot{sign}{z}")
        for z in (0.12, 0.0, -0.12) if not spots else ():
            s.ellipsoid(at + f @ vec(sign * 0.040, 0.112 - 0.9 * z * z, z), (0.014, 0.018, 0.050),
                        "belly", "shell", f, f"shine{sign}")
    chest = c + vec(0, 0.030, 0.235)
    s.ellipsoid(chest, (0.150 * bulk, 0.100, 0.085), "hair" if spots else "skin", "head", group="chest")
    head = chest + vec(0, -0.020, 0.100 + 0.03 * open_)
    f = rot_x(-p["head"] * 0.4 - 16 * open_)
    s.ellipsoid(head, (0.085, 0.068, 0.070), "hair", "head", f, "skull")
    if not spots:  # a horn that lifts whoever stands before it
        mid = head + f @ vec(0, 0.085, 0.115)
        s.tube(head + f @ vec(0, 0.03, 0.03), mid, 0.034, 0.026, "hair", "head", "horn")
        for sign in (-1, 1):
            s.tube(mid, mid + f @ vec(sign * 0.055, 0.105, 0.035), 0.026, 0.008, "hair", "head",
                   f"prong{sign}")
    for sign in (-1, 1):
        if p["eyes"] > 0.5:
            s.ellipsoid(head + f @ vec(sign * 0.066, 0.022, 0.034), (0.030, 0.032, 0.028), "eye", "face",
                        f, f"eye{sign}")
        s.tube(head + f @ vec(sign * 0.035, 0.03, 0.05), head + f @ vec(sign * 0.13, 0.085, 0.13), 0.011,
               0.010, "hair", "face", f"feeler{sign}")
    return _end(s, p, head, c, tip=180)


def _spiderbot(spec: CharacterSpec, p: Pose) -> Posed:
    s, dead = Scene(), _dead(p)
    shot = _shot(p) * (1 - dead)
    c = vec(0, 0.27 + p["bob"] - 0.17 * dead, 0)
    _legs(s, p, c, (32, 70, 110, 148), 0.44, 0.13, ("armor", "gunmetal"), 0.034)
    f = rot_x(-4 * shot) @ rot_z(12 * dead)
    s.ellipsoid(c, (0.190, 0.075, 0.190), "gunmetal", "body", f, "base")
    s.ellipsoid(c + f @ vec(0, 0.050, -0.01), (0.175, 0.125, 0.175), "armor", "body", f, "dome")
    s.ellipsoid(c + f @ vec(0, 0.035, 0), (0.182, 0.022, 0.182), "cape", "body", f, "band")
    lit = "eye" if p["eyes"] > 0.5 else "outline"
    s.ellipsoid(c + f @ vec(0, 0.075, 0.125), (0.082, 0.066, 0.060), "outline", "body", f, "socket")
    s.ellipsoid(c + f @ vec(0, 0.078, 0.160), (0.048, 0.044, 0.036), lit, "body", f, "lens")
    for sign in (-1, 1):
        s.ellipsoid(c + f @ vec(sign * 0.105, 0.110, 0.100), (0.022, 0.022, 0.018), lit, "body", f,
                    f"small{sign}")
    muzzle = c
    for sign in (-1, 1):
        root = c + f @ vec(sign * 0.115, -0.015, 0.10 - 0.03 * shot)
        muzzle = root + f @ vec(0, 0, 0.17)
        s.tube(root, muzzle, 0.030, 0.026, "gunmetal", "guns", f"gun{sign}")
        if shot > 0.05:
            add_flash(s, muzzle, f @ vec(0, 0, 1), f @ vec(0, 1, 0), 0.075 * shot)
    s.tube(c + f @ vec(0.06, 0.15, -0.06), c + f @ vec(0.075, 0.28, -0.09), 0.010, 0.008, "metal",
           "body", "aerial")
    s.ellipsoid(c + f @ vec(0.075, 0.29, -0.09), (0.022,) * 3, "flame", "body", f, "tip")
    _burn(s, c + vec(0, 0.10, -0.03), dead, p["sway"])
    return _finish(Posed(s, {"head": c, "chest": c, "weapon_tip": muzzle}), 0)


MACHINES: dict[str, Builder] = {
    "tank": _tank, "helicopter": _helicopter, "catapult": _catapult, "ballista": _ballista,
    "beetle": _beetle, "ladybug": _beetle, "spiderbot": _spiderbot,
}
