"""More animals and vermin: llama, moose, hyena, hamster, walrus, mantis, lobster, leech and others."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation import creatures
from spriteforge.animation.beasts import FEATURES, Shape, round_ears, thin_tail, walker
from spriteforge.animation.creatures import _dead, _end, _grazer, _stride
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, b_bulk
from spriteforge.animation.sea import SEA
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]


# --- on four legs -----------------------------------------------------------------------------------
def _llama(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: creatures.Grazer, wide: float,
           deep: float) -> None:
    for i, z in enumerate(np.linspace(-1, 1, 6)):  # a thick fleece over the back and up the neck
        for x in (-0.62, 0.0, 0.62):
            s.ellipsoid(mid + vec(wide * x, deep * (0.52 - 0.28 * abs(x)), k.long * float(z)),
                        (0.082, 0.082, 0.080), "hair", "body", group=f"wool{i % 2}{x}")
    chest = mid + vec(0, 0.02, k.long * 0.75)
    for i, t in enumerate(np.linspace(0.05, 0.80, 6)):
        r = 0.112 - 0.034 * t
        s.ellipsoid(chest + (head - chest) * t + vec(0, 0, -0.02), (r, 0.066, r), "hair", "body",
                    group=f"ruff{i % 2}")
    for sign in (-1, 1):  # ears like two bananas
        low = head + f @ vec(sign * 0.050, 0.070, -0.02)
        s.tube(low, low + f @ vec(sign * 0.034, 0.115, -0.005), 0.028, 0.010, "skin", "head",
               f"ear{sign}")
    s.ellipsoid(head + f @ vec(0, 0.085, -0.005), (0.056, 0.046, 0.056), "hair", "head", f, "tuft")
    s.ellipsoid(mid + vec(0, deep * 0.45, -k.long * 1.10), (0.050, 0.062, 0.050), "hair", "tail")
    blanket = mid + vec(0, deep * 0.62, -0.01)  # the woven blanket on its back
    s.ellipsoid(blanket, (wide * 1.16, deep * 0.66, 0.110), "cloth", "body", group="blanket")
    for edge in (-0.062, 0.062):
        s.ellipsoid(blanket + vec(0, 0.004, edge), (wide * 1.12, deep * 0.66, 0.016), "gold", "body",
                    group="blanket")


def _moose(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    for sign in (-1, 1):  # antlers like open hands
        low = head + f @ vec(sign * 0.045, 0.075, -0.03)
        palm = low + f @ vec(sign * 0.145, 0.060, -0.02)
        s.tube(low, palm, 0.026, 0.030, "bone", "horns", f"antler{sign}")
        blade = f @ rot_z(sign * 34)
        s.ellipsoid(palm + blade @ vec(sign * 0.060, 0.015, 0), (0.092, 0.030, 0.078), "bone", "horns",
                    blade, f"antler{sign}")
        for i, a in enumerate(np.radians((-60, -22, 16, 54, 88))):
            root = palm + blade @ vec(sign * (0.060 + 0.075 * np.cos(a)), 0.02, 0.062 * np.sin(a))
            s.tube(root, root + blade @ vec(sign * 0.060 * np.cos(a), 0.045, 0.050 * np.sin(a)), 0.020,
                   0.007, "bone", "horns", f"antler{sign}{i % 2}")
        ear = head + f @ vec(sign * 0.070, 0.035, -0.05)
        s.tube(ear, ear + f @ vec(sign * 0.070, 0.0, -0.02), 0.030, 0.012, "skin", "head", f"ear{sign}")
    nose = head + f @ vec(0, -0.055, k.muzzle[0] + 0.01)
    s.ellipsoid(nose, (0.064, 0.056, 0.056), "belly", "head", f, "muzzle")
    for sign in (-1, 1):
        s.ellipsoid(nose + f @ vec(sign * 0.030, 0.012, 0.046), (0.012, 0.015, 0.012), "eye", "face", f,
                    "muzzle")
    s.tube(head + f @ vec(0, -0.09, 0.05), head + f @ vec(0, -0.185, 0.045), 0.032, 0.010, "hair",
           "head", "bell")
    s.ellipsoid(mid + vec(0, deep * 0.62, k.long * 0.55), (wide * 0.72, deep * 0.62, k.long * 0.46),
                "hair", "body", group="hump")
    s.ellipsoid(mid + vec(0, deep * 0.3, -k.long * 1.08), (0.034, 0.044, 0.034), "hair", "tail")


def _hyena(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.050, 0.72)
    s.ellipsoid(mid + vec(0, deep * 0.42, k.long * 0.62), (wide * 0.94, deep * 0.80, k.long * 0.48),
                "skin", "body", group="trunk")  # high shoulders, low hips
    chest = mid + vec(0, deep * 0.95, k.long * 0.80)
    for i, t in enumerate(np.linspace(-0.55, 0.9, 7)):  # a stiff mane along the neck and back
        low = chest + (head + f @ vec(0, 0.07, -0.05) - chest) * max(t, 0) + vec(
            0, 0.06 * min(t, 0), 0.30 * min(t, 0))
        s.tube(low, low + vec(0, 0.064, -0.040), 0.032, 0.007, "hair", "mane", f"lock{i % 2}")
    for i, (x, y, z) in enumerate(((0.80, 0.45, 0.45), (0.92, 0.10, 0.10), (0.78, 0.55, -0.20),
                                   (0.90, 0.05, -0.50), (0.60, 0.72, -0.62), (0.92, -0.05, 0.62))):
        for sign in (-1, 1):
            s.ellipsoid(mid + vec(sign * wide * x, deep * y, k.long * z), (0.030, 0.026, 0.030), "hair",
                        "body", group=f"spot{i}")
    for sign in (-1, 1):  # it always grins
        s.tube(head + f @ vec(sign * 0.022, -0.070, 0.165), head + f @ vec(sign * 0.060, -0.045, 0.105),
               0.011, 0.009, "eye_white", "face", f"grin{sign}")
    s.ellipsoid(head + f @ vec(0, -0.038, 0.130), (0.054, 0.046, 0.070), "hair", "head", f, "snout")
    thin_tail(s, p, mid + vec(0, deep * 0.2, -k.long), -0.12, 0.10, 0.026, "hair")


def _hamster(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float,
             deep: float) -> None:
    round_ears(s, head, f, k, 0.044, 0.70)
    for sign in (-1, 1):  # full cheeks
        s.ellipsoid(head + f @ vec(sign * 0.070, -0.042, 0.055), (0.060, 0.054, 0.056), "belly", "head",
                    f, f"cheek{sign}")
        s.ellipsoid(head + f @ vec(sign * 0.015, -0.074, 0.125), (0.011, 0.018, 0.010), "eye_white",
                    "face", f, "teeth")
    s.ellipsoid(mid + vec(0, deep * 0.36, -k.long * 0.25), (wide * 0.82, deep * 0.80, k.long * 0.86),
                "hair", "body", group="patch")
    s.ellipsoid(mid + vec(0, -deep * 0.32, 0), (wide * 0.95, deep * 0.74, k.long * 1.04), "belly",
                "body", group="under")
    s.ellipsoid(mid + vec(0, 0, -k.long * 1.15), (0.026, 0.026, 0.026), "belly", "tail")


# --- in the water -----------------------------------------------------------------------------------
def _walrus(spec: CharacterSpec, p: Pose) -> Posed:
    posed = SEA["seal"](spec, p)
    s, head = posed.scene, posed.anchors["head"]
    f = rot_x(p["head"] * 0.6 - 10 * max(p["draw"], 0))
    for sign in (-1, 1):  # a broad moustache and two tusks
        cheek = head + f @ vec(sign * 0.044, -0.040, 0.098)
        s.ellipsoid(cheek, (0.058, 0.046, 0.046), "belly", "head", f, f"pad{sign}")
        for x, y in ((-0.02, 0.0), (0.02, -0.012), (0.0, 0.018)):
            s.ellipsoid(cheek + f @ vec(x, y, 0.044), (0.008,) * 3, "hair", "face", f, f"pad{sign}")
        low = head + f @ vec(sign * 0.040, -0.070, 0.112)
        bend = low + f @ vec(sign * 0.006, -0.085, 0.020)
        s.tube(low, bend, 0.021, 0.017, "bone", "face", f"tusk{sign}")
        s.tube(bend, bend + f @ vec(0, -0.050, -0.006), 0.017, 0.006, "bone", "face", f"tusk{sign}")
    return posed


def _eel(spec: CharacterSpec, p: Pose) -> Posed:
    """A long fish that swims in curves, with a fin along its back and sparks round its body."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    turn = np.pi * _stride(p) * 0.9 + p["sway"] / 9
    c = vec(0, 0.20 * (1 - 0.6 * down), 0)
    path = []
    for t in np.linspace(0, 1, 30):
        r = bulk * (0.022 + 0.062 * float(np.sin(np.pi * min(0.05 + 0.55 * t, 0.5))))
        path.append((c + vec(0.135 * np.sin(6.4 * t + turn) * (1 - 0.6 * t),
                             0.020 * np.sin(5 * t + turn), -0.50 + 0.72 * t + 0.10 * strike), r))
    for i, (at, r) in enumerate(path):
        s.ellipsoid(at, (r, r * 1.08, r * 1.1), "skin", "body", group="trunk")
        s.ellipsoid(at - vec(0, r * 0.45, 0), (r * 0.80, r * 0.70, r), "belly", "body", group="under")
        if 1 < i < 25:
            s.ellipsoid(at + vec(0, r + 0.022, 0), (0.012, 0.040, r * 0.9), "hair", "fin",
                        group="fin")
            if i % 4 == 0:
                for sign in (-1, 1):
                    s.ellipsoid(at + vec(sign * r * 0.92, 0.010, 0), (0.014, 0.018, 0.020), "gold",
                                "body", group=f"spot{i}")
    head = path[-1][0] + vec(0, 0.012, 0.070)
    f = rot_x(p["head"] * 0.5 - 6 * strike)
    s.ellipsoid(head, (0.094 * bulk, 0.082, 0.112), "skin", "head", f, "skull")
    s.ellipsoid(head + f @ vec(0, -0.030, 0.075), (0.062, 0.022 + 0.026 * strike, 0.050),
                "gape" if strike > 0.3 else "belly", "head", f, "jaw")
    for sign in (-1, 1):
        fin = path[-4][0] + vec(sign * 0.085, -0.02, -0.02)
        s.ellipsoid(fin, (0.058, 0.014, 0.036), "hair", f"fin{sign}",
                    rot_y(sign * 30) @ rot_z(sign * 16 * np.sin(p["sway"] / 4)), f"fin{sign}")
    _creature_eyes(s, head, f, (0.096 * bulk, 0.084, 0.114), p, 0.024, 0.030, 42, 24)
    if not down:
        for i in range(3 + 3 * (strike > 0.3)):  # lightning in short broken lines
            around = p["sway"] / 3 + 2.1 * i
            root = path[(5 + 7 * i) % 28][0] + vec(0.13 * np.cos(around),
                                                   0.10 + 0.03 * np.sin(around), 0)
            bend = root + vec(0.040, 0.035, 0.030)
            s.tube(root, bend, 0.012, 0.012, "glow", "spark", f"spark{i}")
            s.tube(bend, bend + vec(-0.030, 0.045, 0.020), 0.012, 0.005, "glow", "spark", f"spark{i}")
    return _end(s, p, head, c, tip=180, lift=0.06 * (1 - down))


def _lobster(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike = b_bulk(spec), max(p["draw"], 0)
    c = vec(0, 0.135 + max(p["bob"], 0), 0.06)
    for t in np.linspace(0, 1, 6):  # the shell of the chest, narrower at the front
        r = (0.128 - 0.045 * t) * bulk
        s.ellipsoid(c + vec(0, 0.012 * t, -0.07 + 0.22 * t), (r, r * 0.80, 0.062), "skin", "body",
                    group="shell")
    curl = 0.6 + 0.35 * strike + 0.10 * abs(_stride(p))
    at, bent = c + vec(0, 0.0, -0.105), 0.0
    for i in range(6):  # a jointed tail that curls down
        size = (0.118 - 0.010 * i) * bulk
        s.ellipsoid(at, (size, size * 0.70, 0.044), "skin" if i % 2 else "hair", "tail", rot_x(-bent),
                    f"ring{i}")
        bent += 9 * curl
        at = at + rot_x(-bent) @ vec(0, 0, -0.058)
        at[1] = max(at[1], 0.05)
    for i, a in enumerate((-52, -26, 0, 26, 52)):  # and the fan at its end
        blade = rot_y(180 + a)
        s.ellipsoid(at + blade @ vec(0, -0.01, 0.060), (0.034, 0.014, 0.064),
                    "hair" if i % 2 else "skin", "tail", blade, f"fan{i}")
    head = c + vec(0, 0.030, 0.170)
    s.tube(head, head + vec(0, 0.018, 0.085), 0.034, 0.006, "skin", "head", "beak")
    for sign in (-1, 1):
        stalk = head + vec(sign * 0.052, 0.050, 0.010)
        s.tube(head + vec(sign * 0.038, 0.0, 0), stalk, 0.017, 0.017, "skin", "head", f"stalk{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(stalk, (0.030, 0.032, 0.030), "eye", "face", group=f"eye{sign}")
            s.ellipsoid(stalk + vec(-0.008, 0.014, 0.022), (0.011,) * 3, "eye_white", "face",
                        group=f"eye{sign}")
        root = head + vec(sign * 0.030, 0.0, 0.045)
        wave = 0.03 * np.sin(p["sway"] / 5 + sign)
        for t in np.linspace(0, 1, 12):  # feelers longer than its body
            s.ellipsoid(root + vec(sign * (0.04 + 0.20 * t) * t + wave * t, 0.16 * np.sin(1.8 * t),
                                   0.10 * np.sin(2.6 * t) - 0.22 * t * t),
                        (0.013 - 0.004 * t,) * 3, "hair", "head", group=f"feeler{sign}")
        for i, turn in enumerate((62, 88, 116, 140)):
            step = _stride(p) * (1 if (i + (sign > 0)) % 2 else -1)
            a = np.radians(turn - 13 * step)
            out = vec(sign * np.sin(a), 0, np.cos(a))
            knee = c + out * 0.185 + vec(0, 0.010 + 0.03 * max(step, 0), 0)
            s.tube(c + out * 0.08 - vec(0, 0.03, 0), knee, 0.022, 0.018, "skin", f"leg{sign}{i}")
            s.tube(knee, vec(0, 0.012 + 0.03 * max(step, 0), c[2]) + out * 0.265, 0.018, 0.008, "hair",
                   f"leg{sign}{i}")
        lift = 0.13 * strike + 0.02 * (sign * _stride(p) > 0)
        elbow = c + vec(sign * 0.200, 0.02 + lift * 0.5, 0.135)
        claw = c + vec(sign * (0.185 - 0.05 * strike), 0.035 + lift, 0.270)
        big = 1.15 if sign > 0 else 0.92  # one crushes, the other cuts
        s.tube(c + vec(sign * 0.085, 0, 0.10), elbow, 0.030, 0.034, "skin", f"claw{sign}", f"arm{sign}")
        s.tube(elbow, claw, 0.034, 0.044, "skin", f"claw{sign}", f"arm{sign}")
        s.ellipsoid(claw + vec(0, 0.008, 0.045), (0.066 * big, 0.052, 0.088 * big), "skin",
                    f"claw{sign}", group=f"palm{sign}")
        gape = 0.020 + 0.040 * strike
        for side in (-1, 1):
            low = claw + vec(side * 0.036, 0.012, 0.095)
            s.tube(low, claw + vec(side * gape, 0.030, 0.095 + 0.105 * big), 0.036 if side == sign else
                   0.026, 0.009, "skin" if side == sign else "hair", f"claw{sign}", f"tip{sign}{side}")
    return _end(s, p, head, c, tip=180)


# --- vermin -----------------------------------------------------------------------------------------
def _mantis(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.210 * (1 - 0.4 * down) + p["bob"], -0.06)
    for t in np.linspace(0, 1, 9):  # a long belly held level behind, under folded wings
        r = (0.050 + 0.046 * float(np.sin(np.pi * min(0.15 + 0.8 * t, 1)))) * bulk
        s.ellipsoid(c + vec(0, 0.020 * t, 0.04 - 0.31 * t), (r, r * 0.92, 0.040), "belly", "body",
                    group=f"ring{int(t * 8) % 2}")
    for sign in (-1, 1):
        s.ellipsoid(c + vec(sign * 0.034, 0.066, -0.145), (0.050, 0.030, 0.190), "wing", f"wing{sign}",
                    rot_y(sign * (4 + 22 * strike)), f"wing{sign}")
    neck = c + vec(0, 0.285 * (1 - 0.7 * down), 0.150 + 0.05 * strike)
    s.tube(c + vec(0, 0.01, 0.02), neck, 0.050 * bulk, 0.036, "skin", "body", "chest", steps=8)
    head = neck + vec(0, 0.055, 0.035)
    f = rot_x(p["head"] * 0.6 + 6 * strike) @ rot_y(9 * np.sin(p["sway"] / 8))
    s.ellipsoid(head, (0.084, 0.056, 0.056), "skin", "head", f, "skull")  # a triangle: wide brow, chin
    s.tube(head, head + f @ vec(0, -0.076, 0.030), 0.046, 0.014, "skin", "head", "skull")
    for sign in (-1, 1):
        if p["eyes"] > 0.5:
            s.ellipsoid(head + f @ vec(sign * 0.080, 0.022, 0.018), (0.040, 0.050, 0.042), "gold",
                        "face", f, f"eye{sign}")
            s.ellipsoid(head + f @ vec(sign * 0.086, 0.022, 0.050), (0.013, 0.017, 0.013), "eye", "face",
                        f, f"eye{sign}")
        root = head + f @ vec(sign * 0.024, 0.045, 0.01)
        s.tube(root, root + f @ vec(sign * 0.070, 0.120, 0.050 + 0.02 * np.sin(p["sway"] / 5 + sign)),
               0.011, 0.007, "hair", "head", f"feeler{sign}")
        # The arms fold like a prayer and shoot out like two scythes.
        shoulder = neck + vec(sign * 0.040, -0.045, 0.010)
        elbow = shoulder + vec(sign * (0.095 - 0.03 * strike), 0.030 - 0.02 * strike,
                               0.115 + 0.07 * strike)
        wrist = elbow + vec(sign * 0.015, 0.140 - 0.075 * strike, 0.050 + 0.075 * strike)
        tip = wrist + vec(-sign * 0.020, -0.165 - 0.02 * strike, 0.060 + 0.055 * strike)
        layer = f"arm_{'l' if sign > 0 else 'r'}"
        s.tube(shoulder, elbow, 0.026, 0.030, "skin", layer, f"arm{sign}")
        s.tube(elbow, wrist, 0.042, 0.030, "skin", layer, f"arm{sign}")
        s.tube(wrist, tip, 0.034, 0.005, "hair", layer, f"scythe{sign}", steps=8)
        for i in range(3):
            at = wrist + (tip - wrist) * (0.2 + 0.25 * i)
            s.tube(at, at + vec(-sign * 0.006, -0.010, -0.040), 0.011, 0.004, "hair", layer,
                   f"scythe{sign}")
        for i, turn in enumerate((70, 122)):
            step = _stride(p) * (1 if (i + (sign > 0)) % 2 else -1)
            a = np.radians(turn - 15 * step)
            out = vec(sign * np.sin(a), 0, np.cos(a))
            knee = c + out * 0.185 + vec(0, 0.055 + 0.03 * max(step, 0), 0)
            s.tube(c + out * 0.04, knee, 0.022, 0.017, "skin", f"leg{sign}{i}")
            s.tube(knee, vec(0, 0.012 + 0.04 * max(step, 0), c[2]) + out * 0.300, 0.017, 0.008, "hair",
                   f"leg{sign}{i}")
    return _end(s, p, head, c, tip=180)


def _leech(spec: CharacterSpec, p: Pose) -> Posed:
    """It loops along like an inchworm, and opens a round mouth full of teeth."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    loop = 0.5 + 0.5 * _stride(p)
    long, rise = 0.46 - 0.13 * loop + 0.08 * strike, (0.05 + 0.15 * loop) * (1 - down)
    at = vec(0, 0, 0)
    for i, t in enumerate(np.linspace(0, 1, 22)):
        r = (0.058 + 0.062 * float(np.sin(np.pi * min(0.10 + 0.72 * t, 1)))) * bulk
        lift = (0.17 + 0.07 * strike) * max(t - 0.66, 0) / 0.34 * (1 - down)
        at = vec(0.05 * np.sin(4.5 * t + p["sway"] / 8), r * 0.86 + rise * np.sin(np.pi * t) ** 2 + lift,
                 -long * 0.55 + long * t)
        s.ellipsoid(at, (r, r * 0.86, 0.034), "hair" if i % 4 == 0 else "skin", "body",
                    group=f"ring{i % 4 == 0}")
        s.ellipsoid(at - vec(0, r * 0.35, 0), (r * 0.90, r * 0.62, 0.034), "belly", "body",
                    group="under")
        for sign in (-1, 1):
            if i % 4 == 2:
                s.ellipsoid(at + vec(sign * r * 0.52, r * 0.70, 0), (0.021, 0.018, 0.024), "gold",
                            "body", group=f"spot{i}")
    f = rot_x(-14 + 10 * strike + p["head"] * 0.5)
    head = at + vec(0, 0.012, 0.040)
    size = 0.112 + 0.022 * strike
    s.ellipsoid(head, (size, size, 0.066), "skin", "head", f, "lip")
    s.ellipsoid(head + f @ vec(0, 0, 0.036), (size * 0.78, size * 0.78, 0.044), "gape", "face", f,
                "gape")
    for i in range(9):
        a = 2 * np.pi * i / 9
        rim = head + f @ vec(size * 0.74 * np.sin(a), size * 0.74 * np.cos(a), 0.066)
        s.tube(rim, rim + f @ vec(-0.040 * np.sin(a), -0.040 * np.cos(a), 0.016), 0.019, 0.005, "bone",
               "face", f"tooth{i}")
    if p["eyes"] > 0.5:
        for x, y in ((-0.050, 0.098), (0.050, 0.098), (-0.092, 0.050), (0.092, 0.050)):
            s.ellipsoid(head + f @ vec(x, y, 0.020), (0.018, 0.018, 0.018), "glow", "face", f, "eyes")
    return _end(s, p, head, vec(0, 0.10, 0), tip=0)


def _centipede(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    turn = np.pi * _stride(p) * 0.8 + p["sway"] / 12
    count, at = 13, vec(0, 0, 0)
    for i in range(count):  # plates in a line that winds, each with a pair of legs
        t = i / (count - 1)
        front = max(t - 0.72, 0) / 0.28
        r = (0.058 + 0.030 * float(np.sin(np.pi * min(0.12 + 0.62 * t, 1)))) * bulk
        at = vec(0.125 * np.sin(5.6 * t + turn) * (1 - 0.7 * t),
                 0.072 + (0.13 + 0.07 * strike) * front ** 1.3 * (1 - down), -0.43 + 0.66 * t)
        s.ellipsoid(at, (r * 1.12, r * 0.62, 0.040), "skin" if i % 2 else "hair", "body",
                    group=f"plate{i}")
        s.ellipsoid(at - vec(0, r * 0.28, 0), (r * 0.80, r * 0.46, 0.042), "belly", "body",
                    group="under")
        for sign in (-1, 1):
            step = np.sin(1.5 * i + 2.6 * np.pi * _stride(p) + (0 if sign > 0 else np.pi))
            knee = at + vec(sign * (r + 0.062), 0.022 + 0.018 * max(step, 0), 0.026 * step)
            foot = vec(at[0] + sign * (r + 0.128), max(0.010 + 0.02 * max(step, 0), at[1] - 0.10),
                       at[2] + 0.045 * step - 0.012)
            s.tube(at + vec(sign * r * 0.8, 0, 0), knee, 0.019, 0.016, "gold", f"leg{sign}{i}")
            s.tube(knee, foot, 0.016, 0.006, "gold", f"leg{sign}{i}")
    head = at + vec(0, 0.022, 0.075)
    f = rot_x(p["head"] * 0.6 + 8 * strike)
    s.ellipsoid(head, (0.106 * bulk, 0.072, 0.092), "skin", "head", f, "skull")
    for sign in (-1, 1):
        root = head + f @ vec(sign * 0.044, 0.046, 0.050)
        bend = root + f @ vec(sign * 0.085, 0.080, 0.060)
        s.tube(root, bend, 0.015, 0.012, "hair", "head", f"feeler{sign}")
        s.tube(bend, bend + f @ vec(sign * 0.050, -0.010, 0.075 + 0.02 * np.sin(p["sway"] / 4)), 0.012,
               0.007, "hair", "head", f"feeler{sign}")
        jaw = head + f @ vec(sign * 0.062, -0.035, 0.060)
        s.tube(jaw, jaw + f @ vec(sign * (0.012 + 0.03 * strike), -0.012, 0.055), 0.026, 0.020, "gape",
               "face", f"jaw{sign}")
        s.tube(jaw + f @ vec(sign * (0.012 + 0.03 * strike), -0.012, 0.055),
               jaw + f @ vec(-sign * (0.040 - 0.05 * strike), -0.020, 0.095), 0.020, 0.005, "gape",
               "face", f"jaw{sign}")
        tail = vec(0.125 * np.sin(turn), 0.070, -0.46)  # two long tails
        s.tube(tail, tail + vec(sign * 0.060, 0.020, -0.110), 0.019, 0.006, "gold", "tail",
               f"tail{sign}")
    _creature_eyes(s, head, f, (0.108 * bulk, 0.074, 0.094), p, 0.022, 0.028, 36, 26)
    return _end(s, p, head, vec(0, 0.08, 0), tip=180)


creatures.SHAPES["llama"] = creatures.Grazer(0.20, 0.130, 0.130, 0.27, 0.038, (0.078, 0.088, 0.092),
                                             0.12, (0.35, 0.10))
creatures._FEATURES["llama"] = _llama
FEATURES.update({"moose": _moose, "hyena": _hyena, "hamster": _hamster})

SHAPES = {
    "moose": Shape(0.25, 0.145, 0.150, 0.31, 0.042, (0.092, 0.100, 0.110), (0.19, 0.20), (0.17, 0.062)),
    "hyena": Shape(0.20, 0.112, 0.112, 0.20, 0.040, (0.112, 0.104, 0.108), (0.17, 0.17), (0.13, 0.056),
                   (0.024, 0.034, 34)),
    "hamster": Shape(0.13, 0.130, 0.125, 0.045, 0.034, (0.124, 0.116, 0.112), (0.07, 0.11),
                     (0.09, 0.044), (0.030, 0.042, 40)),
}
FAUNA: dict[str, Builder] = {
    "llama": _grazer("llama"), **{kind: walker(kind, shape) for kind, shape in SHAPES.items()},
    "walrus": _walrus, "eel": _eel, "lobster": _lobster, "mantis": _mantis, "leech": _leech,
    "centipede": _centipede,
}
