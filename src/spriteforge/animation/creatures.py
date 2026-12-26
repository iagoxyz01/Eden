"""Animals and monsters that are not people, drawn so that they read from every side.

Each builder turns the same pose that moves a person into its own movement: ``leg_r`` and ``leg_l``
swing the gait, ``draw`` strikes, ``lean`` lunges, ``fall`` tips the body over. The front is +z.
Materials: ``skin`` is the main colour, ``hair`` the second one, ``belly`` the soft parts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from spriteforge.animation.rig import Pose, Posed, _creature_eyes, _finish, _limb, b_bulk
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

ONE = np.eye(3)


def _dead(p: Pose) -> float:
    return min(p["fall"] / 88, 1.0)


def _stride(p: Pose) -> float:
    """The gait as one number from -1 to 1."""
    return float(np.clip((p["leg_r"] - p["leg_l"]) / 60, -1, 1))


def _end(
    s: Scene, p: Pose, head: Vec, chest: Vec, tip: float = 0.0, lift: float | None = None,
    joints: dict[str, Vec] | None = None,
) -> Posed:
    """Lunge, tip a dead body over by ``tip`` degrees, and put it on the floor."""
    posed = Posed(s, {"head": head, "chest": chest}, joints or {})
    ahead = 0.12 * max(p["draw"], 0) - 0.05 * max(-p["lean"], 0) / 10
    posed.move(rot_z(tip * _dead(p)), vec(0, 0, ahead))
    if tip and _dead(p):  # lying down, it stays over the ground point
        low, high = (f(float(q.center[0]) for q in s.prims) for f in (min, max))
        posed.move(ONE, vec(-(low + high) / 2 * _dead(p), 0, 0))
    return _finish(posed, p["lift"] if lift is None else lift)


# --- farm animals -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Grazer:
    long: float  # half the length of the trunk
    wide: float
    deep: float  # half the height of the trunk
    leg: float
    thick: float
    head: tuple[float, float, float]
    muzzle: float  # how far it sticks out
    neck: tuple[float, float]  # up and ahead from the chest


SHAPES = {
    "cow": Grazer(0.27, 0.185, 0.175, 0.24, 0.052, (0.128, 0.130, 0.130), 0.15, (0.21, 0.16)),
    "pig": Grazer(0.21, 0.185, 0.165, 0.13, 0.050, (0.145, 0.138, 0.125), 0.12, (0.10, 0.17)),
    "sheep": Grazer(0.21, 0.200, 0.180, 0.17, 0.040, (0.105, 0.118, 0.108), 0.09, (0.14, 0.18)),
    "horse": Grazer(0.27, 0.140, 0.145, 0.34, 0.044, (0.094, 0.104, 0.118), 0.17, (0.30, 0.17)),
    "bull": Grazer(0.26, 0.180, 0.200, 0.18, 0.052, (0.112, 0.128, 0.120), 0.13, (0.07, 0.19)),
    "boar": Grazer(0.23, 0.165, 0.175, 0.16, 0.044, (0.122, 0.128, 0.130), 0.17, (0.05, 0.19)),
    "goat": Grazer(0.19, 0.135, 0.130, 0.22, 0.034, (0.082, 0.098, 0.100), 0.14, (0.21, 0.16)),
    "donkey": Grazer(0.23, 0.150, 0.150, 0.26, 0.042, (0.104, 0.112, 0.118), 0.17, (0.22, 0.17)),
    "unicorn": Grazer(0.27, 0.140, 0.145, 0.34, 0.044, (0.094, 0.104, 0.118), 0.17, (0.30, 0.17)),
}


def _grazer(kind: str) -> Callable[[CharacterSpec, Pose], Posed]:
    k = SHAPES[kind]

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        bulk = b_bulk(spec)
        wide, deep = k.wide * bulk, k.deep * (0.5 + 0.5 * bulk)
        mid = vec(0, k.leg + deep * 0.75 + p["bob"], 0)
        for t in np.linspace(-1, 1, 7):
            belly = 1 + 0.08 * np.cos(np.pi * t)
            s.ellipsoid(mid + vec(0, 0.012 * t, k.long * 0.62 * t),
                        (wide * belly, deep * belly, k.long * 0.52), "skin", "body", group="trunk",
                        shade=(1, 1, 0.5))
        for index, (at, sign, phase) in enumerate((
                (0.72, -1, "r"), (0.72, 1, "l"), (-0.78, -1, "l"), (-0.78, 1, "r"))):
            top = mid + vec(sign * wide * 0.52, -deep * 0.45, k.long * at)
            foot_mat = "hair" if kind == "sheep" else "skin"
            _, foot, shin = _limb(
                s, top, ONE, p[f"leg_{phase}"] * 0.8, -p[f"knee_{phase}"] * 0.55, 0,
                k.leg + deep * 0.12, (k.thick * 1.25, k.thick, k.thick * 0.85),
                ("skin", foot_mat), f"leg_{index}")
            s.ellipsoid(foot + shin @ vec(0, -0.004, 0.010),
                        (k.thick * 1.02, k.thick * 0.62, k.thick * 1.2), "boots", f"leg_{index}",
                        shin, f"hoof{index}")

        chest = mid + vec(0, 0.02, k.long * 0.75)
        nod = rot_x(p["head"] * 0.6 - 700 * min(p["bob"], 0) + p["lean"] * 0.7
                    + 5 * p["draw"])
        head = chest + nod @ vec(0, k.neck[0], k.neck[1] + 0.03)
        s.tube(chest, head - nod @ vec(0, 0, 0.03), deep * 0.72, k.head[0] * 0.92, "skin", "body",
               "trunk" if kind == "sheep" else "neck", steps=6)
        s.ellipsoid(head, k.head, "hair" if kind == "sheep" else "skin", "head", nod, "skull")
        nose = head + nod @ vec(0, -k.head[1] * 0.34, k.muzzle)
        size = k.head[0]
        s.tube(head + nod @ vec(0, -k.head[1] * 0.2, k.head[2] * 0.4), nose, size * 0.82,
               size * (0.72 if kind != "pig" else 0.52),
               "belly" if kind in ("cow", "pig", "boar", "bull") else
               "hair" if kind == "sheep" else "skin", "head", "muzzle")
        for sign in (-1, 1):
            s.ellipsoid(nose + nod @ vec(sign * size * 0.3, size * 0.1, size * 0.62),
                        (0.016, 0.02, 0.015), "eye", "face", nod, "muzzle")
        if kind in ("cow", "sheep") and p["eyes"] > 0.5:  # a dark face needs white around the eye
            for sign in (-1, 1):
                a = np.radians(sign * (38 + 10 * abs(np.sin(np.radians(p["yaw"])))))
                s.ellipsoid(head + nod @ vec(k.head[0] * np.sin(a) * 0.98, k.head[1] * 0.28,
                                             k.head[2] * np.cos(a) * 0.98), (0.030, 0.040, 0.034),
                            "eye_white", "face", nod, "skull")
        _creature_eyes(s, head, nod, (k.head[0] * 1.02, k.head[1], k.head[2] * 1.02), p, 0.022, 0.036,
                       38, 18)
        _FEATURES[kind](s, p, mid, head, nod, k, wide, deep)
        return _end(s, p, head, mid, tip=-84)

    return build


def _ears(s: Scene, head: Vec, f: Vec, k: Grazer, out: float, up: float, long: float) -> None:
    for sign in (-1, 1):
        a = head + f @ vec(sign * k.head[0] * 0.8, k.head[1] * 0.55, -0.02)
        s.tube(a, a + f @ vec(sign * out, up, -0.01), 0.036, 0.018, "skin", "head", f"ear{sign}",
               steps=max(3, int(long * 20)))


def _cow(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Grazer, wide: float, deep: float) -> None:
    # Patches are shells a little larger than the trunk, so they follow it from every side.
    for x, y, z, r in ((0.62, 0.35, 0.10, 0.115), (-0.75, 0.10, -0.13, 0.12), (-0.35, 0.85, 0.16, 0.10),
                       (0.45, 0.70, -0.21, 0.09), (0.9, -0.2, -0.05, 0.06)):
        at = vec(x * wide, y * deep, z)
        s.ellipsoid(mid + at * 0.72, (r * 0.85, r * 0.85, r), "hair", "body", group="trunk")
    for sign in (-1, 1):  # dark cheeks and a white blaze, so that the face stands out from the front
        s.ellipsoid(head + f @ vec(sign * 0.080, 0.010, 0.030), (0.068, 0.122, 0.122), "hair", "head", f,
                    "skull")
    _ears(s, head, f, k, 0.10, -0.02, 0.2)
    for sign in (-1, 1):
        a = head + f @ vec(sign * 0.075, 0.10, -0.03)
        s.tube(a, a + f @ vec(sign * 0.065, 0.035, 0.01), 0.026, 0.022, "bone", "head", f"horn{sign}")
        s.tube(a + f @ vec(sign * 0.065, 0.035, 0.01), a + f @ vec(sign * 0.075, 0.095, 0.03), 0.022,
               0.008, "bone", "head", f"horn{sign}")
    s.ellipsoid(mid + vec(0, -deep * 0.92, -0.13), (0.075, 0.05, 0.075), "belly", "body", group="udder")
    _tail(s, p, mid + vec(0, deep * 0.5, -k.long * 1.05), 0.24, "hair")


def _bull(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Grazer, wide: float, deep: float) -> None:
    for at, r in ((0.62, 1.12), (0.34, 1.06)):  # the hump of the shoulders
        s.ellipsoid(mid + vec(0, deep * 0.42, k.long * at), (wide * 0.86 * r, deep * 0.80, 0.13), "skin",
                    "body", group="trunk")
    s.ellipsoid(head + f @ vec(0, 0.085, -0.01), (0.085, 0.055, 0.075), "hair", "head", f, "tuft")
    _ears(s, head, f, k, 0.09, -0.03, 0.18)
    for sign in (-1, 1):  # out, up and forward
        a = head + f @ vec(sign * 0.07, 0.09, -0.01)
        b = a + f @ vec(sign * 0.12, 0.03, 0.02)
        s.tube(a, b, 0.036, 0.030, "bone", "head", f"horn{sign}")
        s.tube(b, b + f @ vec(sign * 0.02, 0.12, 0.09), 0.030, 0.007, "bone", "head", f"horn{sign}")
    nose = head + f @ vec(0, -k.head[1] * 0.34 - 0.055, k.muzzle + 0.075)
    s.ellipsoid(nose, (0.026, 0.026, 0.012), "gold", "head", f, "ring")
    _tail(s, p, mid + vec(0, deep * 0.5, -k.long * 1.05), 0.26, "hair")


def _tail(s: Scene, p: Pose, root: Vec, long: float, tuft: str) -> None:
    wag = 0.05 * np.sin(p["sway"] / 5 + 3 * _stride(p))
    end = root + vec(wag, -long, -0.05)
    s.tube(root, end, 0.020, 0.014, "skin", "tail")
    s.ellipsoid(end, (0.03, 0.045, 0.03), tuft, "tail", group="tuft")


def _pig(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Grazer, wide: float, deep: float) -> None:
    for sign in (-1, 1):
        a = head + f @ vec(sign * 0.08, 0.085, 0.01)
        s.tube(a, a + f @ vec(sign * 0.045, 0.055, 0.045), 0.045, 0.012, "hair", "head", f"ear{sign}")
    back = mid + vec(0, deep * 0.35, -k.long * 1.05)
    for t in np.linspace(0, 1, 10):
        curl = 2 * np.pi * 1.4 * t + p["sway"] / 9
        s.ellipsoid(back + vec(0.035 * np.sin(curl), 0.035 * np.cos(curl), -0.07 * t), (0.016,) * 3,
                    "hair", "tail")


def _sheep(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Grazer, wide: float,
           deep: float) -> None:
    rng = np.random.default_rng(4)
    for i in range(30):  # curls of wool, evenly spread over the trunk
        up = 1 - 2 * (i + 0.5) / 30
        turn = i * 2.39996
        ring = np.sqrt(1 - up * up)
        if up < -0.72:
            continue
        at = vec(ring * np.cos(turn) * wide, up * deep, ring * np.sin(turn) * k.long * 1.06)
        r = float(rng.uniform(0.066, 0.082))
        s.ellipsoid(mid + at, (r, r, r), "skin", "body", group=f"curl{i % 7}")
    for x in (-0.05, 0.0, 0.05):
        s.ellipsoid(head + f @ vec(x, 0.10, -0.02), (0.05, 0.045, 0.06), "skin", "head", f, "cap")
    for sign in (-1, 1):
        a = head + f @ vec(sign * 0.08, 0.03, -0.01)
        s.tube(a, a + f @ vec(sign * 0.075, -0.025, 0), 0.030, 0.018, "hair", "head", f"ear{sign}")
    s.ellipsoid(mid + vec(0, 0.02, -k.long * 1.25), (0.05, 0.06, 0.05), "skin", "tail")


def _horse(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Grazer, wide: float,
           deep: float) -> None:
    _ears(s, head, f, k, -0.01, 0.085, 0.2)
    chest = mid + vec(0, 0.05, k.long * 0.75)
    wave = 0.03 * np.sin(p["sway"] / 6)
    for i, t in enumerate(np.linspace(0, 1, 8)):  # mane
        at = chest + (head + f @ vec(0, 0.09, -0.04) - chest) * t + vec(wave * (1 - t), 0.05, -0.085)
        s.ellipsoid(at, (0.034, 0.055, 0.050), "hair", "mane", group=f"lock{i // 2}")
    s.ellipsoid(head + f @ vec(0, 0.085, 0.05), (0.035, 0.035, 0.06), "hair", "mane", f, "lock9")
    s.ellipsoid(head + f @ vec(0, 0.0, 0.115), (0.034, 0.075, 0.05), "belly", "head", f, "skull")
    root = mid + vec(0, deep * 0.6, -k.long * 1.0)
    for t in np.linspace(0, 1, 9):
        s.ellipsoid(root + vec(wave * 2 * t, -0.30 * t * t - 0.02 * t, -0.13 * np.sin(1.7 * t)),
                    (0.034 + 0.022 * np.sin(np.pi * t),) * 3, "hair", "tail")


def _unicorn(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Grazer, wide: float,
             deep: float) -> None:
    _horse(s, p, mid, head, f, k, wide, deep)
    low = head + f @ vec(0, 0.085, 0.065)
    s.tube(low, low + f @ vec(0, 0.17, 0.085), 0.027, 0.005, "gold", "horns", "horn")


def _goat(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Grazer, wide: float, deep: float) -> None:
    _ears(s, head, f, k, 0.095, -0.015, 0.2)
    for sign in (-1, 1):  # horns that sweep back
        low = head + f @ vec(sign * 0.034, 0.080, 0.0)
        bend = low + f @ vec(sign * 0.020, 0.105, -0.045)
        s.tube(low, bend, 0.027, 0.021, "bone", "horns", f"horn{sign}")
        s.tube(bend, bend + f @ vec(sign * 0.030, 0.020, -0.095), 0.021, 0.007, "bone", "horns",
               f"horn{sign}")
    chin = head + f @ vec(0, -0.085, 0.115)
    s.tube(chin, chin + f @ vec(0, -0.115, 0.005), 0.034, 0.008, "belly", "head", "beard")
    s.ellipsoid(mid + vec(0, -deep * 0.30, 0), (wide * 0.94, deep * 0.78, k.long * 1.0), "belly", "body",
                group="trunk")
    back = mid + vec(0, deep * 0.55, -k.long * 1.05)
    s.tube(back, back + vec(0.03 * np.sin(p["sway"] / 5), 0.085, -0.050), 0.038, 0.014, "skin", "tail")


def _donkey(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Grazer, wide: float,
            deep: float) -> None:
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.055, 0.080, -0.03)
        tip = low + f @ vec(sign * 0.060, 0.205, -0.02 + 0.02 * np.sin(p["sway"] / 6 + sign))
        s.tube(low, tip, 0.040, 0.016, "skin", "head", f"ear{sign}")
        s.tube(low + f @ vec(0, 0.03, 0.022), tip + f @ vec(0, -0.04, 0.014), 0.020, 0.008, "belly",
               "head", f"ear{sign}")
    s.ellipsoid(head + f @ vec(0, -0.040, k.muzzle), (0.084, 0.072, 0.066), "belly", "head", f, "muzzle")
    for sign in (-1, 1):
        s.ellipsoid(head + f @ vec(sign * 0.034, -0.025, k.muzzle + 0.058), (0.015, 0.018, 0.013), "eye",
                    "face", f, "muzzle")
    chest = mid + vec(0, 0.05, k.long * 0.75)
    for i, t in enumerate(np.linspace(0, 1, 7)):  # a short stiff mane
        at = chest + (head + f @ vec(0, 0.09, -0.05) - chest) * t + vec(0, 0.065, -0.075)
        s.ellipsoid(at, (0.026, 0.044, 0.040), "hair", "mane", group=f"lock{i // 2}")
    s.ellipsoid(mid + vec(0, -deep * 0.35, 0), (wide * 0.93, deep * 0.74, k.long * 1.02), "belly",
                "body", group="trunk")
    _tail(s, p, mid + vec(0, deep * 0.5, -k.long * 1.05), 0.22, "hair")


def _boar(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Grazer, wide: float, deep: float) -> None:
    for sign in (-1, 1):
        a = head + f @ vec(sign * 0.075, 0.085, -0.01)
        s.tube(a, a + f @ vec(sign * 0.040, 0.085, 0.0), 0.042, 0.010, "skin", "head", f"ear{sign}")
        tusk = head + f @ vec(sign * 0.072, -0.075, 0.150)
        bend = tusk + f @ vec(sign * 0.034, 0.012, 0.030)
        s.tube(tusk, bend, 0.022, 0.018, "bone", "horns", f"tusk{sign}")
        s.tube(bend, bend + f @ vec(sign * 0.006, 0.075, 0.012), 0.018, 0.005, "bone", "horns",
               f"tusk{sign}")
    for i, t in enumerate(np.linspace(0, 1, 9)):  # bristles from the brow to the rump
        at = head + f @ vec(0, 0.110, -0.02) + (mid + vec(0, deep * 0.95, -k.long * 0.7) - head
                                               - f @ vec(0, 0.110, -0.02)) * t
        s.tube(at - vec(0, 0.03, 0), at + vec(0, 0.055 * (1 - 0.5 * t), -0.035), 0.036, 0.010, "hair",
               "mane", f"bristle{i % 3}")
    _tail(s, p, mid + vec(0, deep * 0.4, -k.long * 1.05), 0.13, "hair")


_FEATURES = {"boar": _boar, "goat": _goat, "donkey": _donkey, "cow": _cow, "pig": _pig, "sheep": _sheep,
             "bull": _bull,
             "horse": _horse, "unicorn": _unicorn}


def _chicken(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    f = rot_x(p["lean"] * 0.8 + 30 * p["draw"])
    c = vec(0, 0.30 + p["bob"], 0)
    s.ellipsoid(c, (0.19, 0.18, 0.22), "skin", "body", f)
    s.ellipsoid(c + f @ vec(0, 0.02, 0.10), (0.15, 0.16, 0.13), "skin", "body", f)
    for i, x in enumerate((-0.06, 0, 0.06)):
        s.tube(c + f @ vec(x, 0.06, -0.15), c + f @ vec(x * 1.8, 0.25, -0.29), 0.075, 0.035, "hair",
               "tail", f"plume{i}")
    peck = 0.03 * _stride(p)
    head = c + f @ vec(0, 0.27 + 2.2 * p["bob"], 0.13 + peck)
    s.tube(c + f @ vec(0, 0.08, 0.10), head, 0.13, 0.095, "skin", "body", "body")
    s.ellipsoid(head, (0.105, 0.105, 0.105), "skin", "head", f, "skull")
    s.tube(head + f @ vec(0, -0.01, 0.09), head + f @ vec(0, -0.03, 0.185), 0.036, 0.008, "gold", "head",
           "beak")
    for z, r in ((0.055, 0.036), (0.0, 0.046), (-0.055, 0.036)):
        s.ellipsoid(head + f @ vec(0, 0.115, z), (0.02, r, 0.034), "belly", "head", f, "comb")
    s.ellipsoid(head + f @ vec(0, -0.095, 0.10), (0.024, 0.036, 0.02), "belly", "head", f, "wattle")
    _creature_eyes(s, head, f, (0.104, 0.104, 0.104), p, 0.020, 0.028, 48, 14)
    flap = 55 * max(p["draw"], 0) + (35 * _dead(p)) + max(p["wing"] - 45, 0)
    for sign in (-1, 1):
        w = f @ rot_z(sign * flap)
        s.ellipsoid(c + f @ vec(sign * 0.165, 0.05, 0) + w @ vec(sign * 0.02, -0.06, -0.03),
                    (0.045, 0.105, 0.14), "wing", f"wing{sign}", w)
        leg = p["leg_r" if sign < 0 else "leg_l"]
        hip = c + vec(sign * 0.075, -0.14, 0.01)
        _, foot, shin = _limb(s, hip, ONE, leg, -10, 0, 0.15, (0.022, 0.018, 0.017), ("gold", "gold"),
                              f"leg{sign}")
        for turn in (-32, 0, 32):
            s.tube(foot, foot + shin @ rot_y(turn) @ vec(0, -0.01, 0.075), 0.016, 0.010, "gold",
                   f"leg{sign}", f"foot{sign}")
    return _end(s, p, head, c, tip=-88)


# --- monsters ---------------------------------------------------------------------------------------
def _spider(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    c = vec(0, 0.20 + p["bob"], 0.08)
    rear = c + vec(0, 0.07, -0.30)
    s.ellipsoid(rear, (0.215 * bulk, 0.20 * bulk, 0.235 * bulk), "skin", "body", rot_x(-14), "abdomen")
    for y, z, r in ((0.17, 0.02, 0.05), (0.165, -0.08, 0.04), (0.13, -0.16, 0.03)):
        s.ellipsoid(rear + vec(0, y * bulk, z), (r * 1.3, 0.035, r), "belly", "body", rot_x(-14),
                    "abdomen")
    s.ellipsoid(c, (0.13, 0.105, 0.14), "skin", "body", group="thorax")
    head = c + vec(0, 0.01, 0.13)
    s.ellipsoid(head, (0.10, 0.09, 0.09), "skin", "head", group="skull")
    if p["eyes"] > 0.5:
        for x, y, r in ((0.035, 0.028, 0.026), (0.075, 0.038, 0.018), (0.028, 0.068, 0.016)):
            for sign in (-1, 1):
                s.ellipsoid(head + vec(sign * x, y, 0.078 - 0.03 * (y > 0.05)), (r, r, 0.02), "eye",
                            "face", group="skull")
    bite = 0.04 * max(p["draw"], 0)
    for sign in (-1, 1):
        s.tube(head + vec(sign * 0.035, -0.04, 0.07), head + vec(sign * (0.03 + bite), -0.10, 0.10),
               0.024, 0.008, "bone", "face", f"fang{sign}")
    curl = _dead(p)
    gait = _stride(p)
    rear_up = 0.22 * max(p["draw"], 0)
    for sign in (-1, 1):
        for i, turn in enumerate((28, 66, 108, 150)):
            step = gait * (1 if (i + (sign > 0)) % 2 else -1)
            swing = np.radians(turn - 17 * step)
            way = vec(sign * np.sin(swing), 0, np.cos(swing))
            reach = (0.40 if i in (0, 3) else 0.36) * (1 - 0.5 * curl)
            hip = c + way * 0.10
            up = 0.035 * max(step, 0) + (rear_up if i == 0 else 0)
            knee = c + way * reach * 0.62 + vec(0, 0.17 - 0.05 * curl + up, 0)
            foot = c + way * (reach + 0.05) + vec(0, -c[1] + 0.02 + up * 1.4 + 0.3 * curl, 0)
            layer = f"leg_{'l' if sign > 0 else 'r'}{i}"
            s.tube(hip, knee, 0.030, 0.026, "skin", layer, layer)
            s.tube(knee, foot, 0.026, 0.012, "hair", layer, layer + "shin")
    return _end(s, p, head, c, tip=180)


def _crab(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    c = vec(0, 0.22 + p["bob"], 0)
    s.ellipsoid(c, (0.29 * bulk, 0.14, 0.20 * bulk), "skin", "body")
    s.ellipsoid(c - vec(0, 0.045, -0.01), (0.27 * bulk, 0.11, 0.19 * bulk), "belly", "body",
                group="under")
    for x, z in ((-0.12, -0.02), (0.13, 0.02), (0.02, -0.09), (-0.02, 0.07)):
        s.ellipsoid(c + vec(x, 0.115, z), (0.034, 0.03, 0.03), "hair", "body", group="body")
    for sign in (-1, 1):
        stalk = c + vec(sign * 0.075, 0.08, 0.15)
        top = stalk + vec(sign * 0.01, 0.115, 0.02)
        s.tube(stalk, top, 0.022, 0.022, "skin", "head", f"stalk{sign}")
        s.ellipsoid(top, (0.042,) * 3, "eye_white", "face", group=f"ball{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(top + vec(0, 0, 0.03), (0.022, 0.030, 0.02), "eye", "face", group=f"ball{sign}")
        for i, turn in enumerate((65, 95, 128)):
            step = _stride(p) * (1 if (i + (sign > 0)) % 2 else -1)
            a = np.radians(turn - 13 * step)
            way = vec(sign * np.sin(a), 0, np.cos(a))
            knee = c + way * 0.34 + vec(0, 0.02 + 0.03 * max(step, 0), 0)
            s.tube(c + way * 0.20 - vec(0, 0.04, 0), knee, 0.030, 0.026, "skin", f"leg{sign}{i}")
            s.tube(knee, c + way * 0.42 + vec(0, -c[1] + 0.02 + 0.03 * max(step, 0), 0), 0.026, 0.010,
                   "hair", f"leg{sign}{i}")
        lift = 0.20 * max(p["draw"], 0) + 0.03 * (sign * _stride(p) > 0)
        elbow = c + vec(sign * 0.33, 0.03 + lift * 0.5, 0.14)
        claw = c + vec(sign * (0.29 - 0.08 * p["draw"]), 0.08 + lift, 0.30)
        s.tube(c + vec(sign * 0.20, 0, 0.09), elbow, 0.04, 0.04, "skin", f"claw{sign}", f"arm{sign}")
        s.tube(elbow, claw, 0.04, 0.05, "skin", f"claw{sign}", f"arm{sign}")
        gape = 0.022 + 0.05 * max(p["draw"], 0)
        s.ellipsoid(claw + vec(0, 0.02, 0.02), (0.085, 0.08, 0.09), "skin", f"claw{sign}",
                    group=f"palm{sign}")
        for side in (-1, 1):
            s.tube(claw + vec(side * 0.045, 0.04, 0.05), claw + vec(side * gape, 0.10, 0.155),
                   0.048 if side == sign else 0.034, 0.010, "skin", f"claw{sign}", f"tip{sign}{side}")
    return _end(s, p, c, c, tip=180)


def _snake(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    dead = _dead(p)
    turn = np.pi * _stride(p) * 0.9 + p["bob"] * 25
    path = []
    for t in np.linspace(0, 1, 30):
        r = bulk * (0.018 + 0.075 * np.sin(np.pi * min(t * 0.62 + 0.03, 0.5)))
        path.append((vec(0.17 * np.sin(8.2 * t + turn) * (1 - 0.55 * t), r, -0.52 + 0.66 * t), r))
    for i, (at, r) in enumerate(path):
        s.ellipsoid(at, (r, r, r * 1.05), "hair" if i % 6 in (4, 5) else "skin", "body",
                    group=f"b{i // 6 % 2}{i % 6 > 3}", shade=(1, 1, 0.4))
    neck, r = path[-1]
    rise = (0.30 - 0.10 * p["draw"] + p["bob"]) * (1 - dead) + 0.07
    ahead = 0.14 + 0.16 * p["draw"] + p["lean"] / 220
    head = neck + vec(-neck[0] * 0.6, rise, ahead)
    for t in np.linspace(0, 1, 11):
        at = neck + (head - neck) * vec(t, np.sin(np.pi / 2 * t), t ** 1.8)
        w = 1 + 0.55 * np.sin(np.pi * t) * (1 - dead)
        s.ellipsoid(at, (r * w, r, r * 0.8), "skin", "body", group="neck", shade=(1, 0.3, 1))
        s.ellipsoid(at + vec(0, -0.01, r * 0.35), (r * w * 0.68, r * 0.6, r * 0.6), "belly", "body",
                    group="throat", shade=(1, 0.3, 1))
    f = rot_x(12 * p["draw"] + p["head"])
    s.ellipsoid(head + f @ vec(0, 0.02, 0.02), (0.115, 0.08, 0.125), "skin", "head", f, "skull")
    s.ellipsoid(head + f @ vec(0, -0.005, 0.11), (0.078, 0.058, 0.08), "skin", "head", f, "skull")
    _creature_eyes(s, head + f @ vec(0, 0.02, 0.02), f, (0.113, 0.079, 0.123), p, 0.022, 0.032, 42, 28)
    if p["draw"] > 0.3:
        for sign in (-1, 1):
            s.tube(head + f @ vec(sign * 0.04, -0.045, 0.15), head + f @ vec(sign * 0.04, -0.115, 0.165),
                   0.016, 0.005, "eye_white", "face", f"fang{sign}")
    elif p["squash"] < 0.08 and not dead:
        s.tube(head + f @ vec(0, -0.035, 0.18), head + f @ vec(0, -0.06, 0.27), 0.011, 0.009, "belly",
               "face", "tongue")
    return _end(s, p, head, neck, tip=0)


def _eye(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    dead = _dead(p)
    f = rot_x(p["lean"] * 0.8 + p["head"] * 0.5)
    c = vec(0, 0.36, 0)
    r = 0.255 * (0.7 + 0.3 * spec.body.bulk)
    s.ellipsoid(c, (r, r, r), "eye_white", "body", f, "ball")
    s.ellipsoid(c + f @ vec(0, 0.01, -0.035), (r * 1.06, r * 1.05, r * 0.98), "skin", "body", f, "hide")
    look = f @ rot_y(-14 * float(np.sin(np.radians(p["yaw"]))))  # it glances at the viewer
    s.ellipsoid(c + look @ vec(0, 0, r * 0.66), (r * 0.56, r * 0.56, r * 0.40), "glow", "face", look,
                "iris")
    if p["eyes"] > 0.5:
        s.ellipsoid(c + look @ vec(0, 0, r * 0.94), (r * 0.17, r * 0.36, r * 0.17), "eye", "face", look,
                    "iris")
        s.ellipsoid(c + look @ vec(-r * 0.22, r * 0.24, r * 0.96), (r * 0.10, r * 0.10, r * 0.1),
                    "eye_white", "face", look, "iris")
        close = 0.35 * max(p["squash"], 0) + 0.10
    else:
        close = 1.0
    lid = rot_x(-58 + 92 * min(close, 1))
    s.ellipsoid(c + f @ lid @ vec(0, r * 0.22, r * 0.06), (r * 1.09, r * 0.90, r * 1.05), "skin", "head",
                f @ lid, "lid")
    for i in range(6):
        a = 2 * np.pi * i / 6 + 0.5
        root = c + vec(r * 0.62 * np.sin(a), -r * 0.72, r * 0.62 * np.cos(a) - 0.03)
        wave = np.sin(p["sway"] / 5 + i * 2.1 + 2 * _stride(p))
        end = root + vec(0.05 * wave, -0.17 + 0.03 * wave, -0.03 - 0.05 * abs(_stride(p)))
        s.tube(root, end, 0.034, 0.010, "hair", "tail", f"t{i}")
    for sign in (-1, 1):
        w = f @ rot_z(sign * p["wing"] * 0.8)
        root = c + f @ vec(sign * r * 0.85, r * 0.45, -0.09)
        for t in np.linspace(0, 1, 9):
            drop = 0.13 * (1 - 0.6 * t) * (0.75 + 0.25 * abs(np.cos(t * 2.5 * np.pi)))
            s.ellipsoid(root + w @ vec(sign * 0.25 * t, 0.09 * np.sin(np.pi * t) - drop * 0.6, 0),
                        (0.030, drop, 0.012), "wing", f"wing{sign}", w)
        s.tube(root, root + w @ vec(sign * 0.13, 0.10, 0), 0.024, 0.02, "skin", f"wing{sign}",
               f"bone{sign}")
        s.tube(root + w @ vec(sign * 0.13, 0.10, 0), root + w @ vec(sign * 0.28, 0.02, 0), 0.02, 0.01,
               "skin", f"wing{sign}", f"bone{sign}")
    return _end(s, p, c, c, tip=0, lift=(0.12 + p["bob"] * 2) * (1 - dead))


def _plant(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    dead = _dead(p)
    for i, turn in enumerate((40, 110, 180, 250, 320)):
        d = rot_y(turn) @ vec(0, 0, 1)
        droop = 0.02 * np.sin(p["sway"] / 6 + i)
        for t in np.linspace(0, 1, 8):
            w = 0.075 * np.sin(np.pi * (0.12 + 0.86 * t)) + 0.012
            s.ellipsoid(d * (0.05 + 0.27 * t) + vec(0, 0.05 + 0.10 * np.sin(np.pi * t) + droop * t, 0),
                        (w, 0.022, 0.045), "hair", "leaves", rot_y(turn), f"leaf{i}",
                        shade=(0.6, 1, 0.3))
    bite = max(p["draw"], 0)
    sway = 0.05 * np.sin(p["sway"] / 4) + 0.08 * _stride(p)
    top = vec(sway, (0.42 + p["bob"] * 2 - 0.10 * bite) * (1 - 0.72 * dead),
              0.05 + 0.20 * bite + p["lean"] / 200 + 0.16 * dead)
    mid = vec(-sway, top[1] * 0.55, -0.08 + 0.05 * bite)
    s.tube(vec(0, 0.02, 0), mid, 0.050, 0.044, "hair", "body", "stem")
    s.tube(mid, top, 0.044, 0.046, "hair", "body", "stem")
    f = rot_x(-24 + 30 * bite + p["head"] + 40 * dead)
    gape = 14 + 30 * bite if p["eyes"] > 0.5 else 5.0
    c = top + f @ vec(0, 0.10, 0.06)
    s.ellipsoid(c + f @ vec(0, 0, 0.03), (0.17, 0.09, 0.17), "eye", "head", f, "throat")
    for sign, layer in ((1, "upper"), (-1, "lower")):
        jaw = f @ rot_x(-sign * gape)
        s.ellipsoid(c + jaw @ vec(0, sign * 0.065, 0.045), (0.205, 0.125 if sign > 0 else 0.10, 0.215),
                    "skin", "head", jaw, layer)
        s.ellipsoid(c + jaw @ vec(0, sign * 0.012, 0.055), (0.195, 0.045, 0.21), "belly", "head", jaw,
                    layer + "lip")
        for turn in (-62, -32, 0, 32, 62):
            root = c + jaw @ (rot_y(turn) @ vec(0, 0, 0.20) + vec(0, sign * 0.005, 0.045))
            s.tube(root, root + jaw @ vec(0, -sign * 0.065, 0.006), 0.024, 0.006, "eye_white", "face",
                   f"tooth{sign}{turn}")
    for x, y, z, r in ((0.10, 0.15, 0.10, 0.038), (-0.09, 0.165, 0.02, 0.044),
                       (0.05, 0.18, -0.06, 0.034), (-0.13, 0.12, 0.14, 0.028), (0.0, 0.17, 0.13, 0.026)):
        s.ellipsoid(c + f @ rot_x(-gape) @ vec(x, y * 1.02, z), (r, r * 0.6, r), "eye_white", "head", f,
                    "upper")
    return _end(s, p, c, mid, tip=0)


def _rubble(s: Scene, power: float) -> None:
    """Rocks that jump out of the ground in front of a golem that strikes it."""
    if power < 0.3:
        return
    for i, turn in enumerate((-50, -25, 0, 25, 50)):
        way = rot_y(turn) @ vec(0, 0, 1)
        r = 0.062 - 0.012 * (i % 2)
        foot = way * (0.40 + 0.06 * (i % 2))
        s.box(foot + vec(0, r + power * (0.10 + 0.09 * (i % 2)), 0), (r, r * 0.9, r), "skin", "flash",
              rot_y(34 * i) @ rot_z(20 + 15 * i), f"rock{i}")
        s.box(foot + vec(0, 0.018, 0), (r * 1.3, 0.020, r * 1.1), "skin", "flash", rot_y(turn),
              f"crack{i}")


def _golem(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    lean = rot_x(p["lean"] * 0.7) @ rot_y(p["twist"] * 0.7)
    hips = vec(0, 0.27 + p["bob"], 0)
    for side, sign in (("r", -1), ("l", 1)):
        hip = hips + vec(sign * 0.13, 0, 0)
        leg = rot_x(-p[f"leg_{side}"] * 0.7)
        knee = hip + leg @ vec(0, -0.12, 0)
        shin = leg @ rot_x(p[f"knee_{side}"] * 0.5)
        s.box(knee, (0.075, 0.10, 0.08), "skin", f"leg_{side}", leg @ rot_y(8 * sign))
        s.box(knee + shin @ vec(0, -0.11, 0.02), (0.095, 0.07, 0.115), "skin", f"leg_{side}",
              shin @ rot_y(-6 * sign), f"foot_{side}")
    chest = hips + lean @ vec(0, 0.27, 0.01)
    s.ellipsoid(hips + lean @ vec(0, 0.05, 0), (0.17, 0.11, 0.13), "skin", "body", lean, "waist")
    s.box(chest, (0.215, 0.155, 0.145), "skin", "body", lean @ rot_x(6), "chest")
    s.box(chest + lean @ vec(-0.10, 0.12, -0.04), (0.13, 0.08, 0.13), "skin", "body",
          lean @ rot_z(12) @ rot_y(10), "slab")
    s.box(chest + lean @ vec(0.11, 0.115, -0.03), (0.12, 0.085, 0.125), "skin", "body",
          lean @ rot_z(-14) @ rot_y(-12), "slab2")
    s.ellipsoid(chest + lean @ vec(0, -0.02, 0.135), (0.062, 0.07, 0.04), "glow", "body", lean, "core")
    for x, y, tilt in ((-0.10, 0.05, 40), (0.11, -0.05, 35), (0.07, -0.11, -30)):
        s.box(chest + lean @ vec(x, y, 0.148), (0.045, 0.010, 0.012), "glow", "body",
              lean @ rot_z(tilt), "crack")
    for x, y, z, r in ((-0.15, 0.20, -0.02, 0.075), (-0.07, 0.205, -0.10, 0.06),
                       (0.17, 0.19, -0.06, 0.06)):
        s.ellipsoid(chest + lean @ vec(x, y, z), (r * 1.3, r * 0.55, r * 1.2), "hair", "body", lean,
                    "moss")
    turn = lean @ rot_x(p["head"]) @ rot_y(p["head_turn"])
    head = chest + lean @ vec(0, 0.25, 0.10)
    s.box(head, (0.112, 0.105, 0.100), "skin", "head", turn, "skull")
    s.box(head + turn @ vec(0, 0.085, 0.0), (0.126, 0.030, 0.108), "skin", "head", turn, "brow")
    for sign in (-1, 1):
        if p["eyes"] > 0.5:
            s.box(head + turn @ vec(sign * 0.052, -0.005, 0.101), (0.027, 0.034, 0.012), "glow", "face",
                  turn, "eye")
    joints = {}
    for side, sign in (("r", -1), ("l", 1)):
        out = 10 + p[f"arm_{side}_out"] * 0.7 * (1 - _dead(p))
        frame = lean @ rot_z(sign * out) @ rot_x(-p[f"arm_{side}"])
        sh = chest + lean @ vec(sign * 0.27, 0.08, 0)
        s.ellipsoid(sh, (0.095, 0.095, 0.10), "skin", f"arm_{side}", frame, f"ball_{side}")
        elbow = sh + frame @ vec(0, -0.18, 0)
        s.box(sh + frame @ vec(0, -0.09, 0), (0.062, 0.09, 0.066), "skin", f"arm_{side}", frame,
              f"upper_{side}")
        fore = frame @ rot_x(-min(p[f"elbow_{side}"], 95) * 0.6)
        fist = elbow + fore @ vec(0, -0.15, 0)
        s.box(elbow + fore @ vec(0, -0.05, 0), (0.085, 0.10, 0.09), "skin", f"arm_{side}",
              fore @ rot_y(14), f"fore_{side}")
        s.box(fist, (0.10, 0.075, 0.10), "skin", f"arm_{side}", fore @ rot_y(-8), f"fist_{side}")
        joints.update({f"shoulder_{side}": sh, f"elbow_{side}": elbow, f"wrist_{side}": fist})
    _rubble(s, min(p["charge"], 1.0) * (1 - _dead(p)))
    return _end(s, {**p, "draw": 0}, head, chest, tip=-86, joints=joints)


def _dragon(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk = b_bulk(spec)
    mid = vec(0, 0.33 + p["bob"], 0.02)
    for t in np.linspace(-1, 1, 7):
        r = (0.155 - 0.025 * abs(t) + 0.02 * t) * bulk
        at = mid + vec(0, 0.02 * t, 0.17 * t)
        s.ellipsoid(at, (r, r * 1.02, 0.11), "skin", "body", group="trunk", shade=(1, 1, 0.45))
        s.ellipsoid(at - vec(0, 0.035, 0), (r * 0.80, r * 0.88, 0.10), "belly", "body",
                    group=f"scale{t:.1f}", shade=(1, 1, 0.45))
    for index, (z, sign, phase) in enumerate(((0.15, -1, "r"), (0.15, 1, "l"), (-0.17, -1, "l"),
                                              (-0.17, 1, "r"))):
        top = mid + vec(sign * 0.12 * bulk, -0.06, z)
        s.ellipsoid(top, (0.07, 0.10, 0.09), "skin", f"leg_{index}")
        _, foot, shin = _limb(s, top, ONE, p[f"leg_{phase}"] * 0.8, -p[f"knee_{phase}"] * 0.6, 0, 0.25,
                              (0.058, 0.046, 0.042), ("skin", "skin"), f"leg_{index}")
        s.ellipsoid(foot + shin @ vec(0, 0, 0.022), (0.055, 0.035, 0.07), "skin", f"leg_{index}", shin,
                    f"paw{index}")
        for x in (-0.032, 0, 0.032):
            s.ellipsoid(foot + shin @ vec(x, -0.012, 0.09), (0.013, 0.014, 0.022), "bone",
                        f"leg_{index}", shin, f"claw{index}")
    strike = max(p["draw"], 0)
    chest = mid + vec(0, 0.06, 0.16)
    head = chest + vec(0, 0.36 - 0.10 * strike - p["lean"] / 400, 0.17 + 0.05 * strike)
    for t in np.linspace(0, 1, 9):
        at = chest + (head - chest) * vec(t, np.sin(np.pi / 2 * t), t * t)
        r = 0.095 - 0.03 * t
        s.ellipsoid(at, (r, r, r), "skin", "body", group="neck")
        s.ellipsoid(at + vec(0, -0.012, 0.018), (r * 0.78, r * 0.8, r * 0.9), "belly", "body",
                    group=f"n{t:.2f}")
        if 0.05 < t < 0.9 and round(t * 8) % 2 == 0:
            s.tube(at + vec(0, r * 0.5, -r * 0.7), at + vec(0, r * 0.9 + 0.03, -r - 0.045), 0.032, 0.006,
                   "hair", "spikes", f"s{t:.2f}")
    f = rot_x(8 + p["head"] - 10 * strike)
    s.ellipsoid(head, (0.095, 0.088, 0.105), "skin", "head", f, "skull")
    s.tube(head + f @ vec(0, -0.005, 0.07), head + f @ vec(0, -0.015, 0.175), 0.068, 0.054, "skin",
           "head", "snout")
    s.tube(head + f @ vec(0, -0.055, 0.06), head + f @ rot_x(28 * strike) @ vec(0, -0.06, 0.16), 0.054,
           0.038, "belly", "head", "jaw")
    for sign in (-1, 1):
        s.ellipsoid(head + f @ vec(sign * 0.028, 0.03, 0.215), (0.013, 0.013, 0.012), "eye", "face", f,
                    "snout")
        root = head + f @ vec(sign * 0.055, 0.065, -0.04)
        s.tube(root, root + f @ vec(sign * 0.045, 0.085, -0.075), 0.028, 0.02, "bone", "head",
               f"horn{sign}")
        s.tube(root + f @ vec(sign * 0.045, 0.085, -0.075), root + f @ vec(sign * 0.05, 0.16, -0.09),
               0.02, 0.006, "bone", "head", f"horn{sign}")
    _creature_eyes(s, head, f, (0.093, 0.086, 0.103), p, 0.020, 0.030, 40, 22)
    breath = p["charge"] > 0.3
    if (strike > 0.85 or breath) and not _dead(p):
        long = 0.18 + (0.16 * p["charge"] if breath else 0)  # its own attack reaches further
        for i, t in enumerate(np.linspace(0, 1, 10 if breath else 7)):
            at = head + f @ vec(0.02 * np.sin(i * 2.4), -0.05 - 0.10 * t, 0.23 + long * t)
            s.ellipsoid(at, (0.035 + 0.055 * t,) * 3, "flame", "flash", group="flash")
            s.ellipsoid(at + vec(0, 0.012, 0.025), (0.016 + 0.034 * t,) * 3, "flame_core", "flash",
                        group="core")
    wag = 0.10 * np.sin(p["sway"] / 7) + 0.05 * _stride(p)
    root = mid + vec(0, 0.02, -0.20)
    for t in np.linspace(0, 1, 14):
        at = root + vec(wag * np.sin(2.6 * t), -0.24 * t + 0.20 * t * t, -0.33 * t)
        r = 0.095 * (1 - t) + 0.018
        s.ellipsoid(at, (r, r, r), "skin", "tail", shade=(1, 1, 0.5))
        if round(t * 13) % 3 == 1:
            s.tube(at + vec(0, r * 0.7, 0), at + vec(0, r + 0.045, -0.03), 0.028, 0.006, "hair",
                   "spikes", f"t{t:.2f}")
    for z in (-0.16, -0.04, 0.08):
        s.tube(mid + vec(0, 0.13 * bulk, z), mid + vec(0, 0.215 * bulk, z - 0.03), 0.036, 0.006, "hair",
               "spikes", f"b{z}")
    for sign in (-1, 1):
        w = rot_z(sign * (18 + p["wing"] * 0.55)) @ rot_y(sign * 26)
        root = mid + vec(sign * 0.10, 0.12, 0.08)
        elbow = root + w @ vec(sign * 0.17, 0.10, -0.02)
        tip = elbow + w @ vec(sign * 0.23, -0.03, -0.06)
        layer = f"wing_{'l' if sign > 0 else 'r'}"
        for t in np.linspace(0.02, 1, 14):
            on = root + (elbow - root) * min(t * 2, 1) + (tip - elbow) * max(t * 2 - 1, 0)
            drop = 0.19 * (1 - 0.6 * t) * (0.72 + 0.28 * abs(np.cos(t * 3 * np.pi)))
            s.ellipsoid(on + w @ vec(0, -drop * 0.75, -drop * 0.35), (0.026, drop, 0.012), "wing", layer,
                        w @ rot_x(24), layer + "skin")
        s.tube(root, elbow, 0.034, 0.026, "skin", layer, layer)
        s.tube(elbow, tip, 0.026, 0.010, "skin", layer, layer)
        s.tube(elbow, elbow + w @ vec(0, 0.055, 0.01), 0.018, 0.005, "bone", layer, layer + "claw")
    return _end(s, {**p, "draw": 0}, head, mid, tip=-80)


Builder = Callable[[CharacterSpec, Pose], Posed]
CREATURES: dict[str, Builder] = {
    **{kind: _grazer(kind) for kind in SHAPES}, "chicken": _chicken, "spider": _spider,
    "crab": _crab, "snake": _snake, "eye": _eye, "plant": _plant, "golem": _golem, "dragon": _dragon,
}
