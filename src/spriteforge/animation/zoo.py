"""More animals: badger, beaver, bison, stegosaurus, swan, heron, fly, ray and others."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from spriteforge.animation.beasts import FEATURES, Shape, round_ears, thin_tail, walker
from spriteforge.animation.creatures import _dead, _end, _stride
from spriteforge.animation.flock import _legs, _wings
from spriteforge.animation.machines import _legs as _six
from spriteforge.animation.rig import Pose, Posed, _creature_eyes, b_bulk
from spriteforge.animation.sea import SEA
from spriteforge.animation.wild import WILD, _on
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Scene, Vec, rot_x, rot_y, rot_z, vec

Builder = Callable[[CharacterSpec, Pose], Posed]


def _bushy(
    s: Scene, p: Pose, root: Vec, rise: float, back: float, size: float, rings: bool = False
) -> None:
    """A thick tail that swings, in one colour or in rings."""
    wave = 0.05 * np.sin(p["sway"] / 7) + 0.04 * _stride(p)
    for i, t in enumerate(np.linspace(0, 1, 14).tolist()):
        r = size * (0.65 + 0.5 * float(np.sin(np.pi * min(1, 0.1 + 0.85 * t))))
        at = root + vec(wave * t * 1.5, rise * t**1.4, -back * float(np.sin(1.5 * t)))
        dark = rings and i // 2 % 2 == 1
        s.ellipsoid(at, (r, r, r * 0.9), "hair" if dark else "skin", "tail", group=f"tail{dark}")


def _under(s: Scene, mid: Vec, k: Shape, wide: float, deep: float) -> None:
    s.ellipsoid(
        mid + vec(0, -deep * 0.32, 0),
        (wide * 0.92, deep * 0.76, k.long * 1.04),
        "belly",
        "body",
        group="under",
    )


# --- on four legs -----------------------------------------------------------------------------------
def _badger(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.034, 0.80)
    for t in np.linspace(0, 1, 8).tolist():  # a white face with a black band over each eye
        z = -0.02 + 0.17 * t
        s.ellipsoid(
            head + f @ vec(0, 0.088 - 0.080 * t * t, z),
            (0.030, 0.026, 0.028),
            "belly",
            "head",
            f,
            "blaze",
        )
    for sign in (-1, 1):
        a = np.radians(sign * 62)
        s.ellipsoid(
            head + f @ vec(k.head[0] * 0.92 * np.sin(a), -0.020, 0.06),
            (0.040, 0.044, 0.058),
            "belly",
            "head",
            f,
            f"cheek{sign}",
        )
    s.ellipsoid(
        mid + vec(0, deep * 0.20, -k.long * 0.05),
        (wide * 1.02, deep * 0.92, k.long * 1.05),
        "wing",
        "body",
        group="coat",
    )
    _bushy(s, p, mid + vec(0, deep * 0.2, -k.long), -0.02, 0.12, 0.034)


def _beaver(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.028, 0.78)
    for sign in (-1, 1):  # orange teeth, big enough to fell a tree
        s.box(
            head + f @ vec(sign * 0.018, -0.090, 0.150),
            (0.016, 0.036, 0.012),
            "gold",
            "face",
            f,
            f"tooth{sign}",
        )
    _under(s, mid, k, wide, deep)
    slap = 0.10 * max(p["draw"], 0) + 0.02 * np.sin(p["sway"] / 6)
    for i, t in enumerate(np.linspace(0, 1, 9).tolist()):  # a flat tail with scales
        w = 0.040 + 0.062 * float(np.sin(np.pi * min(1, 0.12 + 0.72 * t)))
        at = mid + vec(
            0.05 * _stride(p) * t, -deep * 0.35 - 0.02 * t + slap * t, -k.long - 0.02 - 0.26 * t
        )
        s.ellipsoid(at, (w, 0.022, 0.028), "hair" if i % 2 else "boots", "tail", group=f"scale{i % 2}")


def _platypus(
    s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float
) -> None:
    gape = 0.020 * max(p["draw"], 0)
    for up, mat in ((gape, "gold"), (-gape - 0.022, "boots")):  # the bill of a duck
        s.ellipsoid(
            head + f @ vec(0, -0.036 + up, 0.150), (0.078, 0.018, 0.092), mat, "head", f, f"bill{mat}"
        )
    for sign in (-1, 1):
        s.ellipsoid(
            head + f @ vec(sign * 0.022, -0.016 + gape, 0.185),
            (0.010, 0.008, 0.010),
            "eye",
            "face",
            f,
            "billgold",
        )
    _under(s, mid, k, wide, deep)
    for t in np.linspace(0, 1, 8).tolist():
        w = 0.052 + 0.042 * float(np.sin(np.pi * min(1, 0.2 + 0.6 * t)))
        s.ellipsoid(
            mid + vec(0.06 * _stride(p) * t, -0.02 * t, -k.long - 0.02 - 0.22 * t),
            (w, 0.030, 0.034),
            "hair",
            "tail",
            group="tail",
        )
    for q in s.prims:
        if q.group.startswith("paw"):
            q.material = "gold"


def _ferret(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.028, 0.78)
    for sign in (-1, 1):  # a mask over the eyes
        a = np.radians(sign * 36)
        at = head + f @ vec(k.head[0] * 0.92 * np.sin(a), 0.026, k.head[2] * 0.92 * np.cos(a))
        s.ellipsoid(at, (0.034, 0.028, 0.026), "hair", "face", f, f"mask{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(
                at + f @ vec(0, 0.004, 0.022),
                (0.013, 0.017, 0.012),
                "eye_white",
                "face",
                f,
                f"mask{sign}",
            )
    _under(s, mid, k, wide, deep)
    _bushy(s, p, mid + vec(0, deep * 0.2, -k.long), -0.02, 0.21, 0.034)


def _tapir(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.040, 0.66)
    root = head + f @ vec(0, -0.030, 0.170)
    s.tube(
        root, root + f @ vec(0, -0.050, 0.055), 0.052, 0.034, "skin", "head", "trunk0"
    )  # a short trunk
    s.tube(
        root + f @ vec(0, -0.050, 0.055),
        root + f @ vec(0, -0.105 + 0.08 * max(p["draw"], 0), 0.060),
        0.034,
        0.026,
        "hair",
        "head",
        "trunk1",
    )
    s.ellipsoid(
        mid + vec(0, deep * 0.16, -k.long * 0.42),
        (wide * 1.04, deep * 0.96, k.long * 0.50),
        "belly",
        "body",
        group="saddle",
    )
    s.ellipsoid(mid + vec(0, deep * 0.2, -k.long * 1.08), (0.030, 0.034, 0.030), "skin", "tail")


def _lemur(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.044, 0.82)
    for sign in (-1, 1):  # round amber eyes in dark rings
        at = head + f @ vec(sign * 0.050, 0.012, 0.082)
        s.ellipsoid(at, (0.048, 0.052, 0.034), "hair", "face", f, f"ring{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(
                at + f @ vec(0, 0, 0.022), (0.028, 0.031, 0.022), "gold", "face", f, f"ring{sign}"
            )
            s.ellipsoid(
                at + f @ vec(0, 0, 0.038), (0.012, 0.017, 0.012), "eye", "face", f, f"ring{sign}"
            )
    _under(s, mid, k, wide, deep)
    wave = 0.07 * np.sin(p["sway"] / 7) + 0.05 * _stride(p)
    root = mid + vec(0, deep * 0.4, -k.long)
    for i, t in enumerate(np.linspace(0, 1, 18).tolist()):  # a tail in rings, held up like a flag
        a = 2.9 * t
        at = root + vec(wave * t * t, 0.34 * t, -0.11 * float(np.sin(a)))
        s.ellipsoid(
            at,
            (0.040, 0.036, 0.040),
            "hair" if i // 2 % 2 else "belly",
            "tail",
            group=f"tail{i // 2 % 2}",
        )


def _bison(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    s.ellipsoid(
        mid + vec(0, deep * 0.48, k.long * 0.42),
        (wide * 0.98, deep * 0.98, k.long * 0.62),
        "hair",
        "body",
        group="hump",
    )
    chest = mid + vec(0, 0.0, k.long * 0.86)
    s.ellipsoid(
        chest + vec(0, -deep * 0.25, 0.02),
        (wide * 0.80, deep * 0.92, 0.085),
        "hair",
        "body",
        group="hump",
    )
    s.ellipsoid(head + f @ vec(0, 0.075, 0.0), (0.118, 0.076, 0.105), "hair", "head", f, "mop")
    s.tube(
        head + f @ vec(0, -0.09, 0.05),
        head + f @ vec(0, -0.200, 0.045),
        0.062,
        0.016,
        "hair",
        "head",
        "beard",
    )
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.095, 0.062, -0.01)
        bend = low + f @ vec(sign * 0.085, 0.010, 0.01)
        s.tube(low, bend, 0.036, 0.029, "bone", "horns", f"horn{sign}")
        s.tube(
            bend,
            bend + f @ vec(sign * 0.022, 0.095, 0.012),
            0.029,
            0.007,
            "bone",
            "horns",
            f"horn{sign}",
        )
    thin_tail(s, p, mid + vec(0, deep * 0.4, -k.long * 1.05), -0.16, 0.08, 0.019, "hair")


def _antelope(
    s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float
) -> None:
    for sign in (-1, 1):
        ear = head + f @ vec(sign * 0.066, 0.050, -0.03)
        s.tube(
            ear, ear + f @ vec(sign * 0.085, 0.030, -0.01), 0.030, 0.010, "skin", "head", f"ear{sign}"
        )
        low = head + f @ vec(sign * 0.032, 0.075, -0.01)
        for i, t in enumerate(np.linspace(0, 1, 12).tolist()):  # long horns, bent like a lyre and ringed
            at = low + f @ vec(sign * (0.052 * np.sin(np.pi * t) + 0.012 * t), 0.250 * t, -0.075 * t)
            s.ellipsoid(
                at,
                (0.021 - 0.012 * t,) * 3,
                "hair" if i % 3 == 2 else "bone",
                "horns",
                group=f"horn{sign}{i % 3 == 2}",
            )
    s.ellipsoid(
        mid + vec(0, -deep * 0.40, 0),
        (wide * 0.90, deep * 0.70, k.long * 1.02),
        "belly",
        "body",
        group="under",
    )
    for sign in (-1, 1):  # the dark band on its side
        for t in np.linspace(-0.85, 0.85, 9).tolist():
            s.ellipsoid(
                _on(mid, wide, deep, k.long, sign * 100, float(t)),
                (0.022, 0.024, 0.034),
                "hair",
                "body",
                group="band",
            )
    s.ellipsoid(mid + vec(0, deep * 0.4, -k.long * 1.06), (0.030, 0.050, 0.026), "belly", "tail")


def _lynx(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    for sign in (-1, 1):
        low = head + f @ vec(sign * 0.082, 0.085, -0.02)
        tip = low + f @ vec(sign * 0.022, 0.095, 0)
        s.tube(low, tip, 0.044, 0.014, "skin", "head", f"ear{sign}")
        s.tube(
            tip, tip + f @ vec(sign * 0.010, 0.065, -0.01), 0.015, 0.005, "hair", "head", f"tuft{sign}"
        )
        s.tube(
            head + f @ vec(sign * 0.105, -0.030, 0.02),
            head + f @ vec(sign * 0.150, -0.130, 0.02),
            0.052,
            0.012,
            "belly",
            "head",
            f"ruff{sign}",
        )
    for i, along in enumerate((-0.8, -0.4, 0.0, 0.4)):
        for around in (-75, -30, 30, 75) if i % 2 else (-100, -52, 0, 52, 100):
            s.ellipsoid(
                _on(mid, wide, deep, k.long, around, along), (0.017,) * 3, "hair", "body", group="spots"
            )
    root = mid + vec(0, deep * 0.45, -k.long * 1.05)
    s.tube(root, root + vec(0, 0.035, -0.055), 0.038, 0.030, "skin", "tail", "tail")
    s.ellipsoid(root + vec(0, 0.040, -0.075), (0.032,) * 3, "hair", "tail", group="tip")


def _panther(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    round_ears(s, head, f, k, 0.046)
    s.ellipsoid(
        mid + vec(0, -deep * 0.40, 0),
        (wide * 0.82, deep * 0.66, k.long * 1.02),
        "belly",
        "body",
        group="under",
    )
    thin_tail(s, p, mid + vec(0, deep * 0.45, -k.long * 1.05), 0.12, 0.25, 0.028, "hair")


def _axolotl(s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float) -> None:
    wave = 0.03 * np.sin(p["sway"] / 5)
    for sign in (-1, 1):  # three feathery gills on each side
        for i, up in enumerate((0.085, 0.030, -0.025)):
            low = head + f @ vec(sign * 0.115, 0.025 + 0.4 * up, -0.03)
            tip = low + f @ vec(sign * 0.105, up + wave * (i + 1) * 0.5, -0.045)
            s.tube(low, tip, 0.026, 0.017, "hair", "head", f"gill{sign}{i}")
            for t in (0.45, 0.75, 1.0):
                s.ellipsoid(
                    low + (tip - low) * t + f @ vec(0, 0.020, 0),
                    (0.017,) * 3,
                    "hair",
                    "head",
                    group=f"gill{sign}{i}",
                )
        s.ellipsoid(
            head + f @ vec(sign * 0.072, -0.034, 0.090),
            (0.024, 0.016, 0.014),
            "hair",
            "face",
            f,
            f"blush{sign}",
        )
    s.tube(
        head + f @ vec(-0.034, -0.046, 0.112),
        head + f @ vec(0.034, -0.046, 0.112),
        0.008,
        0.008,
        "eye",
        "face",
        "smile",
    )
    _under(s, mid, k, wide, deep)
    for t in np.linspace(0, 1, 10).tolist():  # a tail like a blade, with a fin above
        at = mid + vec(0.10 * _stride(p) * t + 1.6 * wave * t, 0.0, -k.long * 0.95 - 0.27 * t)
        r = 0.062 * (1 - t) + 0.014
        s.ellipsoid(at, (r, r, r), "skin", "tail", group="tail")
        s.ellipsoid(
            at + vec(0, r + 0.012, 0), (0.012, 0.040 * (1 - 0.6 * t), 0.030), "hair", "tail", group="fin"
        )


# --- dinosaurs --------------------------------------------------------------------------------------
def _heavy_tail(s: Scene, p: Pose, mid: Vec, k: Shape, long: float, size: float) -> list[Vec]:
    wag = 0.12 * np.sin(p["sway"] / 7) + 0.06 * _stride(p) + 0.16 * max(p["draw"], 0)
    path = []
    for t in np.linspace(0, 1, 12).tolist():
        r = size * (1 - t) + 0.020
        at = mid + vec(wag * t * t, -0.06 * t, -k.long * 0.92 - long * t)
        s.ellipsoid(at, (r, r, r), "skin", "tail", group="tail")
        path.append(at)
    return path


def _stegosaurus(
    s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float
) -> None:
    path = _heavy_tail(s, p, mid, k, 0.30, 0.105)
    for i, t in enumerate(np.linspace(-0.95, 1.05, 7).tolist()):  # plates in two rows down its back
        size = 0.125 - 0.050 * abs(float(t))
        low = mid + vec(0.030 * (1 if i % 2 else -1), deep * (1.02 - 0.25 * float(t) ** 2), k.long * t)
        for up, w in ((0.0, 0.30), (0.40, 0.46), (0.75, 0.34), (1.0, 0.16)):
            s.ellipsoid(
                low + vec(0, size * 1.25 * up, 0),
                (0.020, size * 0.42, size * w * 1.2),
                "hair" if up < 0.7 else "gold",
                "plates",
                group=f"plate{i}",
            )
    for i in (2, 5):
        at = path[i]
        s.tube(
            at + vec(0, 0.06, 0),
            at + vec(0, 0.145 - 0.012 * i, -0.01),
            0.040,
            0.010,
            "hair",
            "plates",
            f"small{i}",
        )
    for sign in (-1, 1):  # and four spikes on its tail
        for i in (8, 10):
            s.tube(
                path[i],
                path[i] + vec(sign * 0.110, 0.055, -0.045),
                0.022,
                0.005,
                "bone",
                "tail",
                f"spike{sign}{i}",
            )
    _under(s, mid, k, wide, deep)


def _ankylosaurus(
    s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float
) -> None:
    path = _heavy_tail(s, p, mid, k, 0.30, 0.090)
    s.ellipsoid(
        mid + vec(0, deep * 0.22, 0),
        (wide * 1.12, deep * 0.90, k.long * 1.10),
        "hair",
        "body",
        group="shield",
    )
    for i, along in enumerate((-0.85, -0.45, -0.05, 0.35, 0.75)):  # knobs in rows, spikes at the edge
        for around in (-48, 0, 48) if i % 2 else (-26, 26):
            at = _on(
                mid + vec(0, deep * 0.22, 0), wide * 1.12, deep * 0.92, k.long * 1.05, around, along
            )
            s.ellipsoid(at, (0.036, 0.030, 0.036), "gold", "body", group=f"knob{i}{around}")
        for sign in (-1, 1):
            at = mid + vec(sign * wide * 1.05, deep * 0.10, k.long * along)
            s.tube(
                at, at + vec(sign * 0.085, 0.010, -0.015), 0.032, 0.006, "bone", "body", f"edge{sign}{i}"
            )
    for sign in (-1, 1):
        s.ellipsoid(
            path[-1] + vec(sign * 0.042, 0, -0.03),
            (0.058, 0.044, 0.058),
            "bone",
            "tail",
            group=f"club{sign}",
        )
        low = head + f @ vec(sign * 0.090, 0.050, -0.03)
        s.tube(
            low, low + f @ vec(sign * 0.060, 0.045, -0.045), 0.032, 0.007, "bone", "head", f"horn{sign}"
        )


def _brachiosaurus(
    s: Scene, p: Pose, mid: Vec, head: Vec, f: Vec, k: Shape, wide: float, deep: float
) -> None:
    _heavy_tail(s, p, mid, k, 0.34, 0.110)
    _under(s, mid, k, wide, deep)
    s.ellipsoid(head + f @ vec(0, 0.056, 0.01), (0.044, 0.036, 0.052), "hair", "head", f, "crest")
    for i, along in enumerate((-0.7, -0.2, 0.3)):
        for around in (-55, 0, 55) if i % 2 else (-28, 28):
            s.ellipsoid(
                _on(mid, wide, deep, k.long, around, along),
                (0.042, 0.036, 0.046),
                "hair",
                "body",
                group="spots",
            )


def _spinosaurus(spec: CharacterSpec, p: Pose) -> Posed:
    """The body of a tyrannosaurus with a sail on its back and the jaws of a crocodile."""
    posed = WILD["trex"](spec, p)
    s = posed.scene
    ridge = [q for q in s.prims if q.group == "ridge" and q.layer == "body"]
    if not ridge:
        return posed
    first, last = ridge[0].center, ridge[-1].center
    along = last - first
    up = posed.anchors["head"] - posed.anchors["chest"]
    normal = up - along * float(up @ along) / float(along @ along)
    normal = normal / float(np.linalg.norm(normal))
    for i, t in enumerate(np.linspace(-0.15, 1.0, 9).tolist()):
        tall = 0.215 * float(np.sin(np.pi * (0.14 + 0.72 * max(t, 0)))) + 0.02
        low = first + along * t
        s.tube(
            low, low + normal * tall, 0.032, 0.022, "hair" if i % 2 else "gold", "sail", f"ray{i % 2}"
        )
    return posed


def _pterodactyl(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.42 * (1 - 0.75 * down) + p["bob"], 0)
    f = rot_x(28 + 0.5 * p["lean"] + 14 * strike)
    s.ellipsoid(c, (0.086 * bulk, 0.140, 0.090), "skin", "body", f, "trunk")
    s.ellipsoid(c + f @ vec(0, -0.010, 0.032), (0.066 * bulk, 0.120, 0.068), "belly", "body", f, "bib")
    head = c + f @ vec(0, 0.185, 0.050) + vec(0, 0, 0.06 * strike)
    nod = rot_x(p["head"] * 0.6 + 6)
    s.tube(c + f @ vec(0, 0.09, 0), head, 0.052, 0.046, "skin", "body", "neck")
    s.ellipsoid(head, (0.066, 0.064, 0.080), "skin", "head", nod, "skull")
    s.tube(
        head + nod @ vec(0, 0.030, -0.03),
        head + nod @ vec(0, 0.125, -0.215),
        0.044,
        0.010,
        "hair",
        "head",
        "crest",
    )
    for up, turn, mat in ((0.0, 0, "gold"), (-0.022, 6 + 22 * strike, "belly")):  # a beak like a spear
        root = head + nod @ vec(0, -0.008 + up, 0.055)
        s.tube(
            root,
            root + nod @ rot_x(turn) @ vec(0, -0.030, 0.205),
            0.034,
            0.006,
            mat,
            "face",
            f"beak{mat}",
        )
    _creature_eyes(s, head, nod, (0.068, 0.066, 0.082), p, 0.018, 0.024, 46, 20)
    beat = p["wing"] if abs(p["wing"]) > 1 else 40 * np.sin(np.pi * _stride(p))
    for sign in (-1, 1):  # skin from one long finger to its hips
        a = np.radians((14 + 0.75 * beat) * (1 - down))
        out = vec(sign * np.cos(a), np.sin(a), 0)
        root = c + f @ vec(sign * 0.060, 0.080, -0.02)
        wrist = root + out * 0.19 + vec(0, 0.035, 0.050)
        tip = root + out * 0.42 + vec(0, 0.0, -0.095)
        layer = f"wing{sign}"
        s.tube(root, wrist, 0.030, 0.022, "skin", layer, "arm")
        s.tube(wrist, tip, 0.020, 0.007, "skin", layer, "finger")
        hip = c + f @ vec(sign * 0.045, -0.110, -0.045)
        for t in np.linspace(0.04, 0.96, 13).tolist():
            edge = root + (wrist - root) * min(2 * t, 1) + (tip - wrist) * max(2 * t - 1, 0)
            low = hip + (tip - hip) * t**1.2 + vec(0, 0, -0.030 * float(np.sin(np.pi * t)))
            s.tube(edge, low, 0.019, 0.013, "wing", layer, "skin", steps=6)
        claw = hip + vec(sign * 0.012, -0.070, -0.045 + 0.13 * strike)
        s.tube(hip, claw, 0.026, 0.014, "skin", f"leg{sign}")
        s.ellipsoid(claw, (0.022, 0.014, 0.030), "gold", f"leg{sign}", group=f"claw{sign}")
    return _end(s, p, head, c, tip=180)


# --- birds ------------------------------------------------------------------------------------------
def _swan(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, step = b_bulk(spec), max(p["draw"], 0), _stride(p)
    f = rot_z(5 * step) @ rot_x(p["lean"] * 0.6)
    c = vec(0, 0.215 + p["bob"], -0.03)
    s.ellipsoid(c, (0.160 * bulk, 0.128, 0.225), "skin", "body", f, "trunk")
    s.tube(
        c + f @ vec(0, 0.03, -0.17), c + f @ vec(0, 0.125, -0.300), 0.080, 0.016, "skin", "tail", "tail"
    )
    for sign in (-1, 1):  # wings raised a little over the back
        w = f @ rot_z(sign * (10 + 50 * strike + 0.4 * abs(p["wing"]))) @ rot_x(-12)
        for i in range(3):
            s.ellipsoid(
                c + f @ vec(sign * (0.118 - 0.012 * i) * bulk, 0.060 + 0.024 * i, -0.02 - 0.05 * i),
                (0.030, 0.080, 0.150 - 0.012 * i),
                "wing" if i % 2 else "skin",
                f"wing{sign}",
                w,
                f"wing{sign}{i}",
            )
    base = c + f @ vec(0, 0.050, 0.165)
    for t in np.linspace(0, 1, 18).tolist():  # the neck is an S
        at = base + vec(
            0, 0.360 * t, 0.082 * np.sin(2 * np.pi * t) * (1 - strike) + (0.02 + 0.17 * strike) * t
        )
        s.ellipsoid(at, (0.042 - 0.008 * t,) * 3, "skin", "body", group="neck")
    head = base + vec(0, 0.372, 0.050 + 0.17 * strike)
    nod = rot_x(p["head"] * 0.6 + 8)
    s.ellipsoid(head, (0.060, 0.056, 0.072), "skin", "head", nod, "skull")
    s.tube(
        head + nod @ vec(0, -0.008, 0.055),
        head + nod @ vec(0, -0.030, 0.140),
        0.036,
        0.018,
        "gold",
        "face",
        "beak",
    )
    s.ellipsoid(head + nod @ vec(0, 0.022, 0.066), (0.028, 0.024, 0.024), "eye", "face", nod, "knob")
    _creature_eyes(s, head, nod, (0.062, 0.058, 0.074), p, 0.016, 0.022, 52, 12)
    _legs(s, p, c, 0.070, 0.095, 0.095, True)
    return _end(s, p, head, c, tip=-88)


def _wader(spec: CharacterSpec, p: Pose) -> Posed:
    """A heron or a stork: long legs, a neck in an S and a beak like a dagger."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.40 + p["bob"], -0.03)
    f = rot_x(-14 + 0.6 * p["lean"])
    s.ellipsoid(c, (0.105 * bulk, 0.108, 0.170), "skin", "body", f, "trunk")
    for sign in (-1, 1):
        flap = rot_z(sign * (8 + 0.6 * abs(p["wing"]) * strike)) @ f
        s.ellipsoid(
            c + f @ vec(sign * 0.088 * bulk, 0.018, -0.03),
            (0.030, 0.080, 0.145),
            "skin",
            f"wing{sign}",
            flap,
            f"wing{sign}",
        )
        s.ellipsoid(
            c + f @ vec(sign * 0.092 * bulk, -0.004, -0.150),
            (0.030, 0.050, 0.095),
            "wing",
            f"wing{sign}",
            flap,
            f"tip{sign}",
        )
    base = c + f @ vec(0, 0.040, 0.135)
    for t in np.linspace(0, 1, 15).tolist():
        at = base + vec(
            0, 0.245 * t, 0.060 * np.sin(2 * np.pi * t) * (1 - strike) + (0.03 + 0.15 * strike) * t
        )
        s.ellipsoid(at, (0.036 - 0.004 * t,) * 3, "belly", "body", group="neck")
    head = base + vec(0, 0.255, 0.045 + 0.15 * strike)
    nod = rot_x(p["head"] * 0.5 + 6 + 20 * strike)
    s.ellipsoid(head, (0.050, 0.050, 0.064), "belly", "head", nod, "skull")
    s.tube(
        head + nod @ vec(0, 0.034, 0.010),
        head + nod @ vec(0, 0.030, -0.150),
        0.024,
        0.007,
        "hair",
        "head",
        "plume",
    )
    s.tube(
        head + nod @ vec(0, -0.004, 0.045),
        head + nod @ vec(0, -0.022, 0.225),
        0.026,
        0.006,
        "gold",
        "face",
        "beak",
    )
    _creature_eyes(s, head, nod, (0.052, 0.052, 0.066), p, 0.014, 0.020, 50, 14)
    for side, sign in (("r", -1), ("l", 1)):
        swing = np.radians(p[f"leg_{side}"]) * (1 - down)
        hip = c + vec(sign * 0.045, -0.080, 0)
        fold = max(p[f"knee_{side}"], 0) / 60
        knee = hip + vec(0, -0.145 * np.cos(swing), 0.145 * np.sin(swing))
        foot = vec(knee[0], 0.018 + 0.09 * fold, knee[2] + 0.10 * np.sin(swing) - 0.07 * fold)
        s.tube(hip, knee, 0.020, 0.016, "gold", f"leg{sign}", f"leg{sign}")
        s.tube(knee, foot, 0.016, 0.014, "gold", f"leg{sign}", f"leg{sign}")
        s.ellipsoid(
            foot + vec(0, -0.004, 0.028),
            (0.032, 0.012, 0.042),
            "gold",
            f"leg{sign}",
            group=f"foot{sign}",
        )
    return _end(s, p, head, c, tip=-88)


def _songbird(spec: CharacterSpec, p: Pose) -> Posed:
    """A small round bird that hops."""
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    hop = 0.09 * abs(_stride(p)) * (1 - down)
    c = vec(0, 0.225 + p["bob"] + hop, 0)
    f = rot_x(-16 + 0.7 * p["lean"] + 26 * strike)
    s.ellipsoid(c, (0.155 * bulk, 0.145, 0.185), "skin", "body", f, "trunk")
    s.ellipsoid(c + f @ vec(0, -0.028, 0.055), (0.135 * bulk, 0.125, 0.140), "belly", "body", f, "bib")
    s.tube(
        c + f @ vec(0, 0.02, -0.14),
        c + f @ vec(0, 0.055, -0.310),
        0.050,
        0.036,
        "wing",
        "tail",
        "tail",
        flat=0.5,
        rot=f,
    )
    head = c + f @ vec(0, 0.150, 0.105)
    nod = rot_x(p["head"] * 0.6 + 14 * strike)
    s.ellipsoid(head, (0.122, 0.112, 0.118), "hair", "head", nod, "skull")
    for sign in (-1, 1):  # pale cheeks
        s.ellipsoid(
            head + nod @ vec(sign * 0.070, -0.036, 0.062),
            (0.050, 0.044, 0.050),
            "belly",
            "head",
            nod,
            f"cheek{sign}",
        )
    s.tube(
        head + nod @ vec(0, -0.010, 0.105),
        head + nod @ vec(0, -0.022, 0.180),
        0.032,
        0.007,
        "gold",
        "face",
        "beak",
    )
    _creature_eyes(s, head, nod, (0.124, 0.114, 0.120), p, 0.022, 0.032, 44, 10)
    _wings(s, {**p, "draw": max(strike, hop * 9)}, c, f, 0.140 * bulk, (0.034, 0.078, 0.140))
    _legs(s, p, c, 0.055, 0.110, 0.100, False)
    return _end(s, p, head, c, tip=-88)


def _hummingbird(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.40 * (1 - 0.7 * down) + p["bob"], 0)
    f = rot_x(-34 + 0.5 * p["lean"] + 30 * strike)
    s.ellipsoid(c, (0.090 * bulk, 0.092, 0.145), "skin", "body", f, "trunk")
    s.ellipsoid(c + f @ vec(0, -0.030, 0.030), (0.074 * bulk, 0.076, 0.110), "belly", "body", f, "bib")
    for sign in (-1, 0, 1):
        s.tube(
            c + f @ vec(0, 0, -0.11),
            c + f @ vec(sign * 0.055, -0.01, -0.285),
            0.030,
            0.018,
            "hair",
            "tail",
            f"plume{sign}",
        )
    head = c + f @ vec(0, 0.060, 0.145)
    nod = rot_x(p["head"] * 0.5)
    s.ellipsoid(head, (0.082, 0.078, 0.084), "skin", "head", nod, "skull")
    s.ellipsoid(head + nod @ vec(0, -0.052, 0.036), (0.060, 0.044, 0.054), "gape", "head", nod, "throat")
    s.tube(
        head + nod @ vec(0, -0.004, 0.070),
        head + nod @ vec(0, -0.018, 0.300),
        0.017,
        0.007,
        "eye",
        "face",
        "beak",
    )
    _creature_eyes(s, head, nod, (0.084, 0.080, 0.086), p, 0.018, 0.026, 48, 14)
    beat = 58 * np.sin(p["sway"] / 1.6 + 3 * _stride(p)) * (1 - down)
    for sign in (-1, 1):  # wings too fast to see: a blade and its blur
        for i, more in enumerate((0, 26)):
            w = rot_z(sign * (18 + beat + more)) @ rot_y(sign * 14)
            s.ellipsoid(
                c + f @ vec(sign * 0.055, 0.060, 0.02) + w @ vec(sign * 0.140, 0, -0.01),
                (0.140, 0.012, 0.048),
                "wing" if i == 0 else "belly",
                f"wing{sign}",
                w,
                f"wing{sign}{i}",
            )
    return _end(s, p, head, c, tip=180)


def _pelican(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, step = b_bulk(spec), max(p["draw"], 0), _stride(p)
    f = rot_z(6 * step) @ rot_x(-6 + p["lean"] * 0.7)
    c = vec(0, 0.240 + p["bob"], -0.04)
    s.ellipsoid(c, (0.158 * bulk, 0.145, 0.205), "skin", "body", f, "trunk")
    s.tube(
        c + f @ vec(0, 0.02, -0.16), c + f @ vec(0, 0.04, -0.270), 0.076, 0.030, "wing", "tail", "tail"
    )
    base, head = c + f @ vec(0, 0.07, 0.130), c + f @ vec(0, 0.330, 0.135 + 0.07 * strike)
    s.tube(base, head, 0.074, 0.056, "skin", "body", "neck")
    nod = rot_x(p["head"] * 0.6 + 16 - 10 * strike)
    s.ellipsoid(head, (0.082, 0.078, 0.086), "skin", "head", nod, "skull")
    s.tube(
        head + nod @ vec(0, 0.0, 0.065),
        head + nod @ vec(0, -0.020, 0.300),
        0.038,
        0.016,
        "gold",
        "face",
        "bill",
    )
    for t in np.linspace(0, 1, 8).tolist():  # the pouch under the bill, which fills as it strikes
        r = 0.034 + (0.034 + 0.030 * strike) * float(np.sin(np.pi * (0.15 + 0.75 * (1 - t))))
        s.ellipsoid(
            head + nod @ vec(0, -0.030 - r * 0.8 - 0.01 * t, 0.075 + 0.180 * t),
            (r * 0.80, r, 0.034),
            "belly",
            "face",
            nod,
            "pouch",
        )
    _creature_eyes(s, head, nod, (0.084, 0.080, 0.088), p, 0.018, 0.026, 48, 18)
    _wings(s, p, c, f, 0.145 * bulk, (0.034, 0.090, 0.165))
    _legs(s, p, c, 0.070, 0.115, 0.105, True)
    return _end(s, p, head, c, tip=-88)


def _dodo(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, step = b_bulk(spec), max(p["draw"], 0), _stride(p)
    f = rot_z(7 * step) @ rot_x(-8 + p["lean"] * 0.7 + 20 * strike)
    c = vec(0, 0.285 + p["bob"], -0.02)
    s.ellipsoid(c, (0.185 * bulk, 0.175, 0.205), "skin", "body", f, "trunk")
    s.ellipsoid(c + f @ vec(0, -0.040, 0.050), (0.158 * bulk, 0.145, 0.165), "belly", "body", f, "bib")
    for i, x in enumerate((-0.045, 0.0, 0.045)):  # a curl of plumes
        low = c + f @ vec(x * 0.6, 0.095, -0.175)
        s.tube(low, low + f @ vec(x, 0.080, -0.055), 0.036, 0.030, "wing", "tail", f"plume{i}")
    head = c + f @ vec(0, 0.255, 0.130)
    nod = rot_x(p["head"] * 0.6 + 12 * strike)
    s.tube(c + f @ vec(0, 0.09, 0.09), head, 0.095, 0.078, "skin", "body", "neck")
    s.ellipsoid(head, (0.100, 0.096, 0.100), "hair", "head", nod, "skull")
    bend = head + nod @ vec(0, -0.022, 0.170)
    s.tube(
        head + nod @ vec(0, -0.012, 0.070), bend, 0.056, 0.050, "gold", "face", "beak"
    )  # a hooked bill
    s.tube(bend, bend + nod @ vec(0, -0.068, 0.036), 0.050, 0.012, "boots", "face", "hook")
    _creature_eyes(s, head, nod, (0.102, 0.098, 0.102), p, 0.020, 0.029, 44, 18)
    _wings(s, p, c, f, 0.170 * bulk, (0.030, 0.066, 0.085))
    _legs(s, p, c, 0.078, 0.140, 0.140, False)
    return _end(s, p, head, c, tip=-88)


# --- insects ----------------------------------------------------------------------------------------
def _fly(kind: str) -> Builder:
    """A fly with huge eyes, a mosquito with a needle, or a firefly with a lamp behind."""
    thin, lamp = kind == "mosquito", kind == "firefly"

    def build(spec: CharacterSpec, p: Pose) -> Posed:
        s = Scene()
        bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
        c = vec(0, 0.33 * (1 - 0.7 * down) + p["bob"], 0.02)
        size = 0.082 if thin else 0.108
        s.ellipsoid(
            c, (size * bulk, size, size * 1.05), "hair" if lamp else "skin", "body", group="chest"
        )
        glow = 0.75 + 0.25 * float(np.sin(p["sway"] / 3))
        tilt = rot_x(10 - 30 * strike)
        for i, t in enumerate(np.linspace(0, 1, 8).tolist()):
            r = (0.050 if thin else 0.112) * float(np.sin(np.pi * (0.26 + 0.62 * t))) ** 0.7 * bulk
            lit = lamp and t > 0.45
            s.ellipsoid(
                c + tilt @ vec(0, -0.02 * t, -0.075 - (0.27 if thin else 0.19) * t),
                (r, r * 0.92, 0.030),
                "glow" if lit else "belly" if i % 3 == 2 else "hair",
                "tail",
                tilt,
                "lamp" if lit else f"ring{i % 3 == 2}",
            )
        if lamp and not down:
            for i in range(5):
                a = 2 * np.pi * i / 5 + p["sway"] / 9
                far = 0.17 + 0.04 * glow
                s.ellipsoid(
                    c + vec(far * np.cos(a), -0.02 + 0.6 * far * np.sin(a), -0.24),
                    (0.013 * glow,) * 3,
                    "glow",
                    "spark",
                    group=f"spark{i}",
                )
        head = c + vec(0, 0.030, 0.145 if not thin else 0.120)
        nod = rot_x(p["head"] * 0.5 + 10 * strike)
        r = 0.070 if thin else 0.092
        s.ellipsoid(head, (r, r * 0.92, r * 0.90), "gape" if lamp else "skin", "head", nod, "skull")
        for sign in (-1, 1):
            eye = head + nod @ vec(sign * r * 0.92, r * 0.25, r * 0.36)
            big = r * (0.58 if not lamp else 0.42)
            if p["eyes"] > 0.5:
                s.ellipsoid(eye, (big, big * 1.15, big), "eye", "face", nod, f"eye{sign}")
                s.ellipsoid(
                    eye + nod @ vec(-sign * 0.1 * big, big * 0.45, big * 0.80),
                    (big * 0.30,) * 3,
                    "eye_white",
                    "face",
                    nod,
                    f"eye{sign}",
                )
            low = head + nod @ vec(sign * 0.028, r * 0.80, 0.02)
            s.tube(
                low,
                low + nod @ vec(sign * 0.055, 0.085, 0.055),
                0.012,
                0.009,
                "hair",
                "head",
                f"feeler{sign}",
            )
            _limbs(s, p, c, sign, 0.30 if thin else 0.24)
            beat = np.degrees(0.45) + 34 * float(np.sin(p["sway"] / 1.6)) * (1 - down) - 8 * down
            w = rot_z(sign * beat) @ rot_y(sign * 38)
            long = 0.150 if thin else 0.165
            s.ellipsoid(
                c + vec(sign * 0.03, size * 0.85, -0.02) + w @ vec(sign * long * 0.95, 0, -0.03),
                (long, 0.011, long * (0.30 if thin else 0.44)),
                "wing",
                f"wing{sign}",
                w,
                f"wing{sign}",
            )
            if lamp:  # the wing case, held open
                case = rot_z(sign * (beat + 26)) @ rot_y(sign * 60)
                s.ellipsoid(
                    c + vec(sign * 0.05, size * 0.95, -0.03) + case @ vec(sign * 0.075, 0, -0.03),
                    (0.090, 0.018, 0.050),
                    "skin",
                    f"case{sign}",
                    case,
                    f"case{sign}",
                )
        if not lamp:
            root = head + nod @ vec(0, -r * 0.55, r * 0.70)
            end = nod @ (vec(0, -0.080, 0.180 + 0.08 * strike) if thin else vec(0, -0.075, 0.035))
            s.tube(
                root,
                root + end,
                0.015 if thin else 0.026,
                0.005 if thin else 0.034,
                "gape" if thin else "hair",
                "face",
                "trunk",
            )
        return _end(s, p, head, c, tip=180)

    return build


def _limbs(s: Scene, p: Pose, c: Vec, sign: int, drop: float) -> None:
    """Three thin legs that hang from a flier."""
    for i, turn in enumerate((40, 90, 140)):
        a = np.radians(turn)
        way = vec(sign * np.sin(a), 0, np.cos(a))
        knee = c + way * 0.120 + vec(0, -0.030, 0)
        s.tube(c + way * 0.05 - vec(0, 0.04, 0), knee, 0.014, 0.013, "hair", f"leg{sign}{i}")
        s.tube(
            knee,
            knee + way * 0.045 + vec(0, -drop * 0.55, 0.02 * _stride(p)),
            0.012,
            0.007,
            "hair",
            f"leg{sign}{i}",
        )


def _cockroach(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike = b_bulk(spec), max(p["draw"], 0)
    c = vec(0, 0.115 + p["bob"], -0.04)
    _six(s, p, c + vec(0, -0.02, 0.03), (42, 96, 148), 0.34, 0.05, ("hair", "hair"), 0.022)
    s.ellipsoid(c + vec(0, -0.02, 0), (0.135 * bulk, 0.060, 0.255), "belly", "body", group="belly")
    for sign in (-1, 1):  # long shiny wing cases, one line down the middle
        w = rot_y(sign * (3 + 16 * strike))
        s.ellipsoid(
            c + vec(sign * 0.058 * bulk, 0.030, -0.035),
            (0.082 * bulk, 0.052, 0.250),
            "skin",
            f"shell{sign}",
            w,
            f"shell{sign}",
        )
        s.ellipsoid(
            c + vec(sign * 0.074 * bulk, 0.072, 0.02),
            (0.018, 0.012, 0.110),
            "gold",
            f"shell{sign}",
            w,
            f"shine{sign}",
        )
        tail = c + vec(sign * 0.040, 0, -0.27)
        s.tube(
            tail, tail + vec(sign * 0.040, 0.010, -0.070), 0.015, 0.005, "hair", "tail", f"tail{sign}"
        )
    chest = c + vec(0, 0.022, 0.205)
    s.ellipsoid(chest, (0.120 * bulk, 0.054, 0.080), "gold", "head", group="chest")
    s.ellipsoid(chest + vec(0, 0.026, -0.005), (0.074, 0.036, 0.052), "hair", "head", group="mark")
    head = chest + vec(0, -0.020, 0.085)
    s.ellipsoid(head, (0.062, 0.046, 0.046), "hair", "head", group="skull")
    for sign in (-1, 1):
        if p["eyes"] > 0.5:
            s.ellipsoid(
                head + vec(sign * 0.046, 0.016, 0.018),
                (0.022, 0.024, 0.022),
                "eye_white",
                "face",
                group=f"eye{sign}",
            )
        wave = 0.04 * np.sin(p["sway"] / 4 + 2 * sign)
        for t in np.linspace(0, 1, 14).tolist():  # feelers as long as its body
            s.ellipsoid(
                head
                + vec(
                    sign * (0.03 + 0.17 * t) + wave * t,
                    0.02 + 0.13 * np.sin(2 * t),
                    0.03 + 0.17 * np.sin(2.2 * t) - 0.05 * t,
                ),
                (0.012 - 0.004 * t,) * 3,
                "hair",
                "head",
                group=f"feeler{sign}",
            )
    return _end(s, p, head, c, tip=180)


def _grasshopper(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    hop = abs(_stride(p)) * (1 - down)
    c = vec(0, 0.165 + 0.13 * hop + p["bob"], 0)
    f = rot_x(-10 - 12 * hop)
    for i, t in enumerate(np.linspace(0, 1, 9).tolist()):
        r = (0.082 - 0.045 * t) * bulk
        s.ellipsoid(
            c + f @ vec(0, 0.0, 0.07 - 0.32 * t),
            (r, r * 1.05, 0.034),
            "belly" if i % 2 else "skin",
            "body",
            f,
            f"ring{i % 2}",
        )
    for sign in (-1, 1):
        w = f @ rot_z(sign * (4 + 46 * max(hop, strike)))
        s.ellipsoid(
            c + f @ vec(sign * 0.046, 0.058, -0.12) + w @ vec(sign * 0.01, 0, 0),
            (0.036, 0.050, 0.200),
            "wing",
            f"wing{sign}",
            w,
            f"wing{sign}",
        )
        # The hind legs bend above the back and stretch in the leap.
        hip = c + f @ vec(sign * 0.072, 0.0, -0.05)
        knee = hip + f @ vec(sign * 0.055, 0.200 - 0.17 * hop, -0.115 - 0.07 * hop)
        foot = vec(sign * 0.165, 0.014 + 0.07 * hop, c[2] - 0.12 - 0.26 * hop)
        s.tube(hip, knee, 0.052, 0.024, "skin", f"hind{sign}", f"thigh{sign}", steps=8)
        s.ellipsoid(knee, (0.026,) * 3, "hair", f"hind{sign}", group=f"knee{sign}")
        s.tube(knee, foot, 0.020, 0.014, "hair", f"hind{sign}", f"shin{sign}")
        s.tube(foot, foot + vec(0, 0, 0.055), 0.014, 0.008, "hair", f"hind{sign}", f"shin{sign}")
        for i, turn in enumerate((48, 92)):
            step = _stride(p) * (1 if (i + (sign > 0)) % 2 else -1)
            a = np.radians(turn)
            way = vec(sign * np.sin(a), 0, np.cos(a))
            bend = c + way * 0.125 + vec(0, 0.02, 0.05)
            s.tube(c + way * 0.05 + vec(0, -0.02, 0.05), bend, 0.018, 0.015, "skin", f"leg{sign}{i}")
            s.tube(
                bend,
                vec(bend[0], 0.012 + 0.10 * hop, bend[2] + 0.03 + 0.03 * step) + way * 0.055,
                0.015,
                0.008,
                "hair",
                f"leg{sign}{i}",
            )
    head = c + f @ vec(0, 0.030, 0.150)
    nod = f @ rot_x(p["head"] * 0.5 + 12)
    s.ellipsoid(head, (0.076, 0.094, 0.066), "skin", "head", nod, "skull")
    s.ellipsoid(
        head + nod @ vec(0, -0.062, 0.022),
        (0.050, 0.036 + 0.02 * strike, 0.044),
        "belly",
        "head",
        nod,
        "jaw",
    )
    for sign in (-1, 1):
        if p["eyes"] > 0.5:
            s.ellipsoid(
                head + nod @ vec(sign * 0.064, 0.034, 0.022),
                (0.032, 0.040, 0.034),
                "eye",
                "face",
                nod,
                f"eye{sign}",
            )
            s.ellipsoid(
                head + nod @ vec(sign * 0.072, 0.054, 0.048),
                (0.011,) * 3,
                "eye_white",
                "face",
                nod,
                f"eye{sign}",
            )
        low = head + nod @ vec(sign * 0.026, 0.080, 0.02)
        bend = low + nod @ vec(sign * 0.060, 0.120, 0.060)
        s.tube(low, bend, 0.012, 0.010, "hair", "head", f"feeler{sign}")
        s.tube(
            bend,
            bend + nod @ vec(sign * 0.055, 0.010, 0.05),
            0.010,
            0.006,
            "hair",
            "head",
            f"feeler{sign}",
        )
    return _end(s, p, head, c, tip=180)


# --- in the water -----------------------------------------------------------------------------------
def _ray(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    bulk, strike, down = b_bulk(spec), max(p["draw"], 0), _dead(p)
    c = vec(0, 0.23 * (1 - 0.7 * down) + p["bob"], 0.04)
    beat = p["sway"] / 5 + 2.2 * _stride(p)
    for sign in (-1, 1):  # two wings that beat in a wave
        for t in np.linspace(0, 1, 13).tolist():
            lift = 0.075 * t * float(np.sin(beat - 1.6 * t)) * (1 - down) + 0.10 * strike * t * t
            at = c + vec(sign * 0.340 * t * bulk, lift, -0.045 * t * t - 0.02 * t)
            long = 0.185 * (1 - t) ** 0.75 + 0.014
            s.ellipsoid(
                at, (0.032, 0.040 * (1 - 0.75 * t) + 0.006, long), "skin", f"fin{sign}", group="disc"
            )
            s.ellipsoid(
                at - vec(0, 0.012, 0),
                (0.030, 0.034 * (1 - 0.75 * t) + 0.004, long * 0.94),
                "belly",
                f"fin{sign}",
                group="under",
            )
        for x, z, r in (
            (0.10, 0.02, 0.024),
            (0.17, -0.05, 0.020),
            (0.07, -0.10, 0.018),
            (0.20, 0.03, 0.016),
        ):
            t = x / 0.340
            lift = 0.075 * t * float(np.sin(beat - 1.6 * t)) * (1 - down) + 0.10 * strike * t * t
            s.ellipsoid(
                c + vec(sign * x * bulk, lift + 0.036 * (1 - 0.7 * t), z),
                (r, 0.012, r),
                "hair",
                f"fin{sign}",
                group="spots",
            )
    s.ellipsoid(c, (0.105 * bulk, 0.062, 0.190), "skin", "body", group="disc")
    head = c + vec(0, 0.012, 0.150)
    for sign in (-1, 1):
        s.ellipsoid(
            head + vec(sign * 0.062, 0.034, -0.01),
            (0.032, 0.030, 0.034),
            "skin",
            "head",
            group=f"brow{sign}",
        )
        if p["eyes"] > 0.5:
            s.ellipsoid(
                head + vec(sign * 0.070, 0.046, 0.016),
                (0.019, 0.021, 0.019),
                "eye",
                "face",
                group=f"brow{sign}",
            )
        low = head + vec(sign * 0.045, -0.006, 0.020)
        s.tube(low, low + vec(sign * 0.010, -0.010, 0.070), 0.020, 0.010, "hair", "head", f"lobe{sign}")
    for t in np.linspace(0, 1, 16).tolist():  # a whip, with its sting, over the back when it strikes
        at = c + vec(
            0.05 * np.sin(beat * 0.6 + 3 * t) * t,
            0.30 * strike * np.sin(2.2 * t),
            -0.17 - 0.33 * t * (1 - 0.75 * strike * t),
        )
        s.ellipsoid(at, (0.024 * (1 - 0.75 * t),) * 3, "hair", "tail", group="tail")
        if t == 1:
            s.tube(at, at + vec(0, 0.02, -0.05 + 0.10 * strike), 0.012, 0.004, "bone", "tail", "sting")
    return _end(s, p, head, c, tip=180)


def _puffer(spec: CharacterSpec, p: Pose) -> Posed:
    s = Scene()
    strike, down = max(p["draw"], 0), _dead(p)
    puff = (1 + 0.24 * strike + 0.03 * np.sin(p["sway"] / 5)) * (0.8 + 0.2 * b_bulk(spec))
    c = vec(0, 0.30 * (1 - 0.35 * down) + p["bob"], 0)
    r = 0.180 * puff
    f = rot_x(0.5 * p["lean"])
    s.ellipsoid(c, (r, r * 0.95, r * 1.02), "skin", "body", f, "ball")
    s.ellipsoid(
        c + f @ vec(0, -r * 0.24, r * 0.05), (r * 0.94, r * 0.78, r * 0.96), "belly", "body", f, "under"
    )
    for i in range(26):  # spines all round, longer when it swells
        y = 1 - 2 * (i + 0.5) / 26
        a = 2.399963 * i
        ring = (1 - y * y) ** 0.5
        way = f @ vec(ring * np.sin(a), y, ring * np.cos(a))
        if ring * np.cos(a) > 0.80:
            continue
        s.tube(
            c + way * r * 0.94,
            c + way * (r + 0.034 + 0.040 * strike),
            0.017,
            0.004,
            "hair" if y > -0.1 else "bone",
            "body",
            f"spine{i}",
        )
    for x, y in ((-0.45, 0.72), (0.40, 0.76), (0.0, 0.90)):
        s.ellipsoid(
            c + f @ vec(r * x, r * y, -r * 0.05), (0.036, 0.026, 0.040), "hair", "body", f, "ball"
        )
    s.ellipsoid(
        c + f @ vec(0, -r * 0.16, r * 0.98),
        (0.042, 0.026 + 0.018 * strike, 0.022),
        "blush",
        "face",
        f,
        "lips",
    )
    s.ellipsoid(
        c + f @ vec(0, -r * 0.16, r * 1.08),
        (0.024, 0.010 + 0.016 * strike, 0.014),
        "gape",
        "face",
        f,
        "lips",
    )
    for sign in (-1, 1):
        eye = c + f @ vec(sign * r * 0.62, r * 0.34, r * 0.72)
        s.ellipsoid(eye, (0.044, 0.048, 0.032), "eye_white", "face", f, f"eye{sign}")
        if p["eyes"] > 0.5:
            s.ellipsoid(
                eye + f @ vec(sign * 0.006, 0, 0.022),
                (0.024, 0.030, 0.018),
                "eye",
                "face",
                f,
                f"eye{sign}",
            )
        flap = rot_z(sign * (10 + 26 * np.sin(p["sway"] / 3 + 3 * _stride(p)))) @ rot_y(sign * 40)
        s.ellipsoid(
            c + f @ vec(sign * r * 0.96, -r * 0.1, -0.01) + flap @ vec(sign * 0.045, 0, 0),
            (0.060, 0.042, 0.014),
            "gold",
            f"fin{sign}",
            flap,
            f"fin{sign}",
        )
    wag = 24 * np.sin(p["sway"] / 4 + 2 * _stride(p))
    t_ = f @ rot_y(wag)
    s.tube(
        c + f @ vec(0, 0, -r * 0.92),
        c + t_ @ vec(0, 0, -r - 0.055),
        0.046,
        0.022,
        "skin",
        "tail",
        "root",
    )
    for turn in (-32, 0, 32):
        root = c + t_ @ vec(0, 0, -r - 0.045)
        s.tube(root, root + t_ @ rot_x(turn) @ vec(0, 0, -0.080), 0.018, 0.026, "gold", "tail", "fan")
    return _end(s, p, c + f @ vec(0, 0, r * 0.7), c, tip=180, lift=0.05 * (1 - down))


def _narwhal(spec: CharacterSpec, p: Pose) -> Posed:
    """A small whale with a spiral tusk instead of a spout."""
    posed = SEA["whale"](spec, p)
    s, head = posed.scene, posed.anchors["head"]
    s.prims[:] = [q for q in s.prims if q.layer != "spout" and not q.group.startswith("groove")]
    f = rot_x(p["lean"] * 0.5 - 14 - 10 * max(p["draw"], 0))
    low = head + f @ vec(0, 0.035, 0.110)
    for i, t in enumerate(np.linspace(0, 1, 16).tolist()):
        s.ellipsoid(
            low + f @ vec(0, 0, 0.300 * t),
            (0.027 * (1 - 0.78 * t),) * 3,
            "bone" if i % 3 else "gold",
            "tusk",
            group=f"tusk{i % 3 == 0}",
        )
    for i, (x, y, z) in enumerate(
        (
            (0.10, 0.12, -0.02),
            (-0.08, 0.13, -0.08),
            (0.02, 0.155, 0.02),
            (-0.13, 0.08, 0.04),
            (0.06, 0.10, -0.15),
            (-0.04, 0.09, -0.19),
        )
    ):
        s.ellipsoid(
            posed.anchors["chest"] + vec(x, y, z),
            (0.024, 0.020, 0.028),
            "hair",
            "body",
            group=f"spot{i}",
        )
    return posed


FEATURES.update(
    {
        "badger": _badger,
        "beaver": _beaver,
        "platypus": _platypus,
        "ferret": _ferret,
        "tapir": _tapir,
        "lemur": _lemur,
        "bison": _bison,
        "antelope": _antelope,
        "lynx": _lynx,
        "panther": _panther,
        "axolotl": _axolotl,
        "stegosaurus": _stegosaurus,
        "ankylosaurus": _ankylosaurus,
        "brachiosaurus": _brachiosaurus,
    }
)
SHAPES = {
    "badger": Shape(
        0.20, 0.135, 0.118, 0.085, 0.044, (0.104, 0.096, 0.108), (0.05, 0.18), (0.15, 0.054)
    ),
    "beaver": Shape(
        0.17, 0.140, 0.135, 0.065, 0.038, (0.116, 0.110, 0.108), (0.09, 0.15), (0.11, 0.062)
    ),
    "platypus": Shape(
        0.18,
        0.118,
        0.092,
        0.050,
        0.036,
        (0.090, 0.080, 0.090),
        (0.03, 0.17),
        (0.0, 0.0),
        (0.018, 0.024, 44),
    ),
    "ferret": Shape(
        0.20,
        0.082,
        0.080,
        0.080,
        0.028,
        (0.090, 0.082, 0.090),
        (0.12, 0.13),
        (0.10, 0.044),
        (0.018, 0.024, 36),
    ),
    "tapir": Shape(0.23, 0.155, 0.150, 0.17, 0.048, (0.100, 0.102, 0.115), (0.09, 0.20), (0.15, 0.062)),
    "lemur": Shape(
        0.14,
        0.092,
        0.092,
        0.15,
        0.032,
        (0.112, 0.104, 0.100),
        (0.15, 0.13),
        (0.11, 0.042),
        (0.004, 0.004, 34),
    ),
    "bison": Shape(0.25, 0.165, 0.165, 0.19, 0.048, (0.108, 0.112, 0.112), (0.02, 0.22), (0.13, 0.070)),
    "antelope": Shape(
        0.20, 0.100, 0.108, 0.30, 0.030, (0.080, 0.088, 0.096), (0.25, 0.15), (0.14, 0.046)
    ),
    "lynx": Shape(
        0.19,
        0.115,
        0.115,
        0.20,
        0.046,
        (0.128, 0.118, 0.115),
        (0.16, 0.16),
        (0.11, 0.062),
        (0.024, 0.036, 34),
    ),
    "panther": Shape(
        0.25, 0.134, 0.130, 0.21, 0.052, (0.134, 0.122, 0.122), (0.13, 0.19), (0.12, 0.072)
    ),
    "axolotl": Shape(
        0.17,
        0.108,
        0.090,
        0.055,
        0.032,
        (0.148, 0.108, 0.115),
        (0.05, 0.14),
        (0.0, 0.0),
        (0.020, 0.028, 40),
    ),
    "stegosaurus": Shape(
        0.24, 0.150, 0.165, 0.14, 0.060, (0.076, 0.072, 0.085), (0.00, 0.22), (0.12, 0.046)
    ),
    "ankylosaurus": Shape(
        0.23, 0.190, 0.130, 0.095, 0.060, (0.108, 0.090, 0.105), (0.02, 0.22), (0.12, 0.062)
    ),
    "brachiosaurus": Shape(
        0.22, 0.155, 0.150, 0.23, 0.062, (0.074, 0.070, 0.086), (0.44, 0.15), (0.12, 0.048)
    ),
}
ZOO: dict[str, Builder] = {
    **{kind: walker(kind, shape) for kind, shape in SHAPES.items()},
    "spinosaurus": _spinosaurus,
    "pterodactyl": _pterodactyl,
    "swan": _swan,
    "wader": _wader,
    "songbird": _songbird,
    "hummingbird": _hummingbird,
    "pelican": _pelican,
    "dodo": _dodo,
    "fly": _fly("fly"),
    "mosquito": _fly("mosquito"),
    "firefly": _fly("firefly"),
    "cockroach": _cockroach,
    "grasshopper": _grasshopper,
    "ray": _ray,
    "puffer": _puffer,
    "narwhal": _narwhal,
}
