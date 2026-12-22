"""Objects, weapons and scenery items built from the same primitives as characters."""

from __future__ import annotations

import random
import re
from collections.abc import Callable

import numpy as np

from spriteforge.domain.prompt import DEFAULT_MATERIALS, WEAPON_WORDS, normalise, read_colors
from spriteforge.render.equipment import add_weapon
from spriteforge.render.raster import Scene, rot_x, rot_y, rot_z, vec

Builder = Callable[[Scene, random.Random], dict[str, str]]


def _chest(s: Scene, r: random.Random) -> dict[str, str]:
    turn = rot_y(28)
    s.box(vec(0, 0.17, 0), (0.33, 0.17, 0.22), "main", "body", turn)
    for t in np.linspace(-1, 1, 25):
        s.ellipsoid(turn @ vec(0.33 * t, 0.36, 0), (0.03, 0.17, 0.22), "main", "lid", turn,
                    shade=(0, 1, 1))
    for x in (-0.27, 0, 0.27):
        s.box(turn @ vec(x, 0.18, 0), (0.03, 0.19, 0.235), "metal", "trim", turn, "band")
        for a in np.linspace(-90, 90, 15):
            s.ellipsoid(turn @ vec(x, 0.36 + 0.18 * np.cos(np.radians(a)),
                                   0.23 * np.sin(np.radians(a))), (0.032, 0.022, 0.03), "metal",
                        "trim", turn, "band", (0, 1, 1))
    s.box(turn @ vec(0, 0.32, 0.235), (0.05, 0.065, 0.025), "gold", "trim", turn, "lock")
    return {"main": "#8a5a30"}


def _barrel(s: Scene, r: random.Random) -> dict[str, str]:
    for t in np.linspace(0, 1, 24):
        w = 0.21 + 0.065 * np.sin(np.pi * t)
        band = 0.16 < t < 0.26 or 0.74 < t < 0.84
        s.ellipsoid(vec(0, 0.04 + 0.6 * t, 0), (w + 0.008 * band, 0.03, w + 0.008 * band),
                    "metal" if band else "main", "body", group=f"b{band}{t > 0.5}", shade=(1, 0, 1))
    s.ellipsoid(vec(0, 0.665, 0), (0.18, 0.012, 0.18), "leather", "lid")
    return {"main": "#9a6233"}


def _crate(s: Scene, r: random.Random) -> dict[str, str]:
    turn = rot_y(32)
    s.box(vec(0, 0.28, 0), (0.26, 0.26, 0.26), "leather", "body", turn)
    for a in (-1, 1):
        for b in (-1, 1):
            s.box(turn @ vec(a * 0.25, 0.28, b * 0.25), (0.045, 0.29, 0.045), "main", "trim", turn,
                  "frame")
            s.box(turn @ vec(0, 0.28 + a * 0.25, b * 0.25), (0.29, 0.045, 0.045), "main", "trim", turn,
                  "frame")
            s.box(turn @ vec(a * 0.25, 0.28 + b * 0.25, 0), (0.045, 0.045, 0.29), "main", "trim", turn,
                  "frame")
    s.box(turn @ vec(0, 0.28, 0.262), (0.31, 0.035, 0.012), "main", "trim", turn @ rot_z(45), "brace")
    return {"main": "#b57c43"}


def _potion(s: Scene, r: random.Random) -> dict[str, str]:
    s.ellipsoid(vec(0, 0.24, 0), (0.24, 0.23, 0.22), "main", "liquid")
    s.tube(vec(0, 0.42, 0), vec(0, 0.60, 0), 0.075, 0.075, "glass", "glass")
    s.ellipsoid(vec(0, 0.60, 0), (0.11, 0.03, 0.11), "glass", "glass", group="lip")
    s.tube(vec(0, 0.62, 0), vec(0, 0.70, 0), 0.065, 0.07, "wood", "cork")
    s.ellipsoid(vec(-0.10, 0.33, 0.17), (0.035, 0.055, 0.03), "eye_white", "liquid")
    return {"main": r.choice(["#d23b4e", "#3a7fd0", "#4bb058", "#9a51c4"]), "glass": "#bcd8e2"}


def _tree(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0, 0), vec(0, 0.42, 0), 0.085, 0.06, "wood", "trunk")
    for turn in (40, 160, 280):
        d = rot_y(turn) @ vec(0, 0, 1)
        s.tube(vec(0, 0.05, 0), d * 0.15 + vec(0, 0.02, 0), 0.05, 0.02, "wood", "trunk")
    for i in range(11):
        a = i * 137.5 + r.uniform(-15, 15)
        h = 0.40 + 0.40 * i / 10
        d = rot_y(a) @ vec(0, 0, 0.23 * (1 - (i / 10) ** 2) + 0.03)
        size = r.uniform(0.17, 0.21) * (1 - 0.15 * i / 10)
        s.ellipsoid(d + vec(0, h, 0), (size, size * 0.85, size), "main", "leaves", group=f"l{i}")
    return {"main": "#3f8f43"}


def _pine(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0, 0), vec(0, 0.25, 0), 0.06, 0.05, "wood", "trunk")
    for tier in range(4):
        for t in np.linspace(0, 1, 9):
            w = (0.32 - 0.055 * tier) * (1 - 0.8 * t)
            s.ellipsoid(vec(0, 0.18 + 0.18 * tier + 0.24 * t, 0), (w, 0.03, w), "main", "leaves",
                        group=f"tier{tier}", shade=(1, 0.25, 1))
    return {"main": "#2f7352"}


def _rock(s: Scene, r: random.Random) -> dict[str, str]:
    for _i in range(6):
        x, z = r.uniform(-0.2, 0.2), r.uniform(-0.12, 0.12)
        size = r.uniform(0.14, 0.23)
        tilt = rot_y(r.uniform(0, 90)) @ rot_x(r.uniform(-25, 25)) @ rot_z(r.uniform(-25, 25))
        s.box(vec(x, size * 0.62, z), (size, size * 0.72, size * 0.85), "main", "body", tilt, "rock")
    return {"main": "#868b98"}


def _coin(s: Scene, r: random.Random) -> dict[str, str]:
    c, f = vec(0, 0.34, 0), rot_y(-22) @ rot_x(90)
    for t in np.linspace(-0.035, 0.035, 5):
        s.ellipsoid(c + f @ vec(0, t, 0), (0.30, 0.03, 0.30), "main", "body", f, "rim")
    s.ellipsoid(c + f @ vec(0, 0.05, 0), (0.22, 0.03, 0.22), "main", "body", f, "face")
    s.box(c + f @ vec(0, 0.085, 0), (0.045, 0.02, 0.12), "gold", "body", f, "mark")
    return {"main": "#e8b838"}


def _gem(s: Scene, r: random.Random) -> dict[str, str]:
    for i in range(6):
        f = rot_y(i * 60 + 12)
        s.box(vec(0, 0.36, 0) + f @ vec(0, -0.10, 0.08), (0.115, 0.23, 0.05), "main", "body",
              f @ rot_x(33), "gem")
        s.box(vec(0, 0.36, 0) + f @ vec(0, 0.13, 0.12), (0.115, 0.09, 0.05), "main", "body",
              f @ rot_x(-42), "gem")
    s.box(vec(0, 0.45, 0), (0.12, 0.08, 0.12), "main", "body", rot_y(20), "gem")
    return {"main": r.choice(["#3fa9e0", "#d2425f", "#46b86a", "#a056d0"])}


def _key(s: Scene, r: random.Random) -> dict[str, str]:
    for a in np.arange(0, 360, 15):
        s.ellipsoid(vec(0.13 * np.cos(np.radians(a)), 0.60 + 0.13 * np.sin(np.radians(a)), 0),
                    (0.045,) * 3, "main", "body")
    s.tube(vec(0, 0.46, 0), vec(0, 0.06, 0), 0.04, 0.04, "main", "body")
    s.box(vec(0.09, 0.10, 0), (0.08, 0.03, 0.03), "main", "body")
    s.box(vec(0.075, 0.20, 0), (0.065, 0.03, 0.03), "main", "body")
    return {"main": "#e0ac35"}


def _campfire(s: Scene, r: random.Random) -> dict[str, str]:
    for i in range(9):
        d = rot_y(i * 40) @ vec(0, 0, 0.27)
        s.ellipsoid(d + vec(0, 0.05, 0), (0.075, 0.06, 0.065), "stone", "stones", group=f"s{i}")
    for a in (25, 90, 155):
        d = rot_y(a) @ vec(0, 0, 0.22)
        s.tube(d + vec(0, 0.04, 0), vec(0, 0.13, 0) - d * 0.25, 0.04, 0.035, "wood", "logs", f"g{a}")
    for x, z, h, w in ((0, 0, 0.52, 0.13), (-0.10, 0.03, 0.33, 0.09), (0.10, 0.02, 0.38, 0.09)):
        s.tube(vec(x, 0.14, z), vec(x * 0.8, 0.14 + h, z), w, 0.012, "flame", "fire")
        s.tube(vec(x, 0.13, z + 0.07), vec(x * 0.8, 0.13 + h * 0.5, z + 0.07), w * 0.55, 0.01,
               "flame_core", "fire", "core")
    return {"main": "#e8702a", "stone": "#7d8291"}


def _mushroom(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0.04, 0), vec(0, 0.33, 0), 0.10, 0.075, "bone", "stem")
    s.ellipsoid(vec(0, 0.40, 0), (0.29, 0.20, 0.28), "main", "cap")
    s.ellipsoid(vec(0, 0.33, 0), (0.30, 0.07, 0.29), "main", "cap")
    for x, y, z in ((-0.13, 0.50, 0.17), (0.12, 0.44, 0.23), (0.02, 0.58, 0.07), (-0.23, 0.40, 0.12)):
        s.ellipsoid(vec(x, y, z), (0.042, 0.036, 0.03), "eye_white", "cap")
    return {"main": "#c93f3a"}


def _bush(s: Scene, r: random.Random) -> dict[str, str]:
    for i in range(9):
        a = i * 137.5
        d = rot_y(a) @ vec(0, 0, 0.20 * np.sqrt(i / 8))
        s.ellipsoid(d + vec(0, 0.17 + 0.08 * (1 - i / 8), 0), (0.16, 0.14, 0.15), "main", "leaves",
                    group=f"l{i}")
    return {"main": "#4c9a48"}


def _sign(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0, 0), vec(0, 0.4, 0), 0.045, 0.045, "wood", "post")
    s.box(vec(0, 0.46, 0.03), (0.30, 0.16, 0.035), "main", "board")
    for y in (0.52, 0.46, 0.40):
        s.box(vec(-0.03 * (y < 0.42), 0.0 + y, 0.07), (0.20 - 0.05 * (y < 0.42), 0.011, 0.01), "wood",
              "board", group="text")
    return {"main": "#b98448"}


def _torch(s: Scene, r: random.Random) -> dict[str, str]:
    s.tube(vec(0, 0.05, 0), vec(0, 0.42, 0), 0.04, 0.055, "wood", "handle")
    s.ellipsoid(vec(0, 0.42, 0), (0.085, 0.045, 0.085), "metal", "handle", group="ring")
    s.tube(vec(0, 0.52, 0), vec(0.02, 0.82, 0), 0.12, 0.015, "flame", "fire")
    s.tube(vec(0, 0.49, 0.07), vec(0, 0.64, 0.07), 0.07, 0.015, "flame_core", "fire", "core")
    return {"main": "#e8702a"}


def _house(s: Scene, r: random.Random) -> dict[str, str]:
    turn = rot_y(24)
    s.box(vec(0, 0.17, 0), (0.29, 0.17, 0.23), "bone", "walls", turn)
    for sign in (-1, 1):
        s.box(turn @ vec(0, 0.45, sign * 0.13), (0.34, 0.025, 0.205), "main", "roof",
              turn @ rot_x(sign * 42), f"roof{sign}")
        s.box(turn @ vec(sign * 0.28, 0.17, 0.225), (0.025, 0.17, 0.02), "wood", "walls", turn, "beam")
    for t in np.linspace(0, 1, 9):
        s.box(turn @ vec(0, 0.34 + 0.21 * t, 0), (0.285, 0.016, 0.235 * (1 - t)), "bone", "walls", turn)
    s.box(turn @ vec(0.02, 0.12, 0.235), (0.07, 0.125, 0.012), "wood", "door", turn)
    s.box(turn @ vec(-0.17, 0.19, 0.235), (0.05, 0.05, 0.01), "glow", "window", turn)
    s.box(turn @ vec(0.19, 0.19, 0.235), (0.05, 0.05, 0.01), "glow", "window", turn)
    s.box(turn @ vec(0.17, 0.62, -0.08), (0.045, 0.10, 0.045), "stone", "chimney", turn)
    return {"main": "#b5483c", "stone": "#7d8291", "glow": "#ffd97a"}


def _heart(s: Scene, r: random.Random) -> dict[str, str]:
    for sign in (-1, 1):
        s.ellipsoid(vec(sign * 0.13, 0.46, 0), (0.17, 0.17, 0.12), "main", "body")
        s.tube(vec(sign * 0.15, 0.42, 0), vec(0, 0.13, 0), 0.155, 0.02, "main", "body")
    s.ellipsoid(vec(-0.16, 0.54, 0.11), (0.05, 0.04, 0.02), "eye_white", "body")
    return {"main": "#d8384c"}


def _bomb(s: Scene, r: random.Random) -> dict[str, str]:
    s.ellipsoid(vec(0, 0.27, 0), (0.26, 0.26, 0.26), "main", "body")
    s.tube(vec(0.10, 0.46, 0), vec(0.13, 0.55, 0), 0.075, 0.075, "metal", "cap")
    s.tube(vec(0.13, 0.55, 0), vec(0.24, 0.68, 0), 0.022, 0.02, "bone", "fuse")
    s.ellipsoid(vec(0.25, 0.70, 0), (0.055,) * 3, "flame_core", "fuse", group="spark")
    return {"main": "#3b3d4d"}


def _generic(s: Scene, r: random.Random) -> dict[str, str]:
    s.box(vec(0, 0.24, 0), (0.24, 0.22, 0.20), "main", "body", rot_y(28))
    s.ellipsoid(vec(0, 0.50, 0), (0.16, 0.10, 0.16), "gold", "top")
    return {"main": "#7b539e"}


PROPS: list[tuple[str, str, Builder]] = [
    ("chest", r"\bbau\b|bau do|arca\b|\bchest\b|tesouro|treasure", _chest),
    ("barrel", r"barril|barris|barrel", _barrel), ("crate", r"caixa|caixote|crate|\bbox\b", _crate),
    ("potion", r"pocao|pocoes|frasco|potion|flask|elixir", _potion),
    ("pine", r"pinheiro|\bpine", _pine), ("tree", r"arvore|\btree|carvalho", _tree),
    ("rock", r"\bpedra|rocha|\brock|\bstone|minerio", _rock), ("coin", r"moeda|\bcoin", _coin),
    ("gem", r"\bgema|joia|cristal|diamante|rubi|esmeralda|\bgem|crystal|diamond", _gem),
    ("key", r"\bchave|\bkey", _key), ("campfire", r"fogueira|campfire", _campfire),
    ("mushroom", r"cogumelo|mushroom", _mushroom), ("bush", r"arbusto|moita|\bbush", _bush),
    ("sign", r"\bplaca|\bsign", _sign), ("torch", r"\btocha|\btorch", _torch),
    ("house", r"\bcasa|cabana|\bhouse|\bhut\b|cottage", _house),
    ("heart", r"coracao|\bheart|\bvida\b", _heart), ("bomb", r"\bbomba|\bbomb", _bomb),
]


def build_prop(prompt: str, seed: int) -> tuple[Scene, dict[str, str], str | None]:
    """Return the scene, its materials and the recognised kind (``None`` = generic shape)."""
    text = normalise(prompt)
    rng = random.Random(seed)
    scene = Scene()
    materials = {**DEFAULT_MATERIALS, "flame": "#e8702a", "flame_core": "#ffd75a"}
    bound, free = read_colors(prompt)
    kind: str | None = None
    for name, pattern, builder in PROPS:
        if re.search(pattern, text):
            kind = name
            materials.update(builder(scene, rng))
            break
    else:
        weapon = next((w for pattern, w in WEAPON_WORDS if re.search(pattern, text)), None)
        if weapon:
            kind = weapon
            add_weapon(scene, weapon, vec(0, 0, 0), rot_y(20) @ rot_z(145))
            scene.transform(np.eye(3), vec(0, -scene.min_y(), 0))
            target = {"staff": "glow", "bow": "wood"}.get(weapon, "metal")
            materials.setdefault("main", materials[target])
            if free:
                materials[target] = free
        elif re.search(r"escudo|shield", text):
            kind = "shield"
            c = vec(0, 0.36, 0)
            scene.ellipsoid(c, (0.30, 0.35, 0.07), "metal", "rim")
            scene.ellipsoid(c + vec(0, 0, 0.03), (0.245, 0.295, 0.075), "main", "face")
            scene.box(c + vec(0, 0, 0.095), (0.035, 0.21, 0.02), "gold", "emblem")
            scene.box(c + vec(0, 0.05, 0.095), (0.15, 0.035, 0.02), "gold", "emblem")
            materials["main"] = bound.get("shield", "#3a68c4")
        elif re.search(r"\belmo|capacete|helmet", text):
            kind = "helmet"
            scene.ellipsoid(vec(0, 0.32, 0), (0.29, 0.29, 0.28), "armor", "body")
            scene.ellipsoid(vec(0, 0.24, 0.13), (0.24, 0.065, 0.17), "outline", "visor")
            scene.box(vec(0, 0.12, 0.25), (0.02, 0.09, 0.035), "gold", "trim")
            scene.tube(vec(0, 0.62, 0.08), vec(0, 0.50, -0.27), 0.05, 0.07, "cape", "plume")
            materials["armor"] = free or bound.get("hat", materials["armor"])
        else:
            materials.update(_generic(scene, rng))
    if free:
        materials["main"] = free
    elif bound and "main" in materials and kind != "shield":
        materials["main"] = next(iter(bound.values()))
    return scene, materials, kind
