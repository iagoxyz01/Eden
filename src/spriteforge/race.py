"""A race seen from above: the track of the world, the vehicle of the text and three rivals.

The vehicles are drawn once for every heading, so they steer without the blur of a turned picture.
"""

from __future__ import annotations

import base64
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from spriteforge.domain.base import canonical_json
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.view_spec import ViewSpec
from spriteforge.render.character import scene_extents
from spriteforge.render.props import DISPLAY_TURN, build_prop
from spriteforge.render.raster import Camera, Scene, render, rot_y, vec
from spriteforge.render.traffic import LENGTHS
from spriteforge.standalone import render_standalone
from spriteforge.storage.images import png_bytes
from spriteforge.world import TILE, Rgba, draw_ground, draw_thing, moving, plan_world

TEMPLATE = Path(__file__).parent / "api" / "static" / "race.html"
GENRE = "corrida"
HERO = "carro de corrida vermelho"
RIVALS = ("carro de corrida azul", "kart verde", "carro de corrida amarelo", "taxi")
HEADINGS = 32
# Side of the picture of each vehicle, so a bus is longer than a kart.
SIZES = {"racer": 64, "car": 60, "taxi": 60, "police_car": 60, "kart": 48, "motorcycle": 46, "tank": 72,
         "tractor": 64, "ambulance": 72, "truck": 80, "bus": 88, **LENGTHS}
LAPS = 3


def _rider(s: Scene, materials: dict[str, str]) -> None:
    """Nobody races an empty motorcycle."""
    materials |= {"suit": "#38405e", "helmet": "#f5c73a"}
    s.ellipsoid(vec(0, 0.46, -0.06), (0.105, 0.10, 0.15), "main", "rider")
    s.ellipsoid(vec(0, 0.58, 0.07), (0.080, 0.080, 0.090), "helmet", "driver")
    for x in (-1, 1):
        s.tube(vec(x * 0.09, 0.50, 0.00), vec(x * 0.15, 0.43, 0.15), 0.036, 0.030, "suit", "rider",
               f"arm{x}")
        s.tube(vec(x * 0.07, 0.38, -0.12), vec(x * 0.12, 0.26, 0.04), 0.048, 0.040, "suit", "rider",
               f"leg{x}")


@lru_cache(maxsize=32)
def headings(prompt: str, count: int = HEADINGS) -> Rgba:
    """The vehicle in a row of pictures: the first looks right and each one turns further clockwise."""
    scene, materials, kind = build_prop(prompt, 1)
    if kind not in SIZES:
        raise ValueError(
            "Esta pista é para veículos: descreva um carro, kart, moto, táxi, ônibus ou caminhão.")
    size = SIZES[kind]
    if kind == "motorcycle":
        _rider(scene, materials)
    materials.setdefault("outline", "#1b1526")
    view = ViewSpec.preset("overhead")
    front = 90 - DISPLAY_TURN.get(kind, 0)
    turned = []
    for i in range(count):
        one = Scene([replace(p) for p in scene.prims])
        one.transform(rot_y(front - 360 * i / count), vec(0, 0, 0))
        turned.append(one)
    unit = Camera(size, size, (0, 0), 1.0, view.camera_pitch)
    reach = max(max(scene_extents(s, unit)) for s in turned)
    pivot = (size / 2, size / 2)
    camera = Camera(size, size, pivot, (size / 2 - 1.5) / reach, view.camera_pitch)
    return np.concatenate(
        [render(s, camera, materials, "pixel_art", view.light).rgba for s in turned], axis=1)


def _url(image: Rgba) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(image)).decode("ascii")


@lru_cache(maxsize=1)
def _track() -> tuple[dict[str, str], dict[str, Any]]:
    """Everything but the vehicle of the player. It does not change, so it is drawn once."""
    plan = plan_world(GENRE)
    assert plan is not None
    images = {"ground": _url(draw_ground(plan))}
    water = []
    for i, picture in enumerate(moving(plan)):
        water.append(f"water{i}")
        images[water[-1]] = _url(picture)
    known: dict[Any, str] = {}
    things = []
    for t in sorted(plan.things, key=lambda t: t.y):
        picture, (px, py) = draw_thing(t, plan.view)
        look = (t.prompt, t.width, t.height, t.facing)
        if look not in known:
            known[look] = f"thing{len(known)}"
            images[known[look]] = _url(picture)
        things.append({"image": known[look], "x": round(t.x * TILE), "y": round(t.y * TILE),
                       "px": px, "py": py, "r": round(t.solid * TILE)})
    smoke = render_standalone(GenerationRequest(
        task="vfx", prompt="fumaca", width=32, height=32, view="overhead", seed=1), 1, None).frames
    images["smoke"] = _url(np.concatenate([f.image for f in smoke], axis=1))
    for n, prompt in enumerate(RIVALS):
        images[f"rival{n}"] = _url(headings(prompt))
    return images, {
        "title": plan.title, "tile": TILE, "w": plan.cols * TILE, "h": plan.rows * TILE, "laps": LAPS,
        "water": water, "things": things, "smoke": len(smoke), "headings": HEADINGS,
        "lane": round(plan.lane * TILE, 1), "rivals": list(RIVALS),
        "route": [[round(x * TILE, 1), round(y * TILE, 1)] for x, y in plan.route],
        "wet": ["".join("1" if c else "0" for c in row) for row in plan.blocked()]}


def race_page(hero: str = "") -> str:
    """A race in one HTML file. The text says which vehicle the player drives."""
    prompt = hero.strip() or HERO
    mine = _url(headings(prompt))
    images, track = _track()
    data = {**track, "hero": prompt, "images": {**images, "hero": mine}}
    return TEMPLATE.read_text("utf-8").replace(
        "/*DATA*/", canonical_json(data).replace("<", "\\u003c"), 1)
