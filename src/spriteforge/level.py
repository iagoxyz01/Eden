"""Playable levels seen from the side: a hero, enemies, a boss, items, tiles and a background.

The plan is plain data drawn as text, so another engine can read it. ``level_page`` joins it with the
pictures in one web page that needs no server and no network.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from spriteforge.animation.poses import BUILTIN, fluid
from spriteforge.domain.base import canonical_json, slugify
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.genres import GENRES
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.packing.atlas import SpriteFrame
from spriteforge.render.character import fit_body_scale, render_character
from spriteforge.render.equipment import GUNS
from spriteforge.standalone import StandaloneResult, render_standalone
from spriteforge.storage.images import Rgba, png_bytes
from spriteforge.tiles.autotile import MASK_TO_TILE, neighbour_mask

TILE = 32
VIEW = (448, 256)
ROWS = VIEW[1] // TILE
TEMPLATE = Path(__file__).parent / "api" / "static" / "level.html"
Mode = Literal["jump", "run", "fly"]
Behaviour = Literal["walk", "fly", "still"]

# What each sign of a plan means. Digits are enemies, in the order of ``Level.foes``.
SIGNS = {"#": "ground", "c": "crate", "^": "spikes", "o": "coin", "g": "gem", "h": "heart", "t": "decor",
         "F": "flag", "B": "boss", "@": "start"}


@dataclass(frozen=True)
class Foe:
    prompt: str
    does: Behaviour
    size: int = 64
    life: int = 1
    shoots: bool = False
    spiked: bool = False  # jumping on it hurts the hero


@dataclass(frozen=True)
class Level:
    genre: str
    title: str
    mode: Mode
    hero: str
    size: int
    clips: tuple[str, ...]
    background: str
    ground: str
    sections: tuple[tuple[str, ...], ...]
    foes: tuple[Foe, ...]
    boss: Foe | None = None
    decor: tuple[str, int, int] = ("arvore", 72, 80)  # what stands at each "t"

    @property
    def rows(self) -> list[str]:
        """The whole plan, one text per row of cells."""
        return ["".join(section[y] for section in self.sections) for y in range(ROWS)]

    def cells(self, sign: str) -> NDArray[np.bool_]:
        return np.array([[c == sign for c in row] for row in self.rows])

    def data(self) -> dict[str, Any]:
        """The plan without pictures, for an engine that uses its own."""
        return {
            "schema": "eden/level@1", "genre": self.genre, "title": self.title, "mode": self.mode,
            "tile": TILE, "columns": len(self.rows[0]), "rows": ROWS, "cells": self.rows, "signs": SIGNS,
            "hero": self.hero, "foes": [vars(f) for f in self.foes],
            "boss": vars(self.boss) if self.boss else None}


_MEADOW = (
    "                ",
    "                ",
    "          ooo   ",
    "         #####  ",
    "                ",
    " @    t      0  ",
    "################",
    "################")
_PITS = (
    "              g ",
    "      oo     ## ",
    "                ",
    "     ####       ",
    "                ",
    "  0         o  1",
    "####  ####  ####",
    "####  ####  ####")
_THORNS = (
    "                    ",
    "                    ",
    "         ooo        ",
    "        #####       ",
    "    ##         ##   ",
    "   ###  ^^^^^  ### 2",
    "####################",
    "####################")
_CAVES = (
    "                    ",
    "                    ",
    "   oo     3    oo   ",
    "  ####        ####  ",
    "                    ",
    "1     0  t   1    h ",
    "########   #########",
    "########   #########")
_THRONE = (
    "                        ",
    "                        ",
    "                        ",
    "    o              o    ",
    "   ###            ###   ",
    "h t             B     F ",
    "########################",
    "########################")
_STREET = (
    "                    ",
    "                    ",
    "                    ",
    "              oo    ",
    "             ####   ",
    " @     c  1       1 ",
    "####################",
    "####################")
_ROOFS = (
    "                      ",
    "       2              ",
    "            0         ",
    "    oo    #####    h  ",
    "   ####           ####",
    "      1  c    1   ####",
    "##########  ##########",
    "##########  ##########")
_NEST = (
    "                      ",
    "    2          2      ",
    "                      ",
    "       0       oo     ",
    "      ####    ####    ",
    "  c           1   0 c ",
    "#########  ###########",
    "#########  ###########")
_START_RUN = (
    "                    ",
    "                    ",
    "                    ",
    "                    ",
    "           ooo      ",
    " @    t             ",
    "####################",
    "####################")
_HURDLES = (
    "                        ",
    "                        ",
    "    o             o     ",
    "   o o           o o    ",
    "                        ",
    "    ^      0      c     ",
    "########################",
    "########################")
_LEAPS = (
    "                        ",
    "                        ",
    "     oo       ooo    1  ",
    "              ####      ",
    "                        ",
    "  t       h         ^   ",
    "#####  #######   #######",
    "#####  #######   #######")
_FLOCK = (
    "                        ",
    "    2             g     ",
    "            oo          ",
    "           ####         ",
    "      1                 ",
    "  c        ^^^^   0     ",
    "########################",
    "########################")
_SPACE = (
    "                                                                                    ",
    "              0           2     3         0       3     4      0   3                ",
    "                   o               0                 0      3           h           ",
    "          0         o     3    o        1    4   o       1     0     3              ",
    " @                 o            o  0               o  0      4                  B   ",
    "              0            1   o        0       3     3     0      1                ",
    "                      3           4        0               2       3                ",
    "                                                                                    ")

_JUMPER = ("idle", "run", "jump", "fall", "double_jump", "attack", "hurt", "death", "victory")
_SOLDIER = ("idle", "run", "jump", "fall", "shoot", "run_shoot", "jump_shoot", "crouch_shoot",
            "shoot_up", "hurt", "death", "victory")
_RUNNER = ("idle", "run", "jump", "fall", "double_jump", "slide", "hurt", "death")

LEVELS: dict[str, Level] = {level.genre: level for level in (
    Level("plataforma", "Reino dos cogumelos", "jump", GENRES["plataforma"].example, 64, _JUMPER,
          "floresta", "grama sobre terra", (_MEADOW, _PITS, _THORNS, _CAVES, _PITS, _CAVES, _THRONE), (
              Foe("cogumelo", "walk"), Foe("tartaruga", "walk", 56, 2, spiked=True),
              Foe("slime verde", "walk", 56), Foe("morcego", "fly", 56)),
          Foe("rei cogumelo", "walk", 128, 14)),
    Level("tiro", "Cidade sitiada", "jump", GENRES["tiro"].example, 96, _SOLDIER,
          "cidade", "tijolo", (_STREET, _ROOFS, _NEST, _STREET, _ROOFS, _NEST, _THRONE), (
              Foe("torreta", "still", 56, 3, shoots=True), Foe("zumbi sem arma", "walk", 80, 3),
              Foe("drone vermelho", "fly", 56, 2, shoots=True)),
          Foe("mecha verde", "walk", 160, 30, shoots=True), ("barril", 36, 40)),
    Level("corrida_infinita", "Corrida no pôr do sol", "run", GENRES["corrida_infinita"].example, 64,
          _RUNNER, "por do sol", "pedra", (_START_RUN, _HURDLES, _LEAPS, _FLOCK, _HURDLES, _LEAPS), (
              Foe("ouriço", "walk", 56, spiked=True), Foe("morcego", "fly", 56),
              Foe("drone vermelho", "fly", 48)), decor=("arvore seca", 72, 80)),
    Level("nave_lateral", "Cinturão de asteroides", "fly", "nave espacial azul", 64, (),
          "espaço", "", (_SPACE,), (
              Foe("nave espacial vermelha", "fly", 56, 2, shoots=True),
              Foe("ovni verde", "fly", 56, 3, shoots=True), Foe("drone", "fly", 56, 2),
              Foe("asteroide girando", "fly", 40, 3), Foe("missil", "fly", 36)),
          Foe("encouraçado espacial", "fly", 160, 40, shoots=True)),
)}


def _made(task: str, prompt: str, w: int, h: int, facing: Direction | None = None) -> StandaloneResult:
    return render_standalone(GenerationRequest(
        task=task, prompt=prompt, width=w, height=h, view="side", style="pixel_art",  # type: ignore[arg-type]
        backend="procedural", seed=1, directions=[facing] if facing else None), 1, None)


def draw_ground(level: Level) -> Rgba | None:
    """All the ground of the level in one picture, with the right tile for every edge."""
    solid = level.cells("#")
    if not solid.any():
        return None
    tiles = [f.image for f in _made("tileset", level.ground, TILE, TILE).frames]
    around = np.pad(solid, ((0, 1), (1, 1)), mode="edge")  # the ground goes on past the border
    out = np.zeros((ROWS * TILE, solid.shape[1] * TILE, 4), dtype=np.uint8)
    for y, x in zip(*np.nonzero(solid), strict=True):
        tile = tiles[MASK_TO_TILE[neighbour_mask(around, int(y), int(x) + 1)]]
        out[y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE] = tile
    return out


def character_for(
    prompt: str, size: int, genre: str, clips: tuple[str, ...], seed: int = 1
) -> CharacterSpec:
    game = GENRES[genre]
    design = design_from_prompt(prompt, seed, tall=game.tall, weapon_hint=game.weapon)
    view = ViewSpec.preset("side")
    view.directions = [Direction.E]
    view.quarter = 24
    spec = CharacterSpec(
        id=slugify(prompt, "character"), prompt=prompt, seed=seed, backend="procedural",
        model_id="spriteforge/procedural-v1", width=size, height=size, view=view,
        appearance=design.appearance, equipment=design.equipment, body=design.body)
    spec.body_scale = fit_body_scale(spec, [BUILTIN[c] for c in clips])
    return spec


def _cast(spec: CharacterSpec, clips: tuple[str, ...]) -> list[SpriteFrame]:
    """Every drawing of the clips, facing right. The page mirrors them for the left."""
    out = []
    for name in clips:
        clip = fluid(BUILTIN[name])
        for i in range(clip.frames):
            drawn = render_character(spec, clip, i, Direction.E)
            x, y = spec.pivot_point
            out.append(SpriteFrame(
                f"{name}_{i}", drawn.rendered.rgba, (float(x), float(y)), animation=name, index=i,
                duration_ms=clip.duration(i), loop=clip.loop, phase=clip.phase(i),
                anchors={k: drawn.anchors[k] for k in ("weapon_tip",) if k in drawn.anchors}))
    return out


def _url(image: Rgba) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(image)).decode("ascii")


def _sheet(images: dict[str, str], name: str, frames: list[SpriteFrame]) -> dict[str, Any]:
    """Pack equal frames in a grid; clips point into it."""
    h, w = frames[0].image.shape[:2]
    across = max(1, min(len(frames), math.floor(2048 / w)))
    grid = np.zeros((math.ceil(len(frames) / across) * h, across * w, 4), dtype=np.uint8)
    clips: dict[str, dict[str, Any]] = {}
    for n, f in enumerate(frames):
        x, y = n % across * w, n // across * h
        grid[y:y + h, x:x + w] = f.image
        clip = clips.setdefault(f.animation or "idle", {"loop": f.loop, "frames": []})
        tip = f.anchors.get("weapon_tip")
        clip["frames"].append({"x": x, "y": y, "ms": f.duration_ms, "hit": f.phase == "active",
                               "tip": [round(tip.x), round(tip.y)] if tip else None})
    images[name] = _url(grid)
    y, x = np.nonzero(frames[0].image[..., 3])
    px, py = frames[0].pivot
    return {"image": name, "w": w, "h": h, "px": round(px), "py": round(py), "clips": clips,
            "body": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]}


def _foe_frames(foe: Foe, genre: str) -> list[SpriteFrame]:
    thing = foe.does == "fly" and genre == "nave_lateral" and design_from_prompt(foe.prompt, 1).unmatched
    if thing:
        still = "girando" not in foe.prompt
        return _made("object", foe.prompt, foe.size, foe.size, Direction.E if still else None).frames
    clips = ("idle", "walk", "attack", "hurt", "death", *(("shoot",) if foe.shoots else ()))
    return _cast(character_for(foe.prompt, foe.size, genre, clips), clips)


@lru_cache(maxsize=4)
def _stage(genre: str) -> tuple[dict[str, str], dict[str, Any]]:
    """Everything but the hero. It does not change, so it is drawn once."""
    level = LEVELS[genre]
    images: dict[str, str] = {}
    layers = _made("background", level.background, *VIEW).frames[:-1]  # the last joins them
    for i, layer in enumerate(layers):
        images[f"back{i}"] = _url(layer.image)
    ground = draw_ground(level)
    if ground is not None:
        images["ground"] = _url(ground)
    things = {
        "coin": _made("object", "moeda girando", 20, 20),
        "gem": _made("object", "gema azul girando", 24, 24),
        "heart": _made("object", "coracao pulsando", 24, 24),
        "burst": _made("vfx", "explosao", 72, 72), "spark": _made("vfx", "impacto", 48, 48),
        "shot": _made("vfx", "projetil amarelo", 24, 24), "laser": _made("vfx", "projetil azul", 28, 28),
        "bolt": _made("vfx", "projetil vermelho", 24, 24)}
    signs = "".join(level.rows)
    for name, sign, prompt, w, h in (
            ("spikes", "^", "espinhos", 32, 24), ("crate", "c", "caixa", 38, 40),
            ("decor", "t", *level.decor), ("flag", "F", "bandeira vermelha tremulando", 48, 72)):
        if sign in signs:
            things[name] = _made("object", prompt, w, h)
    foes = [{**vars(f), **_sheet(images, f"foe{n}", _foe_frames(f, genre))}
            for n, f in enumerate(level.foes)]
    boss = None
    if level.boss:
        boss = {**vars(level.boss), **_sheet(images, "boss", _foe_frames(level.boss, genre))}
    return images, {"level": level.data(), "view": VIEW, "layers": len(layers),
                    "things": {k: _sheet(images, k, v.frames) for k, v in things.items()},
                    "foes": foes, "boss": boss}


def saved_character(spec: CharacterSpec, level: Level) -> CharacterSpec:
    """The look of a saved character, drawn as pixel art at the size of this level."""
    out = character_for("", level.size, level.genre, level.clips)
    out.prompt, out.seed = spec.prompt, spec.seed
    out.appearance, out.body, out.palette = spec.appearance, spec.body, spec.palette
    out.equipment = spec.equipment.model_copy()
    if "shoot" in level.clips and out.equipment.weapon not in GUNS:  # nothing to shoot with
        out.equipment.weapon = "rifle"
    out.body_scale = fit_body_scale(out, [BUILTIN[c] for c in level.clips])
    return out


def level_page(genre: str, hero: str = "", spec: CharacterSpec | None = None) -> str:
    """A game in one HTML file. The hero comes from the text, or from a saved character."""
    level = LEVELS[genre]
    if level.mode == "fly":
        if spec is not None:
            raise ValueError("the hero of this level is a ship: describe it in the text")
        made = _made("object", hero or level.hero, level.size, level.size, Direction.E)
        if made.warnings:
            raise ValueError(made.warnings[0])
        frames, title = made.frames, hero or level.hero
    else:
        who = saved_character(spec, level) if spec else character_for(
            hero or level.hero, level.size, genre, level.clips)
        frames, title = _cast(who, level.clips), who.prompt or (spec.id if spec else "")
    images, stage = _stage(genre)
    images = dict(images)
    data = {**stage, "hero": {"title": title, **_sheet(images, "hero", frames)}, "images": images}
    return TEMPLATE.read_text("utf-8").replace(
        "/*DATA*/", canonical_json(data).replace("<", "\\u003c"), 1)
