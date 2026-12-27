"""Playable levels seen from the side: a hero, enemies, a boss, items, tiles and a background.

The plan is plain data drawn as text, so another engine can read it. ``level_page`` joins it with the
pictures in one web page that needs no server and no network.
"""

from __future__ import annotations

import base64
import io
import json
import math
import random
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from spriteforge.animation.armed import WAYS
from spriteforge.animation.poses import BUILTIN, fluid
from spriteforge.domain.base import canonical_json, slugify
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.genres import GENRES
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt, normalise
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.packing.atlas import SpriteFrame
from spriteforge.playthings import box, bubble, checkpoint, lift, lifts, spring
from spriteforge.render.character import fit_body_scale, render_character
from spriteforge.render.equipment import GUNS
from spriteforge.scenes import (
    FLIGHTS,
    LIGHT,
    SCENES,
    TRIMMINGS,
    find_flight,
    find_place,
    find_scene,
    find_way,
)
from spriteforge.standalone import StandaloneResult, render_standalone
from spriteforge.storage.images import Rgba, png_bytes
from spriteforge.tiles.autotile import MASK_TO_TILE, neighbour_mask

TILE = 32
VIEW = (448, 256)
ROWS = VIEW[1] // TILE
TEMPLATE = Path(__file__).parent / "api" / "static" / "level.html"
GUIDE = TEMPLATE.with_name("level-pack.md")
Mode = Literal["jump", "run", "fly"]
Behaviour = Literal["walk", "fly", "still"]

# What each sign of a plan means. Digits are enemies, in the order of ``Level.foes``.
SIGNS = {"#": "ground", "c": "crate", "^": "spikes", "o": "coin", "g": "gem", "h": "heart", "t": "decor",
         "F": "flag", "B": "boss", "@": "start", "s": "spring", "m": "lift", "v": "lift",
         "?": "coin_box", "!": "heart_box", "k": "checkpoint",
         "w": "power", "u": "shield", "a": "magnet"}


@dataclass(frozen=True)
class Foe:
    prompt: str
    does: Behaviour
    size: int = 64
    life: int = 1
    shoots: bool = False
    spiked: bool = False  # jumping on it hurts the hero
    fast: bool = False  # flies straight at the hero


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
            "boss": vars(self.boss) if self.boss else None, "scenery": self.scenery(),
            "lifts": lifts(self.rows, TILE)}

    def scenery(self) -> list[dict[str, Any]]:
        """Where the trimmings of the place lie: on free ground, never at the edge of a hole."""
        things = TRIMMINGS.get(self.background, ())
        if not things:
            return []
        rows, out = self.rows, []
        rng = random.Random(f"{self.background} {len(rows[0])}")
        bag: list[int] = []
        taken = [-9] * ROWS
        for x in range(1, len(rows[0]) - 1):
            for y in range(1, ROWS):
                free = all(rows[y][i] == "#" and rows[y - 1][i] not in "#^tcFB@skmv"
                           for i in (x - 1, x, x + 1))
                hidden = any(rows[i][x] in "oghwua" for i in range(max(y - 2, 0), y))  # behind a coin
                if not free or hidden or x - taken[y] < 3 or rng.random() > 0.5:
                    continue
                if not bag:
                    bag = rng.sample(range(len(things)), len(things))
                out.append({"thing": f"trim{bag.pop()}", "x": x * TILE + rng.randrange(8, TILE - 7),
                            "y": y * TILE})
                taken[y] = x
        return out


_MEADOW = (
    "                ",
    "                ",
    "          ooo   ",
    "    ??   #####  ",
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
    "1  t  0      1    h ",
    "########   #########",
    "########   #########")
_STAIRS = (
    "                    ",
    "              o     ",
    "             ###    ",
    "        oo          ",
    "       ####     2   ",
    "  0  t          1   ",
    "############  ######",
    "############  ######")
_WALL = (
    "                    ",
    "                    ",
    "         g          ",
    "    3               ",
    "        ###    o    ",
    "  1     ###  ^^   0 ",
    "####################",
    "####################")
_BRIDGE = (  # a hole that only the lift crosses
    "                        ",
    "                        ",
    "         ooooo          ",
    "                        ",
    "                        ",
    "  k        m         1  ",
    "######          ########",
    "######          ########")
_SPRINGS = (
    "                    ",
    "         ogo        ",
    "        #####       ",
    "   ?!?              ",
    "                    ",
    "  0    s      1   2 ",
    "####################",
    "####################")
_TOWER = (
    "                    ",
    "           ooo      ",
    "           ####     ",
    "                 3  ",
    "    o               ",
    " 2     v      ^^  0 ",
    "#####     ##########",
    "#####     ##########")
_THRONE = (
    "                        ",
    "                        ",
    "                        ",
    "    o              o    ",
    "   ###            ###   ",
    "hkt             B     F ",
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
    "  u         oo          ",
    "           ####         ",
    "      1                 ",
    "  c        ^^^^   0     ",
    "########################",
    "########################")
_BOUNCE = (  # the magnet, and a spring that throws the runner up to the coins
    "                        ",
    "         ooo            ",
    "        o   o     oo    ",
    "             o   o  o   ",
    "                        ",
    "  a    s ^^           t ",
    "########################",
    "########################")
_SPACE = (
    "                                                                                    ",
    "              0           2     3         0       3     4      0   3                ",
    "                   o             u 0                 0      3           h           ",
    "          0         o     3    o        1    4   o       1     0     3              ",
    " @           w     o            o  0            w  o  0      4                  B   ",
    "              0            1   o        0       3     3     0      1  u             ",
    "                      3           4        0               2       3                ",
    "                                                                                    ")

# What fills the middle of a level when another seed asks for another way through it.
_POOLS = {"plataforma": (_PITS, _THORNS, _CAVES, _STAIRS, _WALL, _BRIDGE, _SPRINGS, _TOWER),
          "tiro": (_STREET, _ROOFS, _NEST, _BRIDGE),
          "corrida_infinita": (_HURDLES, _LEAPS, _BOUNCE, _FLOCK)}
_JUMPER = ("idle", "run", "jump", "fall", "double_jump", "attack", "combo_1", "combo_2", "combo_3",
           "air_attack", "hurt", "death", "victory")
_SOLDIER = ("idle", "run", "jump", "fall", "shoot", "run_shoot", "jump_shoot", "crouch_shoot",
            "shoot_up", "hurt", "death", "victory")
_RUNNER = ("idle", "run", "jump", "fall", "double_jump", "slide", "hurt", "death")

LEVELS: dict[str, Level] = {level.genre: level for level in (
    Level("plataforma", "Reino dos cogumelos", "jump", GENRES["plataforma"].example, 64, _JUMPER,
          "floresta", "grama sobre terra", (_MEADOW, _PITS, _SPRINGS, _THORNS, _BRIDGE, _CAVES, _TOWER,
                                         _THRONE), (
              Foe("cogumelo", "walk"), Foe("tartaruga", "walk", 56, 2, spiked=True),
              Foe("slime verde", "walk", 56), Foe("morcego", "fly", 56)),
          Foe("rei cogumelo", "walk", 128, 21)),
    Level("tiro", "Cidade sitiada", "jump", GENRES["tiro"].example, 96, _SOLDIER,
          "cidade", "tijolo", (_STREET, _ROOFS, _NEST, _BRIDGE, _ROOFS, _NEST, _THRONE), (
              Foe("torreta", "still", 56, 3, shoots=True), Foe("zumbi sem arma", "walk", 80, 3),
              Foe("drone vermelho", "fly", 56, 2, shoots=True)),
          Foe("mecha verde", "walk", 160, 30, shoots=True), ("barril", 36, 40)),
    Level("corrida_infinita", "Corrida no pôr do sol", "run", GENRES["corrida_infinita"].example, 64,
          _RUNNER, "por do sol", "pedra",
          (_START_RUN, _HURDLES, _BOUNCE, _LEAPS, _FLOCK, _HURDLES, _LEAPS), (
              Foe("ouriço", "walk", 56, spiked=True), Foe("morcego", "fly", 56),
              Foe("drone vermelho", "fly", 48)), decor=("arvore seca", 72, 80)),
    Level("nave_lateral", "Cinturão de asteroides", "fly", "nave espacial azul", 64, (),
          "espaço", "", (_SPACE,), (
              Foe("nave espacial vermelha", "fly", 56, 2, shoots=True),
              Foe("ovni verde", "fly", 56, 3, shoots=True), Foe("drone", "fly", 56, 2),
              Foe("asteroide girando", "fly", 40, 3), Foe("missil", "fly", 36, fast=True)),
          Foe("encouraçado espacial", "fly", 160, 75, shoots=True)),
)}


def catalogue() -> dict[str, list[dict[str, Any]]]:
    """What a menu offers: the games with a level, and the places: on the ground and in the air."""
    return {"games": [{"genre": n, "title": GENRES[n].title, "scenes": v.mode != "fly",
                       "boss": v.boss is not None}
                      for n, v in LEVELS.items()] + [
                {"genre": "rpg_turnos", "title": GENRES["rpg_turnos"].title, "scenes": True,
                 "boss": True}],
            "scenes": [{"name": s.name, "label": s.label} for s in SCENES.values()],
            "flights": [{"name": f.name, "label": f.label} for f in FLIGHTS.values()]}


def _mirrored(section: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(row[::-1] for row in section)


def _another_way(level: Level, seed: int) -> tuple[tuple[str, ...], ...]:
    """The same number of sections in another order, some of them turned around."""
    rng = random.Random(seed)
    if level.mode == "fly":  # the waves between the empty start and the boss
        rows = level.rows
        waves = [tuple(row[x:x + 11] for row in rows) for x in range(8, 74, 11)]
        rng.shuffle(waves)
        flipped = [wave if rng.random() < 0.5 else (wave[0], *wave[:0:-1]) for wave in waves]
        return (tuple(row[:8] for row in rows), *flipped, tuple(row[74:] for row in rows))
    last = 1 if level.boss else 0
    middle = len(level.sections) - 1 - last
    pool: list[tuple[str, ...]] = []
    while len(pool) < middle:
        more = list(_POOLS[level.genre])
        rng.shuffle(more)
        if pool and more[0] is pool[-1]:
            more.reverse()
        pool += more
    chosen = [s if rng.random() < 0.5 else _mirrored(s) for s in pool[:middle]]
    return (level.sections[0], *chosen, *level.sections[len(level.sections) - last:])


FLYERS = {"ghost", "bat", "eye", "drone", "fish", "owl", "eagle", "phoenix", "bee", "toucan",
          "dragonfly", "jellyfish", "dolphin", "whale", "seahorse", "helicopter",
          "banshee", "wraith", "grimoire", "living_blade", "eel"}
_GUNNERS = {"drone", "helicopter", "tank", "spiderbot"}
_SPIKED = r"ourico|porco.espinho|espinh|tartaruga|hedgehog|turtle|spik"
_ARMED = r"\b(?:naves?|ovnis?|avia?o|avioes|submarinos?|helicopteros?|ufo|ship|plane|submarine)\b"
_FAST = r"\b(?:missil|misseis|torpedos?|foguetes?|missiles?|rockets?)\b"
MAX_FOES = 6


def listed(text: str) -> list[str]:
    """The enemies of a list. "lobo e corvo" are two; "ninja com espada e escudo" is one."""
    out: list[str] = []
    for part in re.split(r"[,;\n]+", text):
        pair = re.split(r"\s+(?:e|and)\s+", part.strip())
        beasts = [design_from_prompt(p, 1).appearance.rig != "humanoid" for p in pair]
        out += pair if any(beasts) else [part.strip()]
    return list(dict.fromkeys(p for p in out if p))


def _foe_from(prompt: str, level: Level) -> Foe:
    """How an enemy behaves follows from what it is."""
    design = design_from_prompt(prompt, 1)
    look, armed = design.appearance, design.equipment.weapon in GUNS
    if level.mode == "fly":
        if design.unmatched and (made := draw_thing("object", prompt, 36, 36, Direction.E)).warnings:
            raise ValueError(made.warnings[0])
        words = normalise(prompt)
        return Foe(prompt, "fly", 56 if design.unmatched else 72, 2,
                   shoots=armed or bool(re.search(_ARMED, words)),
                   fast=bool(re.search(_FAST, words)))
    if design.unmatched:
        raise ValueError(f"não conheço o inimigo {prompt!r}")
    shooter = level.genre == "tiro"
    if look.rig == "turret":
        return Foe(prompt, "still", 56, 3, shoots=True)
    if look.rig in FLYERS or look.wings != "none":
        armed = armed or (shooter and look.rig in _GUNNERS)
        return Foe(prompt, "fly", 56, 2 if shooter else 1, shoots=armed)
    armed = armed or (shooter and look.rig in _GUNNERS)
    spiked = bool(re.search(_SPIKED, normalise(prompt)))
    size = 56 if look.rig != "humanoid" else 80 if shooter else 64
    return Foe(prompt, "walk", size, 3 if shooter else 2 if spiked else 1, shoots=armed, spiked=spiked)


def _with_foes(level: Level, text: str) -> Level:
    """The same level with other enemies: those that fly take the places in the air."""
    asked = listed(text)
    if not asked:
        return level
    if len(asked) > MAX_FOES:
        raise ValueError(f"cabem até {MAX_FOES} tipos de inimigo numa fase")
    foes = tuple(_foe_from(p, level) for p in asked)
    air = [n for n, f in enumerate(foes) if f.does == "fly"]
    land = [n for n, f in enumerate(foes) if f.does != "fly"]
    rows = [list(row) for row in level.rows]
    turn = {"air": 0, "land": 0}
    for x in range(len(rows[0])):
        for y in range(ROWS):
            if not rows[y][x].isdigit():
                continue
            above = level.foes[int(rows[y][x])].does == "fly"
            rows[y][x] = " "
            if above and not air:
                continue  # nobody to be up there
            if not above and not land:  # one that flies waits higher than one that walks
                y -= next((up for up in (2, 1) if y >= up and rows[y - up][x] == " "), 0)
            kind = "air" if above or not land else "land"
            who = air if kind == "air" else land
            rows[y][x] = str(who[turn[kind] % len(who)])
            turn[kind] += 1
    return replace(level, foes=foes, sections=(tuple("".join(row) for row in rows),))


def plan_level(genre: str, scene: str = "", seed: int = 1, foes: str = "", boss: str = "") -> Level:
    """The level of a kind of game, in the place asked for. Seed 1 is the one drawn by hand.

    ``foes`` lists other enemies ("lobo, corvo") and ``boss`` describes another boss.
    """
    level = _with_foes(_in_place(genre, scene, seed), foes)
    if not boss.strip():
        return level
    if level.boss is None:
        raise ValueError("esta fase não tem chefe")
    if design_from_prompt(boss, 1).unmatched:
        raise ValueError(f"não conheço o chefe {boss!r}")
    return replace(level, boss=replace(level.boss, prompt=boss.strip()))


def _made(prompt: str) -> bool:
    """An object, such as a ship. Animals are drawn with more room around them."""
    return design_from_prompt(prompt, 1).unmatched


def _in_place(genre: str, scene: str, seed: int) -> Level:
    level = LEVELS[genre]
    if seed != 1:
        level = replace(level, sections=_another_way(level, seed))
    if not scene:
        return level
    if level.mode == "fly":
        way = find_way(scene)
        if level.boss is None or way.background == level.background:
            return level
        cast = (*way.shooters, way.swarm, way.drifter, way.fast)
        return replace(level, title=way.title, background=way.background, hero=way.hero,
                       foes=tuple(replace(f, prompt=p, size=f.size if _made(p) else 72)
                                  for f, p in zip(level.foes, cast, strict=True)),
                       boss=replace(level.boss, prompt=way.boss))
    place = find_place(scene)
    foes, boss, kind = level.foes, level.boss, {"jump": "Reino", "run": "Corrida"}[level.mode]
    if genre == "plataforma":
        people = {"zumbi sem arma": 64}
        foes = (Foe(place.walker, "walk", people.get(place.walker, 56)),
                Foe(place.spiked, "walk", 56, 2, spiked=True), Foe(place.slow, "walk", 56),
                Foe(place.flyer, "fly", 56))
        boss = Foe(place.boss, "walk", 128, 21)
    elif genre == "tiro":
        kind = "Combate"
        foes = (foes[0], replace(foes[1], prompt=place.soldier), foes[2])
    else:
        foes = (Foe(place.spiked, "walk", 56, spiked=True), Foe(place.flyer, "fly", 56), foes[2])
    title = f"{kind} {place.title}" if kind == "Reino" else f"{kind} {'n' + place.title[1:]}"
    return replace(level, title=title, background=place.background, ground=place.ground,
                   decor=place.decor, foes=foes, boss=boss)


def draw_thing(
    task: str, prompt: str, w: int, h: int, facing: Direction | None = None
) -> StandaloneResult:
    return render_standalone(GenerationRequest(
        task=task, prompt=prompt, width=w, height=h, view="side", style="pixel_art",  # type: ignore[arg-type]
        backend="procedural", seed=1, directions=[facing] if facing else None), 1, None)


def draw_ground(level: Level) -> Rgba | None:
    """All the ground of the level in one picture, with the right tile for every edge."""
    solid = level.cells("#")
    if not solid.any():
        return None
    tiles = [f.image for f in draw_thing("tileset", level.ground, TILE, TILE).frames]
    around = np.pad(solid, ((0, 1), (1, 1)), mode="edge")  # the ground goes on past the border
    out = np.zeros((ROWS * TILE, solid.shape[1] * TILE, 4), dtype=np.uint8)
    for y, x in zip(*np.nonzero(solid), strict=True):
        tile = tiles[MASK_TO_TILE[neighbour_mask(around, int(y), int(x) + 1)]]
        out[y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE] = tile
    if level.background in LIGHT:
        out[..., :3] = np.rint(out[..., :3] * np.array(LIGHT[level.background])).astype(np.uint8)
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
    spec.body_scale = fit_body_scale(spec, [fluid(BUILTIN[c]) for c in clips])
    return spec


def draw_cast(spec: CharacterSpec, clips: tuple[str, ...]) -> list[SpriteFrame]:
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


def data_url(image: Rgba) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(image)).decode("ascii")


def sheet(images: dict[str, str], name: str, frames: list[SpriteFrame]) -> dict[str, Any]:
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
    images[name] = data_url(grid)
    y, x = np.nonzero(frames[0].image[..., 3])
    px, py = frames[0].pivot
    return {"image": name, "w": w, "h": h, "px": round(px), "py": round(py), "clips": clips,
            "body": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]}


def _set_back(image: Rgba, behind: Rgba) -> Rgba:
    """A little of the colour of the background, so that enemies stand out from what is for show."""
    air = behind[behind[..., 3] > 0][:, :3].mean(axis=0)
    out = image.copy()
    out[..., :3] = np.rint(image[..., :3] * 0.74 + air * 0.26)
    out[image[..., 3] == 0] = 0
    return out


def _foe_frames(foe: Foe, genre: str) -> list[SpriteFrame]:
    thing = foe.does == "fly" and genre == "nave_lateral" and design_from_prompt(foe.prompt, 1).unmatched
    if thing:
        facing = None if "girando" in foe.prompt else Direction.E
        return draw_thing("object", foe.prompt, foe.size, foe.size, facing).frames
    clips = ("idle", "walk", "attack", "hurt", "death", *(("shoot",) if foe.shoots else ()))
    return draw_cast(character_for(foe.prompt, foe.size, genre, clips), clips)


@lru_cache(maxsize=8)
def _stage(level: Level) -> tuple[dict[str, str], dict[str, Any]]:
    """Everything but the hero. It does not change, so it is drawn once."""
    genre = level.genre
    images: dict[str, str] = {}
    layers = draw_thing("background", level.background, *VIEW).frames[:-1]  # the last joins them
    for i, layer in enumerate(layers):
        images[f"back{i}"] = data_url(layer.image)
    ground = draw_ground(level)
    if ground is not None:
        images["ground"] = data_url(ground)
    things = {
        "coin": draw_thing("object", "moeda girando", 20, 20),
        "gem": draw_thing("object", "gema azul girando", 24, 24),
        "heart": draw_thing("object", "coracao pulsando", 24, 24),
        "burst": draw_thing("vfx", "explosao", 72, 72), "spark": draw_thing("vfx", "impacto", 48, 48),
        "shot": draw_thing("vfx", "projetil amarelo", 24, 24),
        "laser": draw_thing("vfx", "projetil azul", 28, 28),
        "bolt": draw_thing("vfx", "projetil vermelho", 24, 24)}
    signs = "".join(level.rows)
    for name, sign, prompt, w, h in (
            ("spikes", "^", "espinhos", 32, 24), ("crate", "c", "caixa", 38, 40),
            ("decor", "t", *level.decor), ("flag", "F", "bandeira vermelha tremulando", 48, 72),
            ("power", "w", "bateria", 26, 28), ("shield", "u", "escudo azul", 28, 28),
            ("magnet", "a", "imã", 28, 28)):
        if sign in signs:
            things[name] = draw_thing("object", prompt, w, h)
    moving: dict[str, tuple[str, Callable[[], list[SpriteFrame]]]] = {
        "spring": ("s", lambda: spring(draw_thing)), "box": ("?!", lambda: box(TILE)),
        "lift": ("mv", lambda: lift(TILE, steel=genre == "tiro")),
        "bubble": ("u", lambda: bubble(64)), "checkpoint": ("k", lambda: checkpoint(draw_thing))}
    parts = {name: make() for name, (marks, make) in moving.items() if any(m in signs for m in marks)}
    for n, (prompt, w, h) in enumerate(TRIMMINGS.get(level.background, ())):
        things[f"trim{n}"] = draw_thing("object", prompt, w, h)
        for frame in things[f"trim{n}"].frames:
            frame.image = _set_back(frame.image, layers[-1].image)
    foes = [{**vars(f), **sheet(images, f"foe{n}", _foe_frames(f, genre))}
            for n, f in enumerate(level.foes)]
    boss = None
    if level.boss:
        boss = {**vars(level.boss), **sheet(images, "boss", _foe_frames(level.boss, genre))}
    return images, {"level": level.data(), "view": VIEW, "layers": len(layers),
                    "things": {k: sheet(images, k, v) for k, v in
                               ({k: v.frames for k, v in things.items()} | parts).items()},
                    "foes": foes, "boss": boss}


def saved_character(spec: CharacterSpec, size: int, genre: str, clips: tuple[str, ...]) -> CharacterSpec:
    """The look of a saved character, drawn as pixel art at the size of this game."""
    out = character_for("", size, genre, clips)
    out.prompt, out.seed = spec.prompt, spec.seed
    out.appearance, out.body, out.palette = spec.appearance, spec.body, spec.palette
    out.equipment = spec.equipment.model_copy()
    if "shoot" in clips and out.equipment.weapon not in GUNS:  # nothing to shoot with
        out.equipment.weapon = "rifle"
    out.body_scale = fit_body_scale(out, [fluid(BUILTIN[c]) for c in clips])
    return out


THROWN = {"bow": "arrow", "gun": "shot", "spell": "laser"}  # what leaves the weapon with every blow
OWN_SHOT = {"crossbow": "arrow", "slingshot": "shot"}
# The ball of a staff with a power, by the colour of that power in ``looks.ENCHANTED``.
POWERS = {"#ff8a2e": "de fogo", "#8fe0ff": "de gelo", "#ffe84a": "amarelo", "#8fdc3a": "de veneno",
          "#a06bff": "roxo", "#e0304a": "vermelho", "#fff0a0": "amarelo", "#c9a0ff": "lilas"}
_ARROW = ("rr...............", ".rrr.........mm..", "wwwwwwwwwwwwwwmmm", ".rrr.........mm..",
          "rr...............")


def _arrow() -> SpriteFrame:
    colours = {"r": (216, 74, 62), "w": (158, 104, 62), "m": (214, 224, 238)}
    image = np.zeros((len(_ARROW) + 2, len(_ARROW[0]) + 2, 4), dtype=np.uint8)
    for y, row in enumerate(_ARROW, 1):
        for x, mark in enumerate(row, 1):
            if mark in colours:
                image[y, x] = (*colours[mark], 255)
    drawn = image[..., 3] > 0
    around = np.logical_or.reduce([np.roll(drawn, step, axis) for step in (-1, 1) for axis in (0, 1)])
    image[around & ~drawn] = (42, 30, 48, 255)
    return SpriteFrame("arrow", image, (image.shape[1] / 2, image.shape[0] / 2))


def level_data(
    genre: str, hero: str = "", spec: CharacterSpec | None = None, scene: str = "", seed: int = 1,
    foes: str = "", boss: str = "",
) -> dict[str, Any]:
    """The plan of a level with everything drawn. The hero comes from the text or a saved character.

    The place comes from ``scene``, or from the text of the hero: "raposa ninja no deserto".
    """
    if not scene:
        scene = (find_flight if LEVELS[genre].mode == "fly" else find_scene)(hero)
    level = plan_level(genre, scene, seed, foes, boss)
    if level.mode == "fly":
        if spec is not None:
            raise ValueError("the hero of this level is a ship: describe it in the text")
        made = draw_thing("object", hero or level.hero, level.size, level.size, Direction.E)
        if made.warnings:
            raise ValueError(made.warnings[0])
        frames, title = made.frames, hero or level.hero
    else:
        who = saved_character(spec, level.size, genre, level.clips) if spec else character_for(
            hero or level.hero, level.size, genre, level.clips)
        frames, title = draw_cast(who, level.clips), who.prompt or (spec.id if spec else "")
    images, stage = _stage(level)
    images = dict(images)
    shown = {"title": title, **sheet(images, "hero", frames)}
    if level.mode == "jump" and "attack" in level.clips:
        weapon, colour = who.equipment.weapon, who.appearance.materials.get("enchant", "")
        thrown = OWN_SHOT.get(weapon) or THROWN.get(WAYS.get(weapon, ""), "")
        more = {}
        if thrown == "arrow":
            more = {thrown: sheet(images, thrown, [_arrow()])}
        elif thrown == "laser" and "enchanted" in who.appearance.extras:  # a staff of fire throws fire
            thrown = "power"
            ball = draw_thing("vfx", f"projetil {POWERS.get(colour, 'amarelo')}", 28, 28)
            more = {thrown: sheet(images, thrown, ball.frames)}
        shown["throws"], stage = thrown, {**stage, "things": {**stage["things"], **more}}
    return {**stage, "hero": shown, "images": images}


def _page(data: dict[str, Any]) -> str:
    return TEMPLATE.read_text("utf-8").replace(
        "/*DATA*/", canonical_json(data).replace("<", "\\u003c"), 1)


def level_page(
    genre: str, hero: str = "", spec: CharacterSpec | None = None, scene: str = "", seed: int = 1,
    foes: str = "", boss: str = "",
) -> str:
    """A game in one HTML file, see ``level_data``."""
    return _page(level_data(genre, hero, spec, scene, seed, foes, boss))


def solids(rows: list[str]) -> list[list[int]]:
    """The ground as few rectangles, ``[x, y, width, height]`` in pixels."""
    done: list[list[int]] = []
    open_: dict[tuple[int, int], list[int]] = {}  # those that reach the row above, by column and width
    for y, row in enumerate(rows):
        now: dict[tuple[int, int], list[int]] = {}
        for run in re.finditer("#+", row):
            key = (run.start(), run.end() - run.start())
            box = open_.get(key) or [key[0] * TILE, y * TILE, key[1] * TILE, 0]
            if key not in open_:
                done.append(box)
            box[3] += TILE
            now[key] = box
        open_ = now
    return done


def placed(rows: list[str]) -> list[dict[str, Any]]:
    """What stands in the level: the point where each thing touches the bottom of its cell."""
    out = []
    paths = iter(lifts(rows, TILE))  # in the same order as here
    for x in range(len(rows[0])):
        for y, row in enumerate(rows):
            sign = row[x]
            if sign in " #":
                continue
            what: dict[str, Any] = {"kind": "foe", "foe": int(sign)} if sign.isdigit() else {
                "kind": SIGNS[sign]}
            out.append({**what, "x": x * TILE + TILE // 2, "y": (y + 1) * TILE,
                        **(next(paths) if sign in "mv" else {})})
    return out


def level_pack(
    genre: str, hero: str = "", spec: CharacterSpec | None = None, scene: str = "", seed: int = 1,
    foes: str = "", boss: str = "",
) -> bytes:
    """The level as a ZIP for a game engine: ``level.json``, one PNG for each image, and the page."""
    data = level_data(genre, hero, spec, scene, seed, foes, boss)
    rows = data["level"]["cells"]
    plan = {**data, "schema": "eden/level-pack@1", "solids": solids(rows), "objects": placed(rows)}
    return zipped("level.json", plan, GUIDE, _page(data))


def zipped(name: str, plan: dict[str, Any], guide: Path, page: str) -> bytes:
    """A plan and its pictures as files, with the guide of the format and the page to play."""
    files = {f"images/{image}.png": base64.b64decode(url.partition(",")[2])
             for image, url in plan["images"].items()}
    plan = {**plan, "images": {image: f"images/{image}.png" for image in plan["images"]}}
    files[name] = json.dumps(plan, ensure_ascii=False, indent=1).encode()
    files["LEIA-ME.md"] = guide.read_bytes()
    files["jogar.html"] = page.encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as pack:
        for path in sorted(files):
            info = zipfile.ZipInfo(path, (1980, 1, 1, 0, 0, 0))  # equal content, equal file
            info.compress_type = zipfile.ZIP_DEFLATED
            pack.writestr(info, files[path])
    return out.getvalue()
