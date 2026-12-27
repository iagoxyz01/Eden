"""A turn-based battle in pixel art, seen from the side: a party of three, two waves and a boss.

The plan holds the numbers and the texts of the fight, so another engine can read it. ``battle_page``
joins it with the pictures in one web page that needs no server and no network.
"""

from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from spriteforge.domain.base import canonical_json
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.genres import GENRES
from spriteforge.domain.prompt import design_from_prompt, normalise
from spriteforge.level import (
    FLYERS,
    MAX_FOES,
    VIEW,
    character_for,
    data_url,
    draw_cast,
    draw_thing,
    listed,
    saved_character,
    sheet,
    zipped,
)
from spriteforge.render.equipment import GUNS
from spriteforge.scenes import SCENES, find_place, find_scene
from spriteforge.storage.images import Rgba
from spriteforge.tiles.seamless import material_texture

GENRE = "rpg_turnos"
TEMPLATE = Path(__file__).parent / "api" / "static" / "battle.html"
GUIDE = TEMPLATE.with_name("battle-pack.md")
SIZE = 96
FLOOR = 112  # height of the floor in the picture
PARTY = 3
POTIONS = 3
Job = Literal["fighter", "mage", "healer", "archer"]
Aim = Literal["foe", "foes", "ally", "party"]
Element = Literal["", "fogo", "gelo", "raio"]


@dataclass(frozen=True)
class Skill:
    name: str
    aim: Aim
    cost: int
    force: float  # times the power, or the magic for a spell
    effect: str  # the picture over who receives it
    clip: str = "cast"
    element: Element = ""

    @property
    def spell(self) -> bool:
        return self.clip == "cast"


@dataclass(frozen=True)
class Stats:
    health: int
    mana: int
    power: int
    magic: int
    speed: int


_JOBS: dict[Job, tuple[Stats, tuple[Skill, ...]]] = {
    "fighter": (Stats(130, 24, 20, 6, 10), (
        Skill("Golpe forte", "foe", 6, 1.9, "corte", "combo_3"),
        Skill("Corte giratório", "foes", 9, 1.0, "corte", "combo_3"))),
    "mage": (Stats(85, 60, 9, 22, 9), (
        Skill("Fogo", "foe", 6, 1.5, "fogo", element="fogo"),
        Skill("Gelo", "foe", 6, 1.5, "gelo", element="gelo"),
        Skill("Tempestade", "foes", 14, 1.1, "raio", element="raio"))),
    "healer": (Stats(100, 56, 11, 17, 8), (
        Skill("Cura", "ally", 6, 2.6, "cura"),
        Skill("Cura do grupo", "party", 14, 1.7, "cura"),
        Skill("Raio", "foe", 6, 1.3, "raio", element="raio"))),
    "archer": (Stats(100, 30, 17, 10, 13), (
        Skill("Tiro certeiro", "foe", 5, 1.8, "impacto", "attack"),
        Skill("Chuva de flechas", "foes", 10, 1.0, "impacto", "attack"))),
}
_HEALER = r"clerig|curandeir|sacerdot|druid|fada|medic|anjo|healer|priest|cleric|fairy"
_MAGE = r"\bmag[oa]\b|brux|feitic|arcan|necromant|wizard|witch|mage\b|sorcer"
_FRIENDS: dict[Job, str] = {
    "fighter": "cavaleiro com armadura azul, espada e escudo",
    "healer": "clériga de vestido branco e cabelo loiro com cajado",
    "mage": "maga de chapéu roxo com cajado"}
# What hurts an enemy more, from its description.
_WEAK: tuple[tuple[Element, str], ...] = (
    ("fogo", r"gelo|neve|pinguim|branc|mumia|zumbi|planta|cogumelo|aranha|arvore|ice|snow"),
    ("gelo", r"fogo|vulc|vermelh|lava|cobra|escorpi|slime verde|fire|red"),
    ("raio", r"robo|drone|mecha|peixe|caranguejo|tartaruga|morcego|agua|azul|armadura|fantasma|"
             r"corvo|voador"))
_CLIPS = ("idle", "walk", "attack", "combo_3", "cast", "block", "drink", "hurt", "death", "victory")
_FOE_CLIPS = ("idle", "walk", "attack", "hurt", "death")
_EFFECTS = ("fogo", "gelo", "raio", "cura", "corte", "impacto")
_FLOORS = {"floresta": "grass", "deserto": "sand", "neve": "snow", "caverna": "gloom", "vulcao": "mud",
           "noite": "grass", "cidade": "asphalt", "praia": "sand", "pantano": "mud", "castelo": "stone",
           "cemiterio": "grass", "selva": "grass", "fabrica": "metal", "nuvens": "cloud",
           "outono": "leaves"}
_LIGHT = {"noite": (0.42, 0.50, 0.85), "caverna": (0.8, 0.8, 0.9), "vulcao": (0.95, 0.62, 0.62),
          "cidade": (0.85, 0.75, 1.0), "cemiterio": (0.52, 0.48, 0.85), "pantano": (0.85, 0.92, 0.85),
          "fabrica": (0.95, 0.85, 0.85)}


@dataclass(frozen=True)
class Fighter:
    name: str
    prompt: str
    size: int
    stats: Stats
    weak: Element = ""
    flies: bool = False
    shoots: bool = False
    skills: tuple[Skill, ...] = ()


@dataclass(frozen=True)
class Battle:
    title: str
    scene: str
    party: tuple[Fighter, ...]
    foes: tuple[Fighter, ...]
    boss: Fighter
    waves: tuple[tuple[int, ...], ...]  # numbers of ``foes``; the boss comes after the last

    def data(self) -> dict[str, Any]:
        """The plan without pictures, for an engine that uses its own."""
        return {"schema": "eden/battle@1", "genre": GENRE, "potions": POTIONS, **asdict(self)}


def _name(prompt: str) -> str:
    """The first words, without the clothes: "Mago ancião", "Golem de gelo"."""
    cut = r"\s+(?:de(?! gelo| pedra| fogo| lava| ferro| metal)|com|na|no|do|da|sem|with|in)\s+|,"
    short = re.split(cut, prompt.strip(), maxsplit=1)[0]
    words = " ".join(short.split()[:3])[:24]
    return words[:1].upper() + words[1:]


def _job(prompt: str, weapon: str) -> Job:
    text = normalise(prompt)
    if re.search(_HEALER, text):
        return "healer"
    if weapon in ("staff", "wand") or re.search(_MAGE, text):
        return "mage"
    return "archer" if weapon == "bow" or weapon in GUNS else "fighter"


def _member(prompt: str, weapon: str | None = None) -> tuple[Job, Fighter]:
    weapon = design_from_prompt(prompt, 1).equipment.weapon if weapon is None else weapon
    job = _job(prompt, weapon)
    stats, skills = _JOBS[job]
    return job, Fighter(_name(prompt) or "Herói", prompt, SIZE, stats, shoots=job == "archer",
                        skills=skills)


def _foe(prompt: str, boss: bool = False) -> Fighter:
    design = design_from_prompt(prompt, 1)
    if design.unmatched:
        raise ValueError(f"não conheço o {'chefe' if boss else 'inimigo'} {prompt!r}")
    person = design.appearance.rig == "humanoid"
    flies = design.appearance.rig in FLYERS
    weak: Element = ""
    for element, words in reversed(_WEAK):
        if re.search(words, normalise(prompt)):
            weak = element
    stats = Stats(640, 0, 30, 0, 10) if boss else Stats(78, 0, 20, 0, 9) if person else Stats(
        50, 0, 16, 0, 12) if flies else Stats(66, 0, 17, 0, 7)
    return Fighter(_name(prompt), prompt, 160 if boss else SIZE if person else 80, stats, weak, flies,
                   design.equipment.weapon in GUNS or design.equipment.weapon == "bow")


def plan_battle(
    hero: str = "", scene: str = "", seed: int = 1, foes: str = "", boss: str = "",
    weapon: str | None = None,
) -> Battle:
    """The battle that the texts ask for. ``hero`` can name up to three, with ";" between them.

    ``weapon`` is the one of a saved character, which goes before what its text says.
    """
    asked = [p.strip() for p in re.split(r"[;\n]+", hero) if p.strip()] or [GENRES[GENRE].example]
    if len(asked) > PARTY:
        raise ValueError(f"o grupo tem até {PARTY} personagens")
    place = find_place(scene or find_scene(hero) or "floresta")
    team = [_member(p, weapon if n == 0 else None) for n, p in enumerate(asked)]
    for job, prompt in _FRIENDS.items():
        if len(team) < PARTY and job not in [j for j, _ in team]:
            team.append(_member(prompt))
    names = listed(foes) or list(dict.fromkeys(
        (place.walker, place.spiked, place.slow, place.flyer, place.soldier)))
    if len(names) > MAX_FOES:
        raise ValueError(f"cabem até {MAX_FOES} tipos de inimigo numa batalha")
    kinds = tuple(_foe(p) for p in names)
    order = list(range(len(kinds)))
    if seed != 1:
        random.Random(seed).shuffle(order)
    turns = [order[n % len(order)] for n in range(max(7, len(order)))]
    return Battle(f"Batalha {'n' + place.title[1:]}", place.name, tuple(f for _, f in team), kinds,
                  _foe(boss.strip() or place.boss, boss=True),
                  (tuple(turns[:3]), tuple(turns[3:7])))


def draw_floor(scene: str) -> Rgba:
    """The ground where they stand, as wide as the view. It repeats sideways."""
    tile = material_texture(_FLOORS[scene], 64, 1).astype(np.float64)
    across = np.tile(tile, (FLOOR // 64 + 1, VIEW[0] // 64, 1))[:FLOOR]
    x = np.arange(VIEW[0]) * 2 * np.pi / VIEW[0]
    edge = np.rint(5 + 2 * np.sin(5 * x) + 1.5 * np.sin(13 * x + 1) + np.sin(37 * x)).astype(int)
    rows = np.arange(FLOOR)[:, None]
    shade = np.where(rows < edge + 3, 0.62, np.where(rows < edge + 14, 0.86, 1.0))[..., None]
    out = np.zeros((FLOOR, VIEW[0], 4), dtype=np.uint8)
    out[..., :3] = np.rint(across * shade * np.array(_LIGHT.get(scene, (1.0, 1.0, 1.0))))
    out[..., 3] = np.where(rows >= edge, 255, 0)
    return out


@lru_cache(maxsize=48)
def _drawn(prompt: str, size: int, clips: tuple[str, ...]) -> tuple[dict[str, str], dict[str, Any]]:
    """One of the cast, drawn once for every battle where it comes again."""
    images: dict[str, str] = {}
    made = sheet(images, "x", draw_cast(character_for(prompt, size, GENRE, clips), clips))
    return images, made


@lru_cache(maxsize=8)
def _scenery(scene: str) -> tuple[dict[str, str], dict[str, Any], int]:
    images: dict[str, str] = {}
    layers = draw_thing("background", SCENES[scene].background, *VIEW).frames[:-1]
    for i, layer in enumerate(layers):
        images[f"back{i}"] = data_url(layer.image)
    images["floor"] = data_url(draw_floor(scene))
    effects = {name: draw_thing("vfx", name, 96, 96) for name in _EFFECTS}
    effects |= {"projetil": draw_thing("vfx", "projetil amarelo", 24, 24),
                "explosao": draw_thing("vfx", "explosao", 96, 96)}
    return images, {k: sheet(images, k, v.frames) for k, v in effects.items()}, len(layers)


def battle_data(
    hero: str = "", spec: CharacterSpec | None = None, scene: str = "", seed: int = 1, foes: str = "",
    boss: str = "",
) -> dict[str, Any]:
    """The plan of a battle with everything drawn. A saved character leads the party."""
    battle = plan_battle(hero or (spec.prompt if spec else ""), scene, seed, foes, boss,
                         spec.equipment.weapon if spec else None)
    back, effects, layers = _scenery(battle.scene)
    images = dict(back)

    def put(name: str, who: Fighter, clips: tuple[str, ...]) -> dict[str, Any]:
        pictures, made = _drawn(who.prompt, who.size, clips)
        images[name] = pictures["x"]
        return {**asdict(who), **made, "image": name}

    party = [put(f"hero{n}", who, _CLIPS) for n, who in enumerate(battle.party) if spec is None or n]
    if spec is not None:
        who = saved_character(spec, SIZE, GENRE, _CLIPS)
        party.insert(0, {**asdict(battle.party[0]), **sheet(images, "hero0", draw_cast(who, _CLIPS))})
    plan = battle.data()
    plan |= {"party": party, "view": VIEW, "floor": VIEW[1] - FLOOR, "layers": layers,
             "effects": effects,
             "foes": [put(f"foe{n}", foe, _FOE_CLIPS) for n, foe in enumerate(battle.foes)],
             "boss": put("boss", battle.boss, _FOE_CLIPS)}
    return {**plan, "images": images}


def _page(data: dict[str, Any]) -> str:
    return TEMPLATE.read_text("utf-8").replace(
        "/*DATA*/", canonical_json(data).replace("<", "\\u003c"), 1)


def battle_page(
    hero: str = "", spec: CharacterSpec | None = None, scene: str = "", seed: int = 1, foes: str = "",
    boss: str = "",
) -> str:
    """A battle to play in one HTML file, see ``battle_data``."""
    return _page(battle_data(hero, spec, scene, seed, foes, boss))


def battle_pack(
    hero: str = "", spec: CharacterSpec | None = None, scene: str = "", seed: int = 1, foes: str = "",
    boss: str = "",
) -> bytes:
    """The battle as a ZIP for a game engine: ``battle.json``, the images, a guide and the page."""
    data = battle_data(hero, spec, scene, seed, foes, boss)
    return zipped("battle.json", {**data, "schema": "eden/battle-pack@1"}, GUIDE, _page(data))
