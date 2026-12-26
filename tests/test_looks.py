"""Haircuts, hats, clothes, builds, animal heads and weapons of people in pixel art."""

from __future__ import annotations

from typing import Any, get_args

import numpy as np
import pytest

from spriteforge.animation.poses import BUILTIN
from spriteforge.domain import character_spec as cs
from spriteforge.domain.prompt import Design, design_from_prompt
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.render.character import fit_body_scale, render_character
from spriteforge.validation import metrics as m


def spec_of(design: Design) -> cs.CharacterSpec:
    spec = cs.CharacterSpec(id="t", width=64, height=64, appearance=design.appearance,
                            equipment=design.equipment, body=design.body,
                            view=ViewSpec.preset("topdown"))
    spec.body_scale = fit_body_scale(spec, [BUILTIN["idle"], BUILTIN["attack"]])
    return spec


def plain() -> cs.CharacterSpec:
    return spec_of(design_from_prompt("homem de cabelo curto", 1))


PIECES = [
    *[("appearance", "hair", v) for v in get_args(cs.Hair) if v != "short"],
    *[("appearance", "outfit", v) for v in get_args(cs.Outfit) if v != "tunic"],
    *[("appearance", "face", v) for v in get_args(cs.Face) if v != "human"],
    *[("appearance", "wings", v) for v in ("feather", "bat")],
    *[("appearance", "extras", [v]) for v in get_args(cs.Extra)],
    *[("equipment", "headgear", v) for v in get_args(cs.Headgear) if v != "none"],
    *[("equipment", "weapon", v) for v in get_args(cs.Weapon) if v != "none"],
]


@pytest.mark.parametrize(("part", "key", "value"), PIECES, ids=lambda v: str(v))
def test_a_piece_shows_from_most_sides(part: str, key: str, value: Any) -> None:
    bare, spec = plain(), plain()
    setattr(getattr(spec, part), key, value)
    spec.body_scale = bare.body_scale = 0.6
    seen = 0
    for d in Direction:
        ours, theirs = (render_character(s, BUILTIN["idle"], 0, d).rendered.rgba for s in (spec, bare))
        seen += bool((ours != theirs).any(-1).sum() >= 2)
    assert seen >= 5  # a braid hides behind the head, glasses in front of it


@pytest.mark.parametrize(("prompt", "wanted"), [
    ("samurai com katana e kabuto", {"weapon": "katana", "headgear": "kabuto"}),
    ("viking com espada gigante", {"weapon": "greatsword", "headgear": "viking_helmet"}),
    ("ninja com foice", {"weapon": "scythe", "extras": ["mask"]}),
    ("pirata com tapa-olho", {"headgear": "bandana", "extras": ["eyepatch"], "weapon": "sword"}),
    ("cowboy com pistola", {"headgear": "cowboy_hat", "weapon": "pistol"}),
    ("menina de vestido azul com maria-chiquinha", {"outfit": "dress", "hair": "twintails"}),
    ("médica de jaleco branco com óculos", {"outfit": "coat", "extras": ["glasses"], "weapon": "none"}),
    ("punk com moicano verde e jaqueta preta", {"hair": "mohawk", "outfit": "coat"}),
    ("mulher com black power", {"hair": "afro"}),
    ("arqueira com trança loira", {"hair": "braid", "headgear": "none", "weapon": "bow"}),
    ("demônio com asas e tridente", {"wings": "bat", "weapon": "trident"}),
    ("anjo", {"wings": "feather", "outfit": "robe"}),
    ("cavaleiro com asas", {"wings": "feather", "outfit": "armor"}),
    ("minotauro com machado", {"face": "bull", "weapon": "axe"}),
    ("lobisomem", {"face": "wolf", "weapon": "none", "tail": True}),
    ("homem lagarto com lança", {"face": "lizard", "weapon": "spear"}),
    ("homem porco com porrete", {"face": "pig", "weapon": "club"}),
    ("ceifador", {"weapon": "scythe", "skeletal": True, "headgear": "hood"}),
    ("samurai sem arma", {"weapon": "none"}),
    ("lutador de rua com taco de beisebol", {"weapon": "bat"}),
    ("man with a baseball bat", {"weapon": "bat"}),
    ("punk com cano de ferro", {"weapon": "pipe"}),
    ("mecânico com chave inglesa", {"weapon": "wrench", "outfit": "overalls"}),
    ("lutadora de rua com pé de cabra", {"weapon": "crowbar"}),
    ("punk com garrafa quebrada", {"weapon": "bottle", "face": "human"}),
    ("raposa ninja", {"face": "wolf", "weapon": "katana", "tail": True, "extras": ["mask"]}),
    ("gato laranja com espada", {"face": "cat", "weapon": "sword"}),
    ("cavaleiro lobo", {"face": "wolf", "weapon": "sword", "outfit": "armor"}),
    ("guerreiro com capa de lobo", {"face": "human", "weapon": "sword"}),
    ("mago sem óculos", {"extras": []}),
])
def test_the_words_choose_the_pieces(prompt: str, wanted: dict[str, Any]) -> None:
    design = design_from_prompt(prompt, 1)
    assert design.appearance.rig == "humanoid" and not design.unmatched
    got = {**design.appearance.model_dump(), **design.equipment.model_dump()}
    assert {k: got[k] for k in wanted} == wanted


@pytest.mark.parametrize("prompt", ["raposa", "cachorro marrom", "lobo cinza", "gato de olhos verdes"])
def test_an_animal_without_a_trade_keeps_its_four_legs(prompt: str) -> None:
    assert design_from_prompt(prompt, 1).appearance.rig == "quadruped"


def test_the_words_choose_the_build() -> None:
    def body(prompt: str) -> cs.BodyProportions:
        return design_from_prompt(prompt, 1).body

    usual = body("homem de camisa azul")
    assert body("homem gordo de camisa azul").belly > 0.5 and usual.belly == 0
    assert body("homem magro de camisa azul").bulk < usual.bulk < body("homem musculoso").bulk
    assert body("goblin gigante").height > body("goblin").height
    assert body("homem com espada gigante").height == usual.height


def test_fighters_keep_the_plain_set() -> None:
    design = design_from_prompt("samurai com katana", 1, tall=True, creatures=False)
    assert design.equipment.weapon == "sword" and design.appearance.face == "human"


@pytest.mark.parametrize("prompt", [
    "minotauro com machado", "harpia", "capitão pirata", "cozinheiro gordo"])
def test_a_character_keeps_its_colours_from_every_side(prompt: str) -> None:
    spec = spec_of(design_from_prompt(prompt, 1))
    views = [render_character(spec, BUILTIN["attack"], i, d).rendered.rgba
             for d in Direction for i in (0, 3)]
    assert all(m.clipped_pixels(v) == 0 for v in views)
    colours = [{tuple(c) for c in v[v[..., 3] > 0][:, :3]} for v in views]
    everywhere = set.union(*colours)
    assert len(everywhere) <= 60
    tall = [int(np.ptp(np.nonzero(v[..., 3])[0])) for v in views[::2]]
    assert max(tall) - min(tall) <= 8
