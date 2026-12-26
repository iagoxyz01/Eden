from __future__ import annotations

import subprocess
import sys

import pytest
from pydantic import ValidationError

from spriteforge.domain.animation_spec import AnimationSpec, Keyframe
from spriteforge.domain.base import canonical_json, sha256_json, slugify
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.palette_spec import PaletteSpec
from spriteforge.domain.prompt import design_from_prompt, read_colors
from spriteforge.domain.seeds import derive_seed


def test_canonical_json_ignores_key_order() -> None:
    assert canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'
    assert sha256_json({"x": 1, "y": 2}) == sha256_json({"y": 2, "x": 1})
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


def test_seed_is_stable_across_processes() -> None:
    assert derive_seed(832716, "hero_knight_001", "walk", "S", 3) == 3642554976
    code = ("from spriteforge.domain.seeds import derive_seed;"
            "print(derive_seed(832716, 'hero_knight_001', 'walk', 'S', 3))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert int(out.stdout) == 3642554976


def test_seed_depends_on_every_part() -> None:
    base = (1, "a", "walk", "S", 0)
    others = [(2, "a", "walk", "S", 0), (1, "b", "walk", "S", 0), (1, "a", "run", "S", 0),
              (1, "a", "walk", "N", 0), (1, "a", "walk", "S", 1), (1, "awalk", "", "S", 0)]
    assert len({derive_seed(*args) for args in [base, *others]}) == 7


@pytest.mark.parametrize(("text", "expected"), [
    ("cavaleiro com capa vermelha", {"rig": "humanoid", "weapon": "sword", "off_hand": "shield"}),
    ("a wizard with a purple hat", {"weapon": "staff", "headgear": "wizard_hat"}),
    ("cavaleiro sem escudo com machado", {"weapon": "axe", "off_hand": "none"}),
    ("knight without a sword", {"weapon": "none"}),
    ("slime verde", {"rig": "slime"}), ("lobo cinza", {"rig": "quadruped"}),
    ("guerreira com arco", {"weapon": "bow", "off_hand": "none"}),
])
def test_prompt_reading(text: str, expected: dict[str, str]) -> None:
    design = design_from_prompt(text, 1)
    values = {**design.equipment.model_dump(), "rig": design.appearance.rig}
    assert {k: values[k] for k in expected} == expected
    assert not design.unmatched


def test_colours_follow_portuguese_and_english_word_order() -> None:
    assert read_colors("capa vermelha e cabelo azul")[0] == {"cape": "#c23b3b", "hair": "#3a68c4"}
    assert read_colors("red cape and blue hair")[0] == {"cape": "#c23b3b", "hair": "#3a68c4"}
    assert read_colors("slime roxo") == ({}, "#7d48b5")
    assert read_colors("calça azul escura")[0]["pants"] == "#233e76"
    assert read_colors("dark blue pants")[0]["pants"] == "#233e76"


def test_unknown_prompt_is_reported() -> None:
    assert design_from_prompt("xyzzy", 1).unmatched


def test_specs_reject_bad_values() -> None:
    with pytest.raises(ValidationError):
        CharacterSpec(id="../evil")
    with pytest.raises(ValidationError):
        CharacterSpec(id="a", lora_paths=["model.ckpt"])
    with pytest.raises(ValidationError):
        PaletteSpec(colors=["red"])
    with pytest.raises(ValidationError):
        GenerationRequest(task="character_animation")
    with pytest.raises(ValidationError):
        AnimationSpec(name="x", keyframes=[Keyframe(t=0.5), Keyframe(t=0.1)])


def test_slugify() -> None:
    assert slugify("Baú do Dragão!") == "bau_do_dragao"
    assert slugify("!!!", "x") == "x"


@pytest.mark.parametrize("prompt, weapon, off_hand", [
    ("gerreiro com duas espadas", "sword", "sword"), ("ninja com duas adagas", "dagger", "dagger"),
    ("samurai with two swords", "sword", "sword"), ("cavalero com espda", "sword", "shield"),
    ("cavaleiro sem escudo com duas espadas", "sword", "sword")])
def test_two_blades_and_typos(prompt: str, weapon: str, off_hand: str) -> None:
    design = design_from_prompt(prompt, 1)
    assert not design.unmatched
    assert (design.equipment.weapon, design.equipment.off_hand) == (weapon, off_hand)


def test_black_power_is_a_haircut_and_a_black_person_is_brown() -> None:
    text = "capoeirista de cabelo black power, roupa branca, faixa verde, pele negra"
    colours = design_from_prompt(text, 5).appearance.materials
    assert colours["skin"] == "#7a4a30"
    assert colours["cloth"] == read_colors("roupa branca")[0]["cloth"]
    assert "hair" not in read_colors(text)[0]


@pytest.mark.parametrize("prompt, thing, colour", [
    ("ninja mulher com cachecol vermelho e adagas", "scarf", "#c23b3b"),
    ("cavaleiro com espada larga dourada", "weapon", "#e0ac35"),
    ("guerreiro com asas negras", "wings", "#34323f"),
    ("lutador com tatuagens pretas", "tattoo", "#34323f"),
    ("knight with a red scarf", "scarf", "#c23b3b")])
def test_the_colour_of_a_thing_stays_off_the_clothes(prompt: str, thing: str, colour: str) -> None:
    assert read_colors(prompt) == ({thing: colour}, None)
    plain = design_from_prompt(prompt.rsplit(" ", 1)[0], 3).appearance.materials["cloth"]
    assert design_from_prompt(prompt, 3).appearance.materials["cloth"] == plain


def test_the_colour_of_a_person_is_still_that_of_the_clothes() -> None:
    assert read_colors("black ninja with sword") == ({}, "#34323f")
    assert read_colors("lancador vermelho") == ({}, "#c23b3b")
    assert read_colors("lutadora com rabo de cavalo preto") == ({"hair": "#34323f"}, None)
