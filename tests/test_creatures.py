from __future__ import annotations

import numpy as np
import pytest

from spriteforge.animation.creatures import CREATURES
from spriteforge.animation.poses import CORE
from spriteforge.config import Settings
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.engine import SpriteForge
from spriteforge.render.character import fit_body_scale, genre_clips, render_character
from spriteforge.validation import metrics as m

WORDS = {"cow": "vaca malhada", "pig": "porco", "sheep": "ovelha", "horse": "cavalo marrom",
         "chicken": "galinha", "spider": "aranha gigante", "crab": "caranguejo", "snake": "cobra verde",
         "eye": "olho voador", "plant": "planta carnívora", "golem": "golem de pedra",
         "dragon": "dragão azul"}


def spec_of(prompt: str, size: int = 48) -> CharacterSpec:
    d = design_from_prompt(prompt, 1)
    spec = CharacterSpec(id="t", width=size, height=size, appearance=d.appearance,
                         equipment=d.equipment, body=d.body, view=ViewSpec.preset("topdown"),
                         genre="acao")
    spec.body_scale = fit_body_scale(spec)
    return spec


def test_every_creature_has_words() -> None:
    assert set(WORDS) == set(CREATURES)


@pytest.mark.parametrize("rig", WORDS)
def test_a_creature_moves_inside_its_canvas_and_looks_different_from_each_side(rig: str) -> None:
    spec = spec_of(WORDS[rig])
    assert spec.appearance.rig == rig
    assert spec.equipment.weapon == "none"
    assert genre_clips(spec, "acao") == list(CORE)
    for clip in CORE.values():
        drawn = [render_character(spec, clip, i, Direction.S).rendered.rgba for i in range(clip.frames)]
        assert all(m.clipped_pixels(image) == 0 and m.solid(image).mean() > 0.02 for image in drawn)
        assert any(not np.array_equal(drawn[0], image) for image in drawn[1:]), clip.name
    views = {render_character(spec, CORE["idle"], 0, d).rendered.rgba.tobytes() for d in Direction}
    assert len(views) == 8


@pytest.mark.parametrize("prompt", [
    "cavaleiro com escudo de dragão", "domador de cobras", "homem aranha", "guerreira e seu cavalo",
    "ninja com máscara de aranha", "fazendeiro com galinhas"])
def test_people_stay_people(prompt: str) -> None:
    assert design_from_prompt(prompt, 1).appearance.rig == "humanoid"


def test_the_colour_of_the_text_is_the_colour_of_the_creature() -> None:
    assert design_from_prompt("dragão azul", 1).appearance.materials["skin"] == "#3a68c4"


def test_an_animal_gets_only_the_moves_it_can_make(tmp_path: object) -> None:
    forge = SpriteForge(Settings(home=tmp_path))  # type: ignore[arg-type]
    spec, warnings = forge.create_character("vaca", genre="fazenda", width=64, height=64)
    assert not warnings
    clips = forge.genre_requests("fazenda", spec.id)[0].animations
    assert "walk" in clips and "fish_cast" not in clips


# --- bosses -----------------------------------------------------------------------------------------
@pytest.mark.parametrize(("prompt", "rig"), [
    ("hidra", "hydra"), ("treant", "treant"), ("escorpião gigante", "scorpion"), ("rei slime", "slime")])
def test_a_boss_fits_its_canvas_and_looks_different_from_each_side(prompt: str, rig: str) -> None:
    spec = spec_of(prompt, 64)
    assert spec.appearance.rig == rig
    for clip in CORE.values():
        drawn = [render_character(spec, clip, i, Direction.SE).rendered.rgba for i in range(clip.frames)]
        assert all(m.clipped_pixels(image) == 0 and m.solid(image).mean() > 0.02 for image in drawn)
        assert any(not np.array_equal(drawn[0], image) for image in drawn[1:]), clip.name
    views = {render_character(spec, CORE["idle"], 0, d).rendered.rgba.tobytes() for d in Direction}
    assert len(views) == 8


def test_a_king_among_slimes_wears_a_crown() -> None:
    assert design_from_prompt("rei slime", 1).equipment.headgear == "crown"
    assert design_from_prompt("slime verde", 1).equipment.headgear == "none"
