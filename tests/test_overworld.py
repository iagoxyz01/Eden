"""Painted figures that walk in the games seen from above."""

import json
from pathlib import Path

import numpy as np
import pytest

from spriteforge.animation.poses import get_animation
from spriteforge.config import Settings
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.view_spec import Direction
from spriteforge.engine import SpriteForge
from spriteforge.overworld import cast, skin
from spriteforge.render.character import render_character

PARTS = {"head", "body", "arm_r_1", "arm_r_2", "leg_r_1", "leg_r_2"}


@pytest.fixture
def forge(tmp_path: Path) -> SpriteForge:
    return SpriteForge(Settings(home=tmp_path))


@pytest.mark.parametrize("name", skin.names())
def test_every_figure_has_all_its_parts(name: str) -> None:
    notes = json.loads((Path(str(skin.FOLDER)) / f"{name}.json").read_text("utf-8"))
    for view in "SEN":
        assert set(notes["views"][view]["layers"]) >= PARTS, view


@pytest.mark.parametrize("name", skin.names())
def test_every_figure_walks_and_hits_inside_the_canvas(forge: SpriteForge, name: str) -> None:
    spec, _ = forge.create_character("roupa verde com espada", character_id="x", backend="kit", seed=1,
                                     width=128, height=128, genre="rpg", painted=name)
    assert spec.painted == name
    for clip in ("walk", "attack"):
        animation = get_animation(clip)
        drawn = []
        for direction in "SEN":
            for i in (0, animation.frames // 2):
                image = render_character(spec, animation, i, Direction(direction)).rendered.rgba
                alpha = image[..., 3]
                assert alpha.any()
                assert not np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]]).any()
                drawn.append(image.tobytes())
        assert len(set(drawn)) == len(drawn)


def test_west_is_the_mirror_of_east(forge: SpriteForge) -> None:
    spec, _ = forge.create_character("herói", character_id="x", backend="kit", seed=1, width=128,
                                     height=128, genre="rpg", painted="heroi")
    idle = get_animation("idle")
    east, west = (render_character(spec, idle, 0, Direction(d)).rendered.rgba for d in "EW")
    assert np.abs(east[:, ::-1, 3].astype(int) - west[..., 3]).mean() < 6


def test_an_enemy_is_drawn_with_the_moves_of_an_enemy(forge: SpriteForge) -> None:
    made = forge.generate(GenerationRequest(
        task="fighter", prompt="cavaleiro com machado", genre="rpg", role="enemy",
        backend="kit", seed=2))
    frames = made.metadata.frames
    assert {f.direction for f in frames} == {"S", "N", "E", "W"}
    moves = {f.animation for f in frames}
    assert {"idle", "walk", "attack", "hurt", "death"} <= moves <= cast.FOE_MOVES
    assert made.metadata.validation.passed
    assert any(f.hitbox for f in frames if f.animation == "attack")
    page = forge.playtest([made.asset_id])
    assert '"kind":"rpg"' in page and '"role":"enemy"' in page and "thing_arvore" in page


@pytest.mark.parametrize("prompt", [
    "ladino de capuz verde e roupa preta", "maga de chapéu verde e roupa preta",
    "mercador de turbante verde e roupa preta"])
def test_a_hood_or_hat_takes_its_own_colour(prompt: str) -> None:
    name = cast.choose(prompt).name
    colour = cast.hat_of(name, prompt)
    assert colour
    plain = (("cloth", "#34323f"),)
    before, after = skin.load(name, plain), skin.load(name, (*plain, ("hat", colour)))
    for side, view in after.views.items():
        head = view.layers["head"].pixels.astype(int)
        green = (head[..., 1] > head[..., 0] + 30) & (head[..., 1] > head[..., 2] + 30)
        assert green.sum() > 500, side
        assert np.array_equal(view.layers["body"].pixels, before.views[side].layers["body"].pixels)
    assert cast.hat_of("heroi", "herói de chapéu verde") is None


@pytest.mark.parametrize(("prompt", "name"), [
    ("menina de vestido vermelho", "menina"), ("criança de vestido azul", "menina"),
    ("a girl", "menina"), ("menino de camisa verde", "crianca"), ("criança", "crianca"),
    ("garota maga de chapéu azul", "maga")])
def test_girls_and_boys_have_figures_of_their_own(prompt: str, name: str) -> None:
    assert cast.choose(prompt).name == name
