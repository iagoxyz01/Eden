from __future__ import annotations

import numpy as np
import pytest

from spriteforge.animation.poses import BUILTIN
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.pixel.color import parse_hex
from spriteforge.render.character import render_character
from spriteforge.render.raster import LINE, NEIGHBOURS, _shift, material_ramps


def hero(prompt: str = "herói ruivo com capa azul", size: int = 64) -> CharacterSpec:
    d = design_from_prompt(prompt, 1)
    view = ViewSpec.preset("side")
    view.quarter = 24
    return CharacterSpec(id="t", width=size, height=size, appearance=d.appearance, body=d.body,
                         equipment=d.equipment, view=view)


def _colour(image: np.ndarray, value: str) -> np.ndarray:
    return (image[..., 3] > 0) & (image[..., :3] == parse_hex(value)).all(-1)


def test_every_material_has_four_tones_and_a_dark_line() -> None:
    ramps = material_ramps({"outline": "#1b1526", "cloth": "#3f74bd", "skin": "#f0c09a"})
    for tones in ramps.values():
        assert len(tones) == 5
        assert sum(parse_hex(tones[LINE])) <= 0x60 * 3


def test_the_outline_closes_the_body() -> None:
    image = render_character(hero(), BUILTIN["run"], 1, Direction.E).rendered.rgba
    solid = image[..., 3] > 0
    edge = solid & np.any([_shift(~solid, dy, dx, 1) > 0 for dy, dx in NEIGHBOURS], 0)
    assert image[edge][:, :3].max(1).mean() < 0x58


@pytest.mark.parametrize("size", [64, 96])
@pytest.mark.parametrize("prompt", ["slime verde", "fantasma", "olho voador", "agua-viva"])
def test_eyes_keep_their_size_in_every_frame(prompt: str, size: int) -> None:
    spec = hero(prompt, size)
    eye = spec.appearance.materials.get("eye", "#241c33")
    sizes = {int(_colour(render_character(spec, BUILTIN["idle"], i, Direction.E).rendered.rgba, eye)
                 .sum()) for i in range(BUILTIN["idle"].frames)}
    # The far eye sits on the edge of the body, where one pixel may fall outside.
    assert max(sizes) - min(sizes) <= 1 and min(sizes) >= 4


def test_moves_that_need_both_hands_put_the_weapon_away() -> None:
    spec = hero()
    held = render_character(spec, BUILTIN["idle"], 0, Direction.E)
    away = render_character(spec, BUILTIN["climb"], 0, Direction.E)
    assert "weapon_tip" in held.anchors and "weapon_tip" not in away.anchors
    assert away.rendered.masks["weapon"].any()  # still there, on the back


def test_a_shirt_nobody_named_does_not_match_the_cape() -> None:
    a = design_from_prompt("herói com capa azul", 1).appearance.materials
    assert a["cloth"] != "#3f74bd"
    b = design_from_prompt("herói de camisa azul com capa azul", 1).appearance.materials
    assert b["cloth"] == b["cape"]
