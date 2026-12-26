"""What a character does with what it holds: bare fists, bows, and weapons that fall with them."""

from __future__ import annotations

import numpy as np
import pytest

from spriteforge.animation.poses import BUILTIN
from spriteforge.animation.rig import Posed
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.view_spec import Direction
from spriteforge.level import character_for
from spriteforge.render.character import posed
from spriteforge.render.raster import Scene


def made(prompt: str) -> CharacterSpec:
    return character_for(prompt, 64, "plataforma", ("idle",))


def test_bare_hands_punch() -> None:
    clip = BUILTIN["attack"]
    active = [i for i in range(clip.frames) if clip.phase(i) == "active"]
    figure = posed(made("robô azul"), clip, active[-1], Direction.E)
    fist, shoulder = figure.joints["wrist_r"], figure.joints["shoulder_r"]
    ahead = float(fist[0] - shoulder[0])
    assert ahead > 0.15  # stretched towards the right of the picture
    assert abs(float(fist[1] - shoulder[1])) < ahead


def test_a_bow_is_drawn_and_not_swung() -> None:
    clip, archer = BUILTIN["attack"], made("arqueiro com arco")
    heads = [posed(archer, clip, i, Direction.E).anchors["head"] for i in range(clip.frames)]
    assert max(float(h[0]) for h in heads) - min(float(h[0]) for h in heads) < 0.15


@pytest.mark.parametrize("prompt", ["cavaleiro com espada", "mago com cajado", "arqueiro com arco",
                                    "bárbaro com machado", "soldado com rifle", "pirata com pistola"])
@pytest.mark.parametrize("facing", [Direction.E, Direction.S])
def test_the_weapon_of_the_fallen_lies_on_the_floor(prompt: str, facing: Direction) -> None:
    clip = BUILTIN["death"]
    figure = posed(made(prompt), clip, clip.frames - 1, facing)
    held = [p for p in figure.scene.prims if p.layer == "weapon"]
    assert held and Scene(held).min_y() == pytest.approx(0, abs=0.02)
    heights = [float(p.center[1]) for p in held]
    assert max(heights) - min(heights) < 0.2


def test_a_somersault_is_a_ball_and_a_crawler_looks_ahead() -> None:
    who = made("robô azul")
    clip = BUILTIN["roll"]
    upside_down = posed(who, clip, clip.frames // 2, Direction.E)
    standing = posed(who, BUILTIN["idle"], 0, Direction.E)

    def spread(figure: Posed) -> float:
        return float(np.linalg.norm(figure.joints["ankle_r"] - figure.anchors["head"]))

    assert spread(upside_down) < 0.75 * spread(standing)
    crawling = posed(who, BUILTIN["crawl"], 0, Direction.E)
    nose, head = crawling.joints["nose"], crawling.anchors["head"]
    assert float(nose[0] - head[0]) > 2 * abs(float(nose[1] - head[1]))
