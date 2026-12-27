"""What a character does with what it holds: bare fists, bows, and weapons that fall with them."""

from __future__ import annotations

import numpy as np
import pytest

from spriteforge.animation.armed import WAYS, armed
from spriteforge.animation.poses import BUILTIN, sample_pose
from spriteforge.animation.rig import Posed
from spriteforge.domain.character_spec import CharacterSpec, Weapon
from spriteforge.domain.view_spec import Direction
from spriteforge.level import character_for, draw_cast
from spriteforge.render.character import posed
from spriteforge.render.raster import Scene
from spriteforge.validation.metrics import clipped_pixels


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


@pytest.mark.parametrize(("prompt", "ahead", "down"), [
    ("soldado com lança", True, False), ("ladrão com adaga", True, False),
    ("anão com martelo", False, True), ("cavaleiro com espada gigante", False, True)])
def test_each_weapon_has_its_own_blow(prompt: str, ahead: bool, down: bool) -> None:
    spec, clip = character_for(prompt, 96, "plataforma", ("attack",)), BUILTIN["attack"]
    tips = [posed(spec, clip, i, Direction.E).anchors["weapon_tip"] for i in range(clip.frames)]
    hands = [posed(spec, clip, i, Direction.E).anchors["hand_r"] for i in range(clip.frames)]
    hit = next(i for i in range(clip.frames) if clip.phase(i) == "active")
    reach, drop = tips[hit][0] - hands[hit][0], abs(tips[hit][1] - hands[hit][1])
    if ahead:  # a push: the point leads and stays level
        assert reach > 2 * drop
    if down:  # a blow from over the head to the ground
        assert max(t[1] for t in tips[:hit]) - min(t[1] for t in tips[hit:]) > 0.6 * spec.body.height


def test_the_light_of_a_spell_is_at_the_end_of_the_staff() -> None:
    spec, clip = character_for("mago com cajado", 96, "plataforma", ("attack",)), BUILTIN["attack"]
    hit = next(i for i in range(clip.frames) if clip.phase(i) == "active")
    figure = posed(spec, clip, hit, Direction.E)
    light = next(p.center for p in figure.scene.prims if p.layer == "energy")
    assert np.linalg.norm(light - figure.anchors["weapon_tip"]) < 0.12


@pytest.mark.parametrize("prompt", ["minotauro com machado", "orc com porrete", "soldado com lança"])
def test_no_drawing_of_a_blow_is_cut_at_the_border(prompt: str) -> None:
    clips = ("idle", "attack")
    for frame in draw_cast(character_for(prompt, 96, "plataforma", clips), clips):
        assert clipped_pixels(frame.image) == 0


STEPS = ("combo_1", "combo_2", "combo_3", "air_attack")


@pytest.mark.parametrize("weapon", sorted(WAYS))
def test_another_way_to_strike_keeps_the_timing(weapon: Weapon) -> None:
    for name in STEPS:
        plain, own = BUILTIN[name], armed(weapon, BUILTIN[name])
        assert (own.name, own.frames, own.durations_ms, own.active, own.strike) == (
            plain.name, plain.frames, plain.durations_ms, plain.active, plain.strike)


@pytest.mark.parametrize("name", STEPS)
def test_a_combo_with_a_gun_is_shots_and_with_a_bow_arrows(name: str) -> None:
    clip = BUILTIN[name]
    hits = [i for i in range(clip.frames) if clip.phase(i) == "active"]
    flashes = [sample_pose(armed("pistol", clip), clip.time(i))["flash"] for i in hits]
    assert max(flashes) >= 1
    assert all(sample_pose(armed("bow", clip), clip.time(i))["draw"] == 1 for i in hits)


@pytest.mark.parametrize("name", STEPS)
def test_a_spear_goes_ahead_in_every_step_of_a_combo(name: str) -> None:
    spec, clip = character_for("soldado com lança", 96, "plataforma", (name,)), BUILTIN[name]
    hit = next(i for i in range(clip.frames) if clip.phase(i) == "active")
    figure = posed(spec, clip, hit, Direction.E)
    assert figure.anchors["weapon_tip"][0] - figure.anchors["hand_r"][0] > 0.2


@pytest.mark.parametrize("prompt", ["minotauro com machado", "mago com cajado", "gladiador com tridente",
                                    "soldado com rifle", "elfo com arco"])
def test_no_drawing_of_a_combo_is_cut_at_the_border(prompt: str) -> None:
    for frame in draw_cast(character_for(prompt, 96, "plataforma", STEPS), STEPS):
        assert clipped_pixels(frame.image) == 0


@pytest.mark.parametrize(("prompt", "layer"), [
    ("cavaleiro com capa azul", "cape"), ("garota de cabelo loiro longo", "hair")])
def test_cloth_and_hair_fly_up_in_a_fall(prompt: str, layer: str) -> None:
    def lowest(clip: str) -> float:
        figure = posed(made(prompt), BUILTIN[clip], 2, Direction.E)
        neck = figure.joints["shoulder_r"][1]
        return min(float(prim.center[1]) for prim in figure.scene.prims if prim.layer == layer) - neck

    assert lowest("fall") > lowest("idle") + 0.1


def test_who_holds_nothing_hops_for_joy() -> None:
    clip = BUILTIN["victory"]
    poses = [posed(made("robô azul"), clip, i, Direction.E).joints for i in range(clip.frames)]
    feet = [min(joints["ankle_r"][1], joints["ankle_l"][1]) for joints in poses]
    assert max(feet) > feet[-1] + 0.05
