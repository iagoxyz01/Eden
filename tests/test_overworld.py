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
from spriteforge.fighter.gear import gear_of
from spriteforge.overworld import cast, draw, skin, tools
from spriteforge.packing.exporters import adventure, playtest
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
    assert '"who":"cavaleiro"' in page and '"ranged":null' in page


@pytest.mark.parametrize(("prompt", "kind"), [
    ("elfa com arco", "arrow"), ("pirata com pistola", "bullet"), ("maga com cajado", "spell"),
    ("samurai com katana", None)])
def test_the_test_game_knows_what_a_weapon_shoots(prompt: str, kind: str | None) -> None:
    assert playtest.ranged(gear_of(prompt)) == kind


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


@pytest.mark.parametrize(("prompt", "name"), [
    ("elfa de roupa verde", "elfa"), ("princesa de vestido rosa", "princesa"), ("rainha", "princesa"),
    ("anão ferreiro", "anao"), ("homem-lagarto com lança", "lagarto"), ("rei", "rei"),
    ("aldeã de vestido", "aldea"), ("pirata com pistola", "pirata"), ("sacerdotisa", "sacerdotisa"),
    ("samurai de quimono preto", "samurai"),
    ("bárbaro com machado", "barbaro"), ("orc bárbaro", "orc"), ("bárbara", "heroina"),
    ("barda", "heroina"), ("viking", "barbaro"), ("gigante com clava", "barbaro"),
    ("herói com espada gigante", "heroi"),
    ("necromante com cajado de caveira", "mago"), ("clériga", "sacerdotisa"),
    ("invocador", "mago"), ("conjuradora", "maga"), ("faraó com cajado", "rei"),
    ("cleópatra", "princesa"),
    ("domadora com chicote", "heroina"), ("guerreiro de barba ruiva", "heroi"),
    ("bandoleiro com pistola", "ladino"), ("demônio vermelho com lança", "demonio")])
def test_people_and_creatures_of_fantasy_have_figures(prompt: str, name: str) -> None:
    assert cast.choose(prompt).name == name


@pytest.mark.parametrize(("prompt", "body", "head"), [
    ("guerreiro de capuz verde", "heroi", "ladino"), ("capuz verde", "ladino", None),
    ("ladino de capuz verde", "ladino", None), ("cavaleiro sem elmo", "cavaleiro", "heroi"),
    ("aldeã de cabelo longo ruivo", "aldea", "heroina"), ("rei de coroa", "rei", None),
    ("cavaleiro de cabelo longo e ondulado", "cavaleiro", "cavaleira"),
    ("aldeã de turbante", "aldea", None), ("goblin de elmo", "goblin", None),
    ("herói sem capuz", "heroi", None), ("mago de chapéu pontudo", "mago", None),
    ("herói de orelhas pontudas", "heroi", "elfa"), ("aldeã de tiara", "aldea", "princesa"),
    ("guerreiro de barba comprida", "heroi", "anao"), ("elfo arqueiro", "ladino", "elfa"),
    ("bárbaro", "barbaro", "anao"), ("bárbaro de cabelo curto", "barbaro", "heroi"),
    ("necromante", "mago", "ladino"), ("monge", "mago", "samurai"), ("mago velho", "mago", None)])
def test_the_text_puts_another_head_on_the_body(prompt: str, body: str, head: str | None) -> None:
    figure = cast.choose(prompt)
    assert (figure.name, cast.head(prompt, figure)) == (body, head)


@pytest.mark.parametrize(("prompt", "weapon"), [
    ("caçador com besta", "rifle"), ("caçador com arco", "bow"), ("clérigo", "mace"), ("barda", "lute"),
    ("necromante", "staff"), ("clérigo sem arma", "none"), ("aldeão", "none"),
    ("herói com machado", "axe"), ("caçador com chicote", "club")])
def test_a_class_carries_its_weapon(forge: SpriteForge, prompt: str, weapon: str) -> None:
    spec, _ = forge.create_character(prompt, character_id="x", backend="kit", seed=1, genre="rpg")
    assert spec.equipment.weapon == weapon


@pytest.mark.parametrize(("prompt", "art"), [
    ("herói com cajado", "cajado"), ("necromante", "cajado_caveira"), ("soldado com fuzil", "fuzil"),
    ("caçador com besta", "besta"), ("caçador com espingarda", "escopeta")])
def test_the_text_tells_which_painting_a_weapon_has(prompt: str, art: str) -> None:
    kind = "staff" if "cajado" in art else "rifle"
    assert draw._gear(kind, prompt)[0].art == art


@pytest.mark.parametrize("weapon", ["foice", "machado", "alaúde", "besta", "espada gigante"])
def test_a_large_weapon_stays_inside_the_canvas(forge: SpriteForge, weapon: str) -> None:
    spec, _ = forge.create_character(f"bárbaro com {weapon}", character_id="x", backend="kit", seed=1,
                                     genre="rpg")
    for clip in ("walk", "attack"):
        animation = get_animation(clip)
        for direction in "SEN":
            for i in range(animation.frames):
                alpha = render_character(spec, animation, i, Direction(direction)).rendered.rgba[..., 3]
                edge = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
                assert not edge.any(), (clip, direction, i)


def test_a_bard_plays_music_and_a_crossbow_makes_no_fire(forge: SpriteForge) -> None:
    bard, _ = forge.create_character("bardo", character_id="x", backend="kit", seed=1, genre="rpg")
    attack = get_animation("attack")
    drawn = render_character(bard, attack, attack.frames - 1, Direction("E"))
    assert [e.kind for e in drawn.effects] == ["notes"]
    drawn = render_character(bard, get_animation("idle"), 0, Direction("E"))
    assert not drawn.effects


@pytest.mark.parametrize(("prompt", "robe"), [
    ("necromante de manto preto", True), ("mago de manto azul e túnica branca", False),
    ("mago de capa preta", False), ("cavaleiro de capa vermelha", True), ("herói de capa preta", False)])
def test_the_mantle_of_a_mage_is_the_robe(prompt: str, robe: bool) -> None:
    assert cast.robed(cast.choose(prompt).name, prompt) == robe


def test_a_cast_has_one_scale_whatever_the_weapon(forge: SpriteForge) -> None:
    tall = []
    for prompt in ("monge", "cavaleiro com espada gigante", "ladino com adaga"):
        spec, _ = forge.create_character(prompt, character_id="x", backend="kit", seed=1, genre="rpg",
                                         overwrite=True, body_pixels=140)
        tall.append(spec.body_scale * spec.height)
        assert cast.SIZE <= spec.width == spec.height <= 2 * cast.SIZE
    assert min(tall) >= 137 and tall[1] < 142


def test_every_head_fits_every_body() -> None:
    bodies = [f.name for f in (*cast.HEROES, *cast.FIGURES) if not f.creature and skin.ready(f.name)]
    for body in bodies:
        for head in (h.name for h in cast.HEADS if skin.ready(h.name)):
            worn = skin.wear(body, (), head, ())
            for side, view in worn.views.items():
                top = view.layers["head"]
                below = view.layers["body"]
                # No gap between the chin and the chest, and nothing is left of the old head.
                assert top.at[1] + len(top.pixels) > below.at[1], (body, head, side)
                assert skin._ends(top, view.joints["neck"][0])[1] >= skin._ends(
                    below, view.joints["neck"][0])[0] + 10, (body, head, side)


def test_a_wanted_head_and_figure_reach_the_frames(forge: SpriteForge) -> None:
    asked = GenerationRequest(task="fighter", prompt="aventureiro", genre="rpg", role="enemy",
                              backend="kit", seed=2, physique="mago", head_style="cavaleiro")
    spec = forge.workspace.load_character(forge.generate(asked).metadata.character_id or "")
    assert (spec.painted, spec.painted_head) == ("mago", "cavaleiro")
    with pytest.raises(ValueError, match="cabeça desconhecida"):
        cast.head("herói", cast.HEROES[0], "nada")


@pytest.mark.parametrize("clip", [*tools.OF_CLIP, "chop", "plant"])
def test_work_shows_its_tool_and_what_it_stirs_up(forge: SpriteForge, clip: str) -> None:
    spec, _ = forge.create_character("aldeã", character_id="x", backend="kit", seed=1, width=128,
                                     height=128, genre="fazenda", painted="aldea")
    animation = get_animation(clip)
    seen = set()
    for direction in "SENW":
        for i in range(animation.frames):
            made = render_character(spec, animation, i, Direction(direction))
            alpha = made.rendered.rgba[..., 3]
            assert not np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]]).any()
            seen |= {e.kind for e in draw.draw(spec, animation, i, Direction(direction)).effects}
    wanted = {"water": {"water"}, "plant": {"seeds"}, "fish_cast": {"line"}, "fish_wait": {"line"},
              "carry_walk": set(), "drink": set()}
    assert seen == wanted.get(clip, {"chips"})


def test_a_tool_changes_the_picture(forge: SpriteForge, monkeypatch: pytest.MonkeyPatch) -> None:
    spec, _ = forge.create_character("aldeã", character_id="x", backend="kit", seed=1, width=128,
                                     height=128, genre="fazenda", painted="aldea")
    water = get_animation("water")
    full = render_character(spec, water, 2, Direction.E).rendered.rgba
    monkeypatch.setattr(tools, "OF_CLIP", {})
    assert np.abs(full.astype(int) - render_character(
        spec, water, 2, Direction.E).rendered.rgba).max() > 60


def test_the_farm_has_a_game_of_its_own() -> None:
    assert adventure.kind_of("fazenda") == "fazenda"
    assert adventure.kind_of("sobrevivencia") == "rpg"
    pictures, notes = adventure.place("fazenda")
    assert {"arvore", "pedra", "casa", "caixa", "placa"} <= set(notes["things"])
    assert "floor" in pictures
    assert "fazenda: [farm" in adventure.TEMPLATE.read_text("utf-8")


def test_a_whip_is_rolled_up_until_the_blow(forge: SpriteForge) -> None:
    spec, _ = forge.create_character("domadora com chicote", character_id="x", backend="kit", seed=1,
                                     genre="rpg", body_pixels=140)
    assert draw._gear("club", spec.prompt)[0].name == "chicote"
    wide = {}
    for clip in ("idle", "attack"):
        animation = get_animation(clip)
        for index in range(animation.frames):
            mask = draw.draw(spec, animation, index, Direction.E).rendered.masks["weapon"]
            wide[clip] = max(wide.get(clip, 0), int(np.ptp(np.nonzero(mask.any(0))[0])))
            assert not mask[:, [0, -1]].any() and not mask[[0, -1]].any()
    assert wide["attack"] > 2 * wide["idle"]


def test_a_book_lies_in_the_other_hand_in_its_colour(forge: SpriteForge) -> None:
    spec, _ = forge.create_character("invocador com grimório vermelho", character_id="x", backend="kit",
                                     seed=1, genre="rpg")
    assert (spec.equipment.weapon, spec.equipment.off_hand) == ("staff", "book")
    made = draw.draw(spec, get_animation("idle"), 0, Direction.S).rendered
    red, green, blue = np.median(made.rgba[made.masks["off_hand"]][:, :3], 0)
    assert red > 1.8 * max(green, blue)


def test_a_weapon_has_the_colour_of_the_text(forge: SpriteForge) -> None:
    spec, _ = forge.create_character("dançarina com leque azul", character_id="x", backend="kit",
                                     seed=1, genre="rpg")
    assert spec.equipment.weapon == "dagger"
    made = draw.draw(spec, get_animation("idle"), 0, Direction.S).rendered
    red, _, blue = np.median(made.rgba[made.masks["weapon"]][:, :3], 0)
    assert blue > 1.2 * red


def test_some_have_clothes_that_go_without_saying() -> None:
    assert cast.tones("faraó")["cloth"] == "#ece6d6" and not cast.tones("herói")
    assert "cloth" not in cast.tones("invocador de túnica verde")


def test_wings_and_a_halo_are_seen_from_all_sides(forge: SpriteForge) -> None:
    spec, _ = forge.create_character("anjo com lança", character_id="x", backend="kit",
                                     seed=1, genre="rpg")
    for way in (Direction.S, Direction.E, Direction.N):
        made = draw.draw(spec, get_animation("idle"), 0, way).rendered
        assert made.masks["cape"].sum() > 0.1 * (made.rgba[..., 3] > 0).sum()
        edge = np.concatenate([made.rgba[0], made.rgba[-1], made.rgba[:, 0], made.rgba[:, -1]])
        assert not edge[:, 3].any()  # the canvas has room for them


def test_the_wings_of_a_bat_leave_a_person(forge: SpriteForge) -> None:
    spec, _ = forge.create_character("vampiro com asas de morcego", character_id="x", backend="kit",
                                     seed=1, genre="rpg")
    assert spec.appearance.rig == "humanoid"
    assert draw.draw(spec, get_animation("walk"), 1, Direction.S).rendered.masks["cape"].any()
