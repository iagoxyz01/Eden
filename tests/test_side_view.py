"""Side-view pixel art: enemies, platform tiles, backgrounds, moving items and packs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spriteforge.animation.poses import BUILTIN, fluid
from spriteforge.config import Settings
from spriteforge.domain.base import slugify
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.genres import FOE_CLIPS, GENRES, find_genre
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.engine import SpriteForge
from spriteforge.level import character_for
from spriteforge.render.background import find_theme
from spriteforge.render.character import (
    CharacterFrame,
    fit_body_scale,
    render_character,
    strike_boxes,
)
from spriteforge.standalone import StandaloneResult, render_standalone
from spriteforge.tiles.autotile import BITS, MASK_TO_TILE


def make(task: str, prompt: str, w: int = 32, h: int = 32, **more: object) -> StandaloneResult:
    return render_standalone(GenerationRequest(
        task=task, prompt=prompt, width=w, height=h, view="side", style="pixel_art",  # type: ignore[arg-type]
        backend="procedural", **more), 7, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(("text", "rig"), [
    ("cogumelo", "mushroom"), ("tartaruga", "shell"), ("ouriço", "hedgehog"), ("torreta", "turret"),
    ("drone vermelho", "drone"), ("peixe", "fish"), ("mecha verde", "mecha"),
    ("robô gigante", "mecha"), ("robô", "humanoid"),
    ("encouraçado espacial", "battleship"), ("rei dos slimes", "slime"), ("rei cogumelo", "mushroom"),
    ("rei", "humanoid"), ("guerreiro com chapéu de cogumelo", "humanoid")])
def test_side_enemies_are_understood(text: str, rig: str) -> None:
    assert design_from_prompt(text, 1).appearance.rig == rig


@pytest.mark.parametrize("foe", ["cogumelo", "tartaruga", "torreta", "drone", "peixe", "mecha",
                                 "encouraçado", "rei dos slimes"])
def test_side_enemies_move_inside_the_canvas(forge: SpriteForge, foe: str) -> None:
    forge.create_character(foe, character_id="foe", seed=1, width=64, height=64, view="side")
    made = forge.generate(GenerationRequest(
        task="character_animation", character_id="foe", animations=list(FOE_CLIPS), frames=4))
    clips: dict[str, list[bytes]] = {}
    for f in made.metadata.frames:
        with Image.open(Path(made.directory) / "frames" / f"{f.name}.png") as opened:
            image = np.array(opened.convert("RGBA"))
        clips.setdefault(f.animation or "", []).append(image.tobytes())
        assert image[..., 3].any()
        edge = np.concatenate([image[0, :, 3], image[:, 0, 3], image[:, -1, 3]])
        assert not edge.any(), (foe, f.name)
    assert set(clips) == set(FOE_CLIPS)
    assert all(len(set(images)) > 1 for images in clips.values())


@pytest.mark.parametrize("prompt", ["grama sobre terra", "neve sobre terra", "pedra", "tijolo", "areia"])
def test_platform_tiles_join(prompt: str) -> None:
    result = make("tileset", prompt)
    assert len(result.frames) == 47
    middle = result.frames[MASK_TO_TILE[255]].image
    alone = result.frames[MASK_TO_TILE[0]].image
    assert middle[..., 3].all() and not alone[0, 0, 3]
    # A seam between two filled tiles is no harder than the drawing inside one.
    ground = middle[..., :3].astype(int)
    inside = np.abs(np.diff(ground, axis=1)).mean(axis=(0, 2)).max()
    assert np.abs(ground[:, 0] - ground[:, -1]).mean() <= inside + 4
    # The left and the right end of a ledge meet the piece between them.
    left, centre, right = (result.frames[MASK_TO_TILE[m]].image for m in _row())
    assert (left[..., 3][:, -1] == centre[..., 3][:, 0]).all()
    assert (centre[..., 3][:, -1] == right[..., 3][:, 0]).all()


def _row() -> tuple[int, int, int]:
    return BITS["E"], BITS["E"] | BITS["W"], BITS["W"]


def test_one_material_fills_the_whole_side_tile() -> None:
    colours = {p: make("tileset", p).frames[MASK_TO_TILE[255]].image[..., :3].mean(axis=(0, 1))
               for p in ("pedra", "pedra sobre terra")}
    assert np.abs(colours["pedra"] - colours["pedra sobre terra"]).max() > 20


@pytest.mark.parametrize("theme", ["floresta", "noite", "deserto", "caverna", "neve", "por do sol",
                                   "cidade", "espaço", "praia", "fundo do mar", "pântano",
                                   "ilhas voadoras", "castelo", "fazenda", "selva", "cemitério", "vila",
                                   "fábrica", "mundo de doces", "outono", "cerejeiras",
                                   "castelo à noite", "praia ao entardecer"])
def test_backgrounds_have_layers_that_repeat(theme: str) -> None:
    result = make("background", theme, 160, 90)
    assert len(result.frames) >= 4 and not any("reconhec" in w for w in result.warnings)
    whole = result.frames[-1].image
    assert (whole[..., 3] == 255).all()
    scene = whole[..., :3].astype(int)
    inside = np.abs(np.diff(scene, axis=1)).mean(axis=(0, 2))
    assert np.abs(scene[:, 0] - scene[:, -1]).mean() <= max(inside.max(), 12)


@pytest.mark.parametrize("prompt, name", [
    ("praia à noite", "beach"), ("floresta à noite", "night"), ("cidade à noite", "city"),
    ("masmorra do castelo", "cave"), ("fazenda ao entardecer", "farm"), ("caverna à noite", "cave"),
    ("submarino no fundo do mar", "sea"), ("noite de lua cheia", "night")])
def test_a_background_keeps_its_place_at_any_hour(prompt: str, name: str) -> None:
    assert find_theme(prompt)[::2] == (name, True)


def test_night_falls_on_a_place_but_its_lamps_shine() -> None:
    day, night = (make("background", p, 160, 90).frames[2].image for p in ("vila", "vila à noite"))
    lamp = [(image[..., :3] == (255, 223, 140)).all(-1).sum() for image in (day, night)]
    light = [image[image[..., 3] > 0][:, :3].mean() for image in (day, night)]
    assert light[1] < light[0] * 0.7 and lamp[1] > 0


@pytest.mark.parametrize("prompt", ["moeda girando", "bandeira tremulando", "tocha animada",
                                    "coração pulsando", "poção flutuando"])
def test_items_move_in_a_loop(prompt: str) -> None:
    result = make("object", prompt)
    assert len(result.frames) == 8 and all(f.loop and f.animation for f in result.frames)
    assert len({f.pivot for f in result.frames}) == 1
    assert len({f.image.tobytes() for f in result.frames}) >= 3
    still = make("object", prompt.split()[0])
    assert len(still.frames) == 1


def test_frame_count_asks_for_motion() -> None:
    assert len(make("object", "moeda", frames=6).frames) == 6


def test_vehicles_show_their_side() -> None:
    image = make("object", "tanque de guerra", 64, 64).frames[0].image
    ys, xs = np.nonzero(image[..., 3])
    assert np.ptp(xs) > np.ptp(ys) * 1.5


@pytest.mark.parametrize(("text", "name"), [
    ("jogo de nave lateral", "nave_lateral"), ("nave de lado", "nave_lateral"),
    ("jogo de nave", "nave")])
def test_side_ships_have_their_own_pack(text: str, name: str) -> None:
    found = find_genre(text)
    assert found and found.name == name


def test_enemies_come_with_the_hero_when_asked(forge: SpriteForge) -> None:
    game = GENRES["rpg_turnos"]
    made = forge.create_game("rpg_turnos", "mago", character_id="mago", seed=1, size=48, extras=False,
                             foes=True, backend="procedural")
    assert len(made) == 2 + len(game.foes)
    assert made[-1].metadata.width == 2 * made[0].metadata.width
    assert {m.metadata.character_id for m in made} == {
        "mago", *(f"mago_{n}" for n in ("goblin", "esqueleto", "lobo", "slime_roxo", "orc")),
        f"mago_{slugify(game.boss)}"}


def drawn(prompt: str, clip: str, index: int, genre: str = "plataforma") -> CharacterFrame:
    game = GENRES[genre]
    design = design_from_prompt(prompt, 1, tall=game.tall, weapon_hint=game.weapon)
    spec = CharacterSpec(id="t", width=64, height=64, view=ViewSpec.preset("side"), genre=genre,
                         appearance=design.appearance, equipment=design.equipment, body=design.body)
    spec.body_scale = fit_body_scale(spec)
    return render_character(spec, BUILTIN[clip], index, Direction.E)


def test_a_blade_leaves_a_trail_only_while_it_strikes() -> None:
    clip = BUILTIN["attack"]
    trails = [i for i in range(clip.frames)
              if "trail" in drawn("cavaleiro com espada", "attack", i).rendered.masks]
    assert trails and all(clip.phase(i) == "active" for i in trails)
    assert "trail" not in drawn("arqueiro com arco", "attack", 3).rendered.masks
    assert "trail" not in drawn("soldado moderno", "attack", 2, "tiro").rendered.masks


def test_the_trail_does_not_grow_the_hurtbox() -> None:
    frame = drawn("cavaleiro com espada", "attack", 3)
    game = CharacterSpec(id="t", width=64, height=64)
    hurt, _ = strike_boxes(game, BUILTIN["attack"], frame, True)
    trail = np.nonzero(frame.rendered.masks["trail"])[1].max()
    assert hurt and hurt[2] <= trail


def test_soldiers_fire_and_carry_the_rifle_in_both_hands() -> None:
    shot = [drawn("soldado moderno", "attack", i, "tiro").rendered.masks for i in range(6)]
    assert any("flash" in m and m["flash"].any() for m in shot)
    for clip in ("idle", "walk", "run"):
        for i in range(BUILTIN[clip].frames):
            at = drawn("soldado moderno", clip, i, "tiro").joints
            assert abs(at["wrist_l"][1] - at["wrist_r"][1]) < 12, (clip, i)
            assert at["wrist_l"][0] > at["shoulder_r"][0], (clip, i)  # the front hand is on the barrel


@pytest.mark.parametrize("genre", ["rpg_turnos", "acao"])
def test_a_long_weapon_does_not_shrink_its_owner(genre: str) -> None:
    """It slides over the floor instead of sinking in, which used to cost the body half its size."""
    size = {}
    for text in ("ladrão sem arma", "cavaleiro com espada", "guerreira com espada grande"):
        design = design_from_prompt(text, 1)
        size[text] = fit_body_scale(CharacterSpec(
            id="t", width=96, height=96, view=ViewSpec.preset(GENRES[genre].view), genre=genre,
            appearance=design.appearance, equipment=design.equipment, body=design.body))
    assert min(size.values()) > 0.6 * max(size.values()), size


@pytest.mark.parametrize("weapon", ["espada", "espada grande", "tridente", "foice"])
def test_blades_stay_above_the_floor(weapon: str) -> None:
    for clip in ("attack", "combo_3", "thrust"):
        for i in range(BUILTIN[clip].frames):
            frame = drawn(f"guerreiro com {weapon}", clip, i, "rpg_turnos")
            assert frame.anchors["weapon_tip"].y <= frame.anchors["feet"].y, (weapon, clip, i)


@pytest.mark.parametrize("name", list(BUILTIN))
def test_fluid_clips_add_drawings_and_keep_the_timing(name: str) -> None:
    plain, more = BUILTIN[name], fluid(BUILTIN[name])
    lasts = [[c.duration(i) for i in range(c.frames)] for c in (plain, more)]
    assert sum(lasts[0]) == sum(lasts[1])
    assert {plain.time(i) for i in range(plain.frames)} <= {more.time(i) for i in range(more.frames)}
    assert max(lasts[1][:-1], default=0) <= max(80, max(lasts[0]) // 2 + 1)
    if plain.active:
        assert "active" in [more.phase(i) for i in range(more.frames)]
    type(more).model_validate(more.model_dump())


def test_side_games_in_pixel_art_come_out_fluid(tmp_path: Path) -> None:
    forge = SpriteForge(Settings(home=tmp_path))
    forge.create_character("ninja azul", character_id="ninja", genre="corrida_infinita")
    assert forge.genre_requests("corrida_infinita", "ninja")[0].fluid
    assert not forge.genre_requests("luta", "ninja")[0].fluid
    counts = [len(forge.generate(GenerationRequest(
        task="character_animation", character_id="ninja", animations=["idle"], directions=[Direction.E],
        fluid=on)).metadata.frames) for on in (False, True)]
    assert counts == [4, 8]


def test_each_place_has_its_own_earth() -> None:
    inside = [make("tileset", f"{crust} sobre terra").frames[MASK_TO_TILE[255]].image
              for crust in ("grama", "areia", "neve")]
    red, blue = ([float(tile[..., c].mean()) for tile in inside] for c in (0, 2))
    assert red[1] - blue[1] > red[0] - blue[0] + 20  # sandstone is more yellow than soil
    assert blue[2] > red[2]  # cold soil under the snow


@pytest.mark.parametrize("clip", ["jump", "fall"])
def test_the_hand_leaves_the_face_free_in_the_air(clip: str) -> None:
    spec = character_for("ninja sem arma", 96, "plataforma", (clip,))
    for i in range(1, BUILTIN[clip].frames):
        joints = render_character(spec, BUILTIN[clip], i, Direction.E).joints
        assert joints["wrist_l"][1] > joints["nose"][1] + 2


@pytest.mark.parametrize("prompt", ["caranguejo", "slime", "olho voador", "fantasma"])
def test_round_foes_show_their_face_from_the_side(prompt: str) -> None:
    spec = character_for(prompt, 64, "plataforma", ("idle",))
    seen = [int(render_character(spec, BUILTIN["idle"], 0, d).rendered.masks["face"].sum())
            for d in (Direction.E, Direction.W)]
    spec.view = ViewSpec.preset("side").model_copy(update={"kind": "topdown"})
    edge = int(render_character(spec, BUILTIN["idle"], 0, Direction.E).rendered.masks["face"].sum())
    assert min(seen) > edge
