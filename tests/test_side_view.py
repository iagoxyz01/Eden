"""Side-view pixel art: enemies, platform tiles, backgrounds, moving items and packs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spriteforge.domain.base import slugify
from spriteforge.domain.genres import FOE_CLIPS, GENRES, find_genre
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.engine import SpriteForge
from spriteforge.standalone import StandaloneResult, render_standalone
from spriteforge.tiles.autotile import BITS, MASK_TO_TILE


def make(task: str, prompt: str, w: int = 32, h: int = 32, **more: object) -> StandaloneResult:
    return render_standalone(GenerationRequest(
        task=task, prompt=prompt, width=w, height=h, view="side", style="pixel_art",  # type: ignore[arg-type]
        backend="procedural", **more), 7, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(("text", "rig"), [
    ("cogumelo", "mushroom"), ("tartaruga", "shell"), ("ouriço", "shell"), ("torreta", "turret"),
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
                                   "cidade", "espaço"])
def test_backgrounds_have_layers_that_repeat(theme: str) -> None:
    result = make("background", theme, 160, 90)
    assert len(result.frames) >= 4 and not any("reconhec" in w for w in result.warnings)
    whole = result.frames[-1].image
    assert (whole[..., 3] == 255).all()
    scene = whole[..., :3].astype(int)
    inside = np.abs(np.diff(scene, axis=1)).mean(axis=(0, 2))
    assert np.abs(scene[:, 0] - scene[:, -1]).mean() <= max(inside.max(), 12)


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
