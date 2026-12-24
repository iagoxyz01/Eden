from __future__ import annotations

import numpy as np
import pytest

from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import normalise
from spriteforge.engine import SpriteForge
from spriteforge.scenery import effects, objects, scene, sky, terrain, weather
from spriteforge.scenery.light import HOURS, dye
from spriteforge.scenery.pieces import FOLDER, index, piece, resized
from spriteforge.tiles.autotile import MASK_TO_TILE, neighbour_mask


def ask(forge: SpriteForge, task: str, prompt: str, w: int = 128, h: int = 128, **more: object):  # type: ignore[no-untyped-def]
    return forge.generate(GenerationRequest(
        task=task, prompt=prompt, width=w, height=h, style="anime", seed=3, **more))  # type: ignore[arg-type]


def need(*names: str) -> None:
    """The pieces are painted in rounds: what is not in the program yet cannot be tested."""
    missing = [n for n in names if n not in index()]
    if missing:
        pytest.skip(f"not painted yet: {', '.join(missing)}")


def seam(image: np.ndarray) -> float:
    """How much more the picture jumps across its two ends than inside."""
    flat = image[..., :3].astype(float) * (image[..., 3:] / 255)
    steps = np.abs(np.diff(flat, axis=1)).mean((0, 2))
    return float(np.abs(flat[:, 0] - flat[:, -1]).mean() - np.percentile(steps, 99))


def test_every_piece_is_whole_and_known() -> None:
    known = index()
    assert {p.stem for p in FOLDER.glob("*.webp")} == set(known)
    used = {t.name for t in objects.THINGS} | {n for p in scene.PLACES for n in p.pieces}
    used |= {n for n, _, _ in terrain.GROUNDS}
    assert not {n for n in known if not n.startswith("tex_")} - used, "a piece that nothing uses"
    for name, facts in known.items():
        image = piece(name)
        assert image.shape[:2] == (facts["height"], facts["width"])
        if name.endswith("_mid") or name.startswith("chao_"):
            assert 0 < facts["ground"] < facts["height"]


@pytest.mark.parametrize("effect", effects.EFFECTS, ids=lambda e: e.name)
def test_effects_draw_in_the_colour_asked(effect: effects.Effect) -> None:
    made = effects.frames(effect, effect.tones, 64, 64, 6, 1)
    assert len(made) == 6 and max(f[..., 3].max() for f in made) > 200
    again = effects.frames(effect, effect.tones, 64, 64, 6, 1)
    assert all(np.array_equal(a, b) for a, b in zip(made, again, strict=True))
    if effect.loop:  # the step from the last frame to the first is like any other
        steps = [np.abs(made[i].astype(int) - made[i - 1]).mean() for i in range(6)]
        assert steps[0] <= 1.6 * max(steps[1:])


@pytest.mark.parametrize(("prompt", "name"), [
    ("explosão de gelo", "explosion"), ("bola de fogo", "projectile"), ("raio laser verde", "beam"),
    ("escudo mágico", "shield"), ("espinhos de gelo", "ice_spikes"), ("subiu de nível", "level_up"),
    ("poeira", "dust"), ("cura", "heal"), ("portal roxo", "portal"), ("fogueira acesa", "fire")])
def test_effects_are_read_from_the_text(prompt: str, name: str) -> None:
    effect, tones = effects.find(prompt)
    assert effect and effect.name == name and len(tones) == 4


def test_element_and_colour_change_an_effect() -> None:
    assert effects.find("explosão de gelo")[1] != effects.find("explosão")[1]
    assert effects.find("explosão roxa")[1] != effects.find("explosão")[1]
    assert effects.find("xyz")[0] is None


@pytest.mark.parametrize(("prompt", "place", "hour"), [
    ("floresta ao entardecer", "floresta", "entardecer"),
    ("cidade à noite com chuva", "cidade", "noite"),
    ("uma caverna", "caverna", "dia"), ("vulcão", "vulcao", "sombrio"),
    ("cemitério", "cemiterio", "noite")])
def test_places_and_hours(prompt: str, place: str, hour: str) -> None:
    need(*next(p for p in scene.PLACES if p.name == place).pieces)
    found = scene.find_place(prompt)
    assert found and found.name == place
    assert scene.find_hour(normalise(prompt), found).name == hour


def test_scene_layers_repeat_and_say_how_they_move(forge: SpriteForge) -> None:
    result = ask(forge, "background", "floresta à noite com chuva, baú e barril", 320, 180)
    facts = result.metadata.scene
    assert facts and facts["hour"] == "noite"
    names = [layer["frame"] for layer in facts["layers"]]
    assert names == ["ceu", "nuvens", "fundo", "meio", "objetos", "chao", "chuva"]
    assert [x["parallax"] for x in facts["layers"]] == sorted(x["parallax"] for x in facts["layers"])
    frames = {f.name: f for f in result.metadata.frames}
    assert (frames["cena"].w, frames["cena"].h) == (320, 180)
    assert result.metadata.validation and result.metadata.validation.passed
    found = scene.find_place("floresta")
    assert found
    for layer in scene.compose("floresta com névoa", found, 320, 180, 5).layers:
        assert seam(layer.image) < 6, layer.name


def test_the_seed_changes_a_scene() -> None:
    place = scene.find_place("floresta")
    assert place
    a, b, c = (scene.compose("floresta", place, 160, 90, s).full for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_sky_and_weather_wrap() -> None:
    for hour in HOURS.values():
        assert seam(sky.clouds(hour, 240, 100, 3)) < 8
    for kind in weather.KINDS:
        layer = weather.layer(kind, 120, 80, 2)
        assert layer[..., 3].max() > 60
        assert seam(layer) < 12 and seam(layer.transpose(1, 0, 2)) < 12


@pytest.mark.parametrize(("prompt", "name"), [
    ("baú de madeira", "bau"), ("carro azul", "carro"), ("espada com rubi", "espada"),
    ("nave espacial", "nave"), ("bola de futebol", "bola_futebol"), ("ícone de poção", "pocao")])
def test_objects_are_read_from_the_text(prompt: str, name: str) -> None:
    if next(t for t in objects.THINGS if t.name == name).turn is None:
        need(name)
    found = objects.find(prompt)
    assert found and found.name == name


def test_objects_in_a_scene_have_their_own_colours() -> None:
    named = objects.with_colours("floresta à noite com carro azul, espada verde e barril")
    assert [(t.name, bool(c)) for t, c in named] == [
        ("carro", True), ("espada", True), ("barril", False)]
    assert named[0][1] != named[1][1]


ARMS = [t for t in objects.THINGS if t.turn is not None]


@pytest.mark.parametrize("thing", ARMS, ids=lambda t: t.name)
def test_weapons_are_those_of_the_fighters(thing: objects.Thing) -> None:
    found = objects.find(thing.name)
    assert found == thing
    plain, dyed = (objects.draw(thing, c, 120, 120) for c in (None, "#3a68c4"))
    assert (plain[..., 3] > 128).sum() > 300
    assert np.array_equal(plain[..., 3], dyed[..., 3]) and not np.array_equal(plain, dyed)


def test_an_object_takes_the_colour_and_stands_on_its_pivot(forge: SpriteForge) -> None:
    red, blue = (ask(forge, "object", f"carro {c}", view="side") for c in ("vermelho", "azul"))
    frame = red.metadata.frames[0]
    assert frame.bbox and abs(frame.pivot[1] - frame.bbox[3]) <= 2
    assert frame.bbox == blue.metadata.frames[0].bbox
    assert red.metadata.content_sha256 != blue.metadata.content_sha256


def test_directions_that_were_not_painted_use_the_model(forge: SpriteForge) -> None:
    sides = ask(forge, "object", "carro azul", directions=["E", "W"])
    assert [f.name for f in sides.metadata.frames] == ["carro_azul_E", "carro_azul_W"]
    around = ask(forge, "object", "carro azul", 64, 64, directions=["N", "S", "E", "W"])
    assert len(around.metadata.frames) == 4


def test_dye_keeps_light_and_leaves_the_rest() -> None:
    image = np.zeros((1, 3, 4), np.uint8)
    image[0] = [(200, 40, 40, 255), (100, 20, 20, 255), (120, 120, 120, 255)]
    made = dye(image, ((345, 375),), "#3a68c4")
    assert made[0, 0, 2] > made[0, 0, 0] and made[0, 0].sum() > made[0, 1].sum()
    assert np.array_equal(made[0, 2], image[0, 2])


def test_resized_has_no_dark_fringe() -> None:
    image = np.zeros((64, 64, 4), np.uint8)
    image[16:48, 16:48] = (250, 250, 250, 255)
    small = resized(image, 13, 13)
    assert small[small[..., 3] > 0][:, :3].min() > 240


def test_platform_pieces_join(forge: SpriteForge) -> None:
    result = ask(forge, "object", "plataforma de grama", 192, 64)
    assert [f.name.rsplit("_", 1)[1] for f in result.metadata.frames] == [
        "esquerda", "meio", "direita", "inteira"]
    parts = terrain.platform("plataforma de grama", 240, 80, 2)
    assert parts
    left, middle, right, _ = (im for _, im in parts)
    assert seam(np.concatenate([middle, middle], 1)) < 6
    assert np.abs(left[:, -1].astype(int) - middle[:, -1]).mean() < 8
    assert (right[..., 3] > 0).any()


def side_materials() -> set[str]:
    return {m for m in terrain.MATERIALS if terrain.MATERIALS[m] in index()}


@pytest.mark.parametrize("material", list(terrain.MATERIALS))
def test_side_tiles_join(forge: SpriteForge, material: str) -> None:
    if material not in side_materials():
        pytest.skip("not painted yet")
    size = 32
    result = ask(forge, "tileset", "", size, size, view="side", tileset={
        "material": material, "base": None, "tile_size": size, "seed": 2})
    assert result.metadata.validation and result.metadata.validation.passed
    assert result.metadata.tileset and result.metadata.tileset["view"] == "side"
    assert len(result.metadata.frames) == 47
    cells = np.ones((3, 3), bool)
    assert MASK_TO_TILE[neighbour_mask(cells, 1, 1)] == 46


def test_painted_textures_make_top_down_tiles(forge: SpriteForge) -> None:
    result = ask(forge, "tileset", "grama sobre terra", 48, 48)
    assert result.metadata.validation and result.metadata.validation.passed


def test_pixel_art_still_has_its_own_drawing(forge: SpriteForge) -> None:
    result = forge.generate(GenerationRequest(task="object", prompt="baú", width=48, height=48, seed=1))
    assert result.metadata.alpha_policy == "binary" and result.metadata.palette_locked
