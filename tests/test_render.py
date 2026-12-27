from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from spriteforge.animation.poses import BUILTIN, CORE, sample_pose
from spriteforge.domain.animation_spec import AnimationSpec, Keyframe
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.render.background import THEMES, background_layers, find_theme
from spriteforge.render.character import fit_body_scale, palette_for, render_character
from spriteforge.render.charms import CHARMS
from spriteforge.render.effects import EFFECTS, effect_frames, find_effect
from spriteforge.render.props import PROPS, build_prop
from spriteforge.render.scapes import SCAPES
from spriteforge.render.spells import SPELLS
from spriteforge.validation import metrics as m

GOLDEN = Path(__file__).parent / "golden.json"
PROMPTS = ["cavaleiro com capa", "mago", "arqueira", "slime", "fantasma", "morcego", "lobo"]


def spec_for(prompt: str, view: str = "topdown", size: int = 48) -> CharacterSpec:
    d = design_from_prompt(prompt, 1)
    spec = CharacterSpec(
        id="t", width=size, height=size, appearance=d.appearance, equipment=d.equipment,
        body=d.body, view=ViewSpec.preset(view))  # type: ignore[arg-type]
    spec.body_scale = fit_body_scale(spec)
    return spec


@pytest.mark.parametrize("prompt", PROMPTS)
def test_every_builtin_pose_draws_inside_the_canvas(prompt: str) -> None:
    spec = spec_for(prompt)
    for clip in CORE.values():
        for direction in (Direction.S, Direction.E):
            for i in range(clip.frames):
                image = render_character(spec, clip, i, direction).rendered.rgba
                assert m.solid(image).mean() > 0.02
                assert m.clipped_pixels(image) == 0, (clip.name, direction, i)


def test_directions_differ_and_rendering_repeats() -> None:
    spec = spec_for("cavaleiro com capa")
    views = [render_character(spec, BUILTIN["idle"], 0, d).rendered.rgba for d in Direction]
    assert len({v.tobytes() for v in views}) == 8
    again = render_character(spec, BUILTIN["idle"], 0, Direction.N).rendered.rgba
    assert np.array_equal(views[0], again)


def test_feet_stay_on_the_ground_in_side_view() -> None:
    spec = spec_for("heroi", "side", 64)
    bottoms = {
        (m.bbox(render_character(spec, BUILTIN["walk"], i, Direction.E).rendered.rgba) or (0,) * 4)[3]
        for i in range(8)}
    assert max(bottoms) - min(bottoms) <= 1


def test_layers_have_separate_masks() -> None:
    masks = render_character(spec_for("cavaleiro com capa"), BUILTIN["idle"], 0,
                             Direction.S).rendered.masks
    assert {"weapon", "off_hand", "cape", "headgear", "body"} <= set(masks)
    assert masks["weapon"].any()
    assert sum(x.astype(int) for x in masks.values()).max() == 1


def test_palette_covers_every_rendered_colour() -> None:
    from spriteforge.pixel.palette import violation_rate

    spec = spec_for("mago")
    spec.palette.max_colors = 256
    colours = palette_for(spec)
    for d in Direction:
        image = render_character(spec, BUILTIN["attack"], 2, d).rendered.rgba
        assert violation_rate(image, colours) == 0


def test_pose_sampling_loops_and_checks_joints() -> None:
    walk = BUILTIN["walk"]
    start, end = sample_pose(walk, 0.0), sample_pose(walk, 0.99999)
    assert all(abs(start[k] - end[k]) < 0.1 for k in start)
    bad = AnimationSpec(name="x", keyframes=[Keyframe(t=0, pose={"tentacle": 1})])
    with pytest.raises(ValueError, match="tentacle"):
        sample_pose(bad, 0)


def test_custom_animation_changes_the_pose() -> None:
    spec = spec_for("heroi")
    wave = AnimationSpec(name="wave", frames=2, keyframes=[
        Keyframe(t=0, pose={"arm_l": 0}), Keyframe(t=0.5, pose={"arm_l": 160})])
    a, b = (render_character(spec, wave, i, Direction.S).rendered.rgba for i in (0, 1))
    assert not np.array_equal(a, b)


def test_props_effects_and_backgrounds() -> None:
    for name, _, _ in PROPS:
        scene, materials, _ = build_prop("placa" if name == "sign" else name, 1)
        assert scene.prims and all(p.material in materials for p in scene.prims)
    assert build_prop("flibbertigibbet", 1)[2] is None
    for kind, _, colour, *_ in [*EFFECTS, *SPELLS, *CHARMS]:
        frames = effect_frames(kind, colour, 32, 32, 6, 1, True)
        assert len(frames) == 6 and max(f[..., 3].max() for f in frames) == 255
    for _, _, theme in THEMES:
        assert len(background_layers(theme, 64, 36, 1, False)) == 4


@pytest.mark.parametrize("text, kind, colour", [
    ("explosão de gelo", "explosion", "#7fd4f8"), ("bola de gelo", "projectile", "#7fd4f8"),
    ("tornado de fogo", "tornado", "#e8702a"), ("buraco negro", "black_hole", "#7a4ae0"),
    ("nuvem de veneno", "poison", "#7ac943"), ("onda de choque", "shockwave", "#e0b070"),
    ("raio", "lightning", "#6fb8ff"), ("magia", "magic", "#9a5ce0"), ("chuva", "rain", "#5f9fe0"),
    ("portal", "portal", "#8a5cf0"), ("sangue", "splat", "#c8283a"), ("gosma", "splat", "#7ac943"),
    ("parede de fogo", "flame_wall", "#e8702a"), ("chuva de flechas", "arrows", "#c89a5a"),
    ("escudo mágico", "dome", "#5fb8f8"), ("explosão nuclear", "mushroom_cloud", "#e8702a"),
    ("tempestade de areia", "sandstorm", "#dcae6a"), ("escudo quebrado", "shards", "#8fd8f0")])
def test_effects_are_named_in_plain_words(text: str, kind: str, colour: str) -> None:
    assert find_effect(text)[:2] == (kind, colour) and find_effect(text)[3]


@pytest.mark.parametrize("name", [name for name, _, _, again, _ in [*SPELLS, *CHARMS] if again])
def test_effects_that_repeat_have_no_jump(name: str) -> None:
    """The step from the last frame to the first is no larger than the other steps."""
    frames = [f[..., 3] > 0 for f in effect_frames(name, "#5f9fe0", 48, 48, 16, 1, True)]
    steps = [int((a ^ b).sum()) for a, b in zip(frames, [*frames[1:], frames[0]], strict=True)]
    assert steps[-1] <= max(steps[:-1]) * 1.35 + 12


@pytest.mark.parametrize(("text", "place"), [
    ("floresta", "forest"), ("montanha à noite", "alps"), ("montanha com neve", "snow"),
    ("pirâmides do Egito", "egypt"), ("velho oeste ao entardecer", "west"), ("templo japonês", "japan"),
    ("favela do Rio de Janeiro", "favela"), ("sertão nordestino", "sertao"), ("festa junina", "june"),
    ("cidade cyberpunk", "cyber"), ("cidade destruída", "wasteland"), ("cidade à noite", "city"),
    ("floresta encantada", "fungi"), ("floresta sombria", "witchwood"), ("navio pirata", "ocean"),
    ("fundo do mar", "sea"), ("interior de nave", "bridge"), ("nave espacial", "space"),
    ("sala do trono do castelo", "throne"), ("castelo medieval", "castle"), ("campo florido", "meadow")])
def test_places_are_named_in_plain_words(text: str, place: str) -> None:
    assert find_theme(text)[0] == place and find_theme(text)[2]


@pytest.mark.parametrize("place", list(SCAPES))
def test_places_fill_the_floor_and_repeat_sideways(place: str) -> None:
    theme = next(t for _, _, t in THEMES if t[2] == place)
    layers = [layer for _, layer in background_layers(theme, 160, 90, 2, False)]
    assert (np.max([x[-1, :, 3] for x in layers[1:]], axis=0) == 255).all()
    whole = layers[0][..., :3].astype(int)
    for layer in layers[1:]:
        whole = np.where(layer[..., 3:] > 0, layer[..., :3], whole)
    steps = np.abs(whole - np.roll(whole, 1, 1)).sum(-1).mean(0)
    assert steps[0] <= steps[1:].max() * 1.1 + 1  # the border is a column like any other


def _signature(image: np.ndarray) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def test_golden_sprites() -> None:
    """Small procedural fixtures. After an intended visual change run
    ``python -m tests.test_render`` and review the diff."""
    expected = json.loads(GOLDEN.read_text("utf-8"))
    actual = golden_values()
    assert actual.keys() == expected.keys()
    for name, (shape, area, _) in expected.items():
        assert actual[name][0] == shape
        # Floating-point libraries may move an edge pixel between platforms.
        assert abs(actual[name][1] - area) <= 3, name


def golden_values() -> dict[str, list[object]]:
    out: dict[str, list[object]] = {}
    for prompt in PROMPTS:
        image = render_character(spec_for(prompt, size=32), BUILTIN["walk"], 1, Direction.S)
        rgba = image.rendered.rgba
        out[prompt] = [list(rgba.shape), int(m.solid(rgba).sum()), _signature(rgba)]
    return out


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(golden_values(), indent=2, ensure_ascii=False) + "\n", "utf-8")
