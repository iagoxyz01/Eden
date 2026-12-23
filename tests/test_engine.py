from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spriteforge.backends.base import BackendUnavailable
from spriteforge.domain.animation_spec import AnimationSpec, Keyframe
from spriteforge.domain.metadata import GenerationRequest, GenerationResult
from spriteforge.domain.tileset_spec import TilesetSpec
from spriteforge.domain.view_spec import Direction
from spriteforge.engine import SpriteForge
from spriteforge.packing.atlas import SpriteFrame, pack
from spriteforge.refine import canvas_capacity, plan_canvas
from spriteforge.storage.cache import ImageCache, cache_key
from spriteforge.storage.images import read_image, write_png


def walk(forge: SpriteForge, backend: str = "procedural", **more: object) -> GenerationResult:
    values: dict[str, object] = {
        "task": "character_animation", "character_id": "knight", "animations": ["walk"],
        "directions": ["S", "E"], "frames": 4, "backend": backend}
    return forge.generate(GenerationRequest(**{**values, **more}))  # type: ignore[arg-type]


def frame(result: GenerationResult, name: str) -> np.ndarray:
    return read_image(Path(result.directory) / "frames" / f"{name}.png")


def test_character_is_persisted(forge: SpriteForge, knight: str) -> None:
    spec = forge.workspace.load_character(knight)
    assert spec.equipment.weapon == "sword" and spec.equipment.cape
    assert spec.palette.locked and spec.anchors["feet"]
    with pytest.raises(FileExistsError):
        forge.create_character("x", character_id=knight)


@pytest.mark.parametrize("backend", ["procedural", "mock"])
def test_animation_end_to_end(forge: SpriteForge, knight: str, backend: str) -> None:
    result = walk(forge, backend)
    meta = result.metadata
    assert len(meta.frames) == 8
    assert meta.validation is not None and meta.validation.passed
    assert meta.validation.value("palette_violation_rate") == 0
    assert meta.validation.value("pivot_jitter") == 0
    assert len({f.pivot for f in meta.frames}) == 1
    assert len({f.seed for f in meta.frames}) == 8
    folder = Path(result.directory)
    atlas = json.loads((folder / f"{meta.name}.json").read_text("utf-8"))
    sheet = read_image(folder / atlas["image"])
    for item in atlas["frames"]:
        cut = sheet[item["y"]: item["y"] + item["h"], item["x"]: item["x"] + item["w"]]
        assert np.array_equal(cut, read_image(folder / "frames" / f"{item['name']}.png"))
        assert item["pivot"] == {"x": 24.0, "y": 37.0}
    with Image.open(folder / "preview_walk.gif") as gif:
        assert gif.n_frames == 4


def test_same_request_gives_same_asset(forge: SpriteForge, knight: str) -> None:
    a, b = walk(forge, profile="deterministic"), walk(forge, profile="deterministic")
    assert a.asset_id == b.asset_id
    assert a.metadata == b.metadata


def test_neural_path_uses_the_cache(
    forge: SpriteForge, knight: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spriteforge.backends.mock import MockBackend

    first = walk(forge, "mock")
    monkeypatch.setattr(MockBackend, "generate", lambda *a: pytest.fail("should be cached"))
    assert walk(forge, "mock").metadata.content_sha256 == first.metadata.content_sha256


def test_mirroring_rules(forge: SpriteForge, knight: str) -> None:
    ask = {"directions": ["E", "W"]}
    assert not any(f.mirrored_from for f in walk(forge, **ask).metadata.frames)
    forge.create_character("slime", character_id="blob", allow_mirroring=True, width=32, height=32)
    result = walk(forge, character_id="blob", **ask)
    mirrored = [f for f in result.metadata.frames if f.mirrored_from]
    assert len(mirrored) == 4
    assert np.array_equal(frame(result, "walk_W_01"), frame(result, "walk_E_01")[:, ::-1])
    forge.create_character("cavaleiro", character_id="armed", allow_mirroring=True)
    assert not forge.can_mirror(forge.workspace.load_character("armed"))


@pytest.mark.parametrize("backend", ["procedural", "mock"])
def test_regenerating_a_box_keeps_everything_else(
    forge: SpriteForge, knight: str, backend: str
) -> None:
    before = walk(forge, "mock")
    after = forge.regenerate(before.asset_id, ["walk_S_01"], region="bbox", bbox=(10, 8, 30, 24),
                             seed=99, backend=backend)
    assert after.metadata.parent_asset == before.asset_id
    old, new = frame(before, "walk_S_01"), frame(after, "walk_S_01")
    inside = np.zeros(old.shape[:2], bool)
    inside[8:24, 10:30] = True
    assert np.array_equal(old[~inside], new[~inside])
    assert not np.array_equal(old[inside], new[inside])
    for f in before.metadata.frames:
        if f.name != "walk_S_01":
            assert np.array_equal(frame(before, f.name), frame(after, f.name))
    assert [f.pivot for f in after.metadata.frames] == [f.pivot for f in before.metadata.frames]


def test_equipment_swap_changes_only_the_weapon_layer(forge: SpriteForge, knight: str) -> None:
    before = walk(forge)
    spec = forge.edit_equipment(knight, weapon="axe")
    assert spec.version == 2
    after = forge.regenerate(before.asset_id, ["all"], region="layer", layer="weapon")
    assert after.metadata.validation is not None and after.metadata.validation.passed
    changed = [(frame(before, f.name) != frame(after, f.name)).any(-1).mean()
               for f in after.metadata.frames]
    assert max(changed) > 0
    assert max(changed) < 0.25


def test_regenerate_rejects_bad_input(forge: SpriteForge, knight: str) -> None:
    asset = walk(forge).asset_id
    with pytest.raises(ValueError, match="unknown frames"):
        forge.regenerate(asset, ["nope"])
    with pytest.raises(ValueError, match="bbox"):
        forge.regenerate(asset, ["walk_S_00"], region="bbox", bbox=(0, 0, 999, 5))
    with pytest.raises(ValueError, match="layer must be"):
        forge.regenerate(asset, ["walk_S_00"], region="layer", layer="wings")


def test_validation_sees_manual_edits(forge: SpriteForge, knight: str) -> None:
    result = walk(forge)
    path = Path(result.directory) / "frames" / "walk_S_00.png"
    image = read_image(path)
    image[20:22, 20:22] = (255, 0, 255, 255)
    write_png(path, image)
    report = forge.validate_asset(result.asset_id)
    assert not report.passed
    assert report.failed_frames == ["walk_S_00"]


def test_model_sheet_approval(forge: SpriteForge, knight: str) -> None:
    sheet = forge.generate(GenerationRequest(
        task="model_sheet", character_id=knight, backend="mock"))
    assert "reference_hd.png" in sheet.files
    spec = forge.approve_references(sheet.asset_id)
    assert len(spec.reference_hashes) == 5
    assert walk(forge).metadata.reference_hashes == spec.reference_hashes
    victim = forge.workspace.character_dir(knight) / "references" / f"{spec.reference_hashes[0]}.png"
    victim.write_bytes(b"changed")
    with pytest.raises(LookupError, match="was changed"):
        walk(forge)


@pytest.mark.parametrize("backend", ["procedural", "mock"])
@pytest.mark.parametrize(("task", "prompt"), [
    ("object", "baú"), ("object", "dragão"), ("vfx", "fogo"), ("ui", "botão"),
    ("background", "noite"), ("tileset", "água sobre areia")])
def test_standalone_tasks(forge: SpriteForge, task: str, prompt: str, backend: str) -> None:
    result = forge.generate(GenerationRequest(
        task=task, prompt=prompt, backend=backend, width=32, height=32, seed=4))  # type: ignore[arg-type]
    assert result.metadata.validation is not None and result.metadata.validation.passed
    if prompt == "dragão" and backend == "procedural":
        assert result.metadata.warnings


def test_smooth_styles_have_soft_alpha(forge: SpriteForge) -> None:
    forge.create_character("mago", character_id="m", style="painted", width=64, height=64)
    result = walk(forge, character_id="m")
    assert result.metadata.alpha_policy == "continuous"
    alpha = frame(result, "walk_S_00")[..., 3]
    assert ((alpha > 0) & (alpha < 255)).any()


def test_custom_and_generative_motion(forge: SpriteForge, knight: str) -> None:
    clip = AnimationSpec(name="wave", frames=3, mode="generative_motion", keyframes=[
        Keyframe(t=0), Keyframe(t=0.5, pose={"arm_l": 150})])
    ask = {"animations": ["wave"], "custom_animation": clip}
    with pytest.raises(BackendUnavailable, match="motion"):
        walk(forge, **ask)
    result = walk(forge, "mock", **ask)
    assert result.metadata.experimental and result.metadata.warnings


def test_godot_and_unity_exports(forge: SpriteForge, knight: str) -> None:
    result = walk(forge)
    folder, name = Path(result.directory), result.metadata.name
    frames = (folder / f"{name}_frames.tres").read_text("utf-8")
    assert frames.count("AtlasTexture") == 8
    assert '&"walk_E"' in frames
    assert "offset = Vector2(-24, -37)" in (folder / f"{name}.tscn").read_text("utf-8")
    unity = json.loads((folder / f"{name}.unity.json").read_text("utf-8"))
    top = next(s for s in unity["sprites"] if s["name"] == "walk_S_00")
    assert top["y"] == 48  # first row of a two-row sheet, counted from the bottom
    assert top["pivotY"] == pytest.approx(1 - 37 / 48, abs=1e-5)
    tiles = forge.generate(GenerationRequest(task="tileset", tileset=TilesetSpec(tile_size=16)))
    text = (Path(tiles.directory) / "tileset_tileset.tres").read_text("utf-8")
    assert text.count("/terrain = 0") == 47


def test_pack_checks() -> None:
    image = np.zeros((4, 4, 4), np.uint8)
    frames = [SpriteFrame(f"f{i}", image, (2, 4), index=i) for i in range(5)]
    sheet, meta = pack(frames, columns=2, padding=1)
    assert sheet.shape == (14, 9, 4)
    assert (meta[3].x, meta[3].y) == (5, 5)
    with pytest.raises(ValueError, match="unique"):
        pack([frames[0], frames[0]])


@pytest.mark.parametrize("count", [1, 4, 8, 9])
@pytest.mark.parametrize("size", [(16, 16), (24, 24), (50, 50), (64, 96), (128, 128)])
def test_canvas_plan(count: int, size: tuple[int, int]) -> None:
    count = min(count, canvas_capacity(*size, 1024, 9))
    columns, rows, zoom = plan_canvas(count, *size, 1024)
    assert columns * rows >= count
    assert columns * size[0] * zoom <= 1024 and rows * size[1] * zoom <= 1024
    assert size[0] * zoom % 16 == 0 and size[1] * zoom % 16 == 0


def test_cache_key_changes_with_every_input(tmp_path: Path) -> None:
    base = {"seed": 1, "spec": "a", "model": "m", "revision": "r", "dtype": "f16", "scheduler": "e"}
    keys = {cache_key(**base)} | {cache_key(**{**base, k: "other"}) for k in base}
    assert len(keys) == 7
    cache = ImageCache(tmp_path)
    image = np.full((2, 2, 4), 9, np.uint8)
    cache.put(cache_key(**base), image)
    stored = cache.get(cache_key(**base))
    assert stored is not None and np.array_equal(stored, image)
    with pytest.raises(ValueError):
        cache.get("../../etc/passwd")


def test_direction_mirror_pairs() -> None:
    assert Direction.NE.mirrored is Direction.NW
    assert Direction.S.mirrored is Direction.S


def test_a_file_from_another_version_does_not_hide_the_rest(forge: SpriteForge, knight: str) -> None:
    other = forge.workspace.root / "characters" / "other" / "spec.json"
    other.parent.mkdir()
    other.write_text('{"id": "other", "field_from_the_future": 1}', "utf-8")
    assert [c.id for c in forge.workspace.list_characters()] == [knight]


def test_a_large_sheet_shares_cells() -> None:
    """Many clips of a large fighter hold the same pose; the texture has a limit."""
    def frame(clip: int, index: int) -> SpriteFrame:
        image = np.zeros((600, 500, 4), np.uint8)
        image[100:500, 100: 200 + clip] = 255
        return SpriteFrame(f"{clip}_{index}", image, (250, 590), f"clip{clip}", index=index)

    frames = [frame(clip, i) for clip in range(20) for i in range(3)]
    sheet, meta = pack(frames)
    assert sheet.shape[0] * sheet.shape[1] < 30 * 600 * 500
    for f, m in zip(frames, meta, strict=True):
        assert np.array_equal(sheet[m.y: m.y + m.h, m.x: m.x + m.w], f.image)


def test_a_huge_sheet_loses_its_margins() -> None:
    frames = []
    for i in range(30):
        image = np.zeros((900, 1700, 4), np.uint8)
        image[400:700, 600:900] = (10 * (i // 2), 90, 90, 255)
        frames.append(SpriteFrame(name=f"f{i}", image=image, pivot=(750.0, 700.0), index=i))
    sheet, meta = pack(frames, trim=True)
    assert max(sheet.shape) < 2100 and meta[0].cut == (600, 400, 900, 700)
    assert (meta[0].x, meta[0].y) == (meta[1].x, meta[1].y) != (meta[2].x, meta[2].y)
    for f, m in zip(frames, meta, strict=True):
        assert (m.w, m.h, m.pivot) == (1700, 900, (750.0, 700.0))
        assert (sheet[m.y: m.y + 300, m.x: m.x + 300] == f.image[400:700, 600:900]).all()
