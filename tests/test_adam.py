"""Export for the Adam engine. The Lua side is read as text: no Lua is needed to run this."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from spriteforge.domain.metadata import GenerationRequest, GenerationResult
from spriteforge.domain.tileset_spec import TilesetSpec
from spriteforge.engine import SpriteForge
from spriteforge.packing.exporters import adam
from spriteforge.storage.images import read_image

FRAME = re.compile(r"\{image=(\d+),src=\{(\d+),(\d+),(\d+),(\d+)\},px=([\d.]+),py=([\d.]+),till=(\d+)")


def punch(forge: SpriteForge, knight: str) -> GenerationResult:
    return forge.generate(GenerationRequest(
        task="character_animation", character_id=knight, animations=["light_punch", "walk"],
        directions=["E"]))


@pytest.mark.parametrize("limit", [8192, 110])
def test_frames_survive_the_export(
    forge: SpriteForge, knight: str, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    monkeypatch.setattr(adam, "MAX_SIDE", limit)
    result = punch(forge, knight)
    files = forge.adam_files(result.asset_id, "heroi")
    sheets = [read_image(data) for path, data in files.items() if path.endswith(".png")]
    assert all(max(s.shape[:2]) <= limit for s in sheets)
    assert len(sheets) == (1 if limit == 8192 else -(-len(result.metadata.frames) // 4))
    assert next(iter(files)) == "assets/heroi.png"
    lua = files["heroi.lua"].decode()
    found = [[float(v) for v in m] for m in FRAME.findall(lua)]
    assert len(found) == len(result.metadata.frames)
    for (page, x, y, w, h, px, py, _), f in zip(found, result.metadata.frames, strict=True):
        cut = sheets[int(page) - 1][int(y): int(y + h), int(x): int(x + w)]
        saved = read_image(Path(result.directory) / "frames" / f"{f.name}.png")
        assert np.array_equal(cut, saved) and (px, py) == f.pivot
    for name in ("light_punch", "walk"):
        clip = [f for f in result.metadata.frames if f.animation == name]
        duration = int(re.findall(rf'\["{name}_E"\]=\{{loop=\w+,duration=(\d+)', lua)[0])
        assert abs(duration - sum(f.duration_ms for f in clip) * 60 / 1000) <= 1
    struck = next(f for f in result.metadata.frames if f.hitbox)
    assert struck.hitbox
    x0, y0, x1, y1 = struck.hitbox
    assert f"hit={{{x0},{y0},{x1 - x0},{y1 - y0}}}" in lua


def test_tiles_are_chosen_by_name(forge: SpriteForge) -> None:
    made = forge.generate(GenerationRequest(task="tileset", tileset=TilesetSpec(tile_size=16)))
    lua = next(d for p, d in forge.adam_files(made.asset_id).items() if p.endswith(".lua")).decode()
    assert lua.count("{loop=") == len(made.metadata.frames)


def test_names_cannot_break_the_module(forge: SpriteForge, knight: str) -> None:
    assert adam.module_name("por-do sol") == "por_do_sol"
    assert adam.module_name("game") == "game_sprite" and adam.module_name("end") == "end_sprite"
    assert adam.module_name("2d") == "sprite_2d" and adam.module_name("é") == "sprite_"
    meta, draft = forge._reload(punch(forge, knight).asset_id)
    for f in draft.frames:
        f.animation = 'x"]=1\nerror("fora")--'
    meta.model = "a\nerror('fora')"
    lua = adam.export(meta, draft.frames)[f"{adam.module_name(meta.name)}.lua"].decode()
    assert '["x\\034]=1\\010error(\\034fora\\034)--_E"]' in lua
    assert not re.search(r"^error", lua, re.MULTILINE)


def test_install_only_replaces_its_own_files(
    forge: SpriteForge, knight: str, tmp_path: Path
) -> None:
    files = forge.adam_files(punch(forge, knight).asset_id, "heroi")
    with pytest.raises(ValueError, match=r"game\.lua"):
        adam.install(tmp_path, files)
    (tmp_path / "game.lua").write_text("-- jogo", "utf-8")
    adam.install(tmp_path, files)
    assert len(adam.install(tmp_path, files)) == 2  # exporting again is fine
    (tmp_path / "heroi.lua").write_text("-- do jogo", "utf-8")
    with pytest.raises(FileExistsError):
        adam.install(tmp_path, files)
    assert (tmp_path / "heroi.lua").read_text("utf-8") == "-- do jogo"
