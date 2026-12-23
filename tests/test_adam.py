"""Adapter for the Adam engine. The Lua side is read as text: no Lua is needed to run this."""

from __future__ import annotations

import json
import re

import pytest

from spriteforge.adapters import get_adapter
from spriteforge.adapters.adam import lua, module_name
from spriteforge.compiler.bundle import Bundle, Compiler, canon_from, open_source
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.engine import SpriteForge


@pytest.fixture
def bundle(forge: SpriteForge, knight: str) -> Bundle:
    made = forge.generate(GenerationRequest(
        task="character_animation", character_id=knight, directions=["E"],
        animations=["idle", "light_punch", "special_projectile", "hit_high"]))
    canon = canon_from(forge.workspace.load_character(knight))
    return Compiler(canon, [open_source(forge.workspace, made.asset_id)], {}).build()


def test_module_carries_the_whole_character(bundle: Bundle) -> None:
    files = get_adapter("adam").export(bundle)
    text = files["knight.lua"].decode()
    for name, clip in bundle.animations().items():
        assert files[f"assets/knight_{name}.png"] == bundle.files[f"animations/{name}/atlas.png"]
        line = next(row for row in text.splitlines() if row.startswith(f'M.clips["{name}"]'))
        assert f'["duration"]={clip.duration_frames},' in line and '["filter"]="nearest"' in line
        regions = re.findall(r'\["region"\]=\{(\d+),(\d+),(\d+),(\d+)\}', line)
        assert [tuple(map(int, r)) for r in regions] == [f.region for f in clip.frames]
        starts = re.findall(r'\["tick"\]=(\d+)', line)
        assert [int(t) for t in starts] == [f.frame for f in clip.frames]
    assert set(files) == {"knight.lua", *(f"assets/knight_{n}.png" for n in bundle.animations())}
    assert "-- Licenças:\n--   source_code: SpriteForge AI: Apache-2.0" in text
    assert all("/" not in p.removeprefix("assets/") for p in files)  # Adam takes no folders


def test_text_cannot_leave_its_place(bundle: Bundle) -> None:
    assert lua({"a": [1, 2.5, True], 'x"\n': "\\"}) == (
        '{["a"]={1,2.5,true},["x\\034\\010"]="\\092"}')
    licence = bundle.json("license.json")
    licence["entries"][0]["name"] = 'x\nerror("fora")'
    bundle.files["license.json"] = json.dumps(licence).encode()
    assert "\nerror(" not in get_adapter("adam").export(bundle)["knight.lua"].decode()


def test_module_names() -> None:
    assert module_name("por-do sol") == "por_do_sol"
    assert module_name("game") == "game_sprite" and module_name("end") == "end_sprite"
    assert module_name("2d") == "sprite_2d"


def test_images_that_the_engine_refuses(bundle: Bundle) -> None:
    atlas = bundle.json("animations/idle/atlas.json")
    bundle.files["animations/idle/atlas.json"] = json.dumps({**atlas, "width": 9000}).encode()
    with pytest.raises(ValueError, match="8192"):
        get_adapter("adam").export(bundle)
