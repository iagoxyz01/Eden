"""Playable levels seen from the side: the plan, the page and the ways to ask for one."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from spriteforge.api.app import create_app
from spriteforge.cli import app
from spriteforge.config import Settings
from spriteforge.domain.genres import GENRES
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.engine import SpriteForge
from spriteforge.level import LEVELS, ROWS, SIGNS, Level, character_for, level_page, saved_character

GENRE_NAMES = list(LEVELS)


def carried(page: str) -> dict[str, Any]:
    found = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.DOTALL)
    assert found
    data: dict[str, Any] = json.loads(found[1])
    return data


@pytest.mark.parametrize("level", LEVELS.values(), ids=GENRE_NAMES)
def test_a_plan_is_complete(level: Level) -> None:
    assert GENRES[level.genre].view == "side"
    for section in level.sections:
        assert len(section) == ROWS and len({len(row) for row in section}) == 1
    signs = "".join(level.rows)
    assert set(signs) <= set(SIGNS) | set("0123456789 ")
    assert {int(c) for c in signs if c.isdigit()} == set(range(len(level.foes)))
    assert signs.count("B") == (level.boss is not None)
    assert ("F" in signs) == (level.mode == "jump")


@pytest.mark.parametrize("genre", [g for g in GENRE_NAMES if LEVELS[g].mode != "fly"])
def test_no_hole_is_wider_than_a_jump_and_no_step_is_too_high(genre: str) -> None:
    rows = LEVELS[genre].rows
    walk = rows[6] * 2 if LEVELS[genre].mode == "run" else rows[6]  # the race starts over at the end
    assert max(map(len, re.findall(" +", walk)), default=0) <= 3
    for x in range(len(rows[0])):
        if rows[5][x] == "#":
            assert rows[3][x] != "#"  # two cells up is as far as one jump goes


@pytest.mark.parametrize("genre", GENRE_NAMES)
def test_the_page_needs_nothing_else(genre: str) -> None:
    page = level_page(genre)
    assert "/*DATA*/" not in page
    assert not re.search(r'(?:src|href)="|https?://|fetch\(', page)
    data = carried(page)
    used = {data["hero"]["image"], *(t["image"] for t in data["things"].values()),
            *(f["image"] for f in data["foes"]), *(f"back{i}" for i in range(data["layers"]))}
    assert used <= set(data["images"])
    assert all(url.startswith("data:image/png;base64,") for url in data["images"].values())
    assert ("ground" in data["images"]) == (LEVELS[genre].mode != "fly")
    if LEVELS[genre].mode != "fly":
        assert set(LEVELS[genre].clips) == set(data["hero"]["clips"])


def test_the_text_cannot_leave_the_data() -> None:
    page = level_page("corrida_infinita", "ninja </script><script>alert(1)</script>")
    assert "alert(1)</script>" not in page
    assert "alert(1)" in carried(page)["hero"]["title"]


def test_a_saved_character_keeps_its_look_and_gets_a_gun_only_to_shoot() -> None:
    knight = character_for("cavaleiro com espada e capa verde", 96, "luta", ("idle",))
    for genre, weapon in (("plataforma", "sword"), ("tiro", "rifle")):
        drawn = saved_character(knight, LEVELS[genre])
        assert drawn.appearance == knight.appearance and drawn.equipment.cape
        assert drawn.equipment.weapon == weapon and drawn.width == LEVELS[genre].size
    assert knight.equipment.weapon == "sword"


def test_an_unknown_ship_is_refused() -> None:
    with pytest.raises(ValueError):
        level_page("nave_lateral", "xyzzy")
    with pytest.raises(ValueError):
        level_page("nave_lateral", spec=character_for("ninja", 64, "luta", ("idle",)))


def test_every_enemy_is_known() -> None:
    for level in LEVELS.values():
        if level.mode != "fly":
            for foe in (*level.foes, *([level.boss] if level.boss else [])):
                assert not design_from_prompt(foe.prompt, 1).unmatched, foe.prompt


def test_the_command_writes_the_page(tmp_path: Path) -> None:
    out = tmp_path / "fase.html"
    done = CliRunner().invoke(app, ["level", "corrida_infinita", "--out", str(out), "--no-open"])
    assert done.exit_code == 0, done.output
    assert carried(out.read_text("utf-8"))["level"]["genre"] == "corrida_infinita"
    assert CliRunner().invoke(app, ["level", "fazenda", "--out", str(out), "--no-open"]).exit_code == 2


def test_the_api_gives_the_plan_and_the_pages(tmp_path: Path) -> None:
    settings = Settings(home=tmp_path)
    forge = SpriteForge(settings)
    forge.create_character("ninja azul com espada", character_id="ninja", genre="corrida_infinita")
    with TestClient(create_app(settings)) as client:
        plan = client.get("/v1/genres/plataforma/level").json()
        assert plan["schema"] == "eden/level@1" and len(plan["cells"]) == ROWS
        assert client.get("/v1/genres/fazenda/level").status_code == 404
        assert client.get("/v1/genres/fazenda/level.html").status_code == 404
        page = client.get("/v1/genres/corrida_infinita/level.html", params={"hero": "robô vermelho"})
        assert carried(page.text)["hero"]["title"] == "robô vermelho"
        mine = client.get("/v1/characters/ninja/level.html")
        assert carried(mine.text)["level"]["genre"] == "corrida_infinita"
        ship = client.get("/v1/characters/ninja/level.html", params={"genre": "nave_lateral"})
        assert ship.status_code == 422
        assert client.get("/v1/characters/ghost/level.html").status_code == 404
