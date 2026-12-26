"""Maps seen from above: the plan, the drawing and the page that plays them."""

from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from spriteforge import world
from spriteforge.api.app import create_app
from spriteforge.cli import app
from spriteforge.config import Settings
from spriteforge.domain.genres import GENRES
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.domain.view_spec import Direction
from spriteforge.engine import SpriteForge
from spriteforge.render.props import build_prop

MAPS = list(world.PLANS)


@pytest.mark.parametrize("genre", MAPS)
def test_a_map_is_complete_and_can_be_walked(genre: str) -> None:
    assert GENRES[genre].view != "side"
    plan = world.plan_world(genre)
    assert plan is not None
    for thing in plan.things:
        assert build_prop(thing.prompt, 1)[2], thing.prompt
        assert 0 <= thing.x <= plan.cols and 0 <= thing.y <= plan.rows
    for herd in plan.herds:
        assert not design_from_prompt(herd.prompt, 1).unmatched, herd.prompt
    # From the start one reaches a part of the area of every herd.
    shut = plan.blocked()
    seen = np.zeros_like(shut)
    todo = deque([(int(plan.start[1]), int(plan.start[0]))])
    assert not shut[todo[0]]
    while todo:
        y, x = todo.popleft()
        if not (0 <= y < plan.rows and 0 <= x < plan.cols) or shut[y, x] or seen[y, x]:
            continue
        seen[y, x] = True
        todo.extend([(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)])
    for herd in plan.herds:
        x0, y0, x1, y1 = (int(v) for v in herd.area)
        assert seen[y0:y1 + 1, x0:x1 + 1].any(), herd.prompt


def test_the_same_seed_gives_the_same_map_and_another_moves_the_trees() -> None:
    one, same, other = (world.plan_world("fazenda", s) for s in (1, 1, 2))
    assert one and same and other
    assert one.data() == same.data() != other.data()
    assert np.array_equal(world.draw_ground(one), world.draw_ground(same))


def test_only_the_water_moves() -> None:
    plan = world.plan_world("fazenda")
    assert plan is not None
    beats = world.moving(plan)
    assert len(beats) == world.PHASES - 1
    wet = np.kron(plan.blocked(), np.ones((world.TILE, world.TILE), bool))
    for picture in beats:
        moved = picture[..., 3] > 0
        assert moved.any() and not (moved & ~wet).any()
    dry = world.plan_world("esportes")
    assert dry is not None and world.moving(dry) == []


def test_side_games_have_no_map() -> None:
    assert world.plan_world("plataforma") is None


def test_the_command_writes_a_picture_and_a_plan(tmp_path: Path) -> None:
    done = CliRunner().invoke(app, ["map", "fazenda", "--out", str(tmp_path)])
    assert done.exit_code == 0, done.output
    plan = json.loads((tmp_path / "fazenda.json").read_text("utf-8"))
    assert plan["schema"] == "eden/map@1"
    assert len(plan["cells"]) == plan["rows"] and len(plan["cells"][0]) == plan["columns"]
    assert (tmp_path / "fazenda.png").stat().st_size > 10_000


def test_every_boss_of_a_map_has_an_attack_of_its_own() -> None:
    own = {}
    for genre in world.PLANS:
        plan = world.plan_world(genre)
        assert plan
        own.update({h.prompt: world.own_attack(h) for h in plan.herds})
    assert own["dragão vermelho"] == ("cast", "fogo")
    assert own["escorpião gigante"] == ("cast", "veneno")
    assert own["treant"] == own["golem de pedra"] == ("cast", "terra")
    assert own["minotauro com machado"] == ("spin_attack", "")
    assert own["vaca"] is None and own["zumbi"] is None


def test_the_page_carries_the_map_and_its_creatures(forge: SpriteForge) -> None:
    forge.create_character("fazendeira", character_id="ana", seed=1, width=48, height=48,
                           genre="fazenda", directions=[Direction.S])
    made = forge.generate(GenerationRequest(
        task="character_animation", character_id="ana", animations=["idle", "walk"]))
    page = forge.playtest([made.asset_id])
    found = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    assert found
    data = json.loads(found[1])
    land = data["lands"]["fazenda"]
    assert data["characters"][0]["land"] == "fazenda"
    assert {h["title"] for h in land["herds"]} >= {"vaca", "galinha"}
    for name in [land["ground"], *land["water"], *(t["image"] for t in land["things"])]:
        assert data["images"][name].startswith("data:image/png")


def test_an_engine_reads_the_map_over_the_api(tmp_path: Path) -> None:
    client = TestClient(create_app(Settings(home=tmp_path)))
    assert client.get("/v1/genres/fazenda/map").json()["title"] == "Fazenda com animais"
    picture = client.get("/v1/genres/fazenda/map.png")
    assert picture.headers["content-type"] == "image/png" and picture.content[:4] == b"\x89PNG"
    assert client.get("/v1/genres/luta/map").status_code == 404
