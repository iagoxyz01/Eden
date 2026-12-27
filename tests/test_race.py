"""The race seen from above: the track as data, the vehicle in every heading and the page."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from spriteforge.api.app import create_app
from spriteforge.cli import app
from spriteforge.config import Settings
from spriteforge.race import HEADINGS, SIZES, headings, race_page
from spriteforge.render.props import find_prop
from spriteforge.world import World, plan_world


@pytest.fixture(scope="module")
def track() -> World:
    plan = plan_world("corrida")
    assert plan is not None
    return plan


def test_the_track_is_a_closed_loop_of_even_steps(track: World) -> None:
    route = np.array(track.route)
    steps = np.hypot(*(np.roll(route, -1, axis=0) - route).T)
    assert steps.max() < 0.6 and steps.min() > 0.3
    assert route.min() - track.lane > 0
    assert route[:, 0].max() + track.lane < track.cols and route[:, 1].max() + track.lane < track.rows


def test_nothing_stands_on_the_track(track: World) -> None:
    route = np.array(track.route)
    for thing in track.things:
        assert np.hypot(*(route - (thing.x, thing.y)).T).min() > track.lane + thing.solid, thing.prompt
    blocked = track.blocked()
    assert not any(blocked[int(y), int(x)] for x, y in track.route)


def test_an_engine_gets_the_middle_of_the_track(track: World) -> None:
    plan = track.data()
    assert len(plan["track"]["route"]) == len(track.route) and plan["track"]["lane"] == track.lane
    farm = plan_world("fazenda")
    assert farm is not None and "track" not in farm.data()


@pytest.mark.parametrize("prompt", ["kart verde", "moto azul", "ônibus"])
def test_a_vehicle_is_drawn_in_every_heading(prompt: str) -> None:
    row = headings(prompt)
    side = row.shape[0]
    assert row.shape == (side, side * HEADINGS, 4)
    looks = [row[:, i * side: (i + 1) * side] for i in range(HEADINGS)]
    assert len({look.tobytes() for look in looks}) == HEADINGS
    for look in looks:
        solid = look[..., 3] > 0
        assert solid.any() and not (solid[0].any() or solid[-1].any() or solid[:, 0].any()
                                    or solid[:, -1].any())


def test_the_first_heading_looks_right_and_the_next_quarter_down() -> None:
    row = headings("carro de corrida azul")
    side = row.shape[0]
    wide = np.nonzero(row[:, :side, 3].any(0))[0]
    tall = np.nonzero(row[:, :side, 3].any(1))[0]
    assert np.ptp(wide) > np.ptp(tall)
    down = row[:, HEADINGS // 4 * side: (HEADINGS // 4 + 1) * side, 3]
    assert np.ptp(np.nonzero(down.any(1))[0]) > np.ptp(np.nonzero(down.any(0))[0])


def test_the_page_carries_everything() -> None:
    page = race_page("moto azul </script><b>")
    assert "/*DATA*/" not in page and "</script><b>" not in page
    assert not re.search(r'(?:src|href)="|https?://|fetch\(', page)
    found = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)
    assert found
    data = json.loads(found[1])
    used = {"ground", "smoke", "hero", *data["water"], *(t["image"] for t in data["things"]),
            *(f"rival{n}" for n in range(len(data["rivals"])))}
    assert used == set(data["images"])


@pytest.mark.parametrize("text", ["monster truck", "caminhão de lixo", "tanque"])
def test_every_vehicle_starts_by_facing_right(text: str) -> None:
    """The angle at which the object is shown alone must not leak into the track."""
    row = headings(text)
    solid = row[:, :row.shape[0], 3] > 0
    solid = solid[solid.any(1)]
    upside_down = solid[::-1]  # straight ahead, the two sides of a vehicle are alike
    assert (solid & upside_down).sum() > 0.8 * (solid | upside_down).sum()


def test_only_vehicles_race() -> None:
    with pytest.raises(ValueError, match="veículos"):
        race_page("dragão vermelho")


def test_the_studio_offers_the_track_for_the_same_vehicles() -> None:
    studio = Path(__file__).parents[1] / "src/spriteforge/api/static/studio.js"
    assert "RIDES" in studio.read_text("utf-8")
    words = ("carro", "viatura", "taxi", "kart", "moto", "onibus", "caminhao", "ambulancia", "trator",
             "tanque", "jipe", "kombi", "van", "furgao", "picape", "limusine", "conversivel", "buggy",
             "monster truck", "guincho", "blindado", "rolo compressor", "carrinho de golfe")
    assert all(find_prop(word) in SIZES for word in words)


def test_the_command_and_the_server_make_the_page(tmp_path: Path) -> None:
    out = tmp_path / "pista.html"
    done = CliRunner().invoke(app, ["level", "corrida", "táxi", "--out", str(out), "--no-open"])
    assert done.exit_code == 0, done.output
    assert "Autódromo" in out.read_text("utf-8")
    with TestClient(create_app(Settings(home=tmp_path))) as client:
        assert client.get("/v1/genres/corrida/level.html", params={"hero": "kart"}).status_code == 200
        wrong = client.get("/v1/genres/corrida/level.html", params={"hero": "vaca"})
        assert 400 <= wrong.status_code < 500
