"""The turn-based battle in pixel art: the plan, the pictures, the page and the ways to ask for one."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from spriteforge.api.app import create_app
from spriteforge.battle import (
    GENRE,
    PARTY,
    battle_data,
    battle_pack,
    battle_page,
    draw_floor,
    plan_battle,
)
from spriteforge.cli import app
from spriteforge.config import Settings
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.level import VIEW, character_for
from spriteforge.scenes import SCENES


def _skills(hero: str) -> set[str]:
    return {s.name for s in plan_battle(hero).party[0].skills}


@pytest.mark.parametrize("scene", SCENES)
@pytest.mark.parametrize("seed", [1, 2, 7])
def test_every_place_has_a_whole_battle(scene: str, seed: int) -> None:
    battle = plan_battle(scene=scene, seed=seed)
    assert len(battle.party) == PARTY and len({f.skills for f in battle.party}) == PARTY
    assert [len(w) for w in battle.waves] == [3, 4]
    assert {n for w in battle.waves for n in w} == set(range(len(battle.foes)))  # everyone comes
    assert battle.boss.stats.health > max(f.stats.health for f in battle.foes) * 5
    for who in (*battle.party, *battle.foes, battle.boss):
        assert who.name and not design_from_prompt(who.prompt, 1).unmatched
    assert any(f.weak for f in (*battle.foes, battle.boss))


def test_the_trade_comes_from_the_text_and_the_weapon() -> None:
    assert "Fogo" in _skills("bruxa de vestido preto")
    assert "Cura" in _skills("sacerdotisa de cabelo loiro com cajado")
    assert "Tiro certeiro" in _skills("arqueira elfa com arco")
    assert "Golpe forte" in _skills("ninja com katana")


def test_the_text_names_the_party_the_place_and_the_enemies() -> None:
    battle = plan_battle("ninja com katana na neve; arqueira elfa com arco",
                         foes="lobo e corvo, golem de pedra", boss="dragão azul")
    assert [f.name for f in battle.party] == ["Ninja", "Arqueira elfa", "Clériga"]
    assert battle.scene == "neve" and battle.title == "Batalha na neve"
    assert [f.name for f in battle.foes] == ["Lobo", "Corvo", "Golem de pedra"]
    assert [f.flies for f in battle.foes] == [False, True, False]
    assert battle.boss.name == "Dragão azul"
    assert plan_battle(seed=3).waves != plan_battle(seed=1).waves
    for wrong in ({"hero": "a;b;c;d"}, {"foes": "xyzzy"}, {"boss": "xyzzy"}, {"scene": "xyzzy"},
                  {"foes": "lobo, corvo, urso, cobra, aranha, slime, golem"}):
        with pytest.raises(ValueError):
            plan_battle(**wrong)


@pytest.mark.parametrize("scene", SCENES)
def test_the_floor_repeats_sideways(scene: str) -> None:
    floor = draw_floor(scene)
    assert floor.shape[1] == VIEW[0]
    assert (floor[20:, :, 3] == 255).all() and (floor[0, :, 3] == 0).all()
    top = np.argmax(floor[..., 3] > 0, axis=0)
    assert abs(int(top[0]) - int(top[-1])) <= 1


def test_a_saved_character_leads_with_its_look() -> None:
    knight = character_for("cavaleiro de armadura vermelha com machado", 64, "plataforma", ("idle",))
    own, other = battle_data(spec=knight), battle_data()
    assert own["party"][0]["prompt"] == knight.prompt and len(own["party"]) == PARTY
    assert own["images"]["hero0"] != other["images"]["hero0"]
    knight.equipment.weapon = "bow"  # changed after the text
    assert battle_data(spec=knight)["party"][0]["shoots"]


def test_the_page_and_the_pack_carry_everything() -> None:
    page = battle_page("ninja com katana")
    assert "/*DATA*/" not in page and not re.search(r'(?:src|href)="|https?://|fetch\(', page)
    raw = battle_pack("ninja com katana")
    assert raw == battle_pack("ninja com katana")
    with zipfile.ZipFile(io.BytesIO(raw)) as pack:
        plan = json.loads(pack.read("battle.json"))
        assert set(pack.namelist()) == {
            "battle.json", "LEIA-ME.md", "jogar.html", *plan["images"].values()}
        sizes = {n: Image.open(io.BytesIO(pack.read(f))).size for n, f in plan["images"].items()}
    drawings = [*plan["party"], *plan["foes"], plan["boss"], *plan["effects"].values()]
    for made in drawings:
        wide, high = sizes[made["image"]]
        for clip in made["clips"].values():
            assert all(f["x"] + made["w"] <= wide and f["y"] + made["h"] <= high for f in clip["frames"])
    for member in plan["party"]:
        for skill in member["skills"]:
            assert skill["clip"] in member["clips"] and skill["effect"] in plan["effects"]


def test_command_and_api(tmp_path: Path) -> None:
    out = tmp_path / "b.html"
    done = CliRunner().invoke(app, ["level", GENRE, "ninja no deserto", "--out", str(out), "--no-open"])
    assert done.exit_code == 0, done.output
    assert "Batalha no deserto" in out.read_text("utf-8")
    with TestClient(create_app(Settings(home=tmp_path / "home"))) as client:
        assert GENRE in [g["genre"] for g in client.get("/v1/levels").json()["games"]]
        plan = client.get(f"/v1/genres/{GENRE}/level", params={"hero": "ninja", "scene": "neve"}).json()
        assert plan["schema"] == "eden/battle@1" and plan["party"][0]["name"] == "Ninja"
        assert client.get(f"/v1/genres/{GENRE}/level.html").status_code == 200
        assert client.get(f"/v1/genres/{GENRE}/level.zip").headers["content-type"] == "application/zip"
        assert client.get(f"/v1/genres/{GENRE}/level.html", params={"foes": "xyzzy"}).status_code == 422
