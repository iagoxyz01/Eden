"""Playable levels seen from the side: the plan, the page and the ways to ask for one."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from spriteforge.api.app import create_app
from spriteforge.cli import app
from spriteforge.config import Settings
from spriteforge.domain.genres import GENRES
from spriteforge.domain.looks import ENCHANTED
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.engine import SpriteForge
from spriteforge.level import (
    LEVELS,
    POWERS,
    ROWS,
    SIGNS,
    TILE,
    Level,
    character_for,
    draw_ground,
    draw_thing,
    level_data,
    level_pack,
    level_page,
    placed,
    plan_level,
    saved_character,
)
from spriteforge.playthings import LIFT, lifts
from spriteforge.scenes import FLIGHTS, SCENES, TRIMMINGS, find_flight, find_scene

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
@pytest.mark.parametrize("seed", range(1, 9))
def test_no_hole_is_wider_than_a_jump_and_no_step_is_too_high(genre: str, seed: int) -> None:
    rows = plan_level(genre, seed=seed).rows
    assert all(rows[6][x] == "#" for x, c in enumerate(rows[5]) if c in "tch^Fsk")  # nothing floats
    for way in lifts(rows, TILE):  # a lift is a floor over all of its way
        a, b = (round(v / TILE) for v in (way["x"] - LIFT * TILE / 2, way["to_x"] + LIFT * TILE / 2))
        rows[6] = rows[6][:a] + "=" * (b - a) + rows[6][b:]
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
        drawn = saved_character(knight, LEVELS[genre].size, genre, LEVELS[genre].clips)
        assert drawn.appearance == knight.appearance and drawn.equipment.cape
        assert drawn.equipment.weapon == weapon and drawn.width == LEVELS[genre].size
    assert knight.equipment.weapon == "sword"


def test_an_unknown_ship_is_refused() -> None:
    with pytest.raises(ValueError):
        level_page("nave_lateral", "xyzzy")
    with pytest.raises(ValueError):
        level_page("nave_lateral", spec=character_for("ninja", 64, "luta", ("idle",)))


def test_every_seed_is_a_way_of_its_own_with_the_same_length() -> None:
    for genre in LEVELS:
        ways = [plan_level(genre, seed=n).rows for n in range(1, 7)]
        assert ways[1] == plan_level(genre, seed=2).rows
        assert len({tuple(w) for w in ways}) >= 5
        assert plan_level(genre).rows == LEVELS[genre].rows
        assert all(w[y][:8] == ways[0][y][:8] for w in ways for y in range(ROWS))  # the same start
        for sign in "BF":
            assert len({"".join(w).count(sign) for w in ways}) == 1


@pytest.mark.parametrize(("text", "scene"), [
    ("raposa ninja no deserto", "deserto"), ("cavaleiro na neve", "neve"),
    ("fox in the cave", "caverna"),
    ("mago em um vulcão", "vulcao"), ("golem de gelo", ""), ("ninja da noite", "")])
def test_the_text_names_the_place(text: str, scene: str) -> None:
    assert find_scene(text) == scene


def test_a_place_changes_what_one_sees_and_meets() -> None:
    plain, snow = plan_level("plataforma"), plan_level("plataforma", "neve")
    assert snow.rows == plain.rows and snow.boss != plain.boss
    assert snow.background == "neve"
    assert not {f.prompt for f in snow.foes} & {f.prompt for f in plain.foes}
    assert "deserto" in carried(level_page("corrida_infinita", "ninja no deserto"))["level"]["title"]
    for genre, place in (("plataforma", "xyzzy"), ("nave_lateral", "neve")):
        with pytest.raises(ValueError):
            plan_level(genre, place)


@pytest.mark.parametrize(("text", "place"), [
    ("submarino amarelo", "mar"), ("avião verde", "ceu"), ("nave espacial rosa", ""),
    ("helicóptero no pôr do sol", "entardecer"), ("nave azul no fundo do mar", "mar")])
def test_a_ship_goes_where_it_belongs(text: str, place: str) -> None:
    assert find_flight(text) == place


def test_every_flight_has_drawings_and_its_own_cast() -> None:
    plain = plan_level("nave_lateral")
    assert plan_level("nave_lateral", "espaco") == plain
    for name, flight in FLIGHTS.items():
        level = plan_level("nave_lateral", name)
        assert level.rows == plain.rows and level.background == flight.background
        assert [f.fast for f in level.foes] == [False] * 4 + [True] and level.boss
        for prompt in (level.hero, level.boss.prompt, *(f.prompt for f in level.foes)):
            if design_from_prompt(prompt, 1).unmatched:
                assert not draw_thing("object", prompt, 36, 36).warnings, prompt
        assert not draw_thing("background", level.background, 64, 64).warnings


def test_the_enemies_come_from_a_list() -> None:
    level = plan_level("plataforma", foes="lobo, corvo e ouriço", boss="dragão azul")
    assert [(f.prompt, f.does, f.spiked) for f in level.foes] == [
        ("lobo", "walk", False), ("corvo", "fly", False), ("ouriço", "walk", True)]
    assert level.boss and level.boss.prompt == "dragão azul"
    plain, signs = plan_level("plataforma"), "".join(level.rows)
    assert {c for c in signs if c.isdigit()} == {"0", "1", "2"}
    assert re.sub(r"\d", " ", signs) == re.sub(r"\d", " ", "".join(plain.rows))  # the way is the same
    flying = plan_level("plataforma", foes="morcego").rows
    assert not any(c.isdigit() for c in flying[5])
    assert len(plan_level("tiro", foes="ninja com espada e escudo").foes) == 1
    assert plan_level("nave_lateral", foes="asteroide girando, abelha").foes[1].does == "fly"
    for genre, asked in (("plataforma", {"foes": "xyzzy"}), ("plataforma", {"boss": "xyzzy"}),
                         ("corrida_infinita", {"boss": "dragão"}), ("nave_lateral", {"foes": "xyzzy"}),
                         ("tiro", {"foes": "lobo,gato,rato,urso,sapo,cobra,aranha"})):
        with pytest.raises(ValueError):
            plan_level(genre, **asked)


def test_the_pack_has_all_an_engine_needs() -> None:
    raw = level_pack("plataforma", "raposa ninja na neve", foes="lobo, corvo")
    assert raw == level_pack("plataforma", "raposa ninja na neve", foes="lobo, corvo")
    with zipfile.ZipFile(io.BytesIO(raw)) as pack:
        plan = json.loads(pack.read("level.json"))
        names = set(pack.namelist())
        sizes = {n: Image.open(io.BytesIO(pack.read(f))).size for n, f in plan["images"].items()}
    assert names == {"level.json", "LEIA-ME.md", "jogar.html", *plan["images"].values()}
    for sprite in (plan["hero"], plan["boss"], *plan["foes"], *plan["things"].values()):
        wide, high = sizes[sprite["image"]]
        for clip in sprite["clips"].values():
            for frame in clip["frames"]:
                assert frame["x"] + sprite["w"] <= wide and frame["y"] + sprite["h"] <= high
    rows, tile = plan["level"]["cells"], plan["level"]["tile"]
    covered = {(x, y) for left, top, w, h in plan["solids"]
               for x in range(left // tile, (left + w) // tile)
               for y in range(top // tile, (top + h) // tile)}
    assert covered == {(x, y) for y, row in enumerate(rows) for x, c in enumerate(row) if c == "#"}
    assert sum(w * h for _, _, w, h in plan["solids"]) == len(covered) * tile**2  # nothing twice
    assert len(plan["objects"]) == sum(c not in " #" for row in rows for c in row)
    assert {o["foe"] for o in plan["objects"] if o["kind"] == "foe"} == {0, 1}


@pytest.mark.parametrize("genre", [g for g in LEVELS if LEVELS[g].mode != "fly"])
def test_the_trimmings_lie_on_free_ground(genre: str) -> None:
    for scene in SCENES:
        level = plan_level(genre, scene)
        things = level.scenery()
        assert things == level.scenery() and len(things) >= 8
        for thing in things:
            x, y = thing["x"] // TILE, thing["y"] // TILE
            assert {level.rows[y][i] for i in (x - 1, x, x + 1)} == {"#"}
            assert level.rows[y - 1][x] not in "#^tcFB@ogh"
    assert plan_level("nave_lateral").scenery() == []


def test_every_trimming_has_a_drawing() -> None:
    for background, things in TRIMMINGS.items():
        for prompt, w, h in (*things, *(s.decor for s in SCENES.values() if s.background == background)):
            assert not draw_thing("object", prompt, w, h).warnings, prompt


@pytest.mark.parametrize(("hero", "throws"), [
    ("elfa com arco", "arrow"), ("caçador com besta", "arrow"),
    ("mago com cajado", "laser"), ("mago com cajado de gelo", "power"), ("caubói com pistola", "shot"),
    ("cavaleiro com espada", ""), ("robô azul", "")])
def test_the_weapon_decides_what_a_blow_throws(hero: str, throws: str) -> None:
    data = level_data("plataforma", hero)
    assert data["hero"]["throws"] == throws
    assert not throws or data["things"][throws]["image"] in data["images"]
    for name in ("combo_1", "combo_2", "combo_3", "air_attack"):
        assert any(f["hit"] for f in data["hero"]["clips"][name]["frames"])


def test_the_moving_parts_are_drawn_and_placed() -> None:
    data = level_data("plataforma")
    rows, things = data["level"]["cells"], data["things"]
    assert set("smv?!k") <= set("".join(rows))
    assert {"idle", "push"} == set(things["spring"]["clips"])
    assert {"idle", "open"} == set(things["box"]["clips"]) and things["box"]["w"] == TILE
    assert {"idle", "on"} == set(things["checkpoint"]["clips"])
    assert things["lift"]["w"] == LIFT * TILE and things["lift"]["py"] == 0
    ways = [{k: v for k, v in o.items() if k != "kind"} for o in placed(rows) if o["kind"] == "lift"]
    assert ways == data["level"]["lifts"] and len(ways) == 2


@pytest.mark.parametrize("genre", ["plataforma", "tiro"])
def test_a_lift_never_goes_into_the_ground(genre: str) -> None:
    for seed in range(1, 9):
        rows = plan_level(genre, seed=seed).rows
        for way in lifts(rows, TILE):
            assert way["seconds"] > 1
            for x, y in ((way["x"], way["y"]), (way["to_x"], way["to_y"])):
                covered = range((x - LIFT * TILE // 2) // TILE, (x + LIFT * TILE // 2 - 1) // TILE + 1)
                assert all(rows[y // TILE][c] != "#" for c in covered)


def test_every_part_of_a_level_has_a_drawing() -> None:
    drawn = {"ground", "start", "boss", "coin_box", "heart_box"}  # these have pictures of their own
    for genre in LEVELS:
        data = level_data(genre)
        kinds = {SIGNS[c] for row in data["level"]["cells"] for c in row if c in SIGNS}
        assert kinds - drawn <= set(data["things"]), genre
        assert ("shield" in kinds) == ("bubble" in data["things"])
    assert {"power", "shield"} <= {SIGNS.get(c) for c in "".join(LEVELS["nave_lateral"].rows)}
    assert {"magnet", "shield", "spring"} <= {
        SIGNS.get(c) for c in "".join(LEVELS["corrida_infinita"].rows)}


def test_every_power_of_a_weapon_has_its_ball() -> None:
    assert {colour for _, _, colour in ENCHANTED} == set(POWERS)


def test_every_enemy_is_known() -> None:
    places = [plan_level(g, s) for g in LEVELS if LEVELS[g].mode != "fly" for s in SCENES]
    for level in (*LEVELS.values(), *places):
        if level.mode != "fly":
            for foe in (*level.foes, *([level.boss] if level.boss else [])):
                assert not design_from_prompt(foe.prompt, 1).unmatched, foe.prompt


def test_the_command_writes_the_page(tmp_path: Path) -> None:
    out = tmp_path / "fase.html"
    done = CliRunner().invoke(app, ["level", "corrida_infinita", "--out", str(out), "--no-open"])
    assert done.exit_code == 0, done.output
    assert carried(out.read_text("utf-8"))["level"]["genre"] == "corrida_infinita"
    pack = tmp_path / "fase.zip"
    done = CliRunner().invoke(app, ["level", "nave_lateral", "--out", str(pack)])
    assert done.exit_code == 0 and zipfile.is_zipfile(pack)
    assert CliRunner().invoke(app, ["level", "corrida", "--out", str(pack)]).exit_code == 2
    assert CliRunner().invoke(app, ["level", "fazenda", "--out", str(out), "--no-open"]).exit_code == 2


def test_the_api_gives_the_plan_and_the_pages(tmp_path: Path) -> None:
    settings = Settings(home=tmp_path)
    forge = SpriteForge(settings)
    forge.create_character("ninja azul com espada", character_id="ninja", genre="corrida_infinita")
    with TestClient(create_app(settings)) as client:
        plan = client.get("/v1/genres/plataforma/level").json()
        assert plan["schema"] == "eden/level@1" and len(plan["cells"]) == ROWS
        other = client.get("/v1/genres/plataforma/level?scene=neve&seed=3").json()
        assert other["cells"] != plan["cells"] and other["boss"] != plan["boss"]
        menu = client.get("/v1/levels").json()
        assert [g["genre"] for g in menu["games"]] == [*GENRE_NAMES, "rpg_turnos"]
        assert [s["name"] for s in menu["scenes"]] == list(SCENES)
        assert [s["name"] for s in menu["flights"]] == list(FLIGHTS)
        assert client.get("/v1/genres/plataforma/level?foes=xyzzy").status_code == 422
        asked = client.get("/v1/genres/plataforma/level?foes=lobo&boss=dragão").json()
        assert asked["foes"][0]["prompt"] == "lobo" and asked["boss"]["prompt"] == "dragão"
        assert client.get("/v1/genres/plataforma/level?scene=xyzzy").status_code == 422
        assert client.get("/v1/genres/fazenda/level").status_code == 404
        assert client.get("/v1/genres/fazenda/level.html").status_code == 404
        page = client.get("/v1/genres/corrida_infinita/level.html", params={"hero": "robô vermelho"})
        assert carried(page.text)["hero"]["title"] == "robô vermelho"
        mine = client.get("/v1/characters/ninja/level.html")
        assert carried(mine.text)["level"]["genre"] == "corrida_infinita"
        for path in ("genres/tiro", "characters/ninja"):
            pack = client.get(f"/v1/{path}/level.zip")
            assert pack.headers["content-type"] == "application/zip"
            assert zipfile.is_zipfile(io.BytesIO(pack.content))
        assert client.get("/v1/genres/corrida/level.zip").status_code == 404
        ship = client.get("/v1/characters/ninja/level.html", params={"genre": "nave_lateral"})
        assert ship.status_code == 422
        assert client.get("/v1/characters/ghost/level.html").status_code == 404


@pytest.mark.parametrize(("text", "rig"), [
    ("ouriço azul", "hedgehog"), ("porco-espinho", "hedgehog"), ("tartaruga", "shell"),
    ("touro preto", "bull"), ("vaca", "cow"), ("corvo", "eagle"), ("porco", "pig")])
def test_an_enemy_is_the_animal_asked_for(text: str, rig: str) -> None:
    assert design_from_prompt(text, 1).appearance.rig == rig


def test_a_crow_is_dark_and_a_hedgehog_wears_its_colour_on_the_spines() -> None:
    crow, eagle = (design_from_prompt(t, 1).appearance.materials for t in ("corvo", "águia"))
    assert crow["hair"] == crow["skin"] != eagle["skin"]
    blue, plain = (design_from_prompt(t, 1).appearance.materials for t in ("ouriço azul", "ouriço"))
    assert blue["skin"] == plain["skin"] and blue["hair"] != plain["hair"]


def test_the_light_of_the_place_falls_on_its_ground() -> None:
    day, night = (draw_ground(plan_level("plataforma", s)) for s in ("floresta", "noite"))
    assert day is not None and night is not None
    assert (day[..., 3] == night[..., 3]).all()
    assert night[..., :3].sum() < day[..., :3].sum() * 0.8
