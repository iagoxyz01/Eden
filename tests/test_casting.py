"""Casts of enemies, bosses and villagers for the painted games."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from spriteforge.api.app import create_app
from spriteforge.casting import cast
from spriteforge.config import Settings
from spriteforge.fighter.books import PAINTED
from spriteforge.overworld.cast import FIGURES, choose, games


@pytest.mark.parametrize("genre", ["briga_de_rua", "rpg_turnos", "rpg"])
def test_everybody_differs_and_the_boss_comes_last(genre: str) -> None:
    members = cast(genre, 12, 5)
    assert len(members) == 12
    assert len({m.request.prompt for m in members}) == 12
    assert len({m.request.character_id for m in members}) == 12
    assert [m.role for m in members].count("boss") == 1 and members[-1].role == "boss"
    assert members[-1].stats.health > max(m.stats.health for m in members[:-1])
    assert all(m.request.genre == genre and m.request.role == m.role for m in members)
    assert "{" not in "".join(m.request.prompt for m in members)


def test_the_same_seed_gives_the_same_cast() -> None:
    assert cast("rpg", 6, 2) == cast("rpg", 6, 2) != cast("rpg", 6, 3)


def test_only_painted_games_have_a_cast() -> None:
    assert {"briga_de_rua", "rpg_turnos"} <= set(PAINTED) and "rpg" in games()
    with pytest.raises(ValueError, match="elenco"):
        cast("luta")
    with pytest.raises(ValueError, match="24"):
        cast("rpg", 25)


@pytest.mark.parametrize(("text", "name"), [
    ("aldeão de roupa azul", "aldeao"), ("aldeã de vestido", "aldea"),
    ("cavaleiro de armadura", "cavaleiro"),
    ("mago velho", "mago"), ("goblin verde com adaga", "goblin"), ("esqueleto com espada", "esqueleto"),
    ("mercador de roupa verde", "mercador"), ("rei de roupa azul", "rei")])
def test_a_text_picks_its_figure(text: str, name: str) -> None:
    assert name in {f.name for f in FIGURES}
    from spriteforge.overworld import skin
    if name not in skin.names():
        pytest.skip("not painted yet")
    assert choose(text).name == name


def test_route(tmp_path: Path) -> None:
    client = TestClient(create_app(Settings(home=tmp_path)))
    found = client.get("/v1/genres/briga_de_rua/cast", params={"size": 4, "boss": False}).json()
    assert len(found) == 4 and all(m["role"] == "enemy" for m in found)
    assert client.get("/v1/genres/rpg/cast", params={"size": 99}).status_code == 422
