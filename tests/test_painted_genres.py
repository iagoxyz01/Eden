"""Painted characters outside the fighting game: street brawls and battles in turns."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from spriteforge.api.v1.routes_models import genre_info
from spriteforge.config import Settings
from spriteforge.domain.genres import GENRES
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.engine import SpriteForge, Take
from spriteforge.fighter import camouflage, headgear, kit, marks, outfit
from spriteforge.fighter.books import BOOKS, LABELS, item_of
from spriteforge.fighter.clips import moves_of
from spriteforge.fighter.gear import GEAR, gear_of, timed
from spriteforge.fighter.physique import PHYSIQUES
from spriteforge.fighter.roles import SPECIALS, Cast, Picked
from spriteforge.packing.exporters import adventure


def _plan(genre: str, weapon: str | None = None, role: str = "hero", body: str = "atletico"):
    book = BOOKS[genre]
    return timed({**moves_of(body), **book.own}, [weapon] if weapon else [], PHYSIQUES[body],
                 kit.poses_of(body, {}), Cast(book, role))  # type: ignore[arg-type]


def _take(home: Path, only: list[str], **asked: object) -> Take:
    return SpriteForge(Settings(home=home)).fighter_take(
        GenerationRequest(task="fighter", backend="kit", seed=1, **asked), only=only)  # type: ignore


@pytest.mark.parametrize("genre", BOOKS)
@pytest.mark.parametrize("role", SPECIALS)
@pytest.mark.parametrize("weapon", [None, "espada", "cajado", "taco", "pistola", "arco"])
def test_every_role_has_the_moves_that_its_game_asks_for(genre, role, weapon):
    book, plan = BOOKS[genre], _plan(genre, weapon, role)
    more = {"hero": book.hero, "boss": book.boss, "enemy": ()}[role]
    missing = {n for n in (*book.always, *more) if not (weapon and n in book.bare)} - set(plan)
    assert not missing
    assert all(n in LABELS or n in moves_of("atletico") or n in book.own or n in book.same for n in plan)


def test_a_common_enemy_has_fewer_moves_than_a_hero():
    for genre in BOOKS:
        assert len(_plan(genre, role="enemy")) < len(_plan(genre, role="hero"))


def test_the_name_of_a_move_gives_the_thing_from_the_floor():
    assert item_of("walk_pe_de_cabra") == ("walk", "pe_de_cabra")
    assert item_of("walk") == ("walk", "")
    book = BOOKS["briga_de_rua"]
    made = timed(moves_of("atletico"), ["cano"], PHYSIQUES["atletico"],
                 kit.poses_of("atletico", {}), Picked(book))
    assert made and all(item_of(n)[1] == "cano" for n in made)


@pytest.mark.parametrize("name", ["taco", "cano", "chave", "pe_de_cabra", "garrafa"])
def test_street_weapons_are_drawn_and_read_from_the_text(name):
    from spriteforge.fighter.gear import gear_of
    assert GEAR[name].weapon and GEAR[name].ready
    assert name in gear_of(f"valente com {GEAR[name].label.lower()}")


def test_a_brawler_picks_up_a_pipe(tmp_path):
    take = _take(tmp_path, ["idle", "idle_cano"], prompt="punk de jaqueta vermelha",
                 genre="briga_de_rua")
    assert take.spec.genre == "briga_de_rua"
    assert {f.animation for f in take.frames} == {"idle", "idle_cano"}


def test_a_mage_casts_from_the_staff(tmp_path):
    take = _take(tmp_path, ["cast"], prompt="mago com cajado e poder de fogo", genre="rpg_turnos")
    assert {f.animation for f in take.frames} == {"cast"} and len(take.frames) > 5


def test_only_painted_games_and_real_weapons_are_accepted(tmp_path):
    with pytest.raises(ValueError, match="servem para"):
        _take(tmp_path, ["idle"], prompt="punk", genre="corrida")
    with pytest.raises(ValueError, match="armas do chão"):
        _take(tmp_path, ["idle"], prompt="punk", genre="briga_de_rua", pickups=["asa_anjo"])


def test_the_studio_knows_which_games_are_painted():
    painted = {g.name for g in GENRES.values() if genre_info(g)["painted"]}
    assert painted >= {"luta", "briga_de_rua", "rpg_turnos"}


def test_a_painted_game_starts_with_its_character(tmp_path, monkeypatch):
    forge = SpriteForge(Settings(home=tmp_path))
    asked: list[GenerationRequest] = []
    monkeypatch.setattr(forge, "generate", lambda request: asked.append(request))
    forge.create_game("rpg_turnos", "mago", backend="kit")
    assert (asked[0].task, asked[0].genre) == ("fighter", "rpg_turnos")
    assert all(r.style == "anime" for r in asked[1:]) and len(asked) > 3


def test_every_kind_of_body_has_a_chain_of_its_own():
    book = BOOKS["briga_de_rua"]
    chains = {}
    for body in ("atletico", "feminino", "gigante", "leao"):
        combo = book.made(moves_of(body), None)["combo"]
        assert combo.strike and sum(s.phase == "active" for s in combo.steps) >= 4
        chains[body] = tuple(s.pose for s in combo.steps)
    assert len(set(chains.values())) == 4


def test_a_street_boss_charges_and_calls_the_gang():
    boss, foe = set(_plan("briga_de_rua", role="boss")), set(_plan("briga_de_rua", role="enemy"))
    assert {"charge", "call", "area_attack", "hit_back", "wall_hit"} <= boss
    assert {"hit_back", "wall_hit", "grab_hold", "toss"} <= foe and not {"charge", "call", "slide"} & foe
    assert not {"jump_slam", "toss"} & set(_plan("briga_de_rua", weapon="cano"))


def test_a_painted_animal_stands_on_two_legs_in_every_game(tmp_path):
    take = _take(tmp_path, ["idle"], prompt="gorila de calça azul", genre="briga_de_rua", role="boss")
    assert take.spec.appearance.rig == "humanoid" and take.frames


def test_every_ailment_of_the_battle_has_a_move_for_everybody():
    page = adventure.TEMPLATE.read_text("utf-8")
    ailments = page[page.index("const AILS = {"):page.index("const AIL_OF")]
    clips = set(re.findall(r'\["[^"]+", "(\w+)", \d', ailments))
    assert len(clips) == 5
    assert all(clips <= set(_plan("rpg_turnos", role=role)) for role in ("hero", "enemy", "boss"))
    hero = set(_plan("rpg_turnos"))
    assert {"revive", "heal", "power_up", "summon", "flee", "drink", "throw_item"} <= hero


def test_a_hood_replaces_the_hat_and_keeps_away_from_a_ninja():
    assert headgear.gear_of("ladina de capuz roxo") == ["capuz"]
    assert headgear.gear_of("mago encapuzado") == ["capuz"]
    for text in ("homem de moletom com capuz", "ladino sem capuz", "capuz de ninja"):
        assert "capuz" not in headgear.gear_of(text)


def test_the_mantle_of_a_wizard_is_a_robe_and_that_of_a_king_a_cape(tmp_path):
    assert "túnica longa vermelho" in outfit.fuller("feiticeiro de manto vermelho")
    assert "manto azul" in outfit.fuller("rei de manto azul")
    take = _take(tmp_path, ["idle"], prompt="feiticeiro de manto vermelho", genre="rpg_turnos")
    red, green, blue = (int(take.spec.appearance.materials["cloth"][i:i + 2], 16) for i in (1, 3, 5))
    assert red > 1.8 * max(green, blue)


def test_an_archer_with_a_quiver_can_move_the_arms(tmp_path):
    assert _take(tmp_path, ["idle", "attack"], prompt="elfa com arco", genre="rpg_turnos").frames


def test_a_street_gang_wears_the_clothes_of_the_street():
    for seed in range(3):
        text = outfit.street("capanga careca", seed)
        assert "calça jeans" in text and text != "capanga careca"
    for text in ("karateca de cabelo curto", "punk de moicano", "mulher de vestido vermelho",
                 "lutador sem camisa", "ninja", "boxeador forte"):
        assert outfit.street(text, 0) == text
    assert "jeans" not in outfit.street("capanga de calça preta", 0)


def test_leather_and_camouflage_have_their_usual_colours_unless_the_text_names_one():
    assert "couro preto" in outfit.fuller("punk com jaqueta de couro e corrente")
    assert "couro marrom" in outfit.fuller("cowboy com colete de couro")
    assert "preto" not in outfit.fuller("punk com jaqueta de couro vermelha")
    assert camouflage.asked("lutadora com calça camuflada") == ("legs",)
    assert camouflage.asked("soldado de roupa camuflada") == ("chest", "legs")
    assert camouflage.asked("soldado sem camuflagem") == ()


@pytest.mark.parametrize(("text", "weapon"), [
    ("policial com cassetete", "cassetete"), ("punk com corrente", "corrente"),
    ("açougueiro gordo", "cutelo"), ("rapper com corrente de ouro", None),
    ("açougueiro com faca", "adaga")])
def test_weapons_of_the_street_come_from_the_text(text, weapon):
    assert next(iter(gear_of(text)), None) == weapon


def test_the_colour_of_a_bandana_is_not_that_of_the_beard(tmp_path):
    take = _take(tmp_path, ["idle"], prompt="motoqueiro barbudo com bandana vermelha e colete jeans",
                 genre="briga_de_rua")
    materials = take.spec.appearance.materials
    assert materials["cape"] == "#c23b3b" and materials["cloth"] != "#c23b3b"
    assert marks.beard_colour("motoqueiro barbudo com bandana vermelha", "#111111") == "#111111"


def test_a_cap_can_be_turned_and_a_hat_goes_with_the_suit(tmp_path):
    assert headgear.gear_of("skatista de boné vermelho virado para trás") == ["bone_virado"]
    assert headgear.gear_of("skatista de boné vermelho") == ["bone"]
    materials = _take(tmp_path, ["idle"], prompt="gângster de terno branco e chapéu",
                      genre="briga_de_rua").spec.appearance.materials
    assert materials["hat"] == materials["cloth"]


def test_a_butcher_has_an_apron_over_his_trousers(tmp_path):
    take = _take(tmp_path, ["idle", "attack"], prompt="açougueiro gordo", genre="briga_de_rua")
    assert any("avental" in w and "roupa de açougueiro" in w for w in take.warnings)
