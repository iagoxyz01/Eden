"""Painted characters outside the fighting game: street brawls and battles in turns."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from spriteforge.api.v1.routes_models import genre_info
from spriteforge.config import Settings
from spriteforge.domain.genres import GENRES
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt, read_colors
from spriteforge.engine import SpriteForge, Take
from spriteforge.fighter import (
    boxing,
    camouflage,
    clothes,
    follow,
    headgear,
    hybrid,
    kit,
    links,
    marks,
    mawashi,
    outfit,
    shorts,
    torso,
)
from spriteforge.fighter.assemble import MADE_OF
from spriteforge.fighter.books import BOOKS, LABELS, item_of
from spriteforge.fighter.clips import moves_of
from spriteforge.fighter.gear import GEAR, colours_of, gear_of, timed
from spriteforge.fighter.physique import PHYSIQUES, physique_of
from spriteforge.fighter.roles import SPECIALS, Cast, Picked
from spriteforge.packing.exporters import adventure
from spriteforge.packing.exporters.playtest import ranged
from spriteforge.validation.defects import pieces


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
    for text in ("karateca de cabelo curto", "punk de moicano", "mulher de vestido vermelho e botas",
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


@pytest.mark.parametrize(("text", "weapons"), [
    ("barda ruiva", ["alaude"]), ("menestrel com espada", ["espada"]), ("clériga com maça e escudo",
     ["maca", "escudo"]), ("caçadora com besta", ["besta"]), ("mestre das bestas", []),
    ("necromante", ["cajado_caveira"]), ("necromante com caveira no cajado", ["cajado_caveira"]),
    ("paladina com martelo", ["martelo"]), ("templário", ["espada"])])
def test_the_classes_of_an_rpg_carry_their_weapon(text, weapons):
    assert gear_of(text) == weapons
    assert all(GEAR[name].ready for name in weapons)


@pytest.mark.parametrize(("text", "body"), [
    ("paladina", "feminino"), ("clériga com maça", "feminino"), ("bárbara com machado", "feminino"),
    ("necromante com caveira no cajado", "atletico"), ("cavaleiro com leão no escudo", "atletico"),
    ("esqueleto com espada", "esqueleto"), ("leão com espada", "leao")])
def test_a_figure_on_a_shield_or_staff_is_not_the_body(text, body):
    assert physique_of(text).name == body


def test_an_adventurer_without_named_clothes_gets_those_of_a_traveller():
    for text in ("herói com espada", "guerreira elfa", "mercenário de cabelo preto"):
        assert outfit.adventure(text).endswith("roupa de aventura")
    for text in ("samurai", "mago", "super-herói", "paladino", "guerreiro de armadura azul", "índio",
                 "bardo", "bárbaro com machado", "karateca"):
        assert outfit.adventure(text) == text
    assert "túnica longa" in outfit.fuller("druida com cajado")
    assert "capa marrom" in outfit.fuller("bárbaro com pele de urso")
    assert "capa cinza" in outfit.fuller("caçador com pele de lobo")
    assert headgear.gear_of(outfit.fuller("bardo com alaúde")) == ["chapeu_pena"]


@pytest.mark.parametrize("weapon", ["arco", "besta", "pistola", "fuzil"])
def test_who_carries_a_bow_or_a_gun_shoots_in_a_battle_of_turns(weapon):
    assert any(step.shot for step in _plan("rpg_turnos", weapon)["attack"].steps)
    assert not any(step.shot for step in _plan("rpg_turnos", "espada")["attack"].steps)


def test_a_crossbow_lets_an_arrow_go_without_fire(tmp_path):
    take = _take(tmp_path, ["attack"], prompt="caçadora com besta", genre="rpg_turnos")
    shots = [e.image for f in take.frames for e in f.effects if e.kind == "muzzle"]
    pixels = np.asarray(shots[0]).reshape(-1, 4)
    red, _, blue = pixels[pixels[:, 3] > 200][:, :3].astype(int).T
    assert shots and not ((red > 230) & (blue < 90)).any()
    assert ranged(["besta"]) == "arrow" and ranged(["fuzil"]) == "bullet"


def test_a_waving_strand_never_smears_the_light_of_a_weapon():
    image = Image.new("RGBA", (400, 400))
    pen = ImageDraw.Draw(image)
    pen.rectangle([120, 100, 220, 330], fill=(60, 40, 40, 255))  # a wide strand
    pen.line([(60, 280), (340, 280)], fill=(255, 255, 255, 255), width=4)  # a shaft across it
    strand = follow.Strand("nose", (60, 40, 40), 3.2, .35, .06, .05, .5)
    follow.bend(image, (170, 100), 400, np.array([0.0, -.06]), strand, [((60, 280), (340, 280))])
    assert (np.asarray(image)[:, 120:220, :3].min(-1) > 150).sum(0).max() <= 5


def test_people_of_the_street_are_read_from_the_text():
    for text in ("motoqueira com taco", "grafiteira", "vovó com guarda-chuva", "avó brava"):
        assert physique_of(text).name == "feminino"
    for text in ("motoqueiro com taco", "vovô com bengala", "avô bravo"):
        assert physique_of(text).name != "feminino"
    assert gear_of("vovô com bengala") == ["bengala"] and GEAR["bengala"].ready
    assert headgear.gear_of("mafioso com charuto") == ["charuto"]
    assert headgear.gear_of("punk com máscara de gás") == ["mascara_gas"]
    assert headgear.gear_of("ladrão de máscara e touca") == ["touca"]
    rider = outfit.street("entregador com capacete azul", 0)
    assert headgear.gear_of(rider) == ["capacete_moto"] and read_colors(rider)[0]["hat"]
    assert headgear.gear_of(outfit.street("capanga com capacete viking", 0)) == ["elmo"]
    assert outfit.street("vovó de vestido roxo", 0).endswith("sapatos pretos")
    assert read_colors("vovô de suéter verde")[0].get("cloth")
    fighter = "lutador mexicano mascarado"
    assert outfit.street(fighter, 0) == fighter and torso.asked(fighter)
    assert {"calça azul", "botas brancas"} <= set(outfit.fuller(fighter).split(", "))


def test_builders_rockers_and_beggars_dress_as_such() -> None:
    builder = outfit.street("pedreiro com capacete amarelo e marreta", 0)
    assert headgear.gear_of(builder) == ["capacete_obra"]
    assert headgear.gear_of("pedreiro de elmo") == ["elmo"]
    assert headgear.gear_of(outfit.street("entregador com capacete azul", 0)) == ["capacete_moto"]
    assert gear_of("roqueiro com guitarra") == ["guitarra"] and gear_of("bardo com violão") == ["alaude"]
    assert physique_of("guitarrista ruiva").name == physique_of("policial loira").name == "feminino"
    assert physique_of("guitarrista de pele morena").name == "atletico"
    labels = {}
    for text in ("mendigo", "mendigo de casaco rasgado", "roqueiro", "punk de jaqueta", "pedreiro"):
        spec = design_from_prompt(text, 1).appearance.materials
        labels[text] = outfit.asked(text, dict(spec), {}, ()).label
    assert list(labels.values()) == [
        "roupa velha", "casaco velho", "jaqueta de roqueiro", "jaqueta", "colete de obra"]


def test_tamers_summoners_and_pharaohs_are_read_from_the_text() -> None:
    assert gear_of("domadora com chicote") == ["chicote"] and gear_of("domador de feras") == ["chicote"]
    assert set(gear_of("invocador com grimório vermelho")) == {"cajado", "livro"}
    assert GEAR["chicote"].ready and GEAR["livro"].ready
    named = read_colors("mago de grimório vermelho")[0]
    assert named["book"] and not named.get("cloth")
    for text in ("faraó", "cleópatra com adaga"):
        dressed = outfit.fuller(text)
        assert headgear.gear_of(dressed) == ["nemes"] and "saia branca" in dressed
    assert headgear.gear_of("faraó com coroa") != ["nemes"]
    bandit = "bandoleiro mascarado com pistola"
    worn = clothes.pieces_of(bandit, dict(design_from_prompt(bandit, 1).appearance.materials))
    assert "eyemask" in worn and "mask" not in worn
    assert physique_of("cleópatra").name == "feminino" != physique_of("faraó").name


def test_a_whip_never_goes_through_the_floor() -> None:
    for angle in range(-180, 180, 30):
        for taut in (0.0, 0.5, 1.0):
            line = links.lash((200.0, 200.0), angle, 260.0, taut, 300.0)
            assert np.isfinite(line).all() and line[:, 1].max() <= 300.5


def test_nurses_waiters_and_bandaged_boxers_are_read_from_the_text() -> None:
    nurse = outfit.street("enfermeira loira", 0)
    assert gear_of(nurse) == ["seringa"] and headgear.gear_of(nurse) == ["touca_enfermeira"]
    waiter = "garçonete ruiva com garrafa"
    assert gear_of(waiter) == ["garrafa", "bandeja"] and outfit.street(waiter, 0) == waiter
    materials = dict(design_from_prompt("garçom", 1).appearance.materials)
    assert outfit.asked("garçom", materials, {}, ()).label == "roupa de garçom"
    assert GEAR["seringa"].ready and GEAR["bandeja"].ready
    assert boxing.asked("boxeador de rua") and not boxing.wrapped("boxeador de rua")
    for text in ("boxeador com faixas nas mãos", "boxeador de punhos enfaixados"):
        assert boxing.wrapped(text) and not boxing.asked(text)
    assert boxing.asked("boxeador de luvas azuis e faixa na mão")


def test_skaters_and_capoeira_fighters_are_read_from_the_text() -> None:
    assert gear_of("skatista de boné") == gear_of("garoto com skate azul") == ["skate"]
    assert GEAR["skate"].ready and read_colors("garoto com skate azul")[0]["weapon"]
    assert gear_of("skatista com taco de beisebol")[0] == "taco"
    assert torso.asked("capoeirista") and not torso.asked("capoeirista de camiseta")
    assert "calça branca" in outfit.fuller("capoeirista")
    assert "calça branca" not in outfit.fuller("capoeirista de calça preta")
    assert physique_of("capoeirista negra").name == physique_of("skatista loira").name == "feminino"


@pytest.mark.parametrize(("text", "gear"), [
    ("gladiador", {"espada", "escudo"}), ("gladiador com rede e tridente", {"tridente", "rede"}),
    ("cavaleiro com espadão", {"espadao"}), ("guerreiro com espada gigante", {"espadao"}),
    ("dançarina com leque", {"leque"}), ("dançarina com dois leques azuis", {"leques"}),
    ("alquimista", {"frasco"}), ("engenheira com bomba", {"bomba"}),
    ("bruxa com poção verde", {"frasco"})])
def test_things_of_adventurers_are_read_from_the_text(text: str, gear: set[str]) -> None:
    assert set(gear_of(text)) == gear and all(GEAR[name].ready for name in gear)


def test_gladiators_monks_healers_and_shamans_dress_as_such() -> None:
    fighter = outfit.fuller("gladiador")
    assert torso.asked(fighter) and "saia marrom" in fighter and "elmo" in headgear.gear_of(fighter)
    assert not torso.asked("gladiador de armadura")
    assert "saia" not in outfit.fuller("gladiador de armadura")
    assert "careca" in outfit.fuller("monge com bastão")
    assert "careca" not in outfit.fuller("monge de cabelo branco")
    for text in ("curandeira", "xamã"):
        assert "túnica longa" in outfit.fuller(text)
    assert headgear.gear_of("xamã com máscara de madeira") == ["mascara_tribal"]
    assert read_colors("alquimista com frasco verde")[0]["potion"]


def test_angels_nobles_and_mages_have_clothes_of_their_own() -> None:
    assert "túnica longa" in outfit.fuller("anja de cabelo loiro")
    assert "saia branca" in outfit.fuller("anjo guerreiro com lança")
    assert "calça preta" in outfit.fuller("anjo caído")
    assert headgear.gear_of("anjo guerreiro") == ["aureola"] and not headgear.gear_of("anjo caído")
    assert outfit.robe_of("maga do gelo") == "azul claro"
    assert not outfit.robe_of("maga do gelo de túnica verde") and not outfit.robe_of("maga com cajado")
    assert "avental de couro marrom" in outfit.fuller("ferreiro com avental de couro")
    assert "vestido longo" in outfit.fuller("condessa de vestido vermelho")
    assert "longo" not in outfit.fuller("condessa de vestido curto")


def test_the_wings_of_a_bat_are_dark() -> None:
    assert colours_of("vampiro com asas de morcego")["wings"] != colours_of(
        "vampiro com asas de morcego vermelhas")["wings"]
    assert "wings" not in colours_of("anjo com asas")
    assert gear_of("rei com cetro") == ["cetro"] and set(gear_of("gladiador com rede e tridente")) == {
        "rede", "tridente"}


@pytest.mark.parametrize("pose", ["idle", "sweep", "spin_3", "crouch"])
def test_a_sumo_wrestler_wears_a_belt_and_no_trousers(pose: str) -> None:
    assert mawashi.asked("lutador de sumô") and mawashi.asked("lutador gordo de mawashi vermelho")
    assert not mawashi.asked("lutador de sumô de calça azul")
    skin, dye = "#e0a878", "#c03030"
    colours = {"skin": skin, "hair": "#222222", "cloth": skin, "cape": dye, "pants": skin}
    plain = kit.paint(colours, "pesado", {}, skin, [pose])[pose]
    bare = shorts.wear(torso.bare({pose: plain}, "pesado"), skin, "pesado")
    worn = mawashi.wear(bare, dye, skin)[pose]
    solid = worn.image[..., 3] > 128
    red = solid & (worn.image[..., 0] > 2.2 * worn.image[..., 1].astype(int))
    assert 0.04 < red.sum() / solid.sum() < 0.3
    for side in "rl":  # both feet are still on their legs
        x, y = worn.joints[f"ankle_{side}"][:2]
        col, row = round(worn.ground[0] + x * worn.scale), round(worn.ground[1] - y * worn.scale)
        assert solid[max(row - 20, 0):row + 20, max(col - 20, 0):col + 20].any()
    assert pieces(solid)[1].max() > 0.97 * solid.sum()
    if pose == "idle":  # cloth hangs before the hips, not cords alone
        row = round(worn.ground[1] - (worn.joints["hip_r"][1] - .06) * worn.scale)
        assert max(len(run) for run in "".join("x" if v else " " for v in np.asarray(
            worn.stuff[row] == MADE_OF.index("belt"))).split()) > 0.05 * worn.scale


def _kick(text: str, legs: str):
    """The side kick of the athlete with its arms gone."""
    colours = {**design_from_prompt(text, 1).appearance.materials, "cape": "#2b2326"}
    drawing = kit.paint(colours, "atletico", {}, legs, {"side_kick"})["side_kick"]
    if legs == "#e8e8ec":
        drawing = shorts.wear({"side_kick": drawing}, colours["skin"], "atletico")["side_kick"]
    return drawing, hybrid.without_arms(drawing, PHYSIQUES["atletico"])


def test_the_hip_stays_whole_when_the_arm_leaves_a_side_kick() -> None:
    drawing, body = _kick("lutador de camisa laranja", "#e8e8ec")
    assert drawing.limbs is not None
    arm = drawing.limbs == hybrid.PARTS.index("arm_near") + 1
    sash = arm & (body[..., 3] > 200) & (np.abs(body[..., :3].astype(int) - (43, 35, 38)).max(-1) < 12)
    assert sash.sum() > 0.001 * drawing.scale**2  # it goes on where the arm was
    for side in "rl":  # and the bare shins keep their skin up to the hem
        knee, ankle = (drawing.joints[f"{n}_{side}"][:2] for n in ("knee", "ankle"))
        for share in (0.15, 0.25, 0.5):
            at = knee + (ankle - knee) * share
            spot = (round(drawing.ground[1] - at[1] * drawing.scale),
                    round(drawing.ground[0] + at[0] * drawing.scale))
            assert (body[spot] == drawing.image[spot]).all()
