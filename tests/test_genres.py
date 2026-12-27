"""Game genres, the move library, strike boxes and turning objects."""

from __future__ import annotations

import json
import random
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from spriteforge.animation.poses import BUILTIN, JOINTS, describe
from spriteforge.domain import looks
from spriteforge.domain.animation_spec import AnimationSpec, Keyframe
from spriteforge.domain.genres import FOE_CLIPS, GENRES, find_genre
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import DEFAULT_MATERIALS, WEAPON_WORDS, design_from_prompt, normalise
from spriteforge.domain.view_spec import Direction
from spriteforge.engine import SpriteForge
from spriteforge.packing.atlas import SpriteFrame, pack
from spriteforge.render.effects import find_effect
from spriteforge.render.equipment import add_weapon
from spriteforge.render.goods import GOODS
from spriteforge.render.items import ITEMS
from spriteforge.render.places import PLACES
from spriteforge.render.props import PROPS, SIGHTS, build_prop, find_prop, turns
from spriteforge.render.raster import Scene
from spriteforge.render.ui import find_ui
from spriteforge.render.widgets import WIDGETS, widget_frames
from spriteforge.standalone import find_theme, render_standalone
from spriteforge.world import Thing, draw_thing

PLAYABLE = [g for g in GENRES.values() if g.has_character]


def test_library_is_large_and_every_joint_exists() -> None:
    assert len(BUILTIN) >= 120
    for name, clip in BUILTIN.items():
        assert {j for k in clip.keyframes for j in k.pose} <= JOINTS, name
        assert describe(name)["label"]
        if clip.strike:
            assert any(clip.phase(i) == "active" for i in range(clip.frames)), name


def test_fighting_genre_has_a_full_move_set() -> None:
    moves = GENRES["luta"].animations
    assert len(moves) >= 55
    assert sum(BUILTIN[m].frames for m in moves) >= 350
    for name in ("light_punch", "heavy_kick", "sweep", "special_projectile", "throw", "block_low",
                 "knockdown", "get_up", "ko", "victory"):
        assert name in moves


@pytest.mark.parametrize("text, expected", [
    ("jogo de luta", "luta"), ("fighting game", "luta"), ("Luta", "luta"), ("tiro_topo", "tiro_topo"),
    ("corrida de carros", "corrida"), ("um platformer", "plataforma"), ("culinaria", None)])
def test_genre_names(text: str, expected: str | None) -> None:
    found = find_genre(text)
    assert (found.name if found else None) == expected


@pytest.mark.parametrize("genre", PLAYABLE, ids=lambda g: g.name)
def test_every_move_of_a_genre_fits_its_canvas(forge: SpriteForge, genre) -> None:  # type: ignore[no-untyped-def]
    side = 48 if len(genre.directions) > 2 else 64
    directions = list(genre.directions)[:2]
    spec, _ = forge.create_character(
        genre.example, character_id="c", width=side, height=side, view=genre.view, genre=genre.name,
        directions=directions)
    made = forge.generate(GenerationRequest(
        task="character_animation", character_id="c", animations=list(genre.animations),
        directions=directions))
    report = made.metadata.validation
    assert report and report.passed, report
    assert report.value("clipped_pixels") == 0
    assert spec.genre == genre.name


@pytest.mark.parametrize("genre", GENRES.values(), ids=lambda g: g.name)
def test_extras_are_understood_without_a_model(genre) -> None:  # type: ignore[no-untyped-def]
    for task, prompt, _, _ in genre.extras:
        known = {"object": lambda p: build_prop(p, 1)[2], "vfx": lambda p: find_effect(p)[3],
                 "ui": lambda p: find_ui(p)[2], "background": lambda p: find_theme(p)[2],
                 "tileset": lambda p: True}[task](prompt)
        assert known, (genre.name, prompt)


def test_strike_boxes_reach_the_atlas(forge: SpriteForge) -> None:
    forge.create_character("lutador de karate", character_id="ken", seed=1, view="side", genre="luta",
                           directions=[Direction.E])
    made = forge.generate(GenerationRequest(
        task="character_animation", character_id="ken", animations=["medium_kick", "fight_idle"]))
    kick = [f for f in made.metadata.frames if f.animation == "medium_kick"]
    assert [f.phase for f in kick] == ["startup"] * 2 + ["active"] * 2 + ["recovery"] * 2
    for f in kick:
        assert f.hurtbox and (f.hitbox is not None) == (f.phase == "active")
        if f.hitbox:
            assert 0 <= f.hitbox[0] < f.hitbox[2] <= 64 and f.hitbox[2] > 40  # in front of the body
    atlas = json.loads((Path(made.directory) / f"{made.metadata.name}.json").read_text("utf-8"))
    active = next(f for f in atlas["frames"] if f["phase"] == "active")
    assert active["hitbox"]["w"] > 0
    assert next(f for f in atlas["frames"] if f["animation"] == "fight_idle")["phase"] is None
    again = forge.regenerate(made.asset_id, [kick[2].name])
    assert next(f for f in again.metadata.frames if f.name == kick[2].name).hitbox == kick[2].hitbox


def test_strike_needs_an_active_window() -> None:
    with pytest.raises(ValueError, match="together"):
        AnimationSpec(name="x", keyframes=[Keyframe(t=0)], strike="wrist_r")


def test_guns_flash_and_special_moves_glow_inside_the_locked_palette(forge: SpriteForge) -> None:
    spec, _ = forge.create_character(
        "astronauta", character_id="a", seed=1, view="side", genre="tiro", directions=[Direction.E])
    assert spec.equipment.weapon == "rifle"
    made = forge.generate(GenerationRequest(
        task="character_animation", character_id="a", animations=["shoot", "cast"]))
    assert made.metadata.validation and made.metadata.validation.passed


@pytest.mark.parametrize("text, name", [
    ("celeiro vermelho", "barn"), ("torre de gelo", "ice_tower"), ("macieira", "fruit_tree"),
    ("kit médico", "medkit"), ("mina de ouro", "gold_mine"), ("cesta de basquete", "hoop"),
    ("carro de polícia", "police_car"), ("carro de corrida azul", "racer"), ("trator", "tractor"),
    ("bandeira quadriculada", "checkered_flag"), ("carro vermelho", "car"), ("casa", "house")])
def test_new_objects_are_named_in_plain_words(text: str, name: str) -> None:
    assert next(n for n, words, _ in PROPS if re.search(words, normalise(text))) == name


@pytest.mark.parametrize("text, name", [
    ("pão", "bread"), ("coxa de frango", "meat"), ("ovo de galinha", "egg"),
    ("mesa de madeira", "table"),
    ("estante de livros", "shelf"), ("moinho de vento", "windmill"), ("barraca de feira", "stall"),
    ("bigorna", "anvil"), ("caldeirão", "cauldron"), ("balista", "ballista"), ("mapa do tesouro", "map"),
    ("saco de moedas", "money_bag"), ("laranja", "orange"), ("bola de cristal", "crystal_ball"),
    ("vara de pescar", "fishing_rod"), ("dado", "die"), ("cadeira de rodas", "wheelchair"),
    ("árvore de natal", "xmas_tree"), ("vaso sanitário", "toilet"), ("vaso de flores", "flowers"),
    ("botão vermelho", "push_button"), ("carrinho de compras", "shopping_cart"), ("sol", "sun"),
    ("escudo com sol", "shield"), ("escudo laranja", "shield"), ("capacete com pena", "helmet"),
    ("armadilha de espinhos", "spikes"), ("caixa laranja", "crate"), ("bola laranja", "ball"),
    ("barco a vela", "sailboat"), ("barco", "boat"), ("torre de canhão", "cannon_tower"),
    ("bota de couro", "boots"),
    ("boné azul", "cap"),
    ("osso", "bone"), ("castelo de areia", "sand_castle"), ("moinho de água", "water_mill"),
    ("casa na árvore", "tree_house"), ("foguete", "rocket"), ("nave", "spaceship"),
    ("navio pirata", "pirate_ship"), ("caminhão de bombeiros", "fire_truck"),
    ("trem azul", "locomotive"),
    ("torre de petróleo", "oil_derrick"), ("balão de ar quente", "hot_air_balloon"),
    ("balão", "balloon"),
    ("câmera de segurança", "security_camera"), ("câmera", "camera"), ("lança-foguetes", "bazooka"),
    ("chave inglesa", "wrench"), ("chave", "key"), ("maça de guerra", "mace"), ("maçã", "apple"),
    ("estrela ninja", "shuriken"), ("mina terrestre", "land_mine"), ("relógio de pulso", "wristwatch"),
    ("bola de fogo", "fireball"), ("bola de boliche", "bowling_ball"), ("caça-níquel", "slot_machine"),
    ("tabuleiro de xadrez", "chessboard"), ("urso de pelúcia", "teddy_bear"), ("caveira", "skull"),
    ("pote de ouro", "pot_of_gold"), ("rocket launcher", "bazooka"), ("motosserra", "chainsaw"),
    ("canhão de braço", "arm_cannon"), ("canhão", "cannon"),
    ("ovo frito", "fried_egg"), ("ovo", "egg"), ("faca de cozinha", "kitchen_knife"), ("faca", "dagger"),
    ("bateria musical", "drum_kit"), ("bateria", "battery"), ("muro de tijolo", "wall"),
    ("tijolo", "brick"), ("batata frita", "fries"), ("pá dourada", "shovel"),
    ("limão", "lemon"), ("pá", "shovel"), ("garrafa", "bottle"), ("bola de lã", "yarn"),
    ("camisa", "shirt"), ("camiseta", "t_shirt"), ("camisa de futebol", "jersey"), ("tênis", "sneakers"),
    ("raquete de tênis", "racket"), ("meia", "socks"), ("meia lua", "moon"), ("short", "shorts"),
    ("short sword", "sword"), ("chapéu", "fedora"), ("chapéu de mago", "hat"), ("wizard hat", "hat"),
    ("chapéu de palha", "straw_hat"), ("chapéu de pirata", "pirate_hat"), ("capacete", "helmet"),
    ("capacete de moto", "moto_helmet"), ("capacete viking", "viking_helmet"),
    ("máscara de gás", "gas_mask"), ("máscara", "carnival_mask"), ("gravata", "necktie"),
    ("gravata borboleta", "bow_tie"), ("relógio de bolso", "pocket_watch"), ("sombrinha", "umbrella"),
    ("dress shoes", "dress_shoes"), ("saco de moedas", "money_bag"),
    ("delegacia", "police_station"), ("quartel dos bombeiros", "fire_station"), ("casa", "house"),
    ("casa mal-assombrada", "haunted_house"), ("casa japonesa", "japanese_house"),
    ("casinha de cachorro", "kennel"), ("caixa d'água", "water_tower"), ("caixa", "crate"),
    ("torre de vigia", "watchtower"), ("torre de tesla", "tesla_tower"),
    ("estação de trem", "train_station"),
    ("ponto de ônibus", "bus_stop"), ("tenda de circo", "circus_tent"), ("banco central", "bank"),
    ("fábrica", "factory"), ("estufa", "greenhouse"), ("galinheiro", "coop"), ("cemitério", "cemetery"),
    ("coliseu", "arena"), ("cerejeira", "cherry_tree"), ("cereja", "cherries"),
    ("pinheiro com neve", "snowy_pine"), ("bananeira", "banana_tree"), ("banana", "banana"),
    ("milharal", "cornfield"), ("milho", "corn"), ("arbusto com frutas", "berry_bush"),
    ("cerca viva", "hedge"), ("arco de pedra", "stone_arch"), ("arco de madeira", "bow"),
    ("ponte de pedra", "stone_bridge"), ("ponte de madeira", "bridge"), ("portão de ferro", "iron_gate"),
    ("saco de areia", "sandbags"), ("rede de pesca", "fishing_net"), ("arame farpado", "barbed_wire"),
    ("cachoeira", "waterfall"), ("caverna", "cave"), ("cais", "dock"),
    ("caminhão de lixo", "garbage_truck"), ("caminhão", "truck"), ("caminhão betoneira", "mixer_truck"),
    ("caminhão pipa", "tank_truck"),
    ("monster truck", "monster_truck"), ("carro conversível", "convertible"),
    ("carro voador", "flying_car"), ("carro abandonado", "wreck"),
    ("carro", "car"), ("kombi", "camper_van"),
    ("bonde", "tram"), ("metrô", "subway"), ("teleférico", "cable_car"), ("vespa", "scooter"),
    ("trator de esteira", "bulldozer"),
    ("navio de guerra", "warship"), ("porta-aviões", "aircraft_carrier"),
    ("navio pirata", "pirate_ship"), ("navio", "cruise_ship"), ("barco a remo", "rowboat"),
    ("barco de pesca", "fishing_boat"), ("bote salva-vidas", "life_ring"), ("balsa", "raft"),
    ("avião", "plane"), ("avião comercial", "airliner"), ("hidroavião", "seaplane"),
    ("caça a jato", "jet_fighter"), ("caça-níquel", "slot_machine"), ("caça ao tesouro", "chest"),
    ("ônibus", "bus"), ("ônibus espacial", "space_shuttle"), ("nave", "spaceship"),
    ("nave alienígena", "alien_ship"), ("aquário", "aquarium"), ("torre de rádio", "radio_tower"),
    ("rádio", "radio"),
    ("pão de queijo", "cheese_bread"), ("pão", "bread"), ("queijo", "cheese"),
    ("frango assado", "roast_chicken"),
    ("cachorro quente", "hot_dog"), ("espeto", "skewer"), ("batata frita", "fries"),
    ("melancia", "watermelon"),
    ("melão", "melon"), ("mel", "honey"), ("chá", "tea"), ("manga", "mango"), ("taco", "taco"),
    ("taco de beisebol", "bat"), ("coxinha", "coxinha"), ("torta", "pie"), ("bolo", "cake"),
    ("carvão", "coal"), ("mina de carvão", "gold_mine"), ("tábua", "planks"),
    ("caixa de madeira", "crate"),
    ("couro", "leather"), ("bota de couro", "boots"), ("lã", "wool"), ("bola de lã", "yarn"),
    ("dente de dragão", "fang"), ("ovo de dragão", "dragon_egg"), ("veneno", "poison"),
    ("poção", "potion"), ("poça de ácido", "acid_puddle"), ("poça de água", "puddle"),
    ("espada quebrada", "broken_sword"), ("ídolo de ouro", "idol"), ("bala de canhão", "cannonball"),
    ("bala", "candy"), ("carta de baralho", "playing_card"), ("carta", "letter"),
    ("pergaminho", "scroll"),
    ("cadeado", "padlock"), ("corrente", "chain_links"), ("cruz", "cross"), ("bandagem", "bandage"),
    ("abajur", "desk_lamp"), ("lâmpada", "light_bulb"), ("beliche", "bunk_bed"), ("cama", "bed"),
    ("escrivaninha", "desk"), ("copo", "drinking_glass"), ("cabo", "cable"), ("esteira", "treadmill"),
    ("esteira rolante", "conveyor"), ("saco de pancada", "punching_bag"), ("saco de ração", "feed_sack"),
    ("saco de areia", "sandbags"), ("globo de neve", "snow_globe"),
    ("controle remoto", "remote_control"),
    ("controle de videogame", "game_console"), ("avião de papel", "paper_plane"),
    ("barco de papel", "paper_boat"), ("robô de brinquedo", "toy_robot"), ("filmadora", "movie_camera"),
    ("câmera", "camera"), ("caixa registradora", "cash_register"), ("caixinha de música", "music_box"),
    ("reator", "reactor"), ("usina nuclear", "nuclear_plant"), ("gerador", "generator"),
    ("campo de força", "force_field"), ("laser", "laser_gate"),
    ("porta de laser", "laser_gate"), ("braço mecânico", "robot_arm"), ("checkpoint", "checkpoint"),
    ("ovo alienígena", "alien_egg"), ("planta carnívora", "carnivorous_plant"),
    ("grade de ferro", "iron_bars"), ("tijolo de lego", "toy_bricks"), ("tijolo", "brick"),
    ("mesa de sinuca", "pool_table"), ("prédio residencial", "apartment_block"), ("prédio", "building"),
    ("bomba relógio", "plastic_charge"), ("bomba", "bomb")])
def test_the_object_named_first_is_the_one_drawn(text: str, name: str) -> None:
    assert build_prop(text, 1)[2] == name


@pytest.mark.parametrize("text, colour", [
    ("escudo de ouro", "#e8b838"), ("estátua de ouro", "#e8b838"), ("castelo de gelo", "#9adcf6"),
    ("porta de ferro", "#98a2b4"), ("ponte de pedra", "#8d8f9c"), ("peitoral de couro", "#8a5230"),
    ("bota de ferro", "#98a2b4"), ("muro de tijolo", "#b0563c"),
    ("saco de ouro", None), ("anel de rubi", None), ("balde de gelo", None), ("mina de ouro", None),
    ("torre de gelo", None), ("bola de cristal", None), ("buraco negro", None), ("laranja", None)])
def test_what_a_thing_is_made_of_colours_it(text: str, colour: str | None) -> None:
    """Gold in a sack does not make the sack golden, and a colour in the text goes first."""
    kind = find_prop(normalise(text))
    if colour is None:
        build = next(build for name, _, build in PROPS if name == kind)
        colour = build(Scene(), random.Random(1))["main"]
        assert build_prop(text, 1)[1]["main"] == colour
        return
    assert build_prop(text, 1)[1]["main"] == colour
    assert build_prop(f"{text} roxo", 1)[1]["main"] == build_prop("cristal roxo", 1)[1]["main"]


@pytest.mark.parametrize("text, target", [("espada de gelo", "metal"), ("espada dourada", "metal"),
                                          ("cajado de fogo", "glow"), ("arco de ouro", "wood")])
def test_weapons_take_their_material_on_the_blade(text: str, target: str) -> None:
    assert build_prop(text, 1)[1][target] != build_prop(text.split()[0], 1)[1][target]


def test_every_weapon_has_its_colours_without_a_hand() -> None:
    known = set(build_prop("espada", 1)[1])
    for _, kind in (*looks.WEAPONS, *WEAPON_WORDS):
        alone = Scene()
        add_weapon(alone, kind, np.zeros(3), np.eye(3))
        assert alone.prims and {p.material for p in alone.prims} <= known, kind


def test_a_gun_alone_lies_on_its_side() -> None:
    for text in ("fuzil", "pistola", "lança-foguetes"):
        image, _ = draw_thing(Thing(text, 64, 64, 0, 0))
        rows, columns = np.nonzero(image[..., 3])
        assert np.ptp(columns) > np.ptp(rows)


@pytest.mark.parametrize("name, words, build", [*SIGHTS, *PLACES, *ITEMS, *GOODS],
                         ids=[n for n, _, _ in (*SIGHTS, *PLACES, *ITEMS, *GOODS)])
def test_every_object_fills_a_small_sprite(name: str, words: str, build) -> None:  # type: ignore[no-untyped-def]
    """Readable at 32 pixels: its own colours, standing on the ground and not a speck."""
    drawn = Scene()
    materials = {**DEFAULT_MATERIALS, "flame": "", "flame_core": "", "stone": "", "tyre": "",
                 **build(drawn, random.Random(1))}
    assert "main" in materials and {p.material for p in drawn.prims} <= set(materials)
    asks = [*re.findall(r"[a-z]{3,}(?: [a-z]{3,})*", words.replace(r"\b", "|")), "saco de moedas",
            "posto de gasolina", "casa na arvore", "castelo de areia", "porta de laser", "trem bala",
            "montanha russa", "caminhao betoneira", "buggy", "hidroaviao",
            "esteira rolante", "painel de controle", "capsula criogenica", "corais",
            "caminhao dos bombeiros", "balao de ar quente", "torre de petroleo", "nunchaku", "alga",
            "mina terrestre", "relogio de pulso", "videogame", "pote de ouro", "prancha de surfe",
            "patins", "ar condicionado", "maca de hospital", "tubo de ensaio", "bola de fogo",
            "sanfona", "bateria musical", "novelo", "tijolo", "mouse", "balde", "furadeira",
            "fone de ouvido", "batata frita", "ovo frito", "limao", "camarao",
            "carrinho de mao", "ferro de passar", "prato de comida", "coco",
            "camisa de futebol", "tenis", "macacao", "salto alto", "meia", "chapeu", "chapeu de pirata",
            "chapeu de cowboy", "capacete de moto", "capacete viking", "mascara de carnaval",
            "mascara ninja", "mascara de teatro",
            "gravata borboleta", "asa de anjo", "asa de demonio", "manequim", "cachecol",
            "corpo de bombeiros", "estacao de trem", "ponto de onibus", "casa mal assombrada",
            "torre de tesla", "pinheiro com neve", "arbusto com frutas", "milharal", "arrozal",
            "saco de areia", "caminhao de lixo", "caminhao pipa", "caminhao basculante", "carro voador",
            "caminhao de sorvete", "carro funerario", "carro queimado", "carro abandonado", "guincho",
            "carrinho de golfe", "carrinho de bebe", "navio de guerra", "navio cargueiro", "navio",
            "barco de pesca", "barco a remo", "aviao comercial", "caca a jato", "onibus espacial",
            "nave alienigena", "torre de radio", "cachorro quente", "linguica", "macarrao", "pastel",
            "frango assado", "pao de queijo", "lata de cerveja", "pessego", "melao", "couve",
            "carvao", "tabua", "couro", "tecido", "dente", "cubo de gelo", "estalactite",
            "poca de acido", "poca de sangue", "frasco vazio", "olho", "mao de zumbi", "orbe",
            "circulo magico", "fragmento de alma", "ovo de dragao", "timao", "bandagem",
            "bala de canhao", "carta de baralho", "espada quebrada", "cantil", "cruz",
            "carteira escolar", "abajur", "maquina de cafe", "copo", "esfregao", "caixa de fosforo",
            "saco de pancada", "rede de volei", "anzol", "coleira", "comedouro", "saco de racao",
            "globo de neve", "caixinha de musica", "maquina de escrever", "filmadora", "robo de lata",
            "fantasma de pano", "fogos de artificio", "fita cassete", "cd", "controle remoto",
            "pen drive", "aviao de papel", "barco de papel", "io io", "juke box",
            "nucleo de energia", "console de comando", "campo de forca", "braco mecanico",
            "tubo de clonagem", "capsula de fuga", "teleporte", "bomba relogio", "cartao de acesso",
            "laser", "ponto de salvamento", "checkpoint", "planta carnivora", "ovo alienigena",
            "planta alienigena", "grade de ferro", "caixa registradora", "mesa de sinuca",
            "bloco de montar", "apartamento"]
    text = next(ask for ask in asks if build_prop(ask, 1)[2] == name)
    assert abs(build_prop(text, 1)[0].min_y()) < 0.001
    image, _ = draw_thing(Thing(text, 32, 32, 0, 0))
    assert (image[..., 3] > 0).sum() > 90


@pytest.mark.parametrize("text, kind", [
    ("três corações de vida", "hearts"), ("balão de fala", "bubble"), ("botão de pausa", "pause"),
    ("direcional", "dpad"), ("minimapa", "minimap"), ("barra de vida", "bar"),
    ("janela de configurações", "panel"),
    ("ícone de coração", "slot"), ("botão verde", "button"), ("faixa de título", "ribbon"),
    ("caixa de seleção", "checkbox"), ("cursor", "cursor")])
def test_interface_words(text: str, kind: str) -> None:
    assert find_ui(text)[0] == kind and find_ui(text)[2]


@pytest.mark.parametrize("name", [name for name, *_ in WIDGETS])
def test_the_states_of_a_piece_differ_and_fit(name: str) -> None:
    for width, height in ((32, 32), (96, 32), (24, 40)):
        states = widget_frames(name, "#3a78c4", width, height)
        assert all(im.shape == (height, width, 4) and (im[..., 3] > 0).any() for _, im in states)
        assert len({im.tobytes() for _, im in states}) == len(states)


def test_an_icon_shows_its_object() -> None:
    def icon(text: str) -> np.ndarray:
        made = render_standalone(GenerationRequest(task="ui", prompt=text, width=48, height=48), 1, None)
        return made.frames[0].image[..., :3].astype(int)

    empty, potion, red = icon("ícone"), icon("ícone de poção"), icon("ícone de poção vermelha")
    assert (np.abs(empty - potion).sum(-1) > 0).mean() > 0.1
    assert np.array_equal(empty[:4], red[:4])  # the frame keeps its colour
    assert (np.abs(potion - red).sum(-1) > 0).mean() > 0.05


def test_vehicles_turn_with_one_pivot(forge: SpriteForge) -> None:
    assert turns("carro vermelho") and not turns("moeda")
    made = forge.generate(GenerationRequest(
        task="object", prompt="carro vermelho", view="overhead", directions=list(Direction)))
    frames = made.metadata.frames
    assert len(frames) == 8 and len({f.pivot for f in frames}) == 1
    assert {f.direction for f in frames} == {d.value for d in Direction}


@pytest.mark.parametrize("text", ["sofá", "cama", "loja", "cadeira de rodas", "geladeira"])
def test_furniture_faces_the_direction_asked(forge: SpriteForge, text: str) -> None:
    """Seen straight from the front, a piece is as wide to the left as to the right."""
    from spriteforge.render.props import DISPLAY_TURN
    from spriteforge.render.raster import rot_y, vec
    scene, _, kind = build_prop(text, 1)
    scene.transform(rot_y(-DISPLAY_TURN[kind or ""]), vec(0, 0, 0))
    xs = [p.center[0] for p in scene.prims]
    assert abs(max(xs) + min(xs)) < 0.12
    made = forge.generate(GenerationRequest(task="object", prompt=text, directions=[
        Direction.S, Direction.E, Direction.N, Direction.W]))
    assert {f.direction for f in made.metadata.frames} == {"S", "E", "N", "W"}


def test_game_pack_without_a_character(forge: SpriteForge) -> None:
    made = forge.create_game("quebra_cabeca")
    assert len(made) == len(GENRES["quebra_cabeca"].extras)
    assert all(r.metadata.validation and r.metadata.validation.passed for r in made)


@pytest.mark.parametrize("genre", [
    g for g in GENRES.values() if g.foes and g.view != "side"], ids=lambda g: g.name)
def test_enemies_of_a_genre_are_known_bodies(genre) -> None:  # type: ignore[no-untyped-def]
    for prompt in (*genre.foes, *filter(None, [genre.boss])):
        design = design_from_prompt(prompt, 1)
        people = prompt.startswith(("zumbi", "esqueleto", "goblin", "demônio", "minotauro", "lobisomem"))
        assert (design.appearance.rig == "humanoid") == people
        assert not design.unmatched, prompt


def test_a_farm_comes_with_its_animals(forge: SpriteForge, monkeypatch: pytest.MonkeyPatch) -> None:
    farm = replace(GENRES["fazenda"], animations=("idle", "walk"), extras=(), size=48,
                   directions=(Direction.S,), foes=("vaca", "galinha"), boss="hidra")
    monkeypatch.setitem(GENRES, "fazenda", farm)
    made = forge.create_game("fazenda", character_id="ana", foes=True)
    assert [r.metadata.character_id for r in made] == [
        "ana", "ana_vaca", "ana_galinha", "ana_hidra"]
    assert [forge.workspace.load_character(c).width for c in ("ana_vaca", "ana_hidra")] == [48, 96]
    assert {f.animation for f in made[1].metadata.frames} == set(FOE_CLIPS)
    assert all(r.metadata.validation and r.metadata.validation.passed for r in made)


def test_very_long_sheets_become_a_grid() -> None:
    def image(c: int, i: int) -> np.ndarray:  # no two alike: equal ones would share a cell
        return np.full((128, 128, 4), (c, i, 0, 255), dtype=np.uint8)

    frames = [SpriteFrame(f"c{c}_{i}", image(c, i), (0, 0), animation=f"c{c}", index=i)
              for c in range(80) for i in range(6)]
    sheet, meta = pack(frames)
    assert max(sheet.shape[:2]) <= 8192 and len({(m.x, m.y) for m in meta}) == 480


@pytest.mark.parametrize("prompt, kind", [
    ("espada dourada com rubi", "sword"), ("baú com moedas", "chest"),
    ("bola de futebol", "soccer_ball"),
    ("tanque de guerra", "tank"), ("fuzil", "rifle"), ("rubi", "gem"), ("tocha", "torch")])
def test_the_first_object_named_is_drawn(prompt: str, kind: str) -> None:
    assert build_prop(prompt, 1)[2] == kind
