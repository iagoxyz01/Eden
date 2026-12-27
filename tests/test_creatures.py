from __future__ import annotations

import numpy as np
import pytest

from spriteforge.animation.beasts import BEASTS
from spriteforge.animation.creatures import CREATURES
from spriteforge.animation.critters import CRITTERS
from spriteforge.animation.fauna import FAUNA
from spriteforge.animation.flock import FLOCK
from spriteforge.animation.forest import FOREST
from spriteforge.animation.garden import GARDEN
from spriteforge.animation.haunts import HAUNTS
from spriteforge.animation.machines import MACHINES
from spriteforge.animation.myths import MYTHS
from spriteforge.animation.oddities import ODDITIES
from spriteforge.animation.poses import BUILTIN, CORE, sample_pose
from spriteforge.animation.rig import pose_character
from spriteforge.animation.sea import SEA
from spriteforge.animation.wild import WILD
from spriteforge.animation.zoo import ZOO
from spriteforge.config import Settings
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.prompt import design_from_prompt
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.engine import SpriteForge
from spriteforge.render.character import fit_body_scale, fit_character, genre_clips, render_character
from spriteforge.validation import metrics as m

WORDS = {"cow": "vaca malhada", "pig": "porco", "sheep": "ovelha", "horse": "cavalo marrom",
         "chicken": "galinha", "spider": "aranha gigante", "crab": "caranguejo", "snake": "cobra verde",
         "eye": "olho voador", "plant": "planta carnívora", "golem": "golem de pedra",
         "dragon": "dragão azul", "bear": "urso pardo", "cat": "gato laranja", "lion": "leão",
         "tiger": "tigre", "elephant": "elefante", "rat": "rato gigante", "deer": "cervo",
         "rabbit": "coelho branco", "frog": "sapo verde", "penguin": "pinguim",
         "camel": "camelo", "goat": "cabra branca", "donkey": "burro", "duck": "pato", "turkey": "peru",
         "octopus": "polvo roxo",
         "rhino": "rinoceronte", "hippo": "hipopótamo", "giraffe": "girafa", "zebra": "zebra",
         "capybara": "capivara", "jaguar": "onça pintada", "panda": "urso panda",
         "triceratops": "triceratops", "trex": "dinossauro t-rex", "kangaroo": "canguru",
         "snail": "caracol", "flamingo": "flamingo", "elemental": "elemental de fogo",
         "boar": "javali", "bull": "touro",
         "dog": "cachorro marrom", "squirrel": "esquilo", "peacock": "pavão",
         "butterfly": "borboleta azul", "caterpillar": "lagarta verde", "mimic": "mímico",
         "unicorn": "unicórnio", "gorilla": "gorila", "monkey": "macaco",
         "crocodile": "jacaré", "owl": "coruja", "eagle": "águia", "phoenix": "fênix",
         "bee": "abelha gigante", "ant": "formiga gigante", "snowman": "boneco de neve",
         "pumpkin": "abóbora monstro",
         "armadillo": "tatu-bola", "raccoon": "guaxinim", "skunk": "gambá", "otter": "lontra",
         "koala": "coala", "sloth": "bicho-preguiça", "anteater": "tamanduá-bandeira",
         "lizard": "lagarto verde", "chameleon": "camaleão", "ostrich": "avestruz", "toucan": "tucano",
         "dragonfly": "libélula", "whale": "baleia azul", "dolphin": "golfinho",
         "jellyfish": "água-viva", "starfish": "estrela-do-mar", "seahorse": "cavalo-marinho",
         "seal": "leão-marinho", "griffin": "grifo", "cerberus": "cão de três cabeças",
         "chimera": "quimera", "worm": "minhoca gigante", "genie": "gênio da lâmpada",
         "tank": "tanque de guerra", "helicopter": "helicóptero", "catapult": "catapulta",
         "ballista": "balista", "beetle": "besouro gigante", "ladybug": "joaninha",
         "spiderbot": "robô aranha",
         "fire_snake": "boitatá", "fire_mule": "mula sem cabeça",
         "pegasus": "pégaso", "manticore": "manticora", "basilisk": "basilisco", "banshee": "banshee",
         "wraith": "espectro com corrente", "cactus": "cacto monstro", "grimoire": "livro mágico voador",
         "living_blade": "espada possuída", "gel_cube": "cubo gelatinoso", "llama": "lhama",
         "moose": "alce", "hyena": "hiena", "hamster": "hamster", "walrus": "morsa",
         "eel": "enguia elétrica", "lobster": "lagosta", "mantis": "louva-a-deus",
         "leech": "sanguessuga", "centipede": "centopeia",
         "badger": "texugo", "beaver": "castor", "platypus": "ornitorrinco", "ferret": "furão",
         "tapir": "anta", "lemur": "lêmure", "bison": "bisão", "antelope": "antílope", "lynx": "lince",
         "panther": "pantera", "axolotl": "axolote", "stegosaurus": "estegossauro",
         "ankylosaurus": "anquilossauro", "brachiosaurus": "braquiossauro",
         "spinosaurus": "espinossauro", "pterodactyl": "pterodáctilo", "swan": "cisne",
         "wader": "cegonha", "songbird": "bem-te-vi", "hummingbird": "beija-flor",
         "pelican": "pelicano", "dodo": "dodô", "fly": "mosca", "mosquito": "mosquito",
         "firefly": "vaga-lume", "cockroach": "barata", "grasshopper": "gafanhoto", "ray": "arraia",
         "puffer": "baiacu", "narwhal": "narval", "sphinx": "esfinge", "stalker": "xenomorfo",
         "wyvern": "wyvern", "sea_serpent": "leviatã", "naga": "naga", "brain": "cérebro flutuante",
         "flying_skull": "caveira voadora", "virus": "vírus", "germ": "bactéria",
         "wisp": "fogo-fátuo", "storm_cloud": "nuvem com raiva", "giant_hand": "mão gigante",
         "shade": "sombra viva", "tentacle": "tentáculo", "cocoon": "casulo",
         "living_carrot": "cenoura viva", "living_potato": "batata viva",
         "living_tomato": "tomate assassino", "living_egg": "ovo com pernas",
         "living_bomb": "bomba com pernas", "living_rock": "pedra viva", "owlbear": "urso-coruja",
         "winged_pig": "porco voador", "long_dragon": "dragão chinês", "squid": "lula",
         "clownfish": "peixe-palhaço"}


def spec_of(prompt: str, size: int = 48) -> CharacterSpec:
    d = design_from_prompt(prompt, 1)
    spec = CharacterSpec(id="t", width=size, height=size, appearance=d.appearance,
                         equipment=d.equipment, body=d.body, view=ViewSpec.preset("topdown"),
                         genre="acao")
    spec.body_scale = fit_body_scale(spec)
    return spec


def test_every_creature_has_words() -> None:
    assert set(WORDS) == {*CREATURES, *BEASTS, *CRITTERS, *FLOCK, *GARDEN, *WILD, *FOREST, *SEA, *MYTHS,
                          *MACHINES, *HAUNTS, *FAUNA, *ZOO, *ODDITIES}


@pytest.mark.parametrize("rig", WORDS)
def test_a_creature_moves_inside_its_canvas_and_looks_different_from_each_side(rig: str) -> None:
    spec = spec_of(WORDS[rig])
    assert spec.appearance.rig == rig
    assert spec.equipment.weapon == "none"
    assert genre_clips(spec, "acao") == list(CORE)
    for clip in CORE.values():
        drawn = [render_character(spec, clip, i, Direction.S).rendered.rgba for i in range(clip.frames)]
        assert all(m.clipped_pixels(image) == 0 and m.solid(image).mean() > 0.02 for image in drawn)
        assert any(not np.array_equal(drawn[0], image) for image in drawn[1:]), clip.name
    views = {render_character(spec, CORE["idle"], 0, d).rendered.rgba.tobytes() for d in Direction}
    assert len(views) == 8


@pytest.mark.parametrize("prompt", [
    "cavaleiro com escudo de dragão", "domador de cobras", "homem aranha", "guerreira e seu cavalo",
    "homem com fantasia de urso", "ninja com máscara de aranha", "fazendeiro com galinhas",
    "mendigo com cachorro",
    "caçador de lobos com arco", "mago com coruja", "lagarto humanoide com lança",
    "guerreira medusa", "soldado com tanque", "piloto de helicóptero",
    "harpia", "pirata com tatuagem", "mulher com papagaio"])
def test_people_stay_people(prompt: str) -> None:
    assert design_from_prompt(prompt, 1).appearance.rig == "humanoid"


def test_words_that_share_a_beginning_name_different_animals() -> None:
    rigs = {p: design_from_prompt(p, 1).appearance.rig for p in (
        "cavalo", "cavalo-marinho", "leão", "leão-marinho", "lagarta", "lagartixa", "arara", "tucano")}
    assert rigs == {"cavalo": "horse", "cavalo-marinho": "seahorse", "leão": "lion",
                    "leão-marinho": "seal", "lagarta": "caterpillar", "lagartixa": "lizard",
                    "arara": "eagle", "tucano": "toucan"}


@pytest.mark.parametrize(("prompt", "rig"), [
    ("suçuarana", "panther"), ("leoa", "panther"), ("jaguatirica", "jaguar"), ("coiote", "quadruped"),
    ("suricato", "ferret"), ("tanuki", "raccoon"), ("orangotango", "gorilla"), ("búfalo", "bison"),
    ("cisne negro", "swan"), ("garça branca", "wader"), ("pardal", "songbird"), ("gaivota", "eagle"),
    ("sucuri", "snake"), ("grilo", "grasshopper"), ("larva", "caterpillar"), ("minhocão", "worm"),
    ("serpente marinha", "sea_serpent"), ("homem cobra", "naga"), ("gênio", "genie"),
    ("ameba", "slime"), ("caixa mímica", "mimic"), ("tartaruga dragão", "shell"),
    ("tartaruga", "shell"), ("piranha", "fish"), ("kraken", "octopus")])
def test_a_relative_borrows_the_body_that_is_closest(prompt: str, rig: str) -> None:
    assert design_from_prompt(prompt, 1).appearance.rig == rig


@pytest.mark.parametrize("prompt", [
    "guerreiro com espada barata", "menino gênio", "mago da nuvem", "cozinheiro com batata",
    "caçador de panteras", "cientista com vírus", "sátiro", "anúbis", "gnoll com machado", "yokai"])
def test_a_word_of_the_bestiary_does_not_turn_a_person_into_a_beast(prompt: str) -> None:
    assert design_from_prompt(prompt, 1).appearance.rig == "humanoid"


def test_bones_and_size_change_the_beast() -> None:
    plain, bones = (design_from_prompt(p, 1) for p in ("cavalo", "cavalo esqueleto"))
    assert (plain.appearance.rig, bones.appearance.rig) == ("horse", "horse")
    assert plain.appearance.materials["skin"] != bones.appearance.materials["skin"] == "#e4dcc6"
    assert design_from_prompt("galinha gigante", 1).body.height >= 1.1 > design_from_prompt(
        "galinha", 1).body.height


@pytest.mark.parametrize(("prompt", "layer"), [
    ("tanque", "flash"), ("helicóptero", "flash"), ("robô aranha", "flash")])
def test_a_machine_fires_when_it_strikes_and_burns_when_it_breaks(prompt: str, layer: str) -> None:
    spec = spec_of(prompt, 64)
    seen = {name: {q.layer for i in range(BUILTIN[name].frames) for q in pose_character(
        spec, sample_pose(BUILTIN[name], i / BUILTIN[name].frames), 0).scene.prims}
        for name in ("idle", "attack", "death")}
    assert layer in seen["attack"] and layer not in seen["idle"]
    assert "fire" in seen["death"] and "fire" not in seen["attack"]


def test_the_mule_of_the_legend_has_fire_for_a_head() -> None:
    layers = {q.layer for q in pose_character(
        spec_of("mula sem cabeça"), sample_pose(BUILTIN["idle"], 0), 0).scene.prims}
    assert "fire" in layers and not {"head", "face"} & layers
    assert [design_from_prompt(p, 1).appearance.rig for p in ("mula", "yeti", "pé grande")] == [
        "donkey", "gorilla", "gorilla"]


def test_the_colour_of_a_machine_is_on_its_plates() -> None:
    assert design_from_prompt("tanque azul", 1).appearance.materials["armor"] == "#3a68c4"


def test_an_element_colours_what_is_made_of_it() -> None:
    ice, plain = (design_from_prompt(p, 1).appearance.materials for p in ("dragão de gelo", "dragão"))
    assert ice["skin"] != plain["skin"] and "flame" in ice and "flame" not in plain
    assert design_from_prompt("sapo gigante", 1).body.height > design_from_prompt("sapo", 1).body.height


@pytest.mark.parametrize("prompt", ["hidra", "treant", "escorpião gigante"])
def test_a_boss_has_a_special_attack_of_its_own(prompt: str) -> None:
    spec, cast = spec_of(prompt, 64), BUILTIN["cast"]
    fit_character(spec, [*CORE.values(), cast])
    mid = pose_character(spec, sample_pose(cast, 0.6), 0).scene.prims
    rest = pose_character(spec, sample_pose(cast, 0), 0).scene.prims
    assert "flash" in {p.layer for p in mid} and "flash" not in {p.layer for p in rest}
    for i in range(cast.frames):
        assert m.clipped_pixels(render_character(spec, cast, i, Direction.E).rendered.rgba) == 0


def test_the_colour_of_the_text_is_the_colour_of_the_creature() -> None:
    assert design_from_prompt("dragão azul", 1).appearance.materials["skin"] == "#3a68c4"


def test_an_animal_gets_only_the_moves_it_can_make(tmp_path: object) -> None:
    forge = SpriteForge(Settings(home=tmp_path))  # type: ignore[arg-type]
    spec, warnings = forge.create_character("vaca", genre="fazenda", width=64, height=64)
    assert not warnings
    clips = forge.genre_requests("fazenda", spec.id)[0].animations
    assert "walk" in clips and "fish_cast" not in clips


# --- bosses -----------------------------------------------------------------------------------------
@pytest.mark.parametrize(("prompt", "rig"), [
    ("hidra", "hydra"), ("treant", "treant"), ("escorpião gigante", "scorpion"), ("rei slime", "slime")])
def test_a_boss_fits_its_canvas_and_looks_different_from_each_side(prompt: str, rig: str) -> None:
    spec = spec_of(prompt, 64)
    assert spec.appearance.rig == rig
    for clip in CORE.values():
        drawn = [render_character(spec, clip, i, Direction.SE).rendered.rgba for i in range(clip.frames)]
        assert all(m.clipped_pixels(image) == 0 and m.solid(image).mean() > 0.02 for image in drawn)
        assert any(not np.array_equal(drawn[0], image) for image in drawn[1:]), clip.name
    views = {render_character(spec, CORE["idle"], 0, d).rendered.rgba.tobytes() for d in Direction}
    assert len(views) == 8


def test_a_king_among_slimes_wears_a_crown() -> None:
    assert design_from_prompt("rei slime", 1).equipment.headgear == "crown"
    assert design_from_prompt("slime verde", 1).equipment.headgear == "none"
