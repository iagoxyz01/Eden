"""Haircuts, hats, clothes, builds, animal heads and weapons of people in pixel art."""

from __future__ import annotations

from typing import Any, get_args

import numpy as np
import pytest

from spriteforge.animation.poses import BUILTIN
from spriteforge.domain import character_spec as cs
from spriteforge.domain.genres import GENRES
from spriteforge.domain.prompt import Design, design_from_prompt
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.render.character import fit_body_scale, fit_character, posed, render_character
from spriteforge.render.held import HELD
from spriteforge.validation import metrics as m


def spec_of(design: Design) -> cs.CharacterSpec:
    spec = cs.CharacterSpec(id="t", width=64, height=64, appearance=design.appearance,
                            equipment=design.equipment, body=design.body,
                            view=ViewSpec.preset("topdown"))
    spec.body_scale = fit_body_scale(spec, [BUILTIN["idle"], BUILTIN["attack"]])
    return spec


def plain() -> cs.CharacterSpec:
    return spec_of(design_from_prompt("homem de cabelo curto", 1))


PIECES = [
    *[("appearance", "hair", v) for v in get_args(cs.Hair) if v != "short"],
    *[("appearance", "outfit", v) for v in get_args(cs.Outfit) if v != "tunic"],
    *[("appearance", "face", v) for v in get_args(cs.Face) if v != "human"],
    *[("appearance", "wings", v) for v in ("feather", "bat", "butterfly")],
    *[("appearance", "extras", [v]) for v in get_args(cs.Extra)
      if v not in ("enchanted", "skull_staff", "torn_cape")],  # these change a weapon or a cape
    *[("equipment", "headgear", v) for v in get_args(cs.Headgear) if v != "none"],
    *[("equipment", "off_hand", v) for v in get_args(cs.OffHand) if v != "none"],
    *[("equipment", "weapon", v) for v in get_args(cs.Weapon) if v != "none"],
]


@pytest.mark.parametrize(("part", "key", "value"), PIECES, ids=lambda v: str(v))
def test_a_piece_shows_from_most_sides(part: str, key: str, value: Any) -> None:
    bare, spec = plain(), plain()
    setattr(getattr(spec, part), key, value)
    spec.body_scale = bare.body_scale = 0.6
    seen = 0
    for d in Direction:
        ours, theirs = (render_character(s, BUILTIN["idle"], 0, d).rendered.rgba for s in (spec, bare))
        seen += bool((ours != theirs).any(-1).sum() >= 2)
    assert seen >= 5  # a braid hides behind the head, glasses in front of it


@pytest.mark.parametrize(("prompt", "wanted"), [
    ("samurai com katana e kabuto", {"weapon": "katana", "headgear": "kabuto"}),
    ("viking com elmo de chifres", {"headgear": "viking_helmet"}),
    ("samurai de armadura vermelha", {"headgear": "kabuto", "weapon": "katana"}),
    ("pirata com chapéu e gancho", {"headgear": "pirate_hat", "off_hand": "hook"}),
    ("caubói com revólver", {"headgear": "cowboy_hat", "weapon": "pistol"}),
    ("ninja com nunchaku", {"weapon": "nunchaku"}),
    ("domadora com chicote", {"weapon": "whip"}), ("menino com estilingue", {"weapon": "slingshot"}),
    ("cozinheiro com rolo de massa", {"weapon": "rolling_pin"}),
    ("coelho com cenoura", {"off_hand": "carrot", "weapon": "none"}),
    ("cozinheiro com frigideira", {"weapon": "frying_pan", "headgear": "chef_hat"}),
    ("robô com canhão no braço", {"weapon": "arm_cannon"}),
    ("viking com espada gigante", {"weapon": "greatsword", "headgear": "viking_helmet"}),
    ("ninja com foice", {"weapon": "scythe", "extras": ["mask"]}),
    ("pirata com tapa-olho", {"headgear": "bandana", "extras": ["eyepatch"], "weapon": "sword"}),
    ("cowboy com pistola", {"headgear": "cowboy_hat", "weapon": "pistol"}),
    ("menina de vestido azul com maria-chiquinha", {"outfit": "dress", "hair": "twintails"}),
    ("médica de jaleco branco com óculos", {"outfit": "coat", "extras": ["glasses"], "weapon": "none"}),
    ("punk com moicano verde e jaqueta preta", {"hair": "mohawk", "outfit": "coat"}),
    ("mulher com black power", {"hair": "afro"}),
    ("arqueira com trança loira", {"hair": "braid", "headgear": "none", "weapon": "bow"}),
    ("demônio com asas e tridente", {"wings": "bat", "weapon": "trident"}),
    ("anjo", {"wings": "feather", "outfit": "robe"}),
    ("cavaleiro com asas", {"wings": "feather", "outfit": "armor"}),
    ("minotauro com machado", {"face": "bull", "weapon": "axe"}),
    ("lobisomem", {"face": "wolf", "weapon": "none", "tail": True}),
    ("homem lagarto com lança", {"face": "lizard", "weapon": "spear"}),
    ("homem porco com porrete", {"face": "pig", "weapon": "club"}),
    ("ceifador", {"weapon": "scythe", "skeletal": True, "headgear": "hood"}),
    ("samurai sem arma", {"weapon": "none"}),
    ("lutador de rua com taco de beisebol", {"weapon": "bat"}),
    ("man with a baseball bat", {"weapon": "bat"}),
    ("punk com cano de ferro", {"weapon": "pipe"}),
    ("mecânico com chave inglesa", {"weapon": "wrench", "outfit": "overalls"}),
    ("lutadora de rua com pé de cabra", {"weapon": "crowbar"}),
    ("punk com garrafa quebrada", {"weapon": "bottle", "face": "human"}),
    ("raposa ninja", {"face": "wolf", "weapon": "katana", "tail": True, "extras": ["mask"]}),
    ("gato laranja com espada", {"face": "cat", "weapon": "sword"}),
    ("gato antropomórfico com luvas de boxe", {"face": "cat", "weapon": "none"}),
    ("lagarto guerreiro com tridente", {"face": "lizard", "weapon": "trident"}),
    ("coelho ninja", {"face": "rabbit", "weapon": "katana"}),
    ("urso com armadura e machado", {"face": "bear", "outfit": "armor", "weapon": "axe"}),
    ("leão guerreiro", {"face": "lion"}), ("rato mago", {"face": "mouse", "weapon": "staff"}),
    ("mulher musculosa de regata", {"outfit": "tank_top"}), ("homem de regata", {"outfit": "tank_top"}),
    ("mergulhador com arpão", {"weapon": "spear", "extras": ["fins", "air_tank"]}),
    ("onça guerreira", {"face": "jaguar", "weapon": "sword"}), ("pantera ninja", {"face": "cat"}),
    ("jacaré pirata", {"face": "crocodile", "weapon": "sword"}),
    ("tigre samurai", {"face": "tiger", "weapon": "katana"}),
    ("cavaleiro lobo", {"face": "wolf", "weapon": "sword", "outfit": "armor"}),
    ("guerreiro com capa de lobo", {"face": "human", "weapon": "sword"}),
    ("mago sem óculos", {"extras": []}),
    ("robô com espada de laser", {"face": "robot", "weapon": "laser_sword"}),
    ("alienígena com arma laser", {"face": "alien", "weapon": "pistol"}),
    ("astronauta", {"headgear": "space_helmet"}),
    ("policial com lanterna", {"headgear": "police_cap", "off_hand": "lantern"}),
    ("mulher de cabelo azul com duas pistolas", {"weapon": "pistol", "off_hand": "pistol"}),
    ("soldado com máscara de gás", {"extras": ["gas_mask"], "weapon": "rifle"}),
    ("agente secreto de terno preto e gravata vermelha", {"outfit": "coat", "extras": ["tie"]}),
    ("vaqueiro", {"headgear": "cowboy_hat", "weapon": "none"}),
    ("tenista de saia branca", {"outfit": "skirt"}),
    ("bardo com alaúde", {"weapon": "lute"}),
    ("menina com buquê de flores", {"off_hand": "flowers"}),
    ("pirata com papagaio", {"extras": ["parrot"]}),
    ("jogador de futebol com bola", {"off_hand": "ball"}),
    ("papai noel", {"headgear": "beanie", "off_hand": "sack", "beard": True}),
    ("sereia", {"outfit": "fishtail"}),
    ("centauro com arco", {"mount": "centaur", "weapon": "bow"}),
    ("cavaleiro montado em cavalo branco", {"mount": "horse", "outfit": "armor"}),
    ("orc montado em lobo com lança", {"mount": "wolf", "weapon": "spear"}),
    ("piloto com capacete azul", {"headgear": "space_helmet"}),
    ("homem-peixe", {"face": "fish", "weapon": "spear", "hair": "none"}),
    ("homem-rato ladrão", {"face": "mouse", "weapon": "dagger"}),
    ("rato mago com cajado", {"face": "mouse", "weapon": "staff"}),
    ("soldado com besta", {"weapon": "crossbow"}),
    ("caçador de vampiros", {"weapon": "crossbow", "headgear": "cowboy_hat"}),
    ("androide com braço de lâmina", {"face": "robot", "weapon": "arm_blade"}),
    ("gladiador com rede e tridente", {"weapon": "trident", "off_hand": "net", "headgear": "helmet"}),
    ("soldado com escudo balístico", {"off_hand": "riot_shield"}),
    ("cavaleiro com escudo", {"off_hand": "shield"}),
    ("hacker", {"off_hand": "notebook", "headgear": "hood"}),
    ("sacerdotisa com sino", {"off_hand": "bell"}),
    ("cientista maluco", {"off_hand": "potion", "hair": "spiky", "outfit": "coat"}),
    ("astronauta com mochila a jato", {"extras": ["jetpack"], "backpack": False}),
    ("menino com mochila", {"extras": [], "backpack": True}),
    ("apicultora", {"extras": ["veil"], "headgear": "straw_hat"}),
    ("ciborgue", {"extras": ["cyborg"], "headgear": "none"}),
    ("bebê engatinhando", {"extras": ["crawl"]}), ("bebê", {"extras": []}),
    ("cavaleiro com capa rasgada", {"extras": ["torn_cape"], "cape": True}),
    ("anjo com espada de fogo", {"extras": ["enchanted"], "weapon": "sword", "wings": "feather"}),
    ("mago de fogo com cajado", {"extras": [], "weapon": "staff"}),
    ("pescador com capa de chuva amarela", {"outfit": "coat", "cape": False, "weapon": "fishing_rod"}),
])
def test_the_words_choose_the_pieces(prompt: str, wanted: dict[str, Any]) -> None:
    design = design_from_prompt(prompt, 1)
    assert design.appearance.rig == "humanoid" and not design.unmatched
    got = {**design.appearance.model_dump(), **design.equipment.model_dump()}
    assert {k: got[k] for k in wanted} == wanted


@pytest.mark.parametrize(("prompt", "colour"), [
    ("guerreiro com espada de fogo", "#ff8a2e"), ("guerreiro com machado flamejante", "#ff8a2e"),
    ("cavaleiro com lança de gelo", "#8fe0ff"), ("ninja com katana envenenada", "#8fdc3a"),
    ("knight with a flaming sword", "#ff8a2e"), ("arqueira com arco de raio", "#ffe84a")])
def test_the_power_in_a_weapon_colours_it_and_its_trail(prompt: str, colour: str) -> None:
    spec = spec_of(design_from_prompt(prompt, 1))
    assert spec.appearance.materials["enchant"] == spec.appearance.materials["slash"] == colour
    figure = posed(spec, BUILTIN["idle"], 0, Direction.S)
    assert "enchant" in {p.material for p in figure.scene.prims if p.layer == "weapon"}


def test_a_baby_crawls_on_hands_and_knees() -> None:
    baby, crawler = (spec_of(design_from_prompt(text, 1)) for text in ("bebê", "bebê engatinhando"))
    for i in range(BUILTIN["walk"].frames):
        up, low = (posed(spec, BUILTIN["walk"], i, Direction.E) for spec in (baby, crawler))
        assert low.anchors["head"][1] < 0.75 * up.anchors["head"][1]
        assert min(low.anchors["hand_r"][1], low.anchors["hand_l"][1]) < 0.075


def test_a_torn_cape_has_gaps() -> None:
    whole, torn = (spec_of(design_from_prompt(text, 1)) for text in (
        "cavaleiro com capa", "cavaleiro com capa rasgada"))
    torn.body_scale = whole.body_scale
    one, two = (
        render_character(s, BUILTIN["idle"], 0, Direction.N).rendered.rgba for s in (whole, torn))
    assert (one != two).any()


@pytest.mark.parametrize("prompt", [
    "raposa", "cachorro marrom", "lobo cinza", "gato de olhos verdes", "leão", "urso marrom",
    "coelho branco"])
def test_an_animal_without_a_trade_keeps_its_four_legs(prompt: str) -> None:
    assert design_from_prompt(prompt, 1).appearance.rig in (
        "quadruped", "cat", "dog", "lion", "bear", "rabbit")


@pytest.mark.parametrize(("prompt", "wings", "headgear", "extras"), [
    ("fada com varinha", "butterfly", "none", []), ("anjo com espada", "feather", "none", []),
    ("cangaceiro com espingarda", "none", "cangaceiro_hat", ["scarf"]),
    ("menino de roupa rasgada", "none", "none", ["torn"]),
    ("vovó com guarda-chuva", "none", "none", ["glasses", "shawl"]),
    ("vovô com bengala", "none", "none", ["glasses"])])
def test_what_makes_them_known_at_a_glance(
    prompt: str, wings: str, headgear: str, extras: list[str],
) -> None:
    made = design_from_prompt(prompt, 1)
    assert (made.appearance.wings, made.equipment.headgear, made.appearance.extras) == (
        wings, headgear, extras)


def test_women_of_a_trade_or_a_kind_do_not_get_the_hair_of_the_man() -> None:
    for prompt in ("médica com seringa", "mulher zumbi", "vampira", "vovó"):
        assert design_from_prompt(prompt, 1).appearance.hair not in ("short", "spiky", "none")


@pytest.mark.parametrize(("prompt", "hair"), [
    ("homem de gelo", "crystal"), ("mulher de fogo", "flame"), ("homem de água", "long"),
    ("menino de sombras", "flame"), ("fire man", "flame")])
def test_somebody_made_of_an_element_is_so_from_head_to_foot(prompt: str, hair: str) -> None:
    look = design_from_prompt(prompt, 1).appearance
    usual = design_from_prompt("homem", 1).appearance.materials["skin"]
    assert (look.rig, look.hair, look.outfit) == ("humanoid", hair, "bare")
    assert look.materials["skin"] != usual


def test_a_man_with_a_weapon_of_ice_keeps_his_own_skin() -> None:
    ice, plain_one = (design_from_prompt(p, 1).appearance.materials
                      for p in ("homem com espada de gelo", "homem com espada"))
    assert ice["skin"] == plain_one["skin"]


def test_the_necromancer_holds_a_skull_on_the_staff() -> None:
    made = design_from_prompt("necromante", 1)
    assert made.equipment.headgear == "hood" and "skull_staff" in made.appearance.extras
    spec = spec_of(made)
    assert any(p.material == "bone" for p in posed(spec, BUILTIN["idle"], 0, Direction.E).scene.prims)


@pytest.mark.parametrize(("prompt", "rig", "face", "outfit"), [
    ("dragão guerreiro de armadura", "humanoid", "lizard", "armor"), ("dragão", "dragon", "human", None),
    ("dragão com espada", "humanoid", "lizard", "tunic"),
    ("lutador de boxe com luvas vermelhas", "humanoid", "human", "bare"),
    ("lutador", "humanoid", "human", "gi"), ("garota mágica", "humanoid", "human", "dress")])
def test_who_stands_and_what_they_wear(prompt: str, rig: str, face: str, outfit: str | None) -> None:
    look = design_from_prompt(prompt, 1).appearance
    assert (look.rig, look.face) == (rig, face) and outfit in (None, look.outfit)


def test_a_laser_gun_shoots_light() -> None:
    laser, powder = (design_from_prompt(p, 1).appearance.materials
                     for p in ("astronauta com pistola laser", "policial com pistola"))
    assert "flame" in laser and "flame" not in powder


@pytest.mark.parametrize(("prompt", "face"), [
    ("sapo ninja", "frog"), ("sapo mago com cajado", "frog"), ("tartaruga ninja com nunchaku", "turtle"),
    ("tartaruga guerreira com espada", "turtle")])
def test_a_frog_or_a_turtle_with_a_trade_stands_on_two_legs(prompt: str, face: str) -> None:
    look = design_from_prompt(prompt, 1).appearance
    assert (look.rig, look.face, look.tail) == ("humanoid", face, False)


def test_the_hood_takes_the_colour_of_the_cape() -> None:
    made = design_from_prompt("menina de capa vermelha com capuz", 1)
    colours = made.appearance.materials
    assert made.equipment.headgear == "hood" and made.equipment.cape
    assert colours["hat"] == colours["cape"] != colours["cloth"]


def test_a_whip_flies_out_only_in_the_blow() -> None:
    made = design_from_prompt("domadora com chicote", 1)
    spec = cs.CharacterSpec(id="t", width=96, height=96, appearance=made.appearance, body=made.body,
                            equipment=made.equipment, view=ViewSpec.preset("side"), genre="plataforma")
    fit_character(spec, [BUILTIN["idle"], BUILTIN["attack"]])

    def width(clip: str) -> int:
        drawn = (render_character(spec, BUILTIN[clip], i, Direction.E).rendered.rgba[..., 3].any(axis=0)
                 for i in range(BUILTIN[clip].frames))
        return max(int(np.ptp(np.nonzero(columns)[0])) for columns in drawn)

    assert width("attack") > width("idle") + 12


def test_the_words_choose_the_build() -> None:
    def body(prompt: str) -> cs.BodyProportions:
        return design_from_prompt(prompt, 1).body

    usual = body("homem de camisa azul")
    assert body("homem gordo de camisa azul").belly > 0.5 and usual.belly == 0
    assert body("homem magro de camisa azul").bulk < usual.bulk < body("homem musculoso").bulk
    assert body("goblin gigante").height > body("goblin").height
    assert body("homem com espada gigante").height == usual.height


def test_fighters_keep_the_plain_set() -> None:
    design = design_from_prompt("samurai com katana", 1, tall=True, creatures=False)
    assert design.equipment.weapon == "sword" and design.appearance.face == "human"


@pytest.mark.parametrize("prompt", [
    "minotauro com machado", "harpia", "capitão pirata", "cozinheiro gordo"])
def test_a_character_keeps_its_colours_from_every_side(prompt: str) -> None:
    spec = spec_of(design_from_prompt(prompt, 1))
    views = [render_character(spec, BUILTIN["attack"], i, d).rendered.rgba
             for d in Direction for i in (0, 3)]
    assert all(m.clipped_pixels(v) == 0 for v in views)
    colours = [{tuple(c) for c in v[v[..., 3] > 0][:, :3]} for v in views]
    everywhere = set.union(*colours)
    assert len(everywhere) <= 60
    tall = [int(np.ptp(np.nonzero(v[..., 3])[0])) for v in views[::2]]
    assert max(tall) - min(tall) <= 8


def test_colours_go_to_what_they_name() -> None:
    def colours(prompt: str) -> dict[str, str]:
        return design_from_prompt(prompt, 1).appearance.materials

    horse = colours("cavaleiro montado em cavalo branco")
    assert horse["mount"] == "#e4e4ea" and horse["armor"] != "#e4e4ea"
    assert colours("piloto com capacete azul")["armor"] == "#3a68c4"
    assert colours("menina negra")["cloth"] != "#34323f"


@pytest.mark.parametrize("value", [v for v in get_args(cs.Mount) if v != "none"])
def test_a_rider_fits_the_canvas_with_the_animal(value: str) -> None:
    spec = plain()
    spec.equipment.mount = value  # type: ignore[assignment]
    clips = [BUILTIN[c] for c in ("idle", "walk", "attack", "death")]
    fit_character(spec, clips)
    for clip in clips:
        for i in range(clip.frames):
            image = render_character(spec, clip, i, Direction.E).rendered.rgba
            assert m.clipped_pixels(image) == 0 and m.solid(image).mean() > 0.05


def test_each_job_on_the_farm_uses_its_own_tool() -> None:
    spec = spec_of(design_from_prompt("fazendeiro", 1))
    looks = {clip: {p.group for p in posed(spec, BUILTIN[clip], 3, Direction.E).scene.prims
                    if p.layer in ("weapon", "line")}
             for clip in ("till", "water", "fish_wait", "plant")}
    assert {"rose", "can"} <= looks["water"] and "rod" in looks["fish_wait"]
    assert looks["till"] and not looks["plant"]


def test_a_long_weapon_does_not_shrink_the_body() -> None:
    game = GENRES["tiro_topo"]
    made = design_from_prompt("soldado com rifle", 1, tall=game.tall, weapon_hint=game.weapon)
    view = ViewSpec.preset("topdown")
    view.directions, view.quarter = list(game.directions), 12
    spec = cs.CharacterSpec(id="t", width=64, height=64, appearance=made.appearance, view=view,
                            equipment=made.equipment, body=made.body, genre=game.name)
    fit_character(spec)
    assert spec.body_scale > 0.6 and 0.4 <= spec.body.weapon_length < 1


@pytest.mark.parametrize(("prompt", "same"), [
    ("boxeador negro", "boxeador de pele escura"), ("black boxer", "boxer with dark skin"),
    ("mulher morena", "mulher de pele morena"), ("baiana de pele clara", "mulher de pele clara"),
])
def test_a_person_of_a_colour_has_that_skin(prompt: str, same: str) -> None:
    asked, meant = (design_from_prompt(text, 1).appearance.materials for text in (prompt, same))
    assert asked["skin"] == meant["skin"]


def test_a_black_knight_wears_black() -> None:
    assert design_from_prompt("cavaleiro negro", 1).appearance.materials["skin"] == (
        design_from_prompt("cavaleiro", 1).appearance.materials["skin"])


@pytest.mark.parametrize(("text", "slot", "value"), [
    ("tenista com raquete", "weapon", "racket"), ("soldado com lança-chamas", "weapon", "flamethrower"),
    ("jogador de basquete com a bola", "off_hand", "basketball"),
    ("soldado com bazuca", "weapon", "bazooka"), ("sobrevivente com motosserra", "weapon", "chainsaw"),
    ("guarda real com alabarda", "weapon", "halberd"), ("monge com bastão", "weapon", "staff"),
    ("jogador com bastão de beisebol", "weapon", "bat"), ("leiteira com balde", "off_hand", "bucket"),
    ("terrorista com granada", "off_hand", "grenade"), ("necromante com caveira", "off_hand", "skull"),
    ("vendedor de poções", "off_hand", "potion"), ("anão com caneca", "off_hand", "mug"),
    ("cavaleiro da morte", "off_hand", "none"), ("skatista", "mount", "skateboard"),
    ("bombeiro com mangueira", "weapon", "hose"), ("clérigo com maça", "weapon", "mace"),
    ("jogador de hóquei", "weapon", "hockey_stick"), ("bobo da corte", "headgear", "jester_hat"),
    ("jogador de futebol americano", "off_hand", "football"),
    ("ciclista", "mount", "bicycle"), ("menina de bicicleta", "mount", "bicycle"),
    ("motoqueiro barbudo", "mount", "motorcycle"), ("velhinha em cadeira de rodas", "mount",
                                                    "wheelchair"),
    ("médica com maleta", "off_hand", "case"), ("mulher com guarda-chuva", "off_hand", "umbrella"),
    ("menina com balão", "off_hand", "balloon"), ("menino com pipa", "off_hand", "kite"),
    ("soldado com bandeira", "off_hand", "flag"), ("garçom", "off_hand", "tray"),
    ("detetive com lupa", "off_hand", "magnifier"), ("fotógrafa", "off_hand", "camera"),
    ("pintor", "off_hand", "paintbrush"), ("padeiro", "off_hand", "bread"),
    ("médica com seringa", "off_hand", "syringe"), ("cantora", "off_hand", "microphone"),
    ("menina com celular", "off_hand", "phone"), ("menina com sorvete", "off_hand", "ice_cream"),
    ("baterista", "off_hand", "drum"), ("menino com presente", "off_hand", "gift"),
    ("fazendeira com galinha", "off_hand", "hen"), ("gaúcho", "off_hand", "gourd"),
    ("jogador de vôlei", "off_hand", "volleyball"), ("pescador com peixe", "off_hand", "fish"),
    ("anjo com harpa", "off_hand", "harp"), ("anjo com harpa", "weapon", "none"),
    ("mulher com guarda-chuva", "weapon", "none"), ("cientista com frasco", "off_hand", "potion"),
    ("carteiro com bolsa", "off_hand", "case"), ("policial com cassetete", "weapon", "club"),
    ("golfista com taco", "weapon", "golf_club"), ("cangaceiro", "weapon", "rifle"),
    ("bruxa montada em vassoura", "mount", "broom"), ("bruxo voando numa vassoura", "mount", "broom"),
    ("maestro", "off_hand", "wand"), ("mágico com varinha", "off_hand", "wand"),
    ("mago com varinha", "weapon", "staff"), ("mágico", "headgear", "top_hat"),
    ("homem de cartola", "headgear", "top_hat"), ("violinista", "off_hand", "violin"),
    ("sanfoneiro", "off_hand", "accordion"), ("velho com bengala", "off_hand", "cane"),
    ("criança com pirulito", "off_hand", "lollipop"), ("entregador de pizza", "off_hand", "pizza"),
    ("cabeleireira", "off_hand", "scissors"), ("homem com cachorro na coleira", "off_hand", "dog"),
    ("guerreiro com cachorro", "off_hand", "none"), ("repórter com microfone", "off_hand", "microphone"),
    ("gato de botas", "headgear", "cowboy_hat"), ("gari", "weapon", "broom"),
    ("cavaleiro montado com lança", "mount", "horse"), ("faxineira com vassoura", "weapon", "broom"),
])
def test_what_the_text_puts_in_the_hands(text: str, slot: str, value: str) -> None:
    assert getattr(design_from_prompt(text).equipment, slot) == value


@pytest.mark.parametrize(("text", "slot", "value"), [
    ("gueixa", "extras", ["obi"]), ("menina de kimono azul", "outfit", "robe"),
    ("karateca de kimono branco", "outfit", "gi"), ("bailarina", "extras", ["tutu"]),
    ("homem de bermuda e chinelo", "extras", ["shorts", "sandals"]),
    ("guerreiro com short sword", "extras", []), ("homem com muletas", "extras", ["crutches"]),
    ("senhora de xale verde", "extras", ["shawl"]),
    ("medusa", "hair", "snakes"), ("ciclope com porrete", "face", "cyclops"),
    ("cavaleiro sem cabeça", "extras", ["headless"]),
    ("mímico de rua", "rig", "humanoid"), ("baú mímico", "rig", "mimic"), ("peixe", "rig", "fish"),
    ("pescador com peixe", "rig", "humanoid"), ("juiz com toga", "outfit", "robe"),
    ("saci", "extras", ["one_leg", "pipe"]), ("curupira", "extras", ["back_feet"]),
    ("lich", "skeletal", True), ("lich", "outfit", "robe"), ("armadura viva", "outfit", "armor"),
    ("oni", "pointy_ears", True), ("kappa", "extras", ["shell"]), ("gnomo", "beard", True),
    ("kitsune", "extras", ["obi", "fox_tails"]), ("diabrete", "wings", "bat"),
    ("wendigo", "face", "wolf"), ("troll de pedra", "pointy_ears", True),
    ("olho flutuante", "rig", "eye"), ("pombo", "rig", "eagle"),
    ("menino com pombo", "rig", "humanoid"), ("rei com chapéu de lagosta", "rig", "humanoid"),
    ("cuca", "face", "lizard"), ("iara", "outfit", "fishtail"), ("índia com arco", "outfit", "dress"),
    ("boxeadora", "extras", ["top"]), ("boxeador", "extras", []),
    ("bárbara com machado", "beard", False),
    ("bárbaro com machado", "beard", True), ("boneca assombrada", "hair", "twintails"),
    ("DJ", "extras", ["headphones"]), ("pirata com perna de pau", "extras", ["peg_leg"]),
    ("zumbi sem braço", "extras", ["torn", "one_arm"]), ("nadadora", "outfit", "swimsuit"),
    ("mulher de biquíni", "outfit", "swimsuit"), ("nadador", "outfit", "bare"),
    ("harpia", "wings", "feather"), ("cavaleiro da morte", "outfit", "armor"),
    ("pirata com papagaio no ombro", "rig", "humanoid"), ("elemental de gelo", "rig", "elemental"),
    ("urso pardo", "rig", "bear"), ("tigre", "rig", "tiger"), ("onça pintada", "rig", "jaguar"),
])
def test_the_look_that_the_words_ask_for(text: str, slot: str, value: object) -> None:
    assert getattr(design_from_prompt(text).appearance, slot) == value


def test_a_lantern_does_not_bring_the_axe_of_the_game() -> None:
    made = design_from_prompt("menino com lanterna", weapon_hint="axe").equipment
    assert (made.weapon, made.off_hand) == ("none", "lantern")
    both = design_from_prompt("caçador com lanterna e machado", weapon_hint="axe").equipment
    assert (both.weapon, both.off_hand) == ("axe", "lantern")


def test_paws_are_no_ducks_and_a_gargoyle_has_wings() -> None:
    assert design_from_prompt("urso com patas brancas").appearance.rig == "bear"
    assert design_from_prompt("gárgula de pedra").appearance.wings == "bat"


@pytest.mark.parametrize("thing", sorted(HELD))
def test_a_thing_in_the_hand_is_drawn_and_fits_the_canvas(thing: str) -> None:
    drawn = []
    for held in ("none", thing):
        spec = plain()
        spec.equipment = spec.equipment.model_copy(update={"off_hand": held, "weapon": "none"})
        fit_character(spec)
        drawn.append([render_character(spec, BUILTIN["walk"], 2, way).rendered.rgba
                      for way in (Direction.S, Direction.E, Direction.W)])
    for bare, full in zip(*drawn, strict=True):
        assert (bare != full).any(-1).sum() > 6
        alpha = full[..., 3] > 0
        assert not (alpha[0].any() or alpha[:, 0].any() or alpha[:, -1].any())


def test_the_saci_has_one_leg_and_the_hose_sprays_water() -> None:
    saci = spec_of(design_from_prompt("saci", 1))
    layers = {q.layer for q in posed(saci, BUILTIN["walk"], 2, Direction.E).scene.prims}
    assert "leg_r" in layers and "leg_l" not in layers
    hose = spec_of(design_from_prompt("bombeiro com mangueira", 1))
    drawn = {q.material for i in range(BUILTIN["shoot"].frames)
             for q in posed(hose, BUILTIN["shoot"], i, Direction.E).scene.prims}
    assert "water" in drawn
