"""Rule-based reading of Portuguese and English prompts.

The structured result makes the text usable without any neural model, and it also gives
neural backends a body, an outfit and a palette to follow instead of a loose sentence.
"""

from __future__ import annotations

import difflib
import random
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spriteforge.domain import looks
from spriteforge.domain.base import strip_accents
from spriteforge.domain.bestiary import BESTIARY
from spriteforge.domain.character_spec import Appearance, BodyProportions, Equipment
from spriteforge.pixel.color import parse_hex, ramp, rgb_to_oklab

# colour word -> hex. Portuguese adjectives follow the noun, English ones precede it.
COLORS_PT = {
    "vermelh": "#c23b3b", "azul": "#3a68c4", "azuis": "#3a68c4", "verde": "#3f9a4a",
    "amarel": "#e3bd3a", "roxo": "#7d48b5", "roxa": "#7d48b5", "lilas": "#a583d6",
    "rosa": "#e07aa8", "laranja": "#e0802f", "pret": "#34323f", "negr": "#34323f",
    "branc": "#e4e4ea", "cinza": "#868a96", "marrom": "#80532f", "marrons": "#80532f",
    "castanh": "#6d4527", "dourad": "#e0ac35", "pratead": "#b3bcca", "prata": "#b3bcca",
    "ciano": "#3fb9c6", "turquesa": "#35b0a4", "bege": "#cfb48a", "loir": "#e8c65a", "ruiv": "#c2562a",
}
COLORS_EN = {
    "red": "#c23b3b", "blue": "#3a68c4", "green": "#3f9a4a", "yellow": "#e3bd3a",
    "purple": "#7d48b5", "pink": "#e07aa8", "orange": "#e0802f", "black": "#34323f",
    "white": "#e4e4ea", "gray": "#868a96", "grey": "#868a96", "brown": "#80532f",
    "golden": "#e0ac35", "silver": "#b3bcca", "cyan": "#3fb9c6", "teal": "#35b0a4",
    "beige": "#cfb48a", "blond": "#e8c65a", "ginger": "#c2562a",
}

# noun stem -> material slot that a neighbouring colour applies to
SLOTS = {
    "cabelo": "hair", "hair": "hair", "barba": "hair", "beard": "hair",
    "moican": "hair", "topete": "hair", "tranca": "hair", "franja": "hair", "dread": "hair",
    "coque": "hair", "chiquinha": "hair", "mohawk": "hair", "braid": "hair",
    "capa": "cape", "cape": "cape", "cloak": "cape", "manto": "cape",
    "tunica": "cloth", "tunic": "cloth", "roupa": "cloth", "clothes": "cloth",
    "sueter": "cloth", "sweater": "cloth", "pulover": "cloth",
    "camisa": "cloth", "shirt": "cloth", "blusa": "cloth", "blouse": "cloth", "regata": "cloth",
    "colete": "cloth", "jaqueta": "cloth", "casaco": "cloth", "saia": "skirt", "skirt": "skirt",
    "vestido": "cloth", "dress": "cloth", "terno": "cloth", "palet": "cloth", "blazer": "cloth",
    "smoking": "cloth", "farda": "cloth", "jaleco": "cloth", "sobretudo": "cloth", "moleto": "cloth",
    "agasalho": "cloth", "jacket": "cloth", "vest": "cloth", "hoodie": "cloth", "coat": "cloth",
    "gravata": "tie", "necktie": "tie", "colar": "necklace", "necklace": "necklace",
    "macac": "cloth", "traje": "cloth", "batina": "cloth", "vestes": "cloth",
    "cinto": "cape", "belt": "cape", "mawashi": "cape",
    "robe": "cloth", "outfit": "cloth", "armadura": "armor", "armor": "armor",
    "armour": "armor", "calca": "pants", "pants": "pants", "trousers": "pants",
    "short": "pants", "tanga": "cloth", "bermuda": "pants", "calcao": "pants", "calcoes": "pants",
    "bota": "boots", "boots": "boots", "sapat": "boots", "coturno": "boots",
    "pele": "skin", "skin": "skin",
    "olho": "eye", "eye": "eye", "chapeu": "hat", "hat": "hat", "capuz": "hat", "hood": "hat",
    "turbante": "hat", "turban": "hat",
    "cartola": "hat", "xale": "scarf", "shawl": "scarf",
    "elmo": "hat", "capacete": "hat", "helmet": "hat", "bone": "hat",
    "prancha": "board", "surfboard": "board", "bola": "ball", "ball": "ball",
    "gorro": "hat", "touca": "hat", "beanie": "hat", "quepe": "hat",
    "mascar": "mask", "mask": "mask", "luva": "gloves", "glove": "gloves",
    "faixa": "cape", "headband": "cape", "bandana": "cape",
    "kimono": "cloth", "quimono": "cloth", "uniforme": "cloth", "uniform": "cloth",
    "escudo": "shield", "shield": "shield",
    "mochila": "leather", "backpack": "leather",
    "pipa": "toy", "kite": "toy", "balao": "toy", "baloe": "toy", "balloon": "toy", "bandeira": "toy",
    "flag": "toy", "tambor": "toy", "drum": "toy", "presente": "toy", "gift": "toy", "celular": "toy",
    "fones": "toy",
}

# Things with a colour of their own, which must not pass on to the clothes.
THINGS = {
    "cachec": "scarf", "scarf": "scarf", "echarpe": "scarf",
    "visor": "visor", "gravata": "tie", "sunga": "pants",
    "avental": "apron", "apron": "apron", "aventais": "apron",
    "asa": "wings", "wing": "wings", "chifre": "horns", "horn": "horns",
    "cauda": "tail", "rabo": "tail", "tail": "tail", "garra": "claws", "claw": "claws",
    "tatuage": "tattoo", "tattoo": "tattoo", "cicatriz": "scar", "scar": "scar",
    "brinco": "earrings", "argola": "earrings", "earring": "earrings",
    "pulseira": "bracelets", "bracelet": "bracelets", "bracelete": "bracelets",
    "coroa": "crown", "crown": "crown", "oculos": "glasses", "glasses": "glasses",
    "meia": "socks", "sock": "socks", "tapa": "patch", "patch": "patch",
    "aura": "power", "chama": "power", "fogo": "power", "raio": "power", "energia": "power",
    "luz": "power", "luze": "power", "brilho": "power", "magia": "power", "poder": "power",
    "flame": "power", "fire": "power", "lightning": "power", "energy": "power", "glow": "power",
    "light": "power", "lights": "power", "magic": "power", "power": "power",
    "cristal": "gem", "crystal": "gem", "joia": "gem", "gem": "gem", "pedra": "gem",
    "espada": "weapon", "sword": "weapon", "katana": "weapon", "adaga": "weapon", "dagger": "weapon",
    "machado": "weapon", "axe": "weapon", "lanca": "weapon", "spear": "weapon", "arco": "weapon",
    "bow": "weapon", "cajado": "weapon", "staff": "weapon", "martelo": "weapon", "hammer": "weapon",
    "frasco": "potion", "pocao": "potion", "potion": "potion", "leque": "weapon",
    "livro": "book", "grimorio": "book", "book": "book", "chicote": "weapon", "guitarra": "weapon",
    "alaude": "weapon", "maca": "weapon", "besta": "weapon",
    "bengala": "weapon", "cutelo": "weapon", "cassetete": "weapon", "corrente": "weapon",
    "taco": "weapon", "cano": "weapon", "garrafa": "weapon", "bottle": "weapon",
    "motosserra": "weapon", "skate": "weapon", "sombrinha": "weapon", "umbrella": "weapon",
    "foice": "weapon", "scythe": "weapon", "lamina": "weapon", "blade": "weapon",
    "pistola": "weapon", "pistol": "weapon", "arma": "weapon", "weapon": "weapon",
}
_STEMS = "|".join(sorted(THINGS, key=len, reverse=True))
_THING = re.compile(rf"(?:{_STEMS})(?:s|es|m|ns|is|ens|ol|ois)?")

DEFAULT_MATERIALS = {
    "outline": "#1b1526", "skin": "#e2a67e", "hair": "#6b4226", "cloth": "#3f74bd",
    "cape": "#b23a3a", "pants": "#4b4660", "boots": "#5e3f2c", "leather": "#8a5a34",
    "metal": "#a9b4c4", "armor": "#97a3b6", "gold": "#dba93a", "wood": "#7f5230",
    "hat": "#5a4a9c", "shield": "#3a68c4", "eye": "#241c33", "eye_white": "#f4f1ea",
    "glow": "#7fe3ff", "bone": "#e2ddc8", "gunmetal": "#4d5566",
}

Preset = dict[str, Any]
ARCHETYPES: list[tuple[str, Preset]] = [
    (r"cavaleir|knight|paladin", {
        "outfit": "armor", "headgear": "helmet", "weapon": "sword", "off_hand": "shield",
        "bulk": 1.1}),
    (r"lutadora? de rua|street fighter|brawler", {"outfit": "shirt", "headgear": "none"}),
    (r"\blutadora?\b(?! de boxe)|"
     r"karate|\bjudo|artes marciais|martial art|kung.?fu|taekwondo|\bfighter", {
        "outfit": "gi", "headgear": "headband", "cloth": "#e4e4ea", "pants": "#d4d4de",
        "bulk": 1.1}),
    (r"samurai|\bronin", {
        "outfit": "gi", "weapon": "sword", "hair": "ponytail", "cloth": "#8c2f3a",
        "pants": "#34323f"}),
    (r"boxeador|boxer|pugilista|\blutadora? de boxe|luta livre|wrestler", {
        "outfit": "bare", "pants": "#c23b3b", "bulk": 1.25, "hair": "none",
        "gloves": "#c23b3b"}),
    (r"capoeir", {"outfit": "bare", "pants": "#e4e4ea"}),
    (r"soldado (?:moderno|futurista)|modern soldier|militar|marine|mercenari|policial|police", {
        "outfit": "shirt", "headgear": "helmet", "weapon": "rifle", "cloth": "#5d6b45",
        "pants": "#4d5640", "armor": "#56633f"}),
    (r"astronaut|space marine|cosmonaut", {
        "outfit": "armor", "headgear": "helmet", "weapon": "rifle", "armor": "#d5dae3"}),
    (r"\brobo\b|\brobot|ciborgue|cyborg|androide|android", {
        "outfit": "armor", "headgear": "helmet", "bulk": 1.15, "hair": "none"}),
    (r"cowboy|cauboi|pistoleir|gunslinger|xerife|sheriff", {
        "outfit": "shirt", "headgear": "straw_hat", "weapon": "pistol", "hat": "#7a5230",
        "cloth": "#a8623c"}),
    (r"pirata|pirate", {
        "headgear": "headband", "weapon": "sword", "cloth": "#8c2f3a"}),
    (r"jogador|jogadora|atleta|athlete|soccer player|basketball player|goleir", {
        "outfit": "shirt", "pants": "#e4e4ea"}),
    (r"sobrevivente|survivor", {"outfit": "shirt", "cloth": "#6d7450"}),
    (r"guerreir|warrior|soldad|soldier|guard|heroi|hero\b|heroin", {
        "outfit": "tunic", "weapon": "sword"}),
    (r"barbar|viking", {
        "outfit": "bare", "weapon": "axe", "beard": True, "hair": "long", "bulk": 1.25}),
    (r"\bmag[oa]\b|\bmage|wizard|feiticeir|sorcer|brux|witch|necromant|necromancer", {
        "outfit": "robe", "headgear": "wizard_hat", "weapon": "staff", "cloth": "#5a4a9c"}),
    (r"arqueir|archer|ranger|cacador|hunter", {
        "outfit": "tunic", "headgear": "hood", "weapon": "bow", "cloth": "#4c7d3f",
        "hat": "#3c6634", "hair": "long"}),
    (r"ladr[ao]|ladin[oa]|thief|rogue|assassin|ninja", {
        "outfit": "tunic", "headgear": "hood", "weapon": "dagger", "cloth": "#3c3a4c",
        "hat": "#2f2d3d", "bulk": 0.92}),
    (r"ferreir|blacksmith", {"weapon": "hammer", "beard": True, "cloth": "#8a5a34"}),
    (r"miner|minerador|anao|dwarf", {
        "weapon": "pickaxe", "beard": True, "height": 0.82, "bulk": 1.25,
        "hair": "short", "headgear": "helmet"}),
    (r"fazendeir|farmer|agricultor|campones|peasant", {
        "headgear": "straw_hat", "hat": "#d9b45c", "cloth": "#b8743a", "pants": "#3f5e94"}),
    (r"\brei\b|\bking|rainha|queen|princesa|princess|principe|prince\b", {
        "outfit": "robe", "headgear": "crown", "cape": True, "cloth": "#8c2f4a"}),
    (r"mercador|merchant|comerciant|viajante|traveler", {
        "backpack": True, "headgear": "straw_hat", "hat": "#a9824c", "cloth": "#5d7d52"}),
    (r"alde[ao]|villager|\bnpc\b|cidad[ao]", {"outfit": "tunic", "cloth": "#8b9a4a"}),
    (r"esqueleto|skeleton|\blich\b", {
        "skeletal": True, "outfit": "bare", "hair": "none", "weapon": "sword",
        "skin": "#e2ddc8", "eye": "#d8412f", "bulk": 0.8}),
    (r"zumbi|zombie|morto.vivo|undead", {
        "skin": "#7f9c6b", "cloth": "#5d5868", "hair": "short", "eye": "#d9d24a"}),
    (r"goblin|duende", {
        "skin": "#6ea543", "pointy_ears": True, "hair": "none", "height": 0.76,
        "weapon": "dagger", "cloth": "#7a5533", "eye": "#c33025"}),
    (r"\borc|\bogro|\bogre|troll", {
        "skin": "#5d8a45", "pointy_ears": True, "hair": "none", "bulk": 1.45, "height": 1.08,
        "weapon": "axe", "outfit": "bare", "eye": "#c33025"}),
    (r"demoni|demon|diabo|devil|\bimp\b", {
        "skin": "#b8382f", "headgear": "horns", "tail": True, "hair": "none",
        "outfit": "bare", "eye": "#f5d14b"}),
    (r"\belf|\belfa|\belfo", {
        "pointy_ears": True, "hair": "long", "hair_color": "#e8d27a", "cloth": "#3f8a5e"}),
    (r"slime|gosma|geleca|gelatina", {"rig": "slime", "skin": "#58bb57"}),
    (r"fantasma|ghost|espirito|spirit|espectro", {"rig": "ghost", "skin": "#dbe6f4"}),
    (r"morcego|(?<!baseball )\bbat\b", {"rig": "bat", "skin": "#5b4574", "eye": "#e8c23a"}),
    (r"raposa|\bfox", {"skin": "#d9743a"}),
    (r"(?<!cauda de )(?<!rabo de )(?<!capa de )(?<!pele de )(?:"
     r"\blobo|wolf|cachorro|\bcao\b|\bdog|\bgato|\bcat\b|raposa|\bfox|"
     r"quadruped|javali)", {
        "rig": "quadruped", "skin": "#7d8291"}),
]

# Animals and monsters with a body of their own: words, rig, size, and the colours that they need.
CREATURES: list[tuple[str, str, float, dict[str, str]]] = [
    *BESTIARY,
    (r"peg(?:aso|asus)s?|(?:cavalos?|unicornios?) (?:alados?|com asas|voador(?:es)?)|winged horses?",
     "pegasus", 1.1, {
        "skin": "#eef0f6", "hair": "#a9c4ec", "belly": "#d8e4f4", "wing": "#f4f6fb",
        "boots": "#8a90b0"}),
    (r"manti[ck]o(?:ras?|res?)", "manticore", 1.1, {
        "skin": "#cf7a45", "hair": "#6a2632", "belly": "#f0cda0", "wing": "#a2404a", "gape": "#7a2438",
        "eye": "#2a1a24"}),
    (r"basiliscos?|basilisks?|cocatri(?:z|ces?)", "basilisk", 1.1, {
        "skin": "#4f8f5a", "hair": "#2f6350", "belly": "#d8d08a", "gold": "#e8b53a", "gape": "#c8483c",
        "eye": "#ffd23a"}),
    (r"banshees?|(?:mulher(?:es)?|dama|noiva)s?.fantasmas?|dama de branco|loira do banheiro", "banshee",
     1.0, {
        "skin": "#b9d8dc", "hair": "#e6f0f4", "belly": "#7fa9bc", "gape": "#1f2a40", "eye": "#1f2a40"}),
    (r"(?:espectros?|fantasmas?|almas? penadas?)(?: \w+)? (?:com|de) (?:correntes?|capuz)|wraiths?|"
     r"aparic(?:ao|oes)|assombrac(?:ao|oes)", "wraith", 1.05, {
        "skin": "#4a4668", "hair": "#322f4c", "glow": "#8ff0e0", "metal": "#a9b0c2"}),
    (r"cact(?:os?|us)(?: (?:monstros?|gigantes?|vivos?|inimigos?|bravos?))?|cactuar", "cactus", 1.0, {
        "skin": "#4f9f52", "hair": "#35764a", "bone": "#f0ecc8", "blush": "#ec6a94", "gold": "#f2c53a"}),
    (r"(?:livros?|grimorios?)(?: \w+)? (?:voador(?:es)?|monstros?|vivos?|possuidos?|amaldicoados?|"
     r"mordedor(?:es)?)|(?:flying|living|cursed) (?:spell ?)?books?", "grimoire", 0.95, {
        "skin": "#7a2f58", "hair": "#4a2040", "belly": "#f0e4c4", "gold": "#dba93a", "glow": "#e8542e",
        "blush": "#d8486a"}),
    (r"espadas?(?: \w+)? (?:possuidas?|vivas?|voador(?:as?|es)|fantasmas?|flutuantes?|animadas?)|"
     r"(?:living|possessed|flying|animated) (?:swords?|blades?)", "living_blade", 1.0, {
        "skin": "#6a3a78", "hair": "#40264e", "metal": "#b8c2d4", "gold": "#c8963a", "glow": "#e0483a",
        "wing": "#53406e", "eye": "#c8262e"}),
    (r"cubos? (?:gelatinosos?|de (?:gelatina|geleia|gosma))|gelatinous cubes?|(?:slimes?|gosmas?) "
     r"(?:cubos?|cubic[oa]s?|quadrad[oa]s?)", "gel_cube", 1.0, {
        "skin": "#58b8a0", "hair": "#378a80", "belly": "#a8ecd0"}),
    (r"olhos? (?:flutuantes?|monstros?|gigantes?|demoniacos?)|floating eyes?", "eye", 1.0, {
        "skin": "#a8465a", "hair": "#7a2f4a", "wing": "#8c3a54", "glow": "#5fb84a"}),
    (r"(?:lhamas?|alpacas?|vicunhas?)|llamas?", "llama", 1.05, {
        "skin": "#c89a68", "hair": "#f0e4cc", "belly": "#e6cfa8", "cloth": "#c8404e", "gold": "#f0c04a",
        "boots": "#5a4238"}),
    (r"alces?|moose|elks?", "moose", 1.15, {
        "skin": "#6f4c38", "hair": "#4a3228", "belly": "#a88468", "bone": "#dcc49a"}),
    (r"hienas?|hyenas?", "hyena", 0.98, {
        "skin": "#b89868", "hair": "#5a4434", "belly": "#dcc79c"}),
    (r"hamsters?|porquinhos? da india|guinea pigs?|gerbos?", "hamster", 0.72, {
        "skin": "#e8b878", "hair": "#c98644", "belly": "#fbf2e2"}),
    (r"morsas?|walrus(?:es)?", "walrus", 1.1, {
        "skin": "#9a6e5a", "hair": "#6e4a40", "belly": "#d6b096"}),
    (r"enguias?|moreias?|poraques?|(?:electric )?eels?", "eel", 1.05, {
        "skin": "#3f6f8f", "hair": "#2f4f78", "belly": "#d8dc9a", "gold": "#f0d04a", "glow": "#fff27a",
        "eye": "#f4e8a0"}),
    (r"lagost(?:as?|ins?|im)|camar(?:ao|oes)|lobsters?|crayfish|shrimps?", "lobster", 1.0, {
        "skin": "#d8452e", "hair": "#a32c2c", "belly": "#f0a070"}),
    (r"louva.?a.?deus(?:es)?|(?:praying )?mantis(?:es)?", "mantis", 1.0, {
        "skin": "#7fbf45", "hair": "#4c8a35", "belly": "#b9d86a", "wing": "#5fa840", "gold": "#e8d84a"}),
    (r"sanguessugas?|leech(?:es)?", "leech", 0.95, {
        "skin": "#6a3a52", "hair": "#4a2640", "belly": "#a8606a", "gold": "#c8923a", "gape": "#8a1f34",
        "glow": "#ffd84a"}),
    (r"(?:centopeias?|lacraias?)|centipedes?|millipedes?", "centipede", 1.05, {
        "skin": "#8a3a30", "hair": "#5e2830", "belly": "#c87a4a", "gold": "#e8a03a", "gape": "#3a1a28",
        "eye": "#ffe04a"}),
    (r"pomb[oa]s?|rolinhas?|pigeons?|doves?", "eagle", 0.8, {
        "skin": "#8f98ae", "hair": "#5f7f94", "belly": "#a9b2c4", "wing": "#747e98", "gold": "#d88a7a",
        "eye": "#e8743a"}),
    (r"mulas?.sem.cabeca|headless mules?", "fire_mule", 1.1, {
        "skin": "#6e4a3a", "hair": "#3a2a2e", "belly": "#8a5f4a", "boots": "#2f2630"}),
    (r"boi.?tatas?|cobras? de fogo|serpentes? de fogo|fire (?:snakes?|serpents?)", "fire_snake", 1.15, {
        "skin": "#d9502a", "hair": "#8c2a2a", "belly": "#ffd86a", "eye": "#fff2b0"}),
    (r"yetis?|(?:abominavel )?homem das? neves?|homem de neve yeti", "gorilla", 1.2, {
        "skin": "#e9eef6", "hair": "#cdd8ea", "belly": "#8fb0d0"}),
    (r"pe.grande|bigfoot|sasquatch|mapinguari", "gorilla", 1.2, {
        "skin": "#7a5236", "hair": "#5a3a2a", "belly": "#b98a64"}),
    (r"homem de pedra|gigante de pedra|stone (?:man|giant)", "golem", 1.1, {
        "skin": "#848a99", "hair": "#5f9b50", "glow": "#66e0f0"}),
    (r"robos? aranhas?|aranhas? (?:robos?|roboticas?|mecanicas?|ciborgues?)|"
     r"(?:robot|mechanical) spiders?|spider ?(?:ro)?bots?", "spiderbot", 1.05, {
        "armor": "#7d8aa3", "cape": "#c8463a", "eye": "#ff4a3a", "flame": "#ff7a3a"}),
    (r"tanques?(?: de guerra)?(?! de (?:agua|combustivel|gasolina|oleo))|blindados?|tanks?", "tank",
     1.1, {
        "armor": "#6b8050", "cape": "#e9e4d8", "gunmetal": "#464b56"}),
    (r"helicopteros?|helicopters?|choppers?", "helicopter", 1.1, {
        "armor": "#5c7a56", "cape": "#e0b23a", "visor": "#6ec3e8"}),
    (r"catapultas?|catapults?|trebuchets?", "catapult", 1.1, {
        "armor": "#a87042", "wood": "#7a4a2e", "metal": "#8d8f9e"}),
    (r"balistas?|ballistas?", "ballista", 1.1, {
        "armor": "#a87042", "wood": "#7a4a2e", "metal": "#a9b4c4", "cape": "#c8463a"}),
    (r"joaninhas?|lady ?(?:bug|bird)s?", "ladybug", 0.8, {
        "skin": "#d8382e", "hair": "#2a2636", "eye": "#f4f1ea"}),
    (r"besouros?|escaravelhos?|beetles?|scarabs?", "beetle", 1.0, {
        "skin": "#3f6f9a", "hair": "#2f2b42", "belly": "#a9dcec", "eye": "#ffc83a"}),
    (r"cavalos?.marinhos?|sea.?horses?", "seahorse", 0.95, {
        "skin": "#f0a03c", "hair": "#d9742c", "belly": "#fbe2a4", "gold": "#e8584a", "glow": "#d6f0fa"}),
    (r"le(?:ao|oes).marinhos?|focas?|seals?|sea lions?", "seal", 0.9, {
        "skin": "#8c97ab", "hair": "#68738c", "belly": "#dfe3ea"}),
    (r"orcas?|killer whales?", "dolphin", 1.15, {
        "skin": "#2e3448", "hair": "#262b3c", "belly": "#f2f3f6"}),
    (r"baleias?|cachalotes?|whales?", "whale", 1.15, {
        "skin": "#4a78b4", "hair": "#365c96", "belly": "#dfe9f2", "glow": "#d6f0fa"}),
    (r"boto.cor.de.rosa|botos?.rosas?", "dolphin", 1.0, {
        "skin": "#e89ab0", "hair": "#cc7494", "belly": "#fbe4ea"}),
    (r"golfinhos?|botos?|dolphins?", "dolphin", 1.0, {
        "skin": "#6d9cc4", "hair": "#4f7ba8", "belly": "#e9f1f6"}),
    (r"aguas?.vivas?|medusas? do mar|jelly.?fish(?:es)?", "jellyfish", 1.0, {
        "skin": "#c67ad0", "hair": "#9452b4", "belly": "#f4c8ea"}),
    (r"estrelas?.do.mar|star.?fish(?:es)?", "starfish", 0.9, {
        "skin": "#ee7a4a", "hair": "#c4503a", "belly": "#fbc98a"}),
    (r"tatus?(?:.bola)?|armadill(?:o|os|oes)", "armadillo", 0.95, {
        "skin": "#b89a7c", "hair": "#86684e", "belly": "#e8c8ac"}),
    (r"guaxinins?|guaxinim|raccoons?", "raccoon", 0.95, {
        "skin": "#9298a4", "hair": "#3e404e", "belly": "#eceae6"}),
    (r"gambas?|cangambas?|jaritatacas?|skunks?", "skunk", 0.92, {
        "skin": "#3a3848", "hair": "#2a2836", "belly": "#f2f0ea", "eye": "#201c2a"}),
    (r"lontras?|ariranhas?|otters?", "otter", 0.95, {
        "skin": "#855a3e", "hair": "#5e3e30", "belly": "#e2c49e"}),
    (r"coalas?|koalas?", "koala", 0.95, {
        "skin": "#9aa0ae", "hair": "#3c3a48", "belly": "#eeeae8"}),
    (r"(?:bichos?.)?preguicas?|sloths?", "sloth", 0.98, {
        "skin": "#94795c", "hair": "#54402f", "belly": "#e6d2ae"}),
    (r"tamanduas?(?:.bandeira)?|anteaters?", "anteater", 1.05, {
        "skin": "#96897e", "hair": "#3e3638", "belly": "#efe8dc"}),
    (r"camale(?:ao|oes)|chameleons?", "chameleon", 0.95, {
        "skin": "#58b04a", "hair": "#2f8a6a", "belly": "#d6e48a", "gold": "#eeb63a"}),
    (r"(?:lagart(?:os?|ixas?)|calangos?|iguanas?|salamandras?|lizards?|geckos?)(?! humanoides?)",
     "lizard", 0.95, {
        "skin": "#7aa83e", "hair": "#4d7f38", "belly": "#e6dc9c", "gold": "#e0913a"}),
    (r"avestruz(?:es)?|emas?|ostrich(?:es)?", "ostrich", 1.1, {
        "skin": "#3f3848", "hair": "#e2a890", "belly": "#f2eee8", "gold": "#e0904a"}),
    (r"tucanos?|toucans?", "toucan", 0.95, {
        "skin": "#33303f", "hair": "#33303f", "belly": "#fbf0c8", "wing": "#28263a", "gold": "#f0912c"}),
    (r"libelulas?|dragon.?fl(?:y|ies)", "dragonfly", 0.95, {
        "skin": "#36a8a0", "hair": "#256a86", "wing": "#d2eef4", "eye": "#b83c4c"}),
    (r"grifos?|griffins?|gryphons?|hipogrifos?", "griffin", 1.1, {
        "skin": "#c98f48", "hair": "#f2eee4", "belly": "#eedcb8", "wing": "#8d5c38", "gold": "#efb03a"}),
    (r"cerberos?|cerberus|cachorro de tres cabecas|cao de tres cabecas|three.headed dog", "cerberus",
     1.1, {
        "skin": "#6a5a6e", "hair": "#3a3044", "belly": "#a08a92", "eye": "#ff6a3a", "gold": "#d9a63a"}),
    (r"quimeras?|chimeras?", "chimera", 1.1, {
        "skin": "#d99f52", "hair": "#8a4026", "belly": "#f3dcb4", "wing": "#5f9e45"}),
    (r"(?:minhocas?|vermes?)(?: gigantes?| d[aeo] (?:areia|terra|deserto))?|sand ?worms?|worms?", "worm",
     1.05, {
        "skin": "#6f5a94", "hair": "#4c3f70", "belly": "#a893b8", "gape": "#8a2440", "wood": "#7a5638",
        "gold": "#e2b05a", "glow": "#ffd84a"}),
    (r"djinns?|genios?(?: d[ao] (?:lampada|garrafa))|genios? (?:azu(?:l|is)|magicos?)|genies?", "genie",
     1.05, {
        "skin": "#4a86d8", "hair": "#8fc4f2", "belly": "#cfe6fa", "cloth": "#c8404e",
        "gold": "#e8b53a"}),
    (r"rinocerontes?|rhinos?|rhinoceros", "rhino", 1.15, {
        "skin": "#8b8d9a", "hair": "#666878", "belly": "#a9a5ac"}),
    (r"hipopotamos?|hippos?|hippopotamus", "hippo", 1.1, {
        "skin": "#8a7488", "hair": "#5f4c62", "belly": "#c99aa0"}),
    (r"girafas?|giraffes?", "giraffe", 1.2, {
        "skin": "#ecc06a", "hair": "#a05c2c", "belly": "#f6e0b0"}),
    (r"zebras?", "zebra", 1.05, {"skin": "#f0eeea", "hair": "#322e3c", "belly": "#f0eeea"}),
    (r"capivaras?|capybaras?", "capybara", 0.95, {
        "skin": "#a8703c", "hair": "#8a5730", "belly": "#7a4c30"}),
    (r"oncas?(?: pintadas?)?|jaguar(?:es|s)?|leopardos?|leopards?|guepardos?|cheetahs?", "jaguar", 1.0, {
        "skin": "#e2a544", "hair": "#4a3028", "belly": "#f6e8cc"}),
    (r"(?:ursos? )?pandas?", "panda", 1.05, {"skin": "#f2f0ec", "hair": "#322e3c", "belly": "#e2dfdc"}),
    (r"triceratops|tricerat[oa]pos?", "triceratops", 1.15, {
        "skin": "#6f9a5c", "hair": "#c8743c", "belly": "#d6cf9a"}),
    (r"(?:dinossauros? )?(?:t.?rex|tiranossauros?)(?: rex)?|tyrannosaurus|dinossauros?|dinosaurs?|"
     r"velociraptor(?:es|s)?|raptor(?:es|s)?", "trex", 1.15, {
        "skin": "#6d8f42", "hair": "#a8502e", "belly": "#d9cf94", "eye": "#f0b82a"}),
    (r"cangurus?|kangaroos?", "kangaroo", 1.05, {
        "skin": "#bf7d48", "hair": "#6e4430", "belly": "#efd3a8"}),
    (r"carac(?:ol|ois)|lesmas?|snails?", "snail", 0.9, {
        "skin": "#d9b878", "hair": "#a8583a", "belly": "#e8a45c"}),
    (r"flamingos?", "flamingo", 1.05, {"skin": "#f08a9c", "hair": "#d85a78", "belly": "#f4c0a8"}),
    (r"elementa(?:l|is) d[eo] (?:fogo|lava|magma)|fire elementals?", "elemental", 1.1, {
        "skin": "#e2562a", "hair": "#f09a2e", "belly": "#ffe88a"}),
    (r"elementa(?:l|is) d[ea] (?:agua|gelo)|(?:water|ice) elementals?", "elemental", 1.1, {
        "skin": "#3a86d0", "hair": "#74bdec", "belly": "#e2f6ff"}),
    (r"elementa(?:l|is) d[ea] (?:terra|pedra|natureza)|earth elementals?", "elemental", 1.1, {
        "skin": "#8a6444", "hair": "#6a9a48", "belly": "#d8c07a"}),
    (r"elementa(?:l|is)(?: d[eo] (?:ar|vento|raio))?|(?:air|wind )?elementals?", "elemental", 1.1, {
        "skin": "#a8b8d8", "hair": "#dce6f4", "belly": "#8a6ae0"}),
    (r"araras?|papagaios?|macaws?|parrots?", "eagle", 0.95, {
        "skin": "#2f6fce", "hair": "#2f6fce", "belly": "#f0b62e", "wing": "#2456a8", "gold": "#3a3444"}),
    (r"gorilas?|king kong|gorillas?", "gorilla", 1.1, {
        "skin": "#4a4757", "hair": "#34313f", "belly": "#8a7f88"}),
    (r"macac[oa]s?|macaquinh[oa]s?|chimpanzes?|mic[oa]s?|monkeys?|chimp", "monkey", 0.9, {
        "skin": "#8a5a38", "hair": "#5c3a28", "belly": "#e8bd92"}),
    (r"jacares?|crocodilos?|crocodiles?|alligators?", "crocodile", 1.0, {
        "skin": "#5c8a48", "hair": "#3c6238", "belly": "#d8d49a", "eye": "#e8b52a"}),
    (r"corujas?|owls?", "owl", 0.95, {
        "skin": "#8f6a48", "hair": "#5f4432", "belly": "#efe0c4", "wing": "#775539", "gold": "#e8a53a"}),
    (r"aguias?|falc(?:ao|oes)|gavi(?:ao|oes)|eagles?|hawks?|falcons?", "eagle",
     0.95, {
        "skin": "#6f4c36", "hair": "#f2efe8", "belly": "#8a6246", "wing": "#5a3d2e", "gold": "#efb03a"}),
    (r"corvos?|gralhas?|crows?|ravens?", "eagle", 0.95, {
        "skin": "#3a3750", "hair": "#3a3750", "belly": "#4c4a68", "wing": "#2c2a40", "gold": "#8d8798",
        "eye": "#f0c23a"}),
    (r"urubus?|abutres?|vultures?", "eagle", 1.0, {  # a bare head
        "skin": "#3f3a44", "hair": "#c98a80", "belly": "#554d58", "wing": "#2f2a34", "gold": "#d8c8a8"}),
    (r"fenix|phoenix", "phoenix", 1.05, {
        "skin": "#d8432e", "hair": "#f0a030", "belly": "#f6b23c", "wing": "#c2352c", "gold": "#f0c23a"}),
    (r"abelhas?|vespas?|marimbondos?|bees?|wasps?", "bee", 0.95, {
        "skin": "#f0b92e", "hair": "#4a3428", "wing": "#d6ecf6", "eye": "#2a1f2b"}),
    (r"formigas?|cupins?|ants?|termites?", "ant", 0.95, {
        "skin": "#a8442e", "hair": "#6b2b28", "eye": "#241c33"}),
    (r"boneco de neve|bonecos de neve|snowm[ae]n", "snowman", 1.0, {
        "skin": "#eef2f8", "scarf": "#c8323a", "hat": "#34323f", "gold": "#ee8a2e", "wood": "#7a5236"}),
    (r"aboboras?|pumpkins?|jack.o.lantern", "pumpkin", 1.0, {
        "skin": "#e8812a", "hair": "#4f7f3a", "glow": "#ffe46a"}),
    (r"unicornios?|unicorns?", "unicorn", 1.05, {
        "skin": "#f1edf4", "hair": "#d884c4", "belly": "#f6dfe8", "boots": "#a58ab8",
        "gold": "#f0c64a"}),
    (r"camelos?|dromedarios?|camels?", "camel", 1.1, {
        "skin": "#cf9c5c", "hair": "#8a5c36", "belly": "#e8c890"}),
    (r"vacas?|cows?", "cow", 0.95, {
        "skin": "#efe9e2", "hair": "#3d3340", "belly": "#e8a69c", "boots": "#4a3b40"}),
    (r"touros?|bois?|bull|oxen|\box\b", "bull", 1.05, {
        "skin": "#7d4a32", "hair": "#4a2b26", "belly": "#d8a88a", "boots": "#33262a"}),
    (r"ouricos?|porcos?.espinhos?|hedgehogs?|porcupines?", "hedgehog", 0.9, {
        "skin": "#e9cfa6", "hair": "#6b4a36", "belly": "#f6e6c8", "eye": "#241c33"}),
    (r"urs[oa]s?|bears?", "bear", 1.05, {
        "skin": "#7a4f35", "hair": "#4d3026", "belly": "#c79a70"}),
    (r"gat[oa]s?|gatinh[oa]s?|cats?|kitten", "cat", 0.95, {
        "skin": "#e08f3e", "hair": "#a85a28", "belly": "#f6e4cc", "eye": "#2f6b3c"}),
    (r"le(?:ao|oes|oas?)|lions?", "lion", 1.0, {
        "skin": "#d99f52", "hair": "#8a4a26", "belly": "#f3dcb4"}),
    (r"tigres?|tigresas?|tigers?", "tiger", 1.0, {
        "skin": "#e58a34", "hair": "#3a2a30", "belly": "#f7ead6"}),
    (r"elefantes?|elephants?|mamutes?|mammoth", "elephant", 1.2, {
        "skin": "#8c93a6", "hair": "#5d6378", "belly": "#c4a3a8"}),
    (r"cachorr(?:[oa]s?|inh[oa]s?)|caes|cao|filhotes? de cachorro|dogs?|pupp(?:y|ies)", "dog", 0.92, {
        "skin": "#c08a52", "hair": "#7d4f30", "belly": "#f0dfc4"}),
    (r"javal(?:i|is|ina)|wild boars?|boars?", "boar", 0.98, {
        "skin": "#6b5044", "hair": "#3a2c2c", "belly": "#a8867a", "boots": "#2f2628"}),
    (r"esquil[oa]s?|squirrels?", "squirrel", 0.85, {
        "skin": "#b5662f", "hair": "#cf8242", "belly": "#f2e0c4"}),
    (r"pav(?:ao|oes)|peacocks?", "peacock", 0.95, {
        "skin": "#2f63c4", "hair": "#2f8f6a", "belly": "#e0d8c4", "wing": "#8a7a5c", "gold": "#e0b23a"}),
    (r"borboletas?|mariposas?|butterfl(?:y|ies)|moths?", "butterfly", 0.9, {
        "skin": "#e8812f", "hair": "#2f2a3a", "belly": "#ffe08a"}),
    (r"lagartas?(?! humanoide)|caterpillars?", "caterpillar", 0.95, {
        "skin": "#7fc04a", "hair": "#4f9440", "belly": "#c9803a", "gold": "#f0c23a"}),
    (r"mimicos?(?! (?:de )?(?:rua|frances|teatro))|bau (?:monstro|vivo|mimico)|mimics?", "mimic", 1.0, {
        "skin": "#8a5530", "gape": "#4a1830", "gold": "#d9a63a", "eye": "#ffd84a", "blush": "#d8486a"}),
    (r"cabras?|cabrit[oa]s?|bodes?|goats?", "goat", 0.88, {
        "skin": "#efeae0", "hair": "#a8957c", "belly": "#d3c8b8", "boots": "#4a4048"}),
    (r"burr[oa]s?|jument[oa]s?|jegues?|mulas?|donkeys?|mules?", "donkey", 0.95, {
        "skin": "#8f8a92", "hair": "#4a4350", "belly": "#dcd6d0", "boots": "#3a3340"}),
    (r"patos?|patinh[oa]s?|marrecos?|gansos?|ducks?|goose|geese", "duck", 0.72, {
        "skin": "#b9a88f", "hair": "#2f7d57", "belly": "#f2efe6", "wing": "#8f7a62", "gold": "#eda23a"}),
    (r"perus?|turkeys?", "turkey", 0.88, {
        "skin": "#6e4632", "hair": "#a8623c", "belly": "#ecdcc0", "wing": "#8a5a3c", "gold": "#e0a63a",
        "gape": "#c8383c"}),
    (r"polvos?|octopus(?:es)?|krakens?|lulas?|squids?", "octopus", 1.05, {
        "skin": "#a0508c", "hair": "#7a3674", "belly": "#f0b9c4", "eye": "#241c33"}),
    (r"cervos?|veados?|renas?|alces?|deers?|reindeer|moose|bambi", "deer", 1.0, {
        "skin": "#b0713f", "hair": "#4a2f2a", "belly": "#f0dfc4"}),
    (r"coelh[oa]s?|lebres?|coelhinh[oa]s?|rabbits?|bunny|hare", "rabbit", 0.95, {
        "skin": "#c9b29a", "hair": "#8d7763", "belly": "#f4ece0"}),
    (r"sapos?|ras?|pererecas?|frogs?|toad", "frog", 1.0, {
        "skin": "#5fae48", "hair": "#33753e", "belly": "#e8e3a0"}),
    (r"pingui(?:m|ns)|penguins?", "penguin", 0.9, {
        "skin": "#36405c", "hair": "#262d44", "belly": "#f2f0ea", "gold": "#eda23a"}),
    (r"rat[oa]s?|ratazanas?|rats?|mouse", "rat", 0.95, {
        "skin": "#7d7484", "hair": "#5a5063", "belly": "#d9a9a4", "eye": "#c33025"}),
    (r"porc[oa]s?|porquinh[oa]|leit(?:ao|oes)|pigs?", "pig", 0.8, {
        "skin": "#eea6a2", "hair": "#d97f86", "belly": "#f6c1b6", "boots": "#8f5458"}),
    (r"ovelhas?|carneir[oa]s?|sheep|lambs?", "sheep", 0.8, {
        "skin": "#f1ecdf", "hair": "#4a4152", "belly": "#d9cdbd", "boots": "#2f2936"}),
    (r"caval[oa]s?|egua|potro|horses?|pony", "horse", 1.05, {
        "skin": "#a5653b", "hair": "#4b2c2c", "belly": "#f0e4d0", "boots": "#3c2b30"}),
    (r"galinhas?|galos?|pintinhos?|chickens?|hens?|rooster", "chicken", 0.62, {
        "skin": "#f4efe3", "hair": "#d8cdbb", "belly": "#d8413f", "wing": "#dfd5c4", "gold": "#efa93a"}),
    (r"aranhas?|tarantula|spiders?", "spider", 0.9, {
        "skin": "#5f4b78", "hair": "#8a72a8", "belly": "#d8413f", "eye": "#ff5a4a"}),
    (r"caranguejos?|siris?|crabs?", "crab", 0.8, {
        "skin": "#d9553c", "hair": "#b23a3a", "belly": "#f0b48a"}),
    (r"cobras?|serpentes?|snakes?|naja", "snake", 0.9, {
        "skin": "#5f9e45", "hair": "#37694a", "belly": "#ead98f", "eye": "#c33025"}),
    (r"olho voador|olho gigante|olhos voadores|beholder|flying eye", "eye", 0.9, {
        "skin": "#8c4a8f", "hair": "#6a3a7c", "wing": "#5b3370", "glow": "#e8a53a", "eye": "#241c33"}),
    (r"plantas? carnivoras?|planta monstro|carnivorous plant|man.eating plant", "plant", 1.0, {
        "skin": "#cf3f4f", "hair": "#4a9a4c", "belly": "#f0b9a4", "eye": "#4a1830"}),
    (r"golens?|golems?", "golem", 1.1, {
        "skin": "#848a99", "hair": "#5f9b50", "glow": "#66e0f0"}),
    (r"dragao|dragoes|dragon", "dragon", 1.15, {
        "skin": "#b8453c", "hair": "#6e2c3e", "belly": "#f0c27a", "wing": "#8a3044", "eye": "#ffd84a"}),
    (r"hidras?|hydras?", "hydra", 1.2, {
        "skin": "#3f8f86", "hair": "#c9563c", "belly": "#e6d79a", "eye": "#ffd84a"}),
    (r"treants?|ents?|arvore viva|arvore monstro|homem arvore|living tree", "treant", 1.2, {
        "skin": "#8a5c3c", "hair": "#4f9440", "belly": "#d8473f", "pants": "#3f2a2c", "eye": "#ffc83a"}),
    (r"escorpi(?:ao|oes)|scorpions?", "scorpion", 1.0, {
        "skin": "#a8502f", "hair": "#6b2f33", "belly": "#e8a33a", "eye": "#ffe27a"}),
]


def find_creature(text: str) -> tuple[str, float, dict[str, str]] | None:
    """The animal or monster that the text is about, or ``None`` if it is about somebody.

    "Cavaleiro com escudo de dragão" and "domador de cobras" are people.
    """
    found = [(m.start(), rig, size, colours) for words, rig, size, colours in CREATURES
             if (m := re.search(rf"\b(?:{words})\b", text))]
    if not found:
        return None
    start, rig, size, colours = min(found, key=lambda f: f[0])
    before = text[:start]
    somebody = any((m := re.search(p, text)) and m.start() < start for p, _ in ARCHETYPES)
    if somebody or re.search(
            r"\b(?:d[eoa]s?|com|n[oa]|of|with|on|the|homem|mulher|menin[oa]|cabeca|cara) $|"
            r"\b(?:homem|mulher|menin[oa]|man|woman|boy|girl)\b", before):
        return None
    return rig, size, dict(colours)


# Enemies of side-view games. They count only when the text names no person or other creature.
# Machines big enough to be the boss of a stage. They win over the words of a common robot.
BOSS_WORDS: list[tuple[str, Preset]] = [
    (r"\bmecha|robo gigante|giant robot|maquina de guerra|war machine", {
        "rig": "mecha", "armor": "#5f7f52", "eye": "#ff5a3c"}),
    (r"encouracado|nave.?mae|mother.?ship|battle.?ship|nave (?:chefe|gigante)|cruzador", {
        "rig": "battleship", "armor": "#6a7390", "eye": "#ff5a3c"}),
]

FOES: list[tuple[str, Preset]] = [
    (r"cogumelo|mushroom", {"rig": "mushroom", "skin": "#c8402f"}),
    (r"tartaruga|turtle|jabuti|casco", {
        "rig": "shell", "skin": "#8fbf4a", "cloth": "#3f7d4e"}),
    (r"torreta|turret|sentinela|sentry", {"rig": "turret", "eye": "#ff5a3c"}),
    (r"\bdrones?\b|robo voador|flying robot", {"rig": "drone"}),
    (r"tubar(?:ao|oes)|shark", {"rig": "fish", "skin": "#6f8296", "height": 1.25}),
    (r"(?<!com )(?<!com um )\bpeixe|piranha|(?<!with )(?<!with a )\bfish\b", {
        "rig": "fish", "skin": "#e07a2e"}),
]

HAIR_WORDS = [
    (r"careca|bald|sem cabelo", "none"),
    (r"rabo de cavalo|ponytail", "ponytail"),
    (r"cabelos? (?:\w+ )?(?:espetad|arrepiad)|spiky", "spiky"),
    (r"cabelos? (?:\w+ )?(?:longo|comprid)|long (?:\w+ )?hair", "long"),
    (r"cabelos? (?:\w+ )?curto|short (?:\w+ )?hair", "short"),
]
WEAPON_WORDS = [
    (r"espada|sword|katana", "sword"), (r"machado|\baxe\b", "axe"),
    (r"martelo|hammer", "hammer"), (r"adaga|\bfaca|dagger|knife", "dagger"),
    (r"lanca\b|spear|tridente", "spear"), (r"cajado|varinha|\bstaff|\bwand", "staff"),
    (r"\barco\b|\bbow\b", "bow"), (r"picareta|pickaxe", "pickaxe"),
    (r"\brifle|fuzil|metralhadora|espingarda|machine gun|shotgun", "rifle"),
    (r"pistola|revolver|pistol|handgun|\bgun\b", "pistol"),
]
OFF_WORDS = [(r"escudo|shield", "shield"), (r"tocha|torch", "torch"), (r"\blivro|\bbook", "book")]
HEAD_WORDS = [
    (r"\belmo|capacete|helmet", "helmet"), (r"chapeu de mago|wizard hat", "wizard_hat"),
    (r"chapeu de palha|straw hat", "straw_hat"), (r"capuz|\bhood", "hood"),
    (r"\bfaixa|bandana|headband", "headband"), (r"\bbone\b|baseball cap", "cap"),
    (r"\bcoroa|\bcrown", "crown"), (r"chifre|\bhorns?\b", "horns"),
    (r"\bchapeu|\bhat\b", "straw_hat"),
]


TWO_BLADES = [
    (r"(?:duas|2|two|dual|twin) (?:\w+ )?(?:adagas?|facas?|daggers?|knives|knife)", "dagger"),
    (r"(?:duas|2|two|dual|twin) (?:\w+ )?(?:espadas?|katanas?|laminas?|swords?|blades?)|"
     r"espadas duplas|dual.?wield", "sword"),
]
# Common words that people mistype. Only unknown words are compared with them.
VOCABULARY = [
    "guerreiro", "guerreira", "cavaleiro", "samurai", "arqueiro", "arqueira", "feiticeiro",
    "lutador", "lutadora", "boxeador", "capoeirista", "soldado", "astronauta", "pirata", "cowboy",
    "fazendeiro", "ferreiro", "minerador", "princesa", "principe", "rainha", "esqueleto", "zumbi",
    "goblin", "demonio", "fantasma", "morcego", "cachorro", "raposa", "barbaro", "viking", "espada",
    "espadas", "machado", "martelo", "adaga", "lanca", "cajado", "escudo", "pistola", "fuzil",
    "armadura", "capacete", "chapeu", "capuz", "cabelo", "mochila", "vermelho", "vermelha",
    "amarelo", "amarela", "laranja", "marrom", "dourado", "dourada", "branco", "branca", "roxo",
    "knight", "warrior", "wizard", "archer", "sword", "shield", "skeleton",
]


def fix_typos(text: str) -> str:
    """Correct near misses such as 'gerreiro', leaving every word the rules already know."""
    rules = [p for p, _ in ARCHETYPES]
    rules += [p for group in (WEAPON_WORDS, OFF_WORDS, HEAD_WORDS, HAIR_WORDS) for p, _ in group]
    rules += [*looks.words(), r"montad", r"cavalaria", r"fantasia"]

    def fix(match: re.Match[str]) -> str:
        word = match.group()
        known = len(word) < 5 or word in ("braco", "bracos") or _color_at(word) or _slot_at(word)
        if known or any(re.search(p, word) for p in rules):
            return word
        return next(iter(difflib.get_close_matches(word, VOCABULARY, 1, 0.87)), word)

    return re.sub(r"[a-z]+", fix, normalise(text))


@dataclass
class Design:
    appearance: Appearance
    equipment: Equipment
    body: BodyProportions
    unmatched: bool = False
    notes: list[str] = field(default_factory=list)


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(text).lower()).strip()


def _color_at(word: str) -> tuple[str, bool] | None:
    for stem, value in COLORS_PT.items():
        if word.startswith(stem):
            return value, True
    for name, value in COLORS_EN.items():
        if word in (name, name + "s"):
            return value, False
    return None


def _shade(value: str, word: str) -> str:
    """A colour called dark or light."""
    if value == COLORS_PT["verde"] and word in ("militar", "oliva", "musgo", "olive", "army"):
        return "#66704a"
    dark = word.startswith("escur") or word == "dark"
    if not dark and not word.startswith("clar") and word != "light":
        return value
    channels = (int(value[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(c * 0.6 if dark else c + (255 - c) * 0.4):02x}" for c in channels)


def _slot_at(word: str) -> str | None:
    # The longest stem wins: "capacete" is no "capa".
    return next((slot for stem, slot in sorted(SLOTS.items(), key=lambda t: -len(t[0]))
                 if word.startswith(stem)), None)


def _thing_at(word: str) -> str | None:
    if not _THING.fullmatch(word):
        return None
    return next(slot for stem, slot in sorted(THINGS.items(), key=lambda t: -len(t[0]))
                if word.startswith(stem))


_OVER_A_SHIRT = ("colete", "jaqueta", "casaco", "terno", "blazer", "palet", "jaleco", "sobretudo",
                 "smoking", "jacket", "waistcoat", "coat")


def read_colors(text: str) -> tuple[dict[str, str], str | None]:
    """Return colours bound to a slot, and the first colour not bound to anything."""
    text = re.sub(r"black[ -]?power", "afro", normalise(text))  # a haircut, not a colour
    text = re.sub(r"pele (?:negra|preta)|black skin", "", text)  # brown, see design_from_prompt
    text = re.sub(r"rabo de cavalo|pony ?tail", "cabelo", text)
    text = re.sub(r"guarda.?chuvas?", "sombrinha", text)
    text = re.sub(r"moto.?ss?erras?|chain.?saws?", "motosserra", text)
    # The game of the racket is no shoe.
    text = re.sub(r"(?<!raquete de )(?<!bola de )(?<!jogador de )(?<!jogadora de )\btenis\b(?! de mesa)|"
                  r"\b(?:chuteira|sandalia|chinelo|sneaker|sandal)s?\b",
                  "sapato", text)
    words = re.findall(r"[a-z]+", text)
    over = any(w.startswith(_OVER_A_SHIRT) for w in words)
    bound: dict[str, str] = {}
    free: str | None = None
    for i, word in enumerate(words):
        found = _color_at(word)
        if not found:
            continue
        value, portuguese = found
        beside = words[i + 1:i + 2] if portuguese else words[max(i - 1, 0):i]
        value = _shade(value, beside[0] if beside else "")
        if word.startswith(("loir", "ruiv", "blond", "ginger")):
            bound.setdefault("hair", value)
            continue
        window = words[max(i - 3, 0): i][::-1] if portuguese else words[i + 1: i + 4]
        slot = None
        for near in window:
            if _color_at(near) and near not in ("e", "and"):
                break
            if near in ("with", "wearing", "holding"):
                break
            slot = _thing_at(near) or _slot_at(near)
            if slot:
                if over and near.startswith(("camis", "blusa", "shirt", "blouse", "regata")):
                    slot = "shirt"  # it shows under the vest
                break
        if slot:
            bound.setdefault(slot, value)
        elif free is None:
            free = value
    return bound, free


def _pick(rules: list[tuple[str, str]], text: str) -> str | None:
    for pattern, value in rules:
        match = re.search(pattern, text)
        if match and not re.search(r"\b(sem|without|no) (?:\w+ )?$", text[: match.start()]):
            return value
    return None


def _denied(pattern: str, text: str) -> bool:
    return bool(re.search(rf"\b(sem|without|no) (?:\w+ )?(?:{pattern})", text))


def _apart(cloth: str, cape: str) -> str:
    """A cape in the colour of the shirt would swallow the body, so an unnamed shirt changes."""
    a, b = (rgb_to_oklab(np.array(parse_hex(c))) for c in (cloth, cape))
    if float(np.linalg.norm(a - b)) > 0.13:
        return cloth
    return "#d9d3c4" if b[0] < 0.75 else "#4b5a86"


def design_from_prompt(
    prompt: str, seed: int = 0, *, tall: bool = False, weapon_hint: str | None = None,
    creatures: bool = True,
) -> Design:
    """Turn a sentence into a concrete, serialisable character design.

    ``tall`` and ``weapon_hint`` come from a game genre and yield to what the text says.
    ``creatures`` off keeps to two legs, for fighters, whose animals stand like people.
    """
    # Without its accent "vovó" is the same word as "vovô".
    text = fix_typos(re.sub(r"(?i)\b(vov|av)ó\b", r"\1ó senhora", prompt))
    text = looks.plain(text) if creatures else looks.skinned(text)
    mount, coat = looks.mount(text) if creatures else "none", None
    if mount in ("horse", "wolf", "broom"):
        text, word = looks.unmounted(text)
        coat = _color_at(word)
        if coat:
            text = text.replace(f" {word}", " ", 1)
    animal = looks.beast(text) if creatures else None
    if animal:
        text = animal[0]
    rng = random.Random(seed)
    preset: Preset = {}
    matched = False
    for pattern, values in BOSS_WORDS:
        if not matched and re.search(pattern, text):
            matched = True
            preset = dict(values)
    boss = matched
    # The king of the slimes is a slime with a crown, not a person.
    crowned = bool(re.search(r"\brei\b|\bking|rainha|queen|\bchefe|\bboss", text)) and bool(
        re.search(r"slime|gosma|geleca|gelatina|cogumelo|mushroom", text))
    for pattern, values in ARCHETYPES:
        if boss or (crowned and values.get("headgear") == "crown"):
            continue
        if re.search(pattern, text):
            matched = True
            for key, value in values.items():
                preset.setdefault(key, value)

    creature = find_creature(text) if creatures else None
    if creature:
        matched = True
        white = {"urso polar": "#eef0f2", "polar bear": "#eef0f2"}
        for words, colour in white.items():
            if words in text:
                creature[2].update({"skin": colour, "belly": "#d9dbe2", "hair": "#2f2d38"})
        if re.search(r"\b(?:de ossos?|esqueletos?|esqueletic[oa]s?|skeletal|skeleton|bone)\b", text):
            creature[2].update({"skin": "#e4dcc6", "belly": "#8f8472", "hair": "#c0b59c",
                                "wing": "#a89c86", "eye": "#ff5a2e", "boots": "#a89c86"})
        height = creature[1]
        if re.search(r"\bgigantes?\b|\bgiant\b|\benorme", text):
            height = max(height * 1.25, 1.1)
        preset = {"rig": creature[0], "height": min(height, 1.3)}
    for pattern, values in FOES:
        if not matched and re.search(pattern, text):
            matched = True
            preset = dict(values)

    if crowned:
        preset.update({"headgear": "crown", "bulk": 1.3})

    materials = dict(DEFAULT_MATERIALS)
    # The seed varies only what the text leaves open.
    materials["skin"] = rng.choice(["#f0c09a", "#e2a67e", "#c98a5e", "#9a6440", "#6e452d"])
    materials["hair"] = rng.choice(["#3a2a2a", "#6b4226", "#a8662f", "#d9a94a", "#8d3b25"])
    if materials["skin"] in ("#9a6440", "#6e452d"):
        materials["hair"] = "#33262a"  # what one pictures, as for "pele escura"
    if not matched:
        materials["cloth"] = rng.choice(["#3f74bd", "#4f8f4d", "#a8473f", "#7b539e", "#c28a35"])
    for key in ("skin", "cloth", "hat", "pants", "eye", "armor"):
        if key in preset:
            materials[key] = preset[key]
    if "gloves" in preset:
        materials["gloves"] = preset["gloves"]
    if "hair_color" in preset:
        materials["hair"] = preset["hair_color"]
    if re.search(r"pele (?:escura|negra|preta)|(?:dark|black) skin", text):
        materials["skin"] = "#7a4a30"
    elif re.search(r"pele (?:morena|parda|bronzeada)|tanned? skin|brown skin", text):
        materials["skin"] = "#b3774c"
    elif re.search(r"pele clara|(?:light|pale) skin", text):
        materials["skin"] = "#f3c9a6"

    rig = preset.get("rig", "humanoid")
    outfit = preset.get("outfit", "tunic")
    if re.search(r"armadura|armou?r\b", text):
        outfit = "armor"
    elif outfit == "tunic" and re.search(r"\bcamisa|\bcamiseta|\bshirt|uniforme?\b", text):
        outfit = "shirt"
    elif re.search(r"\bquimono|\bkimono|\bgi\b", text):
        outfit = "gi"
    elif re.search(r"\brobe|vestido|\bdress\b|\bmanto", text):
        outfit = "robe"

    if creature:
        materials.update(creature[2])
    # Fighters keep to the plain set, which their painted poses follow.
    person = creatures and rig == "humanoid"
    fine: dict[str, Any] = looks.said(text) if person else {}
    usual: dict[str, Any] = {}
    colours: dict[str, str] = {}
    if person:
        # In a game of guns a plain soldier is a modern one.
        modern = weapon_hint in ("rifle", "pistol") and _pick(WEAPON_WORDS, text) is None
        usual, colours = looks.usual(text + " fuzil" * modern)
    if animal:
        usual, colours = {**usual, **animal[2]}, {**colours, **animal[3]}
    elif person and (made := looks.made_of(text)):
        usual, colours = {**usual, **made[0]}, {**colours, **made[1]}
    if re.search(r"pele (?:escura|negra|preta|morena|parda|bronzeada|clara)|"
                 r"(?:dark|black|tann?ed|tan|brown|light|pale) skin", text) and not animal:
        colours.pop("skin", None)  # the text says it better than the trade does
    materials.update(colours)
    power = looks.element(text) if creatures else None
    if power:
        main = "cloth" if rig == "humanoid" and preset.get("outfit") == "robe" else "skin" \
            if rig != "humanoid" else "armor" if preset.get("outfit") == "armor" else "cloth"
        materials.update({main: power[0], "glow": power[1]})
        if rig == "dragon" and power[0] != "#c9482f":  # it breathes what it is made of
            materials.update({"flame": power[0], "flame_core": power[1], "wing": ramp(power[0])[1]})
        if rig == "golem":
            materials["hair"] = ramp(power[0])[0]
        if "headgear" in preset and "hat" not in colours:
            materials["hat"] = power[0]
    bound, free = read_colors(text)
    if re.search(r"black[ -]?power|afro|dread|pele (?:escura|negra|preta)|(?:dark|black) skin", text) \
            and "hair_color" not in preset:
        materials["hair"] = "#33262a"  # what one pictures, unless the text gives another colour
    materials.update(bound)
    if person and "skirt" in bound:
        materials["pants"] = bound["skirt"]
    if person and "hat" in bound and re.search(r"capacete|\belmo|helmet", text):
        materials["armor"] = bound["hat"]  # helmets are drawn in the colour of armour
    if "wings" in bound:
        materials["wing"] = bound["wings"]
    elif fine.get("wings") and "wing" not in colours and "skin" not in preset:
        materials["wing"] = "#7a3550" if fine["wings"] == "bat" else "#f0eef6"
    if "shirt" in bound:
        materials["inner"] = bound["shirt"]
    if usual.get("outfit") == "overalls" and "cloth" in bound and (
            fine.get("outfit") in (None, "overalls")):  # that colours the shirt under them
        materials.update({"inner": bound["cloth"], "cloth": colours["cloth"]})
        outfit = "overalls"
    if outfit in ("tunic", preset.get("outfit")):
        outfit = usual.get("outfit") or outfit
    outfit = fine.get("outfit") or outfit
    if "cape" in bound and not {"cloth"} & {*bound, *preset, *colours}:
        materials["cloth"] = _apart(materials["cloth"], bound["cape"])
    if free and preset.get("headgear") == "helmet" and outfit == "shirt" and "armor" not in bound:
        materials["armor"] = ramp(free)[1]  # a soldier's helmet follows the uniform
    if free:
        if rig == "shell":
            materials["cloth"] = free
        elif rig in ("turret", "drone", "mecha", "battleship", "tank", "helicopter", "catapult",
                     "ballista", "spiderbot"):
            materials["armor"] = free
        elif rig == "hedgehog":  # the colour of its spines, not of its face
            materials["hair"] = free
        elif rig != "humanoid":
            materials["skin"] = free
            if rig == "duck":
                materials.update({"hair": free, "wing": ramp(free)[1]})
            if rig in ("dog", "squirrel", "caterpillar", "cat", "octopus", "bear", "rat", "frog",
                       "rabbit", "elephant", "seahorse", "seal", "whale", "dolphin", "jellyfish",
                       "starfish", "armadillo", "lizard", "chameleon", "dragonfly", "worm",
                       "basilisk", "wraith", "cactus", "grimoire", "hamster", "walrus", "eel",
                       "lobster", "mantis", "leech", "centipede", "gel_cube", "manticore",
                       "axolotl", "beaver", "ferret", "ray", "grasshopper", "wyvern", "sea_serpent",
                       "shade", "virus", "germ", "wisp", "storm_cloud", "tentacle", "brain",
                       "cocoon", "squid", "long_dragon", "owlbear"):
                materials["hair"] = ramp(free)[1]
        elif outfit == "armor":
            materials.update({"armor": free, "shield": bound.get("shield", free)})
        elif outfit == "bare":
            if "skin" not in preset or preset.get("pointy_ears") or preset.get("tail"):
                materials["skin" if "skin" in preset else "pants"] = free
        elif "cloth" not in bound:
            materials["cloth"] = free
            if preset.get("headgear") in ("wizard_hat", "hood") and "hat" not in bound:
                materials["hat"] = free
    if person and "cape" in bound and "hat" not in bound and re.search(r"\bcapuz|\bhood", text):
        materials["hat"] = bound["cape"]  # the hood belongs to the cape
    if "cloth" in bound and preset.get("headgear") == "wizard_hat" and "hat" not in bound:
        materials["hat"] = bound["cloth"]

    hair = _pick(HAIR_WORDS, text) or preset.get("hair") or rng.choice(["short", "spiky", "long"])
    weapon = _pick(WEAPON_WORDS, text) or preset.get("weapon") or (
        weapon_hint if rig == "humanoid" else None) or "none"
    if rig == "living_blade" or _denied("armas?|weapon|espada|sword", text):  # it is the weapon
        weapon = "none"
    off_hand = _pick(OFF_WORDS, text) or preset.get("off_hand", "none")
    pair = _pick(TWO_BLADES, text)
    if pair:
        weapon = off_hand = pair
    if off_hand == "shield" and person and _pick(looks.HELD, text) == "riot_shield":
        off_hand = "riot_shield"
    if (_denied("escudo|shield", text) and off_hand == "shield") or weapon == "bow":
        off_hand = "none"
    named = _pick(HEAD_WORDS, text)
    if named == "straw_hat" and preset.get("headgear") == "wizard_hat":
        named = None  # a plain "hat" on a wizard means the usual pointed one
    headgear = named or preset.get("headgear", "none")
    if _denied("elmo|capacete|helmet|chapeu|hat|capuz|hood|faixa|headband|bone", text):
        headgear = "none"
    cape = bool(re.search(r"\bcapas?\b|\bcape|\bcloak", text)) and not _denied("capa|cape", text)

    hair = fine.get("hair") or (usual.get("hair") if not _pick(HAIR_WORDS, text) else None) or hair
    if not _pick(TWO_BLADES, text) and not _denied("armas?|weapon", text):
        weapon = fine.get("weapon") or (
            usual.get("weapon") if not _pick(WEAPON_WORDS, text) else None) or weapon
    headgear = fine.get("headgear") or (
        usual.get("headgear") if headgear != "none" or "headgear" not in preset else None) or headgear
    # Whoever carries a lantern or a ball does not get the usual axe of the game.
    if person and weapon == weapon_hint and not any(
            "weapon" in given for given in (fine, usual, preset)) and _pick(WEAPON_WORDS, text) is None \
            and _pick(looks.HELD, text):
        weapon = "none"
    if person and re.search(r"jaleco|lab coat", text) and not {"cloth", "coat"} & {*bound}:
        materials["cloth"] = "#eef0f4"
    if named and "headgear" not in fine and not (
            usual.get("headgear") and (named == "straw_hat" or usual["headgear"] == "space_helmet")):
        headgear = named
        if person and named == "straw_hat" and "headgear" not in preset and not (
                re.search(r"palha|straw", text)):  # a plain hat, of felt
            headgear = "cowboy_hat"
            materials.update({} if "hat" in bound else {"hat": "#6b4a35"})
    if person and headgear == preset.get("headgear") and headgear in ("hood",
                                                                      "helmet") and not named and (
            "hair" in fine or re.search(r"\bcabelo|\bhair|\bloir[oa]|\bruiv[oa]", text)):
        headgear = "none"  # hair that the text describes should be seen
    if animal and not named:
        headgear = fine.get("headgear") or (  # it sits between the ears
            "cowboy_hat" if usual.get("headgear") == "cowboy_hat" else "none")
    if off_hand == "none" and usual.get("off_hand") and not fine.get("weapon") and not (
            person and _pick(looks.SHOWN, text)):  # the thing named comes before the usual one
        off_hand = usual["off_hand"]
    if person and not pair:
        if re.search(r"(?:duas|2|two|dual) (?:pistolas|armas|pistols|guns|revolveres)", text):
            weapon = off_hand = "pistol"
        elif off_hand == "none":
            off_hand = _pick(looks.HELD, text) or "none"
            if _pick(looks.SHOWN, text) and not (_pick(WEAPON_WORDS, text) or fine.get("weapon")):
                weapon = "none"  # an angel with a harp has put the sword away
        given = {preset.get("hair", "short"), usual.get("hair", "short")}
        if _pick(HAIR_WORDS, text) is None and "hair" not in fine and given == {"short"} and (
                looks.feminine(text)):
            hair = ("long", "ponytail", "long", "bun", "braid")[seed % 5]
    if weapon in ("pistol", "rifle", "arm_cannon", "bazooka") and re.search(
            r"\blaser|\bplasma|ray ?gun|blaster", text):
        beam = bound.get("weapon", "#35c8f0")
        materials.update({"flame": beam, "flame_core": "#eafcff"})  # light, and not burnt powder
    power_in = looks.enchantment(text) if person and weapon != "none" else None
    if power_in:
        materials.update(enchant=power_in, slash=power_in)
        fine["extras"] = [*fine.get("extras", []), "enchanted"]
    if off_hand == "umbrella" and "weapon" in bound:
        materials["toy"] = bound["weapon"]
    if person and re.search(r"\bluvas?\b|\bgloves?\b", text):
        boxing = re.search(r"luvas? de box|boxing glove", text)
        materials.setdefault("gloves", "#c23b3b" if boxing else "#e9e4d8")
    if person and headgear == "pirate_hat" and "hat" not in {*bound, *colours}:
        materials["hat"] = "#2f2d3d"
    if person and headgear == "top_hat" and "hat" not in {*bound, *colours}:
        materials["hat"] = "#343248"
    if person and headgear == "straw_hat" and "hat" not in {*bound, *preset, *colours}:
        materials["hat"] = "#d9b45c"
    if not person:
        mount = "none"
    if coat:
        materials["mount"] = coat[0]
    if mount == "centaur":
        materials.setdefault("mount", "#8f5a36")
    if mount in ("bicycle", "motorcycle", "wheelchair", "skateboard") and free \
            and "cape" not in materials:
        materials["frame"] = free
    if weapon in ("greatsword", "scythe", "halberd") and off_hand == "shield" and not re.search(
            r"escudo|shield", text):
        off_hand = "none"  # it takes both hands
    if mount != "none" and weapon in ("greatsword", "scythe", "halberd"):
        weapon = "sword"
    known_person = person and bool(re.search(
        r"\bavos?\b|\bvov[oa]\b|\bhome[mn]|\bmulher|\bmenin[oa]|\bgarot[oa]|\bmoc[oa]\b|\bvelh|\brapaz|\bman\b|\bwoman|\bboy|\bgirl",
        text))
    build = {**usual, **fine}
    if usual.get("extras") and fine.get("extras"):
        build["extras"] = list(dict.fromkeys([*usual["extras"], *fine["extras"]]))

    body = BodyProportions(
        bulk=max(preset.get("bulk", 1.0), build.get("bulk", 1.0)) if build.get("bulk", 1.0) >= 1
        else build["bulk"], height=float(build.get("height") or preset.get("height") or 1.0),
        belly=build.get("belly", 0.0))
    if (tall and not re.search(r"chibi|cabecud|\bfofo|\bcute", text)) or re.search(
            r"realist|proporcoes reais|\btall\b|\balto\b|\balta\b", text):
        body = body.model_copy(update={
            "head": 0.235, "legs": 0.41, "shoulder_width": 0.29, "arm_length": 0.35,
            "limb_radius": 0.047})
    if re.search(r"crianca|\bchild|\bkid\b|menin[oa]", text):
        body = body.model_copy(update={"height": 0.8})
    if re.search(r"\bbebes?\b|\bbaby\b|nenem", text):  # mostly a head, on short legs
        body = body.model_copy(update={"height": 0.62, "legs": 0.17, "arm_length": 0.20, "belly": 0.45})

    extras = [*build.get("extras", [])]
    if person and outfit == "bare" and looks.feminine(text) and not animal:
        extras = ["top", *extras[-3:]]
    return Design(
        appearance=Appearance(
            rig=rig, hair=hair, outfit=outfit, materials=materials,  # type: ignore[arg-type]
            beard=bool(re.search(r"\bbarbas?\b|\bbeard|barbud", text)) or ((
                preset.get("beard", False) or usual.get("beard", False)) and not (
                person and looks.feminine(text))),
            pointy_ears=preset.get("pointy_ears", usual.get("pointy_ears", False)),
            tail=preset.get("tail", usual.get("tail", False)),
            skeletal=preset.get("skeletal", usual.get("skeletal", False)),
            face=animal[1] if animal else usual.get("face", "human"),  # type: ignore[arg-type]
            wings=build.get("wings", "none"), extras=extras[-4:],
        ),
        equipment=Equipment(
            weapon=weapon, off_hand=off_hand, headgear=headgear,  # type: ignore[arg-type]
            cape=cape or preset.get("cape", False) or usual.get("cape", False),
            backpack="jetpack" not in extras and (
                bool(re.search(r"mochila|backpack", text)) or preset.get("backpack", False)),
            mount=mount,  # type: ignore[arg-type]
        ),
        body=body,
        unmatched=not (matched or usual or fine or known_person),
    )
