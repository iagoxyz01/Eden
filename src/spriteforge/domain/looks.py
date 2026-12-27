"""Words for the finer looks of pixel art people: haircuts, hats, clothes, builds, animal heads."""

from __future__ import annotations

import re
from typing import Any

Changes = dict[str, Any]
_WHO = r"(?:homens?|homem|mulher(?:es)?|guerreir[oa]s?|man|woman) ?(?:-|com cabeca de )? ?"
# Beast people. The words leave the text afterwards, so that "homem lobo" is not read as a wolf.
FACES: list[tuple[str, str, Changes, dict[str, str]]] = [
    (rf"minotauros?|minotaur|{_WHO}(?:touro|bull)", "bull",
     {"outfit": "bare", "weapon": "axe", "bulk": 1.6, "height": 1.12},
     {"skin": "#8a5636", "hair": "#4a2c22", "belly": "#d9b08c", "eye": "#c33025", "pants": "#5a4034"}),
    (rf"lagartos? humanoides?|lizard ?m[ae]n|reptilian[oa]?s?|kobolds?|draconato|"
     rf"{_WHO}(?:lagarto|dragao)", "lizard", {"outfit": "bare", "weapon": "spear", "tail": True},
     {"skin": "#4f9a5a", "hair": "#c9793a", "belly": "#d8d08e", "eye": "#e8b52a", "pants": "#7a5533"}),
    (rf"lobisome[mn]s?|werewol(?:f|ves)|{_WHO}(?:lobo|wolf)", "wolf",
     {"outfit": "bare", "bulk": 1.4, "height": 1.08, "tail": True, "weapon": "none"},
     {"skin": "#6c6f82", "hair": "#4b4d60", "belly": "#b9b4b4", "eye": "#f0c23a", "pants": "#4d3b34"}),
    (r"gnolls?|homens? hiena|homem hiena|hyena ?m[ae]n", "wolf",
     {"outfit": "bare", "bulk": 1.2, "height": 1.05, "tail": True, "weapon": "axe"},
     {"skin": "#b08a56", "hair": "#5a4034", "belly": "#e0cba0", "eye": "#e8432e", "pants": "#5a4034"}),
    (rf"anubis|{_WHO}(?:chacal|jackal)", "wolf",
     {"outfit": "bare", "bulk": 1.2, "height": 1.1, "weapon": "staff", "headgear": "none"},
     {"skin": "#3a3648", "hair": "#2a2636", "belly": "#565068", "eye": "#ffd23a", "pants": "#e0b040"}),
    (rf"cat ?(?:girl|boy)|{_WHO}(?:gato|cat)", "cat", {"tail": True, "weapon": "none"},
     {"skin": "#d98f4a", "hair": "#a8622f", "belly": "#f2dcc0", "eye": "#3f8f4a"}),
    (rf"{_WHO}(?:porco|javali|pig)|pigm[ae]n", "pig",
     {"outfit": "bare", "weapon": "club", "bulk": 1.35, "belly": 0.8},
     {"skin": "#dc9488", "hair": "#7a4a40", "belly": "#f0b6a8", "pants": "#6a4a34"}),
    (rf"{_WHO}(?:peixe|fish)|fish ?m[ae]n|tritoes|murlocs?|sahuagins?", "fish",
     {"outfit": "bare", "weapon": "spear", "hair": "none"},
     {"skin": "#3f9a9c", "hair": "#e0784a", "belly": "#cfe6c8", "eye": "#1f1a2b", "pants": "#6a5a3c"}),
    (rf"{_WHO}(?:rato|ratazana|rat)|rat ?m[ae]n|skavens?", "mouse", {"tail": True, "weapon": "dagger"},
     {"skin": "#8d8494", "hair": "#5a5063", "belly": "#e8bcb8", "eye": "#241c33", "cloth": "#6a5238"}),
    (rf"{_WHO}(?:passaro|aguia|falcao|corvo|bird|eagle)|tengu", "bird",
     {"wings": "feather", "weapon": "none"},
     {"skin": "#8a5f3f", "hair": "#e9e2d4", "belly": "#e9dcc2", "wing": "#8a5f3f", "eye": "#241c33"}),
]
# What one pictures for a kind of person, unless the text says something else.
_BLADES = (r"(?:espad(?:a|ao)|katana|sabre|adaga|faca|machado|martelo|lanca|tridente|foice|alabarda|"
           r"maca|clava|porrete|arco|cajado|flechas?|lamina)s?")
_EN_BLADES = r"(?:sword|katana|dagger|axe|hammer|spear|trident|scythe|halberd|mace|bow|staff|blade)s?"
# The power in a weapon: "espada de fogo", "machado flamejante", "ice sword".
ENCHANTED = [
    (r"(?:de|em|d[oa]) (?:fogo|chamas|lava)|flamejantes?|em chamas", r"fire|flaming|burning", "#ff8a2e"),
    (r"d[eo] (?:gelo|neve)|congelantes?|gelad[oa]s?", r"ice|frost|frozen", "#8fe0ff"),
    (r"d[eo] (?:raios?|trovao|relampago)|eletric[oa]s?", r"lightning|thunder|electric", "#ffe84a"),
    (r"de (?:veneno|acido)|venenos[oa]s?|envenenad[oa]s?", r"poison(?:ed)?|acid", "#8fdc3a"),
    (r"d(?:e|as?) (?:sombras?|trevas)|amaldicoad[oa]s?|sombri[oa]s?", r"shadow|cursed|dark", "#a06bff"),
    (r"de sangue", r"blood", "#e0304a"),
    (r"sagrad[oa]s?|divin[oa]s?|celestia(?:l|is)|de luz", r"holy|sacred", "#fff0a0"),
    (r"de cristal", r"crystal", "#c9a0ff"),
]
_KIMONO = (r"(?:mulher|menina|moca|garota|dama|senhora|princesa)\b.*\b(?:quimono|kimono)|"
           r"(?:woman|girl|lady)\b.*\bkimono")
PEOPLE: list[tuple[str, Changes]] = [
    (r"necromant|necromancer", {
        "outfit": "robe", "headgear": "hood", "cloth": "#3a3350", "hat": "#2c2740", "skin": "#cfc8cc",
        "glow": "#7dff8a", "eye": "#3fbf5a", "weapon": "staff", "extras": ["skull_staff"]}),
    (r"(?:garota|menina)s? magicas?|magical girl|mahou shoujo", {
        "outfit": "dress", "hair": "twintails", "cloth": "#f08ab8", "cape_color": "#f7e06a",
        "boots": "#f4f1f4", "glow": "#ffe07a", "weapon": "scepter"}),
    (r"\bmonges? (?:careca|budista|shaolin|guerreiro|tibetano)|shaolin|buddhist monk|warrior monk", {
        "outfit": "robe", "cloth": "#e08a2e", "hair": "none", "extras": ["scarf"], "scarf": "#a8482a",
        "weapon": "none"}),
    (r"(?:cientista|professor|doutor|inventor)[a]? (?:malu[cq]\w+|louc[oa]|do mal)|"
     r"mad (?:scientist|doctor)", {
        "outfit": "coat", "headgear": "goggles", "hair": "spiky", "hair_color": "#e9e6ee",
        "cloth": "#eef0f4", "inner": "#7fae5a", "gloves": "#4a8a5a", "off_hand": "potion",
        "weapon": "none"}),
    (r"(?:rainha|princesa|feiticeira) (?:ma\b|malvada|das trevas|sombria)|(?:evil|dark) queen", {
        "outfit": "dress", "headgear": "crown", "hair": "long", "hair_color": "#2a2433",
        "skin": "#e4dbe4", "cloth": "#4a2f5e", "cape": True, "cape_color": "#7a2446",
        "weapon": "scepter"}),
    (r"\bprincesas?\b|\bprincess", {
        "outfit": "dress", "hair": "long", "hair_color": "#e3bd55", "cloth": "#e58ab4",
        "cape_color": "#f3c4d8"}),
    (r"tropa de choque|riot police|(?:soldad|policia)\w* .*escudo (?:balistic|antimotim|tatic)", {
        "outfit": "shirt", "headgear": "helmet", "cloth": "#34384a", "pants": "#2a2d3c",
        "armor": "#3b4054", "gloves": "#2a2d3c", "off_hand": "riot_shield", "weapon": "club"}),
    (r"retiari|gladiador[a]? .*\brede\b", {
        "outfit": "bare", "headgear": "helmet", "weapon": "trident", "off_hand": "net", "bulk": 1.25,
        "armor": "#c59a4a", "pants": "#8c4a34"}),
    (r"cacador[a]? noturn|vampire hunter|monster hunter|demon hunter", {
        "outfit": "coat", "headgear": "cowboy_hat", "hat": "#4a3a34", "cloth": "#5a4034",
        "inner": "#b8a888", "pants": "#3f3a4a", "extras": ["scarf"], "scarf": "#a8323c",
        "weapon": "crossbow"}),
    (r"\blich(?:e|es)?\b|(?:rei|mago|feiticeiro) esqueleto|skeleton (?:king|mage)", {
        "skeletal": True, "outfit": "robe", "headgear": "crown", "cape": True, "cape_color": "#3a2a56",
        "cloth": "#54407c", "skin": "#dcd8c0", "hair": "none", "eye": "#5ef0c8", "glow": "#5ef0c8",
        "weapon": "staff"}),
    (r"armaduras? (?:vivas?|animadas?|possuidas?|assombradas?|amaldicoadas?)|"
     r"(?:living|animated|haunted) armou?rs?", {
        "outfit": "armor", "headgear": "helmet", "armor": "#7a8298", "cloth": "#4a4668",
        "skin": "#2b2638", "eye": "#ff5a3a", "hair": "none", "weapon": "greatsword", "bulk": 1.2}),
    (r"\b(?:onis?|yokais?)\b", {
        "outfit": "bare", "headgear": "horns", "skin": "#c8402f", "hair": "long",
        "hair_color": "#2e2836", "pants": "#d9a23a", "eye": "#ffe04a", "pointy_ears": True,
        "bulk": 1.45, "height": 1.08, "weapon": "club"}),
    (r"\b(?:satiros?|faunos?|satyrs?|fauns?)\b", {
        "outfit": "bare", "headgear": "horns", "hair": "short", "hair_color": "#6a4028", "beard": True,
        "pointy_ears": True, "skin": "#d69a6c", "pants": "#6a4430", "boots": "#3a2c2c",
        "weapon": "staff"}),
    (r"\bkappas?\b", {
        "outfit": "bare", "skin": "#6aa84a", "hair": "none", "pants": "#4f8a3c", "leather": "#8a6a3a",
        "cape_color": "#5f7a36", "stripe": "#e0d892", "glow": "#7fd0f0", "extras": ["shell"],
        "height": 0.84, "weapon": "none"}),
    (r"kitsunes?|raposas? de nove caudas|nine.tailed fox", {
        "outfit": "robe", "face": "wolf", "skin": "#e8843a", "hair_color": "#d06a2c",
        "cloth": "#b83848", "scarf": "#f0c04a", "eye": "#3a2a24", "extras": ["obi", "fox_tails"],
        "weapon": "none"}),
    (r"\bgnom[oa]s?\b|\bgnomes?\b", {
        "headgear": "wizard_hat", "hat": "#d03a32", "beard": True, "hair_color": "#f0ece6",
        "cloth": "#3f74bd", "pants": "#7a5a3a", "height": 0.70, "bulk": 1.18, "weapon": "none"}),
    (r"diabret[ea]s?|diabinh[oa]s?|capetinhas?|\bimps?\b", {
        "outfit": "bare", "headgear": "horns", "tail": True, "wings": "bat", "wing": "#7a2438",
        "hair": "none", "skin": "#d8483a", "pants": "#5a2a3a", "eye": "#ffe04a", "pointy_ears": True,
        "height": 0.70, "weapon": "trident"}),
    (r"wendigos?", {
        "face": "wolf", "headgear": "antlers", "outfit": "bare", "skin": "#8f8478",
        "hair_color": "#3a3038", "pants": "#4a3a36", "eye": "#ffd84a", "bulk": 0.84, "height": 1.14,
        "weapon": "none"}),
    (r"(?:trolls?|ogros?) d[ea] (?:pedra|rocha|caverna)|(?:stone|rock|cave) trolls?", {
        "skin": "#878c9a", "outfit": "bare", "pants": "#5f5040", "hair": "none", "pointy_ears": True,
        "bulk": 1.5, "height": 1.1, "weapon": "club", "eye": "#ffd84a"}),
    (r"^(?:um |o |a |uma )?magic[oa]s?\b|ilusionista|\bmagician", {
        "outfit": "coat", "headgear": "top_hat", "hat": "#343248", "cloth": "#34323f",
        "pants": "#34323f", "inner": "#eeeaf0", "extras": ["tie"], "tie": "#c8323a", "cape": True,
        "cape_color": "#a8283c", "off_hand": "wand", "weapon": "none"}),
    (r"maestro|regente de orquestra|orchestra conductor", {
        "outfit": "coat", "cloth": "#34323f", "pants": "#34323f", "inner": "#eeeaf0",
        "hair_color": "#d9d6de", "extras": ["tie"], "tie": "#2a2836", "off_hand": "wand",
        "weapon": "none"}),
    (r"violinist|\brabequist", {
        "outfit": "coat", "cloth": "#3a4468", "pants": "#34323f", "inner": "#eeeaf0",
        "off_hand": "violin", "weapon": "none"}),
    (r"sanfoneir|acordeonist|forrozeir|accordionist", {
        "outfit": "shirt", "headgear": "cowboy_hat", "hat": "#8a5a34", "cloth": "#d9a63a",
        "pants": "#5a4a6a", "off_hand": "accordion", "weapon": "none"}),
    (r"eletricist|electrician", {
        "outfit": "overalls", "headgear": "helmet", "armor": "#edb92e", "cloth": "#34568a",
        "inner": "#e08a2e", "gloves": "#d8483c", "weapon": "wrench"}),
    (r"\bgaris?\b|varredor|street sweeper", {
        "outfit": "shirt", "headgear": "cap", "hat": "#e8762a", "cloth": "#e8762a", "pants": "#e8762a",
        "extras": ["stripes"], "stripe": "#f0eef4", "gloves": "#f0eef4", "weapon": "broom"}),
    (r"frentista|gas station attendant", {
        "outfit": "shirt", "headgear": "cap", "hat": "#2f7a4a", "cloth": "#e8c23a", "pants": "#2f7a4a",
        "weapon": "none"}),
    (r"dentist", {
        "outfit": "coat", "cloth": "#eef0f4", "inner": "#6fc4b8", "pants": "#6fc4b8",
        "extras": ["mask"], "mask": "#a8dce8", "gloves": "#a8dce8", "weapon": "none"}),
    (r"cabeleireir|barbeir[oa]|hairdresser|\bbarber", {
        "outfit": "shirt", "extras": ["apron"], "cloth": "#d8588a", "pants": "#34323f",
        "off_hand": "scissors", "weapon": "none"}),
    (r"(?:entregador|motoboy)\w* .*pizza|pizzaiol|pizza (?:guy|delivery)", {
        "outfit": "shirt", "headgear": "cap", "hat": "#d8342e", "cloth": "#d8342e", "pants": "#3a4468",
        "off_hand": "pizza", "weapon": "none"}),
    (r"\breporter|jornalista", {
        "outfit": "coat", "cloth": "#4a6a9a", "inner": "#eeeaf0", "pants": "#3a4060",
        "extras": ["tie"], "off_hand": "microphone", "weapon": "none"}),
    (r"detetive|detective", {
        "outfit": "coat", "headgear": "cowboy_hat", "hat": "#8a6a45", "cloth": "#b08a5a",
        "pants": "#5a4a40", "inner": "#eeeaf0", "extras": ["tie"], "off_hand": "magnifier",
        "weapon": "none"}),
    (r"^ *(?:(?:o|um) )?de botas\b|puss in boots", {
        "headgear": "cowboy_hat", "hat": "#4a3a5a", "cape": True, "cape_color": "#b23a3a",
        "outfit": "shirt", "cloth": "#e9e4d8", "boots": "#7a4a2c", "weapon": "sword"}),
    (_KIMONO, {"cloth": "#c0385a", "scarf": "#e8c04a", "weapon": "none"}),
    (r"gravida|\bgestante|pregnant", {"outfit": "dress", "cloth": "#7fb4d8", "weapon": "none"}),
    (r"\bmuletas?\b|crutch", {"outfit": "shirt", "weapon": "none"}),
    (r"\bsaci", {
        "outfit": "bare", "headgear": "beanie", "hat": "#d8322e", "pants": "#c23b33", "skin": "#8a5636",
        "hair": "none", "extras": ["one_leg", "pipe"], "height": 0.88, "weapon": "none"}),
    (r"curupira|caipora", {
        "outfit": "bare", "hair": "spiky", "hair_color": "#f0622a", "pants": "#4f8f3a",
        "skin": "#a8683f", "pointy_ears": True, "extras": ["back_feet"], "height": 0.86,
        "weapon": "spear"}),
    (r"\biara\b|mae.d.agua", {
        "outfit": "fishtail", "hair": "long", "hair_color": "#2a2030", "skin": "#a8683f",
        "pants": "#3a9f5a", "cloth": "#e0b23a", "extras": ["top"], "weapon": "none"}),
    (r"\bcuca\b", {
        "face": "lizard", "outfit": "dress", "cloth": "#7b3f9a", "skin": "#5f9a48",
        "hair_color": "#f0c84a", "tail": True, "weapon": "none"}),
    (r"chupa.?cabras?", {
        "face": "lizard", "outfit": "bare", "skin": "#7d8a78", "hair_color": "#4a3f52",
        "pants": "#5f6b5c", "eye": "#ff3a2e", "tail": True, "bulk": 0.85, "weapon": "none"}),
    (r"bonec[ao] (?:assombrad|amaldicoad|possuid|assassin|do mal)\w*|(?:haunted|cursed|evil) doll", {
        "outfit": "dress", "hair": "twintails", "hair_color": "#2a2030", "skin": "#f2eae6",
        "cloth": "#8c3f5a", "eye": "#d8322f", "height": 0.8, "weapon": "dagger"}),
    (r"\bbonec[ao]\b(?! de)|\bdoll\b", {
        "outfit": "dress", "hair": "twintails", "hair_color": "#e0b04a", "skin": "#f6ddd0",
        "cloth": "#e88ab0", "height": 0.8, "weapon": "none"}),
    (r"carrasco|\balgoz|executioner", {
        "outfit": "bare", "headgear": "hood", "hat": "#2f2b3a", "pants": "#3a3440", "bulk": 1.35,
        "extras": ["mask"], "mask": "#2f2b3a", "weapon": "axe"}),
    (r"bobo da corte|\bjester|arlequim", {
        "outfit": "tunic", "headgear": "jester_hat", "hat": "#8c3fa8", "cloth": "#3f9a6a",
        "pants": "#8c3fa8", "skin": "#f4ece6", "weapon": "scepter"}),
    (r"futebol americano|american football|quarterback", {
        "outfit": "shirt", "headgear": "helmet", "armor": "#c23b3b", "cloth": "#c23b3b",
        "pants": "#eeeaf0", "bulk": 1.3, "off_hand": "football", "weapon": "none"}),
    (r"\bhoquei|\bhockey", {
        "outfit": "shirt", "headgear": "helmet", "armor": "#3a68c4", "gloves": "#34323f",
        "bulk": 1.15, "weapon": "hockey_stick"}),
    (r"cacador[a]? de recompensas?|bounty hunter", {
        "outfit": "coat", "headgear": "cowboy_hat", "hat": "#4a3f3a", "cloth": "#6b4a35",
        "inner": "#b8a888", "pants": "#4a4550", "extras": ["scarf"], "scarf": "#a8323c",
        "weapon": "pistol"}),
    (r"sacerdotisa|priestess", {
        "outfit": "dress", "hair": "long", "cloth": "#f0eef4", "extras": ["scarf"], "scarf": "#e0b23a",
        "weapon": "staff"}),
    (r"\bindia\b|mulher indigena|indigena mulher|native (?:woman|girl)", {
        "outfit": "dress", "headgear": "feathers", "hair": "braid", "hair_color": "#2a2030",
        "skin": "#b3714c", "cloth": "#b8844a", "weapon": "spear"}),
    (r"\bharpias?\b|\bharpy|\bharpies", {
        "wings": "feather", "wing": "#8a5f3f", "outfit": "dress", "cloth": "#a87848", "hair": "spiky",
        "hair_color": "#5a3a2a", "boots": "#e0a93a", "weapon": "none"}),
    (r"cavaleir[oa] (?:da morte|das trevas|negro morto|esqueleto)|death knight|skeleton knight", {
        "outfit": "armor", "headgear": "helmet", "armor": "#4a4660", "eye": "#6fe8ff", "skin": "#e2ddc8",
        "cape": True, "cape_color": "#7a2446", "hair": "none", "weapon": "greatsword"}),
    (r"soldad[oa] (?:futurista|do futuro|espacial)|space marine|future soldier", {
        "outfit": "armor", "headgear": "space_helmet", "armor": "#5f7398", "visor": "#ffb23a",
        "weapon": "rifle"}),
    (r"(?:rainha|princesa|bruxa) (?:do gelo|da neve)|(?:ice|snow) queen", {
        "outfit": "dress", "headgear": "crown", "hair": "long", "hair_color": "#e4f2fa",
        "skin": "#e8e4f0", "cape": True, "cape_color": "#dff0fa", "weapon": "scepter"}),
    (r"mineir[oa] com picareta|\bminer\b", {
        "outfit": "overalls", "headgear": "helmet", "armor": "#e0b52e", "cloth": "#4a68a8",
        "inner": "#b5533c", "weapon": "pickaxe"}),
    (r"\bbebes?\b|\bbaby\b|nenem", {
        "outfit": "overalls", "cloth": "#8fc4e8", "inner": "#f4f1ea", "boots": "#f4f1ea",
        "weapon": "none"}),
    (r"\bpintor|artista plastic|\bpainter", {
        "outfit": "overalls", "headgear": "beanie", "hat": "#c23b4a", "cloth": "#e8e4da",
        "inner": "#6f9ccc", "off_hand": "paintbrush", "weapon": "none"}),
    (r"fotograf|photographer|cinegrafista|\breporter|jornalista|paparazz", {
        "outfit": "coat", "headgear": "cap", "hat": "#4a4550", "cloth": "#8a7a55", "inner": "#eeeaf0",
        "pants": "#4a5a80", "off_hand": "camera", "weapon": "none"}),
    (r"\bdjs?\b|disc jockey|\brappers?\b", {
        "outfit": "shirt", "cloth": "#7a3fb0", "pants": "#34323f",
        "extras": ["headphones"], "weapon": "none"}),
    (r"baterista|percussionista|\bdrummer|tocador[a]? de tambor", {
        "outfit": "shirt", "headgear": "headband", "cloth": "#34323f", "pants": "#4a5a80",
        "off_hand": "drum", "weapon": "none"}),
    (r"\bcantora?(?:es|s)?\b|\bsinger|vocalista", {
        "outfit": "coat", "cloth": "#a83a6a", "inner": "#f0eef4", "pants": "#34323f",
        "off_hand": "microphone", "weapon": "none"}),
    (r"cangaceir|lampiao e maria|\bjagunco", {
        "outfit": "coat", "headgear": "cangaceiro_hat", "hat": "#8a5a34", "cloth": "#b08a54",
        "inner": "#5f7f9a", "pants": "#8f7048", "extras": ["scarf"], "scarf": "#c23b33",
        "weapon": "rifle"}),
    (r"\bgauch[oa]", {
        "outfit": "shirt", "headgear": "cowboy_hat", "hat": "#34323f", "cloth": "#eeeaf0",
        "pants": "#5a5048", "extras": ["scarf"], "scarf": "#c23b33", "off_hand": "gourd",
        "weapon": "none"}),
    (r"\bbaianas?\b|acaraje", {
        "outfit": "dress", "headgear": "bandana", "hat": "#f4f1f4", "cloth": "#f4f1f4",
        "skin": "#8a5636", "hair_color": "#2a2030", "extras": ["scarf"], "scarf": "#e0b23a",
        "off_hand": "tray", "weapon": "none"}),
    (r"sambista|passista|\bsamba\b|carnaval", {
        "outfit": "dress", "headgear": "feathers", "cloth": "#e0a62e", "skin": "#a8683f",
        "hair_color": "#2a2030",
        "weapon": "none"}),
    (r"juiz[a]?\b.*(?:toga|martelo|tribunal|de direito)|magistrad|\bjudge\b", {
        "outfit": "robe", "cloth": "#2f2b3a", "extras": ["scarf"], "scarf": "#f0eef4",
        "hair_color": "#dcd8e0", "weapon": "hammer"}),
    (r"mimico (?:de )?(?:rua|frances|teatro)|\bmime\b", {
        "outfit": "shirt", "headgear": "beanie", "hat": "#2f2b3a", "cloth": "#f0eef4",
        "stripe": "#2f2b3a", "pants": "#2f2b3a", "skin": "#f6f0ec", "gloves": "#f4f1ea",
        "extras": ["stripes"], "weapon": "none"}),
    (r"capoeirist", {"outfit": "bare", "pants": "#f0eee8", "skin": "#a8683f",
                      "hair_color": "#2a2030", "weapon": "none"}),
    (r"sorveteir|ice cream (?:man|seller)", {
        "outfit": "shirt", "headgear": "cap", "hat": "#f08aa8", "cloth": "#f4f1f4",
        "extras": ["apron"], "off_hand": "ice_cream", "weapon": "none"}),
    (r"alienigena|extraterrestre|\bets?\b|marcian[oa]|\balien", {
        "face": "alien", "outfit": "shirt", "skin": "#7cc46a", "eye": "#1f1a2b", "cloth": "#6a5f8c"}),
    (r"\brobos?\b|\brobots?\b|androide|\bandroid\b", {
        "face": "robot", "headgear": "none", "weapon": "none"}),
    (r"gargula|gargoyle", {
        "outfit": "bare", "headgear": "horns", "wings": "bat", "tail": True, "hair": "none",
        "weapon": "none", "pointy_ears": True, "bulk": 1.35, "skin": "#8b8f9f", "wing": "#6c7082",
        "pants": "#6c7082", "eye": "#ffb03a"}),
    (r"\bmumia|\bmummy", {
        "outfit": "bare", "extras": ["stripes"], "hair": "none", "weapon": "none", "skin": "#d8cda9",
        "eye": "#c33025", "pants": "#bfb28a"}),
    (r"espantalho|scarecrow", {
        "headgear": "straw_hat", "outfit": "overalls", "hair": "spiky", "skin": "#d9b45c",
        "hair_color": "#e3c462", "cloth": "#6b5a86", "inner": "#a8523c", "eye": "#2a1f2b"}),
    (r"palhac|\bclown", {
        "outfit": "overalls", "hair": "afro", "hair_color": "#e0462f", "skin": "#f4ece6",
        "inner": "#f2c43a",
        "cloth": "#3f74bd", "gloves": "#f4f1ea", "extras": ["stripes"], "weapon": "none"}),
    (r"\bindi[oa]\b|indigena|\bcacique|\bpaje\b|\bcocar|native chief", {
        "outfit": "bare", "headgear": "feathers", "hair": "long", "hair_color": "#2a2030",
        "skin": "#b3714c", "pants": "#c8402f", "weapon": "spear"}),
    (r"\bgueixa|geisha", {
        "outfit": "robe", "cloth": "#b83250", "hair": "bun", "hair_color": "#2a2030", "skin": "#f6e6dc",
        "extras": ["obi"],
        "scarf": "#e8c04a", "weapon": "none"}),
    (r"\bbard[oa]?\b|menestrel|trovador|minstrel|\bmusic[oa]\b|violeir|guitarrist", {
        "outfit": "coat", "weapon": "lute", "cloth": "#5b8a4c", "inner": "#f0e6cf"}),
    (r"sereia|mermaid|\btritao|merman", {
        "outfit": "fishtail", "hair": "long", "pants": "#2f9d8f", "cloth": "#b35a9a", "weapon": "none"}),
    (r"centaur", {"outfit": "bare", "weapon": "spear"}),
    (r"bailarin|ballerina", {
        "outfit": "swimsuit", "hair": "bun", "cloth": "#f0a8c4", "extras": ["tutu"], "weapon": "none"}),
    (r"valquiria|valkyrie", {
        "outfit": "armor", "headgear": "viking_helmet", "hair": "braid", "hair_color": "#e3bd55",
        "weapon": "spear", "off_hand": "shield"}),
    (r"\bsniper|atirador", {"weapon": "rifle", "cloth": "#5d6b45", "hat": "#4d5640",
                            "pants": "#3f4636"}),
    (r"lenhador|lumberjack|woodcutter", {
        "outfit": "shirt", "weapon": "axe", "cloth": "#b23a36", "extras": ["stripes"],
        "stripe": "#4b2030",         "pants": "#3f5578"}),
    (r"motoqueir|motociclista|biker", {
        "outfit": "coat", "cloth": "#34323f", "pants": "#3c4a6b", "inner": "#eeeaf0"}),
    (r"super.?hero[i]?|superhero", {"outfit": "gi", "weapon": "none"}),
    (r"(?:\bavo|\bvovo) senhora|\bvovozinha|grandma|granny", {
        "outfit": "dress", "hair": "bun", "cloth": "#8a5f9c", "extras": ["glasses", "shawl"],
        "scarf": "#e8d8c0", "weapon": "none"}),
    (r"\bavo\b|\bvovo\b|grandpa", {"extras": ["glasses"], "weapon": "none"}),
    (r"piloto|motorista de corrida|race(?:r| driver)", {
        "headgear": "space_helmet", "outfit": "shirt", "armor": "#c23b33", "visor": "#2c3550",
        "cloth": "#c23b33", "pants": "#c23b33", "weapon": "none"}),
    (r"motorista|taxista|\bdriver|carteir[oa]|entregador", {
        "headgear": "cap", "outfit": "shirt", "cloth": "#e6c23c", "pants": "#34323f", "hat": "#34323f",
        "weapon": "none"}),
    (r"construtor|pedreir[oa]|engenheir[oa](?! de guerra)|\boperari[oa]|builder|construction", {
        "headgear": "helmet", "outfit": "overalls", "armor": "#edb92e", "inner": "#d9722e",
        "cloth": "#3f5578", "weapon": "hammer"}),
    (r"apicultor|beekeeper", {
        "headgear": "straw_hat", "outfit": "coat", "cloth": "#ece6d2", "pants": "#ece6d2",
        "inner": "#ece6d2", "gloves": "#8a6a45", "extras": ["veil"], "weapon": "none"}),
    (r"\bpastor(?:a|es)?\b|criador[a]? de|shepherd", {
        "headgear": "straw_hat", "outfit": "tunic", "cloth": "#8a7a5a", "weapon": "staff"}),
    (r"esquimo|\binuit|eskimo", {
        "headgear": "hood", "outfit": "coat", "hat": "#e9e1d2", "cloth": "#8a6a4e", "pants": "#5c4636",
        "gloves": "#e9e1d2", "weapon": "spear"}),
    (r"\bfarao|cleopatra|pharaoh|egipci[oa]", {
        "headgear": "hood", "outfit": "bare", "hat": "#e2b23c", "skin": "#b3774c", "pants": "#f0ead8",
        "weapon": "scepter"}),
    (r"skatista|skater", {"outfit": "shirt", "headgear": "beanie", "weapon": "none",
                            "pants": "#4a5a80"}),
    (r"patinador|\bginasta|figure skater|gymnast", {
        "outfit": "skirt", "hair": "bun", "cloth": "#6fa8dc", "pants": "#a9cdf0", "weapon": "none"}),
    (r"\bcrianca|\bbebe\b|\bkid\b|\bchild", {"outfit": "shirt", "weapon": "none"}),
    (r"\bfadas?\b|\bfairy", {"outfit": "dress", "hair": "long", "cloth": "#8fcf7a"}),
    (r"\bnoivas?\b|\bbride", {
        "outfit": "dress", "headgear": "hood", "hat": "#f4f1f4", "cloth": "#f4f1f4", "hair": "long",
        "weapon": "none", "off_hand": "flowers"}),
    (r"\bnoivos?\b|\bgroom\b", {
        "outfit": "coat", "cloth": "#34323f", "pants": "#34323f", "inner": "#eeeaf0", "extras": ["tie"],
        "weapon": "none"}),
    (r"papai noel|santa claus|\bnoel\b", {
        "outfit": "coat", "headgear": "beanie", "hat": "#c8323a", "cloth": "#c8323a", "pants": "#c8323a",
        "inner": "#f0eef4", "hair_color": "#f0eef4", "gloves": "#f0eef4", "belly": 0.8, "bulk": 1.25,
        "weapon": "none", "off_hand": "sack", "beard": True}),
    (r"\bswat\b", {
        "outfit": "shirt", "headgear": "helmet", "cloth": "#34384a", "pants": "#2a2d3c",
        "armor": "#3b4054", "gloves": "#2a2d3c", "weapon": "rifle"}),
    (r"terrorist|assaltante|bandid[oa]|robber|bandit", {
        "outfit": "shirt", "extras": ["mask"], "cloth": "#4a4550", "pants": "#34323f",
        "mask": "#34323f"}),
    (r"escoteir[oa]|\bscout\b", {
        "outfit": "shirt", "headgear": "cowboy_hat", "extras": ["scarf"], "cloth": "#b59a63",
        "hat": "#7d6a3f", "pants": "#6b5a3a", "scarf": "#c23b33", "weapon": "none"}),
    (r"ciclista|cyclist", {
        "outfit": "shirt", "headgear": "helmet", "cloth": "#e0b52e", "pants": "#34323f",
        "armor": "#e9e6ee",
        "weapon": "none"}),
    (r"golfista|golfer", {
        "outfit": "shirt", "headgear": "cap", "hat": "#eeeaf0", "cloth": "#5fa8d0", "pants": "#e4ddcb",
        "gloves": "#eeeaf0", "weapon": "golf_club"}),
    (r"leiteir[oa]|milk ?maid", {
        "outfit": "dress", "headgear": "bandana", "hat": "#f0eef4", "cloth": "#6f9ccc",
        "extras": ["apron"], "off_hand": "bucket", "weapon": "none"}),
    (r"tratorista", {"outfit": "overalls", "headgear": "cap", "cloth": "#4a68a8", "hat": "#4f8a46",
                     "weapon": "none"}),
    (r"trabalhador|worker\b", {"outfit": "overalls", "headgear": "bandana", "cloth": "#7a6248",
                              "hat": "#c2a05a"}),
    (r"vendedor[a]? de pocoes|alquimista|alchemist|potion seller", {
        "outfit": "coat", "headgear": "goggles", "cloth": "#5d7d52", "off_hand": "potion",
        "weapon": "none"}),
    (r"vendedor|feirante|shopkeeper", {
        "outfit": "tunic", "extras": ["apron"], "cloth": "#a8623c", "weapon": "none"}),
    (r"dancarin[oa]|\bdancer", {
        "outfit": "dress", "hair": "ponytail", "cloth": "#c2417a", "extras": ["mask"], "mask": "#f0c8dc",
        "weapon": "none"}),
    (r"mulher das cavernas|homem das cavernas|cavernicola|cave ?(?:wo)?man", {
        "outfit": "tunic", "hair": "spiky", "weapon": "club", "cloth": "#b5803f",
        "pants": "#7a5230"}),
    (r"esgrimist|\bfencer", {
        "outfit": "gi", "headgear": "space_helmet", "cloth": "#eeecf2", "pants": "#e2dfe8",
        "armor": "#e9e6ee", "visor": "#5a5f74", "weapon": "sword"}),
    (r"esquiador|snowboard|\bskier", {
        "outfit": "coat", "headgear": "beanie", "extras": ["scarf"], "cloth": "#d8483c",
        "inner": "#eeeaf0", "hat": "#3f74bd", "scarf": "#f0c23a", "pants": "#34405e", "weapon": "none"}),
    (r"padeir[oa]|confeiteir[oa]|\bbaker", {
        "outfit": "shirt", "headgear": "chef_hat", "extras": ["apron"], "cloth": "#d9b184",
        "off_hand": "bread", "weapon": "none"}),
    (r"mergulhador|scuba|\bdiver\b", {
        "outfit": "shirt", "headgear": "goggles", "cloth": "#2c3550", "pants": "#2c3550",
        "gloves": "#2c3550", "leather": "#e0b52e", "boots": "#e0b52e",
        "extras": ["fins", "air_tank"], "weapon": "none"}),
    (r"\bhacker", {
        "outfit": "coat", "headgear": "hood", "extras": ["glasses"], "cloth": "#34384a",
        "hat": "#2b2e3e",
        "inner": "#4fbf6a", "off_hand": "notebook", "weapon": "none"}),
    (r"sucub[oa]|incubo|succubus", {
        "outfit": "dress", "headgear": "horns", "wings": "bat", "tail": True, "hair": "long",
        "hair_color": "#3a2038", "cloth": "#5a2446", "wing": "#8c2f4a", "skin": "#e0a0a8",
        "weapon": "none"}),
    (r"\bternos?\b|smoking|\bpalet|tuxedo|\bsuit\b", {
        "outfit": "coat", "cloth": "#343c5c", "pants": "#343c5c", "inner": "#eeeaf0"}),
    (r"\bmedusa|gorgona|gorgon\b", {
        "outfit": "dress", "hair": "snakes", "hair_color": "#4f9a4a", "skin": "#b9d69a",
        "cloth": "#7a4a9c", "eye": "#c33025", "weapon": "none"}),
    (r"ciclopes?|cyclops", {
        "face": "cyclops", "outfit": "bare", "hair": "none", "weapon": "club", "bulk": 1.5,
        "height": 1.12, "skin": "#7f8fb8", "pants": "#6a4a34"}),
    (r"sem cabeca|headless", {"extras": ["headless"]}),
    (r"mendig|\bbeggar|sem.teto", {"outfit": "coat", "cloth": "#7a6a55", "pants": "#5a5048",
                                  "weapon": "none", "beard": True}),
    (r"ciborgue|cyborg", {"headgear": "none", "hair": "short", "extras": ["cyborg"]}),
    (r"\bvaqueir", {
        "headgear": "cowboy_hat", "outfit": "shirt", "hat": "#7a5230", "cloth": "#a8623c",
        "weapon": "none"}),
    (r"astronaut|cosmonaut", {"headgear": "space_helmet"}),
    (r"policia|\bpolice|\bguarda (?:de transito|municipal)|delegad[oa]", {
        "headgear": "police_cap", "outfit": "shirt", "cloth": "#3f5f9e", "pants": "#2c3350",
        "hat": "#2c3f73", "weapon": "pistol"}),
    (r"bombeir|firefighter", {
        "headgear": "helmet", "outfit": "coat", "cloth": "#c9a13a", "pants": "#3a3640",
        "armor": "#c23b33", "weapon": "axe", "inner": "#3a3640"}),
    (r"enfermeir|\bnurse", {
        "headgear": "nurse_cap", "outfit": "dress", "cloth": "#eef0f4", "weapon": "none"}),
    (r"agente secret|\bespia|\bespiao|secret agent|\bspy\b|mafios|empresari|executiv|detetive", {
        "outfit": "coat", "cloth": "#34323f", "pants": "#34323f", "inner": "#eeeaf0", "extras": ["tie"],
        "weapon": "pistol"}),
    (r"\bpadre|\bpriest|\bfrade|\bmonge|\bmonk|sacerdot|\bcleri", {
        "outfit": "robe", "cloth": "#4b4252", "weapon": "none", "hair": "short"}),
    (r"\bfreira|\bnun\b", {
        "outfit": "robe", "cloth": "#34323f", "headgear": "hood", "hat": "#34323f", "weapon": "none"}),
    (r"druid|xama|\bshaman", {
        "outfit": "robe", "cloth": "#5b7a45", "headgear": "antlers", "weapon": "staff",
        "glow": "#9be36b"}),
    (r"gladiador|gladiator", {
        "outfit": "bare", "headgear": "helmet", "weapon": "sword", "off_hand": "shield", "bulk": 1.25,
        "armor": "#c59a4a", "pants": "#8c4a34"}),
    (r"roman[oa]\b|legionari|centuria|espartan|\bspartan|\broman\b", {
        "outfit": "armor", "headgear": "helmet", "weapon": "spear", "off_hand": "shield", "cape": True,
        "armor": "#c59a4a", "shield": "#a8323c"}),
    (r"lanceir|spearman|piqueir", {"weapon": "spear"}),
    (r"catapulteir|artilheir|engenheir[oa] de guerra", {"weapon": "hammer", "cloth": "#7d6a4e"}),
    (r"pescador|fisher", {
        "headgear": "straw_hat", "outfit": "overalls", "cloth": "#4f6d86", "weapon": "fishing_rod"}),
    (r"jardineir[oa]|gardener", {
        "headgear": "straw_hat", "outfit": "overalls", "cloth": "#5b8a4c", "weapon": "watering_can"}),
    (r"goleir|goalkeeper", {"gloves": "#e9e4d8"}),
    (r"\btenista|tennis player", {"outfit": "skirt", "cloth": "#eeeaf0", "pants": "#eeeaf0",
                                  "headgear": "cap", "hat": "#eeeaf0", "weapon": "racket"}),
    (r"nadadora|surfista (?:mulher|menina)|(?:mulher|menina|moca|garota) surfista|"
     r"female (?:swimmer|surfer)", {
        "outfit": "swimsuit", "cloth": "#c23b3b", "weapon": "none", "hair": "bun"}),
    (r"nadador|swimmer|surfista|surfer|salva.vidas|lifeguard", {
        "outfit": "bare", "pants": "#c23b3b", "weapon": "none", "hair": "short"}),
    (r"\bjuiz|arbitr[oa]|referee", {
        "outfit": "shirt", "cloth": "#34323f", "pants": "#34323f",
        "extras": ["stripes"], "weapon": "none"}),
    (r"garcom|garconete|waiter|waitress|mordomo|butler", {
        "outfit": "coat", "cloth": "#34323f", "pants": "#34323f", "inner": "#eeeaf0",
        "extras": ["tie"], "off_hand": "tray", "weapon": "none"}),
    (r"professor|teacher|estudante|student|alun[oa]\b", {"outfit": "shirt", "weapon": "none"}),
    (r"\bbrux|\bwitch", {"hair": "long"}),
    (r"(?:soldad\w*|guerrilheir\w*|soldier).*"
     r"(?:camufl|metralh|\brifle|fuzil|granada|mascara de gas|moderno|gun|lanca.chamas|bazuca|bazooka)",
     {
        "outfit": "shirt", "headgear": "helmet", "weapon": "rifle", "cloth": "#5d6b45",
        "pants": "#4d5640", "armor": "#56633f"}),
    (r"cacador|\bhunter", {"cloth": "#6d7450"}),
    (r"cowboy|cauboi|pistoleir|gunslinger|xerife|sheriff", {"headgear": "cowboy_hat"}),
    (r"capita(?:o|a) pirata|pirate captain|capitan pirata", {
        "headgear": "pirate_hat", "outfit": "coat", "hat": "#2f2d3d"}),
    (r"pirata|pirate", {"headgear": "bandana"}),
    (r"samurai|\bronin", {"weapon": "katana"}),
    (r"viking", {"headgear": "viking_helmet"}),
    (r"chefe? de cozinha|cozinheir[oa]|\bcook\b", {
        "headgear": "chef_hat", "outfit": "coat", "cloth": "#eeeaf0", "weapon": "none"}),
    (r"medic[oa]|doutor[oa]?|cientista|doctor|scientist", {
        "outfit": "coat", "cloth": "#eef0f4", "inner": "#7fb2cf", "weapon": "none"}),
    (r"fazendeir|farmer|agricultor", {"outfit": "overalls", "cloth": "#4a68a8"}),
    (r"mecanic[oa]|mechanic|engenheir[oa]|engineer|inventor", {
        "outfit": "overalls", "headgear": "goggles", "cloth": "#6d5f7c", "weapon": "hammer"}),
    (r"princesa|princess|rainha|queen", {"outfit": "dress", "hair": "long"}),
    (r"vampir[oa]|vampire", {
        "outfit": "coat", "cape": True, "skin": "#d8d2de", "hair": "short", "hair_color": "#2a2433",
        "eye": "#d8322f", "cloth": "#2f2b3a", "inner": "#a8323c", "cape_color": "#8c1f34"}),
    (r"\banj[oa]s?\b|\bangel", {
        "wings": "feather", "wing": "#f2f0f6", "outfit": "robe", "cloth": "#eeeaf4", "weapon": "sword"}),
    (r"\bfadas?\b|\bfairy", {"wings": "butterfly", "wing": "#a9e6f0", "outfit": "dress", "height": 0.8,
                             "pointy_ears": True}),
    (r"ninja", {"extras": ["mask"], "weapon": "katana"}),
    (r"ceifador|\breaper|\bmorte com\b", {
        "skeletal": True, "outfit": "robe", "headgear": "hood", "hair": "none", "weapon": "scythe",
        "cloth": "#2f2b3a", "hat": "#262331", "skin": "#e2ddc8", "eye": "#d8412f"}),
    (r"\bsumo", {"hair": "topknot", "outfit": "bare", "hair_color": "#2a2433", "weapon": "none"}),
    (r"\borc|\bogro|\bogre|troll", {"belly": 0.5}),
]
HAIR = [
    (r"moican|mohawk", "mohawk"), (r"black[ -]?power|\bafro\b", "afro"),
    (r"\bcoque (?!de samurai)|\bcoque$|hair bun", "bun"),
    (r"coque de samurai|topknot|chonmage", "topknot"),
    (r"maria[ -]?chiquinha|chiquinhas|twin ?tails|pigtails|dois rabos", "twintails"),
    (r"\btrancas?\b|\bbraids?\b", "braid"),
]
HATS = [
    (r"\bcartolas?\b|\btop hat", "top_hat"),
    (r"\bpirata\b.*\bchapeu(?! d[eao])|chapeu (?:de |do )?capitao|pirate.*\bhat\b", "pirate_hat"),
    (r"\b(?:samurai|ronin)\b.*\b(?:armadura|elmo|capacete|armou?r|helmet)", "kabuto"),
    (r"(?:elmo|capacete) (?:\w+ )?(?:com|de) chifres?|\b(?:viking|barbar[oa])\b.*\b(?:elmo|capacete)|"
     r"horned helmet", "viking_helmet"),
    (r"\bgorro|\btouca|beanie", "beanie"),
    (r"\bcocar\b|penacho|feather headdress", "feathers"),
    (r"chapeu (?:de )?(?:detetive|feltro)|fedora", "cowboy_hat"),
    (r"capacete (?:de )?(?:astronauta|espacial)|space helmet", "space_helmet"),
    (r"\bquepe|chapeu de policia|police (?:cap|hat)", "police_cap"),
    (r"chifres de (?:veado|cervo|alce)|galhada|antlers", "antlers"),
    (r"\bviseira|\bvisor cap", "cap"),
    (r"chapeu de (?:cowboy|vaqueiro)|cowboy hat", "cowboy_hat"),
    (r"chapeu de pirata|pirate hat|tricorn", "pirate_hat"), (r"\bbandana", "bandana"),
    (r"\bkabuto|(?:elmo|capacete) (?:de )?samurai", "kabuto"),
    (r"(?:elmo|capacete) (?:de )?viking|viking helmet", "viking_helmet"),
    (r"chapeu de (?:cozinheir\w+|chef)|chef hat", "chef_hat"),
    (r"oculos de (?:aviador|protecao)|goggles", "goggles"),
]
WEAPONS = [
    (r"\b(?:com|e|with|de) (?:uma |sua |a )?bestas?\b(?! d)|balestr|crossbow|besteir", "crossbow"),
    (r"bracos? (?:de |com |em )?lamina|laminas? n(?:o|os) bracos?|blade arms?|arm blades?", "arm_blade"),
    (r"\bchicotes?\b|\b(?:bull)?whips?\b", "whip"),
    (r"\bestilingues?\b|atiradeira|sling ?shot", "slingshot"),
    (r"\brolos? de (?:massa|macarrao|pastel)|rolling pin", "rolling_pin"),
    (r"\barpao\b|\barpoes\b|harpoon", "spear"),
    (r"canhao (?:de |no (?:lugar do )?)braco|braco.?canhao|braco de canhao|arm cannon", "arm_cannon"),
    (r"\bnunchakus?\b|\bnunchacos?\b|nunchucks?", "nunchaku"),
    (r"\bfrigideiras?\b|frying pan", "frying_pan"),
    (r"mangueiras?|fire ?hose|\bhose\b", "hose"), (r"taco de hoquei|hockey stick", "hockey_stick"),
    (r"(?:clerig|paladin|cavaleir|guerreir|sacerdot)\w* .*\bmaca\b", "mace"),
    (r"\bbazuca|bazooka|lanca.?(?:foguetes?|misseis|granadas?)|rocket launcher", "bazooka"),
    (r"moto ?ss?erra|chain ?saw", "chainsaw"), (r"\balabardas?\b|halberd", "halberd"),
    (r"\bbast(?:ao|oes)\b(?! de (?:beisebol|baseball))|\bbo staff", "staff"),
    (r"lanca.?chamas|flame ?thrower", "flamethrower"), (r"\braquetes?\b|\bracket\b", "racket"),
    (r"alaude|violao|\bviola\b|guitarra|\blute\b|guitar", "lute"), (r"\bcutelo|cleaver", "axe"),
    (r"(?:espada|sabre) (?:de )?(?:laser|luz|energia)|light ?saber|laser sword", "laser_sword"),
    (r"arma (?:de )?laser|laser gun|ray ?gun|\bblaster", "pistol"),
    (r"\bespingarda|escopeta|metralhadora", "rifle"), (r"\bcetro|sceptre|scepter", "scepter"),
    (r"vassoura|\bbroom", "broom"), (r"\benxada|\bhoe\b", "hoe"),
    (r"vara de pesca\w*|fishing rod", "fishing_rod"), (r"\bregador|watering can", "watering_can"),
    (r"\bfacao|machete", "sword"),
    (r"katana", "katana"),
    (r"espadao|espada (?:gigante|enorme|grande|de duas maos)|montante|greatsword|"
     r"(?:big|giant|huge) sword", "greatsword"),
    (r"\bfoice|scythe", "scythe"), (r"\bmaca (?:de guerra|com|de ferro)|\bmace\b", "mace"),
    (r"tridente|trident", "trident"), (r"porrete|\btacape|\bclava|\bclub\b", "club"),
    (r"\btacos? de golfe|golf club", "golf_club"), (r"cassetetes?|\bbaton\b", "club"),
    (r"\btacos?\b|baseball bat|bastao de (?:beisebol|baseball)", "bat"),
    (r"\bcanos?\b|(?:lead|iron) pipe", "pipe"),
    (r"\bchaves? (?:inglesas?|grifo|de cano)|\bwrench", "wrench"),
    (r"\bpes? de cabra|crowbar", "crowbar"), (r"\bgarrafas?\b|\bbottle", "bottle"),
]
OUTFITS = [
    (_KIMONO, "robe"),
    (r"vestido|\bdress\b", "dress"), (r"\bsaia|\bskirt", "skirt"),
    (r"\bsunga|sem camisa|shirtless", "bare"),
    (r"\bregatas?\b|camis\w+ sem mangas?|tank ?top|sleeveless", "tank_top"),
    (r"\bbiquini|\bmaio\b|roupa de banho|swimsuit", "swimsuit"),
    (r"jaleco|casaco|sobretudo|\bterno|smoking|\bpalet|blazer|jaqueta|\bcoat\b|jacket|lab coat", "coat"),
    (r"macacao|jardineira|overalls", "overalls"),
    (r"\bbermudas?\b|\bshorts\b|\bde short\b|\bcalcao\b", "shirt"),
]
SHOWN = [  # things that the arm holds up, so that they are seen
    (r"\bnotebook|\blaptop", "notebook"), (r"\bsinos?\b|\bsinetas?\b|\bbells?\b", "bell"),
    (r"bengala|walking (?:stick|cane)", "cane"), (r"\bcoleira|na guia\b|walking (?:a|the) dog", "dog"),
    (r"\bviolinos?\b|\brabeca|\bviolin\b|\bfiddle", "violin"),
    (r"\bsanfonas?\b|acordeao|accordion", "accordion"), (r"\bpirulitos?\b|lollipop", "lollipop"),
    (r"\bpizzas?\b", "pizza"), (r"\bcenouras?\b|\bcarrots?\b", "carrot"),
    (r"\btesouras?\b|scissors", "scissors"),
    (r"\bbatuta\b", "wand"),
    (r"sombrinha|umbrella|parasol", "umbrella"), (r"\bbal(?:ao|oes)\b|\bballoons?\b", "balloon"),
    (r"\bpipas?\b|\bpapagaio de papel|\bkite", "kite"), (r"\bbandeiras?\b|\bflag\b|estandarte", "flag"),
    (r"\bbandejas?\b|\btray\b", "tray"), (r"\blupas?\b|magnifying glass", "magnifier"),
    (r"\bcameras?\b|maquina fotografica|filmadora", "camera"),
    (r"\bpinc(?:el|eis)\b|paleta de (?:cores|tintas?)|paint ?brush", "paintbrush"),
    (r"\bpa(?:o|es)\b|baguete|\bbread|\bloaf", "bread"), (r"\bseringas?\b|syringe", "syringe"),
    (r"\bharpas?\b|\bharp\b", "harp"), (r"\bmicrofones?\b|microphone", "microphone"),
    (r"\bcelular(?:es)?\b|\bsmart ?phone|\bphone\b", "phone"),
    (r"\bsorvetes?\b|\bpicoles?\b|ice cream", "ice_cream"), (r"\btambor(?:es)?\b|\bdrums?\b", "drum"),
    (r"\b(?:com|segurando|with) (?:um |a )?(?:presente|gift)\b|caixa de presente", "gift"),
    (r"\b(?:com|segurando|with) (?:uma? |a )?(?:galinha|galo|chicken|hen)\b", "hen"),
    (r"bola de futebol americano", "football"),
    (r"chimarrao|\bcuia\b", "gourd"), (r"\bvoleibol|\bvolei\b|volleyball", "volleyball"),
    (r"\b(?:com|segurando|with) (?:um |a )?(?:peixe|fish)\b", "fish"),
]
HELD = [
    (r"\b(?:com|e|de|with|um|a) gancho\b(?! de (?:direita|esquerda))|\bhook (?:hand|for a hand)",
     "hook"),
    *SHOWN,
    (r"escudos? (?:balistic|antimotim|tatic|transparent|de choque)\w*|riot shield", "riot_shield"),
    (r"\b(?:com|e|with|and) (?:uma |a )?(?:rede|net)\b", "net"),
    (r"\bfrascos?\b|tubo de ensaio|\bflask", "potion"), (r"\bbolsas?\b|\bpasta\b|handbag", "case"),
    (r"lanterna|lampiao|lantern|flashlight", "lantern"), (r"\bcesta|\bbasket\b", "basket"),
    (r"ursinho|urso de pelucia|teddy", "teddy"), (r"\bflores\b|\bbuque|\bflowers|bouquet", "flowers"),
    (r"\bsac[oa]s?\b|\bsacola|money ?bag|\bsack\b", "sack"),
    (r"\bbaldes?\b|\bbucket", "bucket"), (r"\bpoc(?:ao|oes)\b|\bpotions?\b", "potion"),
    (r"\bgranadas?\b|\bgrenade", "grenade"),
    (r"\b(?:com|with) (?:um|uma|a )? ?(?:caveira|skull)\b|caveira na mao", "skull"),
    (r"\bcanecas?\b|\bmug\b|\btankard", "mug"),
    (r"\bmaletas?\b|kit medico|briefcase|med ?kit", "case"),
    (r"bola.*\bbasquete|basquete.*\bbola\b|\bbasketball\b(?! player)", "basketball"),
    (r"\bbola\b(?! de (?:fogo|cristal|gelo|energia|neve))|\bball\b", "ball"),
    (r"\bprancha|surfboard", "surfboard"),
]
EXTRAS = [
    (r"\bveu (?:de apicultor\w*)|bee veil", "veil"),
    (r"mochila (?:a |de |com )?(?:jato|foguetes?)|propulsor nas costas|jet ?pack", "jetpack"),
    (r"cilindros?(?: de (?:ar|oxigenio))?\b|tanque de (?:ar|oxigenio)|(?:air|oxygen) tank", "air_tank"),
    (r"ghillie|roupa de folhas|camuflad[oa] (?:de|com) folhas", "ghillie"),
    (r"(?:meio|metade) (?:robo|maquina)|rosto (?:metade )?(?:de metal|metalico)|half (?:robot|machine)",
     "cyborg"),
    (r"(?:cajado|bastao) (?:de|com) (?:caveira|cranio|osso)|skull staff", "skull_staff"),
    (r"capa (?:\w+ )?(?:rasgad|esfarrapad|velha)\w*|"
     r"(?:torn|ragged|tattered) (?:cape|cloak)", "torn_cape"),
    (r"(?:camisa|camiseta|blusa|roupas?|vestes?|vestido|casaco|trapos?)(?: \w+)? "
     r"(?:rasgad|esfarrapad)\w*|"
     r"maltrapilh|(?:torn|ragged|tattered) (?:shirt|clothes|dress|coat)|\bzumbi|\bzombie", "torn"),
    (r"engatinha|\bcrawl", "crawl"),
    (_KIMONO, "obi"), (r"\bxales?\b|\bshawl", "shawl"), (r"\bmuletas?\b|crutch", "crutches"),
    (r"\btutu\b", "tutu"),
    (r"\bbermudas?\b|\bshorts\b|\bde short\b|\bcalcao\b", "shorts"),
    (r"\bchinelos?\b|\bsandalias?\b|\bsandals?\b|flip.?flops?", "sandals"),
    (r"papagaio(?! de papel)|\barara\b|parrot", "parrot"),
    (r"\bcachimbo|smoking pipe", "pipe"),
    (r"pes? de pato|nadadeiras|\bflippers\b|swim ?fins", "fins"),
    (r"uma perna so|de uma so perna|one.legged", "one_leg"),
    (r"perna de pau|peg.?leg|wooden leg", "peg_leg"),
    (r"sem (?:um )?braco|de um braco so|maneta\b|one.armed", "one_arm"),
    (r"\bfones?\b|head ?phones?|headset", "headphones"),
    (r"mascara (?:de )?gas|gas mask", "gas_mask"), (r"\bgravata|\btie\b", "tie"),
    (r"\bavental|\bapron", "apron"), (r"\blistr|\bstriped?", "stripes"),
    (r"\boculos\b(?! de (?:aviador|protecao))|\bglasses", "glasses"),
    (r"tapa[ -]?olho|eye ?patch", "eyepatch"), (r"\bmascara(?! (?:de )?gas)|(?<!gas )\bmask", "mask"),
    (r"cachecol|\bscarf|echarpe", "scarf"),
]
BODIES: list[tuple[str, Changes]] = [
    (r"gravida|\bgestante|pregnant", {"belly": 0.62}),
    (r"\bchefao|\bchefe\b(?! de cozinha)|\bboss\b", {"bulk": 1.35, "height": 1.15}),
    (r"\bgord[oa]|gordinh|barrigud|\bfat\b|chubby|\bsumo", {"belly": 0.9, "bulk": 1.35}),
    (r"muscul|\bfortao|\bforte\b|bombad|muscular|\bbuff\b", {"bulk": 1.5}),
    (r"\bmagr[oa]|magricela|\bthin\b|\bskinny\b", {"bulk": 0.72}),
    (r"\bgigantes?\b|\bgiant\b|\benorme\b", {"bulk": 1.5, "height": 1.18}),
    (r"\bbaixinh|\bshort (?:man|woman)", {"height": 0.82}),
]
_THINGS = (r"espada|machado|martelo|escudo|foice|asa|chapeu|arco|lanca|porrete|clava|maca|cajado|"
           r"tridente|taco|cano|garrafa|sword|axe|hammer|shield|scythe|wing|hat|bow|"
           r"spear|club|mace|staff|trident")
# An animal that has a trade or a weapon stands like a person: "raposa ninja", "gato com espada".
_ANIMALS = [
    (r"raposas?|fox", "wolf", {
        "skin": "#d9743a", "hair": "#a84f26", "belly": "#f2dcc0", "eye": "#3a2a24"}),
    (r"lob[oa]s?|wolf", "wolf", {
        "skin": "#6c6f82", "hair": "#4b4d60", "belly": "#b9b4b4", "eye": "#f0c23a"}),
    (r"cachorr[oa]s?|cao|dog", "wolf", {"skin": "#b98a5a", "hair": "#7d5636", "belly": "#ecd9bb"}),
    (r"gat[oa]s?|cat", "cat", {
        "skin": "#d98f4a", "hair": "#a8622f", "belly": "#f2dcc0", "eye": "#3f8f4a"}),
    (r"le(?:ao|oa)|lion(?:ess)?", "lion", {
        "skin": "#d99f52", "hair": "#8a4a26", "belly": "#f3dcb4", "eye": "#241c33"}),
    (r"tigres?|tigresa|tiger|tigress", "tiger", {
        "skin": "#e58a34", "hair": "#3a2a30", "belly": "#f7ead6", "eye": "#3f8f4a"}),
    (r"oncas?|leopardo|guepardo|jaguar|leopard|cheetah", "jaguar", {
        "skin": "#dfa84a", "hair": "#4a2f2a", "belly": "#f7ead6", "eye": "#3f8f4a"}),
    (r"panteras?|panther", "cat", {
        "skin": "#3f3a52", "hair": "#2a2638", "belly": "#6b6480", "eye": "#e8c33a"}),
    (r"urs[oa]|bear", "bear", {
        "skin": "#7a4f35", "hair": "#4d3026", "belly": "#c79a70", "eye": "#241c33"}),
    (r"coelh[oa]|lebre|rabbit|bunny|hare", "rabbit", {
        "skin": "#d8c8b6", "hair": "#8d7763", "belly": "#f6e4e0", "eye": "#3a2430"}),
    (r"rat[oa]|camundongo|rat|mouse", "mouse", {
        "skin": "#8d8494", "hair": "#5a5063", "belly": "#e8bcb8", "eye": "#241c33"}),
    (r"jacares?|crocodilos?|crocodile|alligator", "crocodile", {
        "skin": "#4b8a4c", "hair": "#2f5f3c", "belly": "#d9d79a", "eye": "#e8b52a"}),
    (r"lagart[oa]|iguana|camaleao|lizard", "lizard", {
        "skin": "#4f9a5a", "hair": "#c9793a", "belly": "#d8d08e", "eye": "#e8b52a"}),
    (r"dragao|dragoes|dragon", "lizard", {
        "skin": "#c9482f", "hair": "#f0d8a0", "belly": "#f2c98a", "eye": "#ffd23a", "wing": "#8c2f3a"}),
    (r"tartarugas?|jabuti|cagado|turtle|tortoise", "turtle", {
        "skin": "#6aa84a", "hair": "#3f7038", "belly": "#d8cf8a", "eye": "#241c33",
        "cape": "#4f7a34", "stripe": "#d8cf8a"}),
    (r"sapos?|ras?|pererecas?|frog|toad", "frog", {
        "skin": "#58a83e", "hair": "#2f6f34", "belly": "#e6e29a", "eye": "#241c33"}),
    (r"porc[oa]s?|javalis?|pig|boar", "pig", {"skin": "#dc9488", "hair": "#7a4a40", "belly": "#f0b6a8"}),
    (r"touros?|bull", "bull", {"skin": "#8a5636", "hair": "#4a2c22", "belly": "#d9b08c"}),
    (r"aguias?|corujas?|corvos?|falc(?:ao|oes)|eagle|owl|crow|hawk", "bird", {
        "skin": "#8a5f3f", "hair": "#e9e2d4", "belly": "#e9dcc2", "eye": "#241c33"}),
]
_TRADE = (r"(?:ninja|samurai|guerreir[oa]|cavaleir[oa]|mag[oa]|brux[oa]|pirata|soldado|"
          r"espadachim|antropomorfic[oa]|humanoide|bombeir[oa]|cozinheir[oa]|astronauta|policial|medic[oa]|"
          r"detetive|gladiador|barbar[oa]|boxeador[a]?|cauboi|anthropomorphic|detective|chef|arqueir[oa]|lad(?:rao|ra)|cowboy|viking|lutadora?|"
          r"ladin[oa]|warrior|knight|wizard|mage|pirate|soldier|archer)")
_COLOUR = r"(?: (?!com\b|sem\b)[a-z]+)?"
_HOLDS = (r"(?:com|de|with) (?:\w+ )?(?:espad|katana|machado|martelo|adaga|lanca|cajado|arco|rifle|"
          r"fuzil|pistola|escudo|foice|taco|tridente|nunchaku|frigideira|chicote|estilingue|cenoura|carrot|whip|slingshot|canhao|luva|armadura|"
          r"capa\b|bota|mochila|oculos|chapeu|cartola|roupa|terno|vestido|gravata|cachecol|"
          r"trident|glove|armou?r|cape|boots|backpack|glasses|hat\b|suit\b|sword|axe|hammer|dagger|spear|staff|bow|gun|shield)")
_MATERIALS = {"cloth", "inner", "skin", "eye", "wing", "hat", "pants", "armor", "glow", "gloves",
              "shield", "trim", "stripe", "visor", "mask", "scarf", "boots"}


def beast(text: str) -> tuple[str, str, Changes, dict[str, str]] | None:
    """An animal head: the text without its words, the face, and what comes with it."""
    for words, face, changes, colours in FACES:
        rest, found = re.subn(rf"\b(?:{words})\b", " guerreiro ", text, count=1)
        if found:
            return rest, face, changes, colours
    for words, face, colours in _ANIMALS:
        rest, found = re.subn(
            rf"^(?:(?:uma?|an?|the|o|a) )?(?:{words})\b(?={_COLOUR} (?:{_TRADE}\b|{_HOLDS}))", "", text)
        if not found:
            rest, found = re.subn(rf"\b(?<!de )({_TRADE}) (?:{words})\b", r"\1", text, count=1)
        if found:
            return rest, face, {
                "tail": face not in ("bird", "frog", "rabbit", "turtle"),
                **({"extras": ["shell"]} if face == "turtle" else {}),
                **({"wings": "bat", "headgear": "horns"} if "wing" in colours else {})}, colours
    return None


def enchantment(text: str) -> str | None:
    """The colour of the power in a weapon."""
    for words, english, colour in ENCHANTED:
        if re.search(rf"\b{_BLADES} (?:gigante |magica )?(?:{words})\b|"
                     rf"\b(?:{english}) {_EN_BLADES}\b", text):
            return colour
    return None


def _first(rules: list[tuple[str, str]], text: str) -> str | None:
    for words, value in rules:
        found = re.search(words, text)
        if found and not re.search(r"\b(?:sem|without|no) (?:\w+ )?$", text[: found.start()]):
            return value
    return None


# Ice, fire and the like give a colour to whoever is made of them or commands them.
ELEMENTS = [
    (r"gelo|neve|ice|frost|snow", "#7fbfe0", "#c9f1ff"), (r"fogo|lava|fire|chamas", "#c9482f",
                                                          "#ffc24a"),
    (r"sombras?|trevas|shadow|darkness", "#3d3550", "#b06bff"), (r"veneno|poison", "#6f9a3c", "#c8ff5a"),
    (r"agua|water|mar|sea", "#3a7fc0", "#8be4ff"), (r"areia|sand|deserto", "#c9a363", "#ffe08a"),
    (r"cristal|crystal", "#8a6fd0", "#e3c9ff"), (r"luz|light", "#e9dfb8", "#fff3b0"),
    (r"floresta|natureza|forest|nature", "#4f8a46", "#b6f07a"),
    (r"raios?|trovao|lightning|thunder", "#5a5fb8", "#fff06a"), (r"ouro|gold", "#d9a63a", "#fff0a8"),
]


def element(text: str) -> tuple[str, str] | None:
    """The main colour and the glow of "mago de gelo" or "golem de lava"."""
    beings = r"(?:mag[oa]|feiticeir[oa]|brux[oa]|golem|dragao|slime|elemental|espirito|serpente|cobra|"\
             r"aranha|demonio|hidra|lobo|rei|rainha|cavaleir[oa]|guerreir[oa]|ninja|samurai|arqueir[oa]|princesa)"
    for words, main, glow in ELEMENTS:
        if re.search(rf"\b{beings} d[eoa]s? (?:{words})\b|"
                     rf"\b(?:{words}) (?:mage|wizard|golem|dragon|witch)\b",
                     text):
            return main, glow
    return None


# Whose very body is the element: skin, hair, and how the hair stands.
_MADE_OF = [
    (r"gelo|ice", "crystal", {
        "skin": "#9fd8f0", "hair": "#e4f8ff", "pants": "#3f7fae", "boots": "#6fb4dc"}),
    (r"fogo|chamas|lava|magma|fire", "flame", {
        "skin": "#d9502c", "hair": "#ff8a2e", "glow": "#ffe06a", "pants": "#6a2430", "boots": "#a83226",
        "eye": "#fff0a0"}),
    (r"agua|water", "long", {
        "skin": "#5ab0e8", "hair": "#a4e4ff", "pants": "#2a62a8", "boots": "#3f88cc"}),
    (r"cristal|crystal", "crystal", {
        "skin": "#b79ae8", "hair": "#efe0ff", "pants": "#5a3f98", "boots": "#8a6fd0"}),
    (r"sombras?|trevas|shadow", "flame", {
        "skin": "#3a3350", "hair": "#2a2440", "glow": "#7a4fd0", "pants": "#241f36", "boots": "#2a2440",
        "eye": "#e0b0ff"}),
    (r"areia|sand", "short", {
        "skin": "#d8b070", "hair": "#b08848", "pants": "#8a6636", "boots": "#b08848"}),
    (r"ouro|gold", "short", {
        "skin": "#e8b83a", "hair": "#c08a24", "pants": "#a87420", "boots": "#c8962a"}),
]


def made_of(text: str) -> tuple[Changes, dict[str, str]] | None:
    """The looks of a man of ice or a girl of fire. A wizard of ice only wears its colours."""
    who = r"(?:home[mn]s?|mulher(?:es)?|menin[oa]|garot[oa]|rapaz|moca|pessoa|gente|humano|humanoide)"
    for words, hair, colours in _MADE_OF:
        if re.search(rf"\b{who}(?: feit[oa])?(?: de |-| )(?:{words})\b|"
                     rf"\b(?:{words})[ -](?:man|woman|boy|girl|person)\b", text):
            return {"outfit": "bare", "hair": hair, "weapon": "none"}, {
                **colours, "gold": colours["pants"]}
    return None


_MOUNTED = re.compile(
    r"\b(?:montad[oa]|cavalgando|voando|riding|mounted)"
    r"(?: (?:em|numa?|n[oa]|on|a|an|um|uma|seu|sua))* (\w+)|\ba cavalo\b")


def unmounted(text: str) -> tuple[str, str]:
    """The text without the animal under the rider, and the word after it, such as its colour."""
    found = _MOUNTED.search(text)
    if not found:
        return text, ""
    word = re.match(r" ?(\w*)", text[found.end():])
    return text[: found.start()] + " " + text[found.end():], word.group(1) if word else ""


def mount(text: str) -> str:
    if re.search(r"ciclista|de bicicleta|andando de bike|na bicicleta|cyclist|on a (?:bike|bicycle)",
                 text):
        return "bicycle"
    if re.search(r"skatista|skater|(?:de|no|num|em um) skate\b|skateboard", text):
        return "skateboard"
    if re.search(r"motoqueir|motociclista|\b(?:de|na|numa) moto(?:cicleta)?\b|biker|on a motorcycle",
                 text):
        return "motorcycle"
    if re.search(r"cadeirante|cadeira de rodas|wheel ?chair", text):
        return "wheelchair"
    if re.search(r"(?:montad[oa]|voando) (?:em|n[oa]|numa?|com) (?:um |uma |seu |sua )?vassoura|"
                 r"vassoura voadora|(?:riding|flying on) a broom", text):
        return "broom"
    if "centaur" in text:
        return "centaur"
    if re.search(r"montad[oa] (?:em|n[oa]) (?:um |uma |seu |sua )?lob|riding a wolf", text):
        return "wolf"
    if re.search(r"montad[oa]|\ba cavalo|cavalgando|cavalaria|riding|on horseback|mounted", text):
        return "horse"
    return "none"


def feminine(text: str) -> bool:
    if re.search(r"\bhome[mn]s?\b|\bmenino|\brapaz|\bgaroto|\bsenhor\b|\bvelho\b|"
                 r"\b(?:man|boy)\b", text):
        return False
    return bool(re.search(
        r"\bmulher|\bmenina|\bmoca|\bgarota|\bsenhora|\bvelhinha|\bwoman|\bgirl|\blady|\bprincesa|"
        r"\brainha|\bfemea|\bfemale|cleopatra|\bamazona|\bbarbara|\bfeminina|\bheroina|\bmedica\b|"
        r"\bmaga\b|\bvampira|\bsoldada|\bladra\b|\belfa\b|\bmecanica\b|\bveterinaria\b|\bgarconete|"
        r"\bempresaria\b|\bsecretaria\b|\bmaluca\b|\bfilha\b|\bgrandma|"
        r"\b\w+(?:eira|dora|tora|esa|ona)\b", text))


_PETS = r"(?:cachorr\w+|cao|lobo|gat\w+|raposa|dog|cat|wolf|fox)"


# Who is black or brown by the skin, and not by the clothes as a black knight or a black ninja is.
_PERSON = (r"home[mn]s?|mulher(?:es)?|menin[oa]|garot[oa]|rapaz|moc[oa]|senhora?|jogadora?|atleta|"
           r"velh[oa]|crianca|lutadora?|boxeadora?|pugilista|capoeirista|karateca|judoca|guerreir[oa]|heroi|"
           r"heroina|campe(?:ao|a)")
_BUILD = (r"musculos[oa]|forte|magr[oa]|gord[oa]|alt[oa]|baix[oa]|baixinh[oa]|careca|jovem|grande|"
          r"gigante|velh[oa]|idos[oa]|brasileir[oa]|american[oa]|barbud[oa]|bonit[oa]|agil|rapid[oa]")


_NOT_BLUE = (r"pret|branc|cinza|clar|escur|azu|verde|vermelh|rosa|marrom|bege|"
             r"black|white|gr[ae]y|blue|red|green")


def jeans(text: str) -> str:
    """Jeans are dark blue, unless the text has another colour for them."""
    return re.sub(r"\b(cal[cç]as?|macac[aã]o|jaquetas?|coletes?|saias?|shorts?|bermudas?) "
                  r"(?:de )?jeans\b"
                  rf"(?! (?:rasgad[oa]s? )?(?:{_NOT_BLUE}))", r"\1 azul escuro", text,
                  flags=re.IGNORECASE)


def skinned(text: str) -> str:
    """A black boxer in the words that give the colour of a skin, and the blue of jeans."""
    text = jeans(text)
    text = re.sub(rf"\b((?:{_PERSON})(?: de (?:basquete|futebol|volei|tenis|boxe))?(?: (?:{_BUILD}))*) "
                  r"(?:negr|afro ?american|african)[oa]s?\b", r"\1 de pele escura", text)
    text = re.sub(rf"\b((?:{_PERSON})(?: (?:{_BUILD}))*) (?:moren|pard)[oa]s?\b",
                  r"\1 de pele morena", text)
    return re.sub(r"\b(?:black|african(?: american)?) "
                  r"(?=(?:man|woman|boy|girl|fighter|boxer|athlete)\b)", "dark skin ", text)


def plain(text: str) -> str:
    """Phrases that should not be read word by word: a raincoat is no cape."""
    text = re.sub(r"\b(cacador[a]?) de (?:vampir|monstr|demoni)\w*", r"\1 noturno", text)
    text = re.sub(r"\b(cacador\w*|matador\w*|hunter|slayer) de (?:vampir|monstr|demoni|dragoe|"
                  r"fantasma|zumbi|lobo|urso|lobisome)\w*",
                  r"\1", text)  # what is hunted is not what is drawn
    text = re.sub(rf"\b(?:com|passeando com|levando) (?:um |uma |o |a |seu |sua )?{_PETS} "
                  r"(?:na|de|pela|com) (?:coleira|guia)\b|\bpasseador[a]? de (?:caes|cachorros)",
                  "com coleira", text)
    text = re.sub(r"^((?:um |o )?magic[oa]\b.*?) com (?:uma )?varinha(?: magica)?", r"\1", text)
    text = re.sub(rf"(?<=\w\w) (?:com|e) (?:um |uma |o |a |seu |sua )?{_PETS}\b", "", text)
    text = re.sub(r"\bduendes? de natal|christmas elf", "elfo verde de gorro vermelho", text)
    text = re.sub(r"\bcadeira de rodas\b|\bwheel ?chair", "cadeirante", text)
    text = re.sub(r"\bcachorr[oa] pastor[a]?\b", "cachorro", text)
    text = re.sub(r"\bcapa (?:de camuflagem|camuflada)", "capa verde escuro", text)
    text = re.sub(r"\bcapa de chuva|\braincoat", "casaco", text)
    text = re.sub(r"\bguarda.?(?:chuva|sol)s?\b", "sombrinha", text)  # nobody who guards
    text = re.sub(r"\bgolfista(.*)\btaco\b(?! de)", r"golfista\1taco de golfe", text)
    text = skinned(text)
    return text


def words() -> list[str]:
    """Every pattern of this module, so that the typo fixer leaves the words that it knows."""
    return [rule[0] for rules in (HAIR, HATS, WEAPONS, HELD, OUTFITS, EXTRAS, PEOPLE, BODIES, FACES)
            for rule in rules]


def said(text: str) -> Changes:
    """What the text asks for in so many words."""
    out: Changes = {}
    for key, rules in (("hair", HAIR), ("headgear", HATS), ("weapon", WEAPONS), ("outfit", OUTFITS)):
        value = _first(rules, text)
        if value:
            out[key] = value
    extras = [value for words, value in EXTRAS if _first([(words, value)], text)]
    if extras:
        out["extras"] = extras
    wings = re.search(r"\basas?\b|\bwings?\b|\balad[oa]", text)
    if wings and not re.search(r"\b(?:sem|without|no) $", text[: wings.start()]):
        out["wings"] = "butterfly" if re.search(r"borboleta|libelula|\bfada|butterfly|fairy", text) \
            else "bat" if re.search(r"morcego|\bbat\b|demoni|demon|diab|dragao|vampir",
                                          text) else "feather"
    # In "espada gigante" the sword is the giant, not the one who holds it.
    body = re.sub(rf"\b(?:{_THINGS})s? (?:muito )?(?:gigante|enorme|forte)s?\b", " ", text)
    body = re.sub(rf"\b(?:giant|huge|enormous) (?:{_THINGS})s?\b", " ", body)
    for words, changes in BODIES:
        if re.search(words, body):
            out.update(changes)
    return out


def usual(text: str) -> tuple[Changes, dict[str, str]]:
    """What one pictures for the kind of person: changes, and colours the text may still replace."""
    out: Changes = {}
    colours: dict[str, str] = {}
    if re.search(r"\bidos[oa]|\bvelh[oa]|\bvelhinh|\bancia|\bvov[oa]|"
                 r"\bavos?\b|\bold (?:man|woman)|elderly", text):
        colours["hair"] = "#d9d6de"
    for words, changes in PEOPLE:
        if re.search(words, text):
            for key, value in changes.items():
                if key in _MATERIALS:
                    colours.setdefault(key, value)
                elif key in ("hair_color", "cape_color"):
                    colours.setdefault(key.removesuffix("_color"), value)
                else:
                    out.setdefault(key, value)
    return out, colours
