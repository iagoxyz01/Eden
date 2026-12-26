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
    (rf"cat ?(?:girl|boy)|{_WHO}(?:gato|cat)", "cat", {"tail": True, "weapon": "none"},
     {"skin": "#d98f4a", "hair": "#a8622f", "belly": "#f2dcc0", "eye": "#3f8f4a"}),
    (rf"{_WHO}(?:porco|javali|pig)|pigm[ae]n", "pig",
     {"outfit": "bare", "weapon": "club", "bulk": 1.35, "belly": 0.8},
     {"skin": "#dc9488", "hair": "#7a4a40", "belly": "#f0b6a8", "pants": "#6a4a34"}),
    (rf"{_WHO}(?:passaro|aguia|falcao|corvo|bird|eagle)|harpias?|harpy|tengu", "bird",
     {"wings": "feather", "weapon": "none"},
     {"skin": "#8a5f3f", "hair": "#e9e2d4", "belly": "#e9dcc2", "wing": "#8a5f3f", "eye": "#241c33"}),
]
# What one pictures for a kind of person, unless the text says something else.
PEOPLE: list[tuple[str, Changes]] = [
    (r"cowboy|pistoleir|gunslinger|xerife|sheriff", {"headgear": "cowboy_hat"}),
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
    (r"\bfadas?\b|\bfairy", {"wings": "feather", "wing": "#a9e6f0", "outfit": "dress", "height": 0.8,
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
    (r"chapeu de (?:cowboy|vaqueiro)|cowboy hat", "cowboy_hat"),
    (r"chapeu de pirata|pirate hat|tricorn", "pirate_hat"), (r"\bbandana", "bandana"),
    (r"\bkabuto|(?:elmo|capacete) (?:de )?samurai", "kabuto"),
    (r"(?:elmo|capacete) (?:de )?viking|viking helmet", "viking_helmet"),
    (r"chapeu de (?:cozinheir\w+|chef)|chef hat", "chef_hat"),
    (r"oculos de (?:aviador|protecao)|goggles", "goggles"),
]
WEAPONS = [
    (r"katana", "katana"),
    (r"espadao|espada (?:gigante|enorme|grande|de duas maos)|montante|greatsword|"
     r"(?:big|giant|huge) sword", "greatsword"),
    (r"\bfoice|scythe", "scythe"), (r"\bmaca (?:de guerra|com|de ferro)|\bmace\b", "mace"),
    (r"tridente|trident", "trident"), (r"porrete|\btacape|\bclava|\bclub\b", "club"),
    (r"\btacos?\b|baseball bat", "bat"), (r"\bcanos?\b|(?:lead|iron) pipe", "pipe"),
    (r"\bchaves? (?:inglesas?|grifo|de cano)|\bwrench", "wrench"),
    (r"\bpes? de cabra|crowbar", "crowbar"), (r"\bgarrafas?\b|\bbottle", "bottle"),
]
OUTFITS = [
    (r"vestido|\bdress\b|\bsaia|\bskirt", "dress"),
    (r"jaleco|casaco|sobretudo|\bterno|smoking|\bpalet|blazer|jaqueta|\bcoat\b|jacket|lab coat", "coat"),
    (r"macacao|jardineira|overalls", "overalls"),
]
EXTRAS = [
    (r"\boculos\b(?! de (?:aviador|protecao))|\bglasses", "glasses"),
    (r"tapa[ -]?olho|eye ?patch", "eyepatch"), (r"\bmascar|\bmask", "mask"),
    (r"cachecol|\bscarf|echarpe", "scarf"),
]
BODIES: list[tuple[str, Changes]] = [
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
    (r"porc[oa]s?|javalis?|pig|boar", "pig", {"skin": "#dc9488", "hair": "#7a4a40", "belly": "#f0b6a8"}),
    (r"touros?|bull", "bull", {"skin": "#8a5636", "hair": "#4a2c22", "belly": "#d9b08c"}),
    (r"aguias?|corujas?|corvos?|falc(?:ao|oes)|eagle|owl|crow|hawk", "bird", {
        "skin": "#8a5f3f", "hair": "#e9e2d4", "belly": "#e9dcc2", "eye": "#241c33"}),
]
_TRADE = (r"(?:ninja|samurai|guerreir[oa]|cavaleir[oa]|mag[oa]|brux[oa]|pirata|soldado|"
          r"espadachim|arqueir[oa]|lad(?:rao|ra)|cowboy|viking|lutadora?|"
          r"ladin[oa]|warrior|knight|wizard|mage|pirate|soldier|archer)")
_COLOUR = r"(?: (?!com\b|sem\b)[a-z]+)?"
_HOLDS = (r"(?:com|de|with) (?:\w+ )?(?:espad|katana|machado|martelo|adaga|lanca|cajado|arco|rifle|"
          r"fuzil|pistola|escudo|foice|taco|sword|axe|hammer|dagger|spear|staff|bow|gun|shield)")
_MATERIALS = {"cloth", "inner", "skin", "eye", "wing", "hat", "pants"}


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
            return rest, face, {"tail": face != "bird"}, colours
    return None


def _first(rules: list[tuple[str, str]], text: str) -> str | None:
    for words, value in rules:
        found = re.search(words, text)
        if found and not re.search(r"\b(?:sem|without|no) (?:\w+ )?$", text[: found.start()]):
            return value
    return None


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
        out["wings"] = "bat" if re.search(r"morcego|\bbat\b|demoni|demon|diab|dragao|vampir",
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
