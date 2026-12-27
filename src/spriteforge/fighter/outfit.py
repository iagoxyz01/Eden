"""What people wear without being told: a policeman has boots and long sleeves, a suit has a tie.

The text wins over all of it. Every colour that it names stays, and "descalço" or "sem gravata" leaves
the piece out. What lies on the chest is drawn along the line from the hips to the neck of each pose.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np

from spriteforge.domain.looks import _NOT_BLUE, jeans
from spriteforge.domain.prompt import read_colors
from spriteforge.fighter import bandage
from spriteforge.fighter.armour import chest_frame, chest_of, waist_line
from spriteforge.fighter.assemble import Drawing
from spriteforge.fighter.clothes import Piece
from spriteforge.fighter.hybrid import PARTS, enclosed
from spriteforge.fighter.masks import closed, grow, shrink
from spriteforge.fighter.physique import plain
from spriteforge.fighter.skirt import APRON, LINEN
from spriteforge.pixel.cleanup import Rgba

_NO = r"\b(?:sem|without|no) (?:\w+ )?"
_BARE_FEET = r"muay ?thai|kickboxers?|surfistas?|judocas?|karatecas?|descalc[oa]s?|barefoot"
_WHITE = "#e9e6df"
_ARMS = [PARTS.index("arm_near") + 1, PARTS.index("arm_far") + 1]
_RING = r"luchador\w*|lutador\w* (?:mexican|mascarad)[oa]"
_CRAFT = r"alquimistas?|alchemists?|taverneir[oa]s?|innkeepers?"
_CLOWN = r"palhac[oa]s?|clowns?|bob[oa] da corte|jesters?"
_SPACE = r"astronautas?|cosmonautas?|astronauts?|cosmonauts?|(?:traje|roupa) espacial|space ?suit"
BACKS = {"spin_2", "spin_3"}  # but the woman turns one step later


@dataclass(frozen=True)
class Kind:
    label: str
    words: str
    cloth: str | None = None  # None keeps the colour of the character
    pants: str | None = "#363646"  # None is the same as the cloth
    belt: str | None = "#2b2326"  # None keeps the sash
    boots: str | None = "#33292a"
    sleeves: str | None = "cloth"  # "cloth", a colour, or None for bare arms
    front: tuple[str, ...] = ()
    arms: str | None = None  # the bandages of bare arms: a colour, or None for skin


_BARD = r"bard[oa]s?|bards?|menestre(?:l|is)|trovador\w*|minstrels?"
_PHARAOH = r"farao|faraos|pharaohs?|cleopatra"
_SUMMONER = r"invocador[ae]?s?|conjurador[ae]?s?|summoners?"
_BUILDER = r"pedreir[oa]s?|construtor(?:a|es)?|operari[oa]s? de obras?|construction workers?|builders?"
_HARD_HAT = "#f0c02e"
_ANGEL = r"anj[oa]s?|angels?|querubi(?:m|ns)|serafi(?:m|ns)"
_FALLEN = rf"(?:{_ANGEL}) (?:caid[oa]s?|negr[oa]s?|sombri[oa]s?)|(?:fallen|dark) angels?"
_WARRIOR = r"guerreir[oa]s?|warriors?|lutador\w*|fighters?"
KINDS = [
    Kind("faixas de múmia", rf"(?:{bandage.WORDS})", bandage.LINEN, None, "#c2b185", None, None,
         arms=bandage.LINEN),
    Kind("traje espacial", _SPACE, "#e4e7ee", None, "#d8702c", "#8d94a6"),
    Kind("roupa de vampiro", r"vampir[oae]s?|vampires?|dracula", "#2c2634", None, "#7a1f2c", "#1f1b22",
         front=("shirt",)),
    Kind("roupa real", r"reis?|kings?|imperador|emperor|principes?|princes?", None, "#38303f",
         "#e0ac35", "#4a2e22"),
    Kind("roupa de bombeiro", r"bombeir[oa]s?|firefighters?", "#b5422c", "#32323c", "#e8bd45",
         "#26242a"),
    Kind("roupa de princesa", r"princesas?|princess(?:es)?|rainhas?|queens?", None, None, "#e0ac35",
         "#7a4a6a", None),
    Kind("roupa de necromante", r"necromantes?|necromancers?", "#2f2a3a", None, "#6b7a4a", "#1f1b22"),
    Kind("roupa de druida", r"druidas?|druides\w*|druids?|xam(?:a|as)|shamans?", "#5d7a48", None,
         "#6e4c32", "#4a3020"),
    Kind("vestes de clérigo", r"clerig[oa]s?|clerics?|curandeir[oa]s?|healers?", "#e9e6df", None,
         "#d8a93a", "#6e4c32"),
    Kind("roupa de bardo", rf"{_BARD}", None, "#3f3548", "#4a3020", "#5e3f2c", _WHITE, ("shirt",)),
    Kind("roupa de mago", r"mag[oa]s?|brux[oa]s?|feiticeir[oa]s?|wizards?|witch(?:es)?|"
         r"mages?|sorcer\w+", None, None, "#c8963a", "#3a2c3c"),
    Kind("roupa de faraó", _PHARAOH, "#ece6d6", None, "#e0ac35", "#c8963a", None),
    Kind("roupa de invocador", _SUMMONER, "#46407c", None, "#c8963a", "#3a2c3c"),
    Kind("batina", r"padres?|sacerdotes?|bispos?|priests?|batinas?", "#26242e", None, "#7a1f2c",
         "#1f1b22"),
    Kind("colete de obra", _BUILDER, "#e8742a", "#41567e", "#8a5a34", "#8a6238", _WHITE, ("open",)),
    Kind("macacão", r"macac(?:ao|oes)|mecanic[oa]s?|operari[oa]s?|encanador[ae]?s?|mechanics?|jumpsuit",
         "#46658f", None, "#33292a", "#33292a"),
    Kind("roupa de cozinha", r"cozinheir[oa]s?|chefs?|padeir[oa]s?", "#eeeeea", "#3a3a46", "#eeeeea"),
    Kind("roupa de açougueiro", r"acougueir[oa]s?|butchers?", "#8a3a3c", "#3a3a46", LINEN, "#26242a",
         None),
    Kind("roupa de garçom", r"garcom|garcons|garconetes?|waiters?|waitress(?:es)?|barman|bartenders?|"
         r"mordomos?|butlers?", "#2b2934", None, "#1f1c22", "#241d1f", _WHITE, ("shirt", "tie")),
    Kind("roupa de hospital", r"enfermeir[oa]s?|nurses?", "#cfe6ee", None, "#cfe6ee", "#eeeeee"),
    Kind("roupa de ninja", r"ninjas?|shinobi|kunoichi", None, None, None, "#26242c", None,
         arms="#4a4854"),
    Kind("casaco de caçador", r"cacador[ae]?s? de recompensas?|bounty hunters?", "#4b4f5c", "#4a4238",
         "#352c28", "#33292a", front=("open",)),
    Kind("roupa de anjo caído", _FALLEN, "#33303f", None, "#7a1f2c", "#1f1b22", None),
    Kind("roupa de anjo", _ANGEL, "#f1efe8", None, "#e0ac35", "#c8963a", None),
    Kind("roupa de aventura", r"arqueir[oa]s?|cacador[ae]?s?|aventureir[oa]s?|explorador[ae]?s?|"
         r"archers?|hunters?|rangers?|adventurers?|viajantes?|fazendeir[oa]s?|farmers?|"
         r"ladin[oa]s?|assassin[oa]s?|rogues?|roupas? de aventura|adventure clothes", None, "#5a4632",
         "#4a3020", "#5e3f2c", None, arms="#6e4c32"),
    Kind("roupa de palhaço", _CLOWN, "#e6b93a", "#3f6fc0",
         "#c8382f", "#c8382f", "#c8382f"),
    Kind("casaco velho", r"mendig[oa]s?(?=.*\b(?:casaco|sobretudo|jaqueta)\b)", "#6f6150", "#4a4238",
         "#352c28", "#33292a", front=("open",)),
    Kind("roupa velha", r"zumbis?|zombies?|mort[oa]s?.viv[oa]s?|mendig[oa]s?", None, "#4a4238",
         "#352c28", None, None),
    Kind("terno", r"ternos?|paletos?|smoking|blazers?|empresari[oa]s?|executiv[oa]s?|mafios[oa]s?|"
         r"detetives?|agente secret[oa]|espi(?:ao|a)|businessm[ae]n|gangsters?|mobsters?|detectives?",
         "#343748", None, "#1f1c22", "#241d1f", front=("shirt", "tie")),
    Kind("uniforme de polícia", r"polici(?:al|ais)|police\w*|xerifes?|sheriffs?|segurancas?",
         "#35548a", "#262e47", "#1d1b20", "#1f1d22", front=("badge",)),
    Kind("farda", r"soldad[oa]s?|militar(?:es)?|mercenari[oa]s?|fuzileir\w+|soldiers?|marines?|fardas?",
         "#5d6b45", "#4d5640", "#3a3326", "#3a3028"),
    Kind("jaleco", r"jalecos?|medic[oa]s?|cientistas?|doutora?|scientists?|lab coat", "#eceef0",
         "#46557a", "#eceef0", "#3a3436", front=("open",)),
    Kind("colete e camisa", r"coletes?|vests?|waistcoats?|cowboys?|cowgirl|vaqueir[oa]|pistoleir[oa]",
         None, "#465a86", "#4a3020", "#5e3f2c", _WHITE, ("shirt",)),
    Kind("roupa de pirata", r"pirat[ae]s?|corsari[oa]s?", "#8c2f3a", "#34303c", "#4a3020", "#3d2a22",
         "cloth", ("shirt",)),
    Kind("jaqueta de roqueiro", r"roqueir[oa]s?|metaleir[oa]s?|guitarristas?|rockers?|rock ?stars?",
         "#2d2a36", "#2f3a52", front=("open",)),
    Kind("jaqueta", r"jaquetas?|casacos?|sobretudos?|punks?|roqueir[oa]s?|motoqueir[oa]s?|"
         r"motociclistas?|jackets?|(?<!lab )coats?|bikers?", None, front=("open",)),
    Kind("moletom", r"moletom|moletons|agasalhos?|hoodies?|sweaters?|sueter(?:es)?", None),
    Kind("uniforme de jogo", r"jogador[ae]?s?|surfistas?|atletas?|(?:soccer|basketball) players?|"
         r"athletes?", None, "#e8e8ec", boots="#2a2830", sleeves=None),
    Kind("camiseta", r"camisetas?|camisas?|regatas?|blusas?|t.?shirts?|shirts?|tank tops?", None,
         "#465a86", boots="#33292a", sleeves=None),
    Kind("roupa de ferreiro", r"ferreir[oa]s?|blacksmiths?|carpinteir[oa]s?|carpenters?", "#d3cab4",
         "#4a4238", None, "#3a2a24"),
    Kind("roupa de trabalho", rf"{_CRAFT}|{APRON}", None, "#4a4238", None, "#4a3020"),
]
_NATIVE = r"indi[oa]s?(?! de)|indigenas?|caciques?|pajes?|native chief"
_ROBED = (r"mag[oa]s?|brux[oa]s?|feiticeir[oa]s?|necromantes?|wizards?|witch(?:es)?|mages?|sorcer\w+|"
          r"padres?|sacerdotes?|bispos?|priests?|necromancers?|druidas?|druides\w*|druids?|"
          rf"clerig[oa]s?|clerics?|curandeir[oa]s?|healers?|xam(?:a|as)|shamans?|"
          rf"{_SUMMONER}")
# Who, unless the text has one of these, wears what else, in the words that the other readers know.
_ALSO = [
    (r"princesas?|rainhas?|princess(?:es)?|queens?",
     r"vestidos?|saias?|calcas?|armaduras?|shorts?|dress|armou?r|guerreir[oa]", "vestido longo"),
    (r"princesas?|princess(?:es)?", r"coroa|crown|tiara|chapeu|elmo", "coroa"),
    (_PHARAOH, r"cabelos?|hair|careca", "careca"),
    (_PHARAOH, r"colar|necklace|sem camisa", "colar dourado"),
    (_PHARAOH, r"saias?|vestidos?|calcas?|tunicas?|skirt|dress", "saia branca"),
    (_ROBED,
     r"vestidos?|saias?|calcas?|armaduras?|shorts?|dress|armou?r|sem camisa|robes?|batinas?|"
     r"tunicas? (?:longas?|curtas?)", "túnica longa"),
    (r"barbar[oa]s?|barbarians?", r"calcas?|shorts?|bermudas?|saias?|tangas?|vestidos?|armaduras?",
     "calça cinza escuro"),
    (r"barbar[oa]s?|barbarians?", r"botas?|descalc[oa]|sapatos?|boots|barefoot", "botas marrons"),
    (_FALLEN, r"calcas?|shorts?|saias?|armaduras?|armou?r", "calça preta"),
    (_ANGEL, r"vestidos?|saias?|calcas?|shorts?|armaduras?|tunicas?|dress|skirt|armou?r|"
             rf"roupas?|sem camisa|{_WARRIOR}", "túnica longa"),
    (_ANGEL, rf"calcas?|shorts?|saias?|armaduras?|armou?r|{_WARRIOR}|{_FALLEN}", "calça branca"),
    (rf"(?:{_ANGEL})\b(?=.*\b(?:{_WARRIOR}))|(?:{_WARRIOR})\b(?=.*\b(?:{_ANGEL}))",
     r"vestidos?|saias?|calcas?|shorts?|armaduras?|tunicas?|dress|skirt|armou?r|sem camisa",
     "saia branca"),
    (r"paladin[oa]s?|paladins?|templari[oa]s?|templars?",
     r"armaduras?|armou?r|vestidos?|tunicas?|roupas?|sem camisa", "armadura"),
    (_RING, r"calcas?|shorts?|sungas?|roupas?", "calça azul"),
    (r"monges?|monks?", r"cabelos?|capuz|careca|barbas?|chapeus?|hair|hood|bald|loir[oa]|ruiv[oa]|"
     r"coque|moicano|black power|tranc\w+", "careca"),
    (r"gladiador(?:es)?|gladiators?", r"calcas?|saias?|shorts?|armaduras?|armou?r", "saia marrom"),
    (r"gladiador(?:es)?|gladiators?", r"botas?|descalc[oa]|sapatos?|sandalias?", "botas marrons"),
    (r"capoeiristas?", r"calcas?|shorts?|roupas?|uniformes?", "calça branca"),
    (_RING, r"botas?|descalc[oa]|sapatos?", "botas brancas"),
    (_BARD, r"chapeus?|capuz|elmo|coroa|bones?|hats?|hood", "chapéu com pena"),
    (r"ferreir[oa]s?|blacksmiths?|carpinteir[oa]s?|carpenters?", r"avental|apron|armaduras?|armou?r",
     "avental marrom"),
    (r"alquimistas?|alchemists?|taverneir[oa]s?|innkeepers?", r"avental|apron|armaduras?|armou?r",
     "avental"),
    (r"reis?|kings?|imperador|emperor", r"capas?|mantos?|cape|cloak", "capa vermelha"),
    (r"principes?|princes?", r"capas?|mantos?|cape|cloak", "capa azul"),
    (r"(?<!roupa )(?<!roupas )velh[oa]s?|velhinh[oa]|idos[oa]s?|anciao|ancia|vovo|old|elderly",
     r"cabelos?|barbas?|bigodes?|loir[oa]|ruiv[oa]|hair|beard|careca", "cabelo branco"),
    (r"espartan[oa]s?|spartans?", r"elmo|capacete|helmet|careca|cabelos?", "elmo"),
    (r"espartan[oa]s?|spartans?", r"armaduras?|camisas?|camisetas?|roupas?|armou?r|shirt", "sem camisa"),
    (r"espartan[oa]s?|spartans?", r"capas?|mantos?|cape|cloak", "capa vermelha"),
    (_CLOWN, r"pele|skin", "pele branca"),
    (_CLOWN, r"cabelos?|careca|chapeu|hair|bald", "cabelo vermelho black power"),
    (_CLOWN, r"luvas?|gloves?", "luvas brancas"),
    (bandage.WORDS, r"cabelos?|hair|bald", "careca"),
    (_SPACE, r"luvas?|gloves?", "luvas cinza"),
    (_SPACE, r"mochilas?|backpack", "mochila"),
    (_SPACE, r"cabelos?|capacete|helmet|hair", "careca"),
    (_SPACE, r"capacete|helmet", "capacete de astronauta"),
    (r"cacique|paje|native chief", r"cocar|penacho|elmo|chapeu", "cocar"),
    (_NATIVE, r"cabelos?|careca|hair|bald", "cabelo preto longo"),
    (_NATIVE, r"pele|skin", "pele morena"),
    (_NATIVE, r"camisas?|camisetas?|roupas?|armaduras?|shirt|armou?r", "sem camisa"),
    (_NATIVE, r"calcas?|shorts?|bermudas?|saias?|tangas?", "calça marrom"),
    (r"ciborgues?|cyborgs?", r"olhos?|eyes?", "olhos vermelhos"),
    (r"vampir[oae]s?|vampires?|dracula", r"capas?|mantos?|cape|cloak", "capa preta"),
    (r"vampir[oae]s?|vampires?|dracula", r"pele|skin", "pele clara"),
    (r"vampir[oae]s?|vampires?|dracula", r"cabelos?|loir[oa]|ruiv[oa]|hair|careca", "cabelo preto"),
]
_GARMENT = (r"roupas?|jaquetas?|casacos?|coletes?|camisas?|camisetas?|regatas?|blusas?|moletom|"
            r"vestidos?|saias?|ternos?|quimonos?|kimonos?|fardas?|uniformes?|macac(?:ao|oes)|"
            r"armaduras?|trajes?|tunicas?|robes?|capas?|mantos?|avental|sem camisa|peito nu|shirtless|"
            r"jackets?|vests?|coats?|shirts?|hoodies?|dress|skirt|suit|armou?r|clothes|outfit|uniform|"
            r"collant")
_TRAINED = (r"karat\w*|jud[oô]\w*|taekwondo|kung.?fu|artes marciais|martial|mestre|sensei|monges?|"
            r"monks?|capoeir\w*|sumo|muay ?thai|kick ?box\w*|box\w*|pugilistas?|luchador\w*|wrestlers?|"
            r"lutador\w* (?:mexican|mascarad)[oa]|"
            r"super.?hero\w*|hero(?:i|ina)s?|samurais?|cavaleir[oa]s?|knights?|gladiador\w*|viking\w*|"
            r"jiu.?jitsu|ninjas?|mumias?|astronautas?")
_STREET = ("jaqueta aberta", "camiseta", "moletom")
_LEATHER = r"\b(avent(?:al|ais)|jaquetas?|casacos?|coletes?|cal[cç]as?|saias?|sobretudos?) de couro\b"
_COUNTRY = r"cowboys?|cowgirl|vaqueir[oa]|cacador\w*|aventureir[oa]|explorador\w*|viking\w*|barbar[oa]"
NECKLACE = r"colar|colares|cordao|correntes? (?:de ouro|n[oa] pescoco)|necklaces?"
_CAP = "#b8343a"
_NOBLE = r"nobres?|duques?a?|duquesas?|condes?|condessas?|baronesas?|noblewom[ae]n|duchess|countess"
_MAGE = r"mag[oa]s?|brux[oa]s?|feiticeir[oa]s?|wizards?|witch(?:es)?|mages?|sorcer\w+"
_ELEMENTAL = (  # the element of a mage and the colour of the robe
    (r"gelo|neve|inverno|frio|ice|frost|snow", "azul claro"), (r"fogo|chamas?|fire|flames?", "vermelha"),
    (r"agua|mar|oceano|water", "azul"), (r"terra|pedra|earth|stone", "marrom"),
    (r"natureza|floresta|vida|nature|forest", "verde"),
    (r"raios?|trovao|tempestade|lightning|storm", "azul escuro"),
    (r"luz|sol|light|sun", "branca"),
    (r"trevas|sombras?|negr[oa]|morte|darkness|shadows?|dark", "preta"),
    (r"veneno|poison", "verde escuro"))
TIE = r"gravatas?|neckties?|tie"


@dataclass
class Worn:
    label: str = ""
    front: list[str] = field(default_factory=list)
    trousers: str | None = None
    necklace: bool = False
    sash: bool = True  # tied at the waist with loose ends, and not a belt


def robe_of(prompt: str) -> str:
    """The colour that goes with the element of a mage, when the text gives none to the clothes."""
    text = plain(prompt)
    if {"cloth", "hat"} & set(read_colors(text)[0]) or re.search(rf"\b(?:{_GARMENT})\b", text):
        return ""
    return next((colour for words, colour in _ELEMENTAL if re.search(
        rf"\b(?:{_MAGE}) (?:(?:de|do|da|das|dos|of) )?(?:{words})\b|"
        rf"\b(?:{words}) (?:{_MAGE})\b", text)), "")


def fuller(prompt: str) -> str:
    """The text with what goes without saying: a princess has a long dress and a king has a cape."""
    text = plain(prompt)
    if re.search(rf"\b(?:{_ROBED})\b", text):  # the "manto" of a wizard is the robe, not a cape
        prompt = re.sub(r"\bmantos?\b", "túnica longa", prompt, flags=re.IGNORECASE)
        text = plain(prompt)
    prompt = re.sub(r"\bponchos?\b", "capa", prompt, flags=re.IGNORECASE)
    prompt = re.sub(r"\b(?:manto |capa )?(?:de )?peles? de (urso|lobo|le[aã]o)\b", lambda found: (
        "capa cinza" if found[1].lower() == "lobo" else "capa marrom"), prompt, flags=re.IGNORECASE)
    if not re.search(rf"{_LEATHER} \w*(?:{_NOT_BLUE})", prompt, re.IGNORECASE):
        hide = "marrom" if re.search(rf"\b(?:{_COUNTRY})\b", text) else "preto"
        prompt = re.sub(_LEATHER, lambda found: f"{found[0]} " + (
            "marrom" if found[1].lower().startswith("avent") else hide), prompt, flags=re.IGNORECASE)
    if re.search(rf"\b(?:{_NOBLE})\b", text):
        prompt = re.sub(r"\bvestido\b(?! (?:\w+ )?(?:longo|curto|comprido|de baile))", "vestido longo",
                        prompt, flags=re.IGNORECASE)
    prompt = re.sub(r"\b(cal[cç]as?|jaquetas?|casacos?|camisas?|camisetas?|coletes?|roupas?|bermudas?) "
                    rf"(camuflad[oa]s?|de camuflagem)\b(?! (?:{_NOT_BLUE}))", r"\1 verde oliva \2",
                    prompt, flags=re.IGNORECASE)
    more = [words for who, unless, words in _ALSO
            if re.search(rf"\b(?:{who})\b", text) and not re.search(rf"\b(?:{unless})\b", text)]
    if robe := robe_of(prompt):
        more.append(f"roupa {robe}, chapéu pontudo {robe}")
    return ", ".join([jeans(prompt), *more])


def street(prompt: str, seed: int) -> str:
    """The text with street clothes, if it names no clothes and nobody who has clothes of their own."""
    if re.search(rf"\b(?:{_BUILDER})\b", plain(prompt)):  # the helmet of a builder is a hard hat
        prompt = re.sub(r"\bcapacetes?\b(?! de)", "capacete de obra", prompt, flags=re.IGNORECASE)
    prompt = re.sub(r"\bcapacetes?\b(?! (?:de|da|do|viking|roman[oa]|medieval|espacial|com chifres?))",
                    "capacete de moto", prompt, flags=re.IGNORECASE)
    text = plain(prompt)
    if re.search(r"\b(?:vestidos?|saias?|dress|skirt)\b", text) and not re.search(
            rf"\b(?:{_BARE_FEET}|{_TRAINED}|botas?|sapat\w+|tenis|salto|boots?|shoes?|sneakers)\b",
            text):
        return f"{prompt}, sapatos pretos"
    if re.search(rf"\b(?:{_GARMENT}|{_TRAINED})\b", text) or any(
            re.search(rf"\b(?:{kind.words})\b", text) for kind in KINDS):
        return prompt
    trousers = "" if re.search(r"\b(?:calcas?|shorts?|bermudas?|calcao|pants|trousers)\b", text) else (
        ", calça jeans")
    return f"{prompt}, {_STREET[seed % len(_STREET)]}{trousers}"


def adventure(prompt: str) -> str:
    """The text with the clothes of a traveller, under the same conditions as the street clothes."""
    text = plain(prompt)
    if re.search(rf"\b(?:{_GARMENT}|{_NATIVE}|espartan[oa]s?|spartans?|barbar[oa]s?|barbarians?|"
                 r"paladin[oa]?s?|templari[oa]s?|templars?)\b",
                 text):
        return prompt
    # A hero of these games is no fighter in training clothes, nor a mercenary a soldier of today.
    rest = re.sub(r"(?<!super )(?<!super-)\b(?:hero(?:i|ina|es)?s?|mercenari[oa]s?)\b", "", text)
    if re.search(rf"\b(?:{_TRAINED})\b", rest) or any(
            re.search(rf"\b(?:{kind.words})\b", rest) for kind in KINDS):
        return prompt
    return f"{prompt}, roupa de aventura"


def pack(worn: Worn, leather: str) -> str:
    """The colour of the backpack: a space suit has its air in a grey one."""
    return "#aab0c0" if worn.label == "traje espacial" else leather


def asked(
    prompt: str, materials: dict[str, str], pieces: dict[Piece, str], named: Collection[str],
) -> Worn:
    """The clothes that go with the text. Changes ``materials`` and ``pieces`` where it says nothing."""
    text = plain(prompt)

    def says(words: str) -> bool:
        return bool(re.search(rf"\b(?:{words})\b", text)) and not re.search(rf"{_NO}(?:{words})\b", text)

    out = Worn(necklace=says(NECKLACE))
    if says(APRON):
        out.front.append("apron")
        materials["apron"] = read_colors(text)[0].get("apron", LINEN)
    kind = next((k for k in KINDS if says(k.words)), None)
    if "hat" not in named and says(
            r"chapeus?(?! (?:pontudo|de ))|fedora|bones?|toucas?|gorros?"):
        cloth = kind.cloth if kind and kind.cloth and "cloth" not in named else materials["cloth"]
        materials["hat"] = cloth if kind and kind.label == "terno" else (
            "#6b4a35" if says(r"chapeus?|fedora") else _CAP)
    if "hat" not in named and says(r"capacete de moto\w*"):
        materials["hat"] = _CAP
    if "hat" not in named and says(rf"capacetes? de (?:obras?|construcao|seguranca)|hard hat|"
                                   rf"{_BUILDER}"):
        materials["hat"] = _HARD_HAT
    if kind is None:
        if says(TIE):
            out.front += ["shirt", "tie"]
        return out
    out.label, out.sash = kind.label, kind.belt is None
    out.front = [*kind.front, *out.front]
    if kind.cloth and "cloth" not in named:
        materials["cloth"] = kind.cloth
    if kind.belt and "cape" not in named:
        materials["cape"] = kind.belt
    if "pants" not in named:
        out.trousers = kind.pants
    if kind.sleeves and not re.search(rf"{_NO}mangas?\b|regata|sleeveless", text):
        pieces.setdefault("sleeves", materials["cloth"] if kind.sleeves == "cloth" else materials.get(
            "shirt", kind.sleeves))
    if not kind.sleeves and "gloves" not in named:
        materials["gloves"] = kind.arms or materials["skin"]  # no white bandage on the arms
    if kind.boots and not re.search(rf"\b(?:{_BARE_FEET})\b|{_NO}(?:botas?|sapatos?)\b", text):
        pieces.setdefault("shoes", materials["boots"] if "boots" in named else kind.boots)
    if says(TIE) and "tie" not in out.front:
        out.front = [*dict.fromkeys(["shirt", *(f for f in out.front if f != "open"), "tie"])]
    if "tie" in out.front and re.search(rf"{_NO}(?:{TIE})\b", text):
        out.front.remove("tie")
    return out


def wear(
    drawings: Mapping[str, Drawing], worn: Worn, materials: Mapping[str, str], body: str = "",
) -> dict[str, Drawing]:
    """Every pose with what lies on the chest. Nothing of it shows on a back."""
    parts = [*worn.front, *(["necklace"] if worn.necklace else [])]
    if not parts:
        return dict(drawings)
    backs = BACKS - {"spin_2"} if body == "feminino" else BACKS
    return {pose: d if pose in backs or d.stuff is None or d.limbs is None
            else _with(d, parts, materials, _TOP.get(body, 0.97)) for pose, d in drawings.items()}


_TOP = {"alto": 0.89}  # how far up the chest is bare of a collar, where the hips are 0 and the neck is 1


def _with(
    drawing: Drawing, parts: Collection[str], materials: Mapping[str, str], top: float,
) -> Drawing:
    where = chest_of(drawing, reach=0.02)
    if where.sum() < 200:
        return drawing
    ink = (drawing.stuff == 0) & (drawing.limbs == 0)  # the folds inside the jacket
    where |= ink & shrink(grow(where, 13), 13)
    up, side, long = chest_frame(drawing)
    whole = grow(shrink(where, 9), 9) & (up > 0.25) & (up < 0.9)  # no scrap beside a hand
    seen = side[whole if whole.sum() > 200 else where]
    front, rear = (float(v) for v in np.quantile(seen, (0.97, 0.03)))
    where &= up < top
    if drawing.joints["nose"][0] < drawing.joints["neck"][0]:
        front, rear = rear, front
    width = front - rear if abs(front - rear) > 0.04 else 0.04
    across = (side - rear) / width
    unit = abs(width)  # so that a line is as wide on every chest
    middle = 0.7 - 0.06 * np.sin(up * 3)
    off = (across - middle) * unit

    paint = partial(_front, parts=parts, materials=materials, up=up, off=off, long=long,
                    thick=2.6 / drawing.scale)
    assert drawing.limbs is not None
    arms = np.isin(drawing.limbs, _ARMS) & (up > waist_line(drawing)) & (up < top)
    chest = closed(where | (arms & (across > -0.05) & (across < 1.05)), 9)
    chest |= enclosed(chest)  # the far fist left a window in it
    return replace(drawing, image=paint(drawing.image, where),
                   front=(drawing.image, lambda image, whole: paint(image, whole & chest)))


def _front(
    before: Rgba, where: np.ndarray, *, parts: Collection[str], materials: Mapping[str, str],
    up: np.ndarray, off: np.ndarray, long: float, thick: float,
) -> Rgba:
    image = before.copy()
    light = before[..., :3].astype(np.float32).max(-1)
    lit = max(float(np.quantile(light[where], 0.7)), 1.0) if where.any() else 1.0
    shade = np.where(light < 0.62 * lit, 0.74, 1.0)

    def lay(mask: np.ndarray, colour: str, tone: np.ndarray | float = 1.0) -> None:
        base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        made = np.clip(base * np.asarray(tone * shade)[..., None], 0, 255)
        image[mask & where, :3] = made[mask & where].astype(np.uint8)

    if "shirt" in parts or "open" in parts:
        low = 0.5 if "shirt" in parts else 0.12
        half = np.interp(up, [low, 1.0], [0.0 if "shirt" in parts else 0.012, 0.062])
        gap = np.abs(off) - half
        lapel = (gap < 0.021 * np.clip((up - low) * 5, 0, 1)) & (up > low)
        lay(lapel, materials["cloth"], 0.8)
        lay(lapel & (gap > 0.021 * np.clip((up - low) * 5, 0, 1) - thick), materials["cloth"], 0.3)
        lay((gap < 0) & (up > low), materials.get("shirt", _WHITE))
        lay((np.abs(gap) < thick) & (up > low), "#221c26")
        if "shirt" in parts:  # it closes below the opening
            lay((np.abs(off) < thick * 0.8) & (up <= low), materials["cloth"], 0.35)
    if "tie" in parts:
        tie = materials.get("tie", "#a8262e")
        wide = np.interp(up, [0.5, 0.56, 0.86, 0.9, 0.98], [0.004, 0.017, 0.009, 0.015, 0.018])
        lay((np.abs(off) < wide + thick) & (up > 0.48), "#221c26")
        lay((np.abs(off) < wide) & (up > 0.5), tie)
        lay((np.abs(off) < wide) & (np.abs(up - 0.88) * long < thick), "#221c26")
    if "apron" in parts:
        half = np.interp(up, [0.1, 0.72, 0.76], [0.085, 0.058, 0.056])
        bib = (np.abs(off) < half) & (up < 0.76)
        strap = (np.abs(np.abs(off) - 0.046) < 0.007) & (up >= 0.74)
        lay((np.abs(off) < half + thick) & (up < 0.76 + thick / long), "#221c26")
        lay((np.abs(np.abs(off) - 0.046) < 0.007 + thick) & (up >= 0.74), "#221c26")
        lay(bib | strap, materials.get("apron", LINEN))
    if "badge" in parts:
        away = np.hypot(off - 0.045, (up - 0.7) * long)
        lay(away < 0.0165, "#3a2a12")
        lay(away < 0.013, "#e8bd45")
        lay(away < 0.005, "#a87c22")
    if "necklace" in parts:
        colour = materials.get("necklace", "#e0ac35")
        drop = 0.97 - 0.27 * np.sqrt(np.clip(1 - (off / 0.075) ** 2, 0, 1))
        near = np.abs(up - drop) * long * np.sqrt(np.clip(1 - (off / 0.08) ** 2, 0.15, 1))
        on = np.abs(off) < 0.075
        turn = np.arctan2((0.97 - up) * long, off) * 0.075 / 0.0135
        bead = np.abs(turn - np.round(turn)) * 0.0135
        round_ = np.hypot(near, bead)
        lay(on & (round_ < 0.0085), "#2a1a12")
        lay(on & (round_ < 0.0058), colour)
        lay(on & (np.hypot(near, bead - 0.001) < 0.0022), colour, 1.35)
    return image
