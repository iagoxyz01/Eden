"""Which painted figure a text asks for, and the proportions that it was painted with."""

from __future__ import annotations

import re
from dataclasses import dataclass

from spriteforge.domain.base import strip_accents
from spriteforge.domain.character_spec import BodyProportions
from spriteforge.domain.genres import GENRES, Genre
from spriteforge.domain.prompt import read_colors
from spriteforge.domain.view_spec import FOUR_DIRECTIONS, Direction
from spriteforge.overworld import skin

SIZE = 256  # pixels of a frame, unless the request gives another size
FOE_MOVES = frozenset({"idle", "walk", "run", "attack", "spin_attack", "block", "cast", "shoot", "hurt",
                       "death", "sleep", "roll", "dash"})  # of enemies and bosses
HATS = frozenset({"ladino", "maga", "mago", "mercador"})  # figures with cloth on the head
SMALLEST = 96  # below this a painted face is only a smudge


@dataclass(frozen=True)
class Figure:
    name: str
    label: str
    words: str  # without accents
    height: float = 1.0
    wide: float = 1.0
    creature: bool = False


FIGURES = (
    Figure("esqueleto", "Esqueleto", r"esqueletos?|skeleton|caveiras?|morto.?vivo|undead|zumbis?|zombie",
           creature=True),
    Figure("goblin", "Goblin", r"goblins?|duendes?|gnomos?|kobolds?|imp\b", .82, creature=True),
    Figure("orc", "Orc", r"\borcs?\b|ogros?|ogres?|trolls?|barbar[oa]s?", 1.12, 1.3, creature=True),
    Figure("rei", "Rei", r"\brei\b|\bking\b|principes?|imperador|monarca|nobre"),
    Figure("mercador", "Mercador", r"mercador\w*|comerciante|vendedor|merchant|lojista|taverneiro|gordo",
           .96, 1.3),
    Figure("maga", "Maga", r"\bmagas?\b|brux[ao]s?|feiticeiras?|witch|sorceress|"
           r"clerigas?|sacerdotisas?"),
    Figure("mago", "Mago", r"\bmagos?\b|\bmage\b|wizard|feiticeiros?|necromantes?|clerigos?|"
           r"anci(?:ao|aos)|velhos?|elder|monges?|sacerdotes?|druidas?"),
    Figure("cavaleira", "Cavaleira", r"cavaleiras?|paladinas?|guerreira de armadura"),
    Figure("cavaleiro", "Cavaleiro", r"cavaleiros?|knights?|paladin\w*|templari\w*|"
           r"armadura|armor|guardas?"),
    Figure("ladino", "Ladino", r"ladin[oa]s?|ladr\w+|ninjas?|assassin\w*|rogue|thief|capuz|hood|"
           r"arqueir[oa]s?|archer|ranger|cacador\w*|hunter"),
    Figure("menina", "Menina", r"meninas?|garotinhas?|garotas?|little girl|\bgirls?\b|"
           r"(?:crianca|child|kid)\b.*\b(?:vestido|saia|dress|skirt)", .8),
    Figure("crianca", "Criança", r"criancas?|menin[oa]s?|garot[oa]s?|child|kid|\bboy\b|\bgirl\b", .8),
    Figure("aldea", "Aldeã", r"alde(?:a|as)\b|camponesas?|fazendeiras?|moca|senhora|rainha|princesa|"
           r"queen|princess|vestido|dress"),
    Figure("aldeao", "Aldeão", r"alde(?:ao|oes)|campones|fazendeiros?|villager|farmer|ferreiro|"
           r"pescador|lenhador|agricultor|npc"),
)
HEROES = Figure("heroi", "Herói", ""), Figure("heroina", "Heroína", "")
_WOMAN = re.compile(r"\bmulher|menina|heroina|guerreira|garota|\bela\b|woman|female|\bgirl|heroine|"
                    r"\b\w+eira\b|aventureira|elfa|lutadora|exploradora")


def games() -> tuple[str, ...]:
    """The kinds of game that these figures walk in."""
    return tuple(g.name for g in GENRES.values() if serves(g)) if skin.names() else ()


def serves(genre: Genre) -> bool:
    return genre.view == "topdown" and genre.has_character


def directions(asked: list[Direction] | None) -> list[Direction]:
    """There are paintings from four sides. Of eight directions the four straight ones stay."""
    return [d for d in asked or FOUR_DIRECTIONS if d in FOUR_DIRECTIONS] or list(FOUR_DIRECTIONS)


def choose(prompt: str, wanted: str | None = None) -> Figure:
    """The painted figure for a text, or the one that is ``wanted`` by name."""
    known = {f.name: f for f in (*FIGURES, *HEROES) if skin.ready(f.name)}
    if wanted:
        if wanted not in known:
            raise ValueError(f"figura desconhecida; use uma destas: {', '.join(known)}")
        return known[wanted]
    text = strip_accents(prompt.lower())
    for figure in FIGURES:
        if figure.name in known and re.search(figure.words, text):
            return figure
    return known["heroina" if _WOMAN.search(text) and "heroina" in known else "heroi"]


def is_creature(name: str | None) -> bool:
    return any(f.name == name and f.creature for f in FIGURES)


def hide_of(name: str | None, prompt: str) -> str | None:
    """The colour right after the creature, as in "goblin azul"."""
    for figure in FIGURES:
        found = figure.name == name and re.search(
            rf"(?:{figure.words})\s+(\w+)", strip_accents(prompt).lower())
        if found:
            return read_colors(found[0].split()[-1])[1]
    return None


def hat_of(name: str | None, prompt: str) -> str | None:
    """The colour that the text gives to a hood, a hat or a turban, where the figure wears one."""
    return read_colors(prompt)[0].get("hat") if name in HATS else None


def body(figure: Figure) -> BodyProportions:
    """The skeleton of the mannequin that the figures were painted over."""
    return BodyProportions(head=.4255, legs=.335, shoulder_width=.186 * figure.wide, arm_length=.244,
                           limb_radius=.05, bulk=1, height=figure.height)
