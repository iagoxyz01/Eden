"""Which painted figure a text asks for, and the proportions that it was painted with."""

from __future__ import annotations

import re
from dataclasses import dataclass

from spriteforge.domain.base import strip_accents
from spriteforge.domain.character_spec import BodyProportions, Equipment, OffHand, Weapon
from spriteforge.domain.genres import GENRES, Genre
from spriteforge.domain.prompt import read_colors
from spriteforge.domain.view_spec import FOUR_DIRECTIONS, Direction
from spriteforge.fighter.gear import gear_of
from spriteforge.fighter.outfit import robe_of
from spriteforge.overworld import skin

SIZE = 256  # pixels of a frame, unless the request gives another size
BODY = .55  # share of that size that a person fills, whatever the weapon
FOE_MOVES = frozenset({"idle", "walk", "run", "attack", "spin_attack", "block", "cast", "shoot", "hurt",
                       "death", "sleep", "roll", "dash"})  # of enemies and bosses
HATS = frozenset({"ladino", "maga", "mago", "mercador", "sacerdotisa"})  # figures with cloth on the head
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
    Figure("orc", "Orc", r"\borcs?\b|ogros?|ogres?|trolls?", 1.12, 1.3, creature=True),
    Figure("demonio", "Demônio", r"demonios?|demons?\b|diab(?:o|inho)s?|devils?|capeta|satanas",
           1.08, creature=True),
    Figure("lagarto", "Homem-lagarto", r"lagartos?|lizard\w*|crocodilos?|jacares?|repti(?:l|s|le)\b|"
           r"homem.dragao|draconatos?|dragonborn", 1.05, creature=True),
    Figure("barbaro", "Bárbaro", r"\bbarbaros?\b|barbarian|gladiador(?:es)?\b|gladiator|"
           r"\bvikings?\b|\bberserkers?\b|brutamontes|^(?:um |uns |o |os )?gigantes?\b", 1.1, 1.3),
    Figure("anao", "Anão", r"\banao\b|\banoes\b|\bdwar(?:f|ves)\b", .98, 1.15),
    Figure("pirata", "Pirata", r"piratas?|corsarios?|capitao|bucaneiros?|pirates?"),
    Figure("samurai", "Samurai", r"samurais?|ronin|espadachim japones|kimono|quimono|shogun"),
    Figure("princesa", "Princesa", r"princesas?|rainhas?|imperatriz|cleopatra|princess(?:es)?|queens?"),
    Figure("sacerdotisa", "Sacerdotisa", r"sacerdotisas?|clerigas?|freiras?|monjas?|curandeiras?|"
           r"priestess|santas?\b|healer"),
    Figure("rei", "Rei", r"\brei\b|\bking\b|\bfaraos?\b|pharaohs?|principes?|imperador|monarca|nobre"),
    Figure("mercador", "Mercador", r"mercador\w*|comerciante|vendedor|merchant|lojista|taverneiro|gordo",
           .96, 1.3),
    Figure("maga", "Maga", r"\bmagas?\b|brux[ao]s?|feiticeiras?|witch|sorceress|"
           r"clerigas?|sacerdotisas?|druidesas?|invocadoras?|conjuradoras?"),
    Figure("mago", "Mago", r"\bmagos?\b|\bmage\b|wizard|feiticeiros?|necromantes?|clerigos?|"
           r"anci(?:ao|aos)|velhos?|elder|monges?|sacerdotes?|druidas?|"
           r"invocador(?:es)?\b|conjurador(?:es)?\b|summoners?"),
    Figure("cavaleira", "Cavaleira", r"cavaleiras?|paladinas?|guerreira de armadura"),
    Figure("cavaleiro", "Cavaleiro", r"cavaleiros?|knights?|paladin\w*|templari\w*|"
           r"armadura|armor|guardas?"),
    Figure("elfa", "Elfa", r"\belf[ao]s?\b|\belf\b|\belves\b|elfic[ao]"),
    Figure("ladino", "Ladino", r"ladin[oa]s?|ladr\w+|ninjas?|assassin\w*|rogue|thief|capuz|hood|"
           r"arqueir[oa]s?|archer|ranger|bandoleir[oa]s?|bandid[oa]s?|bandits?|cacador\w*|hunter"),
    Figure("menina", "Menina", r"meninas?|garotinhas?|garotas?|little girl|\bgirls?\b|"
           r"(?:crianca|child|kid)\b.*\b(?:vestido|saia|dress|skirt)", .8),
    Figure("crianca", "Criança", r"criancas?|menin[oa]s?|garot[oa]s?|child|kid|\bboy\b|\bgirl\b", .8),
    Figure("aldea", "Aldeã", r"alde(?:a|as)\b|camponesas?|fazendeiras?|moca|senhora|rainha|princesa|"
           r"queen|princess|vestido|dress"),
    Figure("aldeao", "Aldeão", r"alde(?:ao|oes)|campones|fazendeiros?|villager|farmer|ferreiro|"
           r"pescador|lenhador|agricultor|npc"),
)
HEROES = Figure("heroi", "Herói", ""), Figure("heroina", "Heroína", "")
_HERO = (r"\bherois?\b|heroina|heroe?s?\b|heroine|guerreir[oa]s?|warrior|aventureir[oa]s?|adventurer|"
         r"\bhomem|\bhomens|\bman\b|mulher(?:es)?|woman|lutador[ae]?s?|fighter|explorador[ae]?s?|"
         r"\bbard[oa]s?\b|\bbards?\b|menestre(?:l|is)|trovador\w*|\bbarbaras?\b")


@dataclass(frozen=True)
class Head:
    """The painted head of one figure, for any other figure that is not a creature."""

    name: str  # the figure that it comes from
    label: str
    words: str  # in the text, without accents
    beard: bool = False


HEADS = (
    Head("elfa", "Orelhas de elfo", r"\belf[ao]s?\b|\belf\b|\belves\b|elfic[ao]|orelhas? pontudas?"),
    Head("princesa", "Tiara", r"tiaras?|diademas?"),
    Head("pirata", "Chapéu de pirata", r"chapeus? de pirata|tricornios?|pirate hat", beard=True),
    Head("anao", "Barba comprida", r"barbas? (?:longas?|compridas?|trancadas?|enormes?)", beard=True),
    Head("samurai", "Coque samurai", r"coques? (?:de )?samurai|topknot|man bun"),
    Head("cavaleiro", "Elmo fechado", r"elmos?|capacetes?|helmets?"),
    Head("ladino", "Capuz", r"capuz(?:es)?|encapuzad[oa]s?|hood(?:ed)?"),
    Head("mercador", "Turbante", r"turbantes?|turbans?", beard=True),
    Head("maga", "Chapéu pontudo",
         r"chapeus? (?:pontudos?|de (?:brux[ao]|mag[ao]))|(?:wizard|witch) hat"),
    Head("sacerdotisa", "Mitra", r"mitras?|chapeus? de (?:sacerdotisa|bispo)|miter"),
    Head("rei", "Coroa e barba", r"coroas?|crowns?", beard=True),
    Head("menina", "Maria-chiquinha", r"marias?.chiquinhas?|chiquinhas?|twintails?|pigtails?"),
    Head("aldea", "Trança", r"trancas?|braids?"),
    Head("cavaleira", "Cabelo longo ondulado",
         r"cabelos? (?:\w+ )?(?:e )?(?:longos?|compridos?) (?:e )?ondulados?"),
    Head("heroina", "Cabelo longo", r"cabelos? (?:\w+ )?(?:e )?(?:longos?|compridos?)|long hair"),
    Head("crianca", "Cabelo curto liso", r"cabelos? (?:\w+ )?(?:e )?(?:curtos?) (?:e )?lisos?"),
    Head("heroi", "Cabelo curto espetado",
         r"cabelos? (?:\w+ )?(?:e )?(?:curtos?|espetados?|arrepiados?)|(?:short|spiky) hair"),
)
_BARE = re.compile(r"\b(?:sem|without)\s+(?:a |o |seu |sua )?(?:elmo|capacete|chapeu|capuz|turbante|"
                   r"coroa|helmet|hat|hood|turban|crown)")
_WOMEN = frozenset({"heroina", "cavaleira", "maga", "aldea", "menina", "elfa",
                    "princesa", "sacerdotisa"})
_COVERED = frozenset({"cavaleiro", "ladino", "mercador", "maga", "mago", "rei", "pirata",
                      "sacerdotisa"})
_WOMAN = re.compile(r"\bmulher|menina|heroina|guerreira|garota|\bela\b|woman|female|\bgirl|heroine|"
                    r"\b\w+eira\b|\b(?:doma|caca|inva|vence|joga)dora\b|aventureira|"
                    r"(?<!pele )(?<!barba )\b(?:ruiva|loira)\b|elfa|"
                    r"lutadora|exploradora|dancarina|bailarina|alquimista (?:loir|ruiv|negr|moren)a|"
                    r"\bbarda\b|\bbarbara\b|\banjas?\b|vampiras?\b")
# A skull or a lion that is only an ornament says nothing about who carries it.
_ORNAMENT = re.compile(r"(?:cajados?|elmos?|escudos?|aneis|anel|mascaras?|colar) (?:de|com) "
                       r"(?:uma? )?(?:caveiras?|esqueletos?|demonios?|lagartos?)|caveiras? n[oa]s? \w+|"
                       r"com (?:uma )?caveiras?\b|skull staff")
# The head that goes with a trade, on a body that is painted with another: (figure, words, head).
_USUAL = (("barbaro", r"", "anao"),
          ("mago", r"\bmagos?\b|\bmage\b|wizard|feiticeiros?|bruxos?", None),
          ("mago", r"necromantes?|necromancer|invocador|conjurador|summoner", "ladino"),
          ("mago", r"druidas?|druids?", "anao"),
          ("mago", r"monges?|\bmonks?\b", "samurai"),
          ("mago", r"clerigos?|clerics?|sacerdotes?", "crianca"),
          ("mago", r"anci(?:ao|aos)|velhos?|elder", "anao"))
# What a class carries when the text names no weapon, and which weapons of the painted kit these are.
_ARMS: dict[str, Weapon] = {
    "espada": "sword", "espadao": "greatsword", "leque": "dagger",
    "leques": "dagger", "katana": "katana", "machado": "axe", "martelo": "hammer", "lanca": "spear",
    "foice": "scythe", "cajado": "staff", "cajado_caveira": "staff", "adaga": "dagger", "arco": "bow",
    "tridente": "trident", "clava": "club", "maca": "mace", "cetro": "scepter", "chicote": "club",
    "alaude": "lute",
    "guitarra": "lute", "pistola": "pistol",
    "fuzil": "rifle", "escopeta": "rifle", "besta": "rifle"}
_OFF_HAND: dict[str, OffHand] = {"livro": "book", "bandeja": "tray", "frasco": "potion",
                                 "bomba": "grenade", "rede": "net"}
# The clothes of some, unless the text gives them a colour: cloth and cape.
_TONES = ((r"\bfaraos?\b|pharaohs?|cleopatra", "#ece6d6", "#e0ac35"),
          (r"\banj[oa]s? (?:caid|negr|sombri)|(?:fallen|dark) angel", "#33303f", "#7a1f2c"),
          (r"\banj[oa]s?\b|\bangels?\b", "#f1efe8", "#e0ac35"),
          (r"invocador|conjurador|summoner", "#5a4a9c", "#c8963a"))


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
    text = _ORNAMENT.sub(" ", text)
    body = _BARE.sub(" ", text)
    for worn in HEADS:  # "guerreiro de capuz" is a warrior, and "capuz" alone a rogue
        body = re.sub(worn.words, " ", body)
    for figure in FIGURES:
        if figure.name in known and re.search(figure.words, body):
            return figure
    if not re.search(_HERO, body):
        for figure in FIGURES:
            if figure.name in known and re.search(figure.words, text):
                return figure
    return known["heroina" if _WOMAN.search(text) and "heroina" in known else "heroi"]


def head(prompt: str, figure: Figure, wanted: str | None = None) -> str | None:
    """The figure that lends its head, or nothing where the body keeps its own."""
    ready = {h.name for h in HEADS if skin.ready(h.name)}
    if wanted and wanted != "own" and wanted not in ready:
        raise ValueError(f"cabeça desconhecida; use uma destas: {', '.join(sorted(ready))}")
    if figure.creature or wanted == "own":
        return None
    text = strip_accents(prompt.lower())
    found = wanted
    if not found and _BARE.search(text):
        if figure.name not in _COVERED:
            return None
        found = "heroina" if figure.name == "maga" else "heroi"
    if not found:
        woman = figure.name in _WOMEN or _WOMAN.search(text)
        found = next((h.name for h in HEADS if h.name in ready and re.search(h.words, text)
                      and not (h.beard and woman)), None)
        if found == "maga" and figure.name == "mago":  # it has its own pointed hat, with a beard
            return None
        if not found:
            found = next((h for name, words, h in _USUAL
                          if name == figure.name and re.search(words, text)), None)
    return found if found != figure.name else None


def equip(prompt: str, equipment: Equipment) -> Equipment:
    """``equipment`` with the usual weapon of a class, and with those that only the painted kit has."""
    gear = gear_of(prompt)
    other = next((_OFF_HAND[g] for g in gear if g in _OFF_HAND), None)
    if other and equipment.off_hand == "none":
        equipment = equipment.model_copy(update={"off_hand": other})
    asked = next((g for g in gear if g in _ARMS), None)
    if asked and (asked in ("besta", "chicote") or equipment.weapon == "none"):
        return equipment.model_copy(update={"weapon": _ARMS[asked]})
    return equipment


def tones(prompt: str) -> dict[str, str]:
    """The colours of the clothes that go without saying."""
    text, named = strip_accents(prompt.lower()), read_colors(prompt)[0]
    for words, cloth, cape in _TONES:
        if re.search(words, text):
            return {k: v for k, v in (("cloth", cloth), ("cape", cape)) if k not in named}
    if robe := robe_of(prompt):
        colour = read_colors(f"roupa {robe}")[0].get("cloth")
        return {"cloth": colour, "hat": colour} if colour else {}
    return {}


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


def robed(name: str | None, prompt: str) -> bool:
    """Whether the colour of "manto" goes to the robe of a mage, or that of "capa" to a knight's.

    The painted knights have one cloth for the cape and the tabard."""
    words = {**dict.fromkeys(("mago", "maga", "sacerdotisa"), r"\bmantos?\b"),
             **dict.fromkeys(("cavaleiro", "cavaleira"), r"\b(?:mantos?|capas?|capes?|cloaks?)\b")}
    named = read_colors(prompt)[0]
    return bool(name in words and "cape" in named and "cloth" not in named
                and re.search(words[name], strip_accents(prompt.lower())))


def hat_of(name: str | None, prompt: str) -> str | None:
    """The colour that the text gives to a hood, a hat or a turban, where the figure wears one."""
    return read_colors(prompt)[0].get("hat") if name in HATS else None


def body(figure: Figure) -> BodyProportions:
    """The skeleton of the mannequin that the figures were painted over."""
    return BodyProportions(head=.4255, legs=.335, shoulder_width=.186 * figure.wide, arm_length=.244,
                           limb_radius=.05, bulk=1, height=figure.height)
