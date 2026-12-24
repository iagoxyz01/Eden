"""What a page about a character says of them, read as prose.

An encyclopedia is not a card. It names books, films, publishers and other people, so a word beside
"hair" is rarely the hair. A fact counts here only when the sentence describes something ("cabelo
longo e preto"), when it says that the character does it, or when the page keeps coming back to it.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from spriteforge.domain.prompt import ARCHETYPES, HEAD_WORDS, TWO_BLADES, WEAPON_WORDS, normalise
from spriteforge.fighter.talents import element_of


@dataclass(frozen=True)
class Told:
    attribute: str
    value: str
    passage: str


# Chapters on something else: films, sources, the present day.
_ELSEWHERE = re.compile(
    r"\b(?:cultura|culture|midias?|media|adapta\w+|filmografia|filmography|films?|filmes?|televis\w+|"
    r"video ?games?|jogos?|games?|referencias?|references?|notas?|notes?|ver tambem|see also|"
    r"bibliogra\w+|ligacoes|external|further reading|leitura|modern\w*|legado|legacy|influenc\w+|"
    r"etimolog\w+|etymolog\w+|museus?|museums?|obras?|works|livros?|books?|recepcao|reception|"
    r"desenvolvimento|development|criacao|creation|merchandis\w+|veneracao|worship)\b")
# Sentences on something else inside a good chapter.
_ASIDE = re.compile(
    r"\b(?:19|20)\d\d\b|\b(?:filmes?|films?|movies?|series?|episodios?|episodes?|jogos? de|"
    r"video ?games?|dublad\w+|voiced|ator|atriz|actor|actress|autor\w*|author|editora|publish\w+|"
    r"biografia|biography|livros?|books?|romances?|novel\w*|cursos?|universi\w+|museus?|museum|"
    r"historiador\w*|historians?|courses?|degrees?|students?|required to|diplomas?|estudantes?|"
    r"dreamworks|disney|netflix|capcom)\b")
_HEADING = re.compile(r"^(=+) *([^=\n]+?) *=+$")
_WHO = re.compile(r"\b(?:ele|ela|seus?|suas?|dele|dela|he|she|his|her|him|himself|herself)\b")

_COLOUR = (r"(?:pret[oa]s?|negr[oa]s?|branc[oa]s?|loir[oa]s?|ruiv[oa]s?|castanh[oa]s?|vermelh[oa]s?|"
           r"azu(?:l|is)|verdes?|amarel[oa]s?|dourad[oa]s?|prateados?|prateadas?|rox[oa]s?|rosas?|"
           r"cinzent[oa]s?|cinzas?|grisalh[oa]s?|laranjas?|"
           r"black|white|blond\w*|red|brown|blue|green|yellow|golden|silver|purple|pink|gr[ae]y|"
           r"orange|auburn|crimson|dark|pale)")
_SHAPE = (r"(?:long[oa]s?|curt[oa]s?|compridos?|lis[oa]s?|cachead[oa]s?|crespos?|espetados?|"
          r"presos?|soltos?|trancados?|raspad[oa]s?|"
          r"short|long|spiky|curly|straight|braided|wavy|messy|shaved|tied)")
_FINE = rf"(?:{_COLOUR}|{_SHAPE})"
_GARMENT_PT = (r"(?:quimono|kimono|armadura|tunica|casaco|jaqueta|manto|uniforme|camisa|camiseta|"
               r"vestido|calcas?|capa|colete|saia|traje)")
_GARMENT_EN = (r"(?:kimono|gi|armou?r|tunic|coat|jacket|robes?|uniform|shirt|dress|trousers|pants|"
               r"cape|cloak|vest|skirt|leotard|suit)")
_WEARS = re.compile(r"\b(?:vest\w+|usa(?:va|ndo)?|traj\w+|roupas?|wears?|wearing|wore|dressed|clad|"
                    r"attire|outfit|costume)\b")
_LOOKS: tuple[tuple[str, str, bool], ...] = (  # attribute, words, whether somebody must wear it
    ("hair", rf"cabelos?(?: (?:sao|e|era|bem|muito))? {_FINE}(?:(?: e|,) {_FINE})*", False),
    ("hair", rf"(?:{_FINE}(?:,| and|-)? )+(?:colou?red )?hair\b", False),
    ("eyes", rf"olhos?(?: (?:sao|eram))? {_COLOUR}(?: e {_COLOUR})?", False),
    ("eyes", rf"(?:{_COLOUR}(?:,| and|-)? )+(?:colou?red )?eyes?\b", False),
    ("skin", rf"pele (?:{_COLOUR}|clara|escura|palida|morena|bronzeada)", False),
    ("skin", rf"(?:{_COLOUR}|tanned|fair) skin\b", False),
    ("face", r"cicatriz(?:es)? (?:n[oa]s?|em|sobre|que atravessa) (?:\w+ ){0,2}\w+", False),
    ("face", r"scars? (?:on|over|across|down) (?:his|her|the) (?:\w+ )?\w+", False),
    ("face", rf"barba {_FINE}|{_FINE} beard\b", False),
    ("outfit", rf"{_GARMENT_PT} (?:{_COLOUR}|de \w+|sem mangas)(?: e {_COLOUR})?", True),
    ("outfit", rf"(?:{_COLOUR}|sleeveless|leather|chain)(?: and {_COLOUR})? (?:\w+ )?{_GARMENT_EN}\b",
     True),
)
_WEAPONS = {"sword": "espada", "axe": "machado", "hammer": "martelo", "dagger": "adaga",
            "spear": "lança", "staff": "bastão", "bow": "arco", "rifle": "fuzil",
            "pistol": "pistola"}
_WIELDS = re.compile(
    r"\b(?:usa(?:va|ndo)?|empunha\w*|luta(?:va)? com|armad[oa]s? com|porta(?:va)?|carrega(?:va)?|"
    r"armas?|wields?|wielding|wielded|armed with|carries|carried|weapons?|fights? with)\b")
_STAFF = r"\bbastao|\bbordao|\bcudgel|\brod\b"
_FIGHTS = re.compile(
    r"\b(?:karate|carate|judo|jiu.?jitsu|kung.?fu|wushu|muay ?thai|boxe|boxing|kickbox\w*|taekwondo|"
    r"capoeira|sumo|sambo|ninjutsu|wing chun|krav maga|aikido|kendo|kenjutsu|esgrima|fencing|savate|"
    r"luta livre|wrestling|artes marciais mistas|mixed martial arts|ansatsuken)\b")
_ABLE = re.compile(
    r"\b(?:(?:capaz|capacidade|habilidades?|poder(?:es)?) (?:sobrenatural )?de (?=\w+(?:ar|er|ir|or)\b)|"
    r"consegue (?=\w+(?:ar|er|ir)\b)|"
    r"(?:pode|podia) (?=(?:lancar|controlar|voar|criar|disparar|gerar|mudar|invocar)\b)|"
    r"(?<!not )(?<!un)(?:able|ability|power) to "
    # "taught this power to the monkey" says who got it, not what it does
    r"(?!(?:the|an?|his|her|him|its?|their|them|this|that|these|those|every\w*|any\w*)\b)|"
    r"capable of (?=\w+ing\b)|"
    r"can (?=(?:fire|control|fly|create|shoot|throw|generate|summon|transform)\b))")
_MASTERS = re.compile(
    rf"{_ABLE.pattern}|\b(?:poder(?:es)?|powers?|magias?|magic|chakra|ki|elementos?|element)"
    r"(?: magic[oa]s?)? (?:d[eoa]s?|of|over|to|sobre)\b|"
    r"\b(?:controla(?:va)?|domina(?:va)?|manipula(?:va)?|lanca(?:va)?|dispara(?:va)?|"
    r"controls?|wields?|manipulates?|shoots?|breathes?|throws?|masters?) ")
_TEMPER = re.compile(
    r"\b(?:personalidade|temperamento|carater|comportamento|(?:descrit|conhecid|retratad)[oa] como|"
    r"personality|temper|demeanou?r|(?:described|portrayed|depicted|known) as)\b")
_TRAITS = {  # English words turn into the Portuguese ones of the studio
    r"calm[oa]|calm": "calmo", r"corajos[oa]|valente|brave|courageous": "corajoso",
    r"arrogantes?|arrogant|proud|orgulhos[oa]": "arrogante", r"leal|loyal": "leal",
    r"honrad[oa]|honou?rable": "honrado", r"cruel|cruel|ruthless|impiedos[oa]": "cruel",
    r"travess[oa]|mischievous|playful|brincalh\w+": "travesso", r"seri[oa]|serious|stoic": "sério",
    r"impulsiv[oa]|impulsive|hot-?headed|impacientes?|impatient": "impulsivo",
    r"gentil|gentis|kind|bondos[oa]": "gentil", r"rebeldes?|rebellious": "rebelde",
    r"astut[oa]|cunning|clever|inteligentes?|intelligent": "astuto",
    r"disciplinad[oa]|disciplined": "disciplinado", r"solitari[oa]|solitary|loner": "solitário",
    r"violent[oa]|violent|aggressive|agressiv[oa]": "agressivo", r"timid[oa]|shy": "tímido",
    r"alegres?|cheerful": "alegre", r"confiantes?|confident": "confiante",
}


def chapters(text: str) -> list[str]:
    """The sentences on the character: chapters on films, books and sources are left out."""
    out: list[str] = []
    skipping = 0
    for line in text.split("\n"):
        heading = _HEADING.match(line.strip())
        if heading:
            level = len(heading.group(1))
            if not skipping or level <= skipping:
                skipping = level if _ELSEWHERE.search(normalise(heading.group(2))) else 0
        elif not skipping and line.strip():
            for _ in range(2):  # brackets inside brackets
                line = re.sub(r"\s*\([^()]*\)", "", line)
            line = re.sub(r"\s+", " ", line)
            # "c. 1584" and "J. Silva" do not end a sentence
            out += [s.strip() for s in re.split(r"(?<=[.!?])(?<!\b\w\.)\s+(?=[\"'“«]?[A-ZÀ-Ý0-9])", line)
                    if s.strip()]
    return out


def read(title: str, text: str) -> list[Told]:
    """The facts of the page about ``title``, one by one, the surest of each kind first."""
    names = {w for w in re.findall(r"\w+", normalise(title)) if len(w) > 2}
    sentences = chapters(text)[:400]
    if not sentences:
        return []
    out = [Told("origin", sentences[0][:300], sentences[0])]
    single: dict[str, Told] = {}
    counts: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    sure: set[tuple[str, str]] = set()  # said outright, so that one mention is enough
    able: list[Told] = []

    for i, sentence in enumerate(sentences):
        clean = normalise(sentence)
        if _ASIDE.search(clean) and i:
            continue
        their = bool(_WHO.search(clean) or names & set(re.findall(r"\w+", clean)))
        if i < 5:
            for pattern, _ in ARCHETYPES:
                found = re.search(rf"(?:{pattern})\w*", clean)
                # "the Monkey King" is a name more often than a trade
                if found and not re.search(r"king|queen|\brei|rainha|princ", found.group()):
                    counts["archetype"][found.group()].append(sentence)
                    sure.add(("archetype", found.group()))
        wields = bool(_WIELDS.search(clean))
        for pattern, kind in WEAPON_WORDS:
            if kind == "staff":
                pattern = f"{pattern}|{_STAFF}"
            if kind in _WEAPONS and re.search(pattern, clean):
                counts["weapon"][_WEAPONS[kind]].append(sentence)
                if wields:
                    sure.add(("weapon", _WEAPONS[kind]))
        if any(re.search(p, clean) for p, kind in TWO_BLADES if kind == "sword"):
            counts["two"]["duas espadas"].append(sentence)
        for style in {m.group() for m in _FIGHTS.finditer(clean)}:
            counts["combat_style"][style].append(sentence)
            sure.add(("combat_style", style))
        does = _ABLE.search(clean)
        if does and (their or does.start() < 6):
            # accents are lost in ``clean`` but its letters stay in place
            start = does.end() if len(clean) == len(sentence) else 0
            words = re.split(r"[;:]|,(?!\d)|\.$", sentence[start:])[0].strip(" .,")
            if start and 2 <= len(words.split()) <= 20:
                able.append(Told("abilities", words, sentence))
        # a fire that somebody went through is no power: it must be what is mastered
        masters = _MASTERS.search(clean)
        if masters and (element := element_of(clean[masters.start():masters.end() + 60])):
            counts["powers"][element.label].append(sentence)
            sure.add(("powers", element.label))
        if _TEMPER.search(clean) and their:
            for words, trait in _TRAITS.items():
                if found := re.search(rf"\b(?:{words})\b", clean):
                    portuguese = found.group()[:3] == normalise(trait)[:3]
                    counts["personality"][found.group() if portuguese else trait].append(sentence)
        if not their and not re.match(r"(?:tem|possui|usa|veste)\b", clean):
            continue
        worn = bool(_WEARS.search(clean))
        for attribute, pattern, needs in _LOOKS:
            if attribute not in single and (worn or not needs) and (
                    found := re.search(rf"\b{pattern}", clean)):
                single[attribute] = Told(attribute, found.group(), sentence)
        if worn and "headgear" not in single:
            for pattern, _ in HEAD_WORDS:
                if found := re.search(rf"(?:{_COLOUR} )?(?:{pattern})\w*(?: {_COLOUR}| de \w+)?", clean):
                    single["headgear"] = Told("headgear", found.group().strip(), sentence)
                    break

    out += single.values()
    for attribute, most in (("archetype", 1), ("weapon", 1), ("combat_style", 1), ("powers", 3)):
        ranked = sorted(counts[attribute].items(), key=lambda kv: -len(kv[1]))
        ranked = [(v, where) for v, where in ranked if len(where) > 1 or (attribute, v) in sure]
        if attribute == "weapon" and ranked and ranked[0][0] == "espada" and counts["two"]:
            ranked = [("duas espadas", counts["two"]["duas espadas"])]
        out += [Told(attribute, v, where[0]) for v, where in ranked[:most]]
    if traits := counts["personality"]:
        out.append(Told("personality", ", ".join(list(traits)[:4]), next(iter(traits.values()))[0]))
    return out + able[:6]
