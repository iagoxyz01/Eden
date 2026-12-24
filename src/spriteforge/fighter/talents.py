"""What a text says about how a character fights: an element, a school of fighting, named moves.

The text comes from the card (powers, abilities, moves, fighting style) or from the prompt. It only
chooses among moves that are drawn. A move that it asks for and that nobody drew is reported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from spriteforge.fighter.arms import EXTRA_ARMED, GUN_MOVES
from spriteforge.fighter.clips import EXTRA_CLIPS, FIGHT_CLIPS
from spriteforge.fighter.physique import plain


@dataclass(frozen=True)
class Element:
    name: str
    label: str
    tones: tuple[str, str, str, str]  # from the rim to the core
    sure: str  # words that are enough by themselves
    loose: str = ""  # words that count only beside a word such as "poder" or "golpe"


ELEMENTS: dict[str, Element] = {e.name: e for e in (
    Element("fogo", "Fogo", ("#b3261a", "#ee5a1c", "#ffb02e", "#fff3b8"),
            r"fogo|chamas?|flamejantes?|incendi\w+|magma|lava|fire|flames?|flaming", "sol|calor|heat"),
    Element("gelo", "Gelo", ("#2f6fc0", "#66b7ee", "#b5e6fb", "#ffffff"),
            r"gelo|congela\w*|glacial|criogeni\w+|ice|frost|cryo\w*", "frio|neve|cold|snow"),
    Element("raio", "Raio", ("#3a3fd0", "#4f9bff", "#a9e4ff", "#ffffff"),
            r"raios?|relampagos?|eletric\w+|trov(?:ao|oes)|lightning|thunder|electric\w*",
            "choque|shock"),
    Element("agua", "Água", ("#17458f", "#2a86d6", "#7fd0f2", "#f2fdff"),
            r"hidro\w+|tsunami|maremoto", "agua|ondas?|mar|oceano|water|waves?"),
    Element("vento", "Vento", ("#3f8f7c", "#86d2b6", "#cff3e2", "#ffffff"),
            r"tornados?|furac(?:ao|oes) de vento|ventania", "ventos?|ar|wind|air"),
    Element("terra", "Terra", ("#4c3322", "#8a5f3a", "#c49a62", "#efd9a8"),
            r"terremotos?|geocine\w+|earthquake", "terra|pedras?|rochas?|areia|earth|stone|rock|sand"),
    Element("veneno", "Veneno", ("#2c5c1c", "#5aa52a", "#a6e23c", "#f1ffc0"),
            r"venenos?\w*|toxic\w*|acidos?|poison\w*|venom", ""),
    Element("sombra", "Sombra", ("#120a22", "#3a1766", "#7f3ac6", "#d9a8ff"),
            r"trevas|sombri\w+|escuridao|necromanc\w+|shadow|darkness", "sombras?|morte|alma|dark|void"),
    Element("luz", "Luz", ("#c98a1c", "#ffc93c", "#fff0a0", "#ffffff"),
            r"sagrad[oa]|divin[oa]|celestial|holy|divine", "luz|light|anjo"),
    Element("sangue", "Sangue", ("#4a0710", "#9c1020", "#d93340", "#ffb3a8"),
            r"hemocine\w+|vampir\w+|blood", "sangue"),
)}
_POWER = (r"poder(?:es)?|magias?|golpes?|ataques?|elementos?|elemental|domin\w+|control\w+|manipul\w+|"
          r"usa|lanca|solta|mestre|senhora?|ninjas?|mag[oa]s?|bruxa|guerreir[oa]|punhos?|chutes?|socos?|power|magic|attacks?|element|master|controls?")
_LOOKS = r"cabelos?|olhos?|cor|roupa|quimono|kimono|pele|calca|faixa|capa|hair|eyes?|colou?r"


@dataclass(frozen=True)
class School:
    name: str
    label: str
    asked_by: str
    moves: tuple[str, ...]
    instead: dict[str, str] = field(default_factory=dict)  # usual move -> how this school does it


SCHOOLS: dict[str, School] = {s.name: s for s in (
    School("boxe", "Boxe", r"boxe|boxead\w+|boxer|boxing|pugilis\w+",
           ("body_blow", "weave_uppercut", "rush_combo", "hundred_fists", "backfist", "elbow_strike",
            "headbutt", "shoulder_charge"),
           {"hook_punch": "body_blow", "uppercut": "weave_uppercut",
            "special_barrage": "hundred_fists", "special_spin_kick": "rush_combo",
            "special_rush": "shoulder_charge"}),
    School("muay_thai", "Muay thai", r"muay ?thai|boxe tailandes|thai",
           ("elbow_strike", "high_knee", "roundhouse", "flying_knee", "double_kick", "spin_heel",
            "rush_combo", "headbutt"),
           {"hook_punch": "elbow_strike", "medium_kick": "roundhouse", "special_rush": "flying_knee"}),
    School("chutes", "Chutes",
           r"taekwondo|tae kwon do|savate|chutador\w*|mestre (?:de|em|dos) chutes?|kicker",
           ("double_kick", "roundhouse", "flat_kick", "spin_heel", "dive_kick", "flip_kick",
            "slide_kick", "flying_knee"),
           {"medium_kick": "flat_kick", "heavy_kick": "spin_heel", "special_barrage": "double_kick",
            "special_uppercut": "flip_kick"}),
    School("capoeira", "Capoeira", r"capoeir\w*",
           ("spin_heel", "flip_kick", "slide_kick", "double_kick", "dive_kick", "rolling_attack",
            "headbutt"),
           {"heavy_kick": "spin_heel", "special_uppercut": "flip_kick",
            "special_rush": "slide_kick"}),
    School("agarrao", "Agarrão", r"luta livre|wrestl\w+|grappler|agarrao|agarroes|judo\w*|jiu.?jitsu|"
           r"sambo|sumo\w*",
           ("power_slam", "lariat", "headbutt", "clap", "ground_slam", "shoulder_charge", "torpedo",
            "double_palm", "giant_stomp"),
           {"special_spin_kick": "lariat", "special_rush": "shoulder_charge",
            "special_barrage": "ground_slam"}),
    School("kung_fu", "Kung fu", r"kung.?fu|wushu|wing chun|shaolin",
           ("double_palm", "hundred_fists", "backfist", "flip_kick", "spin_heel", "elbow_strike",
            "dive_kick"),
           {"heavy_punch": "double_palm", "special_barrage": "hundred_fists"}),
    School("ninja", "Ninja", r"ninjas?|ninjutsu|shinobi",
           ("slide_kick", "dive_kick", "flip_kick", "rolling_attack", "backfist", "rush_combo"),
           {"special_rush": "slide_kick"}),
    School("selvagem", "Selvagem", r"selvage\w+|feral|bestial|brutal",
           ("headbutt", "hammer_fist", "bite", "pounce", "clap", "rolling_attack", "claw_rake"),
           {"hook_punch": "headbutt", "special_rush": "pounce"}),
)}

# Words of a move -> clips that show it, best first. The first rule that matches wins.
_MOVES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"transforma\w*|forma final|despertar|modo (?:furia|deus|demonio)", ("transform",)),
    (r"combo (?:supremo|final|cinematografico)|sequencia suprema", ("super_combo",)),
    (r"supremo|ultimate|super|raio de energia|rajada|laser|beam", ("super_beam",)),
    (r"rasteir[ao] de energia|onda (?:rasteira|no chao|de choque)|shockwave",
     ("low_wave", "ground_slam")),
    (r"bolas?|projet\w+|esferas?|disparo|hadou?ken|fireball|projectile|ondas?|"
     r"lanca[- ]chamas|sopro|lancas? de",
     ("special_projectile", "low_wave", "super_beam")),
    (r"cotovel\w+|elbow", ("elbow_strike",)),
    (r"joelh\w+|knee", ("flying_knee", "high_knee", "knee_strike")),
    (r"cabecad\w+|headbutt", ("headbutt",)),
    (r"mordid\w+|bite", ("bite",)),
    (r"garras?|arranh\w+|claws?", ("claw_rake", "claw_rise")),
    (r"bote|pounce", ("pounce",)),
    (r"carrinho|desliz\w+|slide", ("slide_kick",)),
    (r"rasteira|sweep", ("sweep",)),
    (r"mortal|flip|flash kick", ("flip_kick",)),
    (r"mergulho|dive|voadora", ("dive_kick", "air_kick")),
    (r"chutes? (?:girator\w+|furacao|rodad\w+|tornado)|furacao|tornado|spin\w* kick",
     ("special_spin_kick", "spin_heel")),
    (r"chutes? dupl\w+|dois chutes|double kick", ("double_kick",)),
    (r"machado|axe kick", ("axe_kick",)),
    (r"chute (?:circular|baixo)|roundhouse|low kick", ("roundhouse",)),
    (r"chute lateral|side kick", ("flat_kick",)),
    (r"esquiva|weave", ("weave_uppercut",)),
    (r"no corpo|figado|body blow|liver", ("body_blow",)),
    (r"chutes?|kick", ("heavy_kick", "spin_heel", "double_kick", "medium_kick")),
    (r"cem socos|mil socos|socos? rapid\w+|sequencia|metralh\w+|barrage|combo|hundred",
     ("hundred_fists", "rush_combo", "special_barrage")),
    (r"uppercut|ascendente|gancho|shoryuken|para (?:o alto|cima)|rising",
     ("special_uppercut", "uppercut")),
    (r"palmad?a?s?|palm", ("double_palm", "clap")),
    (r"pis(?:ao|oes|ada)|stomp", ("giant_stomp",)),
    (r"terremoto|quake|pancada|esmag\w+|slam|martel\w+|hammer", ("ground_slam", "hammer_fist", "clap")),
    (r"lariat|bracos? girator\w+|giro|girator\w+|pi[aã]o", ("lariat", "backfist")),
    (r"torpedo|foguete|cabeca voadora", ("torpedo",)),
    (r"rolante|rolamento|rolling", ("rolling_attack",)),
    (r"ombro|carga|tackle|charge", ("shoulder_charge", "special_rush")),
    (r"investida|avanco|dash|rush|corrida", ("special_rush", "rush_combo", "shoulder_charge")),
    (r"arremesso|agarr\w+|throw|grab|suplex|pilao|slam", ("power_slam", "throw", "grab")),
    (r"contra.?ataque|contra.?golpe|parry|counter", ("parry",)),
    (r"aura|carreg\w+|concentr\w+|transform\w+|charge up", ("super_charge",)),
    (r"socos?|punhos?|murros?|punch|fist", ("heavy_punch", "backfist", "hammer_fist", "hook_punch")),
)
_LISTS = re.compile(
    r"\b(golpes?(?: especiais)?|especiais|movimentos|ataques|habilidades?|poder(?:es)?|"
    r"moves|attacks|abilities|powers?|skills)\s*[:=]\s*([^\n]+?)"
    r"(?=[.;]?\s*\b[\w ]{3,24}[:=]|[.\n]|$)", re.I)


@dataclass(frozen=True)
class Talents:
    element: Element | None = None
    school: School | None = None
    names: dict[str, str] = field(default_factory=dict)  # clip -> what this character calls it
    unknown: tuple[str, ...] = ()  # moves asked for that no drawing shows


def element_of(text: str) -> Element | None:
    """The element named first. "Olhos de fogo" describes a look, not a power."""
    clean = plain(text)
    found: list[tuple[int, str]] = []
    for e in ELEMENTS.values():
        for match in re.finditer(rf"\b(?:{e.sure})\b", clean):
            if not re.search(rf"\b(?:{_LOOKS})(?: \w+){{0,2}} $", clean[:match.start()]):
                found.append((match.start(), e.name))
        if e.loose:
            near = re.search(rf"\b(?:{_POWER})(?:[ :,]+\w+){{0,3}}?[ :,]+(?:{e.loose})\b", clean)
            if near:
                found.append((near.end(), e.name))
    return ELEMENTS[min(found)[1]] if found else None


def school_of(text: str) -> School | None:
    clean = plain(text)
    return next((s for s in SCHOOLS.values() if re.search(rf"\b(?:{s.asked_by})\b", clean)), None)


def _asked(text: str) -> list[tuple[str, bool]]:
    """Moves listed in a text, and whether the list is one of moves rather than of powers."""
    out = []
    for match in _LISTS.finditer(text):
        sure = not re.match(r"poder|power|habil|abil|skill", plain(match.group(1)))
        out += [(t.strip(" .-•"), sure) for t in re.split(r"[;,•|/]| e | and ", match.group(2))
                if t.strip(" .-•")]
    return out


def talents_of(text: str) -> Talents:
    names: dict[str, str] = {}
    unknown = []
    for asked, sure in _asked(text)[:24]:
        title = re.split(r"\s*[(–]|\s-\s", asked)[0].strip() or asked
        clean = plain(asked)
        clip = next((c for pattern, clips in _MOVES if re.search(rf"\b(?:{pattern})\b", clean)
                     for c in clips if c not in names), None)
        if clip:
            names[clip] = title[:60]
        elif sure:
            unknown.append(title[:60])
    return Talents(element_of(text), school_of(text), names, tuple(unknown))


def told(prompt: str, talents: str = "") -> Talents:
    """The same reading for whoever paints, names or plays the fighter."""
    return talents_of(f"{prompt}\n{talents}")


def from_card(attributes: dict[str, str | float | bool | list[str]]) -> str:
    """The part of a card that says how someone fights, as the text that ``talents_of`` reads."""
    labels = {"combat_style": "Estilo de luta", "powers": "Poderes", "abilities": "Habilidades",
              "moves": "Golpes"}
    lines = []
    for key, label in labels.items():
        value = attributes.get(key)
        if value:
            lines.append(f"{label}: " + ("; ".join(value) if isinstance(value, list) else str(value)))
    return "\n".join(lines)[:4000]


def known_moves() -> set[str]:
    return {*FIGHT_CLIPS, *EXTRA_CLIPS, *EXTRA_ARMED, *GUN_MOVES}
