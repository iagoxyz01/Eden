"""The bodies that a painted fighter can have, and how the text of a character asks for one."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from spriteforge.domain.character_spec import BodyProportions, Hair


@dataclass(frozen=True)
class Physique:
    """One body. Proportions are fractions of its own height; ``height`` is against ``atletico``."""

    name: str
    label: str
    height: float
    body: BodyProportions
    who: str  # how the image model is told about the body
    hair: Hair
    asked_by: str = ""
    beard: bool = False
    belly: float = 0.0  # radius, in body heights
    snout: float = 0.0  # how far the face goes on in front of the nose of the skeleton
    neck: float = 0.0  # radius of a neck as wide as the shoulders of a gorilla
    mane: bool = False  # hair that falls over the shoulders moves with the head
    arm_from: str = ""  # the pose that lends its arms to a mixed body that stands or walks
    avoid: str = ""
    hide: str = ""  # colour of the fur, scales or metal; only creatures have one

    @property
    def creature(self) -> bool:
        return bool(self.hide)

    @property
    def red(self) -> bool:
        """A strong red hide, which is close to the colour of the sash."""
        r, g, b = (int(self.hide[i:i + 2], 16) if self.hide else 0 for i in (1, 3, 5))
        return r > 2.5 * max(g, b)


def _body(head: float, legs: float, arms: float, shoulders: float, bulk: float) -> BodyProportions:
    return BodyProportions(head=head, legs=legs, arm_length=arms, shoulder_width=shoulders,
                           limb_radius=0.04, bulk=bulk)


# "pequeno" and "alto" also describe shields, voices and jumps, so they need a person next to them.
_PERSON = r"(?:lutador|personagem|homem|mestre|senhor|corpo|cara|mulher|lutadora) (?:muito )?"
_TALL = r"(?:(?<!salto )(?<!voz )alt[oa](?! velocidade| nivel)|tall)"
_SHORT = r"baixinh[oa]|anao|" + _PERSON + r"(?:pequen[oa]|baix[oa])|short man|small man|dwarf"
_BEAST = _body(.15, .46, .42, .27, 1.3)
_LEAN = _body(.145, .49, .41, .23, 1.05)
_HEAVY = _body(.15, .43, .45, .30, 1.45)


_HUGE = r"gigantes?|gigantesc[oa]|colossal|giant"
_BEING = (r"homem|mulher|monstro|criatura|ser|lutadora?|guerreir[oa]|fera|besta|humanoide|corpo|"
          r"personagem|raca|especie|tipo|filh[oa]|estilo")


def _beast(name: str, label: str, words: str, hide: str, asked_by: str, height: float = 1.1,
           body: BodyProportions = _BEAST, snout: float = 0.0, neck: float = 0.055,
           mane: bool = False, arm_from: str = "") -> Physique:
    return Physique(name, label, height, body, words, "none", asked_by, hide=hide, snout=snout,
                    neck=neck, mane=mane, arm_from=arm_from,
                    avoid="human face, human skin, shirt, jacket, hair, tail, two heads")


_CREATURES = (
    _beast("gorila", "Gorila", "anthropomorphic gorilla, furry male, gorilla head, black fur, huge arms",
           "#34343d", r"goril[ao]s?|gorilla|macac[oa]", 1.16, _HEAVY, neck=.095,
           arm_from="jump_up"),
    _beast("crocodilo", "Crocodilo", "anthropomorphic crocodile, furry male, crocodile head, scales",
           "#4f7a3a", r"cro[ck]odil[oe]|crovodilo|jacare|alligator|repti\w*|lagarto", 1.1,
           snout=.15, neck=.075, arm_from="jump_down"),
    _beast("leao", "Leão", "anthropomorphic lion, furry male, lion head, big brown mane, golden fur",
           "#d9a04a", r"lea(?:o|oes)|leoa|lion", 1.12, snout=.02, mane=True),
    _beast("lobo", "Lobo", "anthropomorphic wolf, werewolf, furry male, wolf head, grey fur, claws",
           "#7d8796", r"lob[oa]|lobisomem|wolf|werewolf|cao|cachorro", 1.06, _LEAN, snout=.06),
    _beast("dragao", "Dragão", "anthropomorphic dragon, furry male, dragon head, long snout, horns, "
           "red scales, yellow belly, claws, toe claws",
           "#b32d2a", r"drag(?:ao|oes|on)|draconic\w*", 1.18, snout=.16, neck=.085),
    _beast("robo", "Robô", "robot, humanoid robot, mecha, white metal armor, joints, glowing blue visor",
           "#b9c6d6", r"robos?|robot|androide|android|mecha|automato", 1.08),
    _beast("demonio", "Demônio", "demon, oni, 1boy, red skin, black horns, fangs, "
           "glowing yellow eyes, black claws, toe claws",
           "#c23a35", r"demoni[oa]|diabo|oni|demon|devil|capeta", 1.12),
    _beast("esqueleto", "Esqueleto", "skeleton, skull, ribs, bones, undead, glowing eyes, no humans",
           "#e4dcc2", r"esqueleto|caveira|skeleton|ossos?", 1.0, _LEAN),
    _beast("tubarao", "Tubarão", "anthropomorphic shark, furry male, shark head, fin, blue skin",
           "#56789a", r"tubar(?:ao|oes)|shark", 1.12, snout=.07, neck=.085),
    _beast("touro", "Touro", "minotaur, furry male, bull head, bull horns, brown fur, nose ring",
           "#6e4028", r"touro|minotauro|boi|bull|minotaur", 1.2, _HEAVY, snout=.05, neck=.09),
    _beast("golem", "Golem de pedra", "golem, stone monster, rock body, glowing blue runes, huge arms",
           "#80808a", r"golem|pedra|rocha|stone", 1.24, _HEAVY, neck=.08),
    _beast("tigre", "Tigre", "anthropomorphic tiger, furry male, tiger head, orange fur, black stripes",
           "#e07a28", r"tigres?a?|tiger", 1.08, snout=.03),
)
PHYSIQUES = {p.name: p for p in (
    Physique("atletico", "Atlético", 1.0, _body(.135, .50, .40, .23, 1.0),
             "1boy, young man, muscular", "spiky"),
    Physique("crianca", "Criança", 0.7, _body(.19, .42, .38, .22, 1.0),
             "1boy, child, short stature, big head, tousled hair", "short",
             r"criancas?|menin[oa]s?|menininh[oa]|garotinh[oa]|gurizinho|child|kid|little (?:boy|girl)",
             avoid="tall, beard, old, long legs"),
    Physique("feminino", "Mulher ágil", 0.94, _body(.138, .52, .385, .19, .84),
             "1girl, young woman, slender, toned arms", "ponytail",
             r"lutadora|guerreira|mulher|feminin[oa]|garota|moca|\w*heroina|princesa|rainha|bruxa|"
             r"feiticeira|elfa|vampira|anja|maga|ladra|ladina|monja|deusa|fada|dama|senhora|amazona|valquiria|cleopatra|"
             r"velhinha|idosa|gigantas?|grandona|palhaca|india|cowgirl|"
             r"(?:^|(?<=uma ))(?:velha|ancia|loira|ruiva|morena|negra)|"
             r"(?:espadachim|samurai|ronin|ninja|pirata|policial|cientista|artista|ciborgue|agente|"
             r"detetive|chefe|atleta|surfista|motociclista|personagem|militar|xerife|mercenaria) "
             r"(?:loira|ruiva|morena|negra|japonesa|chinesa|brasileira|bonita|linda|musculosa)|"
             r"kunoichi|bailarina|dancarina|sacerdotisa|assassina|soldada|"
             r"(?:arqu|aventur|caval|mosquet|pistol|curand|ferr|marinh|guerrilh|bomb|enferm|cozinh|pad|"
             r"vaqu|engenh|fazend|garimp|roqu|"
             r"motoqu|grafit|faxin)eira|garconete|chefona|empresaria|mafiosa|"
             r"(?:policial|soldado|pirata|ninja|astronauta|zumbi|motociclista|"
             r"cientista|mercenari[oa]) feminina|(?<!clinica )medica|"
             r"(?:\w{3,}(?:ista|ante|ente)|policial) (?:loir|ruiv|moren|negr|alt|magr|baixinh)a|"
             r"paladina|cleriga|barda|barbara|templaria|camponesa|duquesa|baronesa|druidesa|"
             r"sorceress|priestess|huntress|enchantress|"
             r"professora|imperatriz|noiva|freira|"
             r"(?!voadora|metralhadora|motosserradora|furadora)\w{2,}[aei]dora|woman|heroine|princess|queen|witch|female|girl",
             avoid="1boy, cleavage, bare legs, navel, midriff, very muscular"),
    Physique("gigante", "Gigante musculoso", 1.24, _body(.12, .48, .42, .30, 1.42),
             "1boy, mature man, giant, huge muscles, broad shoulders",
             "short",
             _HUGE + "|" + _PERSON + r"enorme|brutamontes|"
             r"musculos[oa]|bombad[oa]|parrud[oa]|grandalhao|muito forte|"
             r"huge man|hulking",
             beard=True, avoid="slim, teenager, bare chest"),
    Physique("pesado", "Pesado", 1.04, _body(.14, .43, .39, .29, 1.42),
             "1boy, fat man, sumo wrestler, big belly, thick arms",
             "topknot", r"gord[oa]|gordinh[oa]|gorduch[oa]|sumo|barrigud[oa]|obes[oa]|corpulent[oa]|"
             + _PERSON + r"pesad[oa]|fat|chubby|sumo wrestler",
             belly=.15, avoid="slim, abs, bare chest"),
    Physique("baixinho", "Baixinho", 0.72, _body(.19, .42, .38, .22, 1.0),
             "1boy, old man, short stature, big head, thick eyebrows",
             "short", _SHORT + r"|velhinh[oa]|idos[oa]|anciao|" + _PERSON + r"velh[oa]|"
             r"velh[oa] (?:mestr[ea]|lutadora?|homem|mulher|senhora?)|old man",
             beard=True, avoid="tall, young, long legs"),
    Physique("alto", "Alto e magro", 1.14, _body(.12, .53, .43, .20, .78),
             "1boy, young man, tall, slim, lanky, long legs", "short",
             r"magr[oa]|magrel[oa]|esgui[oa]|" + _TALL + r"|slim|skinny|lanky",
             avoid="very muscular, short legs"),
    *_CREATURES,
)}
DEFAULT = "atletico"
# A skull on a staff or a lion on a shield is a decoration.
_WORN = (r"cajado|escudo|camis\w+|peito|roupa|capa|chapeu|elmo|capacete|cinto|jaqueta|costas|"
         r"ombro|braco|espada|martelo|machado|anel|colar|manto|tunica|bone")
LOWEST, HIGHEST = 0.6, 1.5


def plain(text: str) -> str:
    """Lower case without accents."""
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"\b(?:vov|av)ó(?=s?\b)", "velhinha", text)  # only the accent tells her from "vovô"
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def stature_of(prompt: str, physique: Physique) -> float:
    """Height against a standard fighter: from metres when the text has them, or from words."""
    text = plain(prompt)
    metres = re.search(r"\b([12])[.,](\d{1,2}) ?m\b|\b(1\d\d|2[0-4]\d) ?cm\b", text)
    if metres:
        tall = float(f"{metres[1]}.{metres[2]}") if metres[1] else int(metres[3]) / 100
        return round(min(HIGHEST, max(LOWEST, tall / 1.78)), 3)
    size = physique.height
    if physique.creature and re.search(
            rf"\b(?:{_HUGE}|(?:{physique.asked_by}) enorme|huge (?:{physique.asked_by}))\b", text):
        size *= 1.24
    elif physique.name != "crianca" and re.search(r"\b(?:criancas?|menin[oa]s?|child|kid)\b", text):
        size *= 0.78
    if physique.name != "alto" and re.search(rf"\b{_TALL}\b", text):
        size *= 1.12
    if physique.name not in ("baixinho", "crianca") and re.search(rf"\b(?:{_SHORT})\b", text):
        size *= 0.8
    return round(size, 3)


def physique_of(prompt: str) -> Physique:
    """The body that the text asks for. A giant gorilla is a gorilla; dragon wings are not a dragon."""
    text = plain(prompt)
    asked = sorted((p for p in PHYSIQUES.values() if p.asked_by), key=lambda p: not p.creature)
    for physique in asked:
        for match in re.finditer(rf"\b(?:{physique.asked_by})\b", text):
            owner = re.search(r"(\w+) (?:de|do|da) $", text[:match.start()])
            thing = bool((owner and not re.fullmatch(_BEING, owner[1]))
                         or re.match(r" (?:wings?|tail|tattoo|hammer|sword)\b", text[match.end():])
                         or re.match(rf" n[oa]s? (?:{_WORN})\b", text[match.end():])) or (
                physique.name == "esqueleto" and text[:match.start()].endswith(("com ", "com uma ")))
            if not (physique.creature and thing):
                return _her_build(text) if physique.name == "feminino" else physique
    return PHYSIQUES[DEFAULT]


def is_woman(prompt: str) -> bool:
    return bool(re.search(rf"\b(?:{PHYSIQUES['feminino'].asked_by})\b", plain(prompt)))


def _her_build(text: str) -> Physique:
    """A strong, giant or heavy woman has the body of one, and not the agile one."""
    strong = rf"{PHYSIQUES['gigante'].asked_by}|gigantas?|enorme|grandona|fortona|muscular"
    for name, words in (("gigante", strong), ("pesado", PHYSIQUES["pesado"].asked_by)):
        if re.search(rf"\b(?:{words})\b", text):
            return PHYSIQUES[name]
    return PHYSIQUES["feminino"]


def stand_in(physique: Physique, prompt: str, drawn: bool = False) -> tuple[Physique, list[str]]:
    """The person that plays a demon with no drawings, and what that person wears on the head.

    The ``drawn`` demon is a man, so a she-demon is still a woman with horns.
    """
    if physique.name != "demonio":
        return physique, []
    text = plain(prompt)
    who = next((name for name in ("feminino", "gigante")
                if re.search(rf"\b(?:{PHYSIQUES[name].asked_by})\b", text)), DEFAULT)
    if drawn and who != "feminino":
        return physique, []
    return PHYSIQUES[who], ["chifres"]
