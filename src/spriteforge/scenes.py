"""The places of the side-view games: what one sees, walks on and meets there."""

from __future__ import annotations

import re
from dataclasses import dataclass

from spriteforge.domain.prompt import normalise

Thing = tuple[str, int, int]  # what to draw, and the size of its picture
# What lies on the ground of a place, for show: nobody bumps into it. The first ones are small.
TRIMMINGS: dict[str, tuple[Thing, ...]] = {
    "floresta": (("flores", 32, 28), ("pedra", 32, 24), ("arbusto", 48, 30), ("toco de árvore", 44, 32),
                 ("placa de madeira", 32, 40)),
    "deserto": (("osso", 28, 20), ("pedra", 32, 24), ("crânio", 28, 26), ("vaso", 26, 30)),
    "neve": (("pedra", 32, 24), ("cristal de gelo", 36, 36), ("toco de árvore", 44, 32)),
    "caverna": (("pedra", 32, 24), ("cristal roxo", 36, 36), ("crânio", 28, 26), ("osso", 28, 20),
                ("cristal azul", 36, 36)),
    "vulcão": (("pedra", 32, 24), ("crânio", 28, 26), ("osso", 28, 20), ("cristal vermelho", 36, 36)),
    "noite": (("pedra", 32, 24), ("abóbora", 28, 28), ("arbusto", 48, 30), ("toco de árvore", 44, 32)),
    "cidade": (("hidrante", 26, 32), ("cone", 24, 26), ("lixeira", 32, 40), ("poste de luz", 40, 84),
               ("banco de praça", 56, 34)),
    "por do sol": (("pedra", 32, 24), ("arbusto", 48, 30), ("placa de madeira", 32, 40)),
    "praia": (("concha", 24, 20), ("balde", 26, 26), ("castelo de areia", 44, 38),
              ("prancha de surf", 28, 60), ("coral", 32, 28)),
    "pântano": (("pedra", 32, 24), ("arbusto", 48, 30), ("toco de árvore", 44, 32), ("alga", 28, 36)),
    "castelo": (("vaso", 26, 30), ("barril", 32, 38), ("candelabro", 36, 52), ("estátua", 40, 68)),
    "cemitério": (("abóbora", 28, 28), ("lápide", 40, 42), ("osso", 28, 20), ("lápide", 32, 34),
                  ("caixão", 36, 40)),
    "selva": (("flores", 32, 28), ("pedra", 32, 24), ("arbusto", 48, 30), ("totem", 40, 64)),
    "fábrica": (("lixeira", 32, 40), ("cone", 24, 26), ("engrenagem", 32, 32), ("barril", 32, 38)),
    "nas nuvens": (("flores", 32, 28), ("vaso", 26, 30), ("estátua", 40, 68)),
    "outono": (("abóbora", 28, 28), ("pedra", 32, 24), ("tronco caído", 52, 36),
               ("espantalho", 44, 60)),
}

# The light of a place falls on its ground too (red, green, blue); by day it stays as drawn.
LIGHT = {"noite": (0.52, 0.62, 0.92), "caverna": (0.58, 0.55, 0.78), "vulcão": (0.62, 0.40, 0.42),
         "cidade": (0.74, 0.62, 0.86), "por do sol": (1.0, 0.82, 0.78), "pântano": (0.80, 0.86, 0.80),
         "cemitério": (0.60, 0.54, 0.86), "fábrica": (0.92, 0.80, 0.80), "castelo": (0.96, 0.94, 0.92)}
ACCENTED = {"vulcao": "Vulcão", "pantano": "Pântano", "cemiterio": "Cemitério", "fabrica": "Fábrica"}


@dataclass(frozen=True)
class Scene:
    """A place: what one sees, walks on and meets there."""

    name: str
    words: str
    title: str  # as in "Reino da neve"
    background: str
    ground: str
    decor: tuple[str, int, int]
    walker: str
    spiked: str
    slow: str
    flyer: str
    boss: str
    soldier: str  # the one on foot in the shooter

    @property
    def label(self) -> str:
        return ACCENTED.get(self.name, self.name.capitalize())


SCENES = {s.name: s for s in (
    Scene("floresta", r"florestas?|bosques?|forest|campos?",
          "da floresta", "floresta", "grama sobre terra",
          ("arvore", 72, 80), "cogumelo", "tartaruga", "slime verde", "morcego", "rei cogumelo",
          "goblin"),
    Scene("deserto", r"desertos?|desert|dunas?",
          "do deserto", "deserto", "areia sobre terra",
          ("cacto", 56, 64), "escorpião", "ouriço", "cobra", "olho voador", "escorpião gigante",
          "múmia"),
    Scene("neve", r"neves?|nevad[oa]|gelo|inverno|snow|ice|winter",
          "da neve", "neve", "neve sobre terra",
          ("pinheiro", 60, 80), "pinguim", "ouriço azul", "slime azul", "morcego branco",
          "golem de gelo", "esqueleto sem arma"),
    Scene("caverna", r"cavernas?|masmorras?|cave|dungeon",
          "da caverna", "caverna", "pedra",
          ("tocha", 32, 56), "aranha", "tartaruga cinza", "slime roxo", "morcego", "golem de pedra",
          "esqueleto sem arma"),
    Scene("vulcao", r"vulc(?:ao|oes)|lava|magma|inferno|volcano|hell",
          "do vulcão", "vulcão", "pedra escura",
          ("arvore seca", 72, 80), "caranguejo", "ouriço vermelho", "slime vermelho", "morcego vermelho",
          "dragão vermelho", "demônio sem arma"),
    Scene("noite", r"noites?|night",
          "da noite", "noite", "grama sobre terra",
          ("arvore seca", 72, 80), "zumbi sem arma", "tartaruga roxa", "aranha", "fantasma",
          "fantasma gigante", "zumbi sem arma"),
    Scene("cidade", r"cidades?|city|metropole",
          "da cidade", "cidade", "tijolo",
          ("barril", 36, 40), "zumbi sem arma", "ouriço cinza", "slime roxo", "drone vermelho",
          "robô gigante", "zumbi sem arma"),
    Scene("praia", r"praias?|litoral|ilhas?|beach|island",
          "da praia", "praia", "areia",
          ("palmeira", 64, 80), "caranguejo", "tartaruga verde", "slime amarelo", "tucano",
          "caranguejo gigante", "pirata sem arma"),
    Scene("pantano", r"pantanos?|brejos?|mangues?|swamp",
          "do pântano", "pântano", "grama sobre lama",
          ("arvore morta", 72, 80), "sapo", "tartaruga", "slime verde", "libélula",
          "crocodilo gigante", "zumbi sem arma"),
    Scene("castelo", r"castelos?|fortalezas?|castle",
          "do castelo", "castelo", "pedra",
          ("coluna", 40, 72), "esqueleto sem arma", "ouriço cinza", "rato", "fantasma",
          "cavaleiro negro com espada gigante", "esqueleto sem arma"),
    Scene("cemiterio", r"cemiterios?|graveyard|cemetery",
          "do cemitério", "cemitério", "grama sobre terra",
          ("arvore morta", 72, 80), "zumbi sem arma", "tartaruga roxa", "aranha", "fantasma",
          "fantasma gigante", "esqueleto sem arma"),
    Scene("selva", r"selvas?|amazonia|jungle",
          "da selva", "selva", "grama sobre terra",
          ("bambu", 40, 72), "macaco", "ouriço", "cobra", "tucano", "gorila gigante",
          "goblin"),
    Scene("fabrica", r"fabricas?|usinas?|factory",
          "da fábrica", "fábrica", "metal",
          ("engrenagem", 48, 48), "robô sem arma", "ouriço azul", "slime roxo", "drone vermelho",
          "robô gigante", "robô sem arma"),
    Scene("nuvens", r"nuvens|ceus?|clouds|sky",
          "das nuvens", "nas nuvens", "nuvem",
          ("coluna", 40, 72), "coelho", "ouriço amarelo", "slime azul", "abelha",
          "águia gigante", "goblin"),
    Scene("outono", r"outono|autumn",
          "do outono", "outono", "folhas sobre terra",
          ("toco de árvore", 48, 36), "raposa", "ouriço", "aranha marrom", "coruja",
          "urso gigante", "goblin"),
)}


def find_scene(text: str) -> str:
    """The place that a text names after "no", "na", "em"...: "raposa ninja na neve"."""
    for scene in SCENES.values():
        if re.search(rf"\b(?:no|na|nos|nas|em|numa?|in|on|at)(?: the| an?| uma?)? (?:{scene.words})\b",
                     normalise(text)):
            return scene.name
    return ""


def find_place(name: str) -> Scene:
    """The place with this name, or one of its other names."""
    text = normalise(name)
    place = SCENES.get(text) or next(
        (s for s in SCENES.values() if re.search(rf"\b(?:{s.words})\b", text)), None)
    if place is None:
        raise ValueError(f"não conheço o cenário {name!r}; há: {', '.join(SCENES)}")
    return place


@dataclass(frozen=True)
class Flight:
    """A place of the game with a ship, which has no ground."""

    name: str
    label: str
    words: str
    ships: str  # those that go there when the text names no place
    title: str
    background: str
    hero: str
    shooters: tuple[str, str]
    swarm: str
    drifter: str  # slow and hard
    fast: str
    boss: str


FLIGHTS = {f.name: f for f in (
    Flight("espaco", "Espaço", r"espaco|space|galaxia|orbita", "", "Cinturão de asteroides", "espaço",
           "nave espacial azul", ("nave espacial vermelha", "ovni verde"), "drone", "asteroide girando",
           "missil", "encouraçado espacial"),
    Flight("mar", "Fundo do mar", r"(?:fundo do )?mar|oceano|sea|ocean|underwater",
           r"submarinos?|submarine", "Mergulho no recife", "fundo do mar", "submarino amarelo",
           ("submarino vermelho", "polvo vermelho"), "peixe", "água-viva roxa", "torpedo",
           "polvo gigante"),
    Flight("ceu", "Céu", r"ceu|sky|nuvens|clouds", r"aviao|avioes|helicopteros?|dirigivel|baloes|balao|"
           r"(?:air)?planes?|helicopter|airship", "Batalha nas nuvens", "nuvens", "avião vermelho",
           ("avião azul", "helicóptero"), "águia", "balão", "missil", "dirigível de guerra"),
    Flight("entardecer", "Entardecer", r"entardecer|por do sol|sunset|dusk", "", "Voo ao entardecer",
           "ceu ao por do sol", "avião azul", ("avião preto", "drone vermelho"), "corvo", "balão",
           "missil", "dragão vermelho"),
    Flight("cidade", "Cidade", r"cidade|city", "", "Noite sobre a cidade", "cidade",
           "nave espacial azul", ("ovni verde", "drone vermelho"), "morcego", "balão", "missil",
           "helicóptero de guerra"),
    Flight("caverna", "Caverna", r"cavernas?|caves?|cavern", "", "Túnel de cristal",
           "caverna de cristal", "nave espacial verde", ("drone vermelho", "olho voador"), "morcego",
           "pedra girando", "missil", "dragão roxo"),
)}


def find_flight(text: str) -> str:
    """Where a ship flies: the place its text names, or the one it is made for."""
    words = normalise(text)
    for flight in FLIGHTS.values():
        if re.search(r"\b(?:no|na|nos|nas|em|ao|sobre|in|on|at|over)(?: the| an?| uma?)? "
                     rf"(?:{flight.words})\b", words):
            return flight.name
    return next((f.name for f in FLIGHTS.values()
                 if f.ships and re.match(rf"(?:(?:uma?|an?|o|the) )?(?:{f.ships})\b", words)), "")


def find_way(name: str) -> Flight:
    """The place in the air with this name, or one of its other names."""
    text = normalise(name)
    flight = FLIGHTS.get(text) or next(
        (f for f in FLIGHTS.values() if re.search(rf"\b(?:{f.words})\b", text)), None)
    if flight is None:
        raise ValueError(f"a nave não voa em {name!r}; há: {', '.join(FLIGHTS)}")
    return flight
