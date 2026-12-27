"""A whole cast for a painted game: common enemies, a boss and, in a village, the people who live there.

Every member is an ordinary request, so a game can ask for one more at any time and gets the same
drawing again for the same seed. The numbers for the game are a starting point, not a rule.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

from spriteforge.domain.genres import get_genre
from spriteforge.domain.metadata import GenerationRequest, Role
from spriteforge.overworld.cast import games


@dataclass(frozen=True)
class Stats:
    health: int
    power: int
    speed: float  # 1 is the speed of the hero
    nerve: float  # 0 waits for its turn, 1 attacks as soon as it can


@dataclass(frozen=True)
class Part:
    name: str
    role: Role
    text: str  # {a} and {b} are colours
    stats: Stats
    weapons: tuple[str, ...] = ("",)  # one of them, or of the heads, is added to the text


@dataclass(frozen=True)
class Member:
    name: str
    role: Role
    stats: Stats
    request: GenerationRequest

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "role": self.role, "stats": asdict(self.stats),
                "request": self.request.model_dump(mode="json", exclude_defaults=True)}


_COLOURS = ("vermelho", "azul", "verde", "roxo", "amarelo", "preto", "laranja", "cinza", "marrom")
_FEMININE = {"vermelho": "vermelha", "roxo": "roxa", "amarelo": "amarela", "preto": "preta"}

_STREET = (
    Part("Capanga", "enemy", "capanga de rua de jaqueta {a} e calça {b}, cabelo curto",
         Stats(60, 6, .8, .4), ("", "", "com cano de ferro", "com taco de beisebol")),
    Part("Punk", "enemy", "punk de moicano {b} e colete {a}", Stats(50, 7, 1.0, .7),
         ("", "com corrente", "com garrafa", "com pé de cabra")),
    Part("Briguenta", "enemy", "mulher de jaqueta {a} e cabelo {b} comprido", Stats(45, 6, 1.15, .7),
         ("", "com adaga", "com chave inglesa")),
    Part("Baixinho", "enemy", "ladrão baixinho de capuz {a}", Stats(35, 5, 1.25, .8), ("", "com adaga")),
    Part("Magrelo", "enemy", "lutador alto e magro de camisa {a} e boné {b}", Stats(50, 6, 1.0, .5)),
    Part("Brutamontes", "enemy", "gordo careca de regata {a}", Stats(110, 11, .6, .4)),
    Part("Segurança", "enemy", "segurança careca de terno {a} e óculos escuros", Stats(80, 9, .8, .5),
         ("", "com cassetete")),
    Part("Boxeador", "enemy", "boxeador de calção {a} e luvas {b}", Stats(70, 9, 1.0, .7)),
    Part("Faixa-preta", "enemy", "karateca de quimono {a}, cabelo curto", Stats(65, 8, 1.1, .6)),
    Part("Motoqueiro", "enemy", "motoqueiro barbudo e forte de colete {a} e bandana {b}",
         Stats(90, 9, .75, .5), ("", "com cano de ferro")),
    Part("Ninja", "enemy", "mulher ninja de roupa {a} e máscara", Stats(45, 8, 1.35, .8),
         ("", "com adaga")),
    Part("Enfermeira", "enemy", "enfermeira de rua com seringa e cabelo {a}", Stats(55, 11, 1.1, .7)),
    Part("Garçom", "enemy", "garçom com bandeja e garrafa", Stats(60, 10, 1.05, .7)),
    Part("Skatista", "enemy", "skatista de moletom {a} e boné {b} virado para trás",
         Stats(45, 6, 1.2, .7)),
    Part("Capoeirista", "enemy", "capoeirista de faixa {a}", Stats(60, 8, 1.25, .7)),
    Part("Policial corrupto", "enemy", "policial de quepe com cassetete", Stats(75, 8, .95, .5)),
    Part("Açougueiro", "enemy", "açougueiro gordo e careca com cutelo", Stats(115, 12, .6, .4)),
    Part("Lutadora de rua", "enemy", "mulher forte de regata {a}, calça camuflada e soco inglês",
         Stats(60, 9, 1.1, .7)),
    Part("Entregador", "enemy", "entregador de moletom {a} e capacete {b}", Stats(55, 7, 1.05, .6),
         ("", "com corrente")),
    Part("Assaltante", "enemy", "ladrão de máscara, moletom {a} e touca {b}", Stats(45, 6, 1.1, .7),
         ("", "com pé de cabra")),
    Part("Pedreiro", "enemy", "pedreiro forte de capacete {a}", Stats(85, 10, .75, .5),
         ("com marreta", "com cano de ferro")),
    Part("Roqueira", "enemy", "roqueira de cabelo {b} comprido com guitarra", Stats(55, 9, 1.05, .7)),
    Part("Gorila de briga", "boss", "gorila de calça {a}", Stats(360, 18, .85, .6)),
    Part("Ciborgue", "boss", "robô {a} de combate", Stats(340, 17, .8, .7)),
    Part("Mestre das ruas", "boss", "mestre de artes marciais de quimono {a} e cabelo branco comprido",
         Stats(280, 17, 1.15, .8)),
    Part("Rainha do beco", "boss", "mulher alta de jaqueta {a}, calça {b} e cabelo branco comprido",
         Stats(270, 16, 1.2, .8), ("", "com taco de beisebol")),
    Part("Lutador mascarado", "boss", "lutador mexicano mascarado musculoso de calça {a}",
         Stats(330, 17, .9, .7)),
    Part("Lutador de sumô", "boss", "lutador de sumô com faixa {a}", Stats(380, 18, .6, .7)),
    Part("Chefão", "boss", "gordo de terno {a} e chapéu, com charuto e bengala",
         Stats(340, 15, .65, .6)),
    Part("Chefe da gangue", "boss", "gigante careca de barba, jaqueta {a}", Stats(320, 16, .8, .6),
         ("", "com taco de beisebol")),
)
_BATTLE = (
    Part("Lobo", "enemy", "lobisomem {a}", Stats(70, 12, 1.2, .8)),
    Part("Esqueleto", "enemy", "esqueleto de calça {a}", Stats(55, 10, .9, .5),
         ("com espada", "com lança", "")),
    Part("Homem-lagarto", "enemy", "crocodilo de calça {a}", Stats(85, 13, .8, .5), ("", "com lança")),
    Part("Golem", "enemy", "golem de pedra {a}", Stats(130, 15, .5, .3)),
    Part("Bandida", "enemy", "ladina de roupa {a}, botas e capa {b}",
         Stats(50, 11, 1.3, .7), ("com adaga", "com arco")),
    Part("Mago sombrio", "enemy", "feiticeiro de túnica {a} com cajado e poder de fogo",
         Stats(45, 17, .9, .5)),
    Part("Necromante", "enemy", "necromante de capuz {a} com poder de trevas",
         Stats(50, 16, .8, .5)),
    Part("Bárbaro", "enemy", "bárbaro de calça {a} com machado e pele de urso", Stats(100, 14, .9, .7)),
    Part("Domadora", "enemy", "domadora de roupa {a} com chicote", Stats(60, 12, 1.15, .7)),
    Part("Invocador", "enemy", "invocador de túnica {a} com livro de magia", Stats(45, 16, .85, .5)),
    Part("Gladiador", "enemy", "gladiador forte", Stats(85, 13, 1.0, .6),
         ("", "com rede e tridente")),
    Part("Xamã", "enemy", "xamã de túnica {a} com máscara de madeira e cajado", Stats(50, 15, .85, .5)),
    Part("Dançarina de leques", "enemy", "dançarina de roupa {a} com dois leques {b}",
         Stats(48, 11, 1.35, .8)),
    Part("Maga do gelo", "enemy", "maga do gelo com cajado", Stats(46, 16, .95, .6)),
    Part("Alquimista", "enemy", "alquimista com frasco de poção e adaga", Stats(48, 12, 1.0, .5)),
    Part("Cavaleiro negro", "boss", "cavaleiro negro alto de armadura preta com espadão",
         Stats(410, 25, .75, .6)),
    Part("Mercenário", "enemy", "mercenário de roupa {a} e botas", Stats(60, 12, 1.0, .6),
         ("com besta", "com maça e escudo")),
    Part("Faraó", "boss", "faraó alto com cajado dourado e poder de luz", Stats(400, 22, .9, .7)),
    Part("Senhor demônio", "boss", "demônio {a} com capa {b} e poder de trevas",
         Stats(420, 24, 1.0, .7)),
    Part("Anjo caído", "boss", "anjo caído alto de asas negras com foice", Stats(430, 24, 1.05, .7)),
    Part("Dragão", "boss", "dragão {a} com asas e poder de fogo", Stats(500, 26, .8, .6)),
)
_VILLAGE = (
    Part("Goblin", "enemy", "goblin de roupa {a}", Stats(30, 5, 1.1, .8), ("com adaga", "com lança")),
    Part("Esqueleto", "enemy", "esqueleto de roupa {a}", Stats(45, 7, .8, .5),
         ("com espada", "com arco")),
    Part("Orc", "enemy", "orc de roupa {a}", Stats(90, 12, .7, .5), ("com machado", "com martelo")),
    Part("Homem-lagarto", "enemy", "homem-lagarto verde de tanga {a}", Stats(70, 10, .9, .7),
         ("com lança", "com espada")),
    Part("Pirata", "enemy", "pirata de roupa {a}", Stats(60, 9, .9, .6), ("com espada", "com pistola")),
    Part("Samurai", "enemy", "samurai de roupa {a}", Stats(80, 14, 1.0, .7), ("com katana",)),
    Part("Bárbaro", "enemy", "bárbaro de tanga {a}", Stats(95, 13, .8, .7),
         ("com machado", "com clava")),
    Part("Necromante", "enemy", "necromante de manto {a}", Stats(45, 14, .8, .5)),
    Part("Domadora", "enemy", "domadora de roupa {a} com chicote", Stats(55, 9, 1.1, .7)),
    Part("Invocador", "enemy", "invocador de manto {a} com livro de magia", Stats(40, 13, .8, .5)),
    Part("Caçador", "enemy", "caçador de capuz {a} com besta", Stats(50, 9, 1.0, .6)),
    Part("Demônio", "boss", "demônio vermelho de roupa {a} com lança", Stats(300, 20, .8, .8)),
    Part("Cavaleiro sombrio", "boss", "cavaleiro de armadura {a} e capa {b} com espada e escudo",
         Stats(260, 18, .8, .6)),
    Part("Vampiro", "boss", "vampiro com asas de morcego e cajado", Stats(270, 17, 1.0, .7)),
    Part("Aldeão", "hero", "aldeão de roupa {a}", Stats(20, 1, .7, 0),
         ("", "e capuz {b}", "e turbante {b}", "e cabelo longo preto")),
    Part("Aldeã", "hero", "aldeã de roupa {a}", Stats(20, 1, .7, 0),
         ("", "e capuz {b}", "e cabelo longo ruivo", "e maria-chiquinha loira")),
    Part("Ferreiro", "hero", "ferreiro de roupa {a} com martelo", Stats(45, 5, .6, 0)),
    Part("Mercador", "hero", "mercador de roupa {a}", Stats(20, 1, .6, 0)),
    Part("Criança", "hero", "criança de roupa {a}", Stats(10, 1, 1.0, 0)),
    Part("Menina", "hero", "menina de vestido {a}", Stats(10, 1, 1.0, 0)),
    Part("Rei", "hero", "rei de roupa {a}", Stats(40, 1, .6, 0)),
    Part("Princesa", "hero", "princesa de vestido {a}", Stats(20, 1, .7, 0),
         ("e cabelo loiro", "e cabelo preto", "e cabelo ruivo")),
    Part("Elfa", "hero", "elfa de roupa {a}", Stats(30, 4, 1.0, 0), ("", "e cabelo loiro")),
    Part("Anão", "hero", "anão de roupa {a}", Stats(45, 6, .6, 0), ("e barba ruiva", "e barba branca")),
    Part("Sacerdotisa", "hero", "sacerdotisa de roupa {a}", Stats(25, 1, .7, 0)),
)


def parts_of(genre: str) -> tuple[Part, ...]:
    name = get_genre(genre).name
    if name in games():
        return _VILLAGE
    found = {"briga_de_rua": _STREET, "rpg_turnos": _BATTLE}.get(name)
    if found is None:
        raise ValueError("elenco pronto só para: "
                         + ", ".join(("briga_de_rua", "rpg_turnos", *games())))
    return found


def cast(genre: str, size: int = 6, seed: int = 0, boss: bool = True) -> list[Member]:
    """``size`` characters that differ in body, colours and weapon; the last one is a boss if asked."""
    if not 1 <= size <= 24:
        raise ValueError("o elenco tem de 1 a 24 personagens")
    parts = parts_of(genre)
    rng = random.Random(f"{genre}:{seed}")
    bosses = [p for p in parts if p.role == "boss"]
    others = [p for p in parts if p.role != "boss"]
    order: list[Part] = []
    while len(order) < size - boss:  # everybody once before anybody comes back in other colours
        order += rng.sample(others, len(others))
    chosen = order[:size - boss] + ([rng.choice(bosses)] if boss else [])
    made: list[Member] = []
    used: set[str] = set()
    for i, part in enumerate(chosen):
        for _ in range(20):
            a, b = rng.sample(_COLOURS, 2)
            told = " ".join(f"{part.text} {rng.choice(part.weapons)}".format(
                a=_agree(part.text, "{a}", a), b=_agree(part.text, "{b}", b)).split())
            if told not in used:
                break
        used.add(told)
        made.append(Member(part.name, part.role, part.stats, GenerationRequest(
            task="fighter", prompt=told, seed=rng.randrange(1, 2**31), backend="kit",
            genre=get_genre(genre).name, role=part.role, character_id=f"{genre}_{seed}_{i + 1:02d}")))
    return made


def _agree(text: str, spot: str, colour: str) -> str:
    """The colour in the gender of the noun before it."""
    noun = text[:text.index(spot)].split()[-1] if spot in text else ""
    return _FEMININE.get(colour, colour) if noun.endswith("a") else colour
