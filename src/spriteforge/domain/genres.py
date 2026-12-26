"""Ready-made recipes: which camera, sizes, clips and extra sprites each kind of game needs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from spriteforge.animation.poses import BUILTIN, describe
from spriteforge.domain.prompt import normalise
from spriteforge.domain.view_spec import EIGHT_DIRECTIONS, FOUR_DIRECTIONS, Direction, ViewKind

E, N, S, W = Direction.E, Direction.N, Direction.S, Direction.W
Extra = tuple[str, str, int, int]  # task, prompt, width, height


@dataclass(frozen=True)
class Genre:
    name: str
    title: str
    words: str
    view: ViewKind
    size: int
    directions: tuple[Direction, ...] = (E,)
    animations: tuple[str, ...] = ()
    extras: tuple[Extra, ...] = ()
    example: str = ""
    tall: bool = False
    body: float = 0.66  # the most of the canvas a person fills, so that a whole cast matches in size
    weapon: str | None = None  # used when the description names none
    turning: tuple[Direction, ...] = ()  # directions for vehicles and other extras
    foes: tuple[str, ...] = ()  # enemies and animals that suit the game, each a character
    fluid: bool = False  # pixel art gets drawings in between: one direction leaves room for them
    boss: str = ""  # drawn at twice the size of the others

    @property
    def has_character(self) -> bool:
        return bool(self.animations)


def _category(*prefixes: str) -> tuple[str, ...]:
    return tuple(n for n in BUILTIN if describe(n)["category"].startswith(prefixes))


_BASIC = ("idle", "walk", "run", "attack", "hurt", "death")
_PLATFORM = ("jump", "fall", "land", "crouch")
_SWORDPLAY = ("combo_1", "combo_2", "combo_3")
_GUNPLAY = ("aim", "shoot", "reload")
FOE_CLIPS = ("idle", "walk", "attack", "hurt", "death")  # what every enemy of a pack can do
BOSS_CLIPS = (*FOE_CLIPS, "shoot", "cast")
BOSS_CLIPS_ABOVE = (*FOE_CLIPS, "cast")  # the breath of a hydra, the roots of a treant
_HITS: tuple[Extra, ...] = (("vfx", "impacto", 64, 64), ("vfx", "poeira", 64, 64))

GENRES: dict[str, Genre] = {g.name: g for g in [
    Genre("luta", "Luta", r"\blutas?\b|fighting|versus|street fighter|mortal kombat", "side", 128,
          (E,), ("run", *_category("Luta")), (
              ("vfx", "projetil de energia azul", 96, 96), ("vfx", "impacto", 96, 96),
              ("vfx", "bloqueio azul", 96, 96), ("vfx", "aura amarela", 128, 128),
              ("vfx", "poeira", 96, 96), ("ui", "barra de vida", 160, 20),
              ("ui", "barra azul", 120, 14), ("background", "por do sol", 384, 216)),
          "lutador de karatê com faixa vermelha", tall=True, body=0.85),
    Genre("briga_de_rua", "Briga de rua (beat 'em up)", r"beat.?em.?up|briga|brawler", "side", 96,
          (E,), (*_BASIC, *_PLATFORM, "light_punch", "medium_punch", "hook_punch", "uppercut",
                 "medium_kick", "heavy_kick", "knee_strike", "air_kick", "special_spin_kick", "grab",
                 "throw", "hit_high", "hit_low", "knockdown", "lying", "get_up", "pick_up",
                 "throw_item", "victory"),
          (*_HITS, ("object", "barril", 64, 64), ("object", "caixa", 64, 64),
           ("ui", "barra de vida", 96, 12)), "lutadora de rua com cabelo roxo", tall=True, body=0.85),
    Genre("plataforma", "Plataforma", r"plataforma|platformer|metroidvania|\bmario\b", "side", 64,
          (E, W), (*_BASIC, *_PLATFORM, "double_jump", "dash", "slide", "roll", "climb",
                   "ledge_hang", "ledge_climb", "wall_slide", "swim", "push", "air_attack",
                   "item_get", "victory"),
          (("object", "moeda girando", 32, 32), ("object", "espinhos", 48, 32),
           ("object", "bandeira vermelha tremulando", 48, 64),
           ("object", "coracao pulsando", 32, 32), ("object", "gema azul girando", 32, 32),
           ("vfx", "poeira", 48, 48), ("tileset", "grama sobre terra", 32, 32),
           ("background", "floresta", 320, 180)), "herói ruivo com capa azul",
          foes=("cogumelo", "tartaruga", "slime verde", "morcego", "peixe"), fluid=True,
          boss="rei cogumelo"),
    Genre("corrida_infinita", "Corrida infinita (runner)", r"runner|corrida infinita|endless", "side",
          64, (E,), ("idle", "run", "jump", "double_jump", "fall", "land", "slide", "roll", "dash",
                     "fly", "hurt", "death", "cheer"),
          (("object", "moeda girando", 32, 32), ("object", "espinhos", 48, 32),
           ("object", "caixa", 48, 48), ("background", "cidade", 384, 180)), "menino com mochila",
          foes=("ouriço", "morcego", "drone vermelho"), fluid=True, boss="rei dos slimes roxo"),
    Genre("rpg", "RPG e aventura (visto de cima)", r"\brpg\b|aventura|adventure|zelda", "topdown", 64,
          tuple(FOUR_DIRECTIONS), (*_BASIC, *_SWORDPLAY, "spin_attack", "block", "roll", "cast",
                                   "shoot", "interact", "pick_up", "item_get", "push", "carry_walk",
                                   "talk", "sleep"),
          (("object", "bau", 48, 48), ("object", "pocao", 32, 32), ("object", "chave", 32, 32),
           ("object", "casa", 96, 96), ("object", "arvore", 64, 64), ("object", "poco", 64, 64),
           ("object", "placa", 48, 48), ("object", "estatua", 48, 64), ("object", "portal", 64, 64),
           ("object", "tumulo", 48, 48), ("object", "cristal", 48, 48), ("object", "cama", 64, 64),
           ("vfx", "magia", 64, 64), ("vfx", "cura", 64, 64), ("ui", "painel", 160, 64),
           ("tileset", "grama sobre terra", 32, 32), ("tileset", "caminho sobre grama", 32, 32),
           ("tileset", "agua sobre grama", 32, 32)), "guerreira com capa verde",
          foes=("slime verde", "esqueleto com espada", "lobo", "aranha", "dragao vermelho"),
          boss="hidra"),
    Genre("rpg_turnos", "RPG de turnos", r"turnos?|turn.based|\bjrpg\b|pokemon", "side", 96, (E, W),
          ("idle", "walk", "attack", "combo_3", "thrust", "cast", "summon", "block", "drink",
           "throw_item", "hurt", "dizzy", "electrocuted", "death", "get_up", "victory",
           "victory_pose"),
          (("vfx", "fogo", 96, 96), ("vfx", "raio", 96, 96), ("vfx", "cura", 96, 96),
           ("vfx", "corte", 96, 96), ("ui", "painel", 200, 64), ("ui", "barra de vida", 96, 12),
           ("background", "caverna", 320, 180)), "mago ancião de barba branca",
          foes=("goblin", "esqueleto", "lobo", "slime roxo", "orc"),
          fluid=True, boss="rei demônio com armadura negra, capa vermelha e espada"),
    Genre("acao", "Ação e hack and slash", r"hack|slash|roguelike|roguelite|\bacao\b|\bsouls", "topdown",
          96, tuple(EIGHT_DIRECTIONS), (*_BASIC, *_SWORDPLAY, "thrust", "spin_attack",
                                        "charge_attack", "dash", "roll", "block", "parry", "cast",
                                        "hit_heavy", "drink"),
          (("vfx", "corte", 64, 64), ("vfx", "explosao", 64, 64), ("vfx", "impacto", 64, 64),
           ("vfx", "poeira", 64, 64), ("object", "pocao", 32, 32), ("object", "bau", 48, 48),
           ("object", "pilar", 48, 64), ("object", "estatua", 48, 64), ("object", "tumulo", 48, 48),
           ("object", "portal", 64, 64), ("object", "tocha", 32, 48), ("object", "cristal", 48, 48),
           ("tileset", "pedra sobre terra", 32, 32), ("tileset", "lava sobre pedra", 32, 32)),
          "cavaleiro negro com capa roxa",
          foes=("esqueleto com espada", "golem de pedra", "aranha gigante", "dragao vermelho"),
          boss="demônio com asas e tridente"),
    Genre("tiro", "Tiro de lado (run and gun)", r"run.?and.?gun|contra\b|metal slug|\btiro\b|shooter",
          "side", 128, (E, W), ("idle", "walk", "run", *_PLATFORM, *_GUNPLAY, "shoot_auto",
                               "run_shoot", "crouch_shoot", "prone_shoot", "shoot_up", "jump_shoot",
                               "throw_item", "roll", "dash", "hurt", "death", "victory"),
          (("vfx", "projetil amarelo", 32, 32), ("vfx", "explosao", 96, 96), *_HITS,
           ("object", "tanque de guerra", 96, 64), ("object", "granada", 32, 32),
           ("background", "deserto", 384, 216)), "soldado moderno verde", tall=True, weapon="rifle",
          foes=("torreta", "drone", "zumbi sem arma", "robô vermelho"), fluid=True,
          boss="mecha verde"),
    Genre("tiro_topo", "Tiro visto de cima (twin-stick)", r"twin.?stick|tiro (?:de|visto de) cima",
          "topdown", 64, tuple(EIGHT_DIRECTIONS), ("idle", "walk", "run", *_GUNPLAY, "shoot_auto",
                                                   "run_shoot", "throw_item", "roll", "dash",
                                                   "hurt", "death"),
          (("vfx", "projetil amarelo", 32, 32), ("vfx", "explosao", 64, 64),
           ("vfx", "fumaca", 48, 48), ("object", "caixa", 48, 48), ("object", "barril", 48, 48),
           ("object", "granada", 32, 32), ("object", "kit medico", 32, 32),
           ("object", "carro de policia", 64, 64), ("object", "tanque de guerra", 64, 64),
           ("object", "arvore morta", 64, 64), ("object", "pneus", 48, 48),
           ("tileset", "pedra sobre areia", 32, 32), ("tileset", "asfalto sobre terra", 32, 32)),
          "astronauta laranja", weapon="rifle",
          foes=("zumbi", "olho voador", "aranha"), boss="escorpião gigante"),
    Genre("sobrevivencia", "Sobrevivência e terror", r"sobreviv|survival|terror|horror|zumbis",
          "topdown", 64, tuple(FOUR_DIRECTIONS),
          (*_BASIC, *_GUNPLAY, "sneak", "crawl", "scared", "interact",
                                       "pick_up", "drink", "chop", "mine", "build", "block"),
          (("object", "fogueira", 48, 48), ("object", "caixa", 48, 48), ("object", "tocha", 32, 48),
           ("object", "barraca", 64, 64), ("object", "kit medico", 32, 32),
           ("object", "lata", 32, 32), ("object", "arvore", 64, 64), ("object", "toco", 48, 48),
           ("object", "minerio", 48, 48), ("object", "pedra", 48, 48),
           ("object", "arvore morta", 64, 64), ("object", "tumulo", 48, 48),
           ("tileset", "grama sobre terra", 32, 32), ("tileset", "agua sobre areia", 32, 32),
           ("tileset", "folhas sobre terra", 32, 32)), "sobrevivente com mochila", weapon="axe",
          foes=("zumbi", "aranha", "cobra"), boss="lobisomem"),
    Genre("fazenda", "Fazenda e simulação", r"fazenda|farm|simula|cozy|stardew", "topdown", 64,
          tuple(FOUR_DIRECTIONS), ("idle", "walk", "run", "till", "water", "plant", "chop", "mine",
                                   "build", "fish_cast", "fish_wait", "pick_up", "carry_walk",
                                   "item_get", "interact", "talk", "wave", "sit", "sleep", "drink",
                                   "dance"),
          (("object", "casa", 96, 96), ("object", "celeiro", 96, 96), ("object", "arvore", 64, 64),
           ("object", "macieira", 64, 64), ("object", "cerca", 48, 48),
           ("object", "espantalho", 48, 64), ("object", "poco", 64, 64), ("object", "feno", 48, 48),
           ("object", "regador", 32, 32), ("object", "milho", 32, 48), ("object", "tomate", 32, 48),
           ("object", "cenoura", 32, 32), ("object", "abobora", 32, 32),
           ("object", "flores", 32, 32), ("object", "arbusto", 48, 48), ("object", "barril", 48, 48),
           ("tileset", "terra arada sobre grama", 32, 32), ("tileset", "agua sobre grama", 32, 32),
           ("tileset", "caminho sobre grama", 32, 32)),
          "fazendeiro de camisa vermelha", weapon="none",
          foes=("vaca", "porco", "ovelha", "galinha", "cavalo")),
    Genre("estrategia", "Estratégia (isométrico)", r"estrateg|strategy|\brts\b|isometric", "isometric",
          64, (Direction.SE, Direction.SW, Direction.NE, Direction.NW),
          ("idle", "walk", "attack", "thrust", "shoot", "block", "build", "chop", "mine",
           "carry_walk", "hurt", "death"),
          (("object", "castelo", 128, 128), ("object", "quartel", 96, 96),
           ("object", "casa", 96, 96), ("object", "torre de arqueiro", 64, 96),
           ("object", "mina de ouro", 96, 96), ("object", "arvore", 64, 64),
           ("object", "catapulta", 64, 64), ("object", "tanque de guerra", 64, 64),
           ("object", "pedra", 48, 48), ("object", "minerio", 48, 48),
           ("tileset", "grama sobre terra", 32, 32), ("tileset", "agua sobre areia", 32, 32)),
          "soldado azul",
          turning=(Direction.SE, Direction.SW, Direction.NE, Direction.NW),
          foes=("goblin verde", "golem de pedra", "dragao vermelho"),
          boss="minotauro com machado"),
    Genre("defesa_de_torre", "Defesa de torres", r"torres?|tower defen[sc]e", "topdown", 64,
          tuple(FOUR_DIRECTIONS), ("idle", "walk", "attack", "hurt", "death"),
          (("object", "torre de arqueiro", 64, 96), ("object", "torre de canhao", 64, 96),
           ("object", "torre de magia", 64, 96), ("object", "torre de gelo", 64, 96),
           ("object", "canhao", 64, 64), ("object", "castelo", 96, 96), ("object", "arvore", 64, 64),
           ("object", "pedra", 48, 48), ("object", "moeda", 32, 32), ("vfx", "projetil", 32, 32),
           ("vfx", "explosao", 64, 64), ("tileset", "terra sobre grama", 32, 32),
           ("tileset", "caminho sobre grama", 32, 32)), "goblin verde",
          foes=("aranha", "golem de pedra", "olho voador", "dragao verde"), boss="treant"),
    Genre("esportes", "Esportes", r"esporte|sports?\b|futebol|soccer|basquete|basket|tenis",
          "topdown", 64, tuple(EIGHT_DIRECTIONS),
          ("idle", "walk", "run", *_category("Esportes"), "slide", "jump",
                                    "cheer", "defeat"),
          (("object", "bola de futebol", 32, 32), ("object", "bola de basquete", 32, 32),
           ("object", "gol", 96, 64), ("object", "cesta de basquete", 64, 96),
           ("object", "raquete", 32, 32), ("object", "trofeu", 48, 48), ("object", "cone", 32, 32),
           ("tileset", "gramado", 32, 32), ("tileset", "piso de madeira", 32, 32)),
          "jogador de futebol de camisa amarela", tall=True, body=0.85, weapon="none"),
    Genre("corrida", "Corrida de carros", r"corrida|racing|carros?\b|\bkart", "overhead", 64,
          extras=(("object", "carro de corrida vermelho", 64, 64),
                  ("object", "carro de corrida azul", 64, 64), ("object", "kart verde", 64, 64),
                  ("object", "taxi", 64, 64), ("object", "carro de policia", 64, 64),
                  ("object", "moto verde", 64, 64), ("object", "caminhao amarelo", 64, 64),
                  ("object", "ambulancia", 64, 64), ("object", "onibus", 96, 96),
                  ("object", "cone", 32, 32), ("object", "pneus", 48, 48),
                  ("object", "bandeira quadriculada", 48, 64), ("object", "trofeu", 48, 48),
                  ("object", "arvore", 64, 64), ("vfx", "fumaca", 48, 48),
                  ("tileset", "asfalto sobre gramado", 32, 32),
                  ("tileset", "areia sobre gramado", 32, 32)),
          turning=tuple(EIGHT_DIRECTIONS)),
    Genre("nave_lateral", "Nave de lado (shmup horizontal)",
          r"\bnaves? (?:de lado|lateral)|shmup (?:lateral|horizontal)|gradius|\br.?type\b", "side", 64,
          extras=(("object", "nave espacial azul", 64, 64), ("object", "nave espacial vermelha", 64, 64),
                  ("object", "ovni verde", 64, 64), ("object", "missil", 32, 32),
                  ("object", "asteroide girando", 48, 48), ("object", "gema verde girando", 32, 32),
                  ("vfx", "projetil azul", 32, 32), ("vfx", "explosao", 96, 96),
                  ("ui", "barra de vida", 96, 12), ("background", "espaço", 384, 216)),
          turning=(E, W), foes=("drone", "drone vermelho", "torreta"), boss="encouraçado espacial"),
    Genre("nave", "Nave e tiro espacial (shmup)", r"\bnaves?\b|shmup|espacial|space|galaga", "overhead",
          64, extras=(("object", "nave espacial azul", 64, 64), ("object", "ovni verde", 64, 64),
                      ("object", "nave espacial vermelha", 64, 64), ("object", "aviao cinza", 64, 64),
                      ("object", "asteroide", 48, 48), ("object", "missil", 32, 32),
                      ("vfx", "projetil verde", 32, 32), ("vfx", "explosao", 96, 96),
                      ("ui", "barra de vida", 96, 12), ("background", "espaço", 256, 384)),
          turning=(N, S, E, W)),
    Genre("quebra_cabeca", "Quebra-cabeça e casual", r"quebra.?cabeca|puzzle|match|casual", "side", 48,
          extras=(("object", "gema vermelha", 48, 48), ("object", "gema azul", 48, 48),
                  ("object", "gema verde", 48, 48), ("object", "gema amarela", 48, 48),
                  ("object", "bomba", 48, 48), ("object", "coracao", 48, 48),
                  ("object", "moeda", 48, 48), ("object", "estrela", 48, 48),
                  ("object", "doce rosa", 48, 48), ("object", "bloco azul", 48, 48),
                  ("vfx", "impacto", 64, 64), ("ui", "botao verde", 96, 32),
                  ("ui", "painel", 160, 120))),
]}


def get_genre(name: str) -> Genre:
    if name not in GENRES:
        raise KeyError(f"unknown genre {name!r}; available: {', '.join(GENRES)}")
    return GENRES[name]


def find_genre(text: str) -> Genre | None:
    """Accept an id, a title or everyday words such as 'jogo de luta'."""
    plain = normalise(text)
    if plain.replace(" ", "_") in GENRES:
        return GENRES[plain.replace(" ", "_")]
    found = [(m.start(), g) for g in GENRES.values() if (m := re.search(g.words, plain))]
    return min(found, key=lambda f: f[0])[1] if found else None
