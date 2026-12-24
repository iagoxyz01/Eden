"""Painted objects, weapons, vehicles and icons, in the colour that the text asks for."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.domain.prompt import normalise, read_colors
from spriteforge.fighter import bow
from spriteforge.pixel.color import parse_hex, ramp
from spriteforge.scenery.light import dye
from spriteforge.scenery.pieces import FOLDER, index, piece, resized
from spriteforge.storage.images import Rgba

Hues = tuple[tuple[float, float], ...]
RED: Hues = ((345, 375),)
BLUE: Hues = ((190, 250),)
PAINT: Hues = ((209, 250),)  # blue paint, not the glass beside it
GREEN: Hues = ((75, 170),)
WOOD: Hues = ((8, 33),)
LEATHER: Hues = ((5, 31),)  # not the brass beside it
GOLD: Hues = ((28, 62),)
ANY: Hues = ((0, 360),)


@dataclass(frozen=True)
class Thing:
    name: str
    words: str
    dyes: Hues  # hues of the part that takes the colour of the text
    height: float = 0.16  # beside a scene, as a share of its height
    kind: str = "objeto"
    steel: bool = False  # grey pieces: the colour goes over the bright, colourless parts
    turn: float | None = None  # a weapon of the fighters, turned so that its tip points up


THINGS: tuple[Thing, ...] = (
    Thing("bola_futebol", r"bola de futebol|soccer ball|\bfootball", (), 0.07),
    Thing("bola_basquete", r"basquete|basketball", ((8, 45),), 0.07),
    Thing("disco_voador", r"disco voador|\bovni|\bufo\b|flying saucer", PAINT, 0.2, "veiculo"),
    Thing("nave", r"\bnaves?\b|espaconave|spaceship|starship|starfighter", PAINT, 0.22, "veiculo"),
    Thing("tanque", r"\btanques?\b|\btank\b", GREEN, 0.24, "veiculo"),
    Thing("caminhao", r"caminhao|caminhoes|\btruck", RED, 0.3, "veiculo"),
    Thing("moto", r"\bmotos?\b|motocicleta|motorcycle|motorbike", RED, 0.2, "veiculo"),
    Thing("carro", r"\bcarros?\b|\bcars?\b|\bkart|automovel", RED, 0.18, "veiculo"),
    Thing("aviao", r"\baviao|avioes|airplane|\bplane\b", RED, 0.22, "veiculo"),
    Thing("barco", r"\bbarcos?\b|\bnavios?\b|veleiro|\bboat|sailing ship", RED, 0.5, "veiculo"),
    Thing("missil", r"\bmissil|\bmisseis|torpedo|missile|foguete|rocket", RED, 0.08, "veiculo"),
    Thing("asteroide", r"asteroid|meteor", ANY, 0.2, steel=True),
    Thing("canhao", r"canhao|canhoes|cannon", WOOD, 0.18),
    Thing("bau", r"\bbaus?\b|\barca\b|\bchest\b|tesouro|treasure", WOOD, 0.14),
    Thing("barril", r"barril|barris|barrel", WOOD, 0.15),
    Thing("caixa", r"\bcaixas?\b|caixote|crate|\bbox\b", WOOD, 0.14),
    Thing("pocao", r"pocao|pocoes|frasco|potion|flask|elixir", RED, 0.08),
    Thing("pinheiro", r"pinheiro|\bpine", GREEN, 0.6),
    Thing("arvore", r"arvore|\btrees?\b|carvalho", GREEN, 0.6),
    Thing("arbusto", r"arbusto|moita|\bbush", GREEN, 0.14),
    Thing("cogumelo", r"cogumelo|mushroom", RED, 0.12),
    Thing("pedra", r"\bpedras?\b|rochas?\b|\brocks?\b|\bstones?\b|minerio", ANY, 0.13, steel=True),
    Thing("moeda", r"moeda|\bcoin", GOLD, 0.06),
    Thing("gema", r"\bgema|\bjoia|cristal|cristais|diamante|\bgem\b|crystal|diamond", BLUE, 0.08),
    Thing("chave", r"\bchaves?\b|\bkeys?\b", GOLD, 0.07),
    Thing("fogueira", r"fogueira|campfire|bonfire", (), 0.16),
    Thing("tocha", r"\btochas?\b|\btorch", (), 0.16),
    Thing("placa", r"\bplacas?\b|\bsign", WOOD, 0.17),
    Thing("casa", r"\bcasas?\b|cabana|\bhouse|\bhut\b|cottage", RED, 0.5),
    Thing("torre", r"\btorres?\b|\btower", ANY, 0.7, steel=True),
    Thing("coracao", r"coracao|coracoes|\bheart", RED, 0.07),
    Thing("granada", r"granada|grenade", GREEN, 0.06),
    Thing("bomba", r"\bbombas?\b|\bbomb", ANY, 0.09, steel=True),
    Thing("bandeira", r"bandeira|\bflag", RED, 0.32),
    Thing("trofeu", r"trofeu|\btaca\b|trophy", GOLD, 0.1),
    Thing("espinhos", r"\bespinhos?\b|\bspikes?\b", ANY, 0.1, steel=True),
    Thing("cone", r"\bcones?\b", ((5, 40),), 0.1),
    Thing("katana", r"katana", ANY, 0.14, "arma", True, turn=52),
    Thing("espada", r"espada|\bsword", ANY, 0.14, "arma", True, turn=52),
    Thing("machado", r"machad|\baxe\b", ANY, 0.14, "arma", True, turn=52),
    Thing("martelo", r"martelo|marreta|hammer", ANY, 0.14, "arma", True, turn=52),
    Thing("adaga", r"adaga|\bfaca|punhal|dagger|knife", ANY, 0.08, "arma", True, turn=52),
    Thing("tridente", r"tridente|trident", GOLD, 0.2, "arma", turn=52),
    Thing("lanca", r"\blancas?\b|\bspear", ANY, 0.2, "arma", True, turn=52),
    Thing("foice", r"\bfoice|scythe", ANY, 0.18, "arma", True, turn=52),
    Thing("clava", r"\bclava|porrete|tacape|\bmace\b|kanabo", ANY, 0.14, "arma", True, turn=52),
    Thing("cajado", r"cajado|varinha|\bstaff|\bwand", BLUE, 0.2, "arma", turn=52),
    Thing("bastao", r"\bbast(?:ao|oes)\b", WOOD, 0.18, "arma", turn=52),
    Thing("arco", r"\barco\b|\bbow\b", WOOD, 0.16, "arma", turn=52),
    Thing("escopeta", r"escopeta|espingarda|shotgun", ANY, 0.08, "arma", True, turn=0),
    Thing("fuzil", r"\brifle|fuzil|fuzis|metralhadora|machine gun", ANY, 0.08, "arma", True, turn=0),
    Thing("pistola", r"pistola|revolver|pistol|handgun|\bgun\b", ANY, 0.06, "arma", True, turn=0),
    Thing("peitoral", r"\bpeitora\w*|breastplate|chestplate|couraca", ANY, 0.17, "arma", steel=True),
    Thing("ombreira", r"\bombreiras?\b|pauldron|shoulder (?:plate|guard|armou?r)",
          ANY, 0.09, "arma", steel=True),
    Thing("manopla", r"\bmanoplas?\b|\bluvas?\b(?! de boxe)|gauntlet|(?<!boxing )\bgloves?\b",
          ANY, 0.1, "arma", steel=True),
    Thing("bota", r"\bbotas?\b|\bgrevas?\b|\bboots?\b|greaves?\b", ANY, 0.13, "arma", steel=True),
    Thing("armadura", r"\barmaduras?\b|\barmou?rs?\b", ANY, 0.3, "arma", steel=True),
    Thing("cinto", r"\bcintos?\b|\bcinturao|\bbelts?\b", LEATHER, 0.05, "arma"),
    Thing("coroa", r"\bcoroas?\b|\bcrowns?\b", RED, 0.06),
    Thing("anel", r"\banel\b|\baneis\b|(?<!boxing )\brings?\b", RED, 0.05),
    Thing("escudo", r"\bescudos?\b|\bshield", BLUE, 0.14, "arma"),
    Thing("elmo", r"\belmos?\b|capacete|helmet", RED, 0.1, "arma"),
)
# Words that make an object an icon in a frame.
ICON = r"\bicones?\b|\bicons?\b|item de inventario|inventory item"


WEAPONS = FOLDER.parent / "fighter_gear"


@lru_cache(maxsize=16)
def _weapon(name: str, turn: float) -> Image.Image:
    """The same drawing that a fighter holds, so that a sword on the ground is the one in the hand."""
    if name == "arco":
        image = bow.draw((640, 640), (320, 320), turn, 640, bow.BRACE, False)
    else:
        with Image.open(WEAPONS / f"{name}.webp") as file:
            image = file.convert("RGBA")
        clear = np.asarray(image).astype(np.float32)
        clear[..., :3] *= clear[..., 3:] / 255  # no dark fringe from the turn
        flat = Image.fromarray(np.rint(clear).astype(np.uint8))
        turned = np.asarray(flat.rotate(turn, Image.Resampling.BICUBIC, expand=True)).astype(np.float32)
        alpha = np.maximum(turned[..., 3:], 1)
        turned = np.concatenate([np.clip(turned[..., :3] * 255 / alpha, 0, 255), turned[..., 3:]], -1)
        image = Image.fromarray(np.rint(turned).astype(np.uint8))
    return image.crop(image.getchannel("A").point(lambda a: 255 * (a > 40)).getbbox())


def _art(thing: Thing) -> Rgba:
    if thing.turn is None:
        return piece(thing.name)
    image: Rgba = np.asarray(_weapon(thing.name, thing.turn)).copy()
    return image


def _known() -> list[Thing]:
    pieces = index()
    return [t for t in THINGS if t.turn is not None or t.name in pieces]


def find_all(prompt: str) -> list[Thing]:
    """The painted objects that a text names, in its order."""
    text = normalise(prompt)
    found = [(m.start(), i, t) for i, t in enumerate(_known()) if (m := re.search(t.words, text))]
    return [t for _, _, t in sorted(found, key=lambda f: f[:2])]


def with_colours(prompt: str) -> list[tuple[Thing, str | None]]:
    """The objects of a scene, each with the colour named beside it."""
    found: dict[str, tuple[Thing, str | None]] = {}
    for part in re.split(r"[,;.]|\b(?:e|and|com|with|ao|a|na|no|at)\b", normalise(prompt)):
        for thing in find_all(part):
            found.setdefault(thing.name, (thing, colour_of(part)))
    return list(found.values())


def find(prompt: str) -> Thing | None:
    """The object named first wins, so 'espada com rubi' is a sword."""
    return next(iter(find_all(prompt)), None)


def colour_of(prompt: str) -> str | None:
    bound, free = read_colors(prompt)
    return free or next(iter(bound.values()), None)


def draw(thing: Thing, colour: str | None, width: int, height: int, margin: float = 0.04) -> Rgba:
    """The object as large as fits, standing on the lower margin."""
    image = _art(thing)
    if colour:
        image = _steel(image, colour) if thing.steel else dye(image, thing.dyes, colour)
    h, w = image.shape[:2]
    room_w, room_h = width * (1 - 2 * margin), height * (1 - 2 * margin)
    scale = min(room_w / w, room_h / h)
    small = resized(image, max(1, round(w * scale)), max(1, round(h * scale)))
    out = np.zeros((height, width, 4), np.uint8)
    y = height - round(height * margin) - small.shape[0]
    x = (width - small.shape[1]) // 2
    y, x = max(y, 0), max(x, 0)
    small = small[: height - y, : width - x]
    out[y : y + small.shape[0], x : x + small.shape[1]] = small
    return out


def _steel(image: Rgba, colour: str) -> Rgba:
    """Tint what has no colour of its own, such as a blade or a stone, and leave wood and gold."""
    rgb = image[..., :3].astype(np.float32) / 255
    top, low = rgb.max(-1), rgb.min(-1)
    vivid = (top - low) / np.maximum(top, 1e-3)
    cold = rgb[..., 2] >= rgb[..., 0] * 0.92  # greys and blues, not browns
    part = np.where(cold, 1.0, np.clip((0.24 - vivid) / 0.1, 0, 1)) * np.clip((top - 0.16) / 0.12, 0, 1)
    light = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    seen = (part > 0.6) & (image[..., 3] > 128)
    if not seen.any():
        return image
    level = light / max(float(np.median(light[seen])), 0.05)
    goal = np.array(parse_hex(colour), np.float32) / 255
    shine = np.clip((level - 1) / 0.9, 0, 1)[..., None]
    made = goal * np.minimum(level, 1)[..., None]
    made = made + (1 - made) * shine
    out = image.copy()
    out[..., :3] = np.rint(np.clip(rgb + (made - rgb) * part[..., None], 0, 1) * 255).astype(np.uint8)
    return out


def icon(drawn: Rgba, colour: str | None) -> Rgba:
    """An inventory icon: the object over a lit plate in a metal frame."""
    side = min(drawn.shape[:2])
    big = side * 4
    image = Image.new("RGBA", (big, big))
    pen = ImageDraw.Draw(image)
    dark, deep, body, light = ramp(colour or "#7a2433", 4, 1.4)
    cut = big * 0.10

    def plate(inset: float, tone: str) -> None:
        a, b, c = inset, big - inset, cut * (1 - inset / big)
        pen.polygon(
            [
                (a + c, a),
                (b - c, a),
                (b, a + c),
                (b, b - c),
                (b - c, b),
                (a + c, b),
                (a, b - c),
                (a, a + c),
            ],
            fill=tone,
        )

    for inset, tone in (
        (0, "#17141c"),
        (0.025, "#c9ced8"),
        (0.05, "#6b7280"),
        (0.07, "#17141c"),
        (0.085, dark),
    ):
        plate(inset * big, tone)
    glow = Image.new("L", (big // 4, big // 4))
    ImageDraw.Draw(glow).ellipse([side * 0.18, side * 0.14, side * 0.82, side * 0.78], fill=230)
    soft = Image.new("RGBA", image.size, body)
    soft.putalpha(glow.filter(ImageFilter.GaussianBlur(side * 0.13)).resize(image.size))
    image.alpha_composite(soft)
    pen = ImageDraw.Draw(image)
    pen.line(
        [(cut + big * 0.09, big * 0.095), (big * 0.55, big * 0.095)], fill=light, width=max(1, big // 90)
    )
    pen.line(
        [(big * 0.45, big * 0.905), (big * 0.91 - cut, big * 0.905)], fill=deep, width=max(1, big // 90)
    )
    plate_small = image.resize((side, side), Image.Resampling.LANCZOS)
    inner = round(side * 0.76)
    thing = resized(drawn, round(drawn.shape[1] * inner / side), round(drawn.shape[0] * inner / side))
    shown = Image.fromarray(thing)
    box = shown.getbbox() or (0, 0, 1, 1)
    shown = shown.crop(box)
    plate_small.alpha_composite(shown, ((side - shown.width) // 2, (side - shown.height) // 2))
    out = Image.new("RGBA", (drawn.shape[1], drawn.shape[0]))
    out.paste(plate_small, ((out.width - side) // 2, (out.height - side) // 2))
    made: Rgba = np.asarray(out).copy()
    return made


def is_icon(prompt: str) -> bool:
    return bool(re.search(ICON, normalise(prompt)))


def foot(image: Rgba) -> int:
    """The row below the lowest solid pixel: where the object stands."""
    rows = np.nonzero((image[..., 3] > 128).any(1))[0]
    return int(rows[-1]) + 1 if len(rows) else image.shape[0]
