"""A scene from a text: place, hour, weather and what stands in it, in layers for parallax.

Every layer is a picture that repeats from side to side. ``parallax`` says how much of the camera's
way it moves: 0 stays, 1 moves with the ground.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from spriteforge.domain.prompt import normalise
from spriteforge.scenery import objects, sky, weather
from spriteforge.scenery.light import HOURS, Hour, haze, relight
from spriteforge.scenery.pieces import index, piece, resized
from spriteforge.storage.images import Rgba

PAINTED = 640  # height of the painted layers
FLOOR = 0.80  # where characters stand, as a share of the height


@dataclass(frozen=True)
class Place:
    name: str
    label: str
    words: str
    ground: str
    far: str = ""  # painted layers; empty means the ones named after the place, "-" none
    middle: str = ""
    hour: str = "dia"
    closed: bool = False  # a cave or a hall has no sky
    weather: str = ""
    lamps: bool = False  # its windows and torches stay lit at night

    @property
    def layers(self) -> tuple[str, str]:
        return self.far or f"{self.name}_far", self.middle or f"{self.name}_mid"

    @property
    def pieces(self) -> list[str]:
        return [n for n in (*self.layers, self.ground) if n != "-"]


PLACES: tuple[Place, ...] = (
    Place(
        "espaco",
        "Espaço",
        r"\bespaco\b|espacial|galaxia|nebulosa|\bspace\b|galaxy|cosmos|orbita",
        "-",
        middle="-",
        closed=True,
    ),
    Place(
        "mar",
        "Fundo do mar",
        r"fundo do mar|submarin|subaquatic|debaixo d.agua|embaixo d.agua|recife|"
        r"underwater|coral",
        "chao_areia",
        closed=True,
    ),
    Place(
        "vulcao",
        "Vulcão",
        r"vulcao|vulcoes|vulcanic|\blava\b|\bmagma|volcan|inferno|\bhell",
        "chao_rocha",
        hour="sombrio",
        weather="brasas",
        lamps=True,
    ),
    Place(
        "cemiterio",
        "Cemitério",
        r"cemiterio|tumulo|\btumbas?\b|graveyard|cemetery|assombrad|haunted",
        "chao_grama",
        far="floresta_far",
        hour="noite",
        weather="nevoa",
    ),
    Place(
        "ruinas",
        "Ruínas",
        r"\bruinas?\b|\bruins?\b|grecia|\bgreg[oa]s?\b|greek",
        "chao_grama",
        far="floresta_far",
    ),
    Place(
        "vila",
        "Vila",
        r"\bvilas?\b|vilarejo|aldeia|povoado|village|\btown\b|fazenda|\bfarm",
        "chao_grama",
        far="floresta_far",
        lamps=True,
    ),
    Place(
        "caverna",
        "Caverna",
        r"caverna|\bcave|gruta|\bmina\b|subterran|masmorra|dungeon",
        "chao_rocha",
        closed=True,
    ),
    Place(
        "castelo",
        "Castelo",
        r"castelo|castle|palacio|palace|\btrono|throne|fortaleza|calabouco",
        "chao_pedra",
        middle="-",
        closed=True,
        lamps=True,
    ),
    Place(
        "templo",
        "Templo japonês",
        r"templo|\bdojo|japon|japan|sakura|cerejeira|santuario|shrine|pagode",
        "chao_madeira",
        lamps=True,
    ),
    Place(
        "cidade",
        "Cidade",
        r"cidade|\bcity|urban|\bruas?\b|street|\bbeco|predio|metropole|downtown",
        "chao_rua",
        lamps=True,
    ),
    Place(
        "deserto",
        "Deserto",
        r"deserto|desert|\bduna|\bdune|canyon|faroeste|velho oeste|western",
        "chao_areia",
    ),
    Place(
        "praia",
        "Praia",
        r"\bpraia|\bbeach|\bmar\b|oceano|ocean|\bilha|island|litoral|tropical",
        "chao_areia",
    ),
    Place(
        "neve",
        "Neve",
        r"\bneve|nevad|nevando|nevasca|\bgelo|gelad|snow|\bice\b|inverno|winter|artic",
        "chao_neve",
    ),
    Place(
        "floresta",
        "Floresta",
        r"floresta|bosque|forest|\bmata\b|\bselva|jungle|campo|montanha|mountain|"
        r"field|colina|\bhill|jardim|parque",
        "chao_grama",
    ),
)


def find_place(prompt: str) -> Place | None:
    """The place that the text names first."""
    text = normalise(prompt)
    known = index()
    found = [
        (m.start(), i)
        for i, p in enumerate(PLACES)
        if all(n in known for n in p.pieces) and (m := re.search(p.words, text))
    ]
    return PLACES[min(found)[1]] if found else None


def find_hour(text: str, place: Place) -> Hour:
    return next((h for h in HOURS.values() if re.search(h.words, text)), HOURS[place.hour])


@dataclass
class Layer:
    name: str
    image: Rgba
    parallax: float
    scroll: tuple[float, float] = (0.0, 0.0)  # own movement, in pixels per second
    wraps_down: bool = False


@dataclass
class Scene:
    place: Place
    hour: Hour
    layers: list[Layer]
    full: Rgba
    ground: int  # y of the floor

    def facts(self) -> dict[str, Any]:
        """What an engine needs to move the layers."""
        return {
            "place": self.place.name,
            "hour": self.hour.name,
            "ground_y": self.ground,
            "layers": [
                {
                    "frame": layer.name,
                    "parallax": layer.parallax,
                    "repeat_x": True,
                    "repeat_y": layer.wraps_down,
                    "scroll_px_per_second": list(layer.scroll),
                }
                for layer in self.layers
            ],
        }


def _painted(name: str, high: int, rng: np.random.Generator) -> Rgba:
    """A painted layer at the size asked, begun at a point that depends on the seed."""
    source = piece(name)
    if rng.random() < 0.5:
        source = source[:, ::-1]
    source = np.roll(source, int(rng.integers(source.shape[1])), 1)
    scale = high / PAINTED
    return resized(source, _span(high), max(1, round(source.shape[0] * scale)), wraps=True)


def _span(high: int) -> int:
    return max(8, round(1536 * high / PAINTED))


def _onto(high: int, image: Rgba, top: int) -> Rgba:
    out = np.zeros((high, image.shape[1], 4), np.uint8)
    y0, y1 = max(top, 0), min(top + image.shape[0], high)
    if y1 > y0:
        out[y0:y1] = image[y0 - top : y1 - top]
    return out


def compose(prompt: str, place: Place, width: int, height: int, seed: int) -> Scene:
    text = normalise(prompt)
    hour, rng = find_hour(text, place), np.random.default_rng([seed, 11])
    span, floor = _span(height), round(FLOOR * height)
    far, middle = place.layers
    lamp = 0.35 if place.closed and hour.name != "dia" else 1.0  # less of the hour gets inside
    layers: list[Layer] = []
    if not place.closed:
        layers.append(Layer("ceu", sky.heavens(hour, span, height, seed), 0.0))
        amount = 1.5 if hour.name == "nublado" else 0.45 if hour.name == "noite" else 1.0
        layers.append(
            Layer(
                "nuvens",
                sky.clouds(hour, span, height, seed, amount),
                0.1,
                (round(-0.012 * height, 2), 0.0),
            )
        )
    back = _onto(height, _painted(far, height, rng), 0)
    back = relight(back, hour, lamp)
    layers.append(Layer("fundo", back if place.closed else haze(back, hour.haze, 0.22), 0.3))
    if middle != "-":
        front = _painted(middle, height, rng)
        foot = round(index()[middle]["ground"] * height / PAINTED)
        layers.append(
            Layer(
                "meio",
                relight(
                    _onto(height, front, floor - foot + round(0.02 * height)), hour, lamp, place.lamps
                ),
                0.6,
            )
        )
    things = _things(text, place, span, height, floor, rng)
    if things is not None:
        layers.append(Layer("objetos", relight(things, hour, lamp * 0.8, lamps=True), 1.0))
    if place.ground != "-":
        soil = _painted(place.ground, height, rng)
        top = round(index()[place.ground]["ground"] * height / PAINTED)
        layers.append(Layer("chao", relight(_onto(height, soil, floor - top), hour, lamp), 1.0))
    kind = weather.find(text) or next((w for w in weather.KINDS if w.name == place.weather), None)
    if kind:
        layers.append(
            Layer(
                kind.name,
                weather.layer(kind, span, height, seed),
                1.2,
                (round(kind.scroll[0] * height, 2), round(kind.scroll[1] * height, 2)),
                wraps_down=True,
            )
        )
    return Scene(place, hour, layers, flatten(layers, width, height), floor)


def _things(
    text: str, place: Place, span: int, height: int, floor: int, rng: np.random.Generator
) -> Rgba | None:
    """Painted objects that the text puts into the scene, standing on the ground."""
    text = re.sub(place.words, " ", text)
    named = objects.with_colours(text)[:5]
    if not named:
        return None
    canvas = Image.new("RGBA", (span, height))
    slots = rng.permutation(max(len(named) * 2, 4))
    for i, (thing, colour) in enumerate(named * (2 if len(named) < 3 else 1)):
        side = max(8, round(thing.height * height))
        drawn = objects.draw(thing, colour, round(side * 1.8), side)
        x = round((slots[i % len(slots)] + rng.uniform(0.3, 0.7)) / len(slots) * span)
        box = Image.fromarray(drawn).getbbox() or (0, 0, 1, 1)
        cut = Image.fromarray(drawn).crop(box)
        left = min(max(x - cut.width // 2, 0), max(span - cut.width, 0))
        canvas.alpha_composite(cut, (left, max(0, floor - cut.height + round(0.012 * height))))
    made: Rgba = np.asarray(canvas).copy()
    return made


def flatten(layers: list[Layer], width: int, height: int, camera: float = 0.0) -> Rgba:
    """The scene as a screen shows it, with the camera so many pixels to the right."""
    screen = Image.new("RGBA", (width, height))
    for layer in layers:
        columns = (np.arange(width) + round(camera * layer.parallax)) % layer.image.shape[1]
        screen.alpha_composite(Image.fromarray(layer.image[:, columns]))
    made: Rgba = np.asarray(screen).copy()
    return made
