"""What the playable page of a painted game needs besides the characters: the place and its things.

``briga_de_rua`` is a street with depth and several enemies, ``rpg_turnos`` a battle with commands,
``fazenda`` a farm to work on, and the other games seen from above a field with villagers, enemies
and objects.
"""

from __future__ import annotations

import base64
import io
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

from PIL import Image

from spriteforge.overworld.cast import games
from spriteforge.scenery import scene as scenery

TEMPLATE = Path(__file__).parents[2] / "api" / "static" / "adventure.html"
_THINGS = {  # height in body heights of a person
    "briga_de_rua": {"barril": .5, "caixa": .45, "cone": .32, "carro": .85},
    "rpg_turnos": {},
    "rpg": {"arvore": 2.3, "arbusto": .6, "casa": 3.0, "barril": .55, "bau": .5, "placa": .7,
            "cogumelo": .35, "pedra": .5},
    "fazenda": {"arvore": 2.3, "arbusto": .6, "casa": 3.0, "barril": .55, "caixa": .45, "placa": .7,
                "cogumelo": .35, "pedra": .5},
}
_PLACES = {"briga_de_rua": "cidade à noite", "rpg_turnos": "floresta ao entardecer"}
_GROUNDS = {"briga_de_rua": "chao_rua", "rpg": "chao_grama", "fazenda": "chao_grama"}


def kind_of(genre: str | None) -> str | None:
    """Which of the four games shows this genre, or None for the arena."""
    if genre in ("briga_de_rua", "rpg_turnos", "fazenda"):
        return genre
    return "rpg" if genre in games() else None


def _painting(name: str, height: int) -> tuple[Image.Image, str] | None:
    file = resources.files("spriteforge") / "data" / "scenery" / f"{name}.webp"
    if not file.is_file():
        return None
    image = Image.open(io.BytesIO(file.read_bytes())).convert("RGBA")
    image = image.crop(image.getchannel("A").getbbox())
    image.thumbnail((height * 4, height), Image.Resampling.LANCZOS)
    return image, _url(image)


def _url(image: Image.Image) -> str:
    data = io.BytesIO()
    image.save(data, "WEBP", quality=86, method=4)
    return "data:image/webp;base64," + base64.b64encode(data.getvalue()).decode("ascii")


@lru_cache(maxsize=4)
def place(kind: str) -> tuple[dict[str, str], dict[str, Any]]:
    """The images of a place and the notes that say how to use them."""
    images: dict[str, str] = {}
    notes: dict[str, Any] = {"things": {}, "layers": [], "ground": .7}
    for name, share in _THINGS[kind].items():
        found = _painting(name, min(520, round(share * 230)))
        if found:
            images[f"thing_{name}"] = found[1]
            notes["things"][name] = share
    food = _painting("coracao", 96) if kind == "briga_de_rua" else None
    if food:
        images["food"] = food[1]
    ground = _painting(_GROUNDS[kind], 384) if kind in _GROUNDS else None
    if ground:
        images["floor"] = ground[1]
    text = _PLACES.get(kind)
    spot = scenery.find_place(text) if text else None
    if text and spot:
        scene = scenery.compose(text, spot, 16, 540, 3)
        notes["ground"] = round(scene.ground / 540, 4)
        for i, layer in enumerate(scene.layers):
            images[f"far{i}"] = _url(Image.fromarray(layer.image))
            notes["layers"].append({"image": f"far{i}", "parallax": layer.parallax,
                                    "scroll": [s / 540 for s in layer.scroll],
                                    "tiled": layer.wraps_down})
    return images, notes
