"""The anatomy lab: mix parts of the painted bodies and see one pose with its skeleton at once."""

from __future__ import annotations

import base64
import io
from typing import Annotated, Any

from fastapi import APIRouter
from PIL import Image
from pydantic import Field

from spriteforge.api.v1.schemas import Strict
from spriteforge.fighter import anatomy, kit
from spriteforge.fighter.hybrid import Part
from spriteforge.fighter.physique import DEFAULT, PHYSIQUES

router = APIRouter(prefix="/anatomy", tags=["anatomy"])
Colour = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]


class PoseAsk(Strict):
    body: str = DEFAULT
    pose: str = "idle"
    parts: dict[Part, str] = Field(default_factory=dict)
    skin: Colour = "#f3c9a6"
    hair: Colour = "#e4e4ea"
    cloth: Colour = "#3a68c4"
    belt: Colour = "#c23b3b"


@router.get("")
def bodies() -> dict[str, Any]:
    """Every painted body with its proportions, and the poses that can be shown."""
    return {
        "bodies": [{"name": p.name, "label": p.label, "creature": p.creature, **anatomy.measures(p)}
                   for p in PHYSIQUES.values() if kit.ready(p.name)],
        "poses": [{"name": n, "label": t} for n, t in anatomy.POSES.items()],
        "bones": anatomy.BONES,
        "colours": [{"label": word.capitalize(), "value": value} for word, _, value in anatomy.COLOURS],
        "skins": [{"label": word.capitalize(), "value": value} for word, value in anatomy.SKINS]}


@router.post("/pose")
def pose(ask: PoseAsk) -> dict[str, Any]:
    """One pose as a picture, with joints, centre of mass and support in pixels of that picture."""
    found = anatomy.study(ask.body, ask.pose, {
        "skin": ask.skin, "hair": ask.hair, "cloth": ask.cloth, "pants": ask.cloth, "cape": ask.belt,
    }, ask.parts)
    file = io.BytesIO()
    Image.fromarray(found.drawing.image).save(file, "WEBP", quality=90)
    size = found.drawing.image.shape
    return {
        "image": "data:image/webp;base64," + base64.b64encode(file.getvalue()).decode(),
        "width": size[1], "height": size[0], "ground": found.drawing.ground,
        "scale": found.drawing.scale, "joints": found.joints,
        "near": anatomy.sides(found.drawing)["near"],
        "balance": found.balance, "stand_in": found.stand_in,
        "text": anatomy.in_words(ask.body, ask.parts, ask.model_dump())}
