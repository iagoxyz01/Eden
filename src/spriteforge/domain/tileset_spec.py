from __future__ import annotations

from typing import Literal

from pydantic import Field

from spriteforge.domain.base import SAFE_ID, SpecModel

Material = Literal[
    "grass", "dirt", "stone", "water", "sand", "lava", "snow", "wood", "brick", "soil", "path", "floor",
    "asphalt", "lawn", "leaves", "ice", "mud", "swamp", "moss", "gloom", "marble", "tiles", "carpet",
    "metal",
    "cloud",
    "cracked", "ash", "gravel", "crystal", "candy", "tatami", "hexes", "circuit", "bones", "flowers",
    "gold", "coral", "blood", "acid",
]
TileLayout = Literal["seamless", "wang16", "blob47"]


class TilesetSpec(SpecModel):
    name: str = Field(default="tileset", pattern=SAFE_ID)
    material: Material = "grass"
    base: Material | None = Field(default="dirt", description="Lower terrain; null = transparent")
    layout: TileLayout = "blob47"
    tile_size: int = Field(default=32, ge=8, le=256)
    columns: int = Field(default=8, ge=1, le=64)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    variants: bool = Field(
        default=False, description="Add tiles of the same ground with flowers, stones or crops")
    roughness: float = Field(default=0.5, ge=0, le=1)
