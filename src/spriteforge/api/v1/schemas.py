from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from spriteforge.domain.base import SAFE_ID
from spriteforge.domain.character_spec import CharacterSpec, Equipment, Style
from spriteforge.domain.view_spec import Direction, ViewKind
from spriteforge.engine import Region


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CharacterCreate(Strict):
    prompt: str = Field(min_length=1, max_length=2000)
    id: str | None = Field(default=None, pattern=SAFE_ID)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    width: int = Field(default=64, ge=16, le=512)
    height: int = Field(default=64, ge=16, le=512)
    style: Style = "pixel_art"
    view: ViewKind = "topdown"
    directions: list[Direction] | None = None
    backend: str = Field(default="auto", max_length=40)
    allow_mirroring: bool = False
    overwrite: bool = False
    genre: str | None = Field(default=None, max_length=40)


class CharacterCreated(Strict):
    character: CharacterSpec
    warnings: list[str]


class EquipmentEdit(Strict):
    equipment: Equipment


class ValidateRequest(Strict):
    asset_id: str = Field(max_length=96)


class RegenerateRequest(Strict):
    asset_id: str = Field(max_length=96)
    frames: list[str] = Field(min_length=1, max_length=512, description="Names, or ['all']")
    region: Region = "frame"
    bbox: tuple[int, int, int, int] | None = None
    mask_png_base64: str | None = None
    layer: str | None = Field(default=None, max_length=40)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    backend: str | None = Field(default=None, max_length=40)


class Capabilities(Strict):
    version: str
    tasks: list[str]
    animations: list[str]
    animation_info: list[dict[str, str]]
    genres: list[dict[str, Any]]
    directions: list[str]
    styles: list[str]
    views: list[str]
    materials: list[str]
    tile_layouts: list[str]
    equipment: dict[str, list[str]]
    pixel_grids: list[int]
    physiques: list[dict[str, Any]]
    overworld: dict[str, list[dict[str, Any]]]
    gear: list[dict[str, Any]]
    backends: list[dict[str, Any]]
    limits: dict[str, int]
