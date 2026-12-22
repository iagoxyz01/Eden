from __future__ import annotations

from pydantic import Field, field_validator

from spriteforge.domain.base import SpecModel
from spriteforge.pixel.color import parse_hex, to_hex


class PaletteSpec(SpecModel):
    """An ordered set of opaque colours. ``locked`` forbids any other colour in the output."""

    palette_id: str = "default"
    colors: list[str] = Field(default_factory=list, max_length=256)
    locked: bool = True
    max_colors: int = Field(default=48, ge=2, le=256)

    @field_validator("colors")
    @classmethod
    def _normalise(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(to_hex(parse_hex(c)) for c in value))
