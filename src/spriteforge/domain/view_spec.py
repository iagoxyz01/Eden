from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field

from spriteforge.domain.base import SpecModel


class Direction(StrEnum):
    N = "N"
    NE = "NE"
    E = "E"
    SE = "SE"
    S = "S"
    SW = "SW"
    W = "W"
    NW = "NW"

    @property
    def yaw(self) -> float:
        """Rotation around the vertical axis; 0 faces the viewer and 90 faces right."""
        return {"S": 0, "SE": 45, "E": 90, "NE": 135, "N": 180, "NW": 225, "W": 270, "SW": 315}[
            self.value
        ]

    @property
    def mirrored(self) -> Direction:
        pairs = {"E": "W", "W": "E", "NE": "NW", "NW": "NE", "SE": "SW", "SW": "SE"}
        return Direction(pairs.get(self.value, self.value))


FOUR_DIRECTIONS = [Direction.S, Direction.W, Direction.E, Direction.N]
EIGHT_DIRECTIONS = list(Direction)
ISO_DIRECTIONS = [Direction.SE, Direction.SW, Direction.NE, Direction.NW]

ViewKind = Literal["side", "topdown", "isometric", "overhead"]


class ViewSpec(SpecModel):
    """A persisted camera. The view is geometry, never just a word in the prompt."""

    kind: ViewKind = "topdown"
    camera_pitch: float = Field(default=28.0, ge=0, le=80)
    light: tuple[float, float, float] = (-0.55, 0.75, 0.6)
    directions: list[Direction] = Field(default_factory=lambda: list(FOUR_DIRECTIONS))
    allow_mirroring: bool = False
    quarter: float = Field(
        default=0, ge=0, le=45, description="Degrees that E and W turn towards the viewer")
    tile_ratio: float = Field(default=1.0, gt=0, le=1, description="Ground tile height / width")

    def yaw(self, direction: Direction) -> float:
        toward = {"E": -self.quarter, "W": self.quarter}.get(direction.value, 0)
        return direction.yaw + toward

    @classmethod
    def preset(cls, kind: ViewKind) -> ViewSpec:
        if kind == "side":
            # Light from almost ahead, so that faces are lit whichever way they look.
            return cls(kind=kind, camera_pitch=0, directions=[Direction.E, Direction.W],
                       light=(-0.22, 0.8, 0.7))
        if kind == "overhead":  # straight down, for racing and space games
            return cls(kind=kind, camera_pitch=78)
        if kind == "isometric":
            return cls(
                kind=kind, camera_pitch=30, directions=list(ISO_DIRECTIONS), tile_ratio=0.5
            )
        return cls(kind=kind)
