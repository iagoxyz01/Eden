"""Grid packing: one row per animation and direction. Sprites are never rotated or trimmed."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from spriteforge.domain.animation_spec import Phase
from spriteforge.domain.character_spec import Anchor
from spriteforge.domain.metadata import Box, FrameMetadata
from spriteforge.storage.images import Rgba
from spriteforge.validation.metrics import bbox

MAX_ROWS_HEIGHT = 8192


@dataclass
class SpriteFrame:
    name: str
    image: Rgba
    pivot: tuple[float, float]
    animation: str = "static"
    direction: str | None = None
    index: int = 0
    duration_ms: int = 100
    loop: bool = True
    anchors: dict[str, Anchor] = field(default_factory=dict)
    phase: Phase | None = None
    hurtbox: Box | None = None
    hitbox: Box | None = None
    seed: int = 0
    mirrored_from: str | None = None

    @property
    def clip(self) -> str:
        return f"{self.animation}_{self.direction}" if self.direction else self.animation


def pack(
    frames: list[SpriteFrame], columns: int | None = None, padding: int = 0
) -> tuple[Rgba, list[FrameMetadata]]:
    """Without ``columns`` every clip gets its own row; with it, frames flow in a grid.

    A sheet with very many clips also becomes a grid, because GPUs limit the texture side.
    """
    if not frames:
        raise ValueError("nothing to pack")
    if len({f.name for f in frames}) != len(frames):
        raise ValueError("frame names must be unique")
    cell_w = max(f.image.shape[1] for f in frames) + padding
    cell_h = max(f.image.shape[0] for f in frames) + padding
    if not columns and len({f.clip for f in frames}) * cell_h > MAX_ROWS_HEIGHT:
        columns = math.ceil(math.sqrt(len(frames) * cell_h / cell_w))  # too tall: use a grid
    places: list[tuple[int, int]] = []
    if columns:
        places = [(i % columns, i // columns) for i in range(len(frames))]
    else:
        rows: dict[str, int] = {}
        used: dict[str, int] = {}
        for f in frames:
            row = rows.setdefault(f.clip, len(rows))
            places.append((used.get(f.clip, 0), row))
            used[f.clip] = used.get(f.clip, 0) + 1
    width = (max(x for x, _ in places) + 1) * cell_w - padding
    height = (max(y for _, y in places) + 1) * cell_h - padding
    if width > 16384 or height > 16384:
        raise ValueError(f"atlas would be {width}x{height}; split the request")
    sheet = np.zeros((height, width, 4), dtype=np.uint8)
    out = []
    for f, (cx, cy) in zip(frames, places, strict=True):
        x, y = cx * cell_w, cy * cell_h
        h, w = f.image.shape[:2]
        sheet[y: y + h, x: x + w] = f.image
        out.append(FrameMetadata(
            name=f.name, index=f.index, animation=f.animation, direction=f.direction, x=x, y=y,
            w=w, h=h, duration_ms=f.duration_ms, loop=f.loop, pivot=f.pivot, bbox=bbox(f.image),
            anchors=f.anchors, phase=f.phase, hurtbox=f.hurtbox,
            hitbox=f.hitbox, seed=f.seed, mirrored_from=f.mirrored_from))
    return sheet, out
