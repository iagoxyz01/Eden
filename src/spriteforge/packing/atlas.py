"""Grid packing: one row per animation and direction. Sprites are never rotated.

They are not trimmed either, unless the sheet would be larger than a graphics card can load.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from spriteforge.domain.animation_spec import Phase
from spriteforge.domain.character_spec import Anchor
from spriteforge.domain.metadata import Box, EffectCue, FrameMetadata
from spriteforge.storage.images import Rgba
from spriteforge.validation.metrics import bbox

MAX_SIDE = 8192


@dataclass
class Overlay:
    """Effect pixels that go over or under a frame, kept apart from the body."""

    kind: str
    image: Rgba
    x: int
    y: int
    behind: bool = False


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
    effects: list[Overlay] = field(default_factory=list)
    seed: int = 0
    mirrored_from: str | None = None

    def composed(self) -> Rgba:
        """The frame with its effects, for previews."""
        if not self.effects:
            return self.image
        canvas = Image.new("RGBA", (self.image.shape[1], self.image.shape[0]))
        layers = [(e, e.behind) for e in self.effects]
        for overlay, behind in layers:
            if behind:
                canvas.alpha_composite(Image.fromarray(overlay.image), (overlay.x, overlay.y))
        canvas.alpha_composite(Image.fromarray(self.image))
        for overlay, behind in layers:
            if not behind:
                canvas.alpha_composite(Image.fromarray(overlay.image), (overlay.x, overlay.y))
        return np.asarray(canvas)

    @property
    def clip(self) -> str:
        return f"{self.animation}_{self.direction}" if self.direction else self.animation


def pack(
    frames: list[SpriteFrame], columns: int | None = None, padding: int = 0, trim: bool = False,
) -> tuple[Rgba, list[FrameMetadata]]:
    """Without ``columns`` every clip gets its own row; with it, frames flow in a grid.

    A sheet with very many clips also becomes a grid, because GPUs limit the texture side. There,
    equal pictures share a cell: a pose that is held does not need two. With ``trim``, a sheet that
    is still too large goes without the empty margins of its frames.
    """
    if not frames:
        raise ValueError("nothing to pack")
    if len({f.name for f in frames}) != len(frames):
        raise ValueError("frame names must be unique")
    cell_w = max(f.image.shape[1] for f in frames) + padding
    cell_h = max(f.image.shape[0] for f in frames) + padding
    share = not columns and len({f.clip for f in frames}) * cell_h > MAX_SIDE
    keys = [_digest(f) if share else f.name.encode() for f in frames]
    if share:
        columns = math.ceil(math.sqrt(len(set(keys)) * cell_h / cell_w))  # too tall: use a grid
    places: list[tuple[int, int]] = []
    if columns:
        cells: dict[bytes, int] = {}
        for k in keys:
            place = cells.setdefault(k, len(cells))
            places.append((place % columns, place // columns))
    else:
        rows: dict[str, int] = {}
        used: dict[str, int] = {}
        for f in frames:
            row = rows.setdefault(f.clip, len(rows))
            places.append((used.get(f.clip, 0), row))
            used[f.clip] = used.get(f.clip, 0) + 1
    width = (max(x for x, _ in places) + 1) * cell_w - padding
    height = (max(y for _, y in places) + 1) * cell_h - padding
    if trim and max(width, height) > MAX_SIDE:
        return _pack_trimmed(frames)
    if width > 16384 or height > 16384:
        raise ValueError(f"atlas would be {width}x{height}; split the request")
    sheet = np.zeros((height, width, 4), dtype=np.uint8)
    out = []
    for f, (cx, cy) in zip(frames, places, strict=True):
        x, y = cx * cell_w, cy * cell_h
        h, w = f.image.shape[:2]
        sheet[y: y + h, x: x + w] = f.image
        out.append(_described(f, x, y))
    return sheet, out


def _digest(f: SpriteFrame) -> bytes:
    return hashlib.sha1(f.image.tobytes(), usedforsecurity=False).digest()


def _described(f: SpriteFrame, x: int, y: int, cut: Box | None = None) -> FrameMetadata:
    h, w = f.image.shape[:2]
    return FrameMetadata(
        name=f.name, index=f.index, animation=f.animation, direction=f.direction, x=x, y=y,
        w=w, h=h, cut=cut, duration_ms=f.duration_ms, loop=f.loop, pivot=f.pivot, bbox=bbox(f.image),
        anchors=f.anchors, phase=f.phase, hurtbox=f.hurtbox,
        hitbox=f.hitbox, effects=[EffectCue(
            kind=e.kind, image=f"effects/{f.name}_{n}.png", x=e.x, y=e.y, w=e.image.shape[1],
            h=e.image.shape[0], behind=e.behind) for n, e in enumerate(f.effects)],
        seed=f.seed, mirrored_from=f.mirrored_from)


def shelves(sizes: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], tuple[int, int]]:
    """Set boxes of ``(w, h)`` in rows, the tallest first. Their corners, and the size of the sheet."""
    area = sum((w + 2) * (h + 2) for w, h in sizes)
    side = min(MAX_SIDE, max(math.ceil(math.sqrt(area) * 1.03), max(w for w, _ in sizes)))
    spots = [(0, 0)] * len(sizes)
    x = y = row = wide = 0
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i][1]):
        w, h = sizes[i]
        if x + w > side:
            x, y, row = 0, y + row + 2, 0
        spots[i] = (x, y)
        wide = max(wide, x + w)
        x, row = x + w + 2, max(row, h)
    if y + row > 16384:
        raise ValueError(f"atlas would be {side}x{y + row}; split the request")
    return spots, (wide, y + row)


def _pack_trimmed(frames: list[SpriteFrame]) -> tuple[Rgba, list[FrameMetadata]]:
    """Shelves of trimmed pictures."""
    keys = [_digest(f) for f in frames]
    first = dict(zip(reversed(keys), reversed(frames), strict=True))
    boxes = {k: Image.fromarray(f.image).getchannel("A").getbbox() or (0, 0, 1, 1)
             for k, f in first.items()}
    spots, (width, height) = shelves([(b[2] - b[0], b[3] - b[1]) for b in boxes.values()])
    places = dict(zip(boxes, spots, strict=True))
    sheet = np.zeros((height, width, 4), dtype=np.uint8)
    for k, (left, top) in places.items():
        x0, y0, x1, y1 = boxes[k]
        sheet[top: top + y1 - y0, left: left + x1 - x0] = first[k].image[y0:y1, x0:x1]
    return sheet, [_described(f, *places[k], boxes[k]) for f, k in zip(frames, keys, strict=True)]
