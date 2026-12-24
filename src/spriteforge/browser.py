"""The painted fighters inside a web page: the same generator, one move at a time.

``mobile/worker.js`` runs this with Pyodide, which is Python for the browser, so a phone makes the
sprites by itself. The drawings of a body are fetched when a character first needs them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from spriteforge.config import Settings
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.engine import Painted, Progress, SpriteForge, Take
from spriteforge.fighter.clips import FIGHT_CLIPS
from spriteforge.fighter.kit import FOLDER
from spriteforge.fighter.talents import told
from spriteforge.packing.atlas import SpriteFrame, shelves
from spriteforge.packing.exporters.playtest import move_label
from spriteforge.storage.images import Rgba
from spriteforge.validation.metrics import bbox


class NeedsBody(Exception):
    """The drawings of this body are not here yet."""

    def __init__(self, body: str) -> None:
        super().__init__(body)
        self.body = body


class Studio:
    """Makes the moves of one character after another, and remembers what it painted of the last."""

    def __init__(self, home: Path) -> None:
        self.engine = SpriteForge(Settings(home=home))
        self.prompt = ""
        self.painted = Painted()

    def make(self, prompt: str, moves: list[str], progress: Progress = lambda f, m: None) -> tuple[
            str, Rgba]:
        """A sheet with these moves, and a JSON text that says where each frame lies."""
        if prompt != self.prompt:
            self.prompt, self.painted = prompt, Painted()
        request = GenerationRequest(task="fighter", prompt=prompt, backend="kit", seed=1)
        try:
            take = self.engine.fighter_take(request, progress, moves, self.painted)
        except FileNotFoundError as error:
            missing = Path(str(error.filename))
            if missing.parent.parent != FOLDER:
                raise
            raise NeedsBody(missing.parent.name) from error
        self.painted = take.painted
        notes, sheet = sheet_of(take)
        return json.dumps(notes, ensure_ascii=False), sheet


def sheet_of(take: Take) -> tuple[dict[str, Any], Rgba]:
    """The frames with their effects, trimmed and set on one sheet. Points are in pixels of the frame."""
    pictures, boxes = [], []
    for frame in take.frames:
        whole = frame.composed()
        x0, y0, x1, y1 = bbox(whole) or (0, 0, 1, 1)
        pictures.append(whole[y0:y1, x0:x1])
        boxes.append((x0, y0))
    spots, (width, height) = shelves([(p.shape[1], p.shape[0]) for p in pictures])
    sheet = np.zeros((height, width, 4), np.uint8)
    frames = []
    for frame, picture, (left, top), (x, y) in zip(take.frames, pictures, boxes, spots, strict=True):
        h, w = picture.shape[:2]
        sheet[y:y + h, x:x + w] = picture
        frames.append({"move": frame.animation, "x": x, "y": y, "w": w, "h": h,
                       **_note(frame, left, top)})
    own = told(take.spec.prompt).names
    return {
        "prompt": take.spec.prompt, "body": round(take.spec.body_scale * take.spec.height),
        "size": [width, height], "frames": frames, "said": take.warnings,
        "moves": [{"name": n, "usual": n in FIGHT_CLIPS,
                   **dict(zip(("label", "group"), move_label(n, own), strict=True))}
                  for n in take.moves]}, sheet


def _note(frame: SpriteFrame, left: int, top: int) -> dict[str, Any]:
    def moved(box: tuple[int, int, int, int] | None) -> list[int] | None:
        return [box[0] - left, box[1] - top, box[2] - left, box[3] - top] if box else None

    return {"ms": frame.duration_ms, "loop": frame.loop, "phase": frame.phase,
            "pivot": [frame.pivot[0] - left, frame.pivot[1] - top],
            "hurtbox": moved(frame.hurtbox), "hitbox": moved(frame.hitbox)}
