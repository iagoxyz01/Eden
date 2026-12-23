"""Reading text from pictures. The rest of the code only knows ``TextReader``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

import numpy as np

from spriteforge.storage.images import Rgba


@dataclass
class Line:
    text: str
    confidence: float


class TextReader(ABC):
    name: str

    @abstractmethod
    def available(self) -> tuple[bool, str]: ...

    @abstractmethod
    def read(self, image: Rgba) -> list[Line]:
        """Lines from top to bottom. Pieces on the same row are joined."""


class RapidReader(TextReader):
    """RapidOCR (Apache-2.0) runs the PaddleOCR models on the processor."""

    name = "rapidocr"

    def __init__(self) -> None:
        self._engine: Any = None

    def available(self) -> tuple[bool, str]:
        if find_spec("rapidocr") and find_spec("onnxruntime"):
            return True, "ready"
        return False, 'pip install -e ".[cards]"'

    def read(self, image: Rgba) -> list[Line]:
        if self._engine is None:
            from rapidocr import RapidOCR

            self._engine = RapidOCR(params={"Global.log_level": "error"})
        alpha = image[..., 3:].astype(np.float32) / 255
        flat = (image[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        found = self._engine(flat[..., ::-1])
        if found.txts is None:
            return []
        pieces = [
            (float(np.min(box[:, 1])), float(np.max(box[:, 1])), float(np.min(box[:, 0])),
             float(np.max(box[:, 0])), text, float(score))
            for box, text, score in zip(found.boxes, found.txts, found.scores, strict=True)]
        return join_rows(pieces)


Piece = tuple[float, float, float, float, str, float]  # top, bottom, left, right, text, score


def join_rows(pieces: list[Piece]) -> list[Line]:
    """A label and its value are often separate pieces of the same row."""
    rows: list[list[Piece]] = []
    for piece in sorted(pieces, key=lambda p: (p[0] + p[1]) / 2):
        middle = (piece[0] + piece[1]) / 2
        last = rows[-1] if rows else None
        if last and last[0][0] <= middle <= last[0][1] and _near(last, piece):
            last.append(piece)
        else:
            rows.append([piece])
    out = []
    for row in rows:
        row.sort(key=lambda p: p[2])
        out.append(Line(" ".join(p[4].strip() for p in row), min(p[5] for p in row)))
    return out


def _near(row: list[Piece], piece: Piece) -> bool:
    """Columns far apart are different texts."""
    height = piece[1] - piece[0]
    gap = min(max(piece[2] - p[3], p[2] - piece[3]) for p in row)
    return gap < 6 * height
