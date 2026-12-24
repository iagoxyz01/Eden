"""The painted pieces that come with the program: scenery layers, objects and materials.

They were painted by the anime model over plain guides, once, and are only dyed, lit and put
together here. No model runs.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from spriteforge.storage.images import Rgba

FOLDER = Path(__file__).parents[1] / "data" / "scenery"


@lru_cache(maxsize=1)
def index() -> dict[str, dict[str, Any]]:
    """What is known of every piece: its size, and for layers where the ground begins."""
    path = FOLDER / "index.json"
    found: dict[str, dict[str, Any]] = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    return found


@lru_cache(maxsize=24)
def _open(name: str) -> Image.Image:
    with Image.open(FOLDER / f"{name}.webp") as image:
        return image.convert("RGBA")


def piece(name: str) -> Rgba:
    image: Rgba = np.asarray(_open(name)).copy()
    return image


def resized(image: Rgba, width: int, height: int, wraps: bool = False) -> Rgba:
    """Smaller or larger without dark fringes. ``wraps`` keeps the two sides matching."""
    pad = 0
    if wraps:
        pad = max(1, image.shape[1] // 16)
        image = np.concatenate([image[:, -pad:], image, image[:, :pad]], 1)
    soft = image.astype(np.float32)
    soft[..., :3] *= soft[..., 3:] / 255
    scale = width / (image.shape[1] - 2 * pad)
    box = (pad, 0, image.shape[1] - pad, image.shape[0])
    method = (
        Image.Resampling.LANCZOS
        if scale > 1
        else Image.Resampling.BOX
        if scale < 0.5
        else Image.Resampling.BICUBIC
    )
    planes = [
        np.asarray(Image.fromarray(soft[..., c]).resize((width, height), method, box)) for c in range(4)
    ]
    out = np.stack(planes, -1)
    alpha = np.clip(out[..., 3:], 0, 255)
    out[..., :3] = np.where(alpha > 0.5, out[..., :3] * 255 / np.maximum(alpha, 0.5), 0)
    out[..., 3:] = alpha
    made: Rgba = np.rint(np.clip(out, 0, 255)).astype(np.uint8)
    return made
