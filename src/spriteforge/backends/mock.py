"""Backends that need no weights."""

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

import numpy as np
from PIL import Image

from spriteforge.backends.base import BackendRequest, GenerationBackend


class ProceduralBackend(GenerationBackend):
    """The rig's own render is the final art, so ``generate`` is never called for it."""

    name: ClassVar[str] = "procedural"
    neural: ClassVar[bool] = False
    default_model: ClassVar[str] = "spriteforge/procedural"
    capabilities: ClassVar[frozenset[str]] = frozenset({"img2img", "inpaint", "pose"})

    def availability(self) -> tuple[bool, str]:
        return True, "ready"

    def generate(self, request: BackendRequest) -> Image.Image:
        if request.init_image is None:
            raise ValueError("the procedural backend needs a guide image")
        return request.init_image


class MockBackend(GenerationBackend):
    """Imitates a neural refiner: a seeded, deterministic disturbance of the guide.

    It drives the whole neural path (canvas, masks, palette, compositing) in tests and CI.
    """

    name: ClassVar[str] = "mock"
    default_model: ClassVar[str] = "spriteforge/mock"
    capabilities: ClassVar[frozenset[str]] = frozenset(
        {"text2img", "img2img", "inpaint", "reference", "pose", "motion"})
    canvas: ClassVar[int] = 512

    def availability(self) -> tuple[bool, str]:
        return True, "ready (test backend, not real art)"

    def generate(self, request: BackendRequest) -> Image.Image:
        rng = np.random.default_rng(request.seed)
        size = (request.width, request.height)
        if request.init_image is None:
            base = np.full((*size[::-1], 3), 236, dtype=np.int16)
            y, x = np.mgrid[0:size[1], 0:size[0]]
            inside = ((x / size[0] - 0.5) / 0.3) ** 2 + ((y / size[1] - 0.5) / 0.36) ** 2 < 1
            base[inside] = rng.integers(40, 200, 3)
        else:
            base = np.asarray(request.init_image.convert("RGB").resize(size), dtype=np.int16)
        cells = rng.integers(-60, 61, (size[1] // 16 + 1, size[0] // 16 + 1, 3))
        noise = np.repeat(np.repeat(cells, 16, 0), 16, 1)[: size[1], : size[0]]
        out = np.clip(base + noise * request.strength, 0, 255).astype(np.uint8)
        if request.mask is not None and request.init_image is not None:
            keep = np.asarray(request.mask.image.convert("L").resize(size)) < 128
            out[keep] = base[keep].astype(np.uint8)
        return Image.fromarray(out)

    def generate_clip(self, request: BackendRequest, frames: list[Image.Image]) -> list[Image.Image]:
        return [self.generate(replace(request, init_image=f)) for f in frames]
