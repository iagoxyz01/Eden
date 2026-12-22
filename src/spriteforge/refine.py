"""Neural refinement of rig renders.

All frames of a clip share one canvas, so the model's attention sees them together. The
silhouette, the pivot and (for pixel art) the palette still come from the spec, which means that
the model can add detail but cannot move or recolour the character.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from spriteforge.backends.base import BackendRequest, GenerationBackend
from spriteforge.conditioning.controlnet import ControlNetConditioner
from spriteforge.conditioning.ip_adapter import IPAdapterConditioner
from spriteforge.conditioning.masks import MaskConditioner
from spriteforge.conditioning.pose import PoseConditioner
from spriteforge.conditioning.reference import ReferenceConditioner
from spriteforge.domain.animation_spec import AnimationSpec
from spriteforge.domain.base import sha256_bytes
from spriteforge.domain.character_spec import CharacterSpec, Style
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.seeds import derive_seed
from spriteforge.domain.view_spec import Direction
from spriteforge.packing.atlas import SpriteFrame
from spriteforge.pixel.cleanup import key_background
from spriteforge.pixel.palette import extract_palette
from spriteforge.pixel.pipeline import pixelize
from spriteforge.render.character import render_character
from spriteforge.reproducibility import STEPS_FACTOR
from spriteforge.storage.cache import ImageCache, cache_key
from spriteforge.storage.images import Rgba, png_bytes

BACKDROP = (236, 236, 236)
STYLE_WORDS: dict[Style, str] = {
    "pixel_art": "pixel art game sprite, crisp clusters, limited palette",
    "flat": "flat vector game sprite, clean shapes",
    "anime": "anime style game sprite, cel shading",
    "painted": "hand painted game sprite, soft brush shading",
}
VIEW_WORDS = {"side": "side view", "topdown": "three-quarter top-down view",
              "isometric": "isometric view", "overhead": "seen from directly above"}
Step = Callable[[float, str], None]


def flatten(image: Rgba, backdrop: tuple[int, int, int] = BACKDROP) -> Image.Image:
    alpha = image[..., 3:] / 255.0
    rgb = image[..., :3] * alpha + np.array(backdrop) * (1 - alpha)
    return Image.fromarray(np.rint(rgb).astype(np.uint8))


def plan_canvas(count: int, width: int, height: int, limit: int) -> tuple[int, int, int]:
    """Columns, rows and integer zoom for ``count`` sprites on a canvas divisible by 16."""
    best: tuple[int, int, int] | None = None
    for columns in range(1, count + 1):
        rows = math.ceil(count / columns)
        zoom = min(limit // (columns * width), limit // (rows * height))
        while zoom > 0 and (zoom * width % 16 or zoom * height % 16):
            zoom -= 1
        if zoom > 0 and (best is None or zoom > best[2]):
            best = (columns, rows, zoom)
    if best is None:
        raise ValueError(
            f"{count} sprites of {width}x{height} do not fit a {limit}px canvas; "
            "for neural backends use sizes that are multiples of 16")
    return best


def canvas_capacity(width: int, height: int, limit: int, most: int) -> int:
    """How many sprites of this size can share one canvas (at least 1)."""
    for count in range(most, 1, -1):
        try:
            plan_canvas(count, width, height, limit)
        except ValueError:
            continue
        return count
    return 1


class Refiner:
    max_per_canvas = 9

    def __init__(
        self, backend: GenerationBackend, cache: ImageCache, request: GenerationRequest
    ) -> None:
        self.backend = backend
        self.cache = cache
        self.request = request

    # --- shared -----------------------------------------------------------------------
    def _steps(self) -> int:
        if self.request.steps:
            return self.request.steps
        return max(1, round(self.backend.default_steps * STEPS_FACTOR[self.request.profile]))

    def _run(self, call: BackendRequest) -> Rgba:
        """Generate, or reuse the cached image when every input is identical."""
        def digest(image: Image.Image | None) -> str | None:
            return None if image is None else sha256_bytes(
                png_bytes(np.asarray(image.convert("RGBA"))))

        adapter = call.ip_adapter
        inputs: dict[str, Any] = {
            "prompt": call.prompt, "negative": call.negative_prompt, "seed": call.seed,
            "size": [call.width, call.height], "steps": call.steps, "guidance": call.guidance,
            "strength": call.strength, "init": digest(call.init_image),
            "mask": digest(call.mask.image) if call.mask else None,
            "controlnets": [[c.model_id, digest(c.image), c.scale] for c in call.controlnets],
            "adapter": [adapter.model_id, adapter.weight_name, adapter.reference.scale,
                        [digest(i) for i in adapter.reference.images]] if adapter else None,
            "loras": call.lora_paths, "profile": self.request.profile}

        def key() -> str:
            # Loading the weights resolves the revision and scheduler, so ask again afterwards.
            return cache_key(backend=self.backend.describe(), **inputs)

        cached = self.cache.get(key())
        if cached is not None:
            return cached
        image = np.asarray(self.backend.generate(call).convert("RGBA")).copy()
        self.cache.put(key(), image)
        return image

    def _prompt(self, spec: CharacterSpec, extra: str) -> str:
        # CLIP reads 77 tokens, so the identity comes first.
        return ", ".join(p for p in (
            spec.prompt, STYLE_WORDS[spec.style], VIEW_WORDS[spec.view.kind], extra,
            "plain light grey background") if p)

    def _references(self, spec: CharacterSpec, images: list[Rgba]) -> IPAdapterConditioner | None:
        weights = self.backend.ip_adapter_weights
        if not images or not weights or "reference" not in self.backend.capabilities:
            return None
        big = []
        for im in images[:4]:
            zoom = max(1, 512 // max(im.shape[:2]))
            big.append(flatten(np.repeat(np.repeat(im, zoom, 0), zoom, 1)))
        scale = 0.7 if self.request.consistency_profile == "strict" else 0.45
        return IPAdapterConditioner(ReferenceConditioner(big, scale), *weights)

    def _finish(self, rgb: Rgba, guide: Rgba, spec: CharacterSpec) -> Rgba:
        """Cut the refined cell with the guide's own alpha: an explicit mask, not a guess."""
        cut = rgb.copy()
        cut[..., 3] = guide[..., 3]
        if spec.style == "pixel_art":
            colours = spec.palette.colors if spec.palette.locked else extract_palette(
                [cut], spec.palette.max_colors)
            return pixelize(cut, spec.width, spec.height, colours,
                            outline=spec.appearance.materials.get("outline"))
        return area_resize(cut, spec.width, spec.height)

    # --- characters -------------------------------------------------------------------
    def refine_character(
        self, spec: CharacterSpec, frames: list[SpriteFrame], clips: dict[str, AnimationSpec],
        references: list[Rgba], seed: int, step: Step,
    ) -> tuple[list[Rgba], Rgba | None]:
        out: dict[str, Rgba] = {}
        first_large: Rgba | None = None
        groups: list[list[SpriteFrame]] = []
        still = all(c.frames == 1 for c in clips.values())
        room = canvas_capacity(spec.width, spec.height, self.backend.canvas, self.max_per_canvas)
        for f in frames:  # a model sheet shares one canvas between its directions
            same = groups and (still or groups[-1][0].clip == f.clip)
            if same and len(groups[-1]) < room:
                groups[-1].append(f)
            else:
                groups.append([f])
        for g, group in enumerate(groups):
            step(0.35 + 0.45 * g / len(groups), f"IA refinando {group[0].clip}")
            clip = clips[group[0].animation]
            columns, rows, zoom = plan_canvas(
                len(group), spec.width, spec.height, self.backend.canvas)
            cw, ch = spec.width * zoom, spec.height * zoom
            soft: Style = "anime" if spec.style == "pixel_art" else spec.style
            canvas = Image.new("RGB", (cw * columns, ch * rows), BACKDROP)
            pose = Image.new("RGB", canvas.size)
            guides = []
            for i, f in enumerate(group):
                drawn = render_character(
                    spec, clip, f.index, Direction(f.direction or "S"), zoom, soft)
                guides.append(drawn.rendered.rgba)
                at = (i % columns * cw, i // columns * ch)
                canvas.paste(flatten(drawn.rendered.rgba), at)
                PoseConditioner(drawn.joints).draw(pose, at)
            strict = self.request.consistency_profile == "strict"
            call = BackendRequest(
                prompt=self._prompt(spec, f"{clip.name} animation sheet"),
                negative_prompt=spec.negative_prompt, width=canvas.width, height=canvas.height,
                # Strict mode starts every clip from the same noise.
                seed=derive_seed(seed, spec.id) if strict else group[0].seed,
                steps=self._steps(), strength=self.request.refine_strength, init_image=canvas,
                ip_adapter=self._references(spec, references), lora_paths=spec.lora_paths)
            humanoid = spec.appearance.rig == "humanoid"
            if self.backend.pose_controlnet and humanoid:
                call.controlnets = [ControlNetConditioner(self.backend.pose_controlnet, pose, 0.5)]
            if clip.mode == "generative_motion":
                cells = self._motion(call, canvas, guides, columns, cw, ch)
            else:
                sheet = self._run(call)
                cells = [sheet[i // columns * ch: (i // columns + 1) * ch,
                               i % columns * cw: (i % columns + 1) * cw]
                         for i in range(len(group))]
            for f, cell, guide in zip(group, cells, guides, strict=True):
                out[f.name] = self._finish(cell, guide, spec)
                if first_large is None:
                    first_large = cell.copy()
                    first_large[..., 3] = guide[..., 3]
        return [out[f.name] for f in frames], first_large

    def _motion(
        self, call: BackendRequest, canvas: Image.Image, guides: list[Rgba], columns: int,
        cw: int, ch: int,
    ) -> list[Rgba]:
        boxes = [(i % columns * cw, i // columns * ch) for i in range(len(guides))]
        video = [canvas.crop((x, y, x + cw, y + ch)) for x, y in boxes]
        side = max(8, 512 // max(cw, ch) * 8)
        size = (max(cw * side // 8 // 8 * 8, 64), max(ch * side // 8 // 8 * 8, 64))
        single = replace(
            call, init_image=None, controlnets=[], ip_adapter=None, width=size[0], height=size[1])
        made = self.backend.generate_clip(single, video)
        return [np.asarray(
            f.convert("RGBA").resize((cw, ch), Image.Resampling.LANCZOS)).copy() for f in made]

    def repair(
        self, spec: CharacterSpec, clip: AnimationSpec, fresh: SpriteFrame, current: Rgba,
        area: NDArray[np.bool_], neighbours: list[Rgba], seed: int,
    ) -> Rgba:
        """Inpaint one region of a frame, using its neighbours as extra references."""
        _, _, zoom = plan_canvas(1, spec.width, spec.height, self.backend.canvas)
        soft: Style = "anime" if spec.style == "pixel_art" else spec.style
        drawn = render_character(
            spec, clip, fresh.index, Direction(fresh.direction or "S"), zoom, soft)
        guide = np.asarray(flatten(drawn.rendered.rgba)).copy()
        size = (spec.width * zoom, spec.height * zoom)
        kept = np.asarray(flatten(np.repeat(np.repeat(current, zoom, 0), zoom, 1)))
        large = np.repeat(np.repeat(area, zoom, 0), zoom, 1)
        guide[~large] = kept[~large]
        call = BackendRequest(
            prompt=self._prompt(spec, clip.name), negative_prompt=spec.negative_prompt,
            width=size[0], height=size[1], seed=seed, steps=self._steps(),
            strength=self.request.refine_strength, init_image=Image.fromarray(guide),
            mask=MaskConditioner.from_mask(area, *size),
            ip_adapter=self._references(spec, neighbours), lora_paths=spec.lora_paths)
        if self.backend.pose_controlnet and spec.appearance.rig == "humanoid":
            pose = Image.new("RGB", size)
            PoseConditioner(drawn.joints).draw(pose)
            call.controlnets = [ControlNetConditioner(self.backend.pose_controlnet, pose, 0.5)]
        return self._finish(self._run(call), drawn.rendered.rgba, spec)

    # --- standalone images --------------------------------------------------------------
    def refine_image(
        self, guide: Callable[[int], Rgba] | None, width: int, height: int, seed: int,
        background: bool = False,
    ) -> tuple[Rgba, Rgba]:
        """Refine a guide, or create from text when there is none. Returns image and large RGBA."""
        _, _, zoom = plan_canvas(1, width, height, self.backend.canvas)
        style = self.request.style
        words = "seamless game texture, top view" if background else (
            "single centered game item, plain light grey background")
        call = BackendRequest(
            prompt=f"{STYLE_WORDS[style]}, {self.request.prompt}, {words}",
            negative_prompt="blurry, text, watermark, frame, cropped", width=width * zoom,
            height=height * zoom, seed=seed, steps=self._steps(),
            strength=self.request.refine_strength)
        drawn = guide(zoom) if guide else None
        if drawn is not None:
            call.init_image = flatten(drawn)
        large = self._run(call)
        if drawn is not None:
            large[..., 3] = drawn[..., 3]
        elif not background:
            large[..., 3] = key_background(large) * np.uint8(255)
        if style == "pixel_art":
            palette = extract_palette([large], 32)
            return pixelize(large, width, height, palette), large
        return area_resize(large, width, height), large


def area_resize(image: Rgba, width: int, height: int) -> Rgba:
    """Alpha-weighted box shrink for smooth styles."""
    h, w = image.shape[:2]
    fy, fx = h // height, w // width
    cells = image.astype(np.float64).reshape(height, fy, width, fx, 4)
    alpha = cells[..., 3:]
    total = alpha.sum((1, 3))
    rgb = (cells[..., :3] * alpha).sum((1, 3)) / np.maximum(total, 1)
    return np.asarray(np.rint(np.concatenate([rgb, total / (fx * fy)], -1)), dtype=np.uint8)
