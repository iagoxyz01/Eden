"""Assets that do not belong to a character: objects, VFX, UI, tilesets and backgrounds."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from PIL import Image

from spriteforge.domain.base import slugify
from spriteforge.domain.character_spec import Style
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import normalise
from spriteforge.domain.tileset_spec import TilesetSpec
from spriteforge.domain.view_spec import ViewSpec
from spriteforge.fighter import elements
from spriteforge.fighter.talents import element_of
from spriteforge.packing.atlas import SpriteFrame
from spriteforge.pixel.palette import extract_palette
from spriteforge.pixel.pipeline import pixelize
from spriteforge.refine import Refiner
from spriteforge.render.background import background_layers, find_theme
from spriteforge.render.character import scene_extents
from spriteforge.render.effects import effect_frames, find_effect
from spriteforge.render.props import build_prop
from spriteforge.render.raster import Camera, Scene, render, rot_y, vec
from spriteforge.render.ui import find_ui, ui_frames
from spriteforge.storage.images import Rgba
from spriteforge.tiles.builder import build_tileset
from spriteforge.tiles.seamless import make_seamless


@dataclass
class StandaloneResult:
    frames: list[SpriteFrame]
    name: str
    style: Style
    width: int
    height: int
    seed: int
    palette: list[str] = field(default_factory=list)
    locked: bool = False
    binary: bool = True
    columns: int | None = None
    prompt: str = ""
    warnings: list[str] = field(default_factory=list)
    tileset: dict[str, Any] | None = None
    seamless: set[str] = field(default_factory=set)


def render_standalone(
    request: GenerationRequest, seed: int, refiner: Refiner | None
) -> StandaloneResult:
    task = {"object": _object, "vfx": _vfx, "ui": _ui, "background": _background,
            "tileset": _tileset}[request.task]
    result = task(request, seed, refiner)
    if request.style == "pixel_art" and result.binary:
        colors = extract_palette([f.image for f in result.frames], 256)
        exact = {tuple(c) for f in result.frames for c in np.unique(
            f.image[f.image[..., 3] > 0][:, :3], axis=0)}
        if len(exact) <= 256:
            result.palette, result.locked = colors, True
    return result


def _result(request: GenerationRequest, seed: int, frames: list[SpriteFrame], name: str,
            **more: Any) -> StandaloneResult:
    h, w = frames[0].image.shape[:2]
    return StandaloneResult(
        frames=frames, name=slugify(name, request.task), style=request.style, width=w, height=h,
        seed=seed, prompt=request.prompt, **more)


def _object(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    scene, materials, kind = build_prop(request.prompt, seed)
    materials.setdefault("outline", "#1b1526")
    view = ViewSpec.preset(request.view)
    w, h = request.width, request.height
    unit = Camera(w, h, (0, 0), 1.0, view.camera_pitch)
    turned = {}
    for d in dict.fromkeys(request.directions or []):
        turned[d.value] = Scene([replace(p) for p in scene.prims])
        turned[d.value].transform(rot_y(d.yaw), vec(0, 0, 0))
    scenes = turned or {"": scene}
    # Every direction shares one scale and one pivot.
    left, right, down, up = (max(sides) for sides in zip(
        *(scene_extents(s, unit) for s in scenes.values()), strict=True))
    margin = max(1.5, min(w, h) / 24)
    scale = min((w - 2 * margin) / (left + right), (h - 2 * margin) / (down + up))
    # Whole-pixel pivot, centred on the canvas.
    pivot = (float(round(w / 2 + (left - right) * scale / 2)),
             float(round(h / 2 + (up - down) * scale / 2)))
    camera = Camera(w, h, pivot, scale * 0.985, view.camera_pitch)

    def draw(zoom: int, shown: Scene) -> Rgba:
        soft: Style = "anime" if request.style == "pixel_art" and zoom > 1 else request.style
        return render(shown, camera.scaled(zoom), materials, soft, view.light).rgba

    warnings: list[str] = []
    images = {}
    if refiner:
        # An unknown object has no useful guide, so the model draws it from the text alone.
        for key, shown in scenes.items():
            guide = (lambda zoom, shown=shown: draw(zoom, shown)) if kind else None
            images[key], _ = refiner.refine_image(guide, w, h, seed)
        if kind is None:
            pivot = (w / 2, float(h))
    else:
        images = {key: draw(1, shown) for key, shown in scenes.items()}
        if kind is None:
            warnings.append(
                "Não reconheci esse objeto no modo sem GPU; desenhei uma caixa genérica. "
                "Um modelo neural consegue desenhar objetos livres.")
    name = slugify(request.prompt, "object")
    frames = [SpriteFrame(f"{name}_{key}" if key else name, image, pivot, direction=key or None,
                          seed=seed) for key, image in images.items()]
    return _result(request, seed, frames, name, columns=4 if turned else None,
                   binary=request.style == "pixel_art", warnings=warnings)


def _vfx(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    kind, colour, loop, known = find_effect(request.prompt)
    colour = request.colour or colour
    count = request.frames or 8
    binary = request.style == "pixel_art"
    element = element_of(f"poder {request.prompt}")
    if element and not binary and kind in ("projectile", "impact"):
        side = min(request.width, request.height)
        images = [elements.icon(element, side, i) if kind == "projectile"
                  else elements.impact(element, side, (i + 1) / count, i) for i in range(count)]
        images = [_centred(im, request.width, request.height) for im in images]
    else:
        images = effect_frames(kind, colour, request.width, request.height, count, seed, binary)
    pivot = (request.width / 2, request.height / 2)
    frames = [SpriteFrame(
        f"{kind}_{i:02d}", im, pivot, animation=kind, index=i, duration_ms=80, loop=loop, seed=seed)
        for i, im in enumerate(images)]
    warnings = [] if known else ["Efeito não reconhecido; usei um círculo mágico."]
    if refiner:
        warnings.append("Efeitos são sempre procedurais; o modelo neural não foi usado.")
    return _result(request, seed, frames, request.prompt, binary=binary, warnings=warnings)


def _centred(image: Rgba, width: int, height: int) -> Rgba:
    out = np.zeros((height, width, 4), dtype=np.uint8)
    y, x = (height - image.shape[0]) // 2, (width - image.shape[1]) // 2
    out[y:y + image.shape[0], x:x + image.shape[1]] = image
    return out


def _ui(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    kind, colour, known = find_ui(request.prompt)
    frames = [SpriteFrame(f"{kind}_{state}", im, (0.0, 0.0), animation=kind, index=i, seed=seed)
              for i, (state, im) in enumerate(ui_frames(kind, colour, request.width, request.height))]
    warnings = [] if known else ["Elemento não reconhecido; desenhei um botão."]
    return _result(request, seed, frames, request.prompt, warnings=warnings)


def _background(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    theme_name, theme, known = find_theme(request.prompt)
    layers = background_layers(
        theme, request.width, request.height, seed, theme_name == "night")
    full = np.zeros_like(layers[0][1])
    for _, layer in layers:
        on = layer[..., 3] > 0
        full[on] = layer[on]
    frames = [SpriteFrame(f"{theme_name}_{n}", im, (0.0, 0.0), index=i, seed=seed)
              for i, (n, im) in enumerate([*layers, ("full", full)])]
    warnings = [] if known else ["Cenário não reconhecido; usei uma floresta."]
    return _result(request, seed, frames, request.prompt, columns=1, warnings=warnings)


MATERIAL_WORDS = [
    ("grass", ("grama", "grass", "mato", "relva")), ("dirt", ("terra", "dirt", "barro", "lama")),
    ("stone", ("pedra", "stone", "rocha", "calcada")), ("water", ("agua", "water", "rio", "mar ")),
    ("sand", ("areia", "sand", "praia", "deserto")), ("lava", ("lava", "magma")),
    ("snow", ("neve", "snow", "gelo")), ("wood", ("madeira", "wood", "tabua")),
    ("brick", ("tijolo", "brick", "parede", "muro")),
]


def tileset_from_prompt(prompt: str, seed: int, tile_size: int) -> TilesetSpec:
    """Read 'X sobre Y' / 'X over Y'; the first material named is the upper terrain."""
    text = normalise(prompt) + " "
    found = sorted((text.find(w), name) for name, words in MATERIAL_WORDS for w in words if w in text)
    order = list(dict.fromkeys(name for _, name in found))
    top = order[0] if order else "grass"
    base = order[1] if len(order) > 1 else ("dirt" if top != "dirt" else "grass")
    return TilesetSpec(
        name=slugify(prompt, "tileset"), material=top, base=base,  # type: ignore[arg-type]
        tile_size=tile_size, seed=seed)


def _tileset(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    spec = request.tileset or tileset_from_prompt(request.prompt, seed, request.width)
    texture = None
    if refiner:
        # The model only paints the material. Connectivity stays procedural.
        asked = request.model_copy(update={"prompt": request.prompt or spec.material})
        painter = Refiner(refiner.backend, refiner.cache, asked)
        size = spec.tile_size
        _, large = painter.refine_image(None, size, size, spec.seed, background=True)
        wrapped = make_seamless(large)
        wrapped[..., 3] = 255
        if request.style == "pixel_art":
            texture = pixelize(wrapped, size, size, extract_palette([wrapped], 16))[..., :3]
        else:
            texture = np.asarray(Image.fromarray(wrapped).convert("RGB").resize(
                (size, size), Image.Resampling.BOX))
    tiles, meta = build_tileset(spec, texture)
    seamless = {"seamless": {n for n, _ in tiles}, "wang16": {"wang_15"},
                "blob47": {"blob_255"}}[spec.layout]
    pivot = (0.0, 0.0)
    frames = [SpriteFrame(n, im, pivot, index=i, seed=spec.seed) for i, (n, im) in enumerate(tiles)]
    return _result(request, seed, frames, spec.name, columns=spec.columns, tileset=meta,
                   seamless=seamless)
