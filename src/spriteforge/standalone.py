"""Assets that do not belong to a character: objects, VFX, UI, tilesets and backgrounds."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from PIL import Image

from spriteforge.domain.base import slugify
from spriteforge.domain.character_spec import Style
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import normalise
from spriteforge.domain.tileset_spec import TilesetSpec
from spriteforge.domain.view_spec import Direction, ViewSpec
from spriteforge.packing.atlas import SpriteFrame
from spriteforge.pixel.palette import extract_palette
from spriteforge.pixel.pipeline import pixelize
from spriteforge.refine import Refiner
from spriteforge.render.background import background_layers, find_theme
from spriteforge.render.character import scene_extents
from spriteforge.render.effects import effect_frames, find_effect
from spriteforge.render.motion import FRAME_MS, FRAMES, is_animated, loop
from spriteforge.render.props import DISPLAY_TURN, TURNING, build_prop, find_prop
from spriteforge.render.raster import Camera, Scene, render, rot_y, vec
from spriteforge.render.ui import find_ui, ui_frames
from spriteforge.scenery import effects, interface, objects, scene, terrain
from spriteforge.storage.images import Rgba
from spriteforge.tiles import sideview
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
    scene: dict[str, Any] | None = None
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


def _is_painted(request: GenerationRequest, refiner: Refiner | None) -> bool:
    """Whether the painted pieces are used. Pixel art and flat keep their own drawing."""
    return refiner is None and request.style in ("anime", "painted")


def _painted_object(request: GenerationRequest, seed: int) -> StandaloneResult | None:
    """An object, vehicle, weapon, icon or platform out of the painted pieces, if there is one."""
    w, h = request.width, request.height
    name = slugify(request.prompt, "object")
    if terrain.is_platform(request.prompt):
        parts = terrain.platform(request.prompt, w, h, seed)
        if parts:
            frames = [SpriteFrame(f"{name}_{n}", im, (0.0, 0.0), n, seed=seed)
                      for n, im in parts]
            return _result(request, seed, frames, name, columns=4, binary=False)
    thing = objects.find(request.prompt)
    turned = [d.value for d in request.directions or []]
    if not thing or set(turned) - {"E", "W"}:
        return None  # the painting shows one side only
    colour = objects.colour_of(request.prompt)
    if objects.is_icon(request.prompt):
        image = objects.icon(objects.draw(thing, colour, w, h), None)
        return _result(request, seed, [SpriteFrame(name, image, (w / 2, h / 2), seed=seed)], name,
                       binary=False)
    image = objects.draw(thing, colour, w, h)
    pivot = (float(w // 2), float(objects.foot(image)))
    views = {"E": image, "W": image[:, ::-1].copy()} if turned else {"": image}
    frames = [SpriteFrame(f"{name}_{d}" if d else name, im, pivot, direction=d or None, seed=seed)
              for d, im in views.items() if not d or d in turned]
    return _result(request, seed, frames, name, columns=4 if turned else None, binary=False)


def _object(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    painted = _painted_object(request, seed) if _is_painted(request, refiner) else None
    if painted:
        return painted
    scene, materials, kind = build_prop(request.prompt, seed)
    materials.setdefault("outline", "#1b1526")
    view = ViewSpec.preset(request.view)
    w, h = request.width, request.height
    unit = Camera(w, h, (0, 0), 1.0, view.camera_pitch)
    turned = {}
    facing = request.directions or (
        [Direction.E] if request.view == "side" and kind in TURNING else [])
    for d in dict.fromkeys(facing):
        turned[d.value] = Scene([replace(p) for p in scene.prims])
        # From the side a vehicle turns a little towards the viewer, like the characters do.
        turn = d.yaw + ({"E": -16, "W": 16}.get(d.value, 0) if request.view == "side" else 0)
        turn -= DISPLAY_TURN.get(kind or "", 0)
        turned[d.value].transform(rot_y(turn), vec(0, 0, 0))
    moving = refiner is None and not turned and (
        (request.frames or 1) > 1 or is_animated(request.prompt))
    if moving:
        turned = {f"{i:02d}": s for i, s in enumerate(loop(scene, kind, request.frames or FRAMES))}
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
    if moving:
        frames = [SpriteFrame(f"{name}_{key}", image, pivot, animation=kind or "object", index=i,
                              duration_ms=FRAME_MS, loop=True, seed=seed)
                  for i, (key, image) in enumerate(images.items())]
    else:
        frames = [SpriteFrame(f"{name}_{key}" if key else name, image, pivot, direction=key or None,
                              seed=seed) for key, image in images.items()]
    return _result(request, seed, frames, name, columns=4 if turned and not moving else None,
                   binary=request.style == "pixel_art", warnings=warnings)


def _vfx(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    warnings = []
    if refiner:
        warnings.append("Efeitos são sempre procedurais; o modelo neural não foi usado.")
    pivot = (request.width / 2, request.height / 2)
    binary = request.style == "pixel_art"
    if request.style in ("anime", "painted"):
        effect, tones = effects.find(request.prompt)
        if not effect:
            effect = next(e for e in effects.EFFECTS if e.name == "magic")
            tones = tones or effect.tones
            warnings.insert(0, "Efeito não reconhecido; usei um círculo mágico.")
        tones = effects.tones_of(request.colour) if request.colour else tones
        kind, loop, pause = effect.name, effect.loop, effect.duration
        images = effects.frames(effect, tones, request.width, request.height,
                                request.frames or effect.frames, seed)
    else:
        kind, colour, loop, known = find_effect(request.prompt)
        pause = 80
        images = effect_frames(kind, request.colour or colour, request.width, request.height,
                               request.frames or 8, seed, binary)
        if not known:
            warnings.insert(0, "Efeito não reconhecido; usei um círculo mágico.")
    frames = [SpriteFrame(
        f"{kind}_{i:02d}", im, pivot, animation=kind, index=i, duration_ms=pause, loop=loop, seed=seed)
        for i, im in enumerate(images)]
    return _result(request, seed, frames, request.prompt, binary=binary, warnings=warnings)


def _inside(request: GenerationRequest, seed: int) -> Rgba | None:
    """The object that an icon shows, smaller than its frame."""
    if find_prop(normalise(request.prompt)) is None:
        return None
    room = max(1, min(request.width, request.height) // 24) * 4
    size = [max(8, side - 2 * room) for side in (request.width, request.height)]
    made = _object(request.model_copy(update={
        "task": "object", "width": size[0], "height": size[1],
        "directions": None, "frames": 1}), seed, None)
    return made.frames[0].image


def _ui(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    if _is_painted(request, refiner):
        icon = objects.is_icon(request.prompt) and _painted_object(request, seed)
        if icon:
            return icon
        drawn = interface.frames(request.prompt, request.width, request.height)
        if drawn:
            shape = interface.find(request.prompt) or "ui"
            return _result(request, seed, [
                SpriteFrame(f"{shape}_{state}", im, (0.0, 0.0), animation=shape, index=i, seed=seed)
                for i, (state, im) in enumerate(drawn)], request.prompt, binary=False)
    kind, colour, known = find_ui(request.prompt)
    w, h = request.width, request.height
    inside = _inside(request, seed) if kind == "slot" else None
    if inside is not None:
        colour = find_ui("slot")[1]  # the colour in the text belongs to the object
    drawn = ui_frames(kind, colour, w, h)
    if inside is not None:
        ih, iw = inside.shape[:2]
        on, top, left = inside[..., 3] > 0, (h - ih) // 2, (w - iw) // 2
        for _, image in drawn:
            image[top:top + ih, left:left + iw][on] = inside[on]
    frames = [SpriteFrame(f"{kind}_{state}", im, (0.0, 0.0), animation=kind, index=i, seed=seed)
              for i, (state, im) in enumerate(drawn)]
    warnings = [] if known else ["Elemento não reconhecido; desenhei um botão."]
    return _result(request, seed, frames, request.prompt, warnings=warnings)


def _background(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    place = scene.find_place(request.prompt) if _is_painted(request, refiner) else None
    if place:
        made = scene.compose(request.prompt, place, request.width, request.height, seed)
        shown = [*((x.name, x.image) for x in made.layers), ("cena", made.full)]
        return _result(request, seed, [
            SpriteFrame(n, im, (0.0, 0.0), n, seed=seed) for n, im in shown],
            request.prompt, columns=1, binary=False, scene=made.facts())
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
    ("cracked", ("terra rachada", "terra seca", "chao rachado", "chao seco", "sertao", "cracked")),
    ("ash", ("cinzas", "terra queimada", "carvao", "vulcanic", "ashes", "volcanic", "burnt")),
    ("gravel", ("cascalho", "brita", "pedrinhas", "gravel", "pebbles")),
    ("crystal", ("cristal", "cristais", "ametista", "crystal")),
    ("candy", ("doces", "de doce", "glace", "chiclete", "candy", "icing")),
    ("tatami", ("tatame", "tatami", "dojo")),
    ("hexes", ("hexagon", "futurist", "ficcao cientifica", "sci-fi", "sci fi", "cyberpunk", "neon")),
    ("circuit", ("circuito eletr", "placa de circuito", "chip", "circuit")),
    ("bones", ("ossos", "caveiras", "ossada", "bones", "skulls")),
    ("flowers", ("flores", "florid", "flowers")),
    ("gold", ("moedas", "tesouro", "ouro", "gold", "treasure")),
    ("coral", ("coral", "corais", "recife", "fundo do mar", "reef")),
    ("blood", ("sangue", "blood")), ("acid", ("acido", "toxic", "radioativ", "gosma", "acid", "slime")),
    ("swamp", ("pantano", "brejo", "agua suja", "swamp", "marsh")), ("mud", ("lama", "lodo", "mud ")),
    ("moss", ("musgo", "ruinas", "moss", "ruins")),
    ("gloom", ("grama roxa", "grama escura", "assombrad", "sombri", "haunted", "gloom")),
    ("marble", ("marmore", "xadrez", "marble", "checker")),
    ("tiles", ("azulejo", "ceramica", "ladrilho", "tiled")), ("carpet", ("tapete", "carpete", "carpet")),
    ("metal", ("metal", "chapa", "nave espacial", "steel")), ("cloud", ("nuvem", "nuvens", "cloud")),
    ("soil", ("plantacao", "terra arada", "canteiro", "tilled", "farmland", "lavoura")),
    ("path", ("calcada", "caminho", "trilha", "pavement", "walkway")),
    ("floor", ("piso", "masmorra", "dungeon", "laje", "floor")),
    ("asphalt", ("asfalto", "estrada", "rua ", "pista", "asphalt", "road")),
    ("lawn", ("gramado", "campo de futebol", "lawn", "pitch")),
    ("leaves", ("folhas", "outono", "leaves", "autumn")), ("ice", ("gelo", "ice ")),
    ("grass", ("grama", "grass", "mato", "relva")), ("dirt", ("terra", "dirt", "barro")),
    ("stone", ("pedra", "stone", "rocha")), ("water", ("agua", "water", "rio", "mar ")),
    ("sand", ("areia", "sand", "praia", "deserto")), ("lava", ("lava", "magma")),
    ("snow", ("neve", "snow")), ("wood", ("madeira", "wood", "tabua")),
    ("brick", ("tijolo", "brick", "parede", "muro")),
]


def tileset_from_prompt(prompt: str, seed: int, tile_size: int) -> TilesetSpec:
    """Read 'X sobre Y' / 'X over Y'; the first material named is the upper terrain."""
    text = normalise(prompt) + " "
    found = sorted((text.find(w), name) for name, words in MATERIAL_WORDS for w in words if w in text)
    order = list(dict.fromkeys(name for _, name in found))
    if "soil" in order and "terra arada" in text:
        order.remove("dirt")  # the same words name both
    if "lawn" in order and "grass" in order and "grama " not in text:
        order.remove("grass")
    # Two names of one ground: "piso de mármore", "pedra com musgo", "grama roxa", "água suja".
    for words, general in ((r"(?:piso|floor) (?:de|of) (?!masmorra|laje)", "floor"),
                           (r"pedras? com musgo", "stone"),
                           (r"grama (?:roxa|escura|assombrada|sombria)", "grass"),
                           (r"agua suja", "water"),
                           (r"terra (?:rachada|seca|queimada)", "dirt"), (r"fundo do mar", "water"),
                           (r"(?:grama|relva|gramado) (?:com|cheia)[^,]*flor|grama florida",
                            "grass"),
                           (r"placa de circuito", "metal"), (r"areia vulcanica", "sand"),
                           (r"(?:pedra|rocha) vulcanica", "stone")):
        if len(order) > 1 and general in order and re.search(words, text):
            order.remove(general)
    top = order[0] if order else "grass"
    base = order[1] if len(order) > 1 else ("dirt" if top != "dirt" else "grass")
    return TilesetSpec(
        name=slugify(prompt, "tileset"), material=top, base=base,  # type: ignore[arg-type]
        tile_size=tile_size, seed=seed, variants=True)


def _tileset(request: GenerationRequest, seed: int, refiner: Refiner | None) -> StandaloneResult:
    spec = request.tileset or tileset_from_prompt(request.prompt, seed, request.width)
    if request.view == "side" and not request.tileset and spec.material not in ("grass", "snow"):
        text = normalise(request.prompt) + " "
        if sum(any(w in text for w in words) for _, words in MATERIAL_WORDS) < 2:
            spec = spec.model_copy(update={"base": spec.material})  # stone all through, not on earth
    flat = request.style in ("pixel_art", "flat") and refiner is None
    if flat and request.view == "side" and spec.layout == "blob47":
        pieces, facts = sideview.side_tiles(spec)
        frames = [SpriteFrame(n, im, (0.0, 0.0), index=i, seed=spec.seed)
                  for i, (n, im) in enumerate(pieces)]
        return _result(request, seed, frames, spec.name, columns=spec.columns, tileset=facts,
                       seamless={"blob_255"})
    texture = under = None
    if _is_painted(request, refiner) and request.view == "side" and spec.layout == "blob47":
        cut = terrain.side_tiles(spec)
        if cut:
            pieces, facts = cut
            frames = [SpriteFrame(n, im, (0.0, 0.0), index=i, seed=spec.seed)
                      for i, (n, im) in enumerate(pieces)]
            return _result(
                request, seed, frames, spec.name, columns=spec.columns, tileset=facts,
                seamless={"blob_255"}, binary=False)
    if _is_painted(request, refiner):
        texture = terrain.texture(spec.material, spec.tile_size)
        under = terrain.texture(spec.base, spec.tile_size) if spec.base else None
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
    tiles, meta = build_tileset(spec, texture, under)
    seamless = {"seamless": {n for n, _ in tiles}, "wang16": {"wang_15"},
                "blob47": {"blob_255"}}[spec.layout]
    pivot = (0.0, 0.0)
    frames = [SpriteFrame(n, im, pivot, index=i, seed=spec.seed) for i, (n, im) in enumerate(tiles)]
    return _result(request, seed, frames, spec.name, columns=spec.columns, tileset=meta,
                   seamless=seamless)
