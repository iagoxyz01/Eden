"""A self-contained web page in which a character is played with the keyboard."""

from __future__ import annotations

import base64
import io
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngImageFile

from spriteforge import world
from spriteforge.animation.poses import BUILTIN, describe
from spriteforge.domain.base import canonical_json
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.metadata import AssetMetadata, FrameMetadata
from spriteforge.fighter import arms, books, clips
from spriteforge.fighter.elements import icon, impact
from spriteforge.fighter.gear import GEAR, gear_of
from spriteforge.fighter.talents import Talents, told
from spriteforge.packing.exporters import adventure
from spriteforge.render.background import background_layers, find_theme
from spriteforge.scenery import scene as scenery
from spriteforge.storage.images import Rgba, png_bytes
from spriteforge.tiles.seamless import material_texture

SHEET_WIDTH = 3072
STAGES = Path(__file__).parents[2] / "api" / "static" / "stages"
Place = tuple[int, int, int, int, int, int]  # x, y, w, h on the image; trimmed left and top
TEMPLATE = Path(__file__).parents[2] / "api" / "static" / "arena.html"
SCENES = {"luta": ("por do sol", "wood"), "tiro": ("deserto", "sand"),
          "briga_de_rua": ("noite", "stone"), "acao": ("caverna", "stone")}


def _data_url(data: bytes, kind: str = "png") -> str:
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii")


def _compact(
    sheet: bytes, frames: list[FrameMetadata], effects: dict[str, bytes]
) -> tuple[str, list[Place], dict[str, Place]]:
    """Repack a smooth sheet without its empty margins and repeated drawings, as WebP.

    Returns the image and the places of every frame and every effect on it.
    """
    full = PngImageFile(io.BytesIO(sheet)).convert("RGBA")  # our own file: a giant's is very large
    cuts: list[tuple[int, Image.Image, int, int]] = []
    owner: dict[bytes, int] = {}
    same = []
    cells = []
    for f in frames:
        x0, y0, x1, y1 = f.cut or (0, 0, f.w, f.h)
        cells.append((full.crop((f.x, f.y, f.x + x1 - x0, f.y + y1 - y0)), x0, y0))
    cells += [(Image.open(io.BytesIO(data)).convert("RGBA"), 0, 0) for data in effects.values()]
    for cell, x0, y0 in cells:
        left, top, right, bottom = cell.getchannel("A").getbbox() or (0, 0, 1, 1)
        cell = cell.crop((left, top, right, bottom))
        left, top = left + x0, top + y0
        key = cell.tobytes() + bytes(str((left, top, cell.size)), "ascii")
        if key not in owner:
            owner[key] = len(cuts)
            cuts.append((len(cuts), cell, left, top))
        same.append(owner[key])
    places: dict[int, Place] = {}
    area = sum((cell.width + 2) * (cell.height + 2) for _, cell, _, _ in cuts)
    wide = max(SHEET_WIDTH, math.ceil(math.sqrt(area) * 1.03))  # WebP ends at 16383 pixels
    x = y = row = 0
    for i, cell, left, top in sorted(cuts, key=lambda c: -c[1].height):
        if x + cell.width > wide:
            x, y, row = 0, y + row + 2, 0
        places[i] = (x, y, cell.width, cell.height, left, top)
        x, row = x + cell.width + 2, max(row, cell.height)
    packed = Image.new("RGBA", (wide, y + row))
    for i, cell, _, _ in cuts:
        packed.paste(cell, places[i][:2])
    out = io.BytesIO()
    packed.save(out, "WEBP", quality=90, method=4)
    return _data_url(out.getvalue(), "webp"), [places[i] for i in same[:len(frames)]], {
        name: places[i] for name, i in zip(effects, same[len(frames):], strict=True)}


TRAVEL = {k: round(v / 1.3, 2) for k, v in {  # in arena sizes
    **clips.TRAVEL, **arms.TRAVEL, **books.TRAVEL}.items()}
# Where painted fighters can meet, made by the generator of scenery: (name in the list, text).
ARENAS = (("Cidade com chuva", "cidade à noite com chuva"), ("Templo", "templo japonês ao entardecer"),
          ("Floresta", "floresta ao amanhecer com névoa"), ("Deserto", "deserto ao entardecer"),
          ("Neve", "neve à noite, nevando"), ("Caverna", "caverna"), ("Castelo", "castelo"))
ARENA_HEIGHT = 540
OWN_MOVES = {**clips.LABELS, **arms.LABELS}


def move_label(name: str, own: dict[str, str]) -> list[str]:
    if name in own:  # what the card calls this move
        return [own[name], "Golpes do personagem"]
    if name in OWN_MOVES:
        return list(OWN_MOVES[name])
    if name in books.LABELS:
        return list(books.LABELS[name])
    if name not in BUILTIN:
        move, item = books.item_of(name)
        if item:
            return [f"{move_label(move, own)[0]} ({GEAR[item].label.lower()})", "Com arma do chão"]
        return [name.replace("_", " "), "Próprias"]
    info = describe(name)
    return [info["label"], info["category"]]


def _title(prompt: str, said: Talents) -> str:
    if not said.element or told(prompt).element:
        return prompt
    return f"{prompt}, poder de {said.element.label.lower()}"


def _land(images: dict[str, str], genre: str) -> dict[str, Any] | None:
    """The map of a game seen from above, with its objects and creatures, for the page."""
    plan = world.plan_world(genre)
    if plan is None:
        return None
    images[f"land_{genre}"] = _data_url(png_bytes(world.draw_ground(plan)))
    water = []
    for i, picture in enumerate(world.moving(plan)):
        water.append(f"water_{genre}_{i}")
        images[water[-1]] = _data_url(png_bytes(picture))
    known: dict[Any, str] = {}
    things = []
    for t in plan.things:
        look = (t.prompt, t.width, t.height, t.facing)
        picture, (px, py) = world.draw_thing(t, plan.view)
        if look not in known:
            known[look] = f"thing_{genre}_{len(known)}"
            images[known[look]] = _data_url(png_bytes(picture))
        things.append({"image": known[look], "x": round(t.x * world.TILE), "y": round(t.y * world.TILE),
                       "px": px, "py": py, "r": round(t.solid * world.TILE)})
    herds = []
    for n, herd in enumerate(plan.herds):
        moves: tuple[str, ...] = ("idle", "walk", "attack", "hurt",
                                  "death") if herd.hostile else ("idle", "walk")
        own = world.own_attack(herd)
        if own:
            moves = (*moves, own[0])
        steps = world.draw_creature(herd.prompt, herd.size, moves)
        size, across = herd.size, 12
        sheet = Image.new("RGBA", (size * across, size * math.ceil(len(steps) / across)))
        frames: list[dict[str, Any]] = []
        for i, s in enumerate(steps):
            x, y = i % across * size, i // across * size
            sheet.paste(Image.fromarray(s.image), (x, y))
            frames.append({
                "a": s.clip, "d": s.facing.value, "i": s.index, "at": (x, y, size, size, 0, 0),
                "w": size, "h": size, "px": s.pivot[0], "py": s.pivot[1], "ms": s.ms, "loop": s.loop,
                "s": "active" if s.active else None, "hurt": s.body, "hit": s.body if s.active else None,
                "fx": [], "p": {}})
        key = f"herd_{genre}_{n}"
        images[key] = _data_url(png_bytes(np.asarray(sheet)))
        herds.append({"title": herd.prompt, "sheet": key, "size": size, "side": False, "smooth": False,
                      "frames": frames, "count": herd.count, "hostile": herd.hostile, "own": own,
                      "area": [round(v * world.TILE) for v in herd.area]})
    return {"title": plan.title, "ground": f"land_{genre}", "water": water, "tile": world.TILE,
            "w": plan.cols * world.TILE, "h": plan.rows * world.TILE, "things": things, "herds": herds,
            "blocked": ["".join("1" if c else "0" for c in row) for row in plan.blocked()],
            "start": [round(v * world.TILE) for v in plan.start]}


def playtest_page(items: list[tuple[AssetMetadata, CharacterSpec, bytes, dict[str, bytes]]]) -> str:
    """One page for one or more ``(metadata, spec, sheet PNG, effect PNGs)``, with every image inside."""
    images: dict[str, str] = {}
    characters: list[dict[str, Any]] = []
    lands: dict[str, Any] = {}
    for n, (meta, spec, sheet, effects) in enumerate(items):
        if meta.task != "character_animation":
            raise ValueError("only a character animation can be played")
        side = spec.view.kind == "side"
        theme, floor = SCENES.get(spec.genre or "", ("floresta", "grass"))
        if spec.style == "pixel_art":
            images[f"sheet{n}"] = _data_url(sheet)
            places = [(f.x, f.y, f.w, f.h, 0, 0) for f in meta.frames]
            extra: dict[str, Place] = {}
        else:
            images[f"sheet{n}"], places, extra = _compact(sheet, meta.frames, effects)
        if f"floor_{floor}" not in images:
            tile = material_texture(floor, 32, 1)
            opaque = np.full((*tile.shape[:2], 1), 255, dtype=np.uint8)
            images[f"floor_{floor}"] = _data_url(png_bytes(np.concatenate([tile, opaque], -1)))
        # Painted canvases have room for the longest kick, so the scale comes from the body.
        size = round(spec.height * spec.body_scale * 1.3) if spec.style == "anime" else spec.height
        land = None
        if not side and spec.style == "pixel_art" and spec.genre in world.PLANS:
            land = spec.genre
            lands[land] = lands.get(land) or _land(images, land)
        layers = []
        if side:
            layers = _scene(images, theme, size)
        stage = STAGES / f"{spec.genre}.webp"
        painted = side and spec.style == "anime" and stage.exists()
        if painted:
            images["stage"] = _data_url(stage.read_bytes(), "webp")
            layers = ["stage"]
        said = told(str(meta.request.get("prompt", "")), str(meta.request.get("talents", "")))
        shot, burst = [], []
        if said.element and meta.style != "pixel_art":
            for beat in range(4):
                key = f"shot_{said.element.name}_{beat}"
                images[key] = images.get(key) or _data_url(png_bytes(icon(said.element, 192, beat)))
                shot.append(key)
            for age in range(6):
                key = f"burst_{said.element.name}_{age}"
                images[key] = images.get(key) or _data_url(
                    png_bytes(impact(said.element, 192, (age + 1) / 6, age)))
                burst.append(key)
        gear = meta.request.get("gear") or gear_of(meta.prompt or "")
        characters.append({
            "title": _title(meta.prompt or spec.id, said), "sheet": f"sheet{n}",
            "floor": f"floor_{floor}",
            "layers": layers, "painted": painted, "side": side, "size": size, "land": land,
            "role": meta.request.get("role") or "hero",
            "villager": spec.painted in ("aldeao", "aldea", "mercador", "crianca", "menina", "rei")
            or (not gear and spec.painted in ("princesa", "elfa", "anao", "sacerdotisa")),
            "arrow": "arco" in gear, "who": spec.painted,
            "ranged": ranged(gear),
            "smooth": spec.style != "pixel_art",
            "labels": {f.animation: move_label(f.animation, said.names) for f in meta.frames},
            "shot": shot, "burst": burst,
            "frames": [{
                "a": f.animation, "d": f.direction, "i": f.index, "at": at, "w": f.w,
                "h": f.h, "px": f.pivot[0], "py": f.pivot[1], "ms": f.duration_ms, "loop": f.loop,
                "s": f.phase, "hurt": f.hurtbox or f.bbox, "hit": f.hitbox,
                "fx": [[*extra[e.image], e.x, e.y, e.behind] for e in f.effects if e.image in extra],
                "p": {k: [round(a.x), round(a.y)] for k, a in f.anchors.items()
                      if k in ("hand_r", "hand_l", "weapon_tip", "muzzle", "aim")},
            } for f, at in zip(meta.frames, places, strict=True)]})
    kinds = {adventure.kind_of(spec.genre) for _, spec, _, _ in items}
    if len(kinds) == 1 and all(c["smooth"] for c in characters):
        kind = kinds.pop()
        if kind:
            pictures, notes = adventure.place(kind)
            data = canonical_json({"kind": kind, "place": notes, "characters": characters,
                                   "images": {**images, **pictures}}).replace("<", "\\u003c")
            return adventure.TEMPLATE.read_text("utf-8").replace("/*DATA*/", data, 1)
    arenas = _arenas(images) if any(c["painted"] for c in characters) else []
    data = canonical_json({"characters": characters, "images": images, "arenas": arenas, "lands": lands,
                           "own": sorted(OWN_MOVES),
                           "push": TRAVEL, "hop": {**clips.LEAP, **books.LEAP}}).replace("<", "\\u003c")
    return TEMPLATE.read_text("utf-8").replace("/*DATA*/", data, 1)


def ranged(gear: list[str]) -> str | None:
    """What leaves the hand of somebody who carries this: an arrow, a bullet or a spell."""
    if any(g in GEAR and (g == "arco" or GEAR[g].bolt) for g in gear):
        return "arrow"
    if any(GEAR[g].muzzle is not None for g in gear if g in GEAR):
        return "bullet"
    return "spell" if {"cajado", "cajado_caveira"} & set(gear) else None


@lru_cache(maxsize=1)
def _places() -> tuple[tuple[str, float, tuple[tuple[str, float, tuple[float, float], bool], ...]], ...]:
    """The arenas, as ``(name, floor, layers)`` with the floor as a share of the height."""
    out = []
    for label, text in ARENAS:
        place = scenery.find_place(text)
        if place is None:  # its paintings are not in this copy
            continue
        scene = scenery.compose(text, place, 16, ARENA_HEIGHT, 3)
        layers = []
        for layer in scene.layers:
            data = io.BytesIO()
            Image.fromarray(layer.image).save(data, "WEBP", quality=82, method=4)
            layers.append((_data_url(data.getvalue(), "webp"), layer.parallax, layer.scroll,
                           layer.wraps_down))
        out.append((label, scene.ground / ARENA_HEIGHT, tuple(layers)))
    return tuple(out)


def _arenas(images: dict[str, str]) -> list[dict[str, Any]]:
    arenas = []
    for n, (label, ground, layers) in enumerate(_places()):
        notes = []
        for i, (data, parallax, scroll, tiled) in enumerate(layers):
            images[f"arena{n}_{i}"] = data
            notes.append({"image": f"arena{n}_{i}", "parallax": parallax,
                          "scroll": [s / ARENA_HEIGHT for s in scroll], "tiled": tiled})
        arenas.append({"title": label, "ground": round(ground, 4), "layers": notes})
    return arenas


def _scene(images: dict[str, str], theme: str, size: int) -> list[str]:
    height = min(round(size * 1.55), 198)
    names = []
    name, values, _ = find_theme(theme)
    layer: Rgba
    for label, layer in background_layers(values, height * 2, height, 3, name == "night"):
        key = f"scene_{name}_{height}_{label}"
        images[key] = _data_url(png_bytes(layer))
        names.append(key)
    return names
