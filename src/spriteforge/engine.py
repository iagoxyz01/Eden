"""The generation pipeline: spec -> guide -> optional neural refinement -> pixels -> checks."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import shutil
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from spriteforge import race
from spriteforge.animation.poses import BUILTIN, get_animation
from spriteforge.backends.base import BackendUnavailable, GenerationBackend
from spriteforge.backends.registry import create_backend
from spriteforge.battle import GENRE as TURNS
from spriteforge.battle import battle_pack, battle_page
from spriteforge.config import Settings
from spriteforge.domain.animation_spec import AnimationSpec
from spriteforge.domain.base import sha256_bytes, sha256_json, slugify
from spriteforge.domain.character_spec import CharacterSpec, Equipment, Style
from spriteforge.domain.genres import BOSS_CLIPS, BOSS_CLIPS_ABOVE, FOE_CLIPS, get_genre
from spriteforge.domain.metadata import (
    AssetMetadata,
    Box,
    GenerationRequest,
    GenerationResult,
    ValidationReport,
)
from spriteforge.domain.palette_spec import PaletteSpec
from spriteforge.domain.prompt import design_from_prompt, read_colors
from spriteforge.domain.seeds import derive_seed
from spriteforge.domain.view_spec import Direction, ViewKind, ViewSpec
from spriteforge.fighter import (
    armour,
    backpack,
    bandage,
    boxing,
    camouflage,
    cloak,
    follow,
    footwear,
    gaze,
    headgear,
    heads,
    hide,
    jewels,
    kimono,
    kit,
    marks,
    mawashi,
    outfit,
    rags,
    ribbon,
    shorts,
    skirt,
    torso,
)
from spriteforge.fighter.arms import STYLES
from spriteforge.fighter.assemble import LARGEST, Assembler, Drawing
from spriteforge.fighter.books import BOOKS, PAINTED
from spriteforge.fighter.clips import CLAWED, EXTRA_CLIPS, moves_of
from spriteforge.fighter.clothes import PIECES, not_drawn, pieces_of, wear
from spriteforge.fighter.gear import GEAR, born_with, colours_of, dress, gear_of, poses_for, timed
from spriteforge.fighter.gear import element_of as gear_element
from spriteforge.fighter.hybrid import combine, parts_of, trace_parts
from spriteforge.fighter.painter import FighterPainter
from spriteforge.fighter.physique import (
    DEFAULT,
    PHYSIQUES,
    is_woman,
    physique_of,
    stand_in,
    stature_of,
)
from spriteforge.fighter.puppet import Pieces
from spriteforge.fighter.roles import Cast, Picked, special_moves
from spriteforge.fighter.talents import told
from spriteforge.level import LEVELS, level_pack, level_page
from spriteforge.licenses import check_license
from spriteforge.overworld import cast as overworld
from spriteforge.packing.atlas import Overlay, SpriteFrame, pack
from spriteforge.packing.exporters import godot, unity
from spriteforge.packing.exporters.generic import atlas_json, write_previews
from spriteforge.packing.exporters.playtest import playtest_page
from spriteforge.parallel import spread
from spriteforge.pixel.cleanup import dilate
from spriteforge.pixel.color import parse_hex
from spriteforge.pixel.palette import extract_palette, violation_rate
from spriteforge.pixel.quantize import quantize
from spriteforge.refine import Refiner
from spriteforge.render.character import (
    fit_character,
    genre_clips,
    palette_for,
    render_character,
    strike_boxes,
)
from spriteforge.render.props import turns
from spriteforge.reproducibility import apply_profile, environment
from spriteforge.standalone import StandaloneResult, render_standalone
from spriteforge.storage.artifacts import NotFound, Workspace, write_json
from spriteforge.storage.images import Rgba, read_image, write_png
from spriteforge.storage.paths import safe_join
from spriteforge.validation.defects import LABELS, METRICS, sweep_crumbs
from spriteforge.validation.metrics import clipped_pixels
from spriteforge.validation.report import validate_frames, validate_tiles

log = logging.getLogger("spriteforge")
Progress = Callable[[float, str], None]
Region = Literal["frame", "bbox", "mask", "layer"]
FIGHTER_BODY = 256  # height in pixels of a standing painted fighter
UNKNOWN = "O texto não cita um tipo de personagem conhecido; usei um humanoide comum."


class Cancelled(Exception):
    pass


def _playable(spec: CharacterSpec | None) -> str:
    """The kind of game that a character plays when none is asked for."""
    own = spec.genre if spec else None
    return own if own in LEVELS or own == TURNS else "plataforma"


def _silent(fraction: float, message: str) -> None:
    pass


@dataclass
class Draft:
    """Everything a task produced before packing."""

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
    experimental: bool = False
    spec: CharacterSpec | None = None
    references: list[Rgba] = field(default_factory=list)
    reference_hd: Rgba | None = None


@dataclass
class Painted:
    """What was painted of a fighter, to make more of its moves without painting that again."""

    poses: dict[str, Drawing] = field(default_factory=dict)
    pieces: dict[str, Pieces] = field(default_factory=dict)


@dataclass
class Take:
    """Some moves of a painted fighter, before anything is packed or saved."""

    spec: CharacterSpec
    frames: list[SpriteFrame]
    moves: list[str]  # the names of all the moves that this fighter has, not only of these
    warnings: list[str]
    backend: GenerationBackend
    torch_based: bool
    painted: Painted
    tall: int  # height of the body in pixels


class SpriteForge:
    """Entry point shared by the CLI, the API and Python scripts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.workspace = Workspace(self.settings.home)

    # --- characters -------------------------------------------------------------------
    def create_character(
        self, prompt: str, *, character_id: str | None = None, seed: int | None = None,
        width: int = 64, height: int = 64, style: Style = "pixel_art", view: ViewKind = "topdown",
        directions: list[Direction] | None = None, backend: str = "auto",
        allow_mirroring: bool = False, overwrite: bool = False, genre: str | None = None,
        fit: bool = True, painted: str | None = None, painted_head: str | None = None,
        body_pixels: int | None = None,
    ) -> tuple[CharacterSpec, list[str]]:
        """Turn a description into a saved spec. Returns it with any warnings.

        ``genre`` sizes the body so that every move of that kind of game fits the canvas. ``fit``
        off skips that, for a painted fighter, whose canvas is made to measure afterwards. ``painted``
        names the painted figure of a game seen from above; without it the text decides.
        ``painted_head`` names the figure that lends its head, or ``own``.
        ``body_pixels`` keeps a painted figure at that height: a long weapon then makes the canvas
        larger, up to twice, and not the body smaller, so that a whole cast has one scale.
        """
        game = get_genre(genre) if genre else None
        ident = character_id or slugify(prompt, "character")
        if self.workspace.character_exists(ident) and not overwrite:
            raise FileExistsError(f"character {ident!r} already exists")
        root = derive_seed(0, ident, prompt) if seed is None else seed
        design = design_from_prompt(
            prompt, root, tall=bool(game and game.tall), weapon_hint=game.weapon if game else None,
            creatures=fit and genre != "luta")  # a painted animal stands on two legs
        view_spec = ViewSpec.preset(view)
        if game and view == "side":
            view_spec.quarter = 24  # show some of the face and chest, as side-view games do
        if directions:
            view_spec.directions = directions
        if view == "topdown":  # part of the face from the sides; less where diagonals show it already
            view_spec.quarter = 12 if len(view_spec.directions) > 4 else 24
        if allow_mirroring:
            view_spec.allow_mirroring = True
            view_spec.light = (0.0, view_spec.light[1], view_spec.light[2])
        chosen = create_backend(backend, self.settings)
        figure = None
        if chosen.name == "kit" and view == "topdown":
            figure = overworld.choose(prompt, painted)
            design.body, style = overworld.body(figure), "anime"
            design.appearance.rig = "humanoid"  # the skeleton that the figures were painted over
            design.equipment = overworld.equip(prompt, design.equipment)
            design.appearance.materials.update(overworld.tones(prompt))
            view_spec.directions = overworld.directions(view_spec.directions)
            width, height = (s if s >= overworld.SMALLEST else overworld.SIZE for s in (width, height))
        version = self.workspace.load_character(ident).version + 1 if (
            self.workspace.character_exists(ident)) else 1
        spec = CharacterSpec(
            id=ident, version=version, prompt=prompt, seed=root, genre=genre,
            backend=chosen.name,
            model_id=chosen.model_id, model_revision=chosen.revision, style=style, width=width,
            height=height, appearance=design.appearance, equipment=design.equipment,
            body=design.body, view=view_spec, painted=figure.name if figure else None,
            painted_head=overworld.head(prompt, figure, painted_head) if figure else None,
            alpha_policy="binary" if style == "pixel_art" else "continuous")
        if fit:
            fit_character(spec)
        if figure and body_pixels and spec.body_scale * height < body_pixels:
            side = min(2 * height, 8 * math.ceil(body_pixels / spec.body_scale / 8))
            spec.body_scale = math.floor(min(spec.body_scale, body_pixels / side) * 1000) / 1000
            spec.width, spec.height = side, side
        spec.palette = PaletteSpec(
            palette_id=f"{ident}_locked", locked=style == "pixel_art",
            max_colors=spec.palette.max_colors)
        spec.palette.colors = palette_for(spec)
        idle = render_character(spec, BUILTIN["idle"], 0, view_spec.directions[0])
        spec.anchors = idle.anchors
        self.workspace.save_character(spec)
        warnings = []
        if design.unmatched:
            warnings.append(UNKNOWN)
        return spec, warnings

    def edit_equipment(self, character_id: str, **changes: Any) -> CharacterSpec:
        """Swap items as a new spec version. Body, seed and existing colours are kept."""
        spec = self.workspace.load_character(character_id)
        spec.equipment = Equipment(**{**spec.equipment.model_dump(), **changes})
        extra = [c for c in palette_for(spec) if c not in spec.palette.colors]
        room = max(0, 256 - len(spec.palette.colors))
        spec.palette.colors = spec.palette.colors + extra[:room]
        spec.palette.max_colors = max(spec.palette.max_colors, len(spec.palette.colors), 2)
        spec.version += 1
        self.workspace.save_character(spec)
        return spec

    def approve_references(self, asset_id: str, relock_palette: bool = False) -> CharacterSpec:
        """Make the frames of a model sheet the character's approved references."""
        meta = self.workspace.load_metadata(asset_id)
        if meta.task != "model_sheet" or not meta.character_id:
            raise ValueError("only a model_sheet asset can be approved")
        spec = self.workspace.load_character(meta.character_id)
        folder = self.workspace.asset_dir(asset_id)
        drawn = CharacterSpec.model_validate_json((folder / "character.json").read_text("utf-8"))
        ignored = {"version", "reference_hashes"}
        if drawn.model_dump(exclude=ignored) != spec.model_dump(exclude=ignored):
            raise ValueError(
                "a ficha de renderização mudou; gere uma model sheet atual antes de aprovar")
        images = [read_image(folder / "frames" / f"{f.name}.png") for f in meta.frames]
        hashes = [self.workspace.add_reference(spec.id, im) for im in images]
        large = folder / "reference_hd.png"
        if large.is_file():
            hashes.insert(0, self.workspace.add_reference(spec.id, read_image(large)))
        spec.reference_hashes = list(dict.fromkeys(hashes))
        if relock_palette:
            spec.palette.colors = extract_palette(images, spec.palette.max_colors)
        spec.version += 1
        self.workspace.save_character(spec)
        return spec

    def genre_requests(
        self, genre: str, character_id: str | None = None, seed: int = 0, backend: str = "auto",
        style: Style = "pixel_art",
    ) -> list[GenerationRequest]:
        """Everything a genre asks for: the character's clips first, then the extra sprites."""
        game = get_genre(genre)
        made = []
        if game.has_character and character_id:
            spec = self.workspace.load_character(character_id)
            made.append(GenerationRequest(
                task="character_animation", character_id=character_id,
                animations=genre_clips(spec, genre),
                fluid=game.fluid and spec.style == "pixel_art" and not spec.painted,
                backend=backend, seed=None))
        for task, prompt, width, height in game.extras:
            made.append(GenerationRequest(
                task=task, prompt=prompt, width=width, height=height,  # type: ignore[arg-type]
                view=game.view, seed=seed, style=style, backend=backend,
                directions=list(game.turning) if task == "object" and game.turning
                and turns(prompt) else None))
        return made

    def create_game(
        self, genre: str, prompt: str = "", *, character_id: str | None = None,
        seed: int | None = None, size: int | None = None, style: Style = "pixel_art",
        backend: str = "auto", directions: list[Direction] | None = None, extras: bool = True,
        overwrite: bool = False, progress: Progress = _silent, foes: bool = False,
    ) -> list[GenerationResult]:
        """One character with all the moves of a genre, plus its effects, items and scenery.

        With `foes` the enemies and animals of the genre come along, each saved as its own character.
        They get the basic clips only: a zombie neither farms nor plays ball."""
        game = get_genre(genre)
        painted = game.name in (*PAINTED, *overworld.games())
        if painted and "fighter" in create_backend(backend, self.settings).capabilities:
            return self._painted_game(
                game.name, prompt or game.example, seed or 0, backend, extras, progress)
        ident = None
        if game.has_character:
            side = size or game.size
            spec, _ = self.create_character(
                prompt or game.example, character_id=character_id, seed=seed, width=side,
                height=side, style=style, view=game.view, backend=backend, genre=genre,
                directions=directions or list(game.directions), overwrite=overwrite)
            ident = spec.id
        wanted = self.genre_requests(genre, ident, seed or 0, backend, style)
        if not extras and ident:
            wanted = wanted[:1]
        enemies: list[tuple[str, tuple[str, ...], int]] = [(foe, FOE_CLIPS, 1) for foe in game.foes]
        if game.boss:
            enemies.append((game.boss, BOSS_CLIPS if game.view == "side" else BOSS_CLIPS_ABOVE, 2))
        for foe, clips, scale in enemies if foes else ():
            large = min((size or game.size) * scale, 1024)
            enemy, _ = self.create_character(
                foe, character_id=f"{ident[:40]}_{slugify(foe)}"[:64] if ident else None, seed=seed,
                width=large, height=large, style=style, view=game.view,
                backend=backend, genre=genre if game.view == "side" else None,
                directions=directions or list(game.directions), overwrite=overwrite)
            if clips is BOSS_CLIPS_ABOVE and enemy.appearance.rig == "humanoid":
                clips = (*FOE_CLIPS, "spin_attack")  # a warrior spins with what it holds
            wanted.append(GenerationRequest(
                task="character_animation", character_id=enemy.id, animations=list(clips),
                fluid=game.fluid and enemy.style == "pixel_art" and not enemy.painted,
                backend=backend, seed=None))
        results = []
        for i, request in enumerate(wanted):
            progress(i / len(wanted), request.prompt or genre)
            results.append(self.generate(request))
        return results

    def _painted_game(
        self, genre: str, prompt: str, seed: int, backend: str, extras: bool, progress: Progress,
    ) -> list[GenerationResult]:
        wanted = [GenerationRequest(
            task="fighter", prompt=prompt, seed=seed, backend=backend, genre=genre)]
        if extras:
            wanted += self.genre_requests(genre, seed=seed, style="anime")
        results = []
        for i, request in enumerate(wanted):
            progress(i / len(wanted), request.prompt or genre)
            results.append(self.generate(request))
        return results

    # --- generation -------------------------------------------------------------------
    def generate(
        self, request: GenerationRequest, progress: Progress = _silent,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> GenerationResult:
        started = time.perf_counter()

        def step(fraction: float, message: str) -> None:
            if cancelled():
                raise Cancelled
            progress(fraction, message)

        step(0.0, "Preparando")
        if request.task == "fighter":
            if request.genre in overworld.games():
                return self.generate(self._walker(request), progress, cancelled)
            return self._fighter(request, step)
        spec = None
        name = request.backend
        model_id = revision = None
        if request.character_id:
            spec = self.workspace.load_character(request.character_id)
            if name == "auto":
                name, model_id, revision = spec.backend, spec.model_id, spec.model_revision
        backend = create_backend(name, self.settings, model_id, revision)
        for extra in backend.auxiliary_models():
            check_license(extra, self.settings.strict_license_mode)
        ready, reason = backend.availability()
        if not ready:
            raise BackendUnavailable(f"{backend.name}: {reason}")
        seed = request.seed if request.seed is not None else (spec.seed if spec else 0)
        torch_based = backend.neural and backend.name != "mock"
        apply_profile(request.profile, seed, torch_based)
        refiner = Refiner(backend, self.workspace.cache, request) if backend.neural else None
        if spec:
            draft = self._character_task(spec, request, seed, refiner, step)
        else:
            step(0.2, "Desenhando")
            draft = self._draft_from(render_standalone(request, seed, refiner))
        step(0.8, "Montando o atlas")
        result = self._save(draft, request, backend, torch_based)
        log.info("%s in %.2fs", result.asset_id, time.perf_counter() - started)
        progress(1.0, "Pronto")
        return result

    def _walker(self, request: GenerationRequest) -> GenerationRequest:
        """A painted character of a game seen from above, with every move of that kind of game."""
        ident = request.character_id or slugify(f"{slugify(request.prompt)[:36]}_{request.seed or 0}")
        side = 384 if request.definition == "hd" else overworld.SIZE
        prompt = request.prompt
        if request.gear is not None:  # chosen from the list instead of written
            held = [GEAR[n].label.lower() for n in request.gear if n in GEAR and GEAR[n].weapon]
            weapon = r"espada|machado|martelo|lança|adaga|cajado|arco|pistola|fuzil"
            prompt = re.sub(rf"\s+com (?:uma? )?(?:{weapon})\w*", "", prompt, flags=re.I)
            prompt += f" com {held[0]}" if held else " sem arma"
        spec, _ = self.create_character(
            prompt, character_id=ident, seed=request.seed, width=side, height=side,
            backend="kit", overwrite=True, genre=request.genre, painted=request.physique,
            painted_head=request.head_style, body_pixels=round(side * overworld.BODY))
        moves = list(get_genre(request.genre).animations)
        if request.role != "hero":  # who only fights does not open chests
            moves = [m for m in moves if m in overworld.FOE_MOVES] or moves
        return GenerationRequest(
            task="character_animation", character_id=spec.id, backend="kit", genre=request.genre,
            role=request.role, animations=moves)

    def _fighter(self, request: GenerationRequest, step: Progress) -> GenerationResult:
        """Paint a new fighter's key poses with a neural model and time them into every move."""
        take = self.fighter_take(request, step)
        spec = take.spec
        done = request.model_copy(update={
            "task": "character_animation", "character_id": spec.id, "style": "anime", "view": "side",
            "width": spec.width, "height": spec.height, "animations": take.moves})
        result = self._save(Draft(
            frames=take.frames, name=slugify(f"{spec.id}_anime"), style="anime", width=spec.width,
            height=spec.height, seed=spec.seed, binary=False, prompt=spec.prompt,
            warnings=take.warnings, spec=spec, references=[take.frames[0].image]),
            done, take.backend, take.torch_based)
        step(1.0, "Pronto")
        return result

    def fighter_take(
        self, request: GenerationRequest, step: Progress = _silent,
        only: Collection[str] | None = None, before: Painted | None = None,
    ) -> Take:
        """Frames of a painted fighter: every move, or ``only`` a few, which is much quicker.

        ``only`` works with the drawings that come along, not with a neural model. To go on with the
        same request, hand back the ``painted`` of the last take. The canvas fits the moves made, so
        two takes can differ in size; the pivot is the same point of the fighter in both.
        """
        before = before or Painted()
        if {request.physique or DEFAULT, *request.parts.values()} - set(PHYSIQUES):
            raise ValueError(f"físico desconhecido; use um destes: {', '.join(PHYSIQUES)}")
        if request.genre not in PAINTED:
            raise ValueError("os personagens pintados servem para: "
                             + ", ".join((*PAINTED, *overworld.games())))
        book = BOOKS.get(request.genre)
        if any(n not in GEAR or not GEAR[n].weapon for n in request.pickups or ()):
            raise ValueError("só dá para pegar armas do chão; use algumas destas: "
                             + ", ".join(g.name for g in GEAR.values() if g.weapon and g.ready))
        if set(request.gear or ()) - set(GEAR):
            raise ValueError(f"equipamento desconhecido; use um destes: {', '.join(GEAR)}")
        name = request.backend
        if name == "auto":  # the model when it is here, otherwise the fighter that comes along
            name = "anime" if create_backend("anime", self.settings).availability()[0] else "kit"
        backend = create_backend(name, self.settings)
        if "fighter" not in backend.capabilities:
            raise BackendUnavailable(f"{name} cannot paint fighters; use the 'anime' backend")
        for extra in backend.auxiliary_models():
            check_license(extra, self.settings.strict_license_mode)
        ready, reason = backend.availability()
        if not ready:
            raise BackendUnavailable(f"{backend.name}: {reason}")
        ident = request.character_id or slugify(f"{slugify(request.prompt)[:36]}_{request.seed or 0}")
        wished = request.prompt
        if request.genre in ("briga_de_rua", "rpg_turnos") and not (
                PHYSIQUES[request.physique] if request.physique else physique_of(wished)).creature:
            wished = (outfit.adventure(wished) if request.genre == "rpg_turnos"
                      else outfit.street(wished, request.seed or 0))
        # A wolf that fights stands on two legs, though the word alone means the animal elsewhere.
        # Wolves in the plural are what the fighter hunts or leads, and "chamada Loba" is a name.
        text = re.sub(r"\s+(?:de|of)\s+(?:lobos|wolves)\b", "",
                      outfit.fuller(wished), flags=re.IGNORECASE)
        text = re.sub(r"(?<!cauda de )(?<!rabo de )(?<!chamado )(?<!chamada )\blob[oa]\b|\bwolf\b",
                      "lobisomem", text, flags=re.IGNORECASE)
        if parts_of(text)[0] is None and parts_of(text)[1]:  # a demon's arm does not make the face red
            text = parts_of(text)[2]
        spec, warnings = self.create_character(
            text, character_id=ident, seed=request.seed, width=128, height=128,
            style="anime", view="side", backend=name, overwrite=True, genre=request.genre,
            fit=False)
        spec.prompt = request.prompt
        if spec.appearance.rig != "humanoid":
            raise ValueError("por enquanto só há lutadores de duas pernas, e o texto pede outro corpo")
        asked = gear_of(request.prompt) if request.gear is None else request.gear
        gear = [g for g in asked if g in GEAR and GEAR[g].ready]
        if spec.equipment.weapon != "none" and not any(GEAR[g].weapon for g in gear):
            warnings.append("Ainda não há desenho anime dessa arma; o lutador luta sem ela. Armas "
                            "prontas: " + ", ".join(g.label.lower() for g in GEAR.values()
                                                    if g.weapon and g.ready) + ".")
        spec.equipment = Equipment(headgear=spec.equipment.headgear)
        talents = told(request.prompt, request.talents)
        if talents.unknown:
            warnings.append("Golpes que ainda não têm desenho e ficaram de fora: "
                            + ", ".join(talents.unknown) + ".")
        read = [f"elemento {talents.element.label.lower()}"] if talents.element else []
        read += [f"estilo {talents.school.label.lower()}"] if talents.school else []
        read += [f"golpe {name}" for name in talents.names.values()]
        if read:
            warnings.append("Li no texto: " + ", ".join(read) + ".")
        body, parts, rest = parts_of(request.prompt)
        body = request.physique or body
        physique = PHYSIQUES[body] if body else physique_of(rest)
        parts = {**parts, **request.parts}
        horns: list[str] = []
        if name == "kit" and not (request.physique and kit.ready(physique.name)):
            physique, horns = stand_in(physique, rest, kit.ready(physique.name))
        if request.gear is None:
            gear = born_with(physique.name, request.prompt, gear)
        scales = hide.asked(request.prompt, physique) if name == "kit" else None
        if physique.name != DEFAULT or parts:  # the text did name a body
            warnings = [w for w in warnings if w != UNKNOWN]
        stature = request.stature or stature_of(rest, physique)
        spec.body = physique.body
        if physique.creature:
            text = request.prompt  # a lion king goes without the dress of a queen
        cloths, sash = cloak.worn(text, spec.appearance.materials["cape"])
        school = talents.school
        moves = moves_of(physique.name, school.moves if school else (),
                         school.instead if school else None, talents.names)
        cast = None
        items: list[str] = []
        if book:
            weapon = next((n for n in gear if GEAR[n].weapon), None)
            cast = Cast(book, request.role, special_moves(
                moves, EXTRA_CLIPS, talents.names, STYLES[weapon].extras if weapon else ()))
            moves = {**moves, **book.own}
            if book.with_item and not weapon and (request.pickups is not None or request.role == "hero"):
                items = list(dict.fromkeys(
                    request.pickups if request.pickups is not None else book.pickups))
        if only is not None and name != "kit":
            raise ValueError("só o motor kit faz alguns golpes de cada vez")
        torch_based = not backend.model_id.startswith("spriteforge/")
        apply_profile(request.profile, spec.seed, torch_based)
        if name == "kit":
            drawn = physique.name
            if not kit.ready(drawn) and not physique.creature:
                drawn = DEFAULT
                warnings.append(f"O físico {physique.label.lower()} ainda não tem desenhos próprios; "
                                "usei o atlético nessa altura.")
            missing = {n for n in (drawn, *parts.values()) if not kit.ready(n)}
            if missing:
                raise BackendUnavailable(
                    f"ainda não há desenhos prontos de: {', '.join(sorted(missing))}; use o motor anime")
            poses = None
            if only is not None:
                plan = timed(moves, gear, physique, kit.poses_of(drawn, parts), cast)
                for item in items:
                    assert book
                    plan |= timed(moves, [*gear, item], physique,
                                  kit.poses_of(drawn, parts), Picked(book))
                if set(only) - set(plan) or not only:
                    raise ValueError(f"golpe desconhecido; use alguns destes: {', '.join(plan)}")
                poses = poses_for(plan[n] for n in only) - set(before.poses)
            named = read_colors(text)[0]
            if sash:
                spec.appearance.materials["cape"] = sash
            elif not cloths and "cape" not in named and not physique.creature:
                spec.appearance.materials["cape"] = cloak.apart(
                    spec.appearance.materials["cape"], spec.appearance.materials["cloth"])
            pieces = {} if physique.creature else pieces_of(
                text, spec.appearance.materials, named)
            armoured = not physique.creature and armour.asked(text)
            shirtless = torso.asked(text) and not armoured and drawn in torso.BODIES and not (
                is_woman(text))
            worn = outfit.Worn() if physique.creature or armoured or shirtless else outfit.asked(
                text, spec.appearance.materials, pieces, named)
            own_head = not physique.creature and "head" not in parts
            head = heads.chosen(drawn, text, request.head_style) if own_head else None
            she = heads.of_woman(head)
            face = "feminino" if she else drawn
            on_head = list(dict.fromkeys([*horns, *headgear.gear_of(text)]))
            if physique.name in hide.BODIES:  # it has horns of its own
                on_head = [n for n in on_head if n != "chifres"]
            bald = heads.SHE + "careca" if she else "careca"
            shut = "mask" in pieces or {"elmo", "capacete_espacial", "capacete_moto"} & set(on_head)
            hides_hair = shut and not request.head_style and head in (None, heads.SHE + "longo")
            if hides_hair and bald in heads.styles(drawn):
                head = bald  # a full mask or a helmet leaves no hair outside
            hair = ("A roupa é a desse físico" if "mask" in pieces else
                    f"Cabeça: {heads.STYLES[head][0].lower()}. A roupa é a desse físico" if head
                    else "O corte de cabelo e a roupa são os desse físico")
            warnings.append(
                f"Lutador que vem pronto ({physique.label.lower()}), com as cores do seu personagem. "
                f"{hair}; para desenhos novos use o motor anime.")
            spec.appearance.hair, spec.appearance.beard = physique.hair, physique.beard and not she
            step(0.1, "Pintando as poses")
            wrapped = bandage.asked(text) and not (physique.creature or armoured)
            if wrapped:  # the head and a beard are under the linen too
                spec.appearance.materials.update(dict.fromkeys(("skin", "hair"), bandage.LINEN))
            colours = dict(spec.appearance.materials)
            dress_or_skirt = None if physique.creature else skirt.asked(
                text, spec.appearance.materials["cloth"])
            bare_shins = not (physique.creature or armoured) and (
                shorts.asked(text) if not dress_or_skirt else skirt.shows_legs(text))
            if shirtless and ("pants" in named or bare_shins):
                colours["cloth"] = colours["pants"]  # what stays of the clothes is trousers
            wrestler = shirtless and mawashi.asked(text)
            if wrestler:  # bare arms and legs, and the belt instead of the sash
                bare_shins, worn.sash = True, False
                spec.appearance.materials["cape"] = colours["cape"] = named.get("cape", mawashi.COLOUR)
                named = {**named, "pants": colours["skin"]}
                colours["cloth"] = colours["skin"]
            under = dress_or_skirt.colour if dress_or_skirt and bare_shins else skirt.LEGGINGS
            if dress_or_skirt and dress_or_skirt.label == "avental" and worn.trousers:
                under = worn.trousers
            below = named.get("pants") or (under if dress_or_skirt else worn.trousers)
            if armoured and not below and "cloth" not in named:  # dark trousers go with any armour
                below = colours["cloth"] = "#3b3a48"
            # A hand that holds a weapon has to close around it, so it keeps the thin glove.
            boxer = (not physique.creature and boxing.asked(text)
                     and not any(GEAR[g].weapon for g in gear))
            if boxer:  # the arm above the cuff is bare
                pieces.pop("gloves", None)
                colours["gloves"] = colours["skin"]
            elif boxing.wrapped(text):
                pieces.pop("gloves", None)
                colours["gloves"] = named.get("gloves", boxing.LINEN)
            lent = {} if physique.creature else parts  # a person is dressed first, and mixed after
            alone = parts if physique.creature else {}
            looks = parts.get("head", drawn)  # whose eyes are seen
            stare = named.get("eye") or (named.get("visor") if looks == "robo" else None)
            if stare and looks in gaze.BODIES:
                colours["gaze"] = stare
            bare_beast = bool(alone) and physique.creature and shorts.asked(text)
            painted = drawings = kit.paint(colours, drawn, alone, below, poses, head, bare_beast)
            drawings = hide.wear(
                drawings, scales, parts, drawn, hide.second(request.prompt, physique))
            if scales and "gaze" in colours:
                plain_eyes = {k: v for k, v in colours.items() if k != "gaze"}
                drawings = gaze.keep(drawings, painted, kit.paint(
                    plain_eyes, drawn, alone, below, poses, head, bare_beast))
            if shirtless:
                drawings = torso.bare(drawings, drawn)
            if armoured:
                pieces.setdefault("shoes", spec.appearance.materials["armor"])
            drawings = wear(drawings, pieces, spec.appearance.materials["cape"], drawn,
                            footwear.sporty(text))
            if boxer:
                drawings = boxing.wear(drawings, named.get("gloves", boxing.RED), drawn)
            if physique.creature and shorts.asked(text):
                bare_shins = True
                drawings = drawings if alone else shorts.wear(drawings, None, drawn)
            elif bare_shins:
                drawings = shorts.wear(drawings, spec.appearance.materials["skin"], drawn)
                if wrestler:
                    drawings = mawashi.wear(drawings, colours["cape"], colours["skin"])
            elif "shoes" in pieces and not (armoured or dress_or_skirt or physique.creature) and (
                    footwear.tall(text, worn.label)):
                drawings = shorts.tall_boots(drawings, pieces["shoes"], drawn)
            drawings = skirt.wear(drawings, dress_or_skirt, painted)
            quiver = "arco" in gear and not physique.creature and not backpack.asked(text)
            packed = quiver or (not physique.creature and backpack.asked(text))
            left = not_drawn(text)
            if physique.creature and skirt.asked(text, "#000000"):
                left.append("vestido ou saia")
            drawn_on = [m for m in marks.asked(text, face, head)
                        if own_head or m == "tatuagem"] if not physique.creature else []
            if "mask" in pieces:  # it hides the face
                drawn_on = [m for m in drawn_on if m == "tatuagem"]
            beard = marks.beard_colour(text, spec.appearance.materials["hair"])
            drawings = marks.wear(drawings, drawn_on, beard, face)
            if "eye" in named and own_head and not physique.creature:
                drawings = marks.eyes(drawings, named["eye"], face)
            elif "eye" in named and "gaze" not in colours:
                left.append("cor dos olhos")
            if physique.creature:
                left += [marks.MARKS[m][0].lower() for m in marks.asked(text)]
            if physique.creature and armour.asked(text):
                left.append("armadura")
            if torso.asked(text) and not (shirtless or armoured or physique.creature):
                left.append("peito nu")
            if own_head:
                drawings = headgear.wear(drawings, on_head, spec.appearance.materials, face)
            else:  # an animal has the head that it was painted with
                left += [headgear.GEAR[n][0].lower() for n in on_head]
                on_head = []
            if armoured:
                drawings = armour.wear(drawings, spec.appearance.materials["armor"], drawn)
            wide_sleeves = kimono.asked(text) and not (
                physique.creature or armoured or shirtless or "sleeves" in pieces)
            if wide_sleeves:
                drawings = kimono.wear(drawings, spec.appearance.materials["cloth"], drawn)
            gems = {} if physique.creature else jewels.asked(text, named)
            if not own_head:
                gems.pop("earrings", None)
            if armoured or boxer:  # the gauntlet or the glove covers the wrist
                gems.pop("bracelets", None)
            drawings = jewels.wear(drawings, gems, face)
            drawings = outfit.wear(drawings, worn, spec.appearance.materials, drawn)
            if not (physique.creature or armoured or shirtless):
                drawings = camouflage.wear(drawings, camouflage.asked(text))
            torn = () if armoured else rags.asked(text)
            if dress_or_skirt or shirtless:
                torn = tuple(t for t in torn if t != ("legs" if dress_or_skirt else "chest"))
            drawings = rags.wear(drawings, torn, None if physique.creature else (
                spec.appearance.materials["skin"]))
            if wrapped:
                drawings = bandage.wear(drawings, named.get("eye", "#f0c53a"), face)
            tied = worn.sash and not (armoured or dress_or_skirt)
            borrowed = lent.get("legs", drawn) != drawn  # lent trousers come with a band of their own
            if tied and not borrowed:
                drawings = ribbon.wear(drawings, spec.appearance.materials["cape"])
            if lent:
                drawings = kit.lend(drawings, colours, drawn, lent, poses, bare_shins or (
                    lent.get("legs") == "robo" and not shorts.long_trousers(text)))
                if tied and borrowed:
                    drawings = ribbon.wear(drawings, spec.appearance.materials["cape"])
            if packed:  # the last, because it keeps the pose without it
                drawings = backpack.wear(drawings, outfit.pack(
                    worn, spec.appearance.materials["leather"]), drawn, quiver)
            if any((pieces, boxer, worn.label, worn.front, worn.necklace, on_head, cloths, armoured,
                    shirtless, bare_shins, drawn_on, dress_or_skirt, packed, wide_sleeves, gems, torn)):
                warnings.append("Vestido com: " + ", ".join(
                    ["armadura"] * armoured + [worn.label] * bool(worn.label)
                    + ["gravata"] * ("tie" in worn.front) + ["colar"] * worn.necklace
                    + ["sem camisa"] * shirtless + ["mangas de quimono"] * wide_sleeves
                    + [jewels.JEWELS[g][0] for g in gems] + ["roupa rasgada"] * bool(torn)
                    + ["mawashi"] * wrestler
                    + ["short"] * (bare_shins and not dress_or_skirt and not wrestler)
                    + ([dress_or_skirt.label] if dress_or_skirt else [])
                    + [cloak.KINDS[c.kind].label.lower() for c in cloths]
                    + ["luvas de boxe"] * boxer + [PIECES[p][0].lower() for p in pieces]
                    + [marks.MARKS[m][0].lower() for m in drawn_on]
                    + ["aljava" if quiver else "mochila"] * packed
                    + [headgear.GEAR[n][0].lower() for n in on_head]) + ".")
            if left:
                warnings.append("Pedidos que o lutador pronto ainda não mostra: " + ", ".join(left)
                                + ". Eles ficam na ficha, mas não no desenho.")
        else:
            refiner = Refiner(backend, self.workspace.cache, request)

            def draw(which: str) -> dict[str, Drawing]:
                who = PHYSIQUES[which]
                made = FighterPainter(
                    backend, spec.model_copy(update={"body": who.body}), spec.seed, refiner.run, who
                ).paint(step)
                for drawing in made.values() if parts else ():
                    drawing.limbs = trace_parts(drawing, who)
                return made

            drawings = combine(physique, parts, draw)
        step(0.88, "Montando as animações")
        tall = round(FIGHTER_BODY * stature)
        drawings = {**before.poses, **drawings}
        names = list(timed(moves, gear, physique, drawings, cast))
        sofar = Painted(drawings, before.pieces)
        base, own_colours = drawings, colours_of(text)
        drawings, clips = dress(
            base, moves, gear, physique, parts, cloths, only, sofar.pieces, scales, own_colours, cast,
            element=next((gear_element(text, g) for g in gear if GEAR[g].weapon), ""))
        for item in items:  # the same body again, with a thing from the floor in its hand
            assert book
            taken = Picked(book)
            names += timed(moves, [*gear, item], physique, base, taken)
            held, more = dress(base, moves, [*gear, item], physique, parts, cloths, only,
                               sofar.pieces, scales, own_colours, taken)
            drawings |= {f"{key}~{item}": drawing for key, drawing in held.items()}
            clips |= {name: replace(clip, steps=[
                replace(s, pose=f"{s.pose}~{item}") for s in clip.steps]) for name, clip in more.items()}
        if talents.element:
            spec.appearance.materials["glow"] = talents.element.tones[1]
        own = spec.appearance.materials
        strands = [] if physique.creature else [
            follow.hair(parse_hex(own["hair"])), follow.sash(parse_hex(own["cape"]))]

        def assembled(tall: int) -> Assembler:
            return Assembler(drawings, tall, own["glow"], clips, claws=physique.name in CLAWED,
                             element=talents.element, strands=strands)

        made = assembled(tall)
        if request.definition == "hd":  # as large as a frame may be, up to half as large again
            grown = min(1.5, (LARGEST - 24) / max(made.width, made.height))
            if grown > 1:
                tall = round(tall * grown)
                made = assembled(tall)
        spec.width, spec.height, spec.pivot = made.width, made.height, made.pivot
        # A stooping gorilla is lower than the body standing up, so a move alone may need a lower canvas.
        spec.body_scale = min(0.95, round(tall / made.height, 3))
        frames = made.frames()
        for frame in frames:
            frame.image = sweep_crumbs(frame.image)
        spec.anchors = frames[0].anchors
        self.workspace.save_character(spec)
        return Take(spec, frames, names, warnings, backend, torch_based, sofar, tall)

    @staticmethod
    def _draft_from(r: StandaloneResult) -> Draft:
        return Draft(**vars(r))

    def _animations(self, spec: CharacterSpec, request: GenerationRequest) -> list[AnimationSpec]:
        if request.task != "character_animation":
            return [get_animation("idle", 1)]
        names = list(dict.fromkeys(request.animations))
        clips = [get_animation(n, request.frames, request.fluid) for n in names if not (
            request.custom_animation and n == request.custom_animation.name)]
        if request.custom_animation:
            clips.append(request.custom_animation)
        return clips

    def _character_task(
        self, spec: CharacterSpec, request: GenerationRequest, seed: int,
        refiner: Refiner | None, step: Progress,
    ) -> Draft:
        directions = request.directions or spec.view.directions
        directions = list(dict.fromkeys(directions))
        if request.task == "character_sprite" and not request.directions:
            directions = directions[:1]
        clips = self._animations(spec, request)
        generative = any(c.mode == "generative_motion" for c in clips)
        if generative and (refiner is None or "motion" not in refiner.backend.capabilities):
            raise BackendUnavailable(
                "generative_motion is experimental and needs a backend with 'motion' (sd15)")
        references = self.workspace.load_references(spec)
        total = sum(c.frames for c in clips) * len(directions)
        frames: list[SpriteFrame] = []
        done = 0
        reference_hd = None
        for clip in clips:
            made: dict[Direction, list[SpriteFrame]] = {}
            for direction in directions:
                source = direction.mirrored
                if source is not direction and source in made and self.can_mirror(spec):
                    made[direction] = [self._mirror(f, spec, direction) for f in made[source]]
                else:
                    made[direction] = [
                        self._guide(spec, clip, i, direction, seed) for i in range(clip.frames)]
                done += clip.frames
                step(0.05 + 0.3 * done / total, f"{clip.name} {direction.value}")
            frames += [f for d in directions for f in made[d]]
        if refiner:
            own = [f for f in frames if f.mirrored_from is None]
            images, reference_hd = refiner.refine_character(
                spec, own, {c.name: c for c in clips}, references, seed, step)
            for f, image in zip(own, images, strict=True):
                f.image = image
            by_name = {f.name: f for f in own}
            for f in frames:
                if f.mirrored_from:
                    f.image = by_name[f.mirrored_from].image[:, ::-1].copy()
        warnings = [] if not generative else [
            "Movimento generativo é experimental: confira cada quadro."]
        cut = [f.name for f in frames if clipped_pixels(f.image)]
        if cut:
            warnings.append(
                f"Sprite encosta na borda da tela em: {', '.join(cut[:6])}. "
                "Crie o personagem com o tipo de jogo certo para ele caber nestes golpes.")
        suffix = {"model_sheet": "sheet", "character_sprite": "sprite"}.get(
            request.task, "_".join(c.name for c in clips) if len(clips) < 5
            else f"{spec.genre or len(clips)}_animations")
        # The first pose of each direction is the yardstick when nothing was approved yet.
        base = references or [
            render_character(spec, BUILTIN["idle"], 0, d).rendered.rgba for d in directions]
        return Draft(
            frames=frames, name=slugify(f"{spec.id}_{suffix}"), style=spec.style, width=spec.width,
            height=spec.height, seed=seed, palette=spec.palette.colors, locked=spec.palette.locked,
            binary=spec.alpha_policy == "binary", prompt=spec.prompt, warnings=warnings,
            experimental=generative, spec=spec,
            references=[r for r in base if r.shape[:2] == (spec.height, spec.width)],
            reference_hd=reference_hd if request.task == "model_sheet" else None)

    @staticmethod
    def can_mirror(spec: CharacterSpec) -> bool:
        """Mirroring needs permission, a symmetric character and light from the middle."""
        return spec.view.allow_mirroring and not spec.is_asymmetric and spec.view.light[0] == 0

    @staticmethod
    def _guide(
        spec: CharacterSpec, clip: AnimationSpec, index: int, direction: Direction, seed: int
    ) -> SpriteFrame:
        drawn = render_character(spec, clip, index, direction)
        image = drawn.rendered.rgba
        if spec.palette.locked and violation_rate(image, spec.palette.colors):
            image = quantize(image, spec.palette.colors)
        px, py = spec.pivot_point
        phase = clip.phase(index)
        hurt, hit = strike_boxes(spec, clip, drawn, phase == "active")
        return SpriteFrame(
            name=f"{clip.name}_{direction.value}_{index:02d}", image=image,
            pivot=(float(px), float(py)), animation=clip.name, direction=direction.value,
            index=index, duration_ms=clip.duration(index), loop=clip.loop, anchors=drawn.anchors,
            phase=phase, hurtbox=hurt, hitbox=hit, effects=drawn.effects,
            seed=derive_seed(seed, spec.id, clip.name, direction.value, index))

    @staticmethod
    def _mirror(frame: SpriteFrame, spec: CharacterSpec, direction: Direction) -> SpriteFrame:
        w = frame.image.shape[1]
        swap = {"hand_r": "hand_l", "hand_l": "hand_r"}
        anchors = {
            swap.get(k, k): a.model_copy(update={"x": round(w - a.x, 2)})
            for k, a in frame.anchors.items()}
        def flip(box: Box | None) -> Box | None:
            return box and (w - box[2], box[1], w - box[0], box[3])

        return SpriteFrame(
            name=f"{frame.animation}_{direction.value}_{frame.index:02d}",
            image=frame.image[:, ::-1].copy(), pivot=(w - frame.pivot[0], frame.pivot[1]),
            animation=frame.animation, direction=direction.value, index=frame.index,
            duration_ms=frame.duration_ms, loop=frame.loop, anchors=anchors, phase=frame.phase,
            hurtbox=flip(frame.hurtbox), hitbox=flip(frame.hitbox), seed=frame.seed,
            mirrored_from=frame.name)

    # --- saving -----------------------------------------------------------------------
    def _validate(self, draft: Draft) -> tuple[ValidationReport, dict[str, dict[str, float]]]:
        if draft.tileset is not None:
            return validate_tiles([(f.name, f.image) for f in draft.frames], draft.seamless), {}
        clips: dict[str, list[tuple[str, Rgba, tuple[float, float]]]] = {}
        looping = {}
        hands = {f.name: [(a.x, a.y) for k, a in f.anchors.items() if k in ("hand_r", "hand_l")]
                 for f in draft.frames if f.anchors}
        for f in draft.frames:
            clips.setdefault(f.clip, []).append((f.name, f.image, f.pivot))
            looping[f.clip] = f.loop
        limits = None
        if draft.spec:
            s = draft.spec.silhouette
            limits = (s.min_area_ratio, s.max_area_ratio)
        return validate_frames(
            clips, palette=draft.palette if draft.locked else None, binary=draft.binary,
            references=draft.references, looping=looping, check_clipping=draft.spec is not None,
            area_limits=limits, painted=draft.spec is not None and draft.style == "anime",
            hands=hands)

    def _save(
        self, draft: Draft, request: GenerationRequest, backend: GenerationBackend,
        torch_based: bool, parent: str | None = None,
    ) -> GenerationResult:
        sheet, frame_meta = pack(draft.frames, draft.columns, trim=draft.style != "pixel_art")
        report, scores = self._validate(draft)
        for m in frame_meta:
            m.metrics = scores.get(m.name, {})
        for kind, metric in METRICS.items():
            odd = [m for m in frame_meta if metric in m.metrics]
            if odd:
                moves = ", ".join(dict.fromkeys(m.animation for m in odd))
                draft.warnings.append(f"Confira {len(odd)} quadros ({LABELS[kind]}): {moves}.")
        digest = hashlib.sha256()
        for f in draft.frames:
            digest.update(f.name.encode() + f.image.tobytes())
        content = digest.hexdigest()
        env = environment(torch_based)
        facts = backend.describe()
        ident = sha256_json({
            "request": request.model_dump(mode="json"), "backend": facts, "content": content,
            "spec": draft.spec.model_dump(mode="json") if draft.spec else None, "parent": parent,
        })[:12]
        asset_id = f"{draft.name}_{ident}"
        meta = AssetMetadata(
            asset_id=asset_id, content_sha256=content, parent_asset=parent, name=draft.name,
            task=request.task, character_id=draft.spec.id if draft.spec else None,
            character_hash=draft.spec.identity_hash() if draft.spec else None,
            backend=backend.name, model=backend.model_id, model_revision=facts["revision"],
            model_license=check_license(backend.model_id, strict=False)["license"],
            scheduler=facts["scheduler"], seed=draft.seed, prompt=draft.prompt,
            prompt_hash=sha256_bytes(draft.prompt.encode()),
            reference_hashes=draft.spec.reference_hashes if draft.spec else [], style=draft.style,
            width=draft.width, height=draft.height, palette=draft.palette,
            palette_locked=draft.locked, alpha_policy="binary" if draft.binary else "continuous",
            experimental=draft.experimental, frames=frame_meta, tileset=draft.tileset, scene=draft.scene,
            validation=report, environment={**env, **facts, "profile": request.profile},
            warnings=draft.warnings, request=request.model_dump(mode="json"))
        folder = self.workspace.output_dir(asset_id)
        if folder.exists():
            shutil.rmtree(folder)  # same id = same inputs and same pixels
        folder.mkdir(parents=True)
        self._write_files(folder, draft, meta, sheet, request)
        files = sorted(str(p.relative_to(folder)).replace("\\", "/")
                       for p in folder.rglob("*") if p.is_file())
        return GenerationResult(
            asset_id=asset_id, directory=str(folder), files=files, metadata=meta)

    @staticmethod
    def _write_files(
        folder: Path, draft: Draft, meta: AssetMetadata, sheet: Rgba, request: GenerationRequest
    ) -> None:
        image_name = f"{draft.name}.png"
        out = request.output
        # Frames are always kept: validation and selective regeneration read them back.
        files = [(folder / "frames" / f"{f.name}.png", f.image) for f in draft.frames]
        files += [(folder / "effects" / f"{f.name}_{n}.png", effect.image)
                  for f in draft.frames for n, effect in enumerate(f.effects)]
        spread(lambda file: write_png(*file), files)
        if out.spritesheet:
            write_png(folder / image_name, sheet)
            h, w = sheet.shape[:2]
            if out.atlas_json:
                write_json(folder / f"{draft.name}.json", atlas_json(meta, image_name, (w, h)))
            if out.godot:
                godot.export(folder, draft.name, meta, image_name)
            if out.unity:
                write_json(folder / f"{draft.name}.unity.json", unity.unity_json(
                    meta, image_name, h))
        if out.gif_preview and any(f.animation != "static" for f in draft.frames):
            write_previews(folder, draft.frames)
        if draft.reference_hd is not None:
            write_png(folder / "reference_hd.png", draft.reference_hd)
        if draft.spec:
            write_json(folder / "character.json", draft.spec.model_dump(mode="json"))
        write_json(folder / "metadata.json", meta.model_dump(mode="json"))

    # --- validation and selective regeneration ------------------------------------------
    def _reload(self, asset_id: str) -> tuple[AssetMetadata, Draft]:
        meta = self.workspace.load_metadata(asset_id)
        folder = self.workspace.asset_dir(asset_id)
        frames = [SpriteFrame(
            name=m.name, image=read_image(safe_join(folder, "frames", f"{m.name}.png")),
            pivot=m.pivot, animation=m.animation, direction=m.direction, index=m.index,
            duration_ms=m.duration_ms, loop=m.loop, anchors=m.anchors, phase=m.phase,
            hurtbox=m.hurtbox, hitbox=m.hitbox, seed=m.seed, mirrored_from=m.mirrored_from,
            effects=[Overlay(e.kind, read_image(safe_join(folder, e.image)), e.x, e.y, e.behind)
                     for e in m.effects]) for m in meta.frames]
        spec = None
        references: list[Rgba] = []
        if meta.character_id:
            spec = CharacterSpec.model_validate_json(
                (folder / "character.json").read_text("utf-8"))
            directions = {Direction(m.direction) for m in meta.frames if m.direction}
            references = [render_character(spec, BUILTIN["idle"], 0, d).rendered.rgba
                          for d in sorted(directions)]
            if meta.backend in ("anime", "kit"):
                references = [frames[0].image]
        info = meta.tileset
        seamless = set()
        if info:
            seamless = {f.name for f in frames if f.name.endswith("_center")} | (
                {"blob_255"} if info["layout"] == "blob47" else {"wang_15"})
        return meta, Draft(
            frames=frames, name=meta.name, style=meta.style, width=meta.width, height=meta.height,
            seed=meta.seed, palette=meta.palette, locked=meta.palette_locked,
            binary=meta.alpha_policy == "binary", prompt=meta.prompt, tileset=info, scene=meta.scene,
            seamless=seamless, columns=info["columns"] if info else None,
            experimental=meta.experimental, spec=spec, references=references)

    def validate_asset(self, asset_id: str) -> ValidationReport:
        """Check the files on disk, so later manual edits are judged too."""
        meta, draft = self._reload(asset_id)
        report, scores = self._validate(draft)
        meta.validation = report
        for m in meta.frames:
            m.metrics = scores.get(m.name, m.metrics)
        write_json(self.workspace.asset_dir(asset_id) / "metadata.json",
                   meta.model_dump(mode="json"))
        return report

    def regenerate(
        self, asset_id: str, frames: list[str], *, region: Region = "frame",
        bbox: tuple[int, int, int, int] | None = None, mask: NDArray[np.bool_] | None = None,
        layer: str | None = None, seed: int | None = None, backend: str | None = None,
        progress: Progress = _silent,
    ) -> GenerationResult:
        """Redo chosen frames, or one region of them, as a new asset.

        The latest character spec is used, so this is also how an equipment swap reaches an
        existing sheet. Pixels outside the region are copied bit by bit.
        """
        meta, draft = self._reload(asset_id)
        if draft.spec is None:
            raise ValueError("selective regeneration works on character assets")
        if meta.backend in ("anime", "kit"):
            if region != "frame":
                raise ValueError("num lutador pintado só dá para refazer o quadro inteiro")
            return self._heal(meta, draft, frames)
        old_spec = draft.spec
        spec = self.workspace.load_character(old_spec.id)
        if (spec.width, spec.height) != (old_spec.width, old_spec.height):
            raise ValueError("the character's canvas size changed; generate a new asset")
        if (spec.view, spec.pivot_point) != (old_spec.view, old_spec.pivot_point):
            raise ValueError("the character's view changed; generate a new asset")
        spec.body_scale = old_spec.body_scale
        known = {f.name: f for f in draft.frames}
        targets = list(known) if frames == ["all"] else frames
        missing = [n for n in targets if n not in known]
        if missing or not targets:
            raise ValueError(f"unknown frames: {', '.join(missing) or 'none given'}")
        request = GenerationRequest.model_validate(meta.request)
        chosen = create_backend(backend or meta.backend, self.settings)
        for extra in chosen.auxiliary_models():
            check_license(extra, self.settings.strict_license_mode)
        ready, reason = chosen.availability()
        if not ready:
            raise BackendUnavailable(f"{chosen.name}: {reason}")
        refiner = Refiner(chosen, self.workspace.cache, request) if chosen.neural else None
        clips = {a: self._clip_for(a, request) for a in {known[n].animation for n in targets}}
        root = meta.seed if seed is None else seed
        for k, name in enumerate(targets):
            old = known[name]
            clip, direction = clips[old.animation], Direction(old.direction or "S")
            fresh = self._guide(spec, clip, old.index, direction, root)
            area = self._region(
                region, (old_spec, spec), clip, old, direction, bbox, mask, layer)
            if refiner:
                around = [f.image for f in draft.frames
                          if f.clip == old.clip and abs(f.index - old.index) == 1]
                fresh.image = refiner.repair(
                    spec, clip, fresh, old.image, area, around, fresh.seed)
            merged = old.image.copy()
            merged[area] = fresh.image[area]
            old.image, old.seed, old.mirrored_from = merged, fresh.seed, None
            if region in ("frame", "layer"):
                old.anchors = fresh.anchors
                old.phase, old.hurtbox, old.hitbox = fresh.phase, fresh.hurtbox, fresh.hitbox
            progress((k + 1) / len(targets), name)
        if spec.palette.locked:  # keep every old colour legal and allow the new ones
            draft.palette = list(dict.fromkeys(draft.palette + spec.palette.colors))
        draft.spec = spec
        uses_torch = chosen.neural and chosen.name != "mock"
        return self._save(draft, request, chosen, uses_torch, parent=asset_id)

    def _heal(self, meta: AssetMetadata, draft: Draft, targets: list[str]) -> GenerationResult:
        """Swap bad frames of a painted fighter for the nearest good drawing of the same move.

        The time, the effects and the phase of each frame stay, so the move keeps its rhythm.
        """
        known = {m.name for m in meta.frames}
        if not targets or set(targets) - known:
            unknown = ", ".join(sorted(set(targets) - known))
            raise ValueError(f"unknown frames: {unknown or 'none given'}")
        bad = set(targets) | {m.name for m in meta.frames if set(m.metrics) & set(METRICS.values())}
        good: dict[str, list[SpriteFrame]] = {}
        for f in draft.frames:
            if f.name not in bad:
                good.setdefault(f.clip, []).append(f)
        for f in draft.frames:
            if f.name not in targets:
                continue
            if f.clip not in good:
                raise ValueError(f"{f.animation}: todos os quadros têm defeito; crie o lutador de novo")
            near = min(good[f.clip], key=lambda g: (abs(g.index - f.index), g.phase != f.phase))
            f.image, f.anchors, f.hurtbox = near.image.copy(), near.anchors, near.hurtbox
        request = GenerationRequest.model_validate(meta.request)
        backend = create_backend(meta.backend, self.settings)
        return self._save(draft, request, backend, meta.backend == "anime", parent=meta.asset_id)

    @staticmethod
    def _clip_for(name: str, request: GenerationRequest) -> AnimationSpec:
        if request.custom_animation and request.custom_animation.name == name:
            return request.custom_animation
        if request.task != "character_animation":
            return get_animation("idle", 1)
        return get_animation(name, request.frames, request.fluid)

    @staticmethod
    def _region(
        region: Region, specs: tuple[CharacterSpec, CharacterSpec], clip: AnimationSpec,
        frame: SpriteFrame, direction: Direction, bbox: tuple[int, int, int, int] | None,
        mask: NDArray[np.bool_] | None, layer: str | None,
    ) -> NDArray[np.bool_]:
        h, w = frame.image.shape[:2]
        area = np.zeros((h, w), dtype=bool)
        if region == "frame":
            area[:] = True
        elif region == "bbox":
            if bbox is None or not (0 <= bbox[0] < bbox[2] <= w and 0 <= bbox[1] < bbox[3] <= h):
                raise ValueError(f"bbox must be x0,y0,x1,y1 inside {w}x{h}")
            area[bbox[1]: bbox[3], bbox[0]: bbox[2]] = True
        elif region == "mask":
            if mask is None or mask.shape != (h, w):
                raise ValueError(f"mask must be {w}x{h}")
            area |= mask
        else:
            # The old item must be erased and the new one drawn, so both shapes are redone.
            found = set()
            for spec in specs:
                masks = render_character(spec, clip, frame.index, direction).rendered.masks
                found |= set(masks)
                if layer in masks:
                    area |= masks[layer]
            if not layer or layer not in found:
                raise ValueError(f"layer must be one of: {', '.join(sorted(found))}")
            area = dilate(area)  # the outline belongs to the item
        return area

    def playtest(self, asset_ids: list[str]) -> str:
        """An HTML page that plays these character animations with the keyboard."""
        items = []
        for ident in asset_ids:
            meta, folder = self.workspace.load_metadata(ident), self.workspace.asset_dir(ident)
            if meta.task != "character_animation":
                raise ValueError("only a character animation can be played")
            spec = CharacterSpec.model_validate_json((folder / "character.json").read_text("utf-8"))
            sheet = safe_join(folder, f"{meta.name}.png")
            if not sheet.is_file():
                raise NotFound(f"asset {ident!r} has no sheet")
            items.append((meta, spec, sheet.read_bytes(), {
                e.image: safe_join(folder, e.image).read_bytes()
                for f in meta.frames for e in f.effects}))
        return playtest_page(items)

    def level(self, genre: str = "", hero: str = "", spec: CharacterSpec | None = None,
              scene: str = "", seed: int = 1, foes: str = "", boss: str = "") -> str:
        """An HTML page with a level to play. A character plays the one of its own kind of game."""
        genre = genre or _playable(spec)
        if genre == TURNS:
            return battle_page(hero, spec, scene, seed, foes, boss)
        if genre == race.GENRE:
            if spec is not None:
                raise ValueError("this level is for a vehicle: describe it in the text")
            if scene or foes or boss:
                raise ValueError("the race has one track, with no place or enemies to choose")
            return race.race_page(hero)
        if genre not in LEVELS:
            known = ", ".join((*LEVELS, TURNS, race.GENRE))
            raise NotFound(f"no level for {genre!r}; there are levels for: {known}")
        return level_page(genre, hero, spec, scene, seed, foes, boss)

    def level_pack(self, genre: str = "", hero: str = "", spec: CharacterSpec | None = None,
                   scene: str = "", seed: int = 1, foes: str = "", boss: str = "") -> bytes:
        """The same level as a ZIP with the plan in JSON and the images, for a game engine."""
        genre = genre or _playable(spec)
        if genre == TURNS:
            return battle_pack(hero, spec, scene, seed, foes, boss)
        if genre not in LEVELS:
            raise NotFound(f"no level pack for {genre!r}; there are for: {', '.join((*LEVELS, TURNS))}")
        return level_pack(genre, hero, spec, scene, seed, foes, boss)

    def summary(
        self, asset_id: str, *, metadata: AssetMetadata | None = None, compact: bool = False
    ) -> dict[str, Any]:
        meta = metadata or self.workspace.load_metadata(asset_id)
        common = {
            "asset_id": asset_id, "name": meta.name, "task": meta.task,
            "character_id": meta.character_id,
            "passed": meta.validation.passed if meta.validation else None}
        if compact:
            frame = next((f for f in meta.frames if f.name == "cena"), None)
            if frame is None and meta.frames:
                frame = meta.frames[0]
            return {**common, "thumbnail": f"frames/{frame.name}.png" if frame else None}
        folder = self.workspace.asset_dir(asset_id)
        files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
        return {**common, "files": files, "warnings": meta.warnings}
