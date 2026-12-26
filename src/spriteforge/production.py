"""The road from an approved character to a package for an engine.

    canon (approved) -> render spec -> model sheet -> animations -> bundle -> adapter

The CLI, the API and the job worker all call this module, so nothing works only on a screen.
"""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from spriteforge.adapters import get_adapter
from spriteforge.backends.registry import create_backend
from spriteforge.compiler.bundle import (
    Bundle,
    Compiler,
    Mode,
    Source,
    canon_from,
    open_source,
    store,
    stored,
)
from spriteforge.compiler.check import check
from spriteforge.compiler.gameplay import Tuning, tunings
from spriteforge.compiler.graph import changes
from spriteforge.compiler.versions import PackageVersion, Versions
from spriteforge.contracts import models as m
from spriteforge.domain.base import sha256_bytes
from spriteforge.domain.character_spec import CharacterSpec as RenderSpec
from spriteforge.domain.character_spec import Style
from spriteforge.domain.genres import get_genre
from spriteforge.domain.metadata import (
    AssetMetadata,
    Definition,
    GenerationRequest,
    GenerationResult,
    Role,
)
from spriteforge.engine import Progress, SpriteForge
from spriteforge.fighter import heads
from spriteforge.fighter.books import PAINTED
from spriteforge.fighter.talents import Element, from_card, told
from spriteforge.intelligence.canon import Canon, identity_hash
from spriteforge.observability import span
from spriteforge.overworld.cast import games
from spriteforge.storage.artifacts import NotFound, write_json
from spriteforge.storage.paths import check_id
from spriteforge.validation.defects import METRICS

MINIMUM = (
    "fight_idle", "fight_forward", "fight_back", "fight_dash", "fight_backdash", "fight_crouch",
    "fight_crouch_idle", "fight_jump", "fight_jump_forward", "fight_jump_back", "fight_land",
    "block_high", "block_low", "light_punch", "medium_punch", "heavy_punch",
    "medium_kick", "heavy_kick", "crouch_light_punch", "sweep", "air_punch", "air_kick", "grab", "throw",
    "special_projectile", "special_uppercut", "special_spin_kick", "super_beam", "hit_high", "hit_low",
    "hit_heavy", "hit_air", "knockdown", "lying", "get_up", "victory", "ko",
    "super_combo", "thrown", "defeat", "transform",
)


class NotApproved(ValueError):
    """Expensive work waits for a person to approve the character."""


class BrokenBundle(ValueError):
    pass


class Production:
    def __init__(self, forge: SpriteForge, canon: Canon | None = None) -> None:
        self.forge = forge
        self.workspace = forge.workspace
        self.canon = canon or Canon(forge.workspace)
        self._disk = threading.RLock()  # nobody reads a package while it is being replaced
        self._exports: OrderedDict[tuple[str, str, str], tuple[m.AssetManifest, Bundle]] = OrderedDict()

    def _file(self, character_id: str, name: str) -> Path:
        return self.workspace.character_dir(character_id) / name

    # --- character --------------------------------------------------------------------
    def spec(self, character_id: str) -> m.CharacterSpec:
        """The canon, or one derived from a character that was made straight from a prompt."""
        if self.canon.exists(character_id):
            return self.canon.get(character_id)
        return canon_from(self.workspace.load_character(character_id))

    def render_spec(
        self, character_id: str, *, genre: str = "luta", style: Style = "pixel_art",
        backend: str = "auto", size: int | None = None,
    ) -> RenderSpec:
        """The body that the generator draws. It is redone only when the approved canon changed."""
        if not self.canon.exists(character_id):
            return self.workspace.load_character(character_id)
        spec = self.canon.get(character_id)
        if spec.status != "locked":
            raise NotApproved("aprove o personagem antes de gerar imagens")
        note = self._file(character_id, "render.json")
        game = get_genre(genre)
        side = size or game.size
        chosen = create_backend(backend, self.forge.settings)
        wanted = {"identity": identity_hash(spec), "genre": genre, "style": style, "size": side}
        recipe = {"backend": chosen.name, "model": chosen.model_id, "revision": chosen.revision}
        if note.is_file() and self.workspace.character_exists(character_id):
            old = json.loads(note.read_text("utf-8"))
            current = self.workspace.load_character(character_id)
            # Upgrade old notes without discarding approved references when nothing changed.
            if old in (wanted, {**wanted, **recipe}) and (
                    current.backend, current.model_id, current.model_revision, current.genre,
                    current.style, current.width, current.height, current.prompt
            ) == (chosen.name, chosen.model_id, chosen.revision, genre, style, side, side, spec.prompt):
                self.workspace.save_recipe(character_id, {**wanted, **recipe})
                return current
        made, _ = self.forge.create_character(
            spec.prompt, character_id=character_id, width=side, height=side,
            style=style, view=game.view, directions=list(game.directions), backend=chosen.name,
            overwrite=True, genre=genre)
        self.workspace.save_recipe(character_id, {**wanted, **recipe})
        return made

    # --- requests ---------------------------------------------------------------------
    def model_sheet_request(self, character_id: str, **options: Any) -> GenerationRequest:
        """Front, three-quarter, side and back views of the approved character."""
        self.render_spec(character_id, **options)
        return GenerationRequest.model_validate({
            "task": "model_sheet", "character_id": character_id,
            "directions": ["S", "SE", "E", "NE", "N"], "backend": options.get("backend", "auto")})

    def animation_request(
        self, character_id: str, animations: list[str] | None = None, mode: Mode = "PRODUCTION",
        *, physique: str | None = None, stature: float | None = None,
        parts: dict[Any, str] | None = None, gear: list[str] | None = None,
        head_style: str | None = None, definition: Definition = "normal", role: Role = "hero",
        pickups: list[str] | None = None, **options: Any,
    ) -> GenerationRequest:
        """PRODUCTION draws over a rig, CONSISTENT paints beside a reference, FAST does the first
        with fewer steps."""
        backend = str(options.get("backend", "auto"))
        if mode == "CONSISTENT":
            genre = str(options.get("genre", "luta"))
            if genre not in (*PAINTED, *games()):
                raise ValueError(
                    f"CONSISTENT pinta personagens de: {', '.join((*PAINTED, *games()))}; "
                    "use PRODUCTION ou FAST")
            if animations is not None:
                raise ValueError(
                    "CONSISTENT gera um lutador completo; não aceita uma lista de movimentos")
            if self.canon.exists(character_id) and self.canon.get(character_id).status != "locked":
                raise NotApproved("aprove o personagem antes de gerar imagens")
            if backend != "auto" and (
                    "fighter" not in create_backend(backend, self.forge.settings).capabilities):
                raise ValueError(f"the backend {backend!r} has no CONSISTENT mode; use 'anime' or 'kit'")
            if head_style not in (None, heads.OWN, *heads.STYLES):
                raise ValueError(f"cabeça desconhecida: {head_style!r}; há: {', '.join(heads.STYLES)}")
            canon = self.spec(character_id)
            return GenerationRequest(
                task="fighter", character_id=character_id, prompt=canon.prompt,
                talents=from_card({k: a.value for k, a in canon.combat.attributes.items()}),
                backend=backend, physique=physique, stature=stature, parts=parts or {}, gear=gear,
                head_style=head_style, definition=definition, genre=genre,
                role=role, pickups=pickups)
        spec = self.render_spec(character_id, **options)
        names = animations or (
            list(MINIMUM) if spec.genre == "luta" else list(get_genre(spec.genre or "luta").animations))
        return GenerationRequest(
            task="character_animation", character_id=character_id, animations=names, backend=backend,
            profile="fast" if mode == "FAST" else "balanced")

    # --- combat data ------------------------------------------------------------------
    def tunings(self, character_id: str) -> dict[str, Tuning]:
        path = self._file(character_id, "combat.json")
        return tunings(json.loads(path.read_text("utf-8"))) if path.is_file() else {}

    def tune(self, character_id: str, animation: str, tuning: Tuning | None) -> dict[str, Tuning]:
        """Save the designer's numbers for one animation; ``None`` goes back to the default."""
        self.spec(character_id)
        saved = self.tunings(character_id)
        if tuning is None:
            saved.pop(animation, None)
        else:
            saved[animation] = tuning
        write_json(self._file(character_id, "combat.json"),
                   {k: v.model_dump(mode="json", exclude_none=True) for k, v in saved.items()})
        return saved

    # --- packages ---------------------------------------------------------------------
    def _same_render(self, meta: AssetMetadata, current: RenderSpec) -> bool:
        """Version counters alone do not change the pixels; a missing snapshot is not proof."""
        if meta.character_hash == current.identity_hash():
            return True
        path = self.workspace.asset_dir(meta.asset_id) / "character.json"
        try:
            saved = RenderSpec.model_validate_json(path.read_text("utf-8"))
        except (OSError, ValueError):
            return False
        ignored = {"version"}
        if meta.task == "model_sheet":
            # A sheet may have been approved as a reference *after* it was drawn.
            ignored.add("reference_hashes")
        return saved.model_dump(exclude=ignored) == current.model_dump(exclude=ignored)

    def _last_drawn(self, drawn: list[AssetMetadata], prompt: str) -> RenderSpec | None:
        """The body as it was in the newest animation, if that is still the approved character."""
        newest = next((a for a in drawn if a.task == "character_animation"), None)
        if newest is None:
            return None
        path = self.workspace.asset_dir(newest.asset_id) / "character.json"
        try:
            saved = RenderSpec.model_validate_json(path.read_text("utf-8"))
        except (OSError, ValueError):
            return None
        return saved if saved.prompt == prompt else None

    @staticmethod
    def _recipe(meta: AssetMetadata) -> tuple[Any, ...]:
        return (meta.backend, meta.model, meta.model_revision, meta.style,
                meta.width, meta.height, meta.alpha_policy)

    def sources(self, character_id: str) -> tuple[list[Source], Source | None]:
        """Collect only compatible drawings of the current body and rendering recipe."""
        if not self.workspace.character_exists(character_id):
            return [], None
        current = self.workspace.load_character(character_id)
        canon = self.canon.get(character_id) if self.canon.exists(character_id) else None
        if canon and current.prompt != canon.prompt:
            return [], None  # the approved character has changed, but has not been drawn
        note = self._file(character_id, "render.json")
        if (canon and current.backend not in ("anime", "kit") and note.is_file()
                and json.loads(note.read_text("utf-8")).get("identity") != identity_hash(canon)):
            return [], None
        drawn = [a for a in self.workspace.iter_assets() if a.character_id == character_id
                 and a.task in ("character_animation", "model_sheet")]
        mine = [a for a in drawn if self._same_render(a, current)]
        if canon and not any(a.task == "character_animation" for a in mine):
            # Another size or style was asked for and cancelled: the last drawings are still good.
            before = self._last_drawn(drawn, canon.prompt)
            mine = [a for a in drawn if before and self._same_render(a, before)]
        first = next((a for a in mine if a.task == "character_animation"), None)
        if first is None:
            return [], None
        taken: set[tuple[str, str]] = set()
        out: list[Source] = []
        for meta in mine:  # newest first
            if meta.task != "character_animation" or self._recipe(meta) != self._recipe(first):
                continue
            if canon and meta.backend in ("anime", "kit"):
                talents = from_card({k: a.value for k, a in canon.combat.attributes.items()})
                if meta.request.get("talents") != talents:
                    continue
            new = {(f.animation, f.direction or "E") for f in meta.frames} - taken
            if new:
                source = open_source(self.workspace, meta.asset_id)
                source.meta = meta.model_copy(update={
                    "frames": [f for f in meta.frames if (f.animation, f.direction or "E") in new]})
                out.append(source)
                taken |= new
            if meta.backend in ("anime", "kit"):
                # A painted take has a common silhouette, timing and outfit. Never join takes.
                break
        sheet = next((a for a in mine if a.task == "model_sheet"
                      and self._recipe(a) == self._recipe(first)), None)
        return out, open_source(self.workspace, sheet.asset_id) if sheet else None

    def effects(
        self, character_id: str, style: Style, element: Element | None = None
    ) -> list[Source]:
        """Impact and projectile, as reusable effects in the element or energy of the character."""
        spec = self.workspace.load_character(character_id)
        glow = spec.appearance.materials.get("glow", "#7fe3ff")
        side = 64 if style == "pixel_art" else 192
        out = []
        for prompt in (("impacto", "projétil") if element else ("impacto", "projétil de energia")):
            made = self.forge.generate(GenerationRequest(
                task="vfx", prompt=f"{prompt} de {element.label}" if element else prompt,
                width=side, height=side, style=style, seed=spec.seed,
                colour=glow))
            out.append(open_source(self.workspace, made.asset_id))
        return out

    def compile(self, character_id: str, progress: Progress = lambda f, t: None) -> dict[str, Any]:
        spec = self.spec(character_id)
        if spec.status != "locked":
            raise NotApproved("aprove o personagem antes de montar o pacote")
        sources, sheet = self.sources(character_id)
        if not sources:
            raise NotFound(
                "gere pelo menos uma animação com a ficha e configuração atuais "
                "antes de montar o pacote")
        progress(0.2, "Preparando os efeitos")
        fights = any(f.hitbox for s in sources for f in s.meta.frames)
        said = sources[0].meta.request
        element = told(str(said.get("prompt", "")), str(said.get("talents", ""))).element
        extra = self.effects(character_id, sources[0].meta.style, element) if fights else []
        main = sources[0].meta
        mode: Mode = "CONSISTENT" if main.backend in ("anime", "kit") else (
            "FAST" if main.request.get("profile") == "fast" else "PRODUCTION")
        progress(0.4, "Montando os atlas")
        with span("compile", character=character_id):
            bundle = Compiler(
                spec, [*sources, *extra], self.tunings(character_id), sheet, mode).build()
        progress(0.9, "Conferindo o pacote")
        found = check(bundle)
        if found:
            raise BrokenBundle("; ".join(found[:8]))
        with self._disk:
            self._history(character_id)
            version = Versions(self.workspace.character_dir(character_id)).record(bundle, spec.revision)
            changed = store(self.workspace, bundle, character_id)
            write_json(self._file(character_id, "compiled.json"), {"revision": spec.revision})
        manifest = bundle.manifest
        return {
            "character_id": character_id, "version": version.version,
            "content_hash": manifest.content_hash,
            "animations": len(manifest.animations), "vfx": len(manifest.vfx),
            "bytes": sum(f.bytes for f in manifest.files),
            **{k: len(v) for k, v in changed.items()}}

    def bundle(self, character_id: str) -> Bundle:
        with self._disk:
            return stored(self.workspace, character_id)

    # --- versions ---------------------------------------------------------------------
    def _history(self, character_id: str) -> Versions:
        """The versions of a character. A package from before there were versions becomes the first."""
        history = Versions(self.workspace.character_dir(character_id))
        if not history.all():
            try:
                old = stored(self.workspace, character_id)
            except NotFound:
                return history
            if not check(old):
                note = self._file(character_id, "compiled.json")
                history.record(old, json.loads(note.read_text("utf-8"))["revision"]
                               if note.is_file() else 1)
        return history

    def versions(self, character_id: str) -> tuple[int | None, list[PackageVersion]]:
        """The number in use and every version that is kept, newest first."""
        self.spec(character_id)
        with self._disk:
            known = self._history(character_id).all()
            return self.bundle(character_id).manifest.bundle_version if known else None, known

    def use_version(self, character_id: str, version: int) -> PackageVersion:
        """Put an earlier package back in use. The next compile takes the newest sprites again."""
        with self._disk:
            history = self._history(character_id)
            chosen = history.get(version)
            store(self.workspace, history.read(version), character_id)
            write_json(self._file(character_id, "compiled.json"), {"revision": chosen.revision})
        return chosen

    def validate(self, character_id: str) -> list[str]:
        return check(self.bundle(character_id))

    def export(self, character_id: str, adapter: str, version: int | None = None) -> Bundle:
        """The files for one engine, in a container that can become a folder or a .zip."""
        return self.delivery(character_id, adapter, version)[1]

    def delivery(
        self, character_id: str, adapter: str, version: int | None = None
    ) -> tuple[m.AssetManifest, Bundle]:
        """The manifest of a package, by default the one in use, and its files for one engine."""
        chosen = get_adapter(adapter)
        with self._disk:
            if version is None:
                live = self.workspace.root / "bundles" / check_id(character_id) / "manifest.json"
                mark = sha256_bytes(live.read_bytes()) if live.is_file() else ""
            else:
                mark = self._history(character_id).get(version).files["manifest.json"]
            key = (character_id, adapter, mark)
            if key in self._exports:
                self._exports.move_to_end(key)
                return self._exports[key]
            bundle = self.bundle(character_id) if version is None else (
                self._history(character_id).read(version))
        found = check(bundle)
        if found:
            raise BrokenBundle("; ".join(found[:8]))
        made = bundle.manifest, Bundle(chosen.export(bundle))
        with self._disk:  # an engine asks for the list and then for file after file
            self._exports[key] = made
            while len(self._exports) > 3:
                self._exports.popitem(last=False)
        return made

    # --- repair -----------------------------------------------------------------------
    def repair(
        self, character_id: str, animation: str | None = None, frames: list[int] | None = None,
        seed: int | None = None, progress: Progress = lambda f, t: None,
    ) -> dict[str, Any]:
        """Redo some drawings of the package and compile it again. Everything else stays.

        ``animation`` and ``frames`` are the id and the positions in animation.json. Without
        frames, the ones that the defect checker marked; without animation, in every animation.
        """
        if frames and not animation:
            raise ValueError("say which animation the frames belong to")
        sources = self.sources(character_id)[0]
        if not sources:
            raise NotFound("gere pelo menos uma animação antes de refazer quadros")
        wanted: list[tuple[Source, list[str]]] = []
        many = len({f.direction or "E" for source in sources for f in source.meta.frames}) > 1
        seen = False
        for source in sources:
            clips: dict[tuple[str, str], list[Any]] = {}
            for f in source.meta.frames:
                clips.setdefault((f.animation, f.direction or "E"), []).append(f)
            names: list[str] = []
            for (name, direction), group in clips.items():
                if animation not in (None, f"{name}_{direction}" if many else name):
                    continue
                seen = True
                if frames:
                    if min(frames) < 0 or max(frames) >= len(group):
                        raise ValueError(f"{animation} has {len(group)} drawings, from 0 to "
                                         f"{len(group) - 1}")
                    names += [group[i].name for i in dict.fromkeys(frames)]
                else:
                    names += [f.name for f in group if set(f.metrics) & set(METRICS.values())]
            if names:
                wanted.append((source, names))
        if not seen:
            raise ValueError(f"the package has no animation {animation!r}")
        redone: list[str] = []
        changed: list[str] = []
        for n, (source, names) in enumerate(wanted):
            old = source.meta.asset_id
            progress(0.05 + 0.5 * n / len(wanted), f"Refazendo {len(names)} quadros")
            made = self.forge.regenerate(
                old, names, seed=seed, progress=lambda f, text: progress(0.3, text))
            folder = self.workspace.asset_dir(made.asset_id)
            redone += names
            different = [name for name in names if (folder / "frames" / f"{name}.png").read_bytes() != (
                source.folder / "frames" / f"{name}.png").read_bytes()]
            if not different:
                self.workspace.delete_asset(made.asset_id)
                continue
            changed += different
            # Just above the sheet it replaces, and still below any sheet that was newer.
            when = (source.folder / "metadata.json").stat().st_mtime_ns + 1_000_000
            os.utime(folder / "metadata.json", ns=(when, when))
        progress(0.6, "Montando o pacote")
        return {"redone": redone, "changed": changed, **self.compile(
            character_id, lambda f, text: progress(0.6 + 0.4 * f, text))}

    def pending(self, character_id: str) -> dict[str, Any]:
        """What changed since the package was compiled, and which parts that touches."""
        spec = self.canon.get(character_id)
        path = self._file(character_id, "compiled.json")
        if not path.is_file():
            return {"compiled": None, "changed": [], "invalidate": [], "preserve": []}
        number = json.loads(path.read_text("utf-8"))["revision"]
        return {"compiled": number, **changes(self.canon.revision(character_id, number), spec)}

    # --- one call ---------------------------------------------------------------------
    def produce(
        self, character_id: str, animations: list[str] | None = None, mode: Mode = "PRODUCTION",
        progress: Progress = lambda f, t: None, **options: Any,
    ) -> dict[str, Any]:
        """Model sheet, animations and package for an approved character."""
        if mode != "CONSISTENT":
            self.forge.generate(self.model_sheet_request(character_id, **options))
        made: GenerationResult = self.forge.generate(
            self.animation_request(character_id, animations, mode, **options), progress)
        return {"asset_id": made.asset_id, **self.compile(character_id)}
