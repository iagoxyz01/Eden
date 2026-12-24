"""Compile a character and its sprites into one engine-neutral package.

The package is a folder of PNG and JSON files. It never mentions an engine: the adapters
read it and write what each engine wants.
"""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from spriteforge import __version__
from spriteforge.compiler import gameplay, states
from spriteforge.compiler.graph import dependency_hashes
from spriteforge.contracts import models as m
from spriteforge.domain.base import canonical_json, sha256_bytes, sha256_json
from spriteforge.domain.character_spec import CharacterSpec as RenderSpec
from spriteforge.domain.metadata import AssetMetadata, FrameMetadata
from spriteforge.intelligence.canon import identity_hash
from spriteforge.intelligence.normalise import read_lines
from spriteforge.intelligence.ocr import Line
from spriteforge.licenses import load_registry
from spriteforge.packing.atlas import shelves
from spriteforge.storage.artifacts import NotFound, Workspace
from spriteforge.storage.images import Rgba, png_bytes, read_image
from spriteforge.storage.paths import check_id, safe_join

PIPELINE = f"spriteforge-{__version__}"
Mode = Literal["FAST", "CONSISTENT", "PRODUCTION"]


@dataclass
class Source:
    """One generated asset, opened."""

    meta: AssetMetadata
    folder: Path

    def frame(self, f: FrameMetadata) -> Rgba:
        return read_image(safe_join(self.folder, "frames", f"{f.name}.png"))


@dataclass
class Bundle:
    """A package in memory: path inside the package -> content."""

    files: dict[str, bytes] = field(default_factory=dict)

    def json(self, path: str) -> dict[str, Any]:
        if path not in self.files:
            raise NotFound(f"the package has no {path}")
        document: dict[str, Any] = json.loads(self.files[path])
        return document

    def image(self, path: str) -> Rgba:
        if path not in self.files:
            raise NotFound(f"the package has no {path}")
        return read_image(self.files[path])

    @property
    def manifest(self) -> m.AssetManifest:
        return m.AssetManifest.model_validate(self.json("manifest.json"))

    def animations(self) -> dict[str, m.AnimationSpec]:
        return {n: m.AnimationSpec.model_validate(self.json(f"animations/{n}/animation.json"))
                for n in self.manifest.animations}

    def effects(self) -> dict[str, m.VFXSpec]:
        return {n: m.VFXSpec.model_validate(self.json(f"vfx/{n}/vfx.json"))
                for n in self.manifest.vfx}

    def zip(self) -> bytes:
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
            for path, data in sorted(self.files.items()):
                info = zipfile.ZipInfo(path, (1980, 1, 1, 0, 0, 0))  # equal content, equal file
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, data)
        return out.getvalue()

    @classmethod
    def read(cls, folder: Path) -> Bundle:
        return cls({p.relative_to(folder).as_posix(): p.read_bytes()
                    for p in sorted(folder.rglob("*")) if p.is_file()})

    @classmethod
    def from_zip(cls, data: bytes, max_bytes: int = 300 * 2**20) -> Bundle:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = [e for e in archive.infolist() if not e.is_dir()]
            if sum(e.file_size for e in entries) > max_bytes or len(entries) > 5000:
                raise ValueError("the package is too large")
            return cls({e.filename: archive.read(e) for e in entries})


def open_source(workspace: Workspace, asset_id: str) -> Source:
    return Source(workspace.load_metadata(asset_id), workspace.asset_dir(asset_id))


def canon_from(spec: RenderSpec) -> m.CharacterSpec:
    """A character made straight from a prompt also gets a canon, read from that prompt."""
    found, evidence = read_lines([Line(spec.prompt or spec.id, 1.0)], "text")
    out = m.CharacterSpec(
        stable_id=spec.id, name=spec.prompt[:120] or spec.id, status="locked", prompt=spec.prompt,
        visual=m.VisualIdentitySpec(
            stable_id=f"{spec.id}:visual", palette=spec.palette.colors[:12]),
        combat=m.CombatSpec(stable_id=f"{spec.id}:combat"), evidence=evidence)
    for name, attribute in found.items():
        out.group_of(name)[name] = attribute
    out.visual.locked = list(out.visual.attributes)
    return out


# --- compiling ----------------------------------------------------------------------------
class Compiler:
    def __init__(
        self, canon: m.CharacterSpec, sources: Sequence[Source], tunings: dict[str, gameplay.Tuning],
        sheet: Source | None = None, mode: Mode = "PRODUCTION",
    ) -> None:
        if not sources:
            raise ValueError("a package needs at least one animation")
        self.canon = canon
        self.sources = sources
        self.tunings = tunings
        self.sheet = sheet
        self.mode: Mode = mode
        self.files: dict[str, bytes] = {}
        self.needs: dict[str, list[str]] = {}
        self.ident = canon.stable_id
        self.stamp = max(datetime.fromtimestamp(
            (s.folder / "metadata.json").stat().st_mtime, m.now().tzinfo).replace(microsecond=0)
            for s in [s for s in sources if s.meta.task != "vfx"] or sources)  # effects are remade
        self.hitboxes: dict[str, list[m.BoxTrack]] = {}
        self.hurtboxes: dict[str, list[m.BoxTrack]] = {}
        self.effects: list[str] = []
        self.idle = "idle"

    def build(self) -> Bundle:
        names = {f.animation for s in self.sources for f in s.meta.frames}
        self.idle = next((n for n in ("fight_idle", "idle") if n in names), sorted(names)[0])
        clips: dict[str, str] = {}
        loops: set[str] = set()
        many = len({f.direction or "E" for source in self.sources
                    if source.meta.task != "vfx" for f in source.meta.frames}) > 1
        for source in self.sources:
            if source.meta.task == "vfx":
                self._standalone_effect(source)
                continue
            groups: dict[tuple[str, str], list[FrameMetadata]] = {}
            for f in source.meta.frames:
                groups.setdefault((f.animation, f.direction or "E"), []).append(f)
            for (name, direction), frames in groups.items():
                ident = f"{name}_{direction}" if many else name
                self._animation(source, ident, name, direction, frames)
                clips.setdefault(name, ident)
                if frames[0].loop:
                    loops.add(name)
        if not clips:
            raise ValueError("a package needs at least one animation")
        self.canon = self.canon.model_copy(deep=True)
        self.canon.combat.animations = sorted(self.hurtboxes)
        self._json("character.json", self.canon, "identity_card", "model_sheet")
        self._json("state_machine.json", states.build(
            self.ident, dict(sorted(clips.items())), loops), "state_machine")
        for kind, tracks in (("hitbox", self.hitboxes), ("hurtbox", self.hurtboxes)):
            self._json(f"physics/{kind}es.json", m.BoxSheet.model_validate({
                "stable_id": f"{self.ident}:{kind}", "kind": kind,
                "animations": dict(sorted(tracks.items()))}), f"{kind}es")
        self._pictures()
        self._json("license.json", self._license())
        self._manifest()
        return Bundle(self.files)

    def _json(self, path: str, value: m.Contract, *needs: str) -> None:
        if value.stable_id != self.canon.stable_id:
            # Parts carry the date of the character, so that a new build of the same part is the
            # same file. The manifest carries the date of the newest picture.
            day = self.stamp if path == "manifest.json" else self.canon.updated_at
            value = value.model_copy(update={"created_at": day, "updated_at": day})
        text = json.dumps(value.model_dump(mode="json"), indent=1, ensure_ascii=False)
        self._file(path, text.encode(), *needs)

    def _file(self, path: str, data: bytes, *needs: str) -> None:
        self.files[path] = data
        self.needs[path] = list(needs)

    def _atlas(
        self, folder: str, ident: str, images: list[Rgba], pixel_art: bool, need: str
    ) -> tuple[m.AtlasRef, list[m.Rect], list[tuple[int, int]]]:
        """Trim every drawing to what it shows, store equal ones once and set them in rows.

        Returns the place of each frame in the atlas and where its corner was in the canvas.
        """
        unique: dict[tuple[bytes, int], int] = {}
        order, corners = [], []
        parts: list[Rgba] = []
        for image in images:
            left, top, right, low = Image.fromarray(image[..., 3]).getbbox() or (0, 0, 1, 1)
            part = image[top:low, left:right]
            corners.append((left, top))
            order.append(unique.setdefault((part.tobytes(), part.shape[1]), len(unique)))
            if len(parts) < len(unique):
                parts.append(part)
        places, (wide, tall) = shelves([(p.shape[1], p.shape[0]) for p in parts])
        spots = [(x, y, p.shape[1], p.shape[0]) for (x, y), p in zip(places, parts, strict=True)]
        sheet = np.zeros((tall, wide, 4), dtype=np.uint8)
        for part, (x, y, w, h) in zip(parts, spots, strict=True):
            sheet[y:y + h, x:x + w] = part
        data = png_bytes(sheet)
        self._file(f"{folder}/atlas.png", data, need)
        regions = [spots[i] for i in order]
        atlas_id = f"atl_{sha256_bytes(data)[:16]}"
        self._json(f"{folder}/atlas.json", m.AtlasManifest(
            stable_id=atlas_id, image="atlas.png", width=sheet.shape[1], height=sheet.shape[0],
            pixel_art=pixel_art, content_hash=f"sha256:{sha256_bytes(data)}",
            regions={f"{ident}_{i:02d}": r for i, r in enumerate(regions)}), need)
        return m.AtlasRef(asset_id=atlas_id, image="atlas.png"), regions, corners

    def _animation(
        self, source: Source, ident: str, name: str, direction: str, frames: list[FrameMetadata]
    ) -> None:
        tuning = self.tunings.get(name, gameplay.Tuning())
        folder = f"animations/{ident}"
        images = [source.frame(f) for f in frames]
        atlas, regions, corners = self._atlas(
            folder, ident, images, source.meta.style == "pixel_art", "sprites")
        ticks = gameplay.to_ticks([f.duration_ms for f in frames])
        if tuning.ticks:
            if len(tuning.ticks) != len(frames):
                raise ValueError(f"{name} has {len(frames)} drawings, not {len(tuning.ticks)}")
            ticks = tuning.ticks
        starts = [sum(ticks[:i]) for i in range(len(ticks))]
        total = sum(ticks)
        phases = [(f.phase, t) for f, t in zip(frames, ticks, strict=True)]
        play = gameplay.gameplay(name, phases, tuning)
        hits = tuning.hitboxes if tuning.hitboxes is not None else _tracks(
            f"{ident}_hit", [f.hitbox for f in frames], frames, starts, ticks,
            bool(gameplay.MULTI.search(name)))
        hurts = tuning.hurtboxes if tuning.hurtboxes is not None else _tracks(
            f"{ident}_hurt", [f.hurtbox or f.bbox for f in frames], frames, starts, ticks)
        self.hitboxes[ident], self.hurtboxes[ident] = hits, hurts
        events = []
        for track in hits:
            events += [m.Event(frame=track.start, type="hitbox_enable", target=track.id),
                       m.Event(frame=min(track.end, total), type="hitbox_disable", target=track.id)]
        for window in play.cancel_windows if play else []:
            events += [m.Event(frame=window.start, type="cancel_open"),
                       m.Event(frame=min(window.end, total), type="cancel_close")]
        events += self._effects(source, ident, frames, starts, ticks)
        if play and name in ("special_projectile", "super_beam", "cast", "shoot"):
            hand = next((f.anchors.get("hand_r") or f.anchors.get("weapon_tip")
                         for f in frames if f.phase == "active"), None)
            pivot = frames[0].pivot
            events.append(m.Event(
                frame=play.startup_frames, type="projectile", target="projectile",
                position=(round(hand.x - pivot[0], 1), round(hand.y - pivot[1], 1)) if hand else None))
        if play:
            events.append(m.Event(frame=play.startup_frames, type="sound", target=f"sfx_{name}"))
        drawn = RenderSpec.model_validate_json((source.folder / "character.json").read_text("utf-8"))
        body = drawn.body_scale * drawn.height
        self._json(f"{folder}/animation.json", m.AnimationSpec(
            stable_id=f"{self.ident}:{ident}", animation_id=ident, role=gameplay.ROLES.get(name, name),
            direction=direction, duration_frames=total, loop=frames[0].loop, atlas=atlas,
            frames=[m.AnimationFrame(
                frame=start, duration=tick, region=region, duration_ms=f.duration_ms, phase=f.phase,
                pivot=(round(f.pivot[0] - dx, 2), round(f.pivot[1] - dy, 2)),
                anchors={k: (round(a.x - dx, 2), round(a.y - dy, 2)) for k, a in f.anchors.items()})
                for f, start, tick, region, (dx, dy) in zip(
                    frames, starts, ticks, regions, corners, strict=True)],
            root_motion=gameplay.root_motion(name, total, body, tuning), gameplay=play,
            feel=gameplay.feel(name, play), events=sorted(events, key=lambda e: e.frame),
            transitions=[] if frames[0].loop else [
                m.Transition(to=self.idle, condition="animation_finished")]), "sprites", "combat_data")

    def _effects(
        self, source: Source, ident: str, frames: list[FrameMetadata], starts: list[int],
        ticks: list[int],
    ) -> list[m.Event]:
        """Effects drawn for a clip become packages of their own, started by an event."""
        events = []
        kinds = dict.fromkeys(e.kind for f in frames for e in f.effects)
        for kind in kinds:
            runs: list[list[int]] = []
            for i, f in enumerate(frames):
                if any(e.kind == kind for e in f.effects):
                    if runs and runs[-1][-1] == i - 1:
                        runs[-1].append(i)
                    else:
                        runs.append([i])
            for n, run in enumerate(runs):
                vfx_id = f"{ident}_{kind}" + (f"_{n + 1}" if len(runs) > 1 else "")
                layers = []
                behind = False
                for i in run:
                    f = frames[i]
                    layer = np.zeros((f.h, f.w, 4), dtype=np.uint8)
                    for e in f.effects:
                        if e.kind == kind:
                            behind = e.behind
                            layer[e.y:e.y + e.h, e.x:e.x + e.w] = read_image(
                                safe_join(source.folder, e.image))
                    layers.append(layer)
                self._vfx(vfx_id, layers, [ticks[i] for i in run], [frames[i].pivot for i in run],
                          False, behind, False)
                events.append(m.Event(
                    frame=starts[run[0]], type="spawn_vfx", target=vfx_id, position=(0, 0)))
        return events

    def _standalone_effect(self, source: Source) -> None:
        frames = source.meta.frames
        self._vfx(frames[0].animation, [source.frame(f) for f in frames],
                  gameplay.to_ticks([f.duration_ms for f in frames]), [f.pivot for f in frames],
                  frames[0].loop, False, source.meta.style == "pixel_art")

    def _vfx(
        self, ident: str, images: list[Rgba], ticks: list[int], pivots: list[tuple[float, float]],
        loop: bool, behind: bool, pixel_art: bool,
    ) -> None:
        folder = f"vfx/{ident}"
        atlas, regions, corners = self._atlas(folder, ident, images, pixel_art, "vfx")
        self._json(f"{folder}/vfx.json", m.VFXSpec(
            stable_id=f"{self.ident}:vfx:{ident}", vfx_id=ident, duration_frames=sum(ticks), loop=loop,
            behind=behind, atlas=atlas, frames=[m.AnimationFrame(
                frame=sum(ticks[:i]), duration=t, region=r, pivot=(p[0] - dx, p[1] - dy))
                for i, (t, r, p, (dx, dy)) in enumerate(
                    zip(ticks, regions, pivots, corners, strict=True))]), "vfx")
        self.effects.append(ident)

    def _pictures(self) -> None:
        first = next(s for s in self.sources if s.meta.task != "vfx")
        calm = next(((s, f) for s in self.sources for f in s.meta.frames if f.animation == self.idle),
                    (first, first.meta.frames[0]))
        image = calm[0].frame(calm[1])
        if self.sheet:
            sheet = safe_join(self.sheet.folder, f"{self.sheet.meta.name}.png")
            self._file("references/canonical.png", sheet.read_bytes(), "model_sheet")
        else:
            self._file("references/canonical.png", png_bytes(image), "model_sheet")
        ys, xs = np.nonzero(image[..., 3])
        top, left, right = int(ys.min()), int(xs.min()), int(xs.max()) + 1
        side = max(8, (int(ys.max()) + 1 - top) // 2)
        head = calm[1].anchors.get("head")
        middle = int(head.x) if head else (left + right) // 2
        x = max(0, min(middle - side // 2, image.shape[1] - side))
        self._file("thumbnails/portrait.png", png_bytes(image[top:top + side, x:x + side]), "portrait")

    def _license(self) -> m.LicenseManifest:
        known = {e["model_id"]: e for e in load_registry()}
        entries = [m.LicenseEntry(
            subject="source_code", name="SpriteForge AI", license="Apache-2.0",
            url="https://github.com/iagoxyz01/Eden")]
        for model, terms in dict.fromkeys((s.meta.model, s.meta.model_license) for s in self.sources):
            if model == "spriteforge/procedural":
                entries.append(m.LicenseEntry(
                    subject="model_code", name=model, license="Apache-2.0",
                    note="Drawn by code. No model weights and no training data."))
                continue
            entry = known.get(model, {})
            if model == "spriteforge/fighter-kit":
                entries.append(m.LicenseEntry(
                    subject="generated_asset", name=model, license=terms,
                    url=entry.get("license_url"), note=str(entry.get("restrictions", ""))))
                continue
            entries += [
                m.LicenseEntry(subject="model_code", name="diffusers", license="Apache-2.0",
                               url="https://github.com/huggingface/diffusers"),
                m.LicenseEntry(subject="model_weights", name=model, license=terms,
                               url=entry.get("license_url"), note=str(entry.get("restrictions", ""))),
                m.LicenseEntry(subject="dataset", name=f"training data of {model}", license="unknown",
                               note="See the model card; the publisher does not license the data.")]
        if self.canon.sources:
            entries.append(m.LicenseEntry(
                subject="dataset", name="character card", license="supplied by the user",
                note="You must have the right to use the card."))
        entries.append(m.LicenseEntry(
            subject="generated_asset", name=self.ident, license="see model_weights",
            note="Made from an original description by the listed models."))
        return m.LicenseManifest(stable_id=f"{self.ident}:license", entries=entries)

    def _manifest(self) -> None:
        main = next(s.meta for s in self.sources if s.meta.task != "vfx")
        env = main.environment
        request = {k: v for k, v in main.request.items() if k != "output"}
        recipe = m.Recipe(
            pipeline_version=PIPELINE, mode=self.mode, model=main.model,
            model_revision=main.model_revision,
            model_hash="sha256:" + sha256_json([main.model, main.model_revision]),
            adapters={str(k): str(v) for k, v in (env.get("adapters") or {}).items()},
            workflow_hash="sha256:" + sha256_json([PIPELINE, request]), seed=main.seed,
            sampler=env.get("sampler"), scheduler=main.scheduler,
            steps=main.request.get("steps") or env.get("steps"), width=main.width, height=main.height,
            software={k: env[k] for k in ("spriteforge", "python", "numpy", "pillow", "torch",
                                          "diffusers", "transformers") if env.get(k)},
            hardware={k: env[k] for k in ("platform", "machine", "gpu", "cuda", "dtype")
                      if env.get(k)})
        entries = [m.FileEntry(
            path=p, sha256=sha256_bytes(d), bytes=len(d), depends_on=self.needs[p])
            for p, d in sorted(self.files.items())]
        self._json("manifest.json", m.AssetManifest(
            stable_id=f"{self.ident}:bundle", character_id=self.ident,
            content_hash="sha256:" + sha256_bytes(canonical_json(
                [[e.path, e.sha256] for e in entries]).encode()),
            character_spec_hash=identity_hash(self.canon),
            generation_hash="sha256:" + sha256_json(
                [recipe.model_dump(mode="json"), [s.meta.content_sha256 for s in self.sources]]),
            dependency_hashes=dependency_hashes(self.canon), recipe=recipe, files=entries,
            animations=sorted(self.hurtboxes), vfx=sorted(self.effects),
            source_assets=[s.meta.asset_id for s in self.sources]))


def _tracks(
    name: str, boxes: Sequence[tuple[int, int, int, int] | None], frames: list[FrameMetadata],
    starts: list[int], ticks: list[int], multi: bool = False,
) -> list[m.BoxTrack]:
    """Boxes relative to the pivot. A box that does not move makes one track."""
    out: list[m.BoxTrack] = []
    for box, f, start, length in zip(boxes, frames, starts, ticks, strict=True):
        if box is None:
            continue
        x, y = round(box[0] - f.pivot[0], 2), round(box[1] - f.pivot[1], 2)
        w, h = box[2] - box[0], box[3] - box[1]
        if w <= 0 or h <= 0:
            continue
        last = out[-1] if out else None
        if last and last.end == start and (last.x, last.y, last.w, last.h) == (x, y, w, h):
            last.end = start + length
        else:
            again = last is not None and (multi or last.end != start)
            out.append(m.BoxTrack(id=f"{name}_{len(out) + 1:02d}", start=start, end=start + length,
                                  group=last.group + again if last else 1, x=x, y=y, w=w, h=h))
    return out


def store(workspace: Workspace, bundle: Bundle, character_id: str) -> dict[str, list[str]]:
    """Write only what changed, and say what was written, kept and removed."""
    folder = safe_join(workspace.root / "bundles", check_id(character_id))
    old = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()} if (
        folder.is_dir()) else {}
    written, kept = [], []
    for path, data in bundle.files.items():
        target = safe_join(folder, path)
        if path in old and target.read_bytes() == data:
            kept.append(path)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        written.append(path)
    gone = [p for p in old if p not in bundle.files]
    for path in gone:
        old[path].unlink()
    for empty in sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True):
        if not any(empty.iterdir()):
            shutil.rmtree(empty)
    return {"written": written, "kept": kept, "removed": gone}


def stored(workspace: Workspace, character_id: str) -> Bundle:
    folder = safe_join(workspace.root / "bundles", check_id(character_id))
    if not (folder / "manifest.json").is_file():
        raise NotFound(f"character {character_id!r} has no package yet; compile it first")
    return Bundle.read(folder)
