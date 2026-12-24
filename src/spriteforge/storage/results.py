"""Remember which asset answered a request, so that asking again does not draw again."""

from __future__ import annotations

import functools
import os
from pathlib import Path

import spriteforge
from spriteforge.backends.registry import create_backend
from spriteforge.domain.base import sha256_json
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.engine import SpriteForge
from spriteforge.storage.artifacts import NotFound, write_text_atomic
from spriteforge.storage.paths import safe_join


@functools.cache
def build_id() -> str:
    """Changes whenever the program or its drawings are updated, even with the same version number."""
    root = Path(spriteforge.__file__).parent
    return sha256_json([
        [p.relative_to(root).as_posix(), p.stat().st_size, p.stat().st_mtime_ns]
        for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts])


class ResultCache:
    def __init__(self, forge: SpriteForge) -> None:
        self.forge = forge
        self.root = forge.workspace.root / "cache" / "requests"

    def key(self, request: GenerationRequest) -> str:
        """Everything that decides the pixels. Take it before generating: that may edit the spec."""
        workspace, spec, backend = self.forge.workspace, None, request.backend
        model = revision = None
        if request.task == "fighter":  # it makes its own character from the request
            if backend == "auto":
                painter = create_backend("anime", self.forge.settings)
                backend = "anime" if painter.availability()[0] else "kit"
        elif request.character_id:
            saved = workspace.load_character(request.character_id)
            spec = saved.model_dump(mode="json", exclude={"version"})
            if backend == "auto":
                backend, model, revision = saved.backend, saved.model_id, saved.model_revision
        chosen = create_backend(backend, self.forge.settings, model, revision)
        return sha256_json({"build": build_id(), "request": request.model_dump(mode="json"),
                            "backend": [chosen.name, chosen.model_id, chosen.revision], "spec": spec})

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.txt"

    def get(self, key: str, request: GenerationRequest) -> str | None:
        """The asset made before, set as the newest of its character. None: it has to be drawn."""
        path = self._path(key)
        if not path.is_file():
            return None
        workspace = self.forge.workspace
        try:
            asset_id = path.read_text("utf-8")
            meta = workspace.load_metadata(asset_id)
            folder = workspace.asset_dir(asset_id)
            task = "character_animation" if request.task == "fighter" else request.task
            if (not meta.frames or meta.asset_id != asset_id or meta.task != task
                    or (request.character_id and meta.character_id != request.character_id)):
                return None
            expected = [f"frames/{frame.name}.png" for frame in meta.frames]
            expected += [effect.image for frame in meta.frames for effect in frame.effects]
            if request.output.spritesheet:
                expected.append(f"{meta.name}.png")
                if request.output.atlas_json:
                    expected.append(f"{meta.name}.json")
                if request.output.unity:
                    expected.append(f"{meta.name}.unity.json")
            if meta.character_id:
                expected.append("character.json")
            for relative in expected:
                file = safe_join(folder, relative)
                if not file.is_file() or file.stat().st_size == 0:
                    return None
            spec = None
            if meta.character_id:
                spec = CharacterSpec.model_validate_json((folder / "character.json").read_text("utf-8"))
                if spec.id != meta.character_id or spec.identity_hash() != meta.character_hash:
                    return None
            if request.task == "fighter" and spec:  # the character must match the sheet in use
                if workspace.character_exists(spec.id):
                    current = workspace.load_character(spec.id)
                    if current.model_dump(exclude={"version"}) != spec.model_dump(exclude={"version"}):
                        spec.version = max(current.version + 1, spec.version)
                        workspace.save_character(spec)
                else:
                    workspace.save_character(spec)
            os.utime(folder / "metadata.json")
            return asset_id
        except (NotFound, OSError, ValueError):  # missing, incomplete or incompatible: draw again
            return None

    def put(self, key: str, asset_id: str) -> None:
        write_text_atomic(self._path(key), asset_id)
