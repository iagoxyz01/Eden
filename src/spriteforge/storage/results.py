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
from spriteforge.storage.artifacts import NotFound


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
        if request.task == "fighter":  # it makes its own character from the request
            if backend == "auto":
                painter = create_backend("anime", self.forge.settings)
                backend = "anime" if painter.availability()[0] else "kit"
        elif request.character_id:
            spec = workspace.load_character(request.character_id).model_dump(
                mode="json", exclude={"version"})
        return sha256_json({"build": build_id(), "request": request.model_dump(mode="json"),
                            "backend": backend, "spec": spec})

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.txt"

    def get(self, key: str, request: GenerationRequest) -> str | None:
        """The asset made before, set as the newest of its character. None: it has to be drawn."""
        path = self._path(key)
        if not path.is_file():
            return None
        asset_id = path.read_text("utf-8")
        workspace = self.forge.workspace
        try:
            workspace.load_metadata(asset_id)
        except (NotFound, ValueError):  # deleted, or written by another version
            return None
        folder = workspace.asset_dir(asset_id)
        if request.task == "fighter":  # the character has to match the sheet that is in use
            spec = CharacterSpec.model_validate_json((folder / "character.json").read_text("utf-8"))
            workspace.save_character(spec)
        os.utime(folder / "metadata.json")
        return asset_id

    def put(self, key: str, asset_id: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(asset_id, "utf-8")
