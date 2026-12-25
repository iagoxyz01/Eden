"""Private render state for a queued job. Only successful jobs publish their drawings."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from spriteforge.domain.base import SpecModel
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.storage.artifacts import Workspace
from spriteforge.storage.paths import check_id


class RenderPlan(SpecModel):
    """Persisted with the job for retry, never included in API responses."""

    revision: int | None = None
    character: CharacterSpec | None = None
    recipe: dict[str, Any] | None = None


class RenderWorkspace(Workspace):
    """Share finished assets and references, but stage one character and one new asset."""

    def __init__(self, base: Workspace, plan: RenderPlan) -> None:
        self.root = base.root
        self.cache = base.cache
        self.plan = plan
        self._base = base
        self._pending: tempfile.TemporaryDirectory[str] | None = None
        self._saved = False

    def load_character(self, character_id: str) -> CharacterSpec:
        if self.plan.character is None:
            self.plan.character = self._base.load_character(character_id)
        if self.plan.character.id != character_id:
            raise ValueError("a configuração pertence a outro personagem")
        return self.plan.character.model_copy(deep=True)

    def character_exists(self, character_id: str) -> bool:
        if self.plan.character is not None:
            return self.plan.character.id == character_id
        return self._base.character_exists(character_id)

    def save_character(self, spec: CharacterSpec) -> None:
        self.plan.character = spec.model_copy(deep=True)
        self._saved = True

    def save_recipe(self, character_id: str, recipe: dict[str, Any]) -> None:
        self.plan.recipe = recipe

    def output_dir(self, asset_id: str) -> Path:
        if self._pending is None:
            self._pending = tempfile.TemporaryDirectory(
                prefix="render-", dir=self.root / "cache", ignore_cleanup_errors=True)
        return Path(self._pending.name) / check_id(asset_id)

    def align_version(self) -> None:
        """Two requests may have been prepared against the same starting version."""
        spec = self.plan.character
        if spec is not None and self.plan.recipe is not None and self._base.character_exists(spec.id):
            live = self._base.load_character(spec.id)
            same = live.model_dump(exclude={"version"}) == spec.model_dump(exclude={"version"})
            spec.version = live.version if same else live.version + 1

    def _save_config(self, rollback: ExitStack, cleanup: ExitStack) -> None:
        spec = self.plan.character
        if spec is None or (self.plan.recipe is None and not self._saved):
            return
        folder = self._base.character_dir(spec.id)
        files = [folder / "spec.json", folder / "versions" / f"v{spec.version}.json"]
        if self.plan.recipe is not None:
            files.append(folder / "render.json")
        backup = Path(cleanup.enter_context(tempfile.TemporaryDirectory(
            dir=self.root / "cache", ignore_cleanup_errors=True)))
        for path in files:
            if path.exists():
                saved = backup / path.name
                shutil.copy2(path, saved)
                rollback.callback(saved.replace, path)
            else:
                rollback.callback(path.unlink, missing_ok=True)
        self._base.save_character(spec)
        if self.plan.recipe is not None:
            self._base.save_recipe(spec.id, self.plan.recipe)

    def publish(self, asset_id: str) -> None:
        target = self._base.asset_dir(asset_id)
        # Restore both character files and the old asset if a write or rename fails.
        with ExitStack() as cleanup, ExitStack() as undo:
            self._save_config(undo, cleanup)
            if self._pending is None:
                os.utime(target / "metadata.json")  # cache hit, only now make it newest
            else:
                old = Path(self._pending.name) / "previous"
                if target.exists():
                    target.rename(old)
                    undo.callback(old.rename, target)
                self.output_dir(asset_id).rename(target)
            undo.pop_all()

    def close(self) -> None:
        if self._pending is not None:
            self._pending.cleanup()
