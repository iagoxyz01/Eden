"""Every package that was compiled for a character, by number.

    characters/<id>/packages/1.json          what version 1 holds: path -> hash
    characters/<id>/packages/blobs/ab/ab12…  the content, stored once however many versions use it

A version never changes. The same content keeps the number that it already had, so an engine can
compare numbers to know if there is something to import.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from pydantic import Field

from spriteforge.compiler.bundle import Bundle
from spriteforge.contracts.models import AssetManifest, now
from spriteforge.domain.base import SpecModel, sha256_bytes
from spriteforge.storage.artifacts import NotFound, write_json

KEEP = 20  # older versions are dropped


class PackageVersion(SpecModel):
    version: int = Field(ge=1)
    content_hash: str
    created_at: datetime = Field(default_factory=now)
    revision: int = Field(default=1, description="Revision of the character that was compiled")
    animations: int = 0
    files: dict[str, str] = Field(description="Path inside the package -> SHA-256")


class Versions:
    def __init__(self, character_dir: Path) -> None:
        self.folder = character_dir / "packages"

    def all(self) -> list[PackageVersion]:
        """Newest first."""
        found = [PackageVersion.model_validate_json(p.read_text("utf-8"))
                 for p in self.folder.glob("*.json")]
        return sorted(found, key=lambda v: v.version, reverse=True)

    def get(self, number: int) -> PackageVersion:
        path = self.folder / f"{int(number)}.json"
        if not path.is_file():
            raise NotFound(f"version {number} of this package does not exist")
        return PackageVersion.model_validate_json(path.read_text("utf-8"))

    def _blob(self, digest: str) -> Path:
        return self.folder / "blobs" / digest[:2] / digest

    def record(self, bundle: Bundle, revision: int) -> PackageVersion:
        """Give the package its number, write that into its manifest and keep a copy."""
        manifest = bundle.manifest
        known = self.all()
        for old in known:
            if old.content_hash == manifest.content_hash:
                _number(bundle, manifest, old.version)
                return old
        number = known[0].version + 1 if known else 1
        _number(bundle, manifest, number)
        files = {}
        for path, data in bundle.files.items():
            digest = files[path] = sha256_bytes(data)
            blob = self._blob(digest)
            if not blob.is_file():
                blob.parent.mkdir(parents=True, exist_ok=True)
                partial = blob.with_suffix(".tmp")
                partial.write_bytes(data)
                os.replace(partial, blob)
        made = PackageVersion(
            version=number, content_hash=manifest.content_hash, revision=revision,
            animations=len(manifest.animations), files=files)
        write_json(self.folder / f"{number}.json", made.model_dump(mode="json"))
        self._prune([made, *known])
        return made

    def _prune(self, known: list[PackageVersion]) -> None:
        if len(known) <= KEEP:
            return
        for old in known[KEEP:]:
            (self.folder / f"{old.version}.json").unlink()
        used = {digest for v in known[:KEEP] for digest in v.files.values()}
        for blob in (self.folder / "blobs").glob("*/*"):
            if blob.name not in used:
                blob.unlink()

    def read(self, number: int) -> Bundle:
        files = {}
        for path, digest in self.get(number).files.items():
            blob = self._blob(digest)
            data = blob.read_bytes() if blob.is_file() else b""
            if sha256_bytes(data) != digest:
                raise ValueError(f"version {number}: {path} is missing or was changed on disk")
            files[path] = data
        return Bundle(files)


def _number(bundle: Bundle, manifest: AssetManifest, number: int) -> None:
    text = json.dumps(manifest.model_copy(update={"bundle_version": number}).model_dump(mode="json"),
                      indent=1, ensure_ascii=False)
    bundle.files["manifest.json"] = text.encode()
