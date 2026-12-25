"""The workspace on disk: artifacts/, cache/, characters/, jobs/, logs/ and trash/."""

from __future__ import annotations

import io
import json
import logging
import shutil
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from spriteforge.domain.base import sha256_bytes
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.metadata import AssetMetadata
from spriteforge.storage.cache import ImageCache
from spriteforge.storage.images import Rgba, png_bytes, read_image
from spriteforge.storage.paths import check_id, safe_join

log = logging.getLogger("spriteforge")
PACKAGE_TYPES = {".png", ".gif", ".json", ".tres", ".tscn"}
Model = TypeVar("Model", bound=BaseModel)


class NotFound(LookupError):
    pass


def write_text_atomic(path: Path, content: str) -> None:
    """Publish a complete file, so readers cannot observe half-written JSON or cache keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    write_text_atomic(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _readable(kind: type[Model], paths: list[Path]) -> Iterator[Model]:
    """Skip files written by an incompatible version, so that one cannot hide all the others."""
    for path in paths:
        try:
            yield kind.model_validate_json(path.read_text("utf-8"))
        except (OSError, ValueError):
            log.warning("skipped unreadable or incompatible metadata: %s", path)


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        for name in ("artifacts", "cache", "characters", "jobs", "logs", "trash/artifacts",
                     "trash/characters", "bundles", "trash/bundles", "library",
                     "trash/library"):
            (root / name).mkdir(parents=True, exist_ok=True)
        self.cache = ImageCache(root / "cache")

    # --- characters -------------------------------------------------------------------
    def character_dir(self, character_id: str) -> Path:
        return safe_join(self.root / "characters", check_id(character_id))

    def save_recipe(self, character_id: str, recipe: dict[str, Any]) -> None:
        path = self.character_dir(character_id) / "render.json"
        if not path.exists() or json.loads(path.read_text("utf-8")) != recipe:
            write_json(path, recipe)

    def save_character(self, spec: CharacterSpec) -> None:
        folder = self.character_dir(spec.id)
        write_json(folder / "spec.json", spec.model_dump(mode="json"))
        write_json(folder / "versions" / f"v{spec.version}.json", spec.model_dump(mode="json"))

    def load_character(self, character_id: str) -> CharacterSpec:
        path = self.character_dir(character_id) / "spec.json"
        if not path.is_file():
            raise NotFound(f"character {character_id!r} does not exist")
        return CharacterSpec.model_validate_json(path.read_text("utf-8"))

    def character_exists(self, character_id: str) -> bool:
        return (self.character_dir(character_id) / "spec.json").is_file()

    def list_characters(self) -> list[CharacterSpec]:
        found = sorted((self.root / "characters").glob("*/spec.json"))
        return list(_readable(CharacterSpec, found))

    def add_reference(self, character_id: str, image: Rgba) -> str:
        data = png_bytes(image)
        digest = sha256_bytes(data)
        path = self.character_dir(character_id) / "references" / f"{digest}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return digest

    def load_references(self, spec: CharacterSpec) -> list[Rgba]:
        folder = self.character_dir(spec.id) / "references"
        images = []
        for digest in spec.reference_hashes:
            path = folder / f"{digest}.png"
            if not path.is_file() or sha256_bytes(path.read_bytes()) != digest:
                raise NotFound(f"reference {digest[:12]} of {spec.id!r} is missing or was changed")
            images.append(read_image(path))
        return images

    # --- assets -----------------------------------------------------------------------
    def asset_dir(self, asset_id: str) -> Path:
        return safe_join(self.root / "artifacts", check_id(asset_id))

    def output_dir(self, asset_id: str) -> Path:
        return self.asset_dir(asset_id)

    def load_metadata(self, asset_id: str) -> AssetMetadata:
        path = self.asset_dir(asset_id) / "metadata.json"
        if not path.is_file():
            raise NotFound(f"asset {asset_id!r} does not exist")
        return AssetMetadata.model_validate_json(path.read_text("utf-8"))

    def iter_assets(self) -> Iterator[AssetMetadata]:
        """Visit newest first, parsing only as many entries as the caller needs."""
        found = []
        for path in (self.root / "artifacts").glob("*/metadata.json"):
            try:
                found.append((path.stat().st_mtime_ns, path))
            except OSError:  # removed between listing and stat
                continue
        yield from _readable(AssetMetadata, [path for _, path in sorted(found, reverse=True)])

    def list_assets(self) -> list[AssetMetadata]:
        return list(self.iter_assets())

    def import_zip(self, data: bytes, max_bytes: int = 300 * 2**20) -> str:
        """Add an asset from the .zip that the studio downloads. Returns its id."""
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = [e for e in archive.infolist() if not e.is_dir()]
            if sum(e.file_size for e in entries) > max_bytes or len(entries) > 5000:
                raise ValueError("the package is too large")
            found = [e.filename for e in entries if e.filename.split("/")[1:] == ["metadata.json"]]
            if len(found) != 1:
                raise ValueError("this .zip is not a SpriteForge package")
            meta = AssetMetadata.model_validate_json(archive.read(found[0]))
            folder, prefix = self.asset_dir(meta.asset_id), found[0].rpartition("/")[0] + "/"
            spec = None
            if meta.character_id:
                spec = CharacterSpec.model_validate_json(archive.read(prefix + "character.json"))
            if folder.exists():
                return meta.asset_id
            targets = [(e, safe_join(folder, e.filename.removeprefix(prefix))) for e in entries]
            if any(t.suffix.lower() not in PACKAGE_TYPES for _, t in targets):
                raise ValueError("the package has a file type that is not allowed")
            for entry, target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))
        if spec and not self.character_exists(spec.id):
            self.save_character(spec)
        return meta.asset_id

    # --- deleting ---------------------------------------------------------------------
    def _move(self, kind: str, ident: str, *, restore: bool = False) -> bool:
        live = safe_join(self.root / kind, check_id(ident))
        binned = safe_join(self.root / "trash" / kind, check_id(ident))
        source, target = (binned, live) if restore else (live, binned)
        if not source.is_dir():
            return False
        if target.exists():
            if restore:  # something new took the name: keep it
                return False
            shutil.rmtree(target)
        shutil.move(source, target)
        return True

    def delete_asset(self, asset_id: str) -> None:
        """Move an asset to the trash, and its character too when nothing else uses it."""
        character = self.load_metadata(asset_id).character_id
        self._move("artifacts", asset_id)
        used = any(a.character_id == character for a in self.list_assets())
        if character and not used and not self._has_canon(character):
            self._move("characters", character)

    def _has_canon(self, character_id: str) -> bool:
        """A reviewed character is work of its own and stays when its last sprite goes."""
        return (self.character_dir(character_id) / "canon.json").is_file()

    def delete_character(self, character_id: str) -> int:
        """Move a character and everything made from it to the trash."""
        if not self._has_canon(character_id):
            self.load_character(character_id)
        mine = [a.asset_id for a in self.list_assets() if a.character_id == character_id]
        for asset_id in mine:
            self._move("artifacts", asset_id)
        self._move("characters", character_id)
        self._move("bundles", character_id)
        return len(mine)

    def restore_asset(self, asset_id: str) -> None:
        if not self._move("artifacts", asset_id, restore=True):
            raise NotFound(f"asset {asset_id!r} is not in the trash")
        character = self.load_metadata(asset_id).character_id
        if character:
            self._move("characters", character, restore=True)

    def empty_trash(self) -> int:
        """Remove for good. Returns how many assets were removed."""
        count = 0
        for kind in ("artifacts", "characters", "bundles", "library"):
            for folder in (self.root / "trash" / kind).iterdir():
                count += kind == "artifacts"
                shutil.rmtree(folder)
        return count


