"""The workspace on disk: artifacts/, cache/, characters/, jobs/ and logs/."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from spriteforge.domain.base import sha256_bytes
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.metadata import AssetMetadata
from spriteforge.storage.cache import ImageCache
from spriteforge.storage.images import Rgba, png_bytes, read_image
from spriteforge.storage.paths import check_id, safe_join

log = logging.getLogger("spriteforge")
Model = TypeVar("Model", bound=BaseModel)


class NotFound(LookupError):
    pass


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", "utf-8")


def _readable(kind: type[Model], paths: list[Path]) -> list[Model]:
    """Skip files written by an incompatible version, so that one cannot hide all the others."""
    out = []
    for path in paths:
        try:
            out.append(kind.model_validate_json(path.read_text("utf-8")))
        except ValidationError:
            log.warning("skipped %s: written by an incompatible version", path)
    return out


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        for name in ("artifacts", "cache", "characters", "jobs", "logs"):
            (root / name).mkdir(parents=True, exist_ok=True)
        self.cache = ImageCache(root / "cache")

    # --- characters -------------------------------------------------------------------
    def character_dir(self, character_id: str) -> Path:
        return safe_join(self.root / "characters", check_id(character_id))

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
        return _readable(CharacterSpec, found)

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

    def load_metadata(self, asset_id: str) -> AssetMetadata:
        path = self.asset_dir(asset_id) / "metadata.json"
        if not path.is_file():
            raise NotFound(f"asset {asset_id!r} does not exist")
        return AssetMetadata.model_validate_json(path.read_text("utf-8"))

    def list_assets(self) -> list[AssetMetadata]:
        found = (self.root / "artifacts").glob("*/metadata.json")
        ordered = sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
        return _readable(AssetMetadata, ordered)


