"""JSON Schema (2020-12) of every contract, and validation of documents against them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import ValidationError

from spriteforge.contracts import models as m
from spriteforge.storage.artifacts import write_json

CONTRACTS: dict[str, type[m.Contract]] = {
    "character-spec": m.CharacterSpec,
    "visual-identity-spec": m.VisualIdentitySpec,
    "combat-spec": m.CombatSpec,
    "character-spec-supplement": m.CharacterSpecSupplement,
    "animation-spec": m.AnimationSpec,
    "vfx-spec": m.VFXSpec,
    "atlas-manifest": m.AtlasManifest,
    "asset-manifest": m.AssetManifest,
    "license-manifest": m.LicenseManifest,
    "state-machine": m.StateMachine,
    "box-sheet": m.BoxSheet,
}


class IncompatibleVersion(ValueError):
    pass


def json_schema(name: str) -> dict[str, Any]:
    if name not in CONTRACTS:
        raise KeyError(f"unknown contract {name!r}; use one of {', '.join(CONTRACTS)}")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"spriteforge:{name}:{m.VERSION}",
        **CONTRACTS[name].model_json_schema(),
    }


def write_schemas(folder: Path) -> list[Path]:
    paths = []
    for name in CONTRACTS:
        path = folder / f"{name}.schema.json"
        write_json(path, json_schema(name))
        paths.append(path)
    return paths


def load(name: str, document: dict[str, Any]) -> m.Contract:
    """Read a document. Another major version is refused with a clear message."""
    version = str(document.get("schema_version", ""))
    if version.split(".")[0] != m.VERSION.split(".")[0]:
        raise IncompatibleVersion(f"{name} has version {version or 'none'}; this reads {m.VERSION}")
    return CONTRACTS[name].model_validate({**document, "schema_version": m.VERSION})


def problems(name: str, document: dict[str, Any]) -> list[str]:
    try:
        load(name, document)
    except ValidationError as error:
        return [f"{'.'.join(map(str, e['loc'])) or name}: {e['msg']}" for e in error.errors()]
    except IncompatibleVersion as error:
        return [str(error)]
    return []
