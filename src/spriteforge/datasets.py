"""Dataset manifest rules. Nothing without an approved licence enters a training set."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError

from spriteforge.domain.base import SAFE_ID, SpecModel
from spriteforge.storage.paths import UnsafePath, safe_join

LICENSE_ALLOWLIST = {"CC0-1.0", "CC-BY-4.0", "Apache-2.0", "MIT", "commissioned", "own-work"}


class DatasetEntry(SpecModel):
    asset_id: str = Field(pattern=SAFE_ID)
    file: str = Field(description="Path relative to the manifest")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source: str = Field(min_length=1)
    source_url: str = ""
    author: str = Field(min_length=1)
    license: str = Field(min_length=1)
    license_url: str = ""
    attribution: str = ""
    commercial_use: bool
    derivatives: bool
    training_allowed: bool
    review_status: Literal["pending", "approved", "rejected"]
    obtained_on: str = ""
    notes: str = ""


def check_manifest(path: Path, strict: bool = True) -> tuple[list[DatasetEntry], list[str]]:
    """Return the entries and every problem found. An empty problem list means it may be used."""
    entries: list[DatasetEntry] = []
    problems: list[str] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = DatasetEntry.model_validate(json.loads(line))
        except (ValidationError, json.JSONDecodeError) as error:
            problems.append(f"line {number}: {str(error).splitlines()[0]}")
            continue
        where = f"line {number} ({entry.asset_id})"
        if entry.asset_id in seen:
            problems.append(f"{where}: duplicated asset_id")
        seen.add(entry.asset_id)
        try:
            file = safe_join(path.parent, entry.file)
            if not file.is_file():
                problems.append(f"{where}: file not found")
            elif hashlib.sha256(file.read_bytes()).hexdigest() != entry.sha256:
                problems.append(f"{where}: SHA-256 does not match")
        except UnsafePath as error:
            problems.append(f"{where}: {error}")
        if strict:
            if entry.review_status != "approved":
                problems.append(f"{where}: review_status is {entry.review_status}")
            if entry.license not in LICENSE_ALLOWLIST:
                problems.append(f"{where}: licence {entry.license!r} is not in the allowlist")
            if not (entry.commercial_use and entry.derivatives and entry.training_allowed):
                problems.append(f"{where}: commercial use, derivatives and training must be allowed")
            if entry.license == "CC-BY-4.0" and not entry.attribution:
                problems.append(f"{where}: CC-BY needs an attribution text")
        entries.append(entry)
    return entries, problems
