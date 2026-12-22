"""Shared model base, canonical JSON and stable hashing."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any

from pydantic import BaseModel, ConfigDict

SAFE_ID = r"^[a-z0-9][a-z0-9_\-]{0,63}$"


class SpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def canonical_json(value: Any) -> str:
    """Serialise with sorted keys and no whitespace so equal values hash equally."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def slugify(text: str, fallback: str = "asset") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", strip_accents(text).lower()).strip("_")
    return slug[:48].strip("_") or fallback
