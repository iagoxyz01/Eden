"""Path rules: identifiers are validated and joined paths can never leave their root."""

from __future__ import annotations

import re
from pathlib import Path

_ID = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,95}$")
_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*(\.[A-Za-z0-9_\-]+)*$")


class UnsafePath(ValueError):
    pass


def check_id(value: str) -> str:
    if not _ID.match(value):
        raise UnsafePath(f"invalid identifier: {value!r}")
    return value


def safe_join(root: Path, *parts: str) -> Path:
    for part in parts:
        for piece in part.split("/"):
            if not _FILE.match(piece):
                raise UnsafePath(f"invalid path segment: {piece!r}")
    base = root.resolve()
    target = base.joinpath(*parts).resolve()
    if not target.is_relative_to(base):
        raise UnsafePath("path escapes its root folder")
    return target
