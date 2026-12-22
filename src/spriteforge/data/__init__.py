"""Access to JSON files kept at the repository root and bundled into the wheel."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any


def read_json(name: str, override: Path | None = None) -> Any:
    """Read ``override``, else the bundled copy, else the file in a source checkout."""
    if override is not None:
        return json.loads(override.read_text("utf-8"))
    bundled = resources.files(__package__) / Path(name).name
    if bundled.is_file():
        return json.loads(bundled.read_text("utf-8"))
    return json.loads((Path(__file__).resolve().parents[3] / name).read_text("utf-8"))
