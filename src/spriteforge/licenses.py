"""Model licence registry."""

from __future__ import annotations

from typing import Any

from spriteforge.data import read_json


class LicenseError(RuntimeError):
    """The licence of a model is unknown or not allowed in strict mode."""


def load_registry() -> list[dict[str, Any]]:
    raw = read_json("MODEL_LICENSES.json")
    allowed = set(raw["recognized_statuses"])
    seen: set[str] = set()
    for entry in raw["models"]:
        missing = {"model_id", "backend", "role", "license", "license_url", "license_status",
                   "commercial_use"} - entry.keys()
        if missing:
            raise LicenseError(f"{entry.get('model_id')}: missing {sorted(missing)}")
        if entry["license_status"] not in allowed:
            raise LicenseError(f"{entry['model_id']}: unknown status {entry['license_status']}")
        if entry["model_id"] in seen:
            raise LicenseError(f"{entry['model_id']}: duplicated")
        seen.add(entry["model_id"])
    return list(raw["models"])


def check_license(model_id: str, strict: bool = True) -> dict[str, Any]:
    """Return the registry entry, or refuse the model when ``strict`` is on."""
    entry = next((m for m in load_registry() if m["model_id"] == model_id), None)
    if entry is None:
        if strict:
            raise LicenseError(
                f"{model_id} is not in MODEL_LICENSES.json. Add an entry for it, or turn strict "
                "licence mode off.")
        return {"model_id": model_id, "license": "unknown", "license_status": "unverified"}
    if strict and entry["license_status"] != "approved":
        raise LicenseError(
            f"{model_id} has licence status '{entry['license_status']}' ({entry['license']}) and "
            "is refused in strict licence mode.")
    return entry
