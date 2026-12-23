"""What depends on what, so that a change redoes only what it touches."""

from __future__ import annotations

from collections.abc import Iterable

from spriteforge.contracts.models import CharacterSpec
from spriteforge.domain.base import sha256_json

LOOK = ("species", "hair", "face", "skin", "eyes", "outfit", "headgear", "accessories", "weapon",
        "off_hand", "body_type", "height_heads", "palette", "gender_presentation", "age_range",
        "archetype")
# part of the package -> the attributes and parts it is made from
GRAPH: dict[str, tuple[str, ...]] = {
    "model_sheet": LOOK,
    "sprites": ("model_sheet",),
    "portrait": ("model_sheet",),
    "thumbnails": ("portrait",),
    "hurtboxes": ("body_type", "height_heads", "sprites"),
    "hitboxes": ("weapon", "body_type", "height_heads", "sprites"),
    "vfx": ("powers",),
    "combat_data": ("combat_style", "moves", "abilities"),
    "state_machine": ("moves",),
    "audio_hooks": ("personality",),
    "identity_card": ("name", "personality", "origin"),
}


def affected(changed: Iterable[str]) -> list[str]:
    """Every part that must be redone when these attributes or parts change."""
    dirty = set(changed)
    out: list[str] = []
    for part, needs in GRAPH.items():  # the graph is written in dependency order
        if dirty.intersection(needs):
            dirty.add(part)
            out.append(part)
    return out


def dependency_hashes(spec: CharacterSpec) -> dict[str, str]:
    values = {k: v.value for k, v in spec.attributes().items()}
    if "palette" not in values:
        values["palette"] = list(spec.visual.palette)
    hashes: dict[str, str] = {}
    for part, needs in GRAPH.items():
        hashes[part] = "sha256:" + sha256_json(
            {n: hashes[n] if n in GRAPH else values.get(n) for n in needs})
    return hashes


def changes(old: CharacterSpec, new: CharacterSpec) -> dict[str, list[str]]:
    """Which attributes differ, what they invalidate, and what can be kept."""
    before = {k: v.value for k, v in old.attributes().items()}
    after = {k: v.value for k, v in new.attributes().items()}
    changed = sorted(k for k in {*before, *after} if before.get(k) != after.get(k))
    if old.visual.palette != new.visual.palette:
        changed.append("palette")
    redo = affected(changed)
    return {"changed": changed, "invalidate": redo, "preserve": [p for p in GRAPH if p not in redo]}
