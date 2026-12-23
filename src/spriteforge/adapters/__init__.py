"""Adapters turn a character bundle into the files of one engine.

To add an engine, write one module with a subclass of ``Adapter`` and list it in ``ADAPTERS``.
An adapter reads only the ``Bundle``: no generator, no model, no workspace. The command
``spriteforge asset export`` and the route ``GET /v1/characters/{id}/export/{adapter}`` find it here.
"""

from __future__ import annotations

from spriteforge.adapters.adam import AdamAdapter
from spriteforge.adapters.base import Adapter
from spriteforge.adapters.generic import GenericAdapter
from spriteforge.adapters.godot import GodotAdapter
from spriteforge.adapters.unity import UnityAdapter

ADAPTERS: dict[str, Adapter] = {
    a.name: a for a in (GenericAdapter(), GodotAdapter(), UnityAdapter(), AdamAdapter())}


def get_adapter(name: str) -> Adapter:
    if name not in ADAPTERS:
        raise KeyError(f"unknown adapter {name!r}; use one of {', '.join(ADAPTERS)}")
    return ADAPTERS[name]
