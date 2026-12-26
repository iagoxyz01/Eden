"""Looping motion for objects: a coin that spins, a flag in the wind, a flame, a gem that floats."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from spriteforge.domain.prompt import normalise
from spriteforge.render.raster import Prim, Scene, rot_y, vec

FRAMES = 8
FRAME_MS = 90
_WORDS = re.compile(r"\banimad[oa]s?\b|\banimated\b|\bgirando\b|\bspinning\b|\bflutuando\b|\bfloating\b"
                    r"|\btremulando\b|\bwaving\b|\bpulsando\b|\bqueimando\b|\bburning\b")

Move = Callable[[Prim, float], None]  # changes a copied primitive for a moment of the loop, 0 to 1


def is_animated(prompt: str) -> bool:
    return bool(_WORDS.search(normalise(prompt)))


def _wave(t: float, shift: float = 0.0) -> float:
    return float(np.sin(2 * np.pi * (t + shift)))


def _spin(p: Prim, t: float) -> None:
    turn = rot_y(360 * t)
    p.center, p.rot = turn @ p.center, turn @ p.rot


def _flip(p: Prim, t: float) -> None:
    """Half a turn, from edge to edge, so the marked face of a coin always shows."""
    turn = rot_y((180 * t + 90) % 180 - 90 + 22)  # the still coin is turned 22 degrees
    p.center, p.rot = turn @ p.center, turn @ p.rot


def _float(p: Prim, t: float) -> None:
    p.center = p.center + vec(0, 0.045 * _wave(t), 0)


def _pulse(p: Prim, t: float) -> None:
    """Two quick beats and a rest."""
    size = 1 + 0.13 * float(np.interp(t, (0, 0.12, 0.25, 0.37, 0.6), (0, 0.8, 0.2, 1, 0)))
    middle = vec(0, 0.38, 0)
    p.center, p.radii = middle + (p.center - middle) * size, p.radii * size


def _wind(p: Prim, t: float) -> None:
    if p.layer != "cloth":
        return
    along = float(p.center[0]) + 0.15  # the cloth is tied at the pole
    p.center = p.center + along * vec(
        0, 0.13 * _wave(t, -1.6 * along), 0.08 * _wave(t, -2 * along))
    p.rot = rot_y(28 * _wave(t, -1.6 * along)) @ p.rot


def _burn(p: Prim, t: float) -> None:
    if p.layer != "fire":
        return
    rise = max(0.0, float(p.center[1]) - 0.2)
    beat = float(p.center[0]) * 2  # flames side by side do not move together
    p.center = p.center + vec(0.16 * rise * _wave(t, -rise - beat), 0.10 * rise * _wave(t * 2, beat), 0)
    p.radii = p.radii * vec(1 + 0.14 * _wave(t * 2, -rise * 2), 1, 1)


_MOVES: dict[str, Move] = {
    "coin": _flip, "trophy": _spin, "key": _spin, "gem": _spin, "asteroid": _spin,
    "heart": _pulse, "flag": _wind, "torch": _burn, "campfire": _burn}


def loop(scene: Scene, kind: str | None, frames: int) -> list[Scene]:
    """The object over one loop. Kinds with no motion of their own float up and down."""
    move = _MOVES.get(kind or "", _float)
    made = []
    for i in range(frames):
        prims = [replace(p) for p in scene.prims]
        for p in prims:
            move(p, i / frames)
        made.append(Scene(prims))
    return made
