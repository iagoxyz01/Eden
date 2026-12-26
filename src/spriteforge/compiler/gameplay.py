"""Default combat data for every clip, and the changes that a designer makes to it.

The numbers are starting points for a designer, not a balanced game.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pydantic import Field, model_validator

from spriteforge.contracts.models import FPS, BoxTrack, Feel, Gameplay, Window
from spriteforge.domain.base import SpecModel
from spriteforge.fighter import arms, books, clips

# Clip names of this project -> names that any fighting game knows.
ROLES = {
    "fight_idle": "idle", "fight_forward": "walk_forward", "fight_back": "walk_backward",
    "fight_dash": "dash_forward", "fight_backdash": "dash_backward", "fight_crouch": "crouch",
    "fight_crouch_idle": "crouch_idle", "fight_jump": "jump_up", "fight_jump_forward": "jump_forward",
    "fight_jump_back": "jump_backward", "fight_land": "land", "block_high": "stand_block",
    "block_low": "crouch_block", "air_punch": "air_attack", "special_projectile": "special_01",
    "special_uppercut": "special_02", "special_spin_kick": "special_03", "super_beam": "ultimate",
    "hit_high": "hit_light", "hit_air": "launch", "lying": "grounded", "get_up": "recovery",
    "ko": "defeat", "defeat": "time_over",
    "walk": "walk_forward", "attack": "medium_punch", "hurt": "hit_light",
    "death": "defeat",
}
# Speed in body heights per second while the clip plays.
SPEED = {
    "fight_forward": 0.95, "fight_back": -0.85, "fight_dash": 3.4, "fight_backdash": -2.8, "walk": 0.8,
    "run": 1.8, "dash": 3.6, "roll": 2.2, "slide": 2.6, "special_rush": 3.2, "special_spin_kick": 1.9,
    "special_uppercut": 0.6, "thrust": 0.9, "heavy_punch": 0.4, "knockdown": -1.1, "ko": -1.0,
    "thrown": -1.6, "super_combo": 0.7,
    "hit_heavy": -0.7, "tech_roll": 1.8, "fight_jump_forward": 1.15, "fight_jump_back": -1.15,
    **clips.TRAVEL, **arms.TRAVEL, **books.TRAVEL,
}
HOP = {"fight_jump": 0.62, "fight_jump_forward": 0.62, "fight_jump_back": 0.62, "jump": 0.62,
       "special_uppercut": 0.75, "special_spin_kick": 0.2, **clips.LEAP, **books.LEAP}
_HEAVY = re.compile(r"heavy|uppercut|special|super|sweep|smash|combo_3|spin|axe|throw|slam|hammer|"
                    r"stomp|clap|quake|leaping|reap|torpedo|charge|pounce|flip|knee|rush|roll|hundred|dance|wheel")
# Every drawing of these that hits is a hit of its own.
MULTI = re.compile(r"barrage|spin|beam|flurry|super_combo|hundred|rush_combo|double_kick")
_LIGHT = re.compile(r"light|jab")
_CANCELS = ["special_projectile", "special_uppercut", "special_spin_kick", "special_rush"]


class Tuning(SpecModel):
    """What the combat editor stores for one animation. Empty fields keep the default."""

    ticks: list[int] | None = Field(default=None, max_length=256, description="Length of each drawing")
    damage: float | None = Field(default=None, ge=0, le=1000)
    hitstop_frames: int | None = Field(default=None, ge=0, le=60)
    cancel_windows: list[Window] | None = None
    speed: float | None = Field(default=None, ge=-10, le=10, description="Body heights per second")
    hitboxes: list[BoxTrack] | None = Field(default=None, max_length=32)
    hurtboxes: list[BoxTrack] | None = Field(default=None, max_length=32)

    @model_validator(mode="after")
    def _positive(self) -> Tuning:
        if self.ticks and min(self.ticks) < 1:
            raise ValueError("every drawing needs at least one tick")
        for track in [*(self.hitboxes or []), *(self.hurtboxes or [])]:
            if track.end <= track.start:
                raise ValueError(f"box {track.id} ends before it starts")
        return self


def to_ticks(milliseconds: list[int], fps: int = FPS) -> list[int]:
    """Round the running total, not each drawing, so that long clips do not drift."""
    out, clock, used = [], 0, 0
    for ms in milliseconds:
        clock += ms
        ticks = max(1, round(clock * fps / 1000) - used)
        out.append(ticks)
        used += ticks
    return out


def gameplay(
    name: str, phases: Sequence[tuple[str | None, int]], tuning: Tuning
) -> Gameplay | None:
    if not any(p == "active" for p, _ in phases):
        return None
    first = next(i for i, (p, _) in enumerate(phases) if p == "active")
    last = max(i for i, (p, _) in enumerate(phases) if p == "active")
    ticks = [t for _, t in phases]
    startup, active, recovery = sum(ticks[:first]), sum(ticks[first:last + 1]), sum(ticks[last + 1:])
    heavy, light = bool(_HEAVY.search(name)), bool(_LIGHT.search(name))
    damage = 10 if heavy else 4 if light else 7
    damage = 20 if "super" in name else 13 if "special" in name else damage
    if MULTI.search(name):  # the whole move takes half as much again, shared by its hits
        hits = sum(1 for p, _ in phases if p == "active")
        damage = max(1, round(1.5 * damage / hits))
    windows = tuning.cancel_windows
    if windows is None:
        windows = [] if heavy else [Window(start=startup, end=startup + active, into=_CANCELS)]
    return Gameplay(
        startup_frames=startup, active_frames=active, recovery_frames=recovery,
        hitstop_frames=tuning.hitstop_frames if tuning.hitstop_frames is not None
        else 12 if heavy else 6 if light else 8,
        damage=tuning.damage if tuning.damage is not None else damage, cancel_windows=windows)


def feel(name: str, play: Gameplay | None) -> Feel | None:
    if play is None:
        return None
    heavy, light = bool(_HEAVY.search(name)), bool(_LIGHT.search(name))
    speed = max(0.1, 1 - play.startup_frames / 30)
    return Feel(
        impact=0.95 if heavy else 0.45 if light else 0.7,
        weight=0.85 if heavy else 0.4 if light else 0.6,
        speed=round(speed, 2), exaggeration=0.8 if heavy else 0.4 if light else 0.6,
        readability=round(min(1.0, 0.6 + play.active_frames / 30), 2))


def root_motion(
    name: str, ticks: int, body: float, tuning: Tuning, fps: int = FPS
) -> list[tuple[int, float, float]]:
    speed = tuning.speed if tuning.speed is not None else SPEED.get(name, 0)
    height = HOP.get(name, 0)
    if not speed and not height:
        return []
    marks = sorted({round(ticks * i / 8) for i in range(9)})
    return [(t, round(speed * body * t / fps, 2),
             round(-4 * height * body * (t / ticks) * (1 - t / ticks), 2) + 0.0) for t in marks]


def tunings(raw: dict[str, Any]) -> dict[str, Tuning]:
    return {k: Tuning.model_validate(v) for k, v in raw.items()}
