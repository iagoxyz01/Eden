from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from spriteforge.domain.base import SAFE_ID, SpecModel

AnimationMode = Literal["deterministic_rig", "generative_motion"]
Strike = Literal[
    "weapon", "hands", "wrist_r", "wrist_l", "elbow_r", "elbow_l", "shoulder_r", "knee_r", "knee_l",
    "ankle_r", "ankle_l", "nose",
]
Phase = Literal["startup", "active", "recovery"]


class Keyframe(SpecModel):
    """Joint values (degrees, or body units for offsets) at normalised time ``t``."""

    t: float = Field(ge=0, le=1)
    pose: dict[str, float] = Field(default_factory=dict)


class AnimationSpec(SpecModel):
    name: str = Field(pattern=SAFE_ID)
    frames: int = Field(default=8, ge=1, le=64)
    frame_ms: int = Field(default=100, ge=10, le=5000)
    durations_ms: list[int] | None = None
    times: list[float] | None = Field(
        default=None, description="Normalised time of each frame. Empty: evenly spread")
    loop: bool = True
    mode: AnimationMode = "deterministic_rig"
    keyframes: list[Keyframe] = Field(min_length=1, max_length=64)
    strike: Strike | None = Field(default=None, description="What hits the opponent")
    active: tuple[float, float] | None = Field(
        default=None, description="Normalised time in which the strike can hit")

    @model_validator(mode="after")
    def _check(self) -> AnimationSpec:
        if self.durations_ms is not None and len(self.durations_ms) != self.frames:
            raise ValueError("durations_ms must have one entry per frame")
        if self.times is not None and (
                len(self.times) != self.frames or self.times != sorted(set(self.times))
                or not 0 <= self.times[0] <= self.times[-1] <= 1):
            raise ValueError("times must have one rising value inside 0..1 per frame")
        times = [k.t for k in self.keyframes]
        if times != sorted(set(times)):
            raise ValueError("keyframes must be sorted by unique t")
        if (self.strike is None) != (self.active is None):
            raise ValueError("strike and active must be given together")
        if self.active and not 0 <= self.active[0] <= self.active[1] <= 1:
            raise ValueError("active must be a range inside 0..1")
        return self

    def duration(self, index: int) -> int:
        return self.durations_ms[index] if self.durations_ms else self.frame_ms

    def time(self, index: int) -> float:
        """Looping clips exclude t=1 because it equals t=0; one-shot clips include it."""
        if self.times is not None:
            return self.times[index]
        if self.loop:
            return index / self.frames
        return index / max(self.frames - 1, 1)

    def phase(self, index: int) -> Phase | None:
        """Startup, active or recovery. At least one frame of a strike is always active."""
        if self.active is None:
            return None
        start, end = self.active
        inside = [i for i in range(self.frames) if start <= self.time(i) <= end]
        if not inside:
            middle = (start + end) / 2
            inside = [min(range(self.frames), key=lambda i: abs(self.time(i) - middle))]
        if index < inside[0]:
            return "startup"
        return "active" if index <= inside[-1] else "recovery"
