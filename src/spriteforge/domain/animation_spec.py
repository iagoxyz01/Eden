from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from spriteforge.domain.base import SAFE_ID, SpecModel

AnimationMode = Literal["deterministic_rig", "generative_motion"]


class Keyframe(SpecModel):
    """Joint values (degrees, or body units for offsets) at normalised time ``t``."""

    t: float = Field(ge=0, le=1)
    pose: dict[str, float] = Field(default_factory=dict)


class AnimationSpec(SpecModel):
    name: str = Field(pattern=SAFE_ID)
    frames: int = Field(default=8, ge=1, le=64)
    frame_ms: int = Field(default=100, ge=10, le=5000)
    durations_ms: list[int] | None = None
    loop: bool = True
    mode: AnimationMode = "deterministic_rig"
    keyframes: list[Keyframe] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _check(self) -> AnimationSpec:
        if self.durations_ms is not None and len(self.durations_ms) != self.frames:
            raise ValueError("durations_ms must have one entry per frame")
        times = [k.t for k in self.keyframes]
        if times != sorted(set(times)):
            raise ValueError("keyframes must be sorted by unique t")
        return self

    def duration(self, index: int) -> int:
        return self.durations_ms[index] if self.durations_ms else self.frame_ms

    def time(self, index: int) -> float:
        """Looping clips exclude t=1 because it equals t=0; one-shot clips include it."""
        if self.loop:
            return index / self.frames
        return index / max(self.frames - 1, 1)
