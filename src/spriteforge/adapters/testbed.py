"""A tiny engine that imports a bundle and plays it, used as the reference for importers.

It reads only the public files, so if a character works here, the package has everything that
a real engine needs: states, timing, boxes, effects and movement.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from spriteforge.compiler.bundle import Bundle
from spriteforge.compiler.check import check
from spriteforge.contracts.models import AnimationSpec, BoxSheet, BoxTrack, StateMachine
from spriteforge.storage.images import Rgba

Area = tuple[float, float, float, float]


class BrokenPackage(ValueError):
    pass


@dataclass
class Fighter:
    """One character on the stage. ``facing`` is 1 to the right and -1 to the left."""

    bundle: Bundle
    x: float = 0
    facing: int = 1
    health: float = 100
    state: str = ""
    tick: int = 0
    height: float = 0
    origin: float = 0
    stop: int = 0
    struck: set[int] = field(default_factory=set)
    log: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        found = check(self.bundle)
        if found:
            raise BrokenPackage("; ".join(found[:5]))
        self.clips: dict[str, AnimationSpec] = self.bundle.animations()
        self.machine = StateMachine.model_validate(self.bundle.json("state_machine.json"))
        self.hits = BoxSheet.model_validate(self.bundle.json("physics/hitboxes.json")).animations
        self.hurts = BoxSheet.model_validate(self.bundle.json("physics/hurtboxes.json")).animations
        self.effects = self.bundle.effects()
        self.sheets: dict[str, Rgba] = {}
        self.play(self.machine.initial)

    @property
    def clip(self) -> AnimationSpec:
        return self.clips[self.machine.states[self.state].animation]

    def play(self, state: str) -> None:
        self.state, self.tick, self.origin, self.height = state, 0, self.x, 0
        self.struck = set()
        self._events()

    def send(self, condition: str) -> bool:
        """Ask for a state change, by an input or by something that happened."""
        for t in self.machine.states[self.state].transitions:
            if t.condition == condition:
                self.play(t.to)
                return True
        return False

    def update(self) -> None:
        if self.stop:
            self.stop -= 1
            return
        self.tick += 1
        clip = self.clip
        if self.tick >= clip.duration_frames:
            if clip.loop:
                self.tick = 0
                self.origin = self.x
            elif not self.send("animation_finished"):
                self.tick = clip.duration_frames - 1
            return
        if clip.root_motion:
            times = [m[0] for m in clip.root_motion]
            forward = float(np.interp(self.tick, times, [m[1] for m in clip.root_motion]))
            self.x = self.origin + self.facing * forward
            self.height = float(np.interp(self.tick, times, [m[2] for m in clip.root_motion]))
        self._events()

    def _events(self) -> None:
        self.log += [f"{e.type}:{e.target}" for e in self.clip.events if e.frame == self.tick]

    def boxes(self, tracks: dict[str, list[BoxTrack]]) -> list[tuple[int, Area]]:
        """Active boxes on the stage: x0, y0, x1, y1."""
        out: list[tuple[int, Area]] = []
        for t in tracks.get(self.clip.animation_id, []):
            if t.start <= self.tick < t.end:
                left = t.x if self.facing > 0 else -t.x - t.w
                out.append((t.group, (self.x + left, self.height + t.y, self.x + left + t.w,
                                   self.height + t.y + t.h)))
        return out

    def draw(self, screen: Image.Image, floor: int) -> None:
        name = self.clip.animation_id
        if name not in self.sheets:
            self.sheets[name] = self.bundle.image(f"animations/{name}/{self.clip.atlas.image}")
        frame = next(f for f in reversed(self.clip.frames) if f.frame <= self.tick)
        x, y, w, h = frame.region
        image = self.sheets[name][y:y + h, x:x + w]
        px = frame.pivot[0]
        if self.facing < 0:
            image, px = image[:, ::-1], w - px
        figure = Image.fromarray(np.ascontiguousarray(image))
        screen.paste(figure, (round(self.x - px), round(floor + self.height - frame.pivot[1])), figure)


def strike(a: Fighter, b: Fighter) -> bool:
    """One hit per group of boxes, with the hitstop and damage from the package."""
    for group, box in a.boxes(a.hits):
        if group in a.struck:
            continue
        for _, other in b.boxes(b.hurts):
            if box[0] < other[2] and other[0] < box[2] and box[1] < other[3] and other[1] < box[3]:
                a.struck.add(group)
                play = a.clip.gameplay
                b.health = max(0, b.health - (play.damage if play else 1))
                a.stop = b.stop = play.hitstop_frames if play else 0
                heavy = bool(play and play.damage >= 10)
                b.send("health_empty" if not b.health else "hit_heavy" if heavy else "hit_light")
                return True
    return False


def run(bundle: Bundle, script: dict[int, str], ticks: int) -> tuple[Fighter, Fighter]:
    """Play a script of inputs by tick against a still opponent. Returns both fighters."""
    body = max((t.h for tracks in BoxSheet.model_validate(
        bundle.json("physics/hurtboxes.json")).animations.values() for t in tracks), default=64)
    me, foe = Fighter(bundle, x=0), Fighter(bundle, x=body * 0.7, facing=-1)
    for now in range(ticks):
        if now in script:
            me.send(script[now])
        me.update()
        foe.update()
        strike(me, foe)
    return me, foe
