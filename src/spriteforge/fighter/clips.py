"""Fighting animations as exposure sheets: which drawing, for how long, and where.

A strike follows the rule of the classics: a slow wind-up, one very short drawing on the way,
a long hold on the hit, and a calm recovery.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from spriteforge.domain.animation_spec import Phase


@dataclass(frozen=True)
class Step:
    pose: str
    ms: int
    dx: float = 0  # body heights, forward
    dy: float = 0  # body heights, up
    rot: float = 0  # degrees, positive turns forwards
    sx: float = 1
    sy: float = 1
    breath: float = 0  # 0 to about 2: how far the chest has risen
    phase: Phase | None = None
    trail: str | None = None  # joint that leaves a trail from the previous step
    glow: float = 0  # size of the energy between the hands


@dataclass(frozen=True)
class Clip:
    steps: list[Step]
    loop: bool = False
    strike: str | None = None


def _s(pose: str, ms: int, dx: float = 0, dy: float = 0, **more: Any) -> Step:
    return Step(pose, ms, dx, dy, **more)


def _strike(
    before: list[Step], hits: list[Step], after: list[Step], joint: str, trail: bool = True
) -> Clip:
    """Mark the phases, and put the trail on the first drawing that hits."""
    steps = [Step(**{**vars(s), "phase": "startup"}) for s in before]
    for i, s in enumerate(hits):
        steps.append(Step(**{**vars(s), "phase": "active",
                             "trail": joint if trail and i == 0 else s.trail}))
    steps += [Step(**{**vars(s), "phase": "recovery"}) for s in after]
    return Clip(steps, strike=joint)


_FIST, _LEAD, _FOOT = "wrist_r", "wrist_l", "ankle_r"
_STEPS = ["walk1", "walk2", "walk3", "walk4", "walk5", "walk6", "walk7", "walk8"]
_WHIRL = [_s(p, 45) for p in ("spin_1", "spin_2", "spin_3", "spin_4")]
_FALL = [_s("hit_high", 60), _s("hit_high", 50, -.05, .03, rot=-14), _s("fall_1", 80, -.10, .24),
         _s("fall_1", 80, -.14, .20, rot=-12), _s("fall_1", 60, -.16, .06, rot=-24),
         _s("lying", 60, -.16, 0, sy=.92), _s("lying", 70, -.16, .06, rot=3), _s("lying", 60, -.16)]

FIGHT_CLIPS: dict[str, Clip] = {
    "fight_idle": Clip([_s("idle", 110), _s("idle", 80, .003, breath=.7),
                        _s("idle", 90, .005, breath=1.6), _s("idle", 130, .006, breath=2.1),
                        _s("idle", 90, .005, breath=1.4), _s("idle", 80, .002, breath=.6)], True),
    "fight_forward": Clip([_s(p, 75) for p in _STEPS], True),
    "fight_back": Clip([_s(p, 85) for p in reversed(_STEPS)], True),
    "fight_dash": Clip([_s("walk1", 40), _s("dash", 60, sx=1.05), _s("dash", 90, .02),
                        _s("walk1", 50)]),
    "fight_backdash": Clip([_s("idle3", 40), _s("backdash", 70, 0, .05), _s("backdash", 80, 0, .02),
                            _s("idle3", 50)]),
    "fight_crouch": Clip([_s("idle3", 40, sy=.95), _s("crouch", 40, sy=1.03), _s("crouch", 40)]),
    "fight_crouch_idle": Clip([_s("crouch", 150), _s("crouch", 110, breath=.5),
                               _s("crouch", 150, breath=1), _s("crouch", 110, breath=.5)], True),
    "fight_jump": Clip([_s("crouch", 50), _s("jump_up", 80, sy=1.04), _s("jump_up", 90),
                        _s("jump_top", 100), _s("jump_top", 90, rot=4), _s("jump_down", 90),
                        _s("jump_down", 80, sy=1.03), _s("crouch", 50)]),
    "fight_jump_forward": Clip([
        _s("crouch", 50), _s("jump_up", 70, rot=10), *[_s("tuck", 45, 0, .22, rot=r)
        for r in (30, 90, 150, 210, 270, 330)], _s("jump_down", 80), _s("crouch", 50)]),
    "fight_jump_back": Clip([
        _s("crouch", 50), _s("jump_up", 70, rot=-8), *[_s("tuck", 45, 0, .22, rot=-r)
        for r in (30, 90, 150, 210, 270, 330)], _s("jump_down", 80), _s("crouch", 50)]),
    "fight_land": Clip([_s("crouch", 50, sy=.94), _s("crouch", 40), _s("idle3", 50)]),

    "light_punch": _strike([_s("idle3", 35, .01)], [_s("jab", 45, .02), _s("jab", 45, .015)],
                           [_s("strong_1", 40), _s("idle2", 50)], _LEAD),
    "medium_punch": _strike(
        [_s("idle3", 40), _s("strong_1", 70, -.01)],
        [_s("strong_2", 50, .03, sx=1.03), _s("strong_2", 80, .02)],
        [_s("strong_2", 50, .01), _s("idle3", 60)], _FIST),
    "heavy_punch": _strike(
        [_s("strong_1", 50), _s("fierce_1", 70, -.02), _s("fierce_1", 60, -.03, rot=-3)],
        [_s("fierce_2", 45, .06, sx=1.05), _s("fierce_2", 110, .04)],
        [_s("fierce_3", 90, .03), _s("strong_2", 60, .01), _s("idle3", 60)], _FIST),
    "hook_punch": _strike(
        [_s("strong_1", 50), _s("fierce_1", 60)], [_s("fierce_3", 45, .04), _s("fierce_3", 90, .03)],
        [_s("strong_2", 50), _s("idle3", 60)], _FIST),
    "uppercut": _strike(
        [_s("idle3", 40), _s("upper_1", 80, sy=.97)],
        [_s("upper_2", 45, .02, .03, sy=1.05), _s("upper_2", 100, .02)],
        [_s("upper_2", 60, .01), _s("idle", 60)], _FIST),
    "light_kick": _strike(
        [_s("idle3", 30), _s("chamber", 45)], [_s("short", 45, .02), _s("short", 60, .015)],
        [_s("chamber", 60, .01), _s("idle2", 60)], _FOOT),
    "medium_kick": _strike(
        [_s("idle3", 35), _s("chamber", 50), _s("chamber_2", 45, .01)],
        [_s("side_kick", 45, .04, sx=1.03), _s("side_kick", 95, .03)],
        [_s("chamber_2", 70, .02), _s("kick_end", 70, .01), _s("idle3", 60)], _FOOT),
    "heavy_kick": _strike(
        [_s("strong_1", 60, -.01), _s("chamber", 50), _s("chamber_2", 45, .01)],
        [_s("high_kick", 45, .04, sx=1.03), _s("high_kick", 120, .03)],
        [_s("chamber_2", 60, .02), _s("kick_end", 90, .02), _s("idle3", 70)], _FOOT),
    "axe_kick": _strike(
        [_s("idle3", 35), _s("chamber", 50), _s("axe_1", 60), _s("axe_1", 60, 0, .01, sy=1.02)],
        [_s("axe_2", 45, .03), _s("axe_2", 100, .03)],
        [_s("kick_end", 90, .02), _s("idle3", 70)], _FOOT),
    "knee_strike": _strike([_s("idle3", 45)], [_s("knee", 45, .05, .02), _s("knee", 80, .04)],
                           [_s("chamber", 40), _s("idle2", 50)], "knee_r", False),
    "crouch_light_punch": _strike([_s("crouch", 30)], [_s("low_jab", 45, .01), _s("low_jab", 50)],
                                  [_s("crouch", 50)], _LEAD),
    "crouch_heavy_punch": _strike(
        [_s("crouch", 40), _s("upper_1", 60)], [_s("upper_2", 45, .02), _s("upper_2", 90, .01)],
        [_s("upper_1", 70), _s("crouch", 50)], _FIST),
    "crouch_light_kick": _strike([_s("crouch", 35)], [_s("low_kick", 45, .01), _s("low_kick", 60)],
                                 [_s("crouch", 50)], _FOOT),
    "sweep": _strike([_s("crouch", 60), _s("low_kick", 40)],
                     [_s("sweep", 45, .03), _s("sweep", 100, .02)],
                     [_s("low_kick", 60), _s("crouch", 60)], _FOOT),
    "air_punch": _strike([_s("jump_top", 40)], [_s("air_punch", 60), _s("air_punch", 160)],
                         [_s("jump_down", 90)], _FIST),
    "air_kick": _strike([_s("jump_top", 40)], [_s("air_kick", 60), _s("air_kick", 180)],
                        [_s("jump_down", 90)], _FOOT),

    "special_projectile": _strike(
        [_s("ball_1", 70, glow=.35), _s("ball_1", 60, -.01, glow=.6), _s("ball_1", 60, glow=.8),
         _s("ball_1", 50, -.01, glow=1)],
        [_s("ball_2", 60, .04, sx=1.04), _s("ball_2", 150, .03)],
        [_s("ball_2", 90, .02), _s("idle3", 70)], "wrist_l", False),
    "special_uppercut": _strike(
        [_s("upper_1", 60, sy=.96)],
        [_s("dragon", 45, .03, sy=1.05), _s("dragon", 80, .03), _s("dragon", 90, .03, rot=-4)],
        [_s("jump_down", 80), _s("jump_down", 70), _s("crouch", 70)], _FIST),
    "special_spin_kick": _strike(
        [_s("crouch", 40), _s("chamber", 50, 0, .04)],
        [Step(**{**vars(s), "trail": _FOOT}) for s in [*_WHIRL, *_WHIRL]],
        [_s("jump_down", 60), _s("crouch", 50)], _FOOT),
    "special_rush": _strike(
        [_s("fierce_1", 70), _s("dash", 50)],
        [_s("dash", 60, sx=1.06), _s("dash", 60, .02), _s("fierce_2", 100, .06)],
        [_s("fierce_3", 70, .03), _s("idle3", 60)], "shoulder_l", False),
    "special_barrage": _strike(
        [_s("strong_1", 50)],
        [_s("jab", 45, .03), _s("strong_2", 45, .04, trail=_FIST), _s("jab", 45, .03, trail=_LEAD),
         _s("strong_2", 45, .04, trail=_FIST), _s("jab", 45, .03, trail=_LEAD),
         _s("fierce_2", 110, .06, trail=_FIST)],
        [_s("fierce_3", 70, .03), _s("idle3", 60)], _FIST),
    "super_charge": Clip([_s("ball_1", 60, glow=.7), _s("ball_1", 60, -.01, glow=1),
                          _s("ball_1", 60, glow=1.2), _s("ball_1", 60, -.01, glow=.9)], True),
    "super_beam": _strike(
        [_s("ball_1", 70, glow=.5), _s("ball_1", 60, -.01, glow=.9), _s("ball_1", 60, glow=1.2),
         _s("ball_1", 60, -.01, glow=1.4)],
        [_s("ball_2", 60, .04, sx=1.04), *[_s("ball_2", 60, .02 + .01 * (i % 2)) for i in range(5)]],
        [_s("ball_2", 90), _s("idle3", 70)], "wrist_l", False),
    "grab": _strike([_s("idle3", 40)], [_s("throw", 50, .04), _s("throw", 60, .03)],
                    [_s("idle3", 70)], "wrist_l", False),
    "throw": _strike([_s("throw", 90, .02), _s("ball_1", 80)], [_s("fierce_3", 60, .02),
                     _s("fierce_3", 90)], [_s("idle3", 80)], _FIST, False),

    "block_high": Clip([_s("idle", 25), _s("guard", 60, -.01)]),
    "block_low": Clip([_s("crouch", 25), _s("guard_low", 60, -.01)]),
    "parry": Clip([_s("guard", 50, .02), _s("guard", 60, .03, sx=1.03), _s("idle", 60)]),
    "hit_high": Clip([_s("hit_high", 50, -.02, rot=-3), _s("hit_high", 90, -.03), _s("idle3", 60)]),
    "hit_low": Clip([_s("hit_low", 50, -.02), _s("hit_low", 100, -.03), _s("idle3", 60)]),
    "hit_heavy": Clip([_s("hit_high", 50, -.03, .02, rot=-8), _s("hit_high", 90, -.05, rot=-5),
                       _s("hit_low", 80, -.03), _s("idle3", 60)]),
    "hit_crouch": Clip([_s("guard_low", 50, -.03, rot=-5), _s("guard_low", 80, -.03),
                        _s("crouch", 60)]),
    "hit_air": Clip([_s("fall_1", 70, 0, .05), _s("fall_1", 120, 0, .05, rot=-10)]),
    "dizzy": Clip([_s("hit_low", 130, -.01, rot=-3), _s("hit_low", 130, .01, rot=3),
                   _s("hit_high", 130, .01, rot=3), _s("hit_high", 130, -.01, rot=-2)], True),
    "knockdown": Clip(_FALL),
    "lying": Clip([_s("lying", 200)], True),
    "get_up": Clip([_s("lying", 60), _s("rise", 110), _s("rise", 60, 0, .01), _s("crouch", 70),
                    _s("idle3", 60)]),
    "tech_roll": Clip([*[_s("tuck", 45, 0, 0, rot=r) for r in (40, 110, 180, 250, 320)],
                       _s("crouch", 50), _s("idle3", 50)]),
    "ko": Clip([Step(**{**vars(s), "ms": round(s.ms * 1.7)}) for s in _FALL]),
    "intro": Clip([_s("taunt", 160), _s("taunt", 120, breath=.6), _s("taunt", 160, breath=1),
                   _s("strong_1", 70), _s("idle3", 90)]),
    "taunt": Clip([_s("taunt", 110), _s("taunt", 90, .01, rot=1), _s("taunt", 110),
                   _s("taunt", 90, .01, rot=1), _s("idle", 60)]),
    "victory": Clip([_s("crouch", 70), _s("upper_1", 60), _s("win", 60, 0, .05, sy=1.04),
                     _s("win", 140), _s("win", 120, breath=.6), _s("win", 160, breath=1)]),
}


# --- every kind of body fights in its own way ------------------------------------------------
_CLAWS = {
    "special_barrage": _strike(
        [_s("fierce_1", 60, -.02), _s("strong_1", 40)],
        [_s("fierce_3", 50, .05), _s("fierce_1", 40, .04), _s("fierce_3", 50, .08, trail=_FIST),
         _s("upper_1", 40, .07), _s("upper_2", 60, .09, trail=_FIST), _s("fierce_3", 110, .11,
                                                                        trail=_FIST)],
        [_s("strong_2", 70, .06), _s("idle3", 70, .02)], _FIST),
    "special_rush": _strike(  # a pounce
        [_s("crouch", 80, -.03, sy=.95), _s("crouch", 60, -.04, sy=.92)],
        [_s("jump_down", 60, .06, .22, rot=18), _s("air_punch", 60, .12, .16, rot=10),
         _s("air_punch", 60, .16, .06), _s("fierce_3", 110, .14, trail=_FIST)],
        [_s("fierce_3", 60, .10), _s("idle3", 80, .04)], _FIST),
}
_STOMP = {
    "special_spin_kick": _strike(  # a leap that ends with both fists on the floor
        [_s("crouch", 90, sy=.93), _s("jump_up", 70, .02, .12), _s("jump_top", 80, .06, .30),
         _s("jump_top", 70, .08, .32)],
        [_s("air_punch", 50, .10, .14), _s("low_jab", 60, .10, sy=.94), _s("low_jab", 130, .10)],
        [_s("crouch", 110, .08), _s("idle3", 90, .03)], _LEAD),
    "special_rush": _strike(  # a slow charge with the shoulder
        [_s("strong_1", 90, -.03), _s("fierce_1", 90, -.05)],
        [_s("dash", 70, .04, sx=1.04), _s("dash", 70, .08), _s("dash", 70, .12), _s("throw", 120, .14)],
        [_s("throw", 90, .10), _s("idle3", 90, .03)], "shoulder_l", False),
}
_TEMPO = {"gigante": 1.22, "pesado": 1.15, "golem": 1.25, "touro": 1.12, "gorila": 1.08, "robo": 1.06,
          "baixinho": .86, "feminino": .92, "lobo": .9, "tigre": .9, "esqueleto": .94}
CLAWED = {"leao", "tigre", "lobo", "crocodilo", "dragao", "tubarao", "demonio"}
_HEAVY = {"gigante", "pesado", "golem", "touro", "gorila", "robo"}


def moves_of(body: str) -> dict[str, Clip]:
    """The clips of one kind of body: beasts claw, the heavy ones stomp, the small ones are quick."""
    out = {**FIGHT_CLIPS, **(_CLAWS if body in CLAWED else _STOMP if body in _HEAVY else {})}
    tempo = _TEMPO.get(body, 1.0)
    if tempo == 1:
        return out
    def timed(s: Step) -> Step:
        return (
            replace(s, ms=max(20, round(s.ms * tempo))) if s.phase in ("startup", "recovery") else s)
    return {name: replace(clip, steps=[timed(s) for s in clip.steps]) for name, clip in out.items()}


def drawings() -> set[str]:
    return {s.pose for body in ("atletico", *CLAWED, *_HEAVY) for clip in moves_of(body).values()
            for s in clip.steps}
