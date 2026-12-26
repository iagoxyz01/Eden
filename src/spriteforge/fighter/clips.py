"""Fighting animations as exposure sheets: which drawing, for how long, and where.

A strike follows the rule of the classics: a slow wind-up, one very short drawing on the way,
a long hold on the hit, and a calm recovery.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from typing import Any

from spriteforge.domain.animation_spec import Phase
from spriteforge.fighter.keyposes import STAND_INS


@dataclass(frozen=True)
class Reach:
    """Where a hand goes: a direction from the shoulder and a share of the length of the arm."""

    angle: float  # 0 points forwards and 90 up
    reach: float
    elbow: float = -1  # -1 below the arm and 1 above it, as an archer has it

    def towards(self, other: Reach, t: float) -> Reach:
        return Reach(self.angle + (other.angle - self.angle) * t,
                     self.reach + (other.reach - self.reach) * t,
                     self.elbow + (other.elbow - self.elbow) * t)


@dataclass(frozen=True)
class Hold:
    """Where the arms go instead of where the drawing has them, and how a weapon lies in the hand."""

    near: Reach
    blade: float = 0  # direction of the weapon, 0 points forwards and 90 up
    two: float | None = None  # where the far hand holds it, in lengths of the weapon from the near hand
    far: Reach | None = None  # a free far hand; without it the arm of the drawing stays
    behind: bool = False  # the weapon passes behind the body
    lean: float = 0  # degrees that the back bends forwards more than in the drawing
    nocked: bool = False  # an arrow lies on the string of the bow
    look: float = 0  # degrees that the head turns up, for a body that flies face down

    def towards(self, other: Hold, t: float) -> Hold:
        last = self if t < 0.5 else other
        far = self.far.towards(other.far, t) if self.far and other.far else last.far
        two = (self.two + (other.two - self.two) * t
               if self.two is not None and other.two is not None else last.two)
        return Hold(self.near.towards(other.near, t), self.blade + (other.blade - self.blade) * t,
                    two, far, last.behind, self.lean + (other.lean - self.lean) * t, last.nocked,
                    self.look + (other.look - self.look) * t)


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
    aura: float = 0  # size of the energy around the whole body
    flash: float = 0  # 0 to 1: how white the body lights up
    shot: float = 0  # size of the fire at the muzzle of a gun
    strike: str | None = None  # joint that hits, where it is not the one of the clip
    hold: Hold | None = None
    into: str | None = None  # the drawing lies between ``pose`` and this one
    share: float = 0  # how far it has got on the way there
    ends: tuple[Hold | None, Hold | None] = (None, None)  # the arms of both poses


@dataclass(frozen=True)
class Clip:
    steps: list[Step]
    loop: bool = False
    strike: str | None = None


def make_step(pose: str, ms: int, dx: float = 0, dy: float = 0, **more: Any) -> Step:
    return Step(pose, ms, dx, dy, **more)


def make_strike(
    before: list[Step], hits: list[Step], after: list[Step], joint: str, trail: bool = True
) -> Clip:
    """Mark the phases, and put the trail on the first drawing that hits."""
    steps = [Step(**{**vars(s), "phase": "startup"}) for s in before]
    for i, s in enumerate(hits):
        steps.append(replace(s, phase="active", strike=s.trail or s.strike,
                             trail=joint if trail and i == 0 else s.trail))
    steps += [Step(**{**vars(s), "phase": "recovery"}) for s in after]
    return Clip(steps, strike=joint)


_s, _strike = make_step, make_strike


def _sink(ms: int, dx: float, share: float, breath: float = 0) -> Step:
    return _s("idle", ms, dx, breath=breath, into="idle2", share=share)


_FIST, _LEAD, _FOOT = "wrist_r", "wrist_l", "ankle_r"
_STEPS = ["walk1", "walk2", "walk3", "walk4", "walk5", "walk6", "walk7", "walk8"]
_WHIRL = [_s(p, 45) for p in ("spin_1", "spin_2", "spin_3", "spin_4")]
_FALL = [_s("hit_high", 60), _s("hit_high", 50, -.05, .03, rot=-14), _s("fall_1", 80, -.10, .24),
         _s("fall_1", 60, -.14, .20, rot=-12), _s("fall_2", 70, -.16, .06), _s("fall_3", 80, -.16),
         _s("lying", 60, -.16, 0, sy=.92), _s("lying", 70, -.16, .06, rot=3), _s("lying", 60, -.16)]

_BEATEN = Hold(Reach(-88, .97), far=Reach(-70, .9), lean=14)  # the arms hang and the back gives in
_ROAR = Hold(Reach(-128, .8), far=Reach(-38, .8), lean=-8)  # both arms away from the body

FIGHT_CLIPS: dict[str, Clip] = {
    "fight_idle": Clip([  # the knees give, and the shoulders sink with them
        _s("idle", 90, breath=.8), _sink(60, .002, .14, .4), _sink(60, .005, .3), _sink(100, .007, .42),
        _sink(60, .006, .33, .5), _sink(60, .003, .17, 1.1)], True),
    "fight_forward": Clip([_s(p, 44) for p in _STEPS], True),
    "fight_back": Clip([_s(p, 50) for p in reversed(_STEPS)], True),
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

    "run": Clip([_s(f"run{i}", 78) for i in range(1, 7)], True),

    "light_punch": _strike([_s("idle3", 35, .01)], [_s("jab", 45, .02), _s("jab", 45, .015)],
                           [_s("strong_1", 40), _s("idle2", 50)], _LEAD),
    "medium_punch": _strike(
        [_s("idle3", 40), _s("strong_1", 70, -.01)],
        [_s("strong_2", 50, .03, sx=1.03), _s("strong_2", 80, .02)],
        [_s("strong_2", 50, .01), _s("idle3", 60)], _FIST),
    "heavy_punch": _strike(
        [_s("strong_1", 50), _s("fierce_1", 70, -.02), _s("fierce_1", 60, -.03, rot=-3)],
        [_s("lunge", 45, .06, sx=1.04), _s("lunge", 120, .05)],
        [_s("fierce_3", 90, .03), _s("strong_2", 60, .01), _s("idle3", 60)], _FIST),
    "hook_punch": _strike(
        [_s("strong_1", 50), _s("fierce_1", 60)], [_s("fierce_3", 45, .04), _s("fierce_3", 90, .03)],
        [_s("strong_2", 50), _s("idle3", 60)], _FIST),
    "uppercut": _strike(
        [_s("idle3", 40), _s("upper_1", 80, sy=.97)],
        [_s("upper_2", 45, .02, .03, sy=1.05), _s("upper_2", 100, .02)],
        [_s("upper_2", 60, .01), _s("idle", 60)], _FIST),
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
        [_s("dash", 60, sx=1.06), _s("dash", 60, .02), _s("lunge", 100, .06)],
        [_s("fierce_3", 70, .03), _s("idle3", 60)], "shoulder_l", False),
    "special_barrage": _strike(
        [_s("strong_1", 50)],
        [_s("jab", 45, .03), _s("strong_2", 45, .04, trail=_FIST), _s("jab", 45, .03, trail=_LEAD),
         _s("strong_2", 45, .04, trail=_FIST), _s("jab", 45, .03, trail=_LEAD),
         _s("lunge", 120, .06, trail=_FIST)],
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
    "electrocuted": Clip([
        _s("hit_high", 45, -.01, rot=-4, flash=.75), _s("hit_low", 45, .01, .01, rot=2),
        _s("hit_high", 45, .01, .01, rot=-8, flash=.75), _s("hit_low", 45, -.01, rot=5)], True),
    "thrown": Clip([
        _s("hit_high", 60, -.02, .05, rot=-14), _s("fall_1", 60, -.06, .30, rot=-10),
        _s("fall_1", 60, -.10, .46, rot=-50), _s("tuck", 45, -.12, .48, rot=-110),
        _s("tuck", 45, -.14, .42, rot=-170), _s("tuck", 45, -.15, .32, rot=-230),
        _s("fall_2", 60, -.16, .12), _s("fall_3", 70, -.16), _s("lying", 60, -.16, 0, sy=.88),
        _s("lying", 70, -.16, .09, rot=4), _s("lying", 60, -.16, 0, sy=.95), _s("lying", 90, -.16)]),
    "block_air": Clip([_s("jump_top", 30), _s("jump_top", 70, -.01, rot=-4, hold=Hold(
        Reach(38, .5), far=Reach(24, .52)))]),
    "ko": Clip([Step(**{**vars(s), "ms": round(s.ms * 1.7)}) for s in _FALL]),
    "intro": Clip([_s("taunt", 160), _s("taunt", 120, breath=.6), _s("taunt", 160, breath=1),
                   _s("strong_1", 70), _s("idle3", 90)]),
    "taunt": Clip([_s("taunt", 110), _s("taunt", 90, .01, rot=1), _s("taunt", 110),
                   _s("taunt", 90, .01, rot=1), _s("idle", 60)]),
    "victory": Clip([_s("crouch", 70), _s("upper_1", 60), _s("win", 60, 0, .05, sy=1.04),
                     _s("win", 140), _s("win", 120, breath=.6), _s("win", 160, breath=1)]),
    "defeat": Clip([
        _s("hit_low", 130, -.01, rot=2), _s("hit_low", 110, -.01, -.01, rot=5, sy=.98),
        _s("rise", 60, 0, 0, sy=.95), _s("rise", 90, hold=_BEATEN),
        _s("rise", 130, breath=.6, hold=_BEATEN),
        _s("rise", 150, breath=1.1, hold=_BEATEN), _s("rise", 130, breath=.5, hold=_BEATEN),
        _s("rise", 160, hold=_BEATEN)]),
    "transform": Clip([  # gathers it on one knee, shakes, bursts and stands in it
        _s("crouch", 60), _s("rise", 90, aura=.3), _s("rise", 70, .006, aura=.45),
        _s("rise", 60, -.006, aura=.6, flash=.2), _s("rise", 50, .008, aura=.75),
        _s("rise", 50, -.008, aura=.9, flash=.45), _s("rise", 45, .008, sy=.97, aura=1.05, flash=.7),
        _s("idle2", 50, 0, .02, sy=1.05, aura=1.7, flash=1, hold=_ROAR),
        _s("idle2", 60, 0, .01, sy=1.02, aura=1.55, flash=.55, hold=_ROAR),
        *[_s("idle2", 65, .003 * (-1) ** i, aura=1.35 - .08 * i, hold=_ROAR) for i in range(4)],
        _s("idle", 80, aura=.95), _s("idle", 80, breath=.6, aura=.85),
        _s("idle", 80, breath=.8, aura=.8)]),
}


# --- the supreme: every fighter chains its own attacks ------------------------------------------
_CHAIN = ("light_punch", "medium_punch", "medium_kick", "hook_punch", "heavy_kick", "uppercut")
_FINISH = "heavy_punch"


def supreme(clips: dict[str, Clip]) -> Clip:
    """The attacks of this very fighter without a pause between them, and the strongest one last."""
    steps = [_s("crouch", 60, phase="startup", aura=.4),
             _s("crouch", 60, -.005, phase="startup", aura=.7),
             _s("crouch", 60, .005, phase="startup", aura=1, flash=.5)]
    for name in (*_CHAIN, _FINISH):
        clip = clips[name]
        last = name == _FINISH
        before = [s for s in clip.steps if s.phase == "startup"][-3 if last else -1:]
        for s in before:
            steps.append(replace(s, ms=s.ms if last else min(s.ms, 45), aura=.7 if last else 0))
        for s in (s for s in clip.steps if s.phase == "active"):
            steps.append(replace(s, ms=round(s.ms * 1.5) if last else min(s.ms, 70),
                                 strike=s.strike or clip.strike, aura=1.1 if last else 0))
    steps += [s for s in clips[_FINISH].steps if s.phase == "recovery"]
    return Clip(steps, strike=clips[_FINISH].strike)


FIGHT_CLIPS["super_combo"] = supreme(FIGHT_CLIPS)


# --- attacks that only some bodies have ---------------------------------------------------------
def _arms(near: tuple[float, float], far: tuple[float, float] | None = None, look: float = 0) -> Hold:
    return Hold(Reach(*near), far=Reach(*far) if far else None, look=look)


_TURN = [_s("spin_2", 40), _s("spin_3", 40), _s("spin_4", 40)]
_BACK = _s("idle3", 60)
_FLIP = [_s("tuck", 38, 0, .12, rot=r) for r in (40, 100, 160, 220, 280, 330)]

EXTRA_CLIPS: dict[str, Clip] = {
    "backfist": _strike(
        [_s("strong_1", 45, -.01), *_TURN],
        [_s("fierce_2", 45, .06, hold=_arms((12, .97)), sx=1.04), _s("fierce_2", 95, .05,
                                                                      hold=_arms((4, .97)))],
        [_s("strong_2", 55, .02), _BACK], _FIST),
    "elbow_strike": _strike(
        [_s("strong_1", 45, -.02)],
        [_s("thai_elbow", 40, .07, sx=1.04), _s("thai_elbow", 90, .06)],
        [_s("idle3", 70, .02)], "elbow_r", False),
    "body_blow": _strike(
        [_s("strong_1", 45), _s("box_dip", 75, .03)],
        [_s("box_body", 45, .07, sx=1.03), _s("box_body", 100, .06)],
        [_s("box_dip", 60, .04), _BACK], _FIST),
    "weave_uppercut": _strike(
        [_s("box_dip", 70, -.02), _s("box_dip", 60, .05, sy=.97)],
        [_s("box_upper", 45, .07, .03, sy=1.04), _s("box_upper", 110, .06)],
        [_s("strong_1", 60, .03), _BACK], _FIST),
    "high_knee": _strike(
        [_s("strong_1", 50), _s("thai_elbow", 60, .02)],
        [_s("thai_knee", 45, .07, .02, sy=1.03), _s("thai_knee", 105, .06)],
        [_s("kick_end", 60, .03), _BACK], "knee_r", False),
    "roundhouse": _strike(
        [_s("strong_1", 50, -.01), _s("chamber_2", 50)],
        [_s("thai_kick", 45, .04, sx=1.03), _s("thai_kick", 110, .03)],
        [_s("chamber_2", 60, .02), _s("kick_end", 60), _BACK], _FOOT),
    "flat_kick": _strike(
        [_s("strong_1", 50), _s("chamber_2", 60, .02)],
        [_s("kick_flat", 45, .06, sx=1.04), _s("kick_flat", 120, .05)],
        [_s("chamber_2", 70, .02), _BACK], _FOOT),
    "power_slam": _strike(
        [_s("strong_1", 50, -.02), _s("grap_shoot", 70, .06), _s("grap_shoot", 60, .10),
         _s("grap_lift", 90, .08), _s("grap_lift", 90, .08, .02)],
        [_s("grap_slam", 45, .10, sx=1.03), _s("grap_slam", 130, .10)],
        [_s("grap_slam", 60, .08, sy=1.02), _BACK], _FIST),
    "flying_knee": _strike(
        [_s("crouch", 45, sy=.94), _s("jump_up", 45, .03, .06)],
        [_s("knee", 40, .10, .16, rot=8, sx=1.03), _s("knee", 110, .12, .18, rot=10)],
        [_s("jump_down", 60, .06, .06), _s("crouch", 45, .02)], "knee_r", False),
    "dive_kick": _strike(
        [_s("crouch", 40), _s("jump_up", 45, 0, .16), _s("jump_top", 55, .02, .34)],
        [_s("air_kick", 40, .06, .26, rot=26), _s("air_kick", 100, .12, .12, rot=30)],
        [_s("crouch", 60, .08), _BACK], _FOOT),
    "flip_kick": _strike(
        [_s("crouch", 55, sy=.93)],
        [_s("high_kick", 45, .02, .10, rot=-20), _s("high_kick", 45, .02, .22, rot=-75, trail=_FOOT),
         _s("tuck", 40, 0, .28, rot=-150), _s("tuck", 40, -.02, .24, rot=-215)],
        [_s("tuck", 40, -.03, .14, rot=-290), _s("crouch", 55, -.03), _BACK], _FOOT),
    "double_kick": _strike(
        [_s("chamber", 45), _s("chamber_2", 35, .01)],
        [_s("side_kick", 70, .04), _s("chamber_2", 40, .03), _s("high_kick", 40, .06, trail=_FOOT),
         _s("high_kick", 95, .05)],
        [_s("kick_end", 60, .02), _BACK], _FOOT),
    "spin_heel": _strike(
        [_s("strong_1", 40), *_TURN],
        [_s("high_kick", 40, .05, sx=1.03), _s("high_kick", 105, .04)],
        [_s("kick_end", 65, .02), _BACK], _FOOT),
    "slide_kick": _strike(
        [_s("dash", 45), _s("crouch", 35)],
        [_s("sweep", 45, .04, sx=1.04), _s("sweep", 60, .06), _s("sweep", 90, .05)],
        [_s("crouch", 60, .02), _BACK], _FOOT),
    "hundred_fists": _strike(
        [_s("strong_1", 50)],
        [_s(p, 38, .02 + .008 * i, hold=h, trail=t) for i, (p, h, t) in enumerate((
            ("jab", None, _LEAD), ("strong_2", _arms((14, .97)), _FIST),
            ("jab", None, _LEAD), ("strong_2", _arms((-14, .97)), _FIST),
            ("jab", None, _LEAD), ("strong_2", _arms((24, .95)), _FIST),
            ("jab", None, _LEAD), ("strong_2", _arms((-4, .98)), _FIST),
            ("jab", None, _LEAD)))] + [_s("lunge", 110, .11, sx=1.04, trail=_FIST)],
        [_s("fierce_3", 55, .05), _BACK], _FIST),
    "rush_combo": _strike(
        [_s("strong_1", 40)],
        [_s("jab", 55, .03), _s("strong_2", 60, .05, trail=_FIST), _s("chamber_2", 35, .05),
         _s("side_kick", 80, .08, trail=_FOOT), _s("upper_1", 40, .07),
         _s("upper_2", 110, .09, .02, trail=_FIST)],
        [_s("upper_2", 40, .05), _BACK], _FIST),
    "double_palm": _strike(
        [_s("ball_1", 60, -.02), _s("ball_1", 40, -.03)],
        [_s("throw", 40, .07, sx=1.05), _s("throw", 110, .06)], [_s("strong_2", 50, .02), _BACK],
        _LEAD),
    "headbutt": _strike(
        [_s("hit_high", 70, -.04, rot=-8)],
        [_s("hit_low", 40, .10, rot=14, sx=1.04), _s("hit_low", 100, .09, rot=12)],
        [_s("idle3", 70, .02)], "nose", False),
    "hammer_fist": _strike(
        [_s("strong_1", 50, -.02, hold=_arms((60, .8))),
         _s("upper_2", 65, -.02, hold=_arms((112, .92), (70, .7)), sy=1.03)],
        [_s("fierce_3", 40, .06, hold=_arms((-22, .97)), sy=.97),
         _s("fierce_3", 110, .05, hold=_arms((-38, .96)), sy=.96)],
        [_s("fierce_3", 40, .03, hold=_arms((-44, .9))), _s("idle3", 65)], _FIST),
    "clap": _strike(
        [_s("strong_1", 60, -.03, hold=_arms((160, .9), (62, .9))),
         _s("strong_1", 40, -.04, hold=_arms((172, .92), (72, .92)))],
        [_s("throw", 40, .06, hold=_arms((4, .9), (6, .84)), sx=1.04),
         _s("throw", 105, .05, hold=_arms((2, .9), (4, .84)))],
        [_s("throw", 45, .03), _BACK], _FIST),
    "lariat": _strike(
        [_s("strong_1", 60, -.02, hold=_arms((170, .95), (10, .9)))],
        [_s("strong_2", 45, .03, hold=_arms((4, .98), (176, .9)), trail=_FIST), _s("spin_2", 38, .04),
         _s("spin_3", 38, .05), _s("spin_4", 38, .06),
         _s("strong_2", 45, .07, hold=_arms((4, .98), (176, .9)), trail=_FIST), _s("spin_2", 38, .08),
         _s("spin_3", 38, .08), _s("fierce_2", 95, .10, hold=_arms((6, .98)), trail=_FIST)],
        [_s("fierce_3", 50, .05), _BACK], _FIST),
    "ground_slam": _strike(
        [_s("crouch", 55, sy=.93), _s("jump_up", 45, .02, .14, hold=_arms((80, .9), (84, .9))),
         _s("jump_top", 60, .06, .32, hold=_arms((104, .92), (100, .92)))],
        [_s("air_punch", 40, .10, .14, hold=_arms((-10, .95), (-6, .9))),
         _s("crouch", 50, .10, sy=.93, hold=_arms((-48, .95), (-52, .9))),
         _s("crouch", 110, .10, hold=_arms((-50, .95), (-54, .9)))],
        [_s("crouch", 70, .06), _BACK], _FIST),
    "giant_stomp": _strike(
        [_s("idle3", 45, -.02), _s("chamber", 65, 0, .02, sy=1.03), _s("chamber", 40, .01, .03)],
        [_s("idle3", 40, .06, sy=.91), _s("idle3", 100, .07, sy=.95)],
        [_s("idle3", 50, .03), _s("idle", 50)], _FOOT),
    "shoulder_charge": _strike(
        [_s("strong_1", 60, -.03), _s("fierce_1", 50, -.05)],
        [_s("dash", 55, .04, sx=1.05), _s("dash", 60, .08), _s("dash", 60, .10, sx=1.03),
         _s("throw", 90, .12)], [_s("throw", 45, .07), _BACK], "shoulder_l", False),
    "torpedo": _strike(
        [_s("crouch", 60, -.03, sy=.92), _s("jump_up", 40, .02, .08, rot=20)],
        [_s("fierce_2", 45, .06, .24, rot=42, sx=1.05, hold=_arms((36, .97), (40, .92), 34)),
         _s("fierce_2", 60, .08, .26, rot=46, hold=_arms((40, .98), (44, .94), 34)),
         _s("fierce_2", 60, .08, .25, rot=44, hold=_arms((38, .98), (42, .94), 34)),
         _s("fierce_2", 60, .08, .22, rot=42, hold=_arms((36, .98), (40, .94), 34))],
        [_s("jump_down", 50, .06, .08), _s("crouch", 45, .03), _BACK], _FIST),
    "rolling_attack": _strike(
        [_s("crouch", 55, -.02, sy=.92)],
        [*_FLIP, *_FLIP], [_s("jump_down", 45, 0, .05), _s("crouch", 45), _BACK], "knee_r", False),
    "claw_rake": _strike(
        [_s("strong_1", 45, -.02, hold=_arms((130, .85)))],
        [_s("fierce_3", 40, .06, hold=_arms((-20, .97))),
         _s("fierce_3", 40, .07, hold=_arms((-55, .9))),
         _s("fierce_2", 40, .10, trail=_LEAD), _s("fierce_3", 80, .11)],
        [_s("strong_2", 50, .04), _BACK], _FIST),
    "claw_rise": _strike(
        [_s("upper_1", 60, sy=.96, hold=_arms((-130, .9), (-110, .8)))],
        [_s("dragon", 40, .05, .06, hold=_arms((40, .96), (30, .9)), sy=1.04),
         _s("dragon", 45, .06, .14, hold=_arms((80, .97), (72, .92)), trail=_FIST),
         _s("dragon", 70, .06, .16, hold=_arms((100, .95), (92, .9)))],
        [_s("jump_down", 55, .04, .06), _s("crouch", 50, .02)], _FIST),
    "pounce": _strike(
        [_s("crouch", 65, -.03, sy=.93), _s("crouch", 40, -.04, sy=.9)],
        [_s("air_punch", 45, .06, .24, rot=22, hold=_arms((60, .85), (52, .85))),
         _s("air_punch", 50, .12, .20, rot=16, hold=_arms((20, .95), (12, .9))),
         _s("air_punch", 45, .16, .08, hold=_arms((-20, .97), (-28, .92)), trail=_FIST),
         _s("low_jab", 90, .16, hold=_arms((-45, .95), (-40, .9)))],
        [_s("crouch", 55, .10), _BACK], _FIST),
    "bite": _strike(
        [_s("strong_1", 60, -.04, hold=_arms((60, .7), (50, .7)))],
        [_s("fierce_2", 45, .12, rot=8, sx=1.05, hold=_arms((10, .8), (4, .75))),
         _s("fierce_2", 40, .13, rot=3, hold=_arms((-10, .7), (-14, .7))),
         _s("fierce_2", 90, .14, rot=10, hold=_arms((-6, .65), (-10, .65)))],
        [_s("strong_2", 55, .05), _BACK], "nose", False),
    "low_wave": _strike(
        [_s("strong_1", 55, -.02, hold=_arms((130, .85))), _s("fierce_1", 55, -.03,
                                                             hold=_arms((150, .8)), glow=.5)],
        [_s("fierce_3", 40, .06, hold=_arms((-46, .97)), sy=.96, glow=.8),
         _s("fierce_3", 110, .05, hold=_arms((-50, .96)))],
        [_s("strong_2", 50, .02), _BACK], _FIST),
}
_ATTACK, _SPECIAL = "Luta: ataques próprios", "Luta: especiais próprios"
# What a move is called, and where the lists of moves put it.
LABELS: dict[str, tuple[str, str]] = {
    "backfist": ("Giro com as costas da mão", _ATTACK), "elbow_strike": ("Cotovelada", _ATTACK),
    "flying_knee": ("Joelhada voadora", _SPECIAL), "dive_kick": ("Chute em mergulho", _ATTACK),
    "flip_kick": ("Chute mortal para trás", _SPECIAL), "double_kick": ("Chute duplo", _ATTACK),
    "spin_heel": ("Chute giratório alto", _ATTACK), "slide_kick": ("Carrinho", _ATTACK),
    "hundred_fists": ("Cem socos", _SPECIAL), "rush_combo": ("Combo em corrida", _SPECIAL),
    "double_palm": ("Duas palmas", _ATTACK), "headbutt": ("Cabeçada", _ATTACK),
    "hammer_fist": ("Punho de martelo", _ATTACK), "clap": ("Palmada esmagadora", _ATTACK),
    "lariat": ("Braços giratórios", _SPECIAL), "ground_slam": ("Pancada no chão", _SPECIAL),
    "giant_stomp": ("Pisão", _ATTACK), "shoulder_charge": ("Carga de ombro", _SPECIAL),
    "torpedo": ("Torpedo", _SPECIAL), "rolling_attack": ("Bola rolante", _SPECIAL),
    "claw_rake": ("Garras cruzadas", _ATTACK), "claw_rise": ("Garras para o alto", _SPECIAL),
    "pounce": ("Bote", _SPECIAL), "bite": ("Mordida", _ATTACK),
    "low_wave": ("Onda rasteira", _SPECIAL), "body_blow": ("Soco no corpo", _ATTACK),
    "weave_uppercut": ("Esquiva e gancho", _ATTACK), "high_knee": ("Joelhada alta", _ATTACK),
    "roundhouse": ("Chute circular", _ATTACK), "flat_kick": ("Chute lateral deitado", _ATTACK),
    "power_slam": ("Agarrão e pancada", _SPECIAL),
}
# Speed in body heights per second and height of the leap of these moves.
TRAVEL = {"power_slam": .8, "flying_knee": 1.6,
          "dive_kick": 1.6, "slide_kick": 2.6, "hundred_fists": .25,
          "rush_combo": .9, "lariat": 1.1, "ground_slam": 1.1,
          "shoulder_charge": 2.8, "torpedo": 3.0,
          "rolling_attack": 2.8, "claw_rise": .5, "pounce": 2.0, "bite": .8, "headbutt": .7,
          "flip_kick": -.3, "backfist": .6}
LEAP = {"claw_rise": .35, "flip_kick": .25, "flying_knee": .1}


# --- every kind of body fights in its own way ---------------------------------------------------
_STYLES: dict[str, tuple[str, ...]] = {
    "arts": ("backfist", "elbow_strike", "flying_knee", "double_kick", "spin_heel", "double_palm",
             "rush_combo", "dive_kick"),
    "quick": ("flip_kick", "dive_kick", "double_kick", "slide_kick", "spin_heel", "hundred_fists",
              "flying_knee", "rush_combo"),
    "heavy": ("headbutt", "hammer_fist", "clap", "lariat", "ground_slam", "giant_stomp",
              "shoulder_charge", "elbow_strike"),
    "ape": ("hammer_fist", "clap", "lariat", "ground_slam", "rolling_attack", "hundred_fists",
            "headbutt", "giant_stomp"),
    "beast": ("claw_rake", "claw_rise", "pounce", "bite", "rolling_attack", "slide_kick", "backfist",
              "headbutt"),
    "reptile": ("bite", "torpedo", "claw_rake", "lariat", "ground_slam", "spin_heel", "rolling_attack",
                "headbutt"),
    "demon": ("claw_rake", "claw_rise", "low_wave", "pounce", "dive_kick", "spin_heel", "clap",
              "torpedo"),
    "machine": ("torpedo", "lariat", "low_wave", "hundred_fists", "double_palm", "giant_stomp",
                "shoulder_charge", "headbutt"),
}
_STYLE_OF = {"feminino": "quick", "baixinho": "quick", "crianca": "quick", "esqueleto": "quick",
             "gigante": "heavy", "pesado": "heavy", "golem": "heavy", "touro": "heavy", "gorila": "ape",
             "robo": "machine", "demonio": "demon", "dragao": "demon", "leao": "beast", "tigre": "beast",
             "lobo": "beast", "crocodilo": "reptile", "tubarao": "reptile"}
# The usual moves that these styles do in another way.
_OWN: dict[str, dict[str, str]] = {
    "quick": {"heavy_kick": "spin_heel", "hook_punch": "backfist"},
    "heavy": {"heavy_punch": "hammer_fist", "special_rush": "shoulder_charge",
              "special_spin_kick": "ground_slam",
              "special_barrage": "lariat"},
    "ape": {"heavy_punch": "hammer_fist", "hook_punch": "clap", "special_rush": "rolling_attack",
            "special_spin_kick": "ground_slam", "special_barrage": "hundred_fists"},
    "beast": {"heavy_punch": "claw_rake", "special_uppercut": "claw_rise", "special_rush": "pounce",
              "hook_punch": "bite", "special_barrage": "rolling_attack"},
    "reptile": {"heavy_punch": "claw_rake", "special_rush": "torpedo", "hook_punch": "bite",
                "special_spin_kick": "lariat", "special_barrage": "rolling_attack"},
    "demon": {"heavy_punch": "claw_rake", "special_uppercut": "claw_rise", "special_rush": "pounce"},
    "machine": {"heavy_punch": "double_palm", "special_rush": "torpedo",
                "special_barrage": "hundred_fists"},
}
# Moves that come in where a move of the style already took the place of a usual one.
_SPARE: dict[str, tuple[str, ...]] = {
    "arts": ("high_knee", "body_blow", "weave_uppercut", "flat_kick", "power_slam", "flying_knee",
             "backfist", "roundhouse", "double_palm"),
    "quick": ("high_knee", "roundhouse", "body_blow", "flat_kick", "weave_uppercut", "backfist"),
    "heavy": ("power_slam", "body_blow", "double_palm", "headbutt", "high_knee", "clap", "backfist"),
    "ape": ("power_slam", "pounce", "shoulder_charge", "double_palm", "torpedo"),
    "beast": ("flying_knee", "dive_kick", "spin_heel", "hammer_fist", "flip_kick", "roundhouse"),
    "reptile": ("power_slam", "hammer_fist", "clap", "roundhouse", "low_wave", "body_blow"),
    "demon": ("flying_knee", "power_slam", "hundred_fists", "flip_kick"),
    "machine": ("power_slam", "hammer_fist", "clap", "body_blow", "ground_slam"),
}
_TEMPO = {"gigante": 1.1, "pesado": 1.06, "golem": 1.12, "touro": 1.05, "robo": 1.02,
          "baixinho": .85, "crianca": .85, "feminino": .9, "lobo": .9, "tigre": .9, "esqueleto": .92}
CLAWED = {"leao", "tigre", "lobo", "crocodilo", "dragao", "tubarao", "demonio"}


def moves_of(
    body: str, school: tuple[str, ...] = (), instead: dict[str, str] | None = None,
    also: Iterable[str] = (),
) -> dict[str, Clip]:
    """The clips of one kind of body: beasts claw, the heavy ones stomp, the small ones are quick.

    A person fights by the school that the text names. A creature learns it on top of its own ways.
    ``instead`` says how the school does a usual move, and ``also`` names moves asked for one by one.
    """
    style = _STYLE_OF.get(body, "arts")
    habits = _OWN.get(style, {})
    extras = _STYLES[style]
    if school:
        creature = style not in ("arts", "quick", "heavy")
        habits = {**(instead or {}), **habits} if creature else dict(instead or {})
        extras = (*extras[:4], *school) if creature else school
    own = {slot: EXTRA_CLIPS[name] for slot, name in habits.items()}
    # A move that already took the place of a usual one is not drawn twice, unless asked by name.
    taken = set(habits.values())
    more = [n for n in extras if n not in taken]
    spare = [n for n in _SPARE[style] if n not in taken and n not in more]
    more += [*spare[:max(8, len(extras)) - len(more)], *(n for n in also if n in EXTRA_CLIPS)]
    out = {**FIGHT_CLIPS, **own, **{n: EXTRA_CLIPS[n] for n in more}}
    out["super_combo"] = supreme(out)
    return {name: in_tempo(clip, _TEMPO.get(body, 1.0)) for name, clip in out.items()}


# How a body stands and walks with empty hands, where the painted stance does not tell who it is.
_STANCES = {"gorila": Hold(Reach(-66, .9), far=Reach(-46, .92), lean=17)}  # arms hang from a bent back
_STANDING = {"idle", "idle2", "idle3", *_STEPS}


def stance_of(body: str) -> Hold | None:
    return _STANCES.get(body)


def in_stance(clip: Clip, stance: Hold) -> Clip:
    """The steps in which the fighter only stands or walks, with the arms and back of its own stance."""
    def own(step: Step) -> Step:
        if step.hold or step.pose not in _STANDING:
            return step
        return replace(step, ends=(stance, stance)) if step.into else replace(step, hold=stance)

    return replace(clip, steps=[own(s) for s in clip.steps])


def with_stand_ins(clips: dict[str, Clip], drawn: Collection[str]) -> dict[str, Clip]:
    """The clips with another pose in place of each one that nobody has drawn for this body yet."""
    def drawn_step(step: Step) -> Step:
        if step.pose in drawn:
            return step
        bent = _arms((82, .4)) if step.pose == "thai_elbow" else step.hold  # its stand-in punches
        return replace(step, pose=STAND_INS.get(step.pose, step.pose), hold=step.hold or bent)

    return {name: replace(c, steps=[drawn_step(s) for s in c.steps]) for name, c in clips.items()}


def in_tempo(clip: Clip, tempo: float) -> Clip:
    if tempo == 1:
        return clip
    return replace(clip, steps=[
        replace(s, ms=max(20, round(s.ms * tempo))) if s.phase in ("startup", "recovery") else s
        for s in clip.steps])


# --- in-between drawings ------------------------------------------------------------------------
# These turn or roll instead; in "win" the back shows and the arm goes up past the face.
_ROUND = {"spin_1", "spin_2", "spin_3", "spin_4", "tuck", "lying", "win"}
APART = {"lobo": ("high_kick",), "gorila": ("high_kick",)}  # the arm crosses the hip
_FROM_STAND = {"strong_1", "fierce_1", "upper_1", "chamber", "ball_1", "dash", "hit_high"}
_SHARES: dict[str, tuple[tuple[float, int], ...]] = {
    "start": ((0.5, 24),), "hit": ((0.55, 20),), "next": ((0.5, 20),), "back": ((0.4, 26), (0.78, 28)),
    "calm": ((0.5, 26),)}


def fluid(clip: Clip, carry: Hold | None = None, apart: Collection[str] = ()) -> Clip:
    """Add the drawings between the key poses. They take their time from the poses, so nothing slows.

    ``carry`` is how a fighter who stands still holds a weapon. A pose in ``apart`` is reached at once,
    because this body looks torn on the way to it.
    """
    if clip.loop:
        return clip
    steps = list(clip.steps)
    if clip.strike and steps[0].pose in _FROM_STAND:
        steps.insert(0, replace(steps[0], pose="idle", ms=0, dx=0, dy=0, rot=0, sx=1, sy=1, hold=carry,
                                glow=0, aura=0, flash=0,
                                strike=None, trail=None))
    if steps[-1].pose == "idle3" and clip.strike:
        steps.append(replace(steps[-1], pose="idle", ms=26, dx=0, rot=0, sx=1, sy=1, hold=carry))
    out: list[Step] = []
    for i, step in enumerate(steps):
        last = steps[i - 1] if i else None
        spare = step.ms
        if last and _bends(last, step) and not {last.pose, step.pose} & set(apart):
            kind = ("calm" if step.phase is None else "back" if step.phase == "recovery"
                    else "start" if step.phase == "startup"
                    else "hit" if last.phase == "startup" else "next")
            for share, ms in _SHARES[kind]:
                if kind != "hit" and spare - ms < 22:
                    break
                spare -= 0 if kind == "hit" else ms
                out.append(_between(last, step, share, ms))
        if spare:
            out.append(replace(step, ms=spare))
    return replace(clip, steps=out)


def _bends(a: Step, b: Step) -> bool:
    if a.pose == b.pose and a.hold == b.hold:
        return False
    return not {a.pose, b.pose} & _ROUND and abs(a.rot - b.rot) <= 45


def _between(a: Step, b: Step, t: float, ms: int) -> Step:
    def mix(x: float, y: float) -> float:
        return x + (y - x) * t

    return replace(
        b, pose=a.pose, into=b.pose, share=t, ms=ms, dx=mix(a.dx, b.dx), dy=mix(a.dy, b.dy),
        rot=mix(a.rot, b.rot), sx=mix(a.sx, b.sx), sy=mix(a.sy, b.sy), breath=0, glow=0,
        aura=mix(a.aura, b.aura), flash=0,
        phase="startup" if b.phase == "active" and a.phase == "startup" else b.phase,
        hold=None, ends=(a.hold, b.hold))


def drawings() -> set[str]:
    return {s.pose for body in ("atletico", *_STYLE_OF) for clip in moves_of(body).values()
            for s in clip.steps}
