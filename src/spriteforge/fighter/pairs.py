"""What the second pair of arms does while the first one fights.

Four arms work together: while one strikes, another winds up, guards or balances the body.
"""

from __future__ import annotations

from dataclasses import dataclass

from spriteforge.fighter.clips import Reach, Step

Ends = tuple[Reach, Reach]  # near arm, far arm; degrees above the horizon


@dataclass(frozen=True)
class LowerPair:
    """The lower arms in one step. Without ends of their own they follow the upper ones."""

    first: Ends | None = None
    second: Ends | None = None
    share: float = 0
    follow: float = 0.4


def _pair(near: tuple[float, float], far: tuple[float, float]) -> Ends:
    return Reach(*near), Reach(*far)


_LOWER: dict[str, Ends] = {
    "jab": _pair((-108, .74), (-26, .92)), "strong_1": _pair((-112, .8), (-24, .84)),
    "strong_2": _pair((-62, .56), (-14, .98)), "fierce_1": _pair((-114, .84), (-52, .7)),
    "fierce_2": _pair((-24, .98), (-10, .98)), "fierce_3": _pair((-40, .98), (-26, .98)),
    "lunge": _pair((-22, .98), (-150, .7)), "upper_1": _pair((-112, .8), (-56, .74)),
    "upper_2": _pair((26, .94), (48, .96)), "dragon": _pair((-74, .74), (56, .96)),
    "low_jab": _pair((-66, .56), (-20, .98)), "ball_1": _pair((-110, .78), (-40, .66)),
    "ball_2": _pair((-20, .98), (-8, .98)), "throw": _pair((-22, .98), (-8, .98)),
    "air_punch": _pair((-62, .92), (-48, .96)), "guard": _pair((18, .6), (30, .66)),
    "guard_low": _pair((18, .6), (30, .66)), "hit_high": _pair((-34, .9), (8, .94)),
    "hit_low": _pair((-72, .6), (-58, .62)), "fall_1": _pair((24, .94), (48, .92)),
    "dash": _pair((-114, .86), (-34, .8)), "side_kick": _pair((-110, .86), (-30, .72)),
    "high_kick": _pair((-110, .86), (-30, .72)), "taunt": _pair((-104, .74), (-52, .6)),
    "win": _pair((-104, .74), (-46, .6)),
}


def lower_pair(step: Step, armed: bool) -> LowerPair:
    if step.hold or any(step.ends):  # the arms left the pose, so the lower ones go along with them
        return LowerPair(follow=0.4 if armed else 0.7)
    return LowerPair(_LOWER.get(step.pose), _LOWER.get(step.into or step.pose), step.share)
