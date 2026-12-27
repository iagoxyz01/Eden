"""How each kind of weapon is carried and used: cuts, thrusts, swings and whirls.

A hold gives the hand, the direction of the weapon and the place of the second hand. The drawings
between two holds move the weapon along the arc between them, so an attack is one clean swing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from spriteforge.fighter.clips import Clip, Hold, Reach, Step, in_tempo, supreme
from spriteforge.fighter.clips import make_step as _s
from spriteforge.fighter.clips import make_strike as _strike

_BLADE = "blade_r"
_LEGS = {
    "chamber",
    "chamber_2",
    "kick_end",
    "short",
    "side_kick",
    "high_kick",
    "axe_1",
    "axe_2",
    "knee",
    "low_kick",
    "sweep",
    "air_kick",
    "dash",
}
_HURT = {"hit_high", "hit_low", "fall_1", "rise", "backdash"}
_SPINS = {"spin_1", "spin_2", "spin_3", "spin_4"}
_FREE = {"ball_1", "ball_2", "throw"}  # the far hand has something else to do


def _h(
    near: float,
    reach: float,
    blade: float,
    two: float | None = None,
    far: tuple[float, float] | None = None,
    behind: bool = False,
) -> Hold:
    return Hold(Reach(near, reach), blade, two, Reach(*far) if far else None, behind)


@dataclass(frozen=True)
class Style:
    """The way of one weapon."""

    stance: Hold
    kick: Hold  # out of the way of the legs
    hurt: Hold
    whirl: Hold
    guard: Hold
    low: Hold  # crouching or rolled up
    show: Hold  # raised in victory
    rest: Hold  # taunting
    clips: Callable[[], dict[str, Clip]]
    extras: tuple[str, ...]
    tempo: float = 1.0

    def carry(self, pose: str) -> Hold:
        """How the weapon is held while a pose does something else."""
        if pose in _FREE:
            return replace(self.kick, far=Reach(-125, 0.6) if pose == "ball_1" else Reach(3, 0.95))
        if pose in _LEGS:
            return self.kick
        if pose in _HURT:
            return self.hurt
        if pose in _SPINS:
            return self.whirl
        return {
            "guard": self.guard,
            "guard_low": self.guard,
            "crouch": self.low,
            "tuck": self.low,
            "low_jab": self.low,
            "jump_top": self.low,
            "win": self.show,
            "taunt": self.rest,
            "lying": replace(self.hurt, near=Reach(35, 0.8), blade=8),
        }.get(pose, self.stance)


def _swing(wind: Sequence[Step], hits: Sequence[Step], after: Sequence[Step]) -> Clip:
    return _strike(list(wind), list(hits), list(after), _BLADE)


# --- swords ---------------------------------------------------------------------------------------
_TWO = 0.1  # the far hand holds the handle below the guard, the near one its end


def _sword() -> dict[str, Clip]:
    cut = (
        _s("fierce_3", 34, 0.05, hold=_h(-18, 0.93, -14, _TWO), sx=1.03),
        _s("fierce_3", 90, 0.04, hold=_h(-46, 0.9, -46, _TWO)),
    )
    high = _h(104, 0.9, 146, _TWO, behind=True)
    rise = (
        _s("strong_2", 34, 0.05, hold=_h(18, 0.95, 34, _TWO), sx=1.03),
        _s("strong_2", 80, 0.04, hold=_h(52, 0.92, 78, _TWO)),
    )
    low = _h(-112, 0.82, -152, None, (-30, 0.6))
    back = _s("idle3", 55, 0.01)
    return {
        "light_punch": _swing(
            [_s("strong_1", 36, hold=_h(58, 0.7, 112, _TWO))],
            [
                _s("strong_2", 30, 0.03, hold=_h(2, 0.9, 8, _TWO)),
                _s("strong_2", 55, 0.03, hold=_h(-14, 0.9, -12, _TWO)),
            ],
            [back],
        ),
        "medium_punch": _swing([_s("fierce_1", 55, -0.02, hold=low)], rise, [back]),
        "heavy_punch": _swing(
            [
                _s("strong_1", 50, -0.02, hold=high),
                _s("fierce_1", 55, -0.03, hold=replace(high, blade=162)),
            ],
            cut,
            [_s("fierce_3", 40, 0.02, hold=_h(-50, 0.85, -52, _TWO)), back],
        ),
        "hook_punch": _swing(
            [_s("strong_1", 45, -0.02, hold=_h(150, 0.8, 176, None, (20, 0.7), True))],
            [
                _s("fierce_2", 34, 0.05, hold=_h(6, 0.97, 14, None, (-150, 0.7)), sx=1.04),
                _s("fierce_2", 80, 0.05, hold=_h(-8, 0.97, -14, None, (-150, 0.7))),
            ],
            [back],
        ),
        "uppercut": _swing(
            [_s("upper_1", 60, sy=0.97, hold=_h(-104, 0.85, -128, None, (-40, 0.6)))],
            [
                _s("upper_2", 34, 0.03, 0.02, hold=_h(24, 0.96, 40), sy=1.04),
                _s("upper_2", 90, 0.03, hold=_h(82, 0.96, 98)),
            ],
            [_s("idle", 55)],
        ),
        "crouch_light_punch": _swing(
            [_s("crouch", 32, hold=_h(-80, 0.5, 4, None, (0, 0.6)))],
            [
                _s("low_jab", 34, 0.03, hold=_h(-4, 0.97, -2, None, (-120, 0.5))),
                _s("low_jab", 55, 0.02, hold=_h(-4, 0.97, -4, None, (-120, 0.5))),
            ],
            [_s("crouch", 45)],
        ),
        "crouch_heavy_punch": _swing(
            [_s("crouch", 50, hold=_h(-110, 0.8, -150, None, (-20, 0.6)))],
            [
                _s("upper_1", 34, 0.03, hold=_h(10, 0.95, 20, _TWO)),
                _s("upper_2", 90, 0.03, hold=_h(76, 0.96, 88, _TWO)),
            ],
            [_s("crouch", 60)],
        ),
        "air_punch": _swing(
            [_s("jump_top", 40, hold=high)],
            [
                _s("air_punch", 40, hold=_h(-14, 0.95, -10, _TWO)),
                _s("air_punch", 120, hold=_h(-52, 0.92, -58, _TWO)),
            ],
            [_s("jump_down", 70)],
        ),
        "special_projectile": _swing(
            [
                _s("fierce_1", 70, -0.03, hold=_h(-124, 0.8, 190, None, (10, 0.6))),
                _s("fierce_1", 60, -0.04, hold=_h(-128, 0.82, 200, None, (10, 0.6))),
            ],
            [
                _s("fierce_2", 34, 0.07, hold=_h(2, 0.97, -4, None, (-140, 0.7)), sx=1.04),
                _s("fierce_2", 120, 0.06, hold=_h(24, 0.97, 40, None, (-140, 0.7))),
            ],
            [_s("strong_2", 60, 0.02), back],
        ),
        "special_uppercut": _swing(
            [_s("upper_1", 60, sy=0.96, hold=_h(-112, 0.85, -140, None, (-40, 0.6)))],
            [
                _s("dragon", 40, 0.03, sy=1.04, hold=_h(20, 0.97, 30)),
                _s("dragon", 60, 0.03, hold=_h(74, 0.97, 84), trail=_BLADE),
                _s("dragon", 80, 0.03, rot=-4, hold=_h(92, 0.97, 110)),
            ],
            [_s("jump_down", 60), _s("crouch", 55)],
        ),
        "special_spin_kick": whirl(2),
        "special_rush": _swing(
            [
                _s("crouch", 60, -0.04, hold=_h(-100, 0.5, 186, _TWO)),
                _s("dash", 45, -0.03, hold=_h(-104, 0.5, 190, _TWO)),
            ],
            [
                _s("dash", 40, 0.04, hold=_h(-96, 0.5, 184, _TWO), sx=1.06),
                _s("lunge", 40, 0.12, hold=_h(4, 0.98, 6, None, (-140, 0.7)), sx=1.05, trail=_BLADE),
                _s("lunge", 110, 0.12, hold=_h(30, 0.97, 44, None, (-140, 0.7))),
            ],
            [_s("strong_2", 60, 0.05), back],
        ),
        "special_barrage": _swing(
            [_s("strong_1", 45, hold=high)],
            [
                _s("fierce_3", 48, 0.04, hold=_h(-34, 0.92, -34, _TWO)),
                _s("strong_2", 48, 0.06, hold=_h(48, 0.92, 72, _TWO), trail=_BLADE),
                _s("fierce_2", 48, 0.08, hold=_h(-20, 0.95, -20, _TWO), trail=_BLADE),
                _s("strong_2", 48, 0.09, hold=_h(60, 0.92, 92, _TWO), trail=_BLADE),
                _s("lunge", 36, 0.12, hold=_h(0, 0.97, 0, None, (-150, 0.7)), trail=_BLADE),
                _s("lunge", 90, 0.13, hold=_h(0, 0.97, 0, None, (-150, 0.7))),
            ],
            [_s("strong_2", 55, 0.05), back],
        ),
    }


def whirl(turns: int, blade: float = 0) -> Clip:
    """The fighter turns with the weapon stretched out."""
    ahead, behind = _h(4, 0.97, blade + 4, None, (150, 0.7)), _h(176, 0.97, 176 - blade, None, (30, 0.7))
    around: list[Step] = []
    for i in range(turns):
        around += [
            _s("strong_2", 38, 0.02, hold=ahead, trail=_BLADE if i else None),
            _s("spin_2", 34, 0.03, hold=_h(-40, 0.6, -30)),
            _s("spin_3", 38, 0.03, hold=behind, trail=_BLADE),
            _s("spin_4", 34, 0.02, hold=replace(behind, near=Reach(-140, 0.6), blade=210)),
        ]
    return _swing(
        [_s("strong_1", 55, -0.02, hold=replace(behind, behind=True))],
        [*around, _s("fierce_2", 90, 0.05, hold=ahead, trail=_BLADE)],
        [_s("strong_2", 50, 0.02), _s("idle3", 55)],
    )


# --- poles ----------------------------------------------------------------------------------------
_GRIP = 0.2  # the far hand holds the pole in front of the near one


def _pole() -> dict[str, Clip]:
    back = _s("idle3", 50)
    ready = _h(-150, 0.55, 4, _GRIP)
    out = _h(-4, 0.93, 0, None, (-150, 0.55))
    both = _h(-24, 0.62, 0, _GRIP)
    return {
        "light_punch": _swing(
            [_s("strong_1", 34, hold=ready)],
            [_s("strong_2", 30, 0.03, hold=both), _s("strong_2", 50, 0.03, hold=both)],
            [back],
        ),
        "medium_punch": _swing(
            [_s("strong_1", 50, -0.02, hold=ready)],
            [_s("fierce_2", 32, 0.05, hold=out, sx=1.03), _s("fierce_2", 75, 0.05, hold=out)],
            [back],
        ),
        "heavy_punch": _swing(
            [
                _s("strong_1", 50, -0.02, hold=_h(96, 0.85, 150, -0.16, behind=True)),
                _s("fierce_1", 45, -0.03, hold=_h(100, 0.88, 160, -0.16, behind=True)),
            ],
            [
                _s("fierce_3", 34, 0.05, hold=_h(-10, 0.92, -4, -0.16)),
                _s("fierce_3", 95, 0.05, hold=_h(-40, 0.9, -32, -0.16), sy=0.98),
            ],
            [_s("fierce_3", 40, 0.02, hold=_h(-46, 0.8, -28, -0.16)), back],
        ),
        "hook_punch": _swing(
            [_s("strong_1", 50, -0.02, hold=_h(170, 0.7, 178, None, (10, 0.7), True))],
            [
                _s("strong_2", 32, 0.04, hold=_h(6, 0.95, 20, None, (-150, 0.6))),
                _s("strong_2", 80, 0.04, hold=_h(-14, 0.95, -20, None, (-150, 0.6))),
            ],
            [back],
        ),
        "uppercut": _swing(
            [_s("upper_1", 55, hold=_h(-120, 0.8, -40, None, (-30, 0.6)), sy=0.97)],
            [
                _s("upper_2", 34, 0.03, 0.02, hold=_h(20, 0.9, 50), sy=1.03),
                _s("upper_2", 85, 0.03, hold=_h(74, 0.9, 84)),
            ],
            [_s("idle", 50)],
        ),
        "crouch_light_punch": _swing(
            [_s("crouch", 32, hold=_h(-150, 0.5, -6, _GRIP))],
            [
                _s("low_jab", 32, 0.03, hold=_h(-14, 0.93, -8, None, (-140, 0.5))),
                _s("low_jab", 55, 0.03, hold=_h(-14, 0.93, -8, None, (-140, 0.5))),
            ],
            [_s("crouch", 45)],
        ),
        "crouch_heavy_punch": _swing(
            [_s("crouch", 45, hold=_h(-150, 0.55, 30, _GRIP))],
            [
                _s("upper_1", 34, 0.03, hold=_h(30, 0.93, 52, None, (-140, 0.5))),
                _s("upper_1", 90, 0.03, hold=_h(38, 0.96, 58, None, (-140, 0.5))),
            ],
            [_s("crouch", 55)],
        ),
        "sweep": _swing(
            [_s("crouch", 50, hold=_h(-150, 0.8, 200, None, (0, 0.6)))],
            [
                _s("low_jab", 34, 0.03, hold=_h(-40, 0.95, -24, None, (-140, 0.5))),
                _s("low_jab", 90, 0.03, hold=_h(-24, 0.95, -14, None, (-140, 0.5))),
            ],
            [_s("crouch", 55)],
        ),
        "air_punch": _swing(
            [_s("jump_top", 40, hold=_h(120, 0.6, -30, None, (10, 0.6)))],
            [
                _s("air_punch", 40, hold=_h(-36, 0.95, -44, None, (110, 0.5))),
                _s("air_punch", 120, hold=_h(-36, 0.97, -46, None, (110, 0.5))),
            ],
            [_s("jump_down", 65)],
        ),
        "special_projectile": _swing(
            [
                _s("strong_1", 60, -0.03, hold=ready),
                _s("fierce_1", 60, -0.04, hold=replace(ready, near=Reach(-155, 0.7))),
            ],
            [_s("fierce_2", 34, 0.07, hold=out, sx=1.05), _s("fierce_2", 120, 0.06, hold=out)],
            [_s("strong_2", 55, 0.02), back],
        ),
        "special_uppercut": _swing(
            [_s("upper_1", 55, sy=0.96, hold=_h(-120, 0.8, -50, None, (-30, 0.6)))],
            [
                _s("dragon", 40, 0.03, hold=_h(24, 0.92, 56), sy=1.03),
                _s("dragon", 60, 0.03, hold=_h(76, 0.95, 88), trail=_BLADE),
                _s("dragon", 75, 0.03, hold=_h(88, 0.95, 100), rot=-4),
            ],
            [_s("jump_down", 55), _s("crouch", 50)],
        ),
        "special_spin_kick": propeller(9),
        "special_rush": _swing(
            [_s("strong_1", 55, -0.04, hold=ready), _s("dash", 45, -0.02, hold=_h(-96, 0.5, 0, _GRIP))],
            [
                _s("dash", 50, 0.04, hold=_h(-80, 0.5, 0, _GRIP), sx=1.05),
                _s("dash", 50, 0.07, hold=_h(-80, 0.5, 0, _GRIP)),
                _s("lunge", 34, 0.12, hold=out, sx=1.05, trail=_BLADE),
                _s("lunge", 90, 0.12, hold=out),
            ],
            [_s("strong_2", 55, 0.05), back],
        ),
        "special_barrage": thrusts(((0, 0), (14, 12), (-18, -14), (6, 5)), ready, out),
    }


def thrusts(ways: Sequence[tuple[float, float]], ready: Hold, out: Hold) -> Clip:
    """Quick stabs at different heights, and a strong one to finish."""
    hits = []
    for i, (reach, blade) in enumerate(ways):
        hits += [
            _s(
                "strong_2",
                44,
                0.03 + 0.02 * i,
                hold=replace(out, near=Reach(reach, 0.95), blade=blade),
                trail=_BLADE,
            ),
            _s("strong_2", 30, 0.02 + 0.02 * i, hold=replace(ready, near=Reach(-60, 0.4), blade=blade)),
        ]
    hits += [
        _s("lunge", 34, 0.13, hold=out, sx=1.05, trail=_BLADE),
        _s("lunge", 85, 0.13, hold=out),
    ]
    return _swing(
        [_s("strong_1", 45, -0.01, hold=ready)], hits, [_s("strong_2", 50, 0.04), _s("idle3", 50)]
    )


def propeller(steps: int) -> Clip:
    """The pole turns in front of the body like a wheel."""
    around = [
        _s(
            "strong_2",
            30,
            0.03,
            hold=_h(-4 + 8 * (i % 2), 0.72, 100 - 60 * i, None, (-150, 0.6)),
            trail=_BLADE if i else None,
        )
        for i in range(steps)
    ]
    return _swing(
        [_s("strong_1", 50, hold=_h(-20, 0.6, 130, None, (-150, 0.6)))],
        [
            *around,
            _s(
                "fierce_3",
                85,
                0.06,
                hold=_h(-20, 0.93, 100 - 60 * steps, None, (-150, 0.6)),
                trail=_BLADE,
            ),
        ],
        [_s("strong_2", 50, 0.02, hold=_h(-30, 0.6, 100 - 60 * steps, None, (-40, 0.6)))],
    )


# --- hammers, axes and clubs ----------------------------------------------------------------------
def _heavy() -> dict[str, Clip]:
    back = _s("idle3", 60)
    high = _h(100, 0.92, 140, _TWO, behind=True)
    floor = (
        _s("fierce_3", 34, 0.06, hold=_h(-12, 0.95, -6, _TWO), sx=1.03),
        _s("fierce_3", 40, 0.06, hold=_h(-46, 0.92, -40, _TWO), sy=0.95),
        _s("fierce_3", 90, 0.06, hold=_h(-46, 0.92, -38, _TWO), sy=0.98),
    )
    return {
        "light_punch": _swing(
            [_s("strong_1", 40, hold=_h(-90, 0.45, 30, _TWO))],
            [
                _s("strong_2", 32, 0.04, hold=_h(-10, 0.85, 18, _TWO)),
                _s("strong_2", 60, 0.04, hold=_h(-10, 0.88, 12, _TWO)),
            ],
            [back],
        ),
        "medium_punch": _swing(
            [_s("strong_1", 60, -0.02, hold=_h(158, 0.8, 184, None, (10, 0.7), True))],
            [
                _s("fierce_2", 34, 0.05, hold=_h(6, 0.96, 16, None, (-150, 0.7)), sx=1.03),
                _s("fierce_2", 85, 0.05, hold=_h(-14, 0.95, -18, None, (-150, 0.7))),
            ],
            [back],
        ),
        "heavy_punch": _swing(
            [
                _s("strong_1", 50, -0.02, hold=high),
                _s("taunt", 60, -0.02, hold=replace(high, blade=158), sy=1.02),
            ],
            floor,
            [_s("fierce_3", 45, 0.03, hold=_h(-50, 0.8, -30, _TWO)), back],
        ),
        "hook_punch": whirl(1),
        "uppercut": _swing(
            [_s("upper_1", 65, sy=0.96, hold=_h(-114, 0.9, -146, _TWO))],
            [
                _s("upper_2", 34, 0.04, 0.02, hold=_h(18, 0.95, 30, _TWO), sy=1.04),
                _s("upper_2", 95, 0.04, hold=_h(80, 0.95, 104, _TWO)),
            ],
            [_s("idle", 60)],
        ),
        "crouch_light_punch": _swing(
            [_s("crouch", 36, hold=_h(-90, 0.5, 30, _TWO))],
            [
                _s("low_jab", 34, 0.03, hold=_h(-10, 0.93, 2, None, (-140, 0.5))),
                _s("low_jab", 60, 0.03, hold=_h(-16, 0.93, -8, None, (-140, 0.5))),
            ],
            [_s("crouch", 50)],
        ),
        "crouch_heavy_punch": _swing(
            [_s("crouch", 50, hold=high)],
            [
                _s("low_jab", 34, 0.04, hold=_h(-14, 0.94, -6, _TWO)),
                _s("low_jab", 95, 0.04, hold=_h(-40, 0.92, -30, _TWO), sy=0.97),
            ],
            [_s("crouch", 60)],
        ),
        "air_punch": _swing(
            [_s("jump_top", 45, hold=high)],
            [
                _s("air_punch", 40, hold=_h(-14, 0.95, -8, _TWO)),
                _s("air_punch", 120, hold=_h(-52, 0.92, -54, _TWO)),
            ],
            [_s("jump_down", 70)],
        ),
        "special_uppercut": _swing(
            [_s("upper_1", 65, sy=0.95, hold=_h(-116, 0.9, -150, _TWO))],
            [
                _s("dragon", 40, 0.04, sy=1.04, hold=_h(18, 0.96, 26, _TWO)),
                _s("dragon", 60, 0.04, hold=_h(72, 0.96, 86, _TWO), trail=_BLADE),
                _s("dragon", 75, 0.04, hold=_h(92, 0.95, 118, _TWO), rot=-4),
            ],
            [_s("jump_down", 60), _s("crouch", 60)],
        ),
        "special_spin_kick": whirl(2),
        "special_rush": _swing(
            [
                _s("strong_1", 55, -0.04, hold=high),
                _s("dash", 45, 0.0, hold=_h(140, 0.7, 170, _TWO, behind=True)),
            ],
            [
                _s("dash", 45, 0.06, hold=_h(140, 0.7, 170, _TWO, behind=True), sx=1.05),
                *(replace(s, dx=0.12, trail=_BLADE if i == 0 else None) for i, s in enumerate(floor)),
            ],
            [_s("fierce_3", 45, 0.06, hold=_h(-50, 0.8, -30, _TWO)), back],
        ),
        "special_barrage": _swing(
            [_s("strong_1", 50, hold=high)],
            [
                _s("fierce_3", 60, 0.04, hold=_h(-34, 0.93, -28, _TWO)),
                _s("strong_2", 60, 0.07, hold=_h(70, 0.92, 100, _TWO), trail=_BLADE),
                _s("fierce_2", 60, 0.09, hold=_h(-16, 0.95, -12, _TWO), trail=_BLADE),
                _s("taunt", 55, 0.09, hold=high),
                *(replace(s, dx=0.12, trail=_BLADE if i == 0 else None) for i, s in enumerate(floor)),
            ],
            [back],
        ),
    }


# --- chainsaws ------------------------------------------------------------------------------------
_SAW = 0.24  # the far hand holds the handle on top of the engine


def _saw() -> dict[str, Clip]:
    """Swings with both hands on the engine, and a blade that stays in and shakes as it grinds."""
    both = {name: replace(clip, steps=[
        replace(s, hold=replace(s.hold, two=_SAW, far=None)) if s.hold else s for s in clip.steps])
        for name, clip in _heavy().items()}
    back = _s("idle3", 60)
    pull = _h(-92, 0.5, 12, _SAW)

    def grind(pose: str, times: int, blade: float, dx: float, last: int = 60) -> list[Step]:
        return [_s(pose, last if i == times - 1 else 34, dx + 0.012 * i,
                   hold=_h(blade - 72 + 4 * (i % 2), 0.6 + 0.03 * (i % 2), blade + 5 * (i % 2), _SAW),
                   strike=_BLADE) for i in range(times)]

    return both | {
        "light_punch": _swing([_s("strong_1", 44, hold=pull)], grind("strong_2", 2, 4, 0.04), [back]),
        "crouch_light_punch": _swing([_s("crouch", 40, hold=pull)], grind("low_jab", 2, 0, 0.03),
                                     [_s("crouch", 50)]),
        "special_barrage": _swing(
            [_s("strong_1", 60, -0.02, hold=_h(-100, 0.5, 40, _SAW))],
            [*grind("strong_2", 6, 8, 0.05), *grind("lunge", 4, 18, 0.14, 90)],
            [_s("strong_2", 50, 0.08), back],
        ),
        "special_rush": _swing(
            [_s("crouch", 60, -0.03, hold=pull), _s("dash", 45, 0.04, hold=pull)],
            [_s("dash", 45, 0.1, hold=pull, sx=1.04), *grind("lunge", 5, 6, 0.16, 90)],
            [_s("strong_2", 50, 0.1), back],
        ),
    }


# --- scythes --------------------------------------------------------------------------------------
def _scythe() -> dict[str, Clip]:
    out = _heavy()
    pole, back = 0.2, _s("idle3", 55)
    out |= {
        "light_punch": _swing(
            [_s("strong_1", 38, hold=_h(-70, 0.5, 100, pole))],
            [
                _s("strong_2", 32, 0.04, hold=_h(-10, 0.85, 30, None, (-150, 0.6))),
                _s("strong_2", 60, 0.04, hold=_h(-14, 0.9, 14, None, (-150, 0.6))),
            ],
            [back],
        ),
        "medium_punch": _swing(
            [_s("strong_1", 55, -0.02, hold=_h(150, 0.7, 172, None, (10, 0.7), True))],
            [
                _s("fierce_2", 34, 0.05, hold=_h(6, 0.95, 20, None, (-150, 0.7)), sx=1.03),
                _s("fierce_2", 60, 0.05, hold=_h(-16, 0.95, -14, None, (-150, 0.7))),
                _s("strong_2", 60, 0.02, hold=_h(-40, 0.5, -6, pole)),
            ],
            [back],
        ),
        "sweep": _swing(
            [_s("crouch", 50, hold=_h(-150, 0.8, 200, None, (0, 0.6)))],
            [
                _s("low_jab", 34, 0.03, hold=_h(-44, 0.95, -22, None, (-140, 0.5))),
                _s("low_jab", 90, 0.03, hold=_h(-20, 0.95, -4, None, (-140, 0.5))),
            ],
            [_s("crouch", 55)],
        ),
    }
    return out


# --- daggers --------------------------------------------------------------------------------------
def _dagger() -> dict[str, Clip]:
    back, guard = _s("idle3", 42), (-6, 0.62)
    near = _h(-140, 0.45, 10, None, guard)
    stab = _h(2, 0.98, 2, None, (-120, 0.5))
    return {
        "light_punch": _swing(
            [_s("strong_1", 28, hold=near)],
            [_s("strong_2", 28, 0.04, hold=stab), _s("strong_2", 45, 0.04, hold=stab)],
            [back],
        ),
        "medium_punch": _swing(
            [_s("strong_1", 40, hold=_h(118, 0.6, 150, None, guard))],
            [
                _s("strong_2", 28, 0.05, hold=_h(-4, 0.95, -20, None, guard)),
                _s("strong_2", 60, 0.05, hold=_h(-50, 0.85, -80, None, guard)),
            ],
            [back],
        ),
        "heavy_punch": _swing(
            [_s("fierce_1", 45, -0.02, hold=_h(-150, 0.6, 20, None, guard))],
            [_s("fierce_2", 30, 0.09, hold=stab, sx=1.05), _s("fierce_2", 80, 0.09, hold=stab)],
            [back],
        ),
        "hook_punch": _swing(
            [_s("strong_1", 40, hold=_h(-110, 0.6, -140, None, guard))],
            [
                _s("strong_2", 28, 0.05, hold=_h(10, 0.95, 30, None, guard)),
                _s("strong_2", 60, 0.05, hold=_h(60, 0.9, 110, None, guard)),
            ],
            [back],
        ),
        "uppercut": _swing(
            [_s("upper_1", 50, hold=_h(-110, 0.7, -60, None, (-30, 0.6)))],
            [
                _s("upper_2", 30, 0.03, 0.02, hold=_h(30, 0.96, 50), sy=1.04),
                _s("upper_2", 80, 0.03, hold=_h(82, 0.97, 90)),
            ],
            [_s("idle", 45)],
        ),
        "crouch_light_punch": _swing(
            [_s("crouch", 28, hold=near)],
            [_s("low_jab", 28, 0.03, hold=stab), _s("low_jab", 45, 0.03, hold=stab)],
            [_s("crouch", 36)],
        ),
        "crouch_heavy_punch": _swing(
            [_s("crouch", 38, hold=_h(-120, 0.7, -80, None, guard))],
            [
                _s("upper_1", 30, 0.03, hold=_h(10, 0.95, 20, None, guard)),
                _s("upper_2", 75, 0.03, hold=_h(76, 0.97, 84)),
            ],
            [_s("crouch", 48)],
        ),
        "air_punch": _swing(
            [_s("jump_top", 34, hold=_h(110, 0.7, -60, None, guard))],
            [
                _s("air_punch", 34, hold=_h(-34, 0.97, -50, None, guard)),
                _s("air_punch", 110, hold=_h(-40, 0.97, -56, None, guard)),
            ],
            [_s("jump_down", 60)],
        ),
        "special_barrage": thrusts(((0, 0), (22, 20), (-20, -18), (10, 8), (-8, -6)), near, stab),
        "special_rush": _swing(
            [_s("crouch", 50, -0.03, hold=near)],
            [
                _s("dash", 45, 0.05, hold=_h(-100, 0.6, 170, None, guard), sx=1.06),
                _s("lunge", 30, 0.13, hold=stab, sx=1.05, trail=_BLADE),
                _s("lunge", 80, 0.13, hold=stab),
            ],
            [_s("strong_2", 45, 0.05), back],
        ),
        "special_uppercut": _swing(
            [_s("upper_1", 48, hold=_h(-112, 0.7, -70, None, (-30, 0.6)))],
            [
                _s("dragon", 36, 0.03, hold=_h(20, 0.97, 34), sy=1.04),
                _s("dragon", 60, 0.03, hold=_h(84, 0.97, 92), trail=_BLADE),
                _s("dragon", 60, 0.03, rot=-4, hold=_h(92, 0.97, 100)),
            ],
            [_s("jump_down", 50), _s("crouch", 45)],
        ),
    }


# --- guns -----------------------------------------------------------------------------------------
def _gun(
    aim: Callable[[float], Hold], ready: Hold, butt: Hold, burst: int, size: float,
    stand: str = "strong_2",
) -> dict[str, Clip]:
    """Shots at every height. ``aim`` gives the arms that point the gun at an angle."""
    back = _s("idle3", 45)

    def shots(
        pose: str, ways: Sequence[float], dx: float = 0.02, big: float = 1, last: int = 70,
    ) -> list[Step]:
        """Fire, and the kick of the gun that lifts it."""
        out = []
        for i, way in enumerate(ways):
            kick = aim(way + 9 * big)
            kick = replace(kick, near=replace(kick.near, reach=kick.near.reach * 0.93))
            out += [_s(pose, 34, dx, hold=aim(way), shot=size * big, strike=_BLADE),
                    _s(pose, 40 if i < len(ways) - 1 else last, dx - 0.012 * big, hold=kick)]
        return out

    def fire(before: Sequence[Step], hits: Sequence[Step], after: Sequence[Step]) -> Clip:
        return _strike(list(before), list(hits), list(after), _BLADE, False)

    roll = [_s("tuck", 34, 0.02, 0.03, rot=r, hold=ready) for r in (60, 140, 220, 300)]
    low = replace(aim(0), near=replace(aim(0).near, angle=aim(0).near.angle + 4))
    return {
        "light_punch": fire([_s("strong_1", 30, hold=ready)], shots(stand, (0,), last=50), [back]),
        "medium_punch": _swing(
            [_s("strong_1", 45, hold=ready)],
            [_s("strong_2", 30, 0.05, hold=butt), _s("strong_2", 65, 0.05, hold=butt)], [back]),
        "heavy_punch": fire(
            [_s("strong_1", 60, hold=ready), _s(stand, 40, hold=aim(0))],
            shots(stand, (0,) * burst, big=1.25, last=90), [back]),
        "hook_punch": fire([_s("strong_1", 40, hold=ready)], shots(stand, (32,)), [back]),
        "uppercut": fire([_s("upper_1", 45, hold=ready)], shots(stand, (62,), big=1.15), [back]),
        "crouch_light_punch": fire(
            [_s("crouch", 30, hold=ready)], shots("low_jab", (0,), 0), [_s("crouch", 40)]),
        "crouch_heavy_punch": fire(
            [_s("crouch", 45, hold=ready)], shots("low_jab", (38, 38), 0, 1.15), [_s("crouch", 50)]),
        "air_punch": fire(
            [_s("jump_top", 34, hold=ready)], shots("air_punch", (-38,)), [_s("jump_down", 60)]),
        "special_barrage": fire(
            [_s("strong_1", 60, hold=ready)],
            shots(stand, (0, 6, -5, 10, -8, 3, 0), big=1.1), [back]),
        "special_rush": fire(
            [_s("crouch", 45, -0.03, hold=ready), _s("dash", 45, 0.06, hold=ready)],
            shots("lunge", (0, 4, -3), 0.12, 1.2, 90), [_s("strong_2", 45, 0.05), back]),
        "special_uppercut": fire(
            [_s("upper_1", 45, hold=ready), _s("jump_up", 45, 0, 0.1, hold=ready)],
            [replace(s, dy=0.22) for s in shots("air_punch", (-30, -44, -58), 0.02, 1.1)],
            [_s("jump_down", 55, 0, 0.08), _s("crouch", 45)]),
        "roll_shot": fire(
            [_s("crouch", 40, -0.02, hold=ready), *roll],
            [replace(s, hold=low) if s.shot else s for s in shots("low_jab", (0, 0), 0.06, 1.1)],
            [_s("crouch", 45), back]),
        "reload": Clip([
            _s("idle3", 90, hold=aim(-30)),
            _s("idle2", 120, hold=replace(ready, blade=40, far=Reach(-70, 0.5), two=None)),
            _s("idle2", 130, hold=replace(ready, blade=52, far=Reach(-25, 0.55), two=None)),
            _s("idle3", 90, hold=replace(ready, blade=30)), _s("idle", 90, hold=ready)]),
    }


def _pistol() -> dict[str, Clip]:
    guard = (-24, 0.5)
    return _gun(lambda way: _h(way, 0.97, way, None, guard), _h(-60, 0.5, 40, None, guard),
                _h(-30, 0.95, -50, None, guard), 2, 0.8)


def _two_pistols() -> dict[str, Clip]:
    """A pistol in each hand: they fire in turn, and in two directions at once."""
    ready = _h(-60, 0.5, 40, None, (-40, 0.55))
    back = _s("idle3", 45)

    def shots(
        pose: str, ways: Sequence[tuple[float, float]], dx: float = 0.02, big: float = 1,
        last: int = 70,
    ) -> list[Step]:
        """The near and the far gun fire in turn, each at its own angle."""
        out = []
        for i, (near, far) in enumerate(ways):
            mine = i % 2 == 0
            up = 8 * big
            aim = _h(near, 0.97, near, None, (far, 0.96))
            kick = (_h(near + up, 0.9, near + up, None, (far, 0.96)) if mine
                    else _h(near, 0.97, near, None, (far + up, 0.89)))
            out += [_s(pose, 34, dx, hold=aim, shot=0.8 * big, strike=_BLADE if mine else "blade_l"),
                    _s(pose, 34 if i < len(ways) - 1 else last, dx - 0.01 * big, hold=kick)]
        return out

    def fire(before: Sequence[Step], hits: Sequence[Step], after: Sequence[Step]) -> Clip:
        return _strike(list(before), list(hits), list(after), _BLADE, False)

    level, wide = (-2.0, 8.0), (24.0, -14.0)
    return _pistol() | {
        "light_punch": fire([_s("strong_1", 30, hold=ready)],
                            shots("strong_2", (level,), last=50), [back]),
        "heavy_punch": fire([_s("strong_1", 60, hold=ready)],
                            shots("strong_2", (level,) * 4, big=1.2, last=90), [back]),
        "crouch_light_punch": fire(
            [_s("crouch", 30, hold=ready)], shots("low_jab", (level, level), 0), [_s("crouch", 40)]),
        "air_punch": fire(
            [_s("jump_top", 34, hold=ready)], shots("air_punch", ((-34, -48), (-34, -48))),
            [_s("jump_down", 60)]),
        "special_barrage": fire(
            [_s("strong_1", 60, hold=ready)],
            shots("strong_2", (level, level, wide, wide, (38, 4), (-16, 30), level, level), big=1.1),
            [back]),
        "special_rush": fire(
            [_s("crouch", 45, -0.03, hold=ready), _s("dash", 45, 0.06, hold=ready)],
            shots("lunge", (level, level, wide, wide), 0.12, 1.2, 90), [_s("strong_2", 45, 0.05), back]),
    }


_FORE = 0.38  # the far hand holds a long gun under its barrel


def _long_gun(burst: int, size: float) -> Callable[[], dict[str, Clip]]:
    return lambda: _gun(lambda way: _h(way - 72, 0.36, way, 0.3), _h(-80, 0.45, -24, _FORE),
                        _h(-10, 0.8, 74, None, (-30, 0.6)), burst, size, "idle3")


# --- bow and arrow --------------------------------------------------------------------------------
_AWAY = (-34, 0.8)  # the hand with the bow while the body does something else


def _draw_bow(way: float, share: float = 1) -> Hold:
    """The string drawn to the chin, or a share of the way there, with the arrow at an angle."""
    rest, full = Reach(way - 6, 0.78, 0.3), Reach(50 + 0.3 * way, 0.32, 1)
    return Hold(rest.towards(full, share), way, 0.24 + 0.7 * share, nocked=True)


def _let_go(way: float) -> Hold:
    """The arrow has gone: the bow stays up and the hand flies back over the shoulder."""
    return Hold(Reach(100 + 0.3 * way, 0.42, 1), way, None, Reach(way + 2, 0.97))


def _bow() -> dict[str, Clip]:
    back = _s("idle3", 45)
    stand = "idle3"
    take = Hold(Reach(128, 0.5, 1), 8, None, Reach(-14, 0.85))  # a new arrow from behind the back

    def shot(pose: str, way: float, dx: float = 0, size: float = 1, last: int = 70) -> list[Step]:
        return [_s(pose, 40, dx, hold=_let_go(way), shot=size, strike=_BLADE),
                _s(pose, last, dx - 0.01 * size, hold=_let_go(way - 3))]

    def fire(before: Sequence[Step], hits: Sequence[Step], after: Sequence[Step]) -> Clip:
        return _strike(list(before), list(hits), list(after), _BLADE, False)

    def string(pose: str, way: float, ms: int = 45, dx: float = 0, held: int = 0) -> list[Step]:
        """Nock, draw and aim."""
        full = _draw_bow(way)
        return [_s(pose, ms, dx, hold=_draw_bow(way, 0)), _s(pose, ms, dx, hold=_draw_bow(way, 0.55)),
                _s(pose, ms + held, dx, hold=full)]

    def volley(pose: str, ways: Sequence[float], dx: float = 0, size: float = 1) -> list[Step]:
        """Arrow after arrow, with a short draw between them."""
        out: list[Step] = []
        for i, way in enumerate(ways):
            if i:
                out += [_s(pose, 34, dx, hold=_draw_bow(way, 0.2)),
                        _s(pose, 38, dx, hold=_draw_bow(way))]
            out += shot(pose, way, dx, size, 34 if i < len(ways) - 1 else 90)
        return out

    roll = [_s("tuck", 34, 0.02, 0.03, rot=r) for r in (60, 140, 220, 300)]
    sweep = [_s("strong_1", 50, hold=Hold(Reach(-60, 0.6), 60, None, Reach(100, 0.7))),
             _s("strong_2", 36, 0.04, hold=Hold(Reach(-120, 0.6), 0, None, Reach(20, 0.97))),
             _s("strong_2", 60, 0.05, hold=Hold(Reach(-130, 0.6), -30, None, Reach(-24, 0.97)))]
    return {
        "light_punch": fire([*string(stand, 0, 30)[:2], _s(stand, 40, hold=_draw_bow(0, 0.8))],
                            shot(stand, 0, last=50), [back]),
        "medium_punch": _swing(sweep[:1], sweep[1:], [back]),
        "heavy_punch": fire([_s(stand, 60, hold=take), *string(stand, 0, 45, held=70)],
                            shot(stand, 0, size=1.4, last=110), [back]),
        "hook_punch": fire(string(stand, 28, 36), shot(stand, 28), [back]),
        "uppercut": fire(string(stand, 58, 40), shot(stand, 58, size=1.15), [back]),
        "crouch_light_punch": fire(string("crouch", 0, 30), shot("crouch", 0), [_s("crouch", 40)]),
        "crouch_heavy_punch": fire(string("crouch", 38, 40, held=30), shot("crouch", 38, size=1.2),
                                   [_s("crouch", 50)]),
        "air_punch": fire(string("jump_top", -36, 34), shot("jump_top", -36), [_s("jump_down", 60)]),
        "special_barrage": fire([_s(stand, 60, hold=take), *string(stand, 0, 40)],
                                volley(stand, (0, 7, -5, 3), size=1.1), [back]),
        "special_rush": fire([_s("crouch", 45, -0.03), _s("dash", 45, 0.06),
                              *string("lunge", 0, 36, 0.1)],
                             volley("lunge", (0, 5), 0.1, 1.3), [_s("strong_2", 45, 0.05), back]),
        "special_uppercut": fire(
            [_s("crouch", 45), _s("jump_up", 45, 0, 0.1),
             *[replace(s, dy=0.22) for s in string("jump_top", -42, 36)]],
            [replace(s, dy=0.22) for s in volley("jump_top", (-42, -52), size=1.2)],
            [_s("jump_down", 55, 0, 0.08), _s("crouch", 45)]),
        "roll_shot": fire([_s("crouch", 40, -0.02), *roll, *string("crouch", 0, 30, 0.05)],
                          shot("crouch", 0, 0.05, 1.1), [_s("crouch", 45), back]),
        "reload": Clip([_s("idle3", 90), _s("idle2", 120, hold=take), _s("idle2", 90, hold=take),
                        _s("idle3", 100, hold=_draw_bow(-24, 0)), _s("idle", 90)]),
    }


# --- moves that only armed fighters have ----------------------------------------------------------
def _leap_cut() -> Clip:
    high = _h(100, 0.92, 140, _TWO, behind=True)
    return _swing(
        [
            _s("crouch", 50, sy=0.94),
            _s("jump_up", 45, 0.02, 0.16, hold=high),
            _s("jump_top", 60, 0.05, 0.36, hold=high),
        ],
        [
            _s("air_punch", 36, 0.10, 0.18, hold=_h(-10, 0.95, -4, _TWO)),
            _s("low_jab", 45, 0.12, hold=_h(-46, 0.92, -44, _TWO), sy=0.94, trail=_BLADE),
            _s("low_jab", 95, 0.12, hold=_h(-46, 0.92, -42, _TWO)),
        ],
        [_s("crouch", 60, 0.06), _s("idle3", 50)],
    )


def _backflip_cut() -> Clip:
    return _swing(
        [_s("crouch", 45, sy=0.94, hold=_h(-110, 0.8, -150))],
        [
            _s("dragon", 40, 0.02, 0.12, rot=-24, hold=_h(10, 0.96, 20)),
            _s("dragon", 40, 0.02, 0.22, rot=-60, hold=_h(70, 0.96, 84), trail=_BLADE),
            _s("tuck", 40, 0, 0.26, rot=-140),
            _s("tuck", 40, -0.02, 0.22, rot=-220),
        ],
        [_s("tuck", 40, -0.03, 0.12, rot=-300), _s("crouch", 50, -0.03), _s("idle3", 45)],
    )


def _vault() -> Clip:
    """Both feet forward, with the pole on the floor behind."""
    prop = _h(-100, 0.8, -100, None, (-130, 0.6))
    return _strike(
        [
            _s("strong_1", 45, hold=_h(-40, 0.8, -60, None, (-30, 0.6))),
            _s("jump_up", 45, 0.02, 0.10, hold=prop),
        ],
        [
            _s("air_kick", 45, 0.08, 0.20, rot=-6, hold=prop, sx=1.03),
            _s("air_kick", 110, 0.10, 0.20, rot=-10, hold=prop),
        ],
        [_s("jump_down", 50, 0.06, 0.06), _s("crouch", 45), _s("idle3", 45)],
        "ankle_r",
    )


def _quake() -> Clip:
    clip = _heavy()["heavy_punch"]
    return replace(
        clip,
        steps=[
            replace(s, ms=round(s.ms * 1.25), dy=0.02 if s.phase == "startup" else 0) for s in clip.steps
        ],
    )


def _reap() -> Clip:
    """A wide cut and a pull that brings the opponent closer."""
    return _swing(
        [_s("fierce_1", 65, -0.04, hold=_h(166, 0.85, 196, None, (10, 0.7), True))],
        [
            _s("fierce_2", 34, 0.08, hold=_h(4, 0.98, 10, None, (-150, 0.7)), sx=1.05),
            _s("fierce_2", 70, 0.08, hold=_h(-10, 0.98, -8, None, (-150, 0.7))),
            _s("strong_1", 60, -0.02, hold=_h(-60, 0.5, 0, 0.2), trail=_BLADE),
        ],
        [_s("idle3", 60)],
    )


def _roll_stab() -> Clip:
    guard = (-120, 0.5)
    return _swing(
        [_s("crouch", 40, -0.02)],
        [
            *(_s("tuck", 34, 0.02, 0.03, rot=r) for r in (60, 140, 220, 300)),
            _s("low_jab", 30, 0.08, hold=_h(10, 0.97, 14, None, guard), trail=_BLADE),
            _s("low_jab", 80, 0.08, hold=_h(12, 0.98, 16, None, guard)),
        ],
        [_s("crouch", 45), _s("idle3", 42)],
    )


EXTRA_ARMED: dict[str, Callable[[], Clip]] = {
    "leaping_cut": _leap_cut,
    "blade_dance": lambda: whirl(3),
    "backflip_cut": _backflip_cut,
    "pole_vault": _vault,
    "pole_wheel": lambda: propeller(15),
    "earthquake": _quake,
    "reap": _reap,
    "rolling_stab": _roll_stab,
}
GUN_MOVES = ("roll_shot", "reload")
_KIND = "Luta: golpes de arma"
LABELS = {
    "leaping_cut": ("Golpe em salto", _KIND),
    "blade_dance": ("Dança da arma", _KIND),
    "backflip_cut": ("Corte em mortal", _KIND),
    "pole_vault": ("Salto apoiado na haste", _KIND),
    "pole_wheel": ("Roda da haste", _KIND),
    "earthquake": ("Terremoto", _KIND),
    "reap": ("Colheita", _KIND),
    "rolling_stab": ("Rolamento com estocada", _KIND),
    "roll_shot": ("Rolamento com tiro", _KIND),
    "reload": ("Recarregar", _KIND),
}
TRAVEL = {
    "leaping_cut": 1.4,
    "blade_dance": 1.0,
    "backflip_cut": -0.6,
    "pole_vault": 1.4,
    "pole_wheel": 0.8,
    "rolling_stab": 2.2,
    "roll_shot": 1.6,
}

_SWORD = Style(
    stance=_h(-42, 0.56, 52, _TWO),
    kick=_h(-128, 0.8, 196, None, (-12, 0.62)),
    hurt=_h(-40, 0.75, 24, None, (-24, 0.7)),
    whirl=_h(-20, 0.85, 6),
    guard=_h(6, 0.62, 104, _TWO),
    low=_h(-34, 0.62, 46, _TWO),
    show=_h(80, 0.96, 92),
    rest=_h(-58, 0.9, -74),
    clips=_sword,
    extras=("leaping_cut", "blade_dance", "backflip_cut"),
)
_POLE = Style(
    stance=_h(-104, 0.5, 14, _GRIP),
    kick=_h(-120, 0.8, 160, None, (-12, 0.62)),
    hurt=_h(-50, 0.7, 50, None, (-24, 0.7)),
    whirl=_h(-20, 0.8, 10),
    guard=_h(-14, 0.5, 76, _GRIP),
    low=_h(-96, 0.5, 18, _GRIP),
    show=_h(64, 0.9, 90),
    rest=_h(-30, 0.7, 88),
    clips=_pole,
    extras=("pole_vault", "pole_wheel", "leaping_cut"),
)
_HEAVY = Style(
    stance=_h(-60, 0.5, 118, _TWO),
    kick=_h(-130, 0.7, 150, None, (-12, 0.62)),
    hurt=_h(-60, 0.8, -30, None, (-24, 0.7)),
    whirl=_h(-20, 0.85, 6),
    guard=_h(0, 0.6, 96, _TWO),
    low=_h(-50, 0.5, 100, _TWO),
    show=_h(76, 0.95, 94),
    rest=_h(-62, 0.9, -78),
    clips=_heavy,
    extras=("earthquake", "leaping_cut", "blade_dance"),
    tempo=1.06,
)
_SCYTHE = replace(
    _HEAVY,
    stance=_h(-80, 0.5, 76, 0.12),
    low=_h(-70, 0.5, 70, 0.12),
    clips=_scythe,
    guard=_h(-14, 0.5, 84, 0.12),
    rest=_h(-40, 0.7, 88),
    extras=("reap", "blade_dance", "leaping_cut"),
    tempo=1.0,
)
_CHAINSAW = replace(
    _HEAVY,
    stance=_h(-88, 0.45, 24, _SAW),
    guard=_h(-40, 0.5, 78, _SAW),
    low=_h(-84, 0.45, 20, _SAW),
    show=_h(70, 0.92, 88),
    rest=_h(-70, 0.6, 60),
    clips=_saw,
    tempo=1.08,
)
_DAGGER = Style(
    stance=_h(-46, 0.5, 30, None, (-8, 0.62)),
    kick=_h(-120, 0.7, 200, None, (-12, 0.62)),
    hurt=_h(-40, 0.7, 10, None, (-24, 0.7)),
    whirl=_h(-20, 0.9, 6),
    guard=_h(14, 0.5, 96, None, (4, 0.6)),
    low=_h(-50, 0.5, 20, None, (-10, 0.6)),
    show=_h(80, 0.96, 92),
    rest=_h(-20, 0.6, 60),
    clips=_dagger,
    extras=("rolling_stab", "backflip_cut", "leaping_cut"),
    tempo=0.9,
)


def _twins() -> dict[str, Clip]:
    """One blade in each hand: they strike one after the other, and together to finish."""
    ready, back = (-150, 0.55), _s("idle3", 45)
    out, high = (4, 0.96), (62, 0.92)
    both = _h(-6, 0.95, -4, None, (10, 0.96))
    return _dagger() | {
        "light_punch": _swing(
            [_s("strong_1", 30, hold=_h(-130, 0.5, 20, None, ready))],
            [
                _s("strong_2", 30, 0.04, hold=_h(2, 0.97, 2, None, ready)),
                _s("strong_2", 45, 0.05, hold=_h(-70, 0.6, 40, None, out)),
            ],
            [back],
        ),
        "medium_punch": _swing(
            [_s("strong_1", 45, hold=_h(112, 0.7, 150, None, (128, 0.7)))],
            [
                _s("strong_2", 28, 0.05, hold=_h(24, 0.95, 20, None, high)),
                _s("strong_2", 50, 0.06, hold=_h(-50, 0.88, -70, None, (-8, 0.95))),
            ],
            [back],
        ),
        "heavy_punch": _swing(
            [_s("fierce_1", 55, -0.02, hold=_h(118, 0.8, 160, None, (108, 0.8)))],
            [
                _s("lunge", 30, 0.1, hold=both, sx=1.05, trail=_BLADE),
                _s("lunge", 90, 0.1, hold=_h(-30, 0.93, -36, None, (-14, 0.95))),
            ],
            [_s("strong_2", 50, 0.04), back],
        ),
        "special_barrage": _swing(
            [_s("strong_1", 45, -0.01, hold=_h(-130, 0.5, 20, None, ready))],
            [
                _s("strong_2", 40, 0.03 + 0.02 * i, trail=_BLADE, hold=(
                    _h(angle, 0.96, angle, None, (-60, 0.45)) if i % 2 == 0
                    else _h(-70, 0.5, 40, None, (angle, 0.96))))
                for i, angle in enumerate((0, 6, 26, 30, -20, -14, 10, 14))
            ] + [
                _s("lunge", 34, 0.2, hold=both, sx=1.05, trail=_BLADE),
                _s("lunge", 90, 0.2, hold=both),
            ],
            [_s("strong_2", 50, 0.1), back],
        ),
    }


_TWINS = replace(
    _DAGGER,
    clips=_twins,
    stance=_h(-50, 0.55, 34, None, (-4, 0.66)),
    whirl=_h(-20, 0.9, 6, None, (170, 0.85)),
    show=_h(80, 0.96, 92, None, (40, 0.9)),
    extras=("blade_dance", "backflip_cut", "leaping_cut"),
)
_PISTOL = replace(
    _DAGGER,
    stance=_h(-34, 0.7, 6, None, (-30, 0.5)),
    kick=_h(-70, 0.6, -40, None, (-12, 0.62)),
    guard=_h(30, 0.5, 80, None, (4, 0.6)),
    low=_h(-30, 0.6, 10, None, (-20, 0.5)),
    whirl=_h(-20, 0.8, -10),
    show=_h(72, 0.92, 84),
    rest=_h(40, 0.5, 80),
    clips=_pistol,
    extras=(),
    tempo=0.9,
)
_PISTOLS = replace(
    _PISTOL, stance=_h(-34, 0.7, 6, None, (-22, 0.72)), kick=_h(-70, 0.6, -40, None, (-30, 0.7)),
    show=_h(72, 0.92, 84, None, (58, 0.9)), clips=_two_pistols,
)
_RIFLE = replace(
    _PISTOL,
    stance=_h(-78, 0.45, 18, _FORE),
    kick=_h(-70, 0.6, 60, None, (-12, 0.62)),
    guard=_h(-20, 0.5, 74, _FORE),
    low=_h(-74, 0.45, 12, _FORE),
    whirl=_h(-60, 0.6, 30),
    show=_h(60, 0.9, 84),
    rest=_h(-40, 0.6, 76),
    clips=_long_gun(3, 0.95),
    extras=(),
    tempo=1.0,
)
_ARCHER = replace(
    _PISTOL,
    stance=Hold(_draw_bow(-24, 0).near, -24, 0.24, nocked=True),
    kick=_h(-60, 0.5, 40, None, _AWAY),
    hurt=_h(-70, 0.6, 20, None, (-50, 0.8)),
    guard=_h(24, 0.5, 20, None, (12, 0.62)),
    low=_h(-50, 0.5, 10, None, (-20, 0.7)),
    whirl=_h(-40, 0.6, 0, None, (-10, 0.9)),
    show=_h(-60, 0.6, 70, None, (74, 0.95)),
    rest=_h(-60, 0.6, 40, None, (30, 0.8)),
    clips=_bow,
)
_CLUB = replace(_HEAVY, tempo=0.94)  # what lies in a street is lighter than a war hammer
STYLES = {
    "taco": _CLUB,
    "cano": _CLUB,
    "chave": _CLUB,
    "pe_de_cabra": _CLUB,
    "motosserra": _CHAINSAW,
    "guarda_chuva": _SWORD,
    "garrafa": _DAGGER,
    "seringa": _SWORD,
    "cassetete": _DAGGER,
    "bengala": _DAGGER,
    "maca": _DAGGER,
    "cetro": _DAGGER,
    "alaude": _CLUB,
    "guitarra": _CLUB,
    "skate": _CLUB,
    "besta": replace(_RIFLE, clips=_long_gun(1, 1.0), tempo=1.05),
    "cutelo": _DAGGER,
    "corrente": _DAGGER,
    "chicote": _DAGGER,
    "kunai": _DAGGER,
    "kunais": _TWINS,
    "arco": _ARCHER,
    "pistola": _PISTOL,
    "pistolas": _PISTOLS,
    "fuzil": _RIFLE,
    "escopeta": replace(_RIFLE, clips=_long_gun(1, 1.35), tempo=1.05),
    "adagas": _TWINS,
    "espadas": _TWINS,
    "katanas": _TWINS,
    "katana": _SWORD,
    "espada": _SWORD,
    "espadao": _HEAVY,
    "leque": _DAGGER,
    "leques": _TWINS,
    "machado": _HEAVY,
    "martelo": _HEAVY,
    "clava": _HEAVY,
    "lanca": _POLE,
    "bastao": _POLE,
    "cajado": _POLE,
    "cajado_caveira": _POLE,
    "tridente": _POLE,
    "foice": _SCYTHE,
    "adaga": _DAGGER,
}


def armed_moves(weapon: str, clips: dict[str, Clip], big_head: bool = False) -> dict[str, Clip]:
    """The moves of a fighter with a weapon: its kicks stay, and the hands do what the weapon can.

    With a ``big_head`` on short arms, a raised arm would cover the face: it goes up behind the head.
    """
    style = STYLES[weapon]
    swings = {name: in_tempo(clip, style.tempo) for name, clip in style.clips().items()}
    more = {name: in_tempo(EXTRA_ARMED[name](), style.tempo) for name in style.extras}
    fists = [
        n
        for n, c in clips.items()
        if c.strike and c.strike.startswith(("wrist", "elbow")) and n not in swings and n not in KEEP
    ]
    out = {n: c for n, c in clips.items() if n not in fists} | swings | more
    if "super_combo" in clips:
        out["super_combo"] = supreme({**clips, **out})

    def held(step: Step) -> Step:
        hold = step.hold or style.carry(step.pose)
        if big_head and step.pose == "win" and not step.hold and hold.near.angle > 45:
            hold = replace(hold, near=Reach(118, 0.96), behind=True)
        if step.breath:  # the weapon rises with the chest
            hold = replace(hold, blade=hold.blade + 1.6 * step.breath)
        # with its arms taken away, the winner is only half drawn: the arm hides the head
        if step.into:
            return replace(step, ends=(hold, hold))
        return replace(step, hold=hold, pose="taunt" if step.pose == "win" else step.pose)

    return {name: replace(clip, steps=[held(s) for s in clip.steps]) for name, clip in out.items()}


# done with the far hand
KEEP = {"special_projectile", "super_beam", "grab", "throw", "cast", "throw_item"}
