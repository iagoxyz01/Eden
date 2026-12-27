"""The same blow with different weapons.

"attack" and the three steps of a combo are written for a sword. Whoever holds something else does
them in another way, on the same frames and with the same timing, so a game changes nothing.
"""

from __future__ import annotations

from typing import Literal

from spriteforge.animation.moves import AIM, MOVES
from spriteforge.domain.animation_spec import AnimationSpec, Keyframe
from spriteforge.domain.character_spec import Weapon
from spriteforge.render.equipment import GUNS

Way = Literal["push", "smash", "spell", "bow", "gun"]


def _k(t: float, **pose: float) -> Keyframe:
    return Keyframe(t=t, pose=pose)


def _attack(*keys: Keyframe) -> AnimationSpec:
    """Another way to do "attack", on the same six frames, so a game keeps its timing."""
    return AnimationSpec(name="attack", frames=6, loop=False, durations_ms=[90, 120, 50, 50, 110, 110],
                         strike="weapon", active=(0.35, 0.65), keyframes=list(keys))


# Spears and daggers are pushed forward: elbow back, then the whole arm and a long step.
STAB = _attack(
    _k(0), _k(0.2, arm_r=-34, elbow_r=112, wrist=10, twist=-40, lean=-9, leg_r=-16, leg_l=14, knee_r=22,
              arm_l=64, elbow_l=10, squash=0.25, sway=4, draw=0.4),
    _k(0.4, arm_r=52, elbow_r=44, wrist=-6, twist=26, lean=10, leg_l=44, knee_l=36, leg_r=-34, arm_l=-30,
       squash=-0.2, sway=24, draw=1),
    _k(0.6, arm_r=60, elbow_r=34, wrist=-4, twist=30, lean=13, leg_l=50, knee_l=42, leg_r=-40, arm_l=-40,
       squash=-0.1, sway=30, draw=1),
    _k(0.8, arm_r=40, elbow_r=60, wrist=-8, twist=16, lean=8, leg_l=32, knee_l=28, leg_r=-24, arm_l=-14,
       squash=0.1, sway=16),
    _k(1))
# Heavy weapons come down from over the head with both arms, and the body goes down with them.
SMASH = _attack(
    _k(0), _k(0.2, arm_r=172, elbow_r=52, wrist=8, arm_l=166, elbow_l=52, lean=-19, head=-8, leg_r=-20,
              leg_l=22, knee_l=16, knee_r=14, squash=-0.35, lift=0.02, sway=2, draw=0.4),
    _k(0.4, arm_r=118, elbow_r=8, wrist=18, arm_l=110, elbow_l=8, lean=12, leg_l=30, knee_l=24,
       leg_r=-22, squash=-0.2, sway=18, draw=1),
    _k(0.6, arm_r=58, elbow_r=2, wrist=34, arm_l=54, elbow_l=6, lean=32, head=-14, leg_l=52, knee_l=58,
       leg_r=-30, squash=0.45, sway=30, draw=1),
    _k(0.8, arm_r=55, elbow_r=2, wrist=31, arm_l=51, elbow_l=6, lean=31, head=-12, leg_l=52, knee_l=58,
       leg_r=-30, squash=0.55, sway=14),
    _k(1))
# A staff points at the target and its light goes off.
SPELL = _attack(
    _k(0), _k(0.2, arm_r=128, elbow_r=66, wrist=50, arm_l=30, lean=-12, head=-6, leg_r=-14, leg_l=10,
              squash=0.1, sway=4, charge=0.35, draw=0.4),
    _k(0.4, arm_r=62, elbow_r=44, wrist=22, arm_l=-24, twist=20, lean=4, leg_l=28, knee_l=22, leg_r=-18,
       sway=20, charge=0.9, draw=1),
    _k(0.6, arm_r=62, elbow_r=42, wrist=18, arm_l=-34, twist=26, lean=7, leg_l=34, knee_l=28, leg_r=-24,
       sway=28, charge=1.0, draw=1),
    _k(0.8, arm_r=54, elbow_r=50, wrist=32, arm_l=-12, twist=14, lean=4, leg_l=20, knee_l=16, leg_r=-12,
       sway=14, charge=0.3, draw=0.3),
    _k(1))

_AIM = {"leg_r": -14.0, "leg_l": 16.0, "knee_r": 6.0, "knee_l": 10.0}
# What "attack" is for somebody with a bow, on the same six frames: pull, hold and let go.
BOW_SHOT = _attack(
    _k(0.0), _k(0.2, **_AIM, draw=0.6), _k(0.4, **_AIM, draw=1.0, lean=-3, twist=-6),
    _k(0.6, **_AIM, draw=1.0, lean=-4, twist=-8), _k(0.8, **_AIM, draw=0.25, lean=2), _k(1.0))


def _like(name: str, *keys: Keyframe) -> AnimationSpec:
    return MOVES[name].spec.model_copy(update={"keyframes": list(keys)})


# The frames of combo_1 and combo_2 are at 0, .25, .5, .75 and 1, and they hit at .5 and .75.
# Those of combo_3 are at sixths and hit at 3/6 and 4/6.
_PUSHED = {"draw": 1.0,
           "arm_r": 56.0, "elbow_r": 38.0, "wrist": -6.0, "twist": 26.0, "lean": 9.0, "leg_l": 36.0,
           "knee_l": 28.0, "leg_r": -26.0, "arm_l": -26.0, "sway": 14.0}
_PULLED = {"arm_r": -34.0, "elbow_r": 112.0, "wrist": 10.0, "twist": -36.0, "lean": -6.0,
           "arm_l": 56.0, "elbow_l": 10.0, "leg_l": 20.0, "knee_r": 20.0, "leg_r": -14.0}
_LOW = {"arm_r": 54.0, "elbow_r": 4.0, "wrist": 32.0, "arm_l": 50.0, "elbow_l": 8.0, "lean": 28.0,
        "head": -12.0, "leg_l": 46.0, "knee_l": 50.0, "leg_r": -28.0, "squash": 0.4, "sway": 18.0}
_FRONT = {"arm_r": 72.0, "elbow_r": 6.0, "wrist": 24.0, "arm_l": 67.0, "elbow_l": 10.0, "lean": 12.0,
          "leg_l": 32.0, "knee_l": 26.0, "leg_r": -24.0, "sway": 16.0}
_POINT = {"draw": 1.0, "arm_r": 62.0, "elbow_r": 44.0, "wrist": 20.0, "arm_l": -24.0, "twist": 20.0,
          "lean": 4.0, "leg_l": 28.0, "knee_l": 22.0, "leg_r": -18.0, "sway": 14.0}
_TUCKED = {"lift": 0.10, "leg_r": 20.0, "knee_r": 70.0, "leg_l": 50.0, "knee_l": 80.0}


def _on(t: float, base: dict[str, float], **pose: float) -> Keyframe:
    return Keyframe(t=t, pose={**base, **pose})


# Who has nothing to hold up wins with a hop and a fist in the air. The arms are short beside the head,
# so they go ahead and back, where they do not cover the face.
CHEER = _like(
    "victory", _k(0, leg_out=9),
    _k(0.28, leg_out=9, arm_r=-24, arm_l=-24, elbow_r=40, elbow_l=40, leg_r=34, leg_l=34, knee_r=66,
       knee_l=66, lean=14, squash=0.4),
    _k(0.57, leg_out=9, arm_r=-66, arm_l=112, elbow_r=10, elbow_l=4, lift=0.09, leg_r=-30, leg_l=36,
       knee_r=50, knee_l=40, squash=-0.3, head=-10, sway=0),
    _k(0.86, leg_out=9, arm_r=60, arm_l=20, elbow_r=60, elbow_l=80, leg_r=14, leg_l=14, knee_r=26,
       knee_l=26, squash=0.25),
    _k(1, leg_out=9, arm_r=110, arm_l=-16, elbow_r=4, elbow_l=70, twist=10, head=-10, lean=-3))
COMBOS: dict[Way, dict[str, AnimationSpec]] = {
    "push": {
        "combo_1": _like("combo_1", _k(0), _on(0.25, _PULLED), _on(0.5, _PUSHED, sway=18),
                         _on(0.75, _PUSHED, lean=11, sway=20), _on(1, _PUSHED, elbow_r=60)),
        "combo_2": _like(  # the second one goes up, to the face
            "combo_2", _on(0, _PUSHED, elbow_r=60), _on(0.25, _PULLED, lean=8, squash=0.35, leg_l=34,
                                                       knee_l=40),
            _on(0.5, _PUSHED, arm_r=84, elbow_r=30, wrist=4, lean=-2, squash=-0.2),
            _on(0.75, _PUSHED, arm_r=88, elbow_r=28, wrist=6, lean=-3, squash=-0.25),
            _on(1, _PUSHED, arm_r=66, elbow_r=60, lean=2)),
        "combo_3": _like(  # and the last one has the whole body behind it
            "combo_3", _on(0, _PULLED), _on(0.17, _PULLED, twist=-48, lean=-12, squash=0.3, knee_l=30),
            _on(0.33, _PULLED, twist=-20, lean=8, lift=0.05, leg_l=60, knee_l=60, squash=-0.2),
            _on(0.5, _PUSHED, arm_r=62, elbow_r=26, lean=18, leg_l=56, knee_l=50, leg_r=-44, sway=30),
            _on(0.67, _PUSHED, arm_r=62, elbow_r=28, lean=17, leg_l=54, knee_l=50, leg_r=-42, sway=30),
            _on(0.83, _PUSHED, elbow_r=60, sway=20), _k(1)),
        "air_attack": _like(  # down and ahead
            "air_attack", _on(0, _TUCKED, arm_r=-20, elbow_r=110, wrist=10, twist=-34, lean=-6),
            _on(0.25, _TUCKED, arm_r=-10, elbow_r=100, wrist=4, twist=-20, lean=2),
            _on(0.5, _TUCKED, draw=1, arm_r=44, elbow_r=22, wrist=-16, twist=26, lean=14, arm_l=-30),
            _on(1, _TUCKED, draw=1, arm_r=40, elbow_r=30, wrist=-15, twist=22, lean=14, arm_l=-24))},
    "smash": {
        "combo_1": _like(
            "combo_1", _k(0), _k(0.25, arm_r=160, elbow_r=56, wrist=8, arm_l=154, elbow_l=56, lean=-14,
                                 leg_r=-16, leg_l=18, squash=-0.2),
            _on(0.5, _FRONT), _on(0.75, _FRONT, lean=16), _on(1, _FRONT, lean=14)),
        "combo_2": _like(  # from the ground up
            "combo_2", _on(0, _FRONT, lean=14), _on(0.25, _LOW, arm_r=24, arm_l=20, lean=30, twist=-10),
            _k(0.5, arm_r=100, elbow_r=6, wrist=24, arm_l=94, elbow_l=10, lean=2, leg_l=30, knee_l=20,
               leg_r=-22, squash=-0.25, sway=16),
            _k(0.75, arm_r=146, elbow_r=22, wrist=14, arm_l=138, elbow_l=26, lean=-12, leg_l=24,
               knee_l=12, leg_r=-18, squash=-0.35, sway=10),
            _k(1, arm_r=166, elbow_r=46, wrist=6, arm_l=160, elbow_l=48, lean=-15, leg_l=20,
               leg_r=-16, squash=-0.2))},
    "spell": {
        "combo_1": _like("combo_1", _k(0), _k(0.25, arm_r=110, elbow_r=76, wrist=40, lean=-8, leg_l=12,
                                              draw=1, charge=0.3),
                         _on(0.5, _POINT, charge=0.8), _on(0.75, _POINT, charge=0.9, lean=6),
                         _on(1, _POINT, charge=0.25)),
        "combo_2": _like(  # a turn of the wrist sends another one higher
            "combo_2", _on(0, _POINT, charge=0.25), _on(0.25, _POINT, arm_r=26, elbow_r=64, wrist=30,
                                                       twist=-18, lean=6, charge=0.4),
            _on(0.5, _POINT, arm_r=92, elbow_r=26, wrist=28, lean=-2, charge=0.9),
            _on(0.75, _POINT, arm_r=98, elbow_r=22, wrist=28, lean=-4, charge=1.0),
            _on(1, _POINT, arm_r=112, elbow_r=40, wrist=30, lean=-6, charge=0.3)),
        "combo_3": _like(
            "combo_3", _k(0, arm_r=112, elbow_r=60, wrist=36, lean=-6, leg_l=12, draw=1, charge=0.3),
            _k(0.17, arm_r=150, elbow_r=40, wrist=20, arm_l=140, elbow_l=40, lean=-12, squash=-0.2,
               draw=1, charge=0.7),
            _k(0.33, arm_r=154, elbow_r=36, wrist=20, arm_l=146, elbow_l=36, lean=-14, squash=-0.3,
               lift=0.02, draw=1, charge=1.2),
            _on(0.5, _POINT, arm_r=70, elbow_r=26, twist=28, lean=14, leg_l=48, knee_l=42, leg_r=-34,
                sway=24, charge=1.4),
            _on(0.67, _POINT, arm_r=70, elbow_r=26, twist=28, lean=15, leg_l=48, knee_l=42, leg_r=-34,
                sway=26, charge=1.5),
            _on(0.83, _POINT, charge=0.4), _k(1)),
        "air_attack": _like(
            "air_attack", _on(0, _TUCKED, draw=1, arm_r=128, elbow_r=60, wrist=44, lean=-6, charge=0.3),
            _on(0.5, _TUCKED, draw=1, arm_r=52, elbow_r=34, wrist=20, twist=20, lean=10, charge=1.0),
            _on(0.75, _TUCKED, draw=1, arm_r=52, elbow_r=34, wrist=20, twist=22, lean=12, charge=1.0),
            _on(1, _TUCKED, draw=1, arm_r=46, elbow_r=40, wrist=24, twist=14, lean=12, charge=0.2))},
    "bow": {
        "combo_1": _like("combo_1", _k(0), _on(0.25, _AIM, draw=0.8), _on(0.5, _AIM, draw=1, lean=-3),
                         _on(0.75, _AIM, draw=1, lean=-4), _on(1, _AIM, draw=0.2, lean=2)),
        "combo_2": _like(  # from one knee
            "combo_2", _on(0, _AIM, draw=0.2, lean=2),
            *(_k(t, leg_l=62, knee_l=70, leg_r=-24, knee_r=66, squash=0.4, draw=draw, lean=lean)
              for t, draw, lean in ((0.25, 0.8, 4), (0.5, 1, 0), (0.75, 1, -1), (1, 0.2, 4)))),
        "combo_3": _like(
            "combo_3", _k(0, leg_l=40, knee_l=44, knee_r=40, draw=0.2, lean=4),
            _on(0.17, _AIM, draw=0.5, lean=-4), _on(0.33, _AIM, draw=1, lean=-8, leg_l=26, leg_r=-24),
            _on(0.67, _AIM, draw=1, lean=-11, leg_l=30, leg_r=-28), _on(0.83, _AIM, draw=0.2, lean=6),
            _k(1)),
        "air_attack": _like("air_attack", _on(0, _TUCKED, draw=0.7), _on(0.5, _TUCKED, draw=1, lean=6),
                            _on(0.75, _TUCKED, draw=1, lean=5), _on(1, _TUCKED, draw=0.2, lean=10))},
    "gun": {
        "combo_1": _like("combo_1", _on(0, AIM), _on(0.25, AIM, lean=6), _on(0.5, AIM, flash=1, lean=-2),
                         _on(0.75, AIM, lean=-4), _on(1, AIM)),
        "combo_2": _like(
            "combo_2", _on(0, AIM),
            *(_on(t, AIM, leg_l=62, knee_l=70, leg_r=-24, knee_r=66, squash=0.4, flash=flash, lean=lean)
              for t, flash, lean in ((0.25, 0, 6), (0.5, 1, 1), (0.75, 0, -1), (1, 0, 4)))),
        "combo_3": _like(  # two shots, and the second pushes the shooter back
            "combo_3", _on(0, AIM), _on(0.17, AIM, lean=8, squash=0.2),
            _on(0.33, AIM, lean=8, squash=0.2), _on(0.5, AIM, flash=1, lean=-2),
            _on(0.67, AIM, flash=1.3, lean=-9, leg_l=30, leg_r=-28),
            _on(0.83, AIM, lean=-7, leg_l=28, leg_r=-26), _on(1, AIM)),
        "air_attack": _like("air_attack", _on(0, {**AIM, **_TUCKED}),
                            _on(0.5, {**AIM, **_TUCKED}, flash=1, lean=0),
                            _on(0.75, {**AIM, **_TUCKED}, lean=-2), _on(1, {**AIM, **_TUCKED}))},
}
WAYS: dict[str, Way] = {
    "bow": "bow", "slingshot": "bow", "whip": "push", "rolling_pin": "smash",
    "spear": "push", "trident": "push", "dagger": "push", "hammer": "smash",
    "greatsword": "smash", "club": "smash", "mace": "smash", "axe": "smash", "staff": "spell",
    "scepter": "spell", **dict.fromkeys(GUNS, "gun")}
_ATTACK: dict[Way, AnimationSpec] = {"push": STAB, "smash": SMASH, "spell": SPELL, "bow": BOW_SHOT,
                                     "gun": MOVES["shoot"].spec}


def armed(weapon: Weapon, clip: AnimationSpec, mounted: bool = False) -> AnimationSpec:
    """``clip`` as somebody with this weapon does it."""
    way = WAYS.get(weapon)
    if way is None or (way == "push" and mounted):
        return clip  # from the saddle a spear would go into the neck of the horse
    return _ATTACK[way] if clip.name == "attack" else COMBOS[way].get(clip.name, clip)


def way_of(weapon: Weapon, moves: AnimationSpec) -> Way | None:
    """How these moves strike, or nothing when they are the plain swing."""
    way = WAYS.get(weapon)
    own = way is not None and (moves is _ATTACK[way] or moves is COMBOS[way].get(moves.name))
    return way if own else None
