"""Built-in animations, written as keyframes so custom clips use the same format.

Angles are degrees. Positive arm, leg and elbow values swing forward; knees bend backward.
``lift`` is measured in body heights. Omitted joints fall back to ``REST``.
"""

from __future__ import annotations

import itertools

import numpy as np

from spriteforge.animation.moves import MOVES
from spriteforge.domain.animation_spec import AnimationSpec, Keyframe

REST: dict[str, float] = {
    "arm_r": 12, "arm_l": 8, "arm_r_out": 14, "arm_l_out": 14, "elbow_r": 28, "elbow_l": 28,
    "wrist": 105, "leg_r": 0, "leg_l": 0, "leg_out": 5, "knee_r": 0, "knee_l": 0,
    "lean": 0, "twist": 0, "head": 0, "head_turn": 0, "fall": 0, "lift": 0, "bob": 0,
    "squash": 0, "sway": 6, "wing": 20, "eyes": 1, "draw": 0,
    # Whole-body spin, energy between the hands, muzzle flash, and where a gun points (90 = ahead).
    "turn": 0, "charge": 0, "flash": 0, "aim": 88,
    # 1 puts the weapon away on the back, for moves that need both hands.
    "stow": 0,
    # 1 lets a rifle rest across the body in both hands; 0 leaves the arms to the clip.
    "ready": 0,
}
JOINTS = frozenset(REST)


def _k(t: float, **pose: float) -> Keyframe:
    return Keyframe(t=t, pose=pose)


def _gait(
    leg: float, knee: float, arm: float, lean: float, bounce: float, elbow: float, sway: float
) -> list[Keyframe]:
    """Contact, down, passing and up for each leg."""
    keys = []
    for half in (0, 1):
        a, b = ("r", "l") if half == 0 else ("l", "r")
        s = 1 if half == 0 else -1
        base = half * 0.5
        common = {"ready": 1.0, "lean": lean, "elbow_r": elbow, "elbow_l": elbow}
        phases: list[tuple[float, float, float, float, float, float, float]] = [
            # t, front leg, back leg, front knee, back knee, bob, lift
            (0.0, 1.0, -1.0, 0.05, 0.25, 0.0, 0.0),
            (0.125, 0.65, -0.75, 0.35, 0.75, -0.6, 0.0),
            (0.25, 0.05, 0.15, 0.10, 1.0, 0.3, 0.0),
            (0.375, -0.5, 0.75, 0.05, 0.6, 1.0, 1.0),
        ]
        for t, front, back, kf, kb, bob, up in phases:
            swing = (front - back) / 2
            arm_r = (-swing if a == "r" else swing) * arm + 6
            keys.append(Keyframe(t=base + t, pose={
                **common, f"leg_{a}": front * leg, f"leg_{b}": back * leg,
                f"knee_{a}": kf * knee, f"knee_{b}": kb * knee,
                f"arm_{a}": -swing * arm + 6, f"arm_{b}": swing * arm + 6,
                "wrist": 143 - elbow - arm_r * 0.8,  # hold the weapon steady while the arm swings
                "twist": -s * swing * arm * 0.22, "bob": bob * bounce,
                "lift": up * bounce * 0.6 if leg > 30 else 0.0,
                "squash": -0.10 * bob * bounce / 0.02, "sway": sway + bob * 4,
                "wing": 45 * float(np.cos(4 * np.pi * (base + t))),
            }))
    return keys


# Weight on both legs, one a little ahead of the other.
_STAND = {"leg_l": 10.0, "leg_r": -8.0, "knee_l": 4.0, "knee_r": 5.0, "ready": 1.0}

# Every character is sized to fit these; a game genre adds its own clips.
CORE: dict[str, AnimationSpec] = {
    a.name: a
    for a in [
        AnimationSpec(name="idle", frames=4, frame_ms=180, keyframes=[
            _k(0, **_STAND, squash=0, wing=35),
            _k(0.25, **_STAND, wing=-25, bob=-0.012, squash=0.05, sway=7),
            _k(0.5, **_STAND, bob=-0.030, squash=0.12, sway=10, arm_r=7, arm_l=3, elbow_r=33,
               elbow_l=33, lean=2, wing=35, wrist=98),
            _k(0.75, **_STAND, wing=-25, bob=-0.012, squash=0.05, sway=7),
        ]),
        AnimationSpec(name="walk", frames=8, frame_ms=100, keyframes=_gait(
            30, 48, 34, 3, 0.020, 26, 14)),
        AnimationSpec(name="run", frames=8, frame_ms=75, keyframes=_gait(
            50, 85, 62, 15, 0.036, 72, 38)),
        AnimationSpec(
            name="attack", frames=6, loop=False, durations_ms=[90, 120, 50, 50, 110, 110],
            strike="weapon", active=(0.35, 0.65),
            keyframes=[
                _k(0, squash=0),
                _k(0.2, arm_r=150, elbow_r=60, wrist=22, arm_r_out=26, twist=-36, lean=-13, leg_r=-20,
                   leg_l=16, knee_r=22, arm_l=44, squash=0.25, sway=4, draw=0.4, wing=60),
                _k(0.4, arm_r=120, elbow_r=22, wrist=30, arm_r_out=34, twist=-2, lean=6, leg_r=4,
                   leg_l=6,
                   arm_l=14, squash=-0.2, sway=16, draw=1, wing=0),
                _k(0.6, arm_r=52, elbow_r=6, wrist=36, arm_r_out=20, twist=32, lean=25, leg_r=42,
                   knee_r=34,
                   leg_l=-38, arm_l=-28, squash=-0.3, sway=30, draw=1, wing=-60),
                _k(0.8, arm_r=26, elbow_r=10, wrist=34, arm_r_out=-4, twist=28, lean=19, leg_r=36,
                   knee_r=28,
                   leg_l=-32, arm_l=-20, squash=0.15, sway=18, draw=0, wing=-20),
                _k(1, squash=0),
            ]),
        AnimationSpec(name="hurt", frames=4, frame_ms=90, loop=False, keyframes=[
            _k(0, lean=-6, head=-8, squash=0.1),
            _k(0.34, lean=-22, head=-20, arm_r=46, arm_l=52, arm_r_out=42, arm_l_out=42, eyes=0,
               leg_r=16, leg_l=-10, knee_l=20, squash=0.35, sway=-4, wing=70),
            _k(0.67, lean=-13, head=-10, arm_r=30, arm_l=32, arm_r_out=28, arm_l_out=28, eyes=0,
               leg_r=9, leg_l=-6, knee_l=10, squash=0.15, wing=30),
            _k(1),
        ]),
        AnimationSpec(
            name="death", frames=6, loop=False, durations_ms=[100, 100, 100, 100, 120, 600],
            keyframes=[
                _k(0, lean=-8, head=-10, eyes=0),
                _k(0.2, lean=-14, head=-16, arm_r=48, arm_l=48, arm_r_out=38, arm_l_out=38, eyes=0,
                   knee_r=24, knee_l=24, squash=0.3, wing=60),
                _k(0.4, fall=22, head=-12, arm_r=60, arm_l=60, arm_r_out=45, arm_l_out=45, eyes=0,
                   knee_r=42, knee_l=36, leg_r=22, leg_l=16, squash=0.5, wing=40),
                _k(0.6, fall=52, arm_r=70, arm_l=66, arm_r_out=55, arm_l_out=55, eyes=0,
                   knee_r=34, knee_l=26, leg_r=22, leg_l=14, squash=0.8, wing=10),
                _k(0.8, fall=80, arm_r=26, arm_l=26, arm_r_out=62, arm_l_out=62, eyes=0,
                   knee_r=12, knee_l=8, leg_r=8, squash=1.05, wing=-20),
                _k(1, fall=88, arm_r=6, arm_l=6, arm_r_out=62, arm_l_out=62, eyes=0,
                   leg_out=10, squash=1.2, wing=-30),
            ]),
    ]
}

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
ATTACKS = {"bow": BOW_SHOT, "spear": STAB, "trident": STAB, "dagger": STAB, "hammer": SMASH,
           "greatsword": SMASH, "club": SMASH, "mace": SMASH, "axe": SMASH, "staff": SPELL,
           "scepter": SPELL}

CORE_LABELS = {"idle": "Parado", "walk": "Andar", "run": "Correr", "attack": "Atacar",
               "hurt": "Ferido", "death": "Morrer"}
BUILTIN: dict[str, AnimationSpec] = {**CORE, **{k: m.spec for k, m in MOVES.items()}}


def describe(name: str) -> dict[str, str]:
    """Portuguese label and category, for menus."""
    if name in CORE_LABELS:
        return {"name": name, "label": CORE_LABELS[name], "category": "Básico"}
    move = MOVES[name]
    return {"name": name, "label": move.label, "category": move.category}


def get_animation(name: str, frames: int | None = None, smooth: bool = False) -> AnimationSpec:
    if name not in BUILTIN:
        raise KeyError(f"unknown animation {name!r}; available: {', '.join(BUILTIN)}")
    spec = BUILTIN[name]
    if frames and frames != spec.frames:
        total = sum(spec.duration(i) for i in range(spec.frames))
        spec = spec.model_copy(update={
            "frames": frames, "durations_ms": None, "frame_ms": max(10, round(total / frames)),
        })
    return fluid(spec) if smooth and not frames else spec


def fluid(spec: AnimationSpec, slow: int = 80) -> AnimationSpec:
    """The same clip with a drawing in the middle of every step that lasts ``slow`` ms or more.

    The old drawings stay, and so does the length of the clip. Fast steps, such as a hit, keep
    their snap, and the last pose of a clip that ends is held as it was.
    """
    times: list[float] = []
    lasts: list[int] = []
    for i in range(spec.frames):
        now, ms = spec.time(i), spec.duration(i)
        end = i == spec.frames - 1
        times.append(now)
        if ms < slow or (end and not spec.loop):
            lasts.append(ms)
            continue
        after = 1.0 if end else spec.time(i + 1)
        times.append((now + after) / 2)
        lasts += [ms - ms // 2, ms // 2]
    if len(times) == spec.frames or len(times) > 64:
        return spec
    return spec.model_copy(update={"frames": len(times), "times": times, "durations_ms": lasts})


def sample_pose(spec: AnimationSpec, t: float) -> dict[str, float]:
    """Interpolate the clip at ``t``; looping clips wrap from the last key to the first."""
    unknown = {j for k in spec.keyframes for j in k.pose} - JOINTS
    if unknown:
        raise ValueError(f"unknown joints: {', '.join(sorted(unknown))}")
    keys = [(k.t, {**REST, **k.pose}) for k in spec.keyframes]
    if spec.loop:
        keys = [(keys[-1][0] - 1, keys[-1][1]), *keys, (keys[0][0] + 1, keys[0][1])]
    if t <= keys[0][0]:
        return dict(keys[0][1])
    for (t0, a), (t1, b) in itertools.pairwise(keys):
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0)
            u = u * u * (3 - 2 * u)
            return {j: a[j] + (b[j] - a[j]) * u for j in REST}
    return dict(keys[-1][1])
