"""The wider move library: fighting games, platformers, shooters, RPGs, farming and sports.

A clip lists only what differs from its base stance. The weapon points at the angle
``arm_r + elbow_r + wrist``: 90 is straight ahead and 180 is straight up.
"""

from __future__ import annotations

from dataclasses import dataclass

from spriteforge.domain.animation_spec import AnimationSpec, Keyframe

Pose = dict[str, float]
Keys = list[tuple[float, Pose]]


@dataclass(frozen=True)
class Move:
    spec: AnimationSpec
    label: str
    category: str


def _p(**pose: float) -> Pose:
    return pose


STAND: Pose = {}
GUARD = _p(arm_r=42, elbow_r=105, arm_l=62, elbow_l=82, arm_r_out=8, arm_l_out=6, wrist=0,
           leg_r=-20, leg_l=22, knee_r=12, knee_l=18, lean=6, twist=-14)
CROUCH = {**GUARD, **_p(leg_r=58, leg_l=84, knee_r=128, knee_l=112, lean=16, twist=-8)}
AIR = {**GUARD, **_p(leg_r=30, leg_l=58, knee_r=78, knee_l=92, lift=0.10, sway=24)}
AIM = _p(draw=1, leg_r=-14, leg_l=16, knee_r=6, knee_l=10, lean=4)
DOWN = _p(fall=88, arm_r=6, arm_l=6, arm_r_out=62, arm_l_out=62, leg_out=10, eyes=0, squash=1.2,
          wing=-30)
BOTH_HANDS = _p(arm_r=78, arm_l=78, elbow_r=18, elbow_l=18, arm_r_out=-4, arm_l_out=-4)

MOVES: dict[str, Move] = {}


def _add(
    name: str, label: str, category: str, frames: int, ms: int | list[int], base: Pose, keys: Keys,
    *, loop: bool = False, strike: str | None = None, active: tuple[float, float] | None = None,
) -> None:
    MOVES[name] = Move(AnimationSpec(
        name=name, frames=frames, loop=loop, strike=strike, active=active,  # type: ignore[arg-type]
        frame_ms=ms if isinstance(ms, int) else 100,
        durations_ms=None if isinstance(ms, int) else ms,
        keyframes=[Keyframe(t=t, pose={**base, **pose}) for t, pose in keys]), label, category)


# --- fighting: stance and movement ----------------------------------------------------------------
_F = "Luta: movimento"
_add("fight_idle", "Guarda", _F, 6, 110, GUARD, [
    (0, {}), (0.5, _p(bob=-0.012, squash=0.12, arm_r=38, arm_l=57, knee_r=18, knee_l=25, sway=11)),
], loop=True)
_add("fight_forward", "Avançar em guarda", _F, 6, 90, GUARD, [
    (0, {}), (0.25, _p(leg_l=40, knee_l=26, lean=9)), (0.5, _p(leg_l=32, leg_r=-32, knee_r=26)),
    (0.75, _p(leg_r=-2, knee_r=40, leg_l=16, bob=0.01)),
], loop=True)
_add("fight_back", "Recuar em guarda", _F, 6, 95, GUARD, [
    (0, _p(lean=1)), (0.25, _p(leg_r=-38, knee_r=30, lean=-3)),
    (0.5, _p(leg_r=-32, leg_l=34, knee_l=8, lean=-3)), (0.75, _p(leg_l=6, knee_l=38, lean=0)),
], loop=True)
_add("fight_dash", "Investida", _F, 6, 55, GUARD, [
    (0, _p(knee_r=30, knee_l=34, squash=0.3)),
    (0.35, _p(lean=26, leg_l=52, knee_l=46, leg_r=-44, knee_r=18, sway=44, lift=0.03)),
    (0.7, _p(lean=22, leg_l=40, knee_l=22, leg_r=-36, knee_r=40, sway=36)), (1, {}),
])
_add("fight_backdash", "Esquiva para trás", _F, 6, 55, GUARD, [
    (0, _p(knee_r=34, knee_l=30, squash=0.3)),
    (0.4, _p(lean=-16, leg_l=44, knee_l=20, leg_r=-22, knee_r=50, lift=0.06, sway=-8)),
    (0.75, _p(lean=-6, leg_l=30, knee_l=16, leg_r=-30, knee_r=32)), (1, {}),
])
_add("fight_crouch", "Abaixar em guarda", _F, 3, 50, GUARD, [
    (0, _p(knee_r=40, knee_l=44, leg_l=36, leg_r=6)), (1, CROUCH)])
_add("fight_crouch_idle", "Guarda abaixado", _F, 4, 130, CROUCH, [
    (0, {}), (0.5, _p(squash=0.15, arm_r=38, arm_l=58, lean=18))], loop=True)
_add("fight_jump", "Pulo de luta", _F, 7, 70, GUARD, [
    (0, _p(leg_r=30, leg_l=52, knee_r=76, knee_l=72, squash=0.4)),
    (0.25, _p(leg_r=-10, leg_l=14, knee_r=8, knee_l=14, lift=0.08, squash=-0.3)),
    (0.55, AIR), (0.8, _p(leg_r=6, leg_l=24, knee_r=26, knee_l=26, lift=0.06, sway=-4)),
    (1, _p(leg_r=30, leg_l=52, knee_r=76, knee_l=72, squash=0.4)),
])
_add("fight_jump_forward", "Pulo para a frente (mortal)", _F, 8, 60, AIR, [
    (0, _p(lift=0, squash=0.4)), (0.15, _p(leg_r=-14, leg_l=10, knee_r=10, knee_l=20)),
    (0.35, _p(fall=-110, leg_r=95, leg_l=100, knee_r=120, knee_l=120, lift=0.14)),
    (0.65, _p(fall=-250, leg_r=95, leg_l=100, knee_r=120, knee_l=120, lift=0.14)),
    (0.88, _p(fall=-360, leg_r=6, leg_l=24, knee_r=24, knee_l=24, lift=0.05)),
    (1, _p(fall=-360, lift=0, squash=0.4)),
])
_add("fight_jump_back", "Pulo para trás", _F, 7, 65, AIR, [
    (0, _p(lift=0, squash=0.4)), (0.25, _p(lean=-14, leg_l=50, leg_r=4, knee_l=30, knee_r=30)),
    (0.6, _p(lean=-10, leg_l=70, leg_r=40, sway=-6)),
    (0.85, _p(lean=-2, leg_l=26, leg_r=0, knee_l=26, knee_r=30, lift=0.05)),
    (1, _p(lift=0, squash=0.4)),
])
_add("fight_land", "Aterrissar em guarda", _F, 3, 55, GUARD, [
    (0, _p(leg_r=44, leg_l=66, knee_r=100, knee_l=92, lean=14, squash=0.5)), (1, {})])
_add("fight_turn", "Virar em guarda", _F, 4, 50, GUARD, [
    (0, _p(turn=180)), (0.5, _p(turn=90, knee_r=26, knee_l=30)), (1, {})])

# --- fighting: normals ----------------------------------------------------------------------------
_N = "Luta: golpes"
_WIND = _p(twist=-34, lean=0, arm_r=20, elbow_r=118)
_add("light_punch", "Soco fraco", _N, 4, [40, 50, 50, 60], GUARD, [
    (0, _p(twist=-8)), (0.34, _p(arm_l=90, elbow_l=0, twist=-40, lean=12, leg_l=28)),
    (0.67, _p(arm_l=80, elbow_l=40, twist=-28, lean=9)), (1, {}),
], strike="wrist_l", active=(0.3, 0.5))
_add("medium_punch", "Soco médio", _N, 6, [50, 50, 60, 70, 60, 60], GUARD, [
    (0, {}), (0.2, _WIND), (0.4, _p(arm_r=91, elbow_r=0, twist=38, lean=15, leg_l=34, knee_l=28,
                                   leg_r=-30, arm_l=34, elbow_l=112)),
    (0.6, _p(arm_r=88, elbow_r=6, twist=34, lean=14, leg_l=34, knee_l=28, leg_r=-30)), (1, {}),
], strike="wrist_r", active=(0.35, 0.62))
_add("heavy_punch", "Soco forte", _N, 8, [60, 70, 50, 50, 80, 80, 70, 70], GUARD, [
    (0, {}), (0.15, _p(twist=-52, lean=-8, arm_r=-22, elbow_r=100, knee_r=30, leg_r=-26, squash=0.3)),
    (0.43, _p(arm_r=94, elbow_r=0, arm_r_out=-8, twist=52, lean=25, leg_l=48, knee_l=42, leg_r=-42,
              knee_r=4, arm_l=-14, elbow_l=100, squash=-0.2, sway=30)),
    (0.6, _p(arm_r=84, elbow_r=12, arm_r_out=-20, twist=54, lean=25, leg_l=46, knee_l=42,
             leg_r=-40)), (1, {}),
], strike="wrist_r", active=(0.4, 0.6))
_add("hook_punch", "Gancho lateral", _N, 6, [50, 60, 50, 60, 60, 60], GUARD, [
    (0, {}), (0.2, _p(twist=-40, arm_r=60, elbow_r=80, arm_r_out=70)),
    (0.45, _p(twist=46, arm_r=92, elbow_r=56, arm_r_out=36, lean=12)),
    (0.65, _p(twist=62, arm_r=92, elbow_r=78, arm_r_out=10, lean=12)), (1, {}),
], strike="wrist_r", active=(0.35, 0.62))
_add("uppercut", "Uppercut", _N, 7, [50, 60, 50, 60, 80, 70, 60], GUARD, [
    (0, {}), (0.2, _p(leg_r=30, leg_l=58, knee_r=84, knee_l=80, twist=-34, arm_r=-10, elbow_r=70,
                      lean=16)),
    (0.5, _p(arm_r=165, elbow_r=22, twist=36, lean=-6, leg_r=-12, leg_l=14, knee_r=4, knee_l=4,
             head=-14, squash=-0.4)),
    (0.68, _p(arm_r=172, elbow_r=16, twist=34, lean=-8, leg_r=-12, leg_l=14, head=-14)), (1, {}),
], strike="wrist_r", active=(0.32, 0.68))
_add("elbow_strike", "Cotovelada", _N, 5, 55, GUARD, [
    (0, _p(twist=-30)), (0.5, _p(arm_r=92, elbow_r=135, twist=54, lean=20, leg_l=40, knee_l=30,
                                 leg_r=-34)), (1, {}),
], strike="elbow_r", active=(0.4, 0.75))
_add("medium_kick", "Chute médio", _N, 6, [50, 60, 60, 70, 60, 60], GUARD, [
    (0, {}), (0.2, _p(leg_r=86, knee_r=112, lean=-8, twist=10)),
    (0.45, _p(leg_r=96, knee_r=2, lean=-24, twist=20, arm_l=20, arm_r=10, leg_l=6, knee_l=6)),
    (0.62, _p(leg_r=92, knee_r=10, lean=-22, twist=18, arm_l=20, arm_r=10, leg_l=6, knee_l=6)),
    (0.8, _p(leg_r=66, knee_r=90, lean=-8)), (1, {}),
], strike="ankle_r", active=(0.38, 0.62))
_add("heavy_kick", "Chute giratório", _N, 9, 58, GUARD, [
    (0, {}), (0.2, _p(turn=70, leg_r=10, knee_r=60, knee_l=24)),
    (0.4, _p(turn=200, leg_r=70, knee_r=90, leg_l=0, knee_l=8, lean=-10)),
    (0.55, _p(turn=350, leg_r=118, knee_r=0, leg_l=0, knee_l=4, lean=-28, arm_l=10, arm_r=-10,
              arm_l_out=50, arm_r_out=50)),
    (0.7, _p(turn=372, leg_r=108, knee_r=8, leg_l=0, knee_l=4, lean=-26, arm_l=10, arm_r=0)),
    (0.86, _p(turn=364, leg_r=50, knee_r=70)), (1, _p(turn=360)),
], strike="ankle_r", active=(0.48, 0.72))
_add("axe_kick", "Chute de machado", _N, 7, 62, GUARD, [
    (0, {}), (0.4, _p(leg_r=150, knee_r=4, lean=-20, leg_l=-2, knee_l=2, arm_l=10, arm_r=0)),
    (0.65, _p(leg_r=74, knee_r=0, lean=6, leg_l=-4, arm_l=20)), (1, {}),
], strike="ankle_r", active=(0.42, 0.7))
_add("knee_strike", "Joelhada", _N, 5, 58, GUARD, [
    (0, {}), (0.5, _p(leg_r=112, knee_r=128, lean=-10, leg_l=-6, knee_l=0, arm_r=20, arm_l=90,
                      elbow_l=30, squash=-0.2)), (1, {}),
], strike="knee_r", active=(0.4, 0.7))
_add("crouch_light_punch", "Soco fraco abaixado", _N, 4, 50, CROUCH, [
    (0, {}), (0.4, _p(arm_l=88, elbow_l=0, twist=-36)), (1, {}),
], strike="wrist_l", active=(0.3, 0.68))
_add("crouch_heavy_punch", "Gancho abaixado", _N, 7, 60, CROUCH, [
    (0, {}), (0.2, _p(twist=-36, arm_r=0, elbow_r=80)),
    (0.5, _p(arm_r=168, elbow_r=14, twist=34, lean=0, leg_r=-4, leg_l=30, knee_r=24, knee_l=40,
             head=-10)), (0.66, _p(arm_r=172, elbow_r=14, twist=32, lean=0, leg_r=0, leg_l=36,
                                  knee_r=36, knee_l=50)), (1, {}),
], strike="wrist_r", active=(0.32, 0.67))
_add("crouch_light_kick", "Chute fraco abaixado", _N, 4, 52, CROUCH, [
    (0, {}), (0.4, _p(leg_l=78, knee_l=4, lean=2, arm_r=-20, elbow_r=20)), (1, {}),
], strike="ankle_l", active=(0.3, 0.68))
_add("sweep", "Rasteira", _N, 8, 58, CROUCH, [
    (0, {}), (0.25, _p(turn=80, leg_r=70, knee_r=90)),
    (0.5, _p(turn=330, leg_r=82, knee_r=0, leg_l=88, knee_l=136, lean=20, arm_l=40, elbow_l=10,
             arm_r=-30, elbow_r=10)),
    (0.68, _p(turn=385, leg_r=82, knee_r=0, leg_l=88, knee_l=136, lean=18, arm_r=-30)),
    (1, _p(turn=360)),
], strike="ankle_r", active=(0.42, 0.72))
_add("air_punch", "Soco no ar", _N, 5, 60, AIR, [
    (0, _p(arm_r=120, elbow_r=90, twist=-26)), (0.5, _p(arm_r=62, elbow_r=0, twist=36, lean=22)),
    (1, _p(arm_r=40, elbow_r=30, twist=20, lean=16)),
], strike="wrist_r", active=(0.4, 0.76))
_add("air_kick", "Voadora", _N, 5, 60, AIR, [
    (0, _p(leg_r=70, knee_r=110)), (0.4, _p(leg_r=66, knee_r=0, leg_l=40, knee_l=110, lean=-8)),
    (0.75, _p(leg_r=62, knee_r=0, leg_l=40, knee_l=110, lean=-8)), (1, {}),
], strike="ankle_r", active=(0.35, 0.76))
_add("overhead_smash", "Golpe por cima", _N, 7, 65, GUARD, [
    (0, {}), (0.38, _p(arm_r=172, elbow_r=40, arm_l=172, elbow_l=40, lean=-14, squash=-0.2,
                       head=-10)),
    (0.6, _p(arm_r=58, elbow_r=4, arm_l=58, elbow_l=4, lean=34, leg_l=44, knee_l=40, leg_r=-30,
             squash=0.2)), (0.78, _p(arm_r=44, elbow_r=8, arm_l=44, elbow_l=8, lean=34, leg_l=44,
                                    knee_l=40, leg_r=-30)), (1, {}),
], strike="wrist_r", active=(0.48, 0.7))

# --- fighting: specials and throws ----------------------------------------------------------------
_S = "Luta: especiais"
_CUP = _p(arm_r=-6, elbow_r=78, arm_l=30, elbow_l=80, arm_l_out=-34, twist=-46, lean=4, leg_l=36,
          knee_l=40, leg_r=-24, knee_r=26)
_PUSH = {**BOTH_HANDS, **_p(elbow_r=2, elbow_l=2, arm_r=86, arm_l=86, twist=0, lean=20, leg_l=48,
                            knee_l=44, leg_r=-42, knee_r=4)}
_add("special_projectile", "Lançar energia", _S, 10, [60, 60, 70, 70, 80, 60, 90, 110, 90, 70], GUARD, [
    (0, {}), (0.22, {**_CUP, "charge": 0.35}), (0.45, {**_CUP, "charge": 1}),
    (0.58, {**_PUSH, "charge": 1}), (0.8, {**_PUSH, "charge": 0}), (1, {}),
], strike="wrist_r", active=(0.55, 0.68))
_add("special_uppercut", "Soco ascendente", _S, 9, 62, GUARD, [
    (0, {}), (0.18, _p(leg_r=50, leg_l=74, knee_r=112, knee_l=100, twist=-40, arm_r=-14, elbow_r=60,
                       lean=20, charge=0.3)),
    (0.42, _p(arm_r=176, elbow_r=4, twist=44, lean=-8, leg_r=-16, knee_r=30, leg_l=60, knee_l=100,
              lift=0.12, head=-18, squash=-0.4, sway=30, charge=0.6)),
    (0.65, _p(arm_r=176, elbow_r=8, twist=70, turn=60, lean=-8, leg_r=-10, knee_r=40, leg_l=50,
              knee_l=90, lift=0.18, head=-18, charge=0.2)),
    (0.85, _p(arm_r=80, elbow_r=60, leg_r=0, leg_l=24, knee_r=30, knee_l=30, lift=0.08)),
    (1, _p(knee_r=50, knee_l=54, leg_l=44, leg_r=10)),
], strike="wrist_r", active=(0.24, 0.66))
_add("special_spin_kick", "Chute furacão", _S, 12, 50, AIR, [
    (0, _p(lift=0, squash=0.4)),
    *[(0.15 + 0.7 * i / 8, _p(turn=90 * i, leg_r=88, knee_r=0, leg_l=8, knee_l=60, lift=0.14,
                              lean=0, arm_l=20, arm_r=10, arm_l_out=50, arm_r_out=50, sway=30))
      for i in range(9)],
    (1, _p(turn=720, lift=0, squash=0.4)),
], strike="ankle_r", active=(0.14, 0.86))
_add("special_rush", "Investida de ombro", _S, 8, 58, GUARD, [
    (0, {}), (0.25, _p(lean=-6, twist=-30, knee_r=44, knee_l=44, leg_l=40, squash=0.3)),
    (0.5, _p(lean=38, twist=56, arm_r=30, elbow_r=110, leg_l=60, knee_l=62, leg_r=-50, sway=50)),
    (0.78, _p(lean=36, twist=56, arm_r=30, elbow_r=110, leg_l=50, knee_l=40, leg_r=-44, sway=46)),
    (1, {}),
], strike="shoulder_r", active=(0.42, 0.8))
_add("special_barrage", "Sequência de socos", _S, 12, 45, {**GUARD, "lean": 14, "leg_l": 34}, [
    (0, _p(lean=6)),
    *[(0.1 + 0.8 * i / 8, _p(arm_r=92, elbow_r=0, arm_l=40, elbow_l=112, twist=34) if i % 2 == 0
       else _p(arm_l=88, elbow_l=0, arm_r=20, elbow_r=120, twist=-34)) for i in range(9)],
    (1, _p(lean=6)),
], strike="hands", active=(0.08, 0.92))
_add("super_charge", "Carregar poder", _S, 8, 80, {**GUARD, **_p(
    leg_r=14, leg_l=14, knee_r=36, knee_l=36, leg_out=20, twist=0, arm_r=20, arm_l=20, elbow_r=100,
    elbow_l=100, arm_r_out=26, arm_l_out=26, lean=0)}, [
    (0, _p(charge=0.2)), (0.5, _p(charge=0.7, head=-16, lean=-8, squash=0.2, sway=26)),
], loop=True)
_add("super_beam", "Rajada especial", _S, 12, 70, GUARD, [
    (0, {}), (0.18, {**_CUP, "charge": 0.4}), (0.42, {**_CUP, "charge": 1.3, "bob": -0.01}),
    (0.52, {**_PUSH, "charge": 1.5}), (0.65, {**_PUSH, "charge": 1.2, "lean": 16}),
    (0.78, {**_PUSH, "charge": 1.5}), (0.9, {**_PUSH, "charge": 0}), (1, {}),
], strike="wrist_r", active=(0.5, 0.82))
_add("super_combo", "Combo supremo", _S, 16, 55, {**GUARD, "lean": 12, "leg_l": 34}, [
    (0, _p(charge=1.1, knee_r=50, knee_l=50, leg_r=20, leg_l=40)), (0.16, _p(charge=0.4)),
    (0.26, _p(arm_l=88, elbow_l=0, arm_r=20, elbow_r=120, twist=-34)),
    (0.38, _p(arm_r=92, elbow_r=0, arm_l=40, elbow_l=112, twist=34)),
    (0.5, _p(arm_l=88, elbow_l=0, arm_r=20, elbow_r=120, twist=-34)),
    (0.62, _p(arm_r=130, elbow_r=30, arm_l=30, elbow_l=112, twist=40, lift=0.04)),
    (0.72, _p(arm_r=-40, elbow_r=90, twist=-50, charge=0.6)),
    (0.8, _p(arm_r=92, elbow_r=0, twist=56, lean=28, leg_l=50, knee_l=40, leg_r=-44)), (1, {}),
], strike="hands", active=(0.2, 0.9))
_add("transform", "Transformação", _S, 12, 80, GUARD, [
    (0, {}), (0.2, _p(knee_r=70, knee_l=70, leg_r=30, leg_l=50, lean=30, head=20, charge=0.3)),
    (0.5, _p(knee_r=76, knee_l=76, leg_r=34, leg_l=54, lean=34, head=24, charge=0.9)),
    (0.62, _p(arm_r=-40, arm_l=40, elbow_r=20, elbow_l=20, arm_r_out=50, arm_l_out=50, lean=-12,
              head=-26, charge=1.5, twist=0)),
    (0.85, _p(arm_r=-40, arm_l=40, elbow_r=20, elbow_l=20, arm_r_out=50, arm_l_out=50, lean=-10,
              head=-22, charge=1.2, twist=0)), (1, _p(charge=0.6))])
_add("grab", "Agarrar", _S, 5, 60, GUARD, [
    (0, {}), (0.5, {**BOTH_HANDS, **_p(twist=0, lean=18, leg_l=42, knee_l=34, leg_r=-34)}), (1, {}),
], strike="wrist_r", active=(0.4, 0.76))
_add("throw", "Arremessar", _S, 8, 70, GUARD, [
    (0, {**BOTH_HANDS, **_p(lean=14, twist=0)}),
    (0.3, {**BOTH_HANDS, **_p(twist=-50, elbow_r=60, elbow_l=60, knee_r=40, knee_l=40, leg_l=40)}),
    (0.6, {**BOTH_HANDS, **_p(twist=60, arm_r=60, arm_l=60, lean=36, elbow_r=0, elbow_l=0, leg_l=44,
                              knee_l=36)}), (1, {}),
], strike="wrist_r", active=(0.5, 0.72))
_add("throw_back", "Arremesso para trás", _S, 9, 70, GUARD, [
    (0, {**BOTH_HANDS, **_p(lean=14, twist=0)}),
    (0.3, {**BOTH_HANDS, **_p(lean=0, arm_r=120, arm_l=120, knee_r=50, knee_l=50, leg_l=50,
                              leg_r=20)}),
    (0.65, {**BOTH_HANDS, **_p(arm_r=176, arm_l=176, elbow_r=0, elbow_l=0, lean=-48, head=-20,
                               knee_r=50, knee_l=50, leg_r=26, leg_l=40)}), (1, {}),
], strike="wrist_r", active=(0.45, 0.76))

# --- fighting: defence, damage and presentation ---------------------------------------------------
_D = "Luta: defesa e dano"
_COVER = _p(arm_r=80, elbow_r=112, arm_l=84, elbow_l=108, arm_r_out=-8, arm_l_out=-8, twist=0)
_add("block_high", "Defesa em pé", _D, 3, 60, GUARD, [
    (0, _p(arm_r=60)), (0.5, {**_COVER, "lean": -4}), (1, {**_COVER, "lean": -7, "knee_l": 26})])
_add("block_low", "Defesa abaixado", _D, 3, 60, CROUCH, [
    (0, {}), (0.5, {**_COVER, "arm_r": 62, "arm_l": 66}),
    (1, {**_COVER, "arm_r": 58, "arm_l": 62, "lean": 10})])
_add("block_air", "Defesa no ar", _D, 3, 60, AIR, [(0, {}), (0.5, _COVER), (1, {**_COVER, "lean": -8})])
_add("parry", "Aparar", _D, 4, 50, GUARD, [
    (0, {}), (0.4, _p(arm_l=100, elbow_l=30, arm_l_out=30, twist=-26, lean=2)), (1, {})])
_FLAIL = _p(arm_r=30, arm_l=40, elbow_r=30, elbow_l=30, arm_r_out=40, arm_l_out=40, eyes=0)
_add("hit_high", "Golpe no rosto", _D, 5, 60, GUARD, [
    (0, _p(eyes=0)), (0.35, {**_FLAIL, **_p(lean=-20, head=-34, twist=20, leg_r=-26, knee_r=30)}),
    (1, {})])
_add("hit_low", "Golpe na barriga", _D, 5, 60, GUARD, [
    (0, _p(eyes=0)), (0.35, _p(lean=40, head=18, arm_r=30, elbow_r=90, arm_l=36, elbow_l=90, eyes=0,
                               leg_l=34, knee_l=26, leg_r=0, knee_r=24)), (1, {})])
_add("hit_heavy", "Golpe forte recebido", _D, 7, 65, GUARD, [
    (0, _p(eyes=0)), (0.3, {**_FLAIL, **_p(lean=-34, head=-36, twist=36, leg_l=36, leg_r=-34,
                                           knee_r=36, arm_r=-20)}),
    (0.65, {**_FLAIL, **_p(lean=-18, head=-14, leg_r=-34, knee_r=30)}), (1, {})])
_add("hit_crouch", "Golpe abaixado", _D, 4, 60, CROUCH, [
    (0, _p(eyes=0)), (0.4, {**_FLAIL, **_p(lean=-8, head=-28)}), (1, {})])
_add("hit_air", "Golpe no ar", _D, 6, 65, {**_FLAIL, "lift": 0.10}, [
    (0, _p(lean=-20, head=-20)), (0.5, _p(fall=52, leg_r=40, leg_l=56, knee_r=30, knee_l=20)),
    (1, _p(fall=82, leg_r=30, leg_l=44, knee_r=30, knee_l=16, lift=0.05))])
_add("electrocuted", "Choque", _D, 6, 50, {**_FLAIL, **_p(leg_out=22, arm_r_out=70, arm_l_out=70,
                                                         eyes=1)}, [
    (0, _p(arm_r=10, arm_l=40)), (0.25, _p(arm_r=50, arm_l=0, knee_r=30, head=-20)),
    (0.5, _p(arm_r=0, arm_l=50, twist=16)), (0.75, _p(arm_r=40, arm_l=10, knee_l=30, head=-14))],
    loop=True)
_add("dizzy", "Tonto", _D, 8, 110, _p(arm_r=6, arm_l=6, elbow_r=14, elbow_l=14, knee_r=16, knee_l=16,
                                     leg_l=12, leg_r=-8, eyes=0), [
    (0, _p(lean=14, head=18, twist=-10)), (0.25, _p(lean=2, head=6, twist=14, head_turn=26)),
    (0.5, _p(lean=-10, head=-14, twist=10)), (0.75, _p(lean=4, head=8, twist=-14, head_turn=-26))],
    loop=True)
_add("knockdown", "Queda", _D, 8, [60, 60, 60, 70, 70, 80, 80, 200], _FLAIL, [
    (0, _p(lean=-20, head=-24)), (0.3, _p(fall=46, leg_r=50, leg_l=66, knee_r=40, knee_l=30,
                                         lift=0.12)),
    (0.55, _p(fall=84, leg_r=44, leg_l=58, knee_r=40, knee_l=20, squash=0.4)),
    (0.75, {**DOWN, **_p(leg_r=24, leg_l=36, knee_r=30, lift=0.03)}), (1, DOWN)])
_add("thrown", "Ser arremessado", _D, 10, [60, 60, 60, 60, 60, 60, 70, 70, 80, 160], _FLAIL, [
    (0, _p(lean=-20, head=-24, lift=0.04)),
    (0.25, _p(fall=60, leg_r=50, leg_l=66, knee_r=40, lift=0.16)),
    (0.45, _p(fall=84, leg_r=60, leg_l=70, knee_r=50, knee_l=40, lift=0.14)),
    (0.65, _p(fall=86, leg_r=30, leg_l=44, knee_r=30, lift=0.03)),
    (0.8, {**DOWN, **_p(leg_r=24, leg_l=36, knee_r=30, lift=0.05)}), (1, DOWN)])
_add("lying", "Caído", _D, 2, 400, DOWN, [(0, {}), (0.5, _p(squash=1.25))], loop=True)
_add("get_up", "Levantar", _D, 7, 75, GUARD, [
    (0, DOWN), (0.3, _p(fall=48, leg_r=88, leg_l=94, knee_r=126, knee_l=110, arm_r=-46, arm_l=-40,
                        elbow_r=10, elbow_l=10)),
    (0.6, CROUCH), (1, {})])
_add("tech_roll", "Rolar ao levantar", _D, 8, 55, CROUCH, [
    (0, _p(fall=88, leg_r=100, leg_l=100, knee_r=120, knee_l=120)),
    (0.7, _p(fall=360, leg_r=100, leg_l=104, knee_r=136, knee_l=130)), (1, _p(fall=360))])
_add("ko", "Nocaute", _D, 10, [70, 70, 70, 80, 90, 90, 90, 100, 120, 600], _FLAIL, [
    (0, _p(lean=-26, head=-36)), (0.25, _p(fall=30, leg_r=30, leg_l=46, knee_r=30, lift=0.14)),
    (0.5, _p(fall=84, leg_r=40, leg_l=56, knee_r=30, knee_l=20)),
    (0.65, _p(fall=80, leg_r=20, leg_l=30, lift=0.05)), (0.8, DOWN), (1, DOWN)])
_P = "Luta: apresentação"
_add("intro", "Entrada", _P, 10, 90, {}, [
    (0, _p(arm_r=30, arm_l=34, elbow_r=112, elbow_l=112, arm_r_out=-18, arm_l_out=-18, head=16)),
    (0.35, _p(arm_r=30, arm_l=34, elbow_r=112, elbow_l=112, arm_r_out=-18, arm_l_out=-18)),
    (0.6, _p(arm_r=80, elbow_r=60, twist=30, lean=8)), (1, GUARD)])
_add("taunt", "Provocar", _P, 8, 100, GUARD, [
    (0, {}), (0.25, _p(arm_l=86, elbow_l=10, lean=-4)), (0.45, _p(arm_l=86, elbow_l=80, lean=-4)),
    (0.65, _p(arm_l=86, elbow_l=10, lean=-4)), (0.8, _p(arm_l=86, elbow_l=80, lean=-4)), (1, {})])
_add("victory", "Vitória", _P, 8, 110, _p(leg_out=9), [
    (0, {}), (0.3, _p(knee_r=30, knee_l=30, leg_r=16, leg_l=16, arm_r=40, elbow_r=110, wrist=10)),
    (0.6, _p(arm_r=122, elbow_r=4, head=-10, lean=-6, arm_l=10, elbow_l=100, arm_l_out=34,
             wrist=40)),
    (1, _p(arm_r=118, elbow_r=8, head=-8, lean=-5, arm_l=10, elbow_l=100, arm_l_out=34, wrist=40))])
_add("victory_pose", "Braços cruzados", _P, 6, 130, _p(stow=1), [
    (0, {}), (0.5, _p(arm_r=36, arm_l=42, elbow_r=108, elbow_l=108, arm_r_out=-24, arm_l_out=-24)),
    (1, _p(arm_r=36, arm_l=42, elbow_r=108, elbow_l=108, arm_r_out=-24, arm_l_out=-24, lean=-6,
           head=-8))])
_add("defeat", "Derrota", _P, 6, 130, {}, [
    (0, {}), (0.6, _p(leg_r=-4, knee_r=96, leg_l=84, knee_l=92, lean=26, head=28, arm_r=20,
                      arm_l=40, eyes=0)),
    (1, _p(leg_r=-4, knee_r=96, leg_l=84, knee_l=92, lean=32, head=34, arm_r=26, arm_l=46, eyes=0))])

# --- shared movement ------------------------------------------------------------------------------
_M = "Movimento"
# Rolled into a ball: chin on the chest, knees held by the hands.
_TUCK = _p(leg_r=128, leg_l=132, knee_r=142, knee_l=142, arm_r=48, arm_l=48, elbow_r=50, elbow_l=50,
           lean=44, head=34)
_add("jump", "Pular", _M, 5, 70, _p(ready=1), [
    (0, _p(leg_r=40, leg_l=46, knee_r=82, knee_l=86, arm_r=-34, arm_l=-34, lean=14, squash=0.4,
           wrist=90)),
    (0.35, _p(leg_r=-34, leg_l=40, knee_r=10, knee_l=56, arm_r=-46, elbow_r=30, arm_l=112,
              elbow_l=6, wrist=60, squash=-0.4, lift=0.06, head=-10, lean=8)),
    (1, _p(leg_r=-34, leg_l=92, knee_r=58, knee_l=104, arm_r=-50, elbow_r=36, arm_l=92, elbow_l=14,
           wrist=60, lift=0.10, sway=20, head=-6, lean=6))])
_add("fall", "Cair", _M, 4, 90, _p(ready=1, leg_r=-26, leg_l=48, knee_r=52, knee_l=30, lift=0.08,
                                  sway=-4, gust=0.8, wrist=66, head=10, lean=4), [
    (0, _p(arm_r=-52, elbow_r=34, arm_l=84, elbow_l=12, arm_r_out=40, arm_l_out=34)),
    (0.5, _p(arm_r=-66, elbow_r=28, arm_l=104, elbow_l=8, arm_r_out=46, arm_l_out=40, leg_r=-32,
             leg_l=40, gust=1, sway=4))], loop=True)
_add("land", "Aterrissar", _M, 4, 60, _p(ready=1), [
    (0, _p(leg_r=60, leg_l=66, knee_r=112, knee_l=116, lean=20, squash=0.8, arm_r=40, arm_l=40)),
    (0.5, _p(leg_r=40, leg_l=44, knee_r=76, knee_l=78, lean=14, squash=0.4)), (1, {})])
_add("double_jump", "Pulo duplo", _M, 7, 55, {**_TUCK, "lift": 0.12, "stow": 1}, [
    (0, _p(leg_r=10, leg_l=30, knee_r=30, knee_l=40, lean=0, head=0)),
    (0.25, _p(fall=-90)), (0.7, _p(fall=-290)),
    (1, _p(fall=-360, leg_r=10, leg_l=34, knee_r=34, knee_l=44, arm_r=110, arm_l=110, lean=0,
           head=0))])
_add("crouch", "Abaixar", _M, 3, 70, _p(ready=1), [
    (0, {}), (1, _p(leg_r=70, leg_l=84, knee_r=128, knee_l=126, lean=18, arm_r=30, arm_l=36))])
_add("sneak", "Andar abaixado", _M, 8, 110, _p(
    ready=1, lean=28, arm_r=26, arm_l=30, elbow_r=60, elbow_l=60), [
    (0, _p(leg_r=72, knee_r=84, leg_l=6, knee_l=70)),
    (0.25, _p(leg_r=44, knee_r=80, leg_l=44, knee_l=112)),
    (0.5, _p(leg_l=72, knee_l=84, leg_r=6, knee_r=70)),
    (0.75, _p(leg_l=44, knee_l=80, leg_r=44, knee_r=112))], loop=True)
_add("crawl", "Rastejar", _M, 6, 120, _p(fall=-70, head=-52, elbow_r=8, elbow_l=8, stow=1), [
    (0, _p(arm_r=96, arm_l=52, leg_r=46, leg_l=92, knee_r=70, knee_l=100)),
    (0.5, _p(arm_l=96, arm_r=52, leg_l=46, leg_r=92, knee_l=70, knee_r=100))], loop=True)
_add("roll", "Rolar", _M, 8, 50, {**_TUCK, "stow": 1}, [
    (0, _p(fall=0)), (0.9, _p(fall=-360)),
    (1, _p(fall=-360, leg_r=50, leg_l=60, knee_r=90, knee_l=96, lean=20, head=0))])
_add("dash", "Dash", _M, 4, 55, {}, [
    (0, _p(lean=16, knee_r=30, knee_l=30, leg_l=26, squash=0.2)),
    (0.4, _p(lean=40, leg_r=-52, knee_r=10, leg_l=66, knee_l=76, arm_r=-50, arm_l=-46, sway=60)),
    (1, _p(lean=36, leg_r=-46, knee_r=14, leg_l=58, knee_l=66, arm_r=-46, arm_l=-42, sway=56))])
_add("slide", "Deslizar", _M, 5, 70, {}, [
    (0, _p(lean=20, knee_l=40, leg_l=50)),
    (0.4, _p(fall=52, leg_r=66, knee_r=110, leg_l=36, knee_l=2, arm_r=-30, arm_l=60, head=20)),
    (1, _p(fall=54, leg_r=66, knee_r=110, leg_l=34, knee_l=0, arm_r=-34, arm_l=56, head=20))])
_add("climb", "Escalar", _M, 6, 110, _p(arm_r_out=10, arm_l_out=10, lift=0.02, stow=1), [
    (0, _p(arm_r=116, elbow_r=0, arm_l=64, elbow_l=50, leg_l=76, knee_l=94, leg_r=10, knee_r=20)),
    (0.5, _p(arm_l=116, elbow_l=0, arm_r=64, elbow_r=50, leg_r=76, knee_r=94, leg_l=10,
             knee_l=20))], loop=True)
_add("ledge_hang", "Pendurado", _M, 4, 160, _p(arm_r=120, arm_l=126, elbow_r=0, elbow_l=0, lift=0.05,
                                             arm_r_out=6, arm_l_out=6, stow=1), [
    (0, _p(leg_r=8, leg_l=2, knee_r=14, knee_l=10)),
    (0.5, _p(leg_r=-2, leg_l=10, knee_r=10, knee_l=18))], loop=True)
_add("ledge_climb", "Subir na borda", _M, 6, 80, _p(stow=1), [
    (0, _p(arm_r=120, arm_l=126, elbow_r=0, elbow_l=0, lift=0.05)),
    (0.5, _p(arm_r=40, arm_l=40, elbow_r=40, elbow_l=40, leg_r=92, knee_r=110, lean=40, lift=0.05)),
    (1, {})])
_add("wall_slide", "Escorregar na parede", _M, 3, 120, _p(
    arm_l=150, elbow_l=10, arm_r=20, leg_r=50, knee_r=90, leg_l=30, knee_l=50, lift=0.05, lean=-6,
    stow=1), [
    (0, {}), (0.5, _p(arm_l=144, sway=14))], loop=True)
_add("swim", "Nadar", _M, 8, 100, _p(fall=-74, head=-50, lift=0.16, leg_out=8, stow=1), [
    (0, _p(arm_r=176, arm_l=176, elbow_r=0, elbow_l=0, leg_r=14, leg_l=-14)),
    (0.35, _p(arm_r=100, arm_l=100, arm_r_out=60, arm_l_out=60, leg_r=-14, leg_l=14, knee_r=20)),
    (0.65, _p(arm_r=10, arm_l=10, leg_r=30, leg_l=30, knee_r=60, knee_l=60))], loop=True)
_add("fly", "Voar", _M, 4, 120, _p(fall=-66, head=-34, lift=0.16, arm_r=176, elbow_r=0, arm_l=10,
                                  sway=50, stow=1), [
    (0, _p(leg_r=0, leg_l=-6)), (0.5, _p(leg_r=-6, leg_l=0, bob=0.01, sway=58))], loop=True)
_add("push", "Empurrar", _M, 6, 120, {**BOTH_HANDS, "lean": 26, "elbow_r": 6, "elbow_l": 6, "stow": 1}, [
    (0, _p(leg_r=30, leg_l=-40, knee_r=30, knee_l=10)),
    (0.25, _p(leg_r=0, leg_l=-6, knee_r=20, knee_l=50)),
    (0.5, _p(leg_l=30, leg_r=-40, knee_l=30, knee_r=10)),
    (0.75, _p(leg_l=0, leg_r=-6, knee_l=20, knee_r=50))], loop=True)
_add("pull", "Puxar", _M, 6, 120, {**BOTH_HANDS, "lean": -18, "arm_r": 66, "arm_l": 66, "stow": 1}, [
    (0, _p(leg_r=36, leg_l=-14, knee_r=30, knee_l=30)),
    (0.25, _p(leg_r=16, leg_l=10, knee_r=20, knee_l=50)),
    (0.5, _p(leg_l=36, leg_r=-14, knee_l=30, knee_r=30)),
    (0.75, _p(leg_l=16, leg_r=10, knee_l=20, knee_r=50))], loop=True)

# --- armed and magic combat -----------------------------------------------------------------------
_W = "Combate"
_SWING = _p(arm_r=140, elbow_r=60, wrist=20, arm_r_out=26, twist=-34, lean=-6, leg_r=-14, leg_l=14)
_CUT = _p(arm_r=56, elbow_r=4, wrist=34, twist=32, lean=17, leg_r=-26, leg_l=32, knee_l=24)
_add("combo_1", "Combo 1", _W, 5, [70, 60, 50, 80, 80], {}, [
    (0, {}), (0.3, _SWING), (0.55, _CUT), (1, {**_CUT, "lean": 10, "wrist": 26})],
    strike="weapon", active=(0.45, 0.76))
_add("combo_2", "Combo 2", _W, 5, [50, 60, 50, 80, 80], {}, [
    (0, {**_CUT, "lean": 10}), (0.25, _p(arm_r=30, elbow_r=40, wrist=-10, arm_r_out=-26, twist=48)),
    (0.55, _p(arm_r=110, elbow_r=6, wrist=20, arm_r_out=46, twist=-26, lean=8, leg_l=26,
              leg_r=-22)), (1, _p(arm_r=130, elbow_r=30, wrist=20, arm_r_out=50, twist=-36))],
    strike="weapon", active=(0.4, 0.76))
_add("combo_3", "Combo 3 (final)", _W, 7, [60, 80, 60, 50, 100, 90, 90], {}, [
    (0, _SWING), (0.3, _p(arm_r=176, elbow_r=50, arm_l=170, elbow_l=50, wrist=0, lean=-16, lift=0.05,
                          leg_r=20, knee_r=60, squash=-0.3)),
    (0.55, _p(arm_r=50, elbow_r=0, arm_l=50, elbow_l=0, wrist=20, lean=36, leg_l=56, knee_l=56,
              leg_r=-30, squash=0.4)),
    (0.8, _p(arm_r=46, elbow_r=0, arm_l=46, elbow_l=0, wrist=16, lean=36, leg_l=56, knee_l=56,
             leg_r=-30, squash=0.4)), (1, {})], strike="weapon", active=(0.45, 0.7))
_add("thrust", "Estocada", _W, 6, [70, 80, 50, 80, 70, 70], {}, [
    (0, {}), (0.25, _p(arm_r=-10, elbow_r=90, wrist=10, twist=-40, lean=-4, leg_l=16)),
    (0.45, _p(arm_r=90, elbow_r=0, wrist=0, twist=40, lean=20, leg_l=46, knee_l=38, leg_r=-36)),
    (0.65, _p(arm_r=90, elbow_r=4, wrist=0, twist=38, lean=18, leg_l=44, knee_l=36, leg_r=-34)),
    (1, {})], strike="weapon", active=(0.38, 0.65))
_add("spin_attack", "Ataque giratório", _W, 8, 55, _p(
    arm_r=88, elbow_r=0, wrist=4, arm_r_out=40, knee_r=30, knee_l=30, leg_l=24), [
    (0, _p(turn=-50, twist=-30)), (0.15, _p(turn=-30, twist=-30)), (0.8, _p(turn=360, sway=40)),
    (1, _p(turn=360, sway=20))], strike="weapon", active=(0.18, 0.82))
_add("air_attack", "Ataque no ar", _W, 5, 60, {**_CUT, **_p(lift=0.10, leg_r=20, knee_r=70, leg_l=50,
                                                         knee_l=80)}, [
    (0, _p(arm_r=150, elbow_r=60, twist=-30, lean=-6)), (0.5, {}), (1, _p(arm_r=30, lean=20))],
    strike="weapon", active=(0.35, 0.76))
_add("charge_attack", "Carregar golpe", _W, 4, 100, {**_SWING, "knee_r": 34, "knee_l": 34}, [
    (0, _p(charge=0.2)), (0.5, _p(charge=0.5, bob=-0.01, squash=0.15))], loop=True)
_add("block", "Defender", _W, 3, 80, _p(knee_r=22, knee_l=24, leg_l=18, leg_r=-12), [
    (0, {}), (1, _p(arm_l=78, elbow_l=62, arm_l_out=-10, arm_r=70, elbow_r=90, wrist=10, lean=6,
                    twist=-20))])
_add("cast", "Lançar magia", _W, 8, 85, {}, [
    (0, {}), (0.3, _p(arm_l=30, elbow_l=90, arm_r=30, lean=-4, charge=0.3)),
    (0.55, _p(arm_l=150, elbow_l=20, arm_r=100, elbow_r=30, wrist=40, lean=-10, head=-14,
              charge=0.9)),
    (0.72, _p(arm_l=92, elbow_l=0, arm_r=70, elbow_r=20, wrist=40, lean=16, leg_l=26, leg_r=-20,
              charge=0.7)), (1, {})], strike="wrist_l", active=(0.62, 0.8))
_add("summon", "Invocar", _W, 8, 95, _p(leg_out=9), [
    (0, _p(charge=0)), (0.5, _p(arm_r=130, arm_l=130, arm_r_out=46, arm_l_out=46, elbow_r=10,
                               elbow_l=10, wrist=20, head=-20, lean=-8, charge=0.8, sway=26)),
], loop=True)

# --- shooting -------------------------------------------------------------------------------------
_G = "Tiro"
_add("aim", "Mirar", _G, 4, 160, AIM, [(0, {}), (0.5, _p(bob=-0.008, squash=0.08))], loop=True)
_add("shoot", "Atirar", _G, 4, [50, 60, 60, 80], AIM, [
    (0, {}), (0.34, _p(flash=1, lean=-2, twist=-6)), (0.67, _p(flash=0, lean=-4)), (1, {})],
    strike="weapon", active=(0.3, 0.4))
_add("shoot_auto", "Rajada", _G, 4, 45, AIM, [
    (0, _p(flash=1, lean=0)), (0.25, _p(flash=0, lean=3)), (0.5, _p(flash=0.8, lean=1)),
    (0.75, _p(flash=0, lean=4))], loop=True)
_RUN_LEGS: Keys = [
    (0, _p(leg_r=46, leg_l=-44, knee_r=8, knee_l=24)),
    (0.25, _p(leg_r=4, leg_l=20, knee_r=20, knee_l=86, bob=0.01)),
    (0.5, _p(leg_l=46, leg_r=-44, knee_l=8, knee_r=24)),
    (0.75, _p(leg_l=4, leg_r=20, knee_l=20, knee_r=86, bob=0.01))]
_add("run_shoot", "Correr atirando", _G, 8, 75, {**AIM, "lean": 12}, [
    (t, {**k, "flash": float(t in (0, 0.5))}) for t, k in _RUN_LEGS], loop=True)
_add("crouch_shoot", "Atirar abaixado", _G, 4, 60, {**AIM, **_p(
    leg_r=-2, knee_r=92, leg_l=86, knee_l=92, lean=6)}, [
    (0, {}), (0.34, _p(flash=1, lean=2)), (1, {})], strike="weapon", active=(0.3, 0.4))
_add("prone_shoot", "Atirar deitado", _G, 4, 60, _p(
    fall=-84, draw=1, aim=172, head=-56, leg_out=14), [
    (0, {}), (0.34, _p(flash=1)), (1, {})], strike="weapon", active=(0.3, 0.4))
_add("shoot_up", "Atirar para cima", _G, 4, 60, {**AIM, "aim": 172, "head": -20}, [
    (0, {}), (0.34, _p(flash=1, squash=0.15)), (1, {})], strike="weapon", active=(0.3, 0.4))
_add("jump_shoot", "Atirar no ar", _G, 4, 60, {**AIM, **_p(leg_r=26, knee_r=70, leg_l=56, knee_l=84,
                                                         lift=0.10)}, [
    (0, {}), (0.34, _p(flash=1, lean=0)), (1, {})], strike="weapon", active=(0.3, 0.4))
_add("reload", "Recarregar", _G, 8, 90, _p(arm_r=50, elbow_r=60, leg_l=10, leg_r=-10), [
    (0, _p(arm_l=50, elbow_l=60)), (0.3, _p(arm_l=-10, elbow_l=20, head=14)),
    (0.6, _p(arm_l=48, elbow_l=66, arm_l_out=-20, head=18)),
    (0.8, _p(arm_l=60, elbow_l=60, arm_l_out=-20, head=10, bob=0.006)), (1, _p(arm_l=50, elbow_l=60))])
_add("throw_item", "Arremessar item", _G, 6, 70, {}, [
    (0, {}), (0.35, _p(arm_l=165, elbow_l=80, twist=34, lean=-14, leg_l=26, leg_r=-10)),
    (0.6, _p(arm_l=80, elbow_l=0, twist=-36, lean=20, leg_l=36, knee_l=26, leg_r=-30)), (1, {})],
    strike="wrist_l", active=(0.5, 0.7))

# --- everyday life, farming and building ----------------------------------------------------------
_L = "Vida e trabalho"
_add("interact", "Interagir", _L, 5, 90, {}, [
    (0, {}), (0.5, _p(arm_l=86, elbow_l=6, lean=10)), (1, {})])
_add("pick_up", "Pegar do chão", _L, 6, 90, {}, [
    (0, {}), (0.5, _p(leg_r=60, leg_l=74, knee_r=110, knee_l=108, lean=44, arm_l=50, elbow_l=0,
                      arm_r=20)), (1, _p(arm_l=70, elbow_l=80))])
_add("item_get", "Conseguiu um item", _L, 6, 110, _p(stow=1), [
    (0, _p(knee_r=30, knee_l=30, leg_r=16, leg_l=16)),
    (0.5, _p(arm_l=176, elbow_l=0, head=-16)), (1, _p(arm_l=176, elbow_l=0, head=-14))])
_add("carry_walk", "Carregar andando", _L, 8, 105, _p(arm_r=168, arm_l=168, elbow_r=20, elbow_l=20,
                                                   stow=1), [
    (0, _p(leg_r=28, leg_l=-28, knee_l=12)), (0.25, _p(leg_r=2, leg_l=8, knee_l=48, bob=0.01)),
    (0.5, _p(leg_l=28, leg_r=-28, knee_r=12)), (0.75, _p(leg_l=2, leg_r=8, knee_r=48, bob=0.01))],
    loop=True)
_add("drink", "Beber", _L, 6, 120, _p(stow=1), [
    (0, {}), (0.4, _p(arm_l=70, elbow_l=128, arm_l_out=-14, head=-22, lean=-6)),
    (0.8, _p(arm_l=74, elbow_l=130, arm_l_out=-14, head=-28, lean=-8)), (1, {})])
_add("talk", "Conversar", _L, 6, 140, _p(stow=1), [
    (0, {}), (0.33, _p(arm_l=50, elbow_l=66, arm_l_out=26, head=6)),
    (0.66, _p(arm_l=34, elbow_l=80, head=-6))], loop=True)
_add("wave", "Acenar", _L, 6, 110, _p(arm_l=160, elbow_l=20, stow=1), [
    (0, _p(arm_l_out=34)), (0.5, _p(arm_l_out=2))], loop=True)
_add("cheer", "Comemorar", _L, 6, 100, _p(stow=1), [
    (0, _p(arm_r=120, arm_l=120, elbow_r=60, elbow_l=60, knee_r=30, knee_l=30, leg_r=16, leg_l=16)),
    (0.5, _p(arm_r=172, arm_l=172, elbow_r=0, elbow_l=0, lift=0.07, head=-10, wrist=0))], loop=True)
_add("dance", "Dançar", _L, 8, 110, _p(leg_out=10, stow=1), [
    (0, _p(arm_r=110, elbow_r=60, arm_l=10, elbow_l=80, twist=24, knee_r=34, leg_r=20)),
    (0.25, _p(arm_r=60, elbow_r=80, arm_l=60, elbow_l=80, bob=0.01)),
    (0.5, _p(arm_l=110, elbow_l=60, arm_r=10, elbow_r=80, twist=-24, knee_l=34, leg_l=20)),
    (0.75, _p(arm_r=60, elbow_r=80, arm_l=60, elbow_l=80, bob=0.01))], loop=True)
_add("sit", "Sentar", _L, 4, 110, _p(stow=1), [
    (0, {}), (1, _p(leg_r=86, leg_l=90, knee_r=6, knee_l=10, lean=-6, arm_r=20, arm_l=24, wrist=60))])
_add("sleep", "Dormir", _L, 4, 350, DOWN, [
    (0, _p(arm_r=30, elbow_r=90, arm_r_out=10, arm_l_out=20)),
    (0.5, _p(arm_r=30, elbow_r=90, arm_r_out=10, arm_l_out=20, squash=1.1, bob=0.006))], loop=True)
_add("scared", "Assustado", _L, 4, 70, _p(arm_r=70, arm_l=74, elbow_r=126, elbow_l=126, lean=-10,
                                        knee_r=26, knee_l=26, leg_l=20), [
    (0, _p(twist=-3)), (0.5, _p(twist=3, bob=-0.006))], loop=True)
_WORK = _p(arm_r=150, arm_l=140, elbow_r=40, elbow_l=40, wrist=0, lean=-8)
_HITS = _p(arm_r=58, arm_l=54, elbow_r=6, elbow_l=6, wrist=0, lean=30, leg_l=26, knee_l=24, leg_r=-16)
for _name, _label in (("chop", "Cortar lenha"), ("mine", "Minerar"), ("till", "Arar a terra"),
                      ("build", "Construir")):
    _deep = {"chop": 58.0, "mine": 52.0, "till": 34.0, "build": 62.0}[_name]
    _add(_name, _label, _L, 8, [80, 80, 90, 45, 50, 90, 80, 70], {}, [
        (0, {}), (0.35, _WORK), (0.6, {**_HITS, "arm_r": _deep, "arm_l": _deep - 4}),
        (0.75, {**_HITS, "arm_r": _deep - 3, "arm_l": _deep - 7}), (1, {})],
        strike="weapon", active=(0.5, 0.65))
_add("water", "Regar", _L, 8, 100, {**BOTH_HANDS, "arm_r": 58, "arm_l": 58}, [
    (0, {}), (0.5, _p(lean=14, arm_r=66, arm_l=66, twist=10))], loop=True)
_add("plant", "Plantar", _L, 8, 90, _p(leg_r=-4, knee_r=96, leg_l=84, knee_l=92), [
    (0, _p(lean=16)), (0.5, _p(lean=40, arm_l=50, elbow_l=0)), (1, _p(lean=16))])
_add("fish_cast", "Lançar a vara", _L, 8, 75, {}, [
    (0, {}), (0.4, _p(arm_r=160, elbow_r=50, wrist=20, lean=-10)),
    (0.7, _p(arm_r=80, elbow_r=0, wrist=20, lean=12)), (1, _p(arm_r=60, elbow_r=20, wrist=20))])
_add("fish_wait", "Pescar", _L, 6, 150, _p(arm_r=60, elbow_r=20, wrist=20, arm_l=50, elbow_l=40), [
    (0, {}), (0.5, _p(arm_r=56, bob=-0.008))], loop=True)

# --- sports ---------------------------------------------------------------------------------------
_E = "Esportes"
_add("kick_ball", "Chutar bola", _E, 7, 65, {}, [
    (0, _p(leg_l=20)), (0.35, _p(leg_r=-52, knee_r=80, leg_l=10, lean=8, arm_l=60, arm_r=-30)),
    (0.6, _p(leg_r=72, knee_r=0, leg_l=-6, lean=-14, arm_l=-30, arm_r=50)),
    (0.78, _p(leg_r=88, knee_r=6, leg_l=-6, lean=-16, arm_l=-30, arm_r=54)), (1, {})],
    strike="ankle_r", active=(0.48, 0.7))
_add("header", "Cabecear", _E, 6, 70, _p(lift=0.10, leg_r=-10, leg_l=20, knee_r=60, knee_l=50), [
    (0, _p(lift=0, knee_r=70, knee_l=70, leg_r=36, leg_l=36)),
    (0.4, _p(lean=-20, head=-24, arm_r=60, arm_l=60)), (0.65, _p(lean=22, head=22)),
    (1, _p(lift=0.03))], strike="nose", active=(0.55, 0.85))
_add("goalkeeper_dive", "Defesa do goleiro", _E, 7, 65, {}, [
    (0, _p(knee_r=50, knee_l=50, leg_r=30, leg_l=30, arm_r=60, arm_l=60)),
    (0.5, _p(fall=-62, arm_r=170, arm_l=170, elbow_r=0, elbow_l=0, lift=0.16, knee_l=40)),
    (1, _p(fall=-88, arm_r=170, arm_l=170, elbow_r=0, elbow_l=0))])
_add("dribble", "Driblar", _E, 6, 85, _p(lean=16, leg_out=9), [
    (0, _p(arm_l=70, elbow_l=20, leg_r=40, leg_l=-30, knee_r=40, knee_l=20)),
    (0.5, _p(arm_l=30, elbow_l=20, leg_l=40, leg_r=-30, knee_l=40, knee_r=20))], loop=True)
_add("jump_shot", "Arremesso", _E, 7, 75, {}, [
    (0, _p(knee_r=80, knee_l=80, leg_r=40, leg_l=44, arm_r=70, arm_l=70, elbow_r=90, elbow_l=90)),
    (0.5, _p(arm_r=160, arm_l=150, elbow_r=60, elbow_l=50, lift=0.10)),
    (0.72, _p(arm_r=158, elbow_r=0, arm_l=130, lift=0.12)), (1, _p(knee_r=20, knee_l=20))])
_add("racket_swing", "Raquetada", _E, 6, 65, {}, [
    (0, {}), (0.3, _p(arm_r=-40, elbow_r=30, arm_r_out=50, wrist=60, twist=-50)),
    (0.6, _p(arm_r=94, elbow_r=0, arm_r_out=10, wrist=10, twist=40, lean=12, leg_l=30, leg_r=-24)),
    (1, _p(arm_r=140, elbow_r=60, arm_r_out=-30, wrist=20, twist=50))],
    strike="weapon", active=(0.45, 0.7))
