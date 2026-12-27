"""The moves of a battle in turns (JRPG), made of the same painted poses as those of a fight.

Heroes and enemies stand on both sides. One runs to the other, strikes and leaps back to its place.
In between, the body tells its state: ready, defending, weak, poisoned, asleep or out of the battle.
"""

from __future__ import annotations

from collections.abc import Mapping

from spriteforge.fighter.clips import Clip, Hold, Reach
from spriteforge.fighter.clips import make_step as _s
from spriteforge.fighter.clips import make_strike as _strike
from spriteforge.fighter.gear import GEAR
from spriteforge.fighter.roles import Book


def _arms(near: tuple[float, float], far: tuple[float, float], blade: float = 0) -> Hold:
    """Where both hands go, and where a weapon points if there is one in the near hand."""
    return Hold(Reach(*near), blade, far=Reach(*far))


_KIND = "RPG por turnos"
_BACK = _s("idle3", 70)
_OPEN = _arms((64, .92), (50, .9), 92)  # both arms raised to the sky
_CALL = _arms((82, .95), (70, .92), 94)
_ROAR = _arms((-128, .8), (-38, .8), 196)
_SIP = _arms((-104, .8), (47, .43), 192)  # drinks with the far hand, so the near one keeps the weapon

OWN_CLIPS: dict[str, Clip] = {
    "step_in": Clip([_s("crouch", 40, sy=.97), _s("dash", 60, sx=1.05), _s("run1", 60), _s("run2", 60),
                     _s("run3", 60), _s("run4", 60), _s("run5", 60), _s("run6", 60),
                     _s("strong_1", 50)]),
    "step_back": Clip([_s("crouch", 60, sy=.96), _s("backdash", 70, 0, .12), _s("backdash", 90, 0, .20),
                       _s("backdash", 70, 0, .10), _s("crouch", 60, sy=.96), _s("idle3", 60)]),
    "cast": _strike(
        [_s("idle3", 70), _s("ball_1", 90, glow=.3, aura=.25), _s("ball_1", 80, -.005, glow=.6, aura=.4),
         _s("ball_1", 80, .005, glow=.85, aura=.55), _s("ball_1", 70, glow=1.05, aura=.65)],
        [_s("ball_2", 60, .03, sx=1.03, glow=1.1), _s("ball_2", 120, .02, glow=.8),
         _s("ball_2", 110, .02, glow=.4)],
        [_s("ball_2", 70, .01), _BACK], "wrist_l", False),
    "summon": Clip([
        _s("rise", 110, aura=.35), _s("rise", 90, .004, aura=.5), _s("rise", 90, -.004, aura=.65),
        _s("idle2", 80, hold=_CALL, aura=.8, flash=.3),
        _s("idle2", 110, hold=_CALL, aura=1.05, breath=.5),
        _s("idle2", 110, hold=_CALL, aura=1.2, breath=1),
        _s("idle2", 110, hold=_CALL, aura=1.05, breath=.6),
        _s("idle2", 90, hold=_CALL, aura=.7), _s("idle3", 80, aura=.3), _s("idle", 60)]),
    "heal": Clip([
        _s("idle", 80, hold=_arms((10, .5), (4, .5), 80)),
        _s("idle", 90, aura=.3, hold=_arms((30, .6), (22, .6), 88)),
        _s("idle", 100, aura=.5, breath=.5, hold=_OPEN), _s("idle", 120, aura=.7, breath=1, hold=_OPEN),
        _s("idle", 120, aura=.6, breath=.7, hold=_OPEN), _s("idle", 100, aura=.35, hold=_OPEN),
        _s("idle", 80)]),
    "power_up": Clip([
        _s("crouch", 80, aura=.3), _s("crouch", 70, .005, aura=.55), _s("crouch", 70, -.005, aura=.8),
        _s("idle2", 60, sy=1.03, aura=1.3, flash=.7, hold=_ROAR),
        *[_s("idle2", 80, .003 * (-1) ** i, aura=1.1 - .12 * i, hold=_ROAR)
          for i in range(4)], _s("idle", 80, aura=.4)]),
    "defend": Clip([_s("guard", 160), _s("guard", 120, breath=.5), _s("guard", 160, breath=1),
                    _s("guard", 120, breath=.5)], True),
    "drink": Clip([
        _s("taunt", 80, hold=_arms((-104, .8), (-30, .6), 192)),
        _s("taunt", 70, hold=_arms((-104, .8), (14, .5), 192)),
        *[_s("taunt", 130, breath=.4 + .4 * (i % 2), rot=-3, hold=_SIP) for i in range(4)],
        _s("taunt", 90, hold=_arms((-104, .8), (4, .55), 192)), _s("idle", 70)]),
    "throw_item": _strike(
        [_s("strong_1", 90, -.02, hold=_arms((-110, .6), (128, .85), 200))],
        [_s("jab", 45, .04, hold=_arms((-110, .6), (26, .97), 200)),
         _s("jab", 110, .04, hold=_arms((-110, .6), (-6, .97), 200))],
        [_s("strong_1", 70, .01), _BACK], "wrist_l", False),
    "thrust": _strike(
        [_s("strong_1", 60, -.02), _s("fierce_1", 60, -.03)],
        [_s("lunge", 45, .08, sx=1.04), _s("lunge", 110, .07)],
        [_s("strong_2", 60, .03), _BACK], "wrist_r"),
    "weak": Clip([_s("rise", 190), _s("rise", 150, breath=.7),
                  _s("rise", 190, breath=1.4), _s("rise", 150, breath=.7)], True),
    "poisoned": Clip([_s("hit_low", 200), _s("hit_low", 160, breath=.6, rot=2),
                      _s("hit_low", 200, breath=1.1, rot=3),
                      _s("hit_low", 160, breath=.5, rot=1)], True),
    "asleep": Clip([_s("hit_low", 320, rot=5), _s("hit_low", 260, breath=.8, rot=6),
                    _s("hit_low", 320, breath=1.6, rot=7), _s("hit_low", 260, breath=.8, rot=6)],
                   True),
    "revive": Clip([_s("lying", 160, aura=.3), _s("lying", 120, aura=.7),
                    _s("lying", 100, aura=1, flash=.4),
                    _s("rise", 120, aura=.9), _s("rise", 100, aura=.7), _s("crouch", 80, aura=.45),
                    _s("idle3", 80, aura=.2), _s("idle", 70)]),
    "flee": Clip([_s(f"run{i}", 66) for i in range(1, 7)], True),
    "victory_pose": Clip([_s("win", 200), _s("win", 160, breath=.6), _s("win", 200, breath=1.1),
                          _s("win", 160, breath=.6)], True),
}


def _raised(near: float, reach: float, blade: float, two: float | None = .2) -> Hold:
    return Hold(Reach(near, reach), blade, two)


# A staff gathers the magic at its end, over the head, and sends it off to the front.
_WITH_STAFF = _strike(
    [_s("idle3", 70, hold=_raised(-60, .5, 60)),
     *[_s("idle2", 80, .004 * (-1) ** i, hold=_raised(34, .62, 86), aura=.3 + .1 * i, glow=.4 + .25 * i,
          strike="blade_r") for i in range(4)]],
    [_s("strong_2", 55, .04, hold=_raised(2, .8, 16), glow=1.3, strike="blade_r", sx=1.02),
     _s("strong_2", 120, .035, hold=_raised(-4, .82, 8), glow=1, strike="blade_r"),
     _s("strong_2", 110, .03, hold=_raised(-4, .82, 8), glow=.45, strike="blade_r")],
    [_s("strong_2", 70, .01, hold=_raised(-20, .7, 20)), _s("idle3", 70, hold=_raised(-104, .5, 14))],
    "blade_r", False)


def _armed(clips: Mapping[str, Clip], weapon: str | None) -> dict[str, Clip]:
    """With a weapon the lunge is the one of that weapon, and the best blow comes from above."""
    out = {"thrust": clips.get("thrust", clips["special_rush"]),
           "critical": clips.get("leaping_cut", clips["special_rush"])}
    if weapon == "arco" or (weapon in GEAR and GEAR[weapon].muzzle is not None):
        out["attack"] = clips["light_punch"]  # a shot; the blow with the butt is for a fight
    return {**out, "cast": _WITH_STAFF} if weapon in ("cajado", "cajado_caveira", "bastao") else out


BOOK = Book(
    own=OWN_CLIPS, made=_armed,
    same={"idle": "fight_idle", "walk": "fight_forward", "attack": "medium_punch",
          "combo_3": "heavy_punch",
          "hurt": "hit_high", "death": "ko",
          "block": "block_high", "limit": "super_combo"},
    always=("idle", "attack", "combo_3", "critical", "step_in", "step_back", "cast", "defend", "block",
            "hurt", "hit_heavy", "poisoned", "asleep", "dizzy", "electrocuted", "death", "lying",
            "taunt"),
    hero=("walk", "run", "thrust", "summon", "heal", "power_up", "drink", "throw_item", "weak",
          "revive", "get_up", "flee", "special_uppercut", "limit", "transform", "victory",
          "victory_pose", "defeat"),
    enemy=("weak",),
    boss=("summon", "power_up", "limit", "transform", "weak", "victory"),
    labels={
        "step_in": ("Correr até o alvo", _KIND), "step_back": ("Voltar ao lugar", _KIND),
        "heal": ("Magia de cura", _KIND), "power_up": ("Aumentar força", _KIND),
        "defend": ("Em defesa", _KIND), "weak": ("Quase sem vida", _KIND),
        "poisoned": ("Envenenado", _KIND), "asleep": ("Dormindo em pé", _KIND),
        "revive": ("Reviver", _KIND), "flee": ("Fugir", _KIND), "critical": ("Golpe crítico", _KIND),
        "limit": ("Golpe supremo", _KIND)},
    travel={"step_in": 2.6, "step_back": -2.2, "critical": 1.2, "limit": .7, "flee": 0},
    leap={})
