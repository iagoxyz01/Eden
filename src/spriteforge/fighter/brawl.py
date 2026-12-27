"""The moves of a street brawl (beat 'em up), made of the same painted poses as those of a fight.

A brawler walks in depth, meets several enemies at once and uses what lies in the street. So it has
moves that a duel does not need: it hits behind its back, holds an enemy, kicks one who lies on the
floor, lifts a barrel over its head and picks up a pipe. The names are those of the genre
``briga_de_rua``, whatever draws it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from spriteforge.fighter.clips import Clip, Hold, Reach, Step
from spriteforge.fighter.clips import make_step as _s
from spriteforge.fighter.clips import make_strike as _strike
from spriteforge.fighter.roles import Book

_FIST, _LEAD, _FOOT = "wrist_r", "wrist_l", "ankle_r"
_WALK = [f"walk{i}" for i in range(1, 9)]
_BACK = _s("idle3", 60)


def _arms(near: tuple[float, float], far: tuple[float, float]) -> Hold:
    return Hold(Reach(*near), far=Reach(*far))


_LOAD = _arms((112, .94), (72, .92))  # both hands under a barrel over the head
_LIMP = _arms((-62, .9), (-40, .9))  # held by the collar

OWN_CLIPS: dict[str, Clip] = {
    "jump": Clip([_s("crouch", 50), _s("jump_up", 80, sy=1.04), _s("jump_up", 80), _s("jump_top", 90),
                  _s("jump_top", 80, rot=4), _s("jump_down", 90), _s("jump_down", 80, sy=1.03)]),
    "fall": Clip([_s("jump_down", 90), _s("jump_down", 90, sy=1.02)], True),
    "run_attack": _strike(
        [_s("dash", 45, .02), _s("chamber", 45, .05, .08)],
        [_s("air_kick", 45, .08, .20, sx=1.03), _s("air_kick", 60, .10, .22),
         _s("air_kick", 60, .11, .18), _s("air_kick", 50, .12, .10)],
        [_s("jump_down", 45, .08, .03), _s("crouch", 60, .04), _BACK], _FOOT, False),
    "back_attack": _strike(
        [_s("strong_1", 40), _s("spin_2", 40)],
        [_s("spin_3", 45, -.05, sx=1.03), _s("spin_3", 95, -.04)],
        [_s("spin_4", 50), _BACK], _FOOT),
    "stomp": _strike(
        [_s("idle3", 40), _s("chamber", 80, .01, .01, sy=1.02)],
        [_s("short", 40, .05, sy=.96), _s("short", 95, .05, sy=.98)],
        [_s("chamber", 50, .02), _BACK], _FOOT),
    "ground_punch": _strike(
        [_s("crouch", 60), _s("rise", 70, hold=_arms((110, .8), (-20, .8)))],
        [_s("grap_slam", 40, .03), _s("grap_slam", 60, .03, sy=.98),
         _s("rise", 60, .02, hold=_arms((110, .8), (-20, .8))),
         _s("grap_slam", 40, .04, trail=_FIST), _s("grap_slam", 90, .04, sy=.97)],
        [_s("crouch", 70), _BACK], _FIST),
    "grab_hold": Clip([_s("throw", 150, .03), _s("throw", 120, .03, breath=.5),
                       _s("throw", 150, .03, breath=1), _s("throw", 120, .03, breath=.5)], True),
    "grab_hit": _strike(
        [_s("throw", 40, .03), _s("chamber", 40, .01)],
        [_s("thai_knee", 45, .06, .02), _s("thai_knee", 85, .05)],
        [_s("chamber", 45, .02), _s("throw", 60, .03)], "knee_r", False),
    "throw_back": _strike(
        [_s("grap_shoot", 80, .05), _s("grap_lift", 90, .02), _s("grap_lift", 60, -.01, .02),
         _s("spin_2", 45)],
        [_s("spin_3", 45, -.05), _s("spin_3", 110, -.06)], [_s("spin_4", 60), _BACK], _LEAD, False),
    "grabbed": Clip([_s("hit_high", 110, .01, .02, rot=-4, hold=_LIMP),
                     _s("hit_high", 110, -.01, .03, rot=-8, hold=_LIMP)], True),
    "pick_up": Clip([_s("crouch", 60), _s("grap_slam", 110, .02), _s("crouch", 70), _s("idle3", 60)]),
    "lift": Clip([_s("crouch", 60), _s("grap_slam", 120, .02),
                  _s("crouch", 60, hold=_arms((20, .7), (14, .7))),
                  _s("idle3", 60, sy=.98, hold=_LOAD), _s("idle", 90, hold=_LOAD)]),
    "carry_idle": Clip([_s("idle", 140, hold=_LOAD), _s("idle", 110, breath=.5, hold=_LOAD),
                        _s("idle", 140, breath=1, hold=_LOAD), _s("idle", 110, breath=.5, hold=_LOAD)],
                       True),
    "carry_walk": Clip([_s(p, 58, hold=_LOAD) for p in _WALK], True),
    "throw_item": _strike(
        [_s("strong_1", 70, -.03, hold=_arms((112, .92), (104, .9)))],
        [_s("fierce_2", 40, .05, hold=_arms((20, .97), (12, .92)), sx=1.03),
         _s("fierce_2", 90, .05, hold=_arms((-8, .97), (-14, .92)))],
        [_s("strong_2", 60, .02), _BACK], _FIST, False),
    "toss": _strike(  # a bottle or a stone, with one hand
        [_s("strong_1", 80, -.03, hold=_arms((150, .8), (40, .8))),
         _s("strong_1", 70, -.04, hold=_arms((138, .95), (56, .85)))],
        [_s("fierce_2", 45, .04, hold=_arms((62, .97), (-30, .7)), sx=1.02),
         _s("fierce_2", 95, .05, hold=_arms((-14, .95), (-50, .7)))],
        [_s("strong_2", 60, .02), _BACK], _FIST, False),
    "slide": _strike(
        [_s("dash", 45, .02), _s("crouch", 35, .04)],
        [_s("sweep", 45, .06, sx=1.05), _s("sweep", 70, .08), _s("sweep", 80, .09),
         _s("sweep", 60, .08)],
        [_s("crouch", 60, .04), _BACK], _FOOT),
    "area_attack": _strike(  # out of the middle of a crowd: a whole turn that hits on both sides
        [_s("crouch", 70, sy=.95, flash=.35), _s("spin_1", 40)],
        [_s("spin_2", 40, .02, .05), _s("spin_3", 55, 0, .09, sx=1.03, trail=_FOOT),
         _s("spin_4", 40, -.02, .11), _s("spin_1", 40, 0, .11),
         _s("spin_2", 40, .02, .09), _s("spin_3", 75, 0, .05, trail=_FOOT)],
        [_s("spin_4", 45, 0, .02), _s("crouch", 70), _BACK], _FOOT),
    "get_up_attack": _strike(  # from the floor, to keep everybody away
        [_s("lying", 60), _s("rise", 60), _s("spin_1", 40)],
        [_s("spin_2", 40, .02), _s("spin_3", 95, .03, sx=1.03)],
        [_s("spin_4", 50, .02), _s("crouch", 60), _BACK], _FOOT),
    "break_free": _strike(  # out of the arms of an enemy, with an elbow
        [_s("hit_high", 70, 0, .02, rot=-5, hold=_LIMP), _s("crouch", 60, .02, sy=.96)],
        [_s("strong_1", 40, -.05, sx=1.03, hold=_arms((-172, .55), (-20, .6))),
         _s("strong_1", 95, -.06, hold=_arms((-178, .6), (-14, .6)))],
        [_s("strong_2", 50, -.02), _BACK], "elbow_r", False),
    "jump_slam": _strike(  # up with the enemy in the arms and down with all the weight
        [_s("grap_shoot", 70, .05), _s("grap_lift", 90, .04), _s("grap_lift", 60, .04, sy=.96),
         _s("grap_lift", 50, .05, .16, sy=1.03), _s("grap_lift", 60, .06, .30),
         _s("grap_lift", 70, .06, .34, rot=6), _s("grap_lift", 45, .07, .18, rot=12)],
        [_s("grap_slam", 45, .08, sx=1.05, sy=.95), _s("grap_slam", 150, .08)],
        [_s("rise", 70, .06), _BACK], _FIST, False),
    "charge": _strike(  # seen from afar, so that the player can step aside
        [_s("strong_1", 110, -.03, sy=.98), _s("crouch", 90, -.04, flash=.35),
         _s("strong_1", 90, -.05, flash=.2)],
        [_s("dash", 55, .04, sx=1.05), _s("dash", 60, .08), _s("dash", 60, .10, sx=1.03),
         _s("dash", 60, .11), _s("throw", 90, .12)],
        [_s("throw", 70, .08), _s("crouch", 90, .04), _BACK], "shoulder_l", False),
    "hit_back": Clip([_s("hit_low", 50, .04, .01, rot=10), _s("hit_low", 90, .07, rot=14),
                      _s("hit_low", 60, .05, rot=6), _s("idle3", 60)]),
    "wall_hit": Clip([_s("hit_high", 60, -.02, .02, rot=-10, sx=.92, flash=.45),
                      _s("hit_high", 120, -.02, rot=-7, sx=.95), _s("hit_low", 90, .01),
                      _s("crouch", 110, .02, sy=.97), _s("rise", 90), _BACK]),
    "call": Clip([_s("idle3", 60), _s("taunt", 80, hold=_arms((60, .9), (-60, .7))),
                  *[_s("taunt", 90, rot=-2 * (i % 2), hold=_arms((88 + 34 * (i % 2), .96), (-60, .7)))
                    for i in range(5)], _s("idle", 60)]),
    "eat": Clip([_s("crouch", 60), _s("grap_slam", 90, .02), _s("idle3", 60),
                 *[_s("taunt", 90, breath=.4 * (i % 2), hold=_arms((-70, .85), (50 + 8 * (i % 2), .45)))
                   for i in range(4)], _s("idle", 60)]),
}
# What a body presses on with and how it ends, told by a move that only bodies of that kind have.
_CHAINS = (
    ("claw_rake", ("light_punch", "medium_punch", "claw_rake"), ("claw_rise", "uppercut")),
    ("giant_stomp", ("light_punch", "body_blow", "headbutt"), ("lariat", "heavy_punch")),
    ("flip_kick", ("light_punch", "medium_kick", "high_knee", "roundhouse"), ("flip_kick",)),
    ("light_punch", ("light_punch", "medium_punch", "medium_kick"), ("uppercut",)),
)
_KIND = "Briga de rua"


def _chained(clips: Mapping[str, Clip], weapon: str | None) -> dict[str, Clip]:
    """The hits that follow each other when the player keeps on pressing, with the finish at the end."""
    hits, ends = next((h, e) for sign, h, e in _CHAINS if sign in clips)
    finish = next(n for n in (*ends, "uppercut") if n in clips)
    steps: list[Step] = []
    for name in (*(n for n in hits if n in clips), finish):
        clip = clips[name]
        before = [s for s in clip.steps if s.phase == "startup"]
        steps += before if not steps else before[-1:]
        steps += [replace(s, strike=s.strike or clip.strike) for s in clip.steps if s.phase == "active"]
    steps += [s for s in clips[finish].steps if s.phase == "recovery"]
    return {"combo": Clip(steps, strike=clips[finish].strike or _FIST)}


BOOK = Book(
    own=OWN_CLIPS,
    same={"idle": "fight_idle", "walk": "fight_forward", "crouch": "fight_crouch", "land": "fight_land",
          "block": "block_high", "roll": "tech_roll", "hurt": "hit_high", "death": "ko",
          "attack": "medium_punch"},
    made=_chained,
    always=("idle", "walk", "run", "jump", "fall", "land", "attack", "light_punch", "medium_punch",
            "heavy_punch", "medium_kick", "run_attack", "air_kick", "grab", "throw", "block", "hurt",
            "hit_low", "hit_back", "wall_hit", "grabbed",
            "thrown", "knockdown", "lying", "get_up", "dizzy", "electrocuted",
            "death", "taunt"),
    hero=("crouch", "combo", "hook_punch", "uppercut", "heavy_kick", "knee_strike", "back_attack",
          "stomp", "ground_punch", "air_punch", "grab_hold", "grab_hit", "throw_back", "jump_slam",
          "slide", "area_attack", "get_up_attack", "break_free", "charge", "roll",
          "pick_up", "lift", "carry_idle", "carry_walk", "throw_item", "eat", "special_uppercut",
          "special_spin_kick", "special_rush", "super_combo", "transform", "hit_high", "intro",
          "victory", "defeat"),
    enemy=("grab_hold", "toss"),
    boss=("combo", "heavy_kick", "stomp", "charge", "call", "toss", "area_attack", "get_up_attack",
          "break_free", "special_rush", "special_spin_kick", "intro", "transform",
          "victory", "defeat"),
    bare=frozenset({"lift", "toss", "carry_idle", "carry_walk", "throw_item", "ground_punch",
                    "throw_back", "jump_slam", "break_free"}),
    with_item=("idle", "walk", "run", "light_punch", "medium_punch", "heavy_punch", "air_punch", "hurt"),
    pickups=("cano", "garrafa"),
    labels={
        "combo": ("Sequência completa", _KIND), "run_attack": ("Voadora em corrida", _KIND),
        "back_attack": ("Chute para trás", _KIND), "stomp": ("Pisar no caído", _KIND),
        "ground_punch": ("Socar o caído", _KIND), "grab_hold": ("Segurar", _KIND),
        "grab_hit": ("Joelhada no agarrado", _KIND), "throw_back": ("Arremessar para trás", _KIND),
        "slide": ("Rasteira em corrida", _KIND), "area_attack": ("Giro contra todos", _KIND),
        "get_up_attack": ("Levantar golpeando", _KIND), "break_free": ("Soltar-se", _KIND),
        "jump_slam": ("Pilão no ar", _KIND), "charge": ("Investida", _KIND),
        "hit_back": ("Golpe nas costas", _KIND), "wall_hit": ("Bater na parede", _KIND),
        "call": ("Chamar a gangue", _KIND), "toss": ("Atirar garrafa", _KIND),
        "grabbed": ("Agarrado", _KIND), "lift": ("Levantar objeto", _KIND),
        "carry_idle": ("Parado com objeto", _KIND), "eat": ("Comer", _KIND)},
    travel={"run_attack": 2.6, "slide": 2.6, "charge": 2.8, "combo": .5, "throw_back": -.1},
    leap={"run_attack": .1})
