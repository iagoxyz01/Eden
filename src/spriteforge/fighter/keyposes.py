"""Hand-set key poses of a fighting game character, as angles of the project's rig.

Only these drawings are made by the image model. ``clips.py`` turns them into animations by
timing, holding, moving and turning them, which is how hand-drawn fighting games work too.
"""

from __future__ import annotations

import math

import numpy as np

from spriteforge.animation.poses import CORE, sample_pose
from spriteforge.animation.rig import pose_character
from spriteforge.domain.character_spec import BodyProportions, CharacterSpec
from spriteforge.render.raster import Vec

Pose = dict[str, float]
YAW = 62.0  # between profile and front, so the chest and both arms stay readable


def _p(**pose: float) -> Pose:
    return pose


GUARD = _p(arm_r=48, elbow_r=100, arm_l=66, elbow_l=70, arm_r_out=10, arm_l_out=6, leg_r=-34,
           leg_l=40, knee_r=22, knee_l=34, lean=8, twist=-16, leg_out=4, sway=0)


def _g(**pose: float) -> Pose:
    return {**GUARD, **pose}


CROUCH = _g(leg_r=52, leg_l=88, knee_r=128, knee_l=112, lean=18, twist=-14)


def _c(**pose: float) -> Pose:
    return {**CROUCH, **pose}


_SPIN = _p(leg_r=92, knee_r=2, leg_l=8, knee_l=60, lean=-8, twist=0, arm_r=30, elbow_r=60,
           arm_l=30, elbow_l=60)
# ``aim_r`` and ``aim_l`` replace an arm by a straight one at this angle above the horizon.
KEY_POSES: dict[str, Pose] = {
    "idle": _g(),
    "idle2": _g(bob=-.008, knee_r=26, knee_l=39, leg_l=42, lean=9, arm_r=45, arm_l=63),
    "idle3": _g(knee_r=31, knee_l=45, leg_l=44, leg_r=-36, lean=11, arm_r=41, arm_l=59),
    "walk1": _g(leg_l=36, knee_l=12, leg_r=-30, knee_r=10),
    "walk2": _g(leg_l=16, knee_l=10, leg_r=-4, knee_r=48, lean=9),
    "walk3": _g(leg_l=-4, knee_l=8, leg_r=22, knee_r=52, lean=9),
    "walk4": _g(leg_l=-24, knee_l=22, leg_r=34, knee_r=14, lean=9),
    "walk5": _g(leg_l=-2, knee_l=56, leg_r=12, knee_r=8, lean=9),
    "walk6": _g(leg_l=30, knee_l=56, leg_r=-14, knee_r=6, lean=8),
    "dash": _g(lean=30, leg_l=62, knee_l=62, leg_r=-46, knee_r=12, arm_r=-20, elbow_r=70, arm_l=50,
               elbow_l=80),
    "backdash": _g(lean=-14, leg_l=52, knee_l=16, leg_r=-12, knee_r=44, arm_l=80, elbow_l=40),
    "crouch": _c(),
    "jump_up": _g(leg_r=-6, leg_l=16, knee_r=22, knee_l=40, arm_r=30, elbow_r=90, lean=2),
    "jump_top": _g(leg_r=66, leg_l=92, knee_r=112, knee_l=118, lean=14),
    "jump_down": _g(leg_r=0, leg_l=44, knee_r=40, knee_l=54, arm_l=110, elbow_l=40, arm_r=70,
                    elbow_r=70, lean=6),
    "tuck": _p(leg_r=118, leg_l=124, knee_r=138, knee_l=138, arm_r=70, elbow_r=70, arm_l=74,
               elbow_l=70, lean=36, head=26),
    "jab": _g(aim_l=2, twist=-44, lean=12, leg_l=34, knee_l=30),
    "strong_1": _g(twist=-46, arm_r=4, elbow_r=118, lean=2, arm_l=74, elbow_l=60),
    "strong_2": _g(aim_r=0, twist=40, lean=16, leg_l=42, knee_l=36, leg_r=-36, knee_r=6, arm_l=30,
                   elbow_l=118),
    "fierce_1": _g(twist=-62, arm_r=-46, elbow_r=92, lean=-6, arm_l=80, elbow_l=30, leg_r=-20,
                   knee_r=42, leg_l=30, knee_l=16),
    "fierce_2": _g(aim_r=2, twist=60, lean=28, leg_l=58, knee_l=58, leg_r=-50, knee_r=4, arm_l=-40,
                   elbow_l=90),
    "fierce_3": _g(aim_r=-14, twist=68, lean=30, leg_l=56, knee_l=58, leg_r=-48, knee_r=8,
                   arm_l=-40, elbow_l=90),
    "upper_1": _g(leg_r=36, leg_l=76, knee_r=104, knee_l=98, twist=-40, arm_r=-10, elbow_r=70,
                  lean=22),
    "upper_2": _g(arm_r=170, elbow_r=14, twist=40, lean=-8, leg_r=-14, leg_l=18, knee_r=8,
                  knee_l=14, head=-16, arm_l=20, elbow_l=110),
    "dragon": _g(arm_r=176, elbow_r=6, twist=46, lean=-10, leg_r=-14, leg_l=80, knee_r=22,
                 knee_l=104, head=-18, arm_l=10, elbow_l=100),
    "short": _g(leg_r=48, knee_r=4, lean=-8, leg_l=4, knee_l=8, twist=6),
    "chamber": _g(leg_r=92, knee_r=112, lean=-8, leg_l=-2, knee_l=12, twist=10),
    "side_kick": _g(leg_r=96, knee_r=2, lean=-32, leg_l=-6, knee_l=8, twist=24, arm_l=40,
                    elbow_l=90, arm_r=20, elbow_r=60),
    "high_kick": _g(leg_r=134, knee_r=2, lean=-34, leg_l=-10, knee_l=6, twist=26, arm_r=-20,
                    elbow_r=40, arm_l=50, elbow_l=80),
    "knee": _g(leg_r=106, knee_r=126, lean=-6, leg_l=-14, knee_l=4, arm_r=60, elbow_r=90),
    "axe_1": _g(leg_r=164, knee_r=2, lean=-20, leg_l=-8, knee_l=4, arm_r=-10, elbow_r=40),
    "low_jab": _c(aim_l=4, twist=-40),
    "low_kick": _c(leg_r=84, knee_r=6, lean=4, arm_r=30),
    "sweep": _c(leg_r=80, knee_r=0, leg_l=86, knee_l=132, lean=30, arm_l=30, elbow_l=20, arm_r=-20,
                elbow_r=30),
    "air_punch": _g(aim_r=-32, leg_r=40, leg_l=76, knee_r=90, knee_l=100, twist=40, lean=22),
    "air_kick": _g(leg_r=72, knee_r=4, leg_l=64, knee_l=120, lean=-8, twist=14),
    "ball_1": _g(arm_r=-6, elbow_r=62, arm_l=30, elbow_l=66, twist=-56, lean=10, leg_r=-10,
                 knee_r=50, leg_l=46, knee_l=46),
    "ball_2": _g(aim_r=0, aim_l=3, twist=0, lean=22, leg_l=62, knee_l=62, leg_r=-46, knee_r=6),
    "spin_1": _g(**{**_SPIN, "twist": 20}), "spin_2": _g(**_SPIN, turn=90),
    "spin_3": _g(**_SPIN, turn=180), "spin_4": _g(**_SPIN, turn=270),
    "guard": _g(arm_r=78, elbow_r=112, arm_l=86, elbow_l=104, arm_r_out=-4, arm_l_out=-4, lean=-6,
                twist=0),
    "guard_low": _c(arm_r=78, elbow_r=112, arm_l=86, elbow_l=104, arm_r_out=-4, arm_l_out=-4,
                    twist=0),
    "hit_high": _g(lean=-24, head=-26, arm_r=10, elbow_r=40, arm_l=40, elbow_l=40, twist=20,
                   leg_l=26, knee_l=8),
    "hit_low": _g(lean=42, head=16, arm_r=50, elbow_r=100, arm_l=60, elbow_l=100, twist=0, leg_l=36,
                  knee_l=34, leg_r=-10, knee_r=30),
    "fall_1": _p(fall=52, arm_r=60, arm_l=80, elbow_r=20, elbow_l=20, leg_r=50, leg_l=76, knee_r=20,
                 knee_l=30, arm_r_out=20, arm_l_out=20, head=-10),
    "lying": _p(fall=88, arm_r=10, arm_l=10, arm_r_out=50, arm_l_out=50, leg_out=10, leg_r=4,
                leg_l=22, knee_l=44),
    "rise": _c(lean=40, arm_r=40, elbow_r=10, arm_l=50, elbow_l=60, leg_l=92, knee_l=100, leg_r=10,
               knee_r=110),
    "throw": _g(aim_r=8, aim_l=14, twist=-10, lean=10, leg_l=46, knee_l=40),
    "win": _p(arm_r=172, elbow_r=4, arm_r_out=10, arm_l=-10, elbow_l=80, arm_l_out=20, leg_r=-10,
              leg_l=10, leg_out=8, head=-8),
    "taunt": _p(arm_l=86, elbow_l=30, arm_r=-10, elbow_r=90, arm_r_out=24, leg_r=-12, leg_l=14,
                lean=-4, twist=-20),
}

# What the model should know about a pose besides its skeleton.
WORDS = {
    "jab": "punching", "strong_2": "punching", "fierce_2": "punching, angry, open mouth",
    "upper_2": "uppercut, fist raised", "dragon": "uppercut, jumping, shouting",
    "side_kick": "side kick, kicking", "high_kick": "high kick, kicking",
    "sweep": "crouching, leg sweep", "low_jab": "crouching, punching",
    "air_kick": "flying kick, jumping", "tuck": "somersault, curled up",
    "ball_1": "hands at hip, gathering", "ball_2": "palms forward, shouting",
    "spin_1": "spinning kick", "guard": "blocking, crossed forearms",
    "hit_high": "in pain, head back", "hit_low": "in pain, hunched over",
    "fall_1": "falling backwards, in pain", "lying": "lying on back, closed eyes",
    "rise": "kneeling, one knee", "win": "raised fist, smile", "taunt": "beckoning, smirk",
    "dash": "running, leaning forward", "crouch": "crouching", "knee": "knee strike",
}
# Poses drawn on one canvas. Neighbours in a clip share a canvas, so their details agree.
SHEETS = [
    ["fierce_1", "fierce_2", "fierce_3"], ["fall_1", "hit_high", "hit_low"],
    ["high_kick", "axe_1", "knee"], ["idle", "idle2", "idle3"], ["walk1", "walk2", "walk3"],
    ["walk4", "walk5", "walk6"], ["dash", "backdash", "jump_up"],
    ["crouch", "jump_top", "jump_down"], ["jab", "strong_1", "strong_2"],
    ["upper_1", "upper_2", "dragon"], ["short", "chamber", "side_kick"],
    ["low_jab", "low_kick", "sweep"], ["air_punch", "air_kick", "tuck"],
    ["ball_1", "ball_2", "throw"], ["spin_1", "spin_2", "spin_3", "spin_4"],
    ["guard", "guard_low", "rise"], ["lying", "win", "taunt"],
]


def adult(bulk: float = 1.0) -> BodyProportions:
    """About seven and a half heads tall, as in fighting games."""
    return BodyProportions(head=0.135, legs=0.50, arm_length=0.40, shoulder_width=0.23,
                           limb_radius=0.04, bulk=bulk)


def joints_of(spec: CharacterSpec, name: str) -> dict[str, Vec]:
    """Joints of a key pose in body heights, with the ground point at the origin."""
    pose = KEY_POSES[name]
    body = spec.body.model_copy(update={"height": 1.0})
    spec = spec.model_copy(update={"body": body})
    full = {**sample_pose(CORE["idle"], 0), "sway": 0.0,
            **{k: v for k, v in pose.items() if not k.startswith("aim_")}}
    figure = pose_character(spec, full, YAW)
    joints, head = dict(figure.joints), figure.anchors["head"]
    for side in "rl":
        if f"aim_{side}" in pose:
            angle = math.radians(pose[f"aim_{side}"])
            way = np.array([math.cos(angle), math.sin(angle), 0.12]) * body.arm_length / 2
            joints[f"elbow_{side}"] = joints[f"shoulder_{side}"] + way
            joints[f"wrist_{side}"] = joints[f"shoulder_{side}"] + way * 2
    front = joints["nose"] - head
    front /= np.linalg.norm(front)
    up = head - joints["neck"]
    up -= front * (up @ front)
    up /= np.linalg.norm(up)
    aside, r = np.cross(up, front), 0.066
    joints["nose"] = head + front * r - up * 0.1 * r
    for side, sign in (("r", -1), ("l", 1)):
        joints[f"eye_{side}"] = head + (front * 0.88 + aside * sign * 0.4 + up * 0.3) * r
        joints[f"ear_{side}"] = head + (aside * sign * 0.95 + up * 0.05) * r
    gap = float(joints["ear_l"][2] - joints["ear_r"][2])
    if abs(gap) > 0.03:  # the far ear is hidden, which tells the model where the face points
        del joints["ear_l" if gap < 0 else "ear_r"]
    return joints
