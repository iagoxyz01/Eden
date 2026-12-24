"""Hand-set key poses of a fighting game character, as angles of the project's rig.

Only these drawings are made by the image model. ``clips.py`` turns them into animations by
timing, holding, moving and turning them, which is how hand-drawn fighting games work too.
"""

from __future__ import annotations

import math

import numpy as np

from spriteforge.animation.poses import CORE, sample_pose
from spriteforge.animation.rig import pose_character
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.render.raster import Vec

Pose = dict[str, float]
ANKLE = 0.045  # height of the ankle of a planted foot
YAW = 62.0  # between profile and front, so the chest and both arms stay readable


def _p(**pose: float) -> Pose:
    return pose


GUARD = _p(arm_r=48, elbow_r=100, arm_l=66, elbow_l=70, arm_r_out=10, arm_l_out=6, leg_r=-34,
           leg_l=40, knee_r=22, knee_l=34, lean=8, twist=-16, leg_out=4, sway=0)


def _g(**pose: float) -> Pose:
    return {**GUARD, **pose}


CROUCH = _g(leg_r=52, leg_l=88, knee_r=128, knee_l=112, lean=18, twist=-14)
LOW = _p(foot_l_x=.36, foot_l_y=0, foot_r_x=-.12, foot_r_y=.03, hip=.27)  # the hips close to the heels


def _c(**pose: float) -> Pose:
    return {**CROUCH, **pose}


_SPIN = _p(leg_r=92, knee_r=2, leg_l=8, knee_l=60, lean=-8, twist=0, arm_r=30, elbow_r=60,
           arm_l=30, elbow_l=60)
def _walk(count: int = 8) -> dict[str, Pose]:
    """A fighter's walk: the lead foot steps, the rear foot follows, and the guard never opens.

    A planted foot moves back at one constant speed, which is what keeps it from sliding on the floor.
    """
    out = {}
    for i in range(count):
        t, pose = i / count, _g()
        for side, middle, start in (("l", 0.46, 0.0), ("r", -0.56, 0.5)):
            phase = (t - start) % 1
            swing = 0.42  # share of the cycle in the air
            if phase < swing:
                u = phase / swing
                x = _REACH * (u * u * (3 - 2 * u) - 0.5)
                pose[f"foot_{side}_y"] = 0.17 * math.sin(math.pi * u)
            else:
                x = _REACH * (0.5 - (phase - swing) / (1 - swing))
                pose[f"foot_{side}_y"] = 0.0
            pose[f"foot_{side}_x"] = middle + x
        pose["hip"] = 0.88 + 0.022 * math.cos(4 * math.pi * (t - 0.22))
        out[f"walk{i + 1}"] = pose
    return out


_REACH = 0.46  # how far a planted foot travels under the body, in leg lengths
# ``foot_*`` places an ankle in leg lengths, from the spot under the hips, and ``hip`` sets the
# height of the hips. ``aim_r`` and ``aim_l`` replace an arm by a straight one at this
# angle above the horizon.
KEY_POSES: dict[str, Pose] = {
    "idle": _g(),
    "idle2": _g(foot_l_x=.42, foot_l_y=0, foot_r_x=-.66, foot_r_y=0, hip=.81),
    "idle3": _g(foot_l_x=.42, foot_l_y=0, foot_r_x=-.66, foot_r_y=0, hip=.76),
    **_walk(),
    "dash": _g(lean=30, leg_l=62, knee_l=62, leg_r=-46, knee_r=12, arm_r=-20, elbow_r=70, arm_l=50,
               elbow_l=80),
    "backdash": _g(lean=-14, leg_l=52, knee_l=16, leg_r=-12, knee_r=44, arm_l=70, elbow_l=50,
                   arm_r=8, elbow_r=92),
    "crouch": _c(**LOW, lean=30, head=-14),
    "jump_up": _g(leg_r=-6, leg_l=16, knee_r=22, knee_l=40, arm_r=30, elbow_r=90, lean=2),
    "jump_top": _g(leg_r=66, leg_l=92, knee_r=112, knee_l=118, lean=14),
    "jump_down": _g(leg_r=0, leg_l=44, knee_r=40, knee_l=54, arm_l=72, elbow_l=34, arm_r=40,
                    elbow_r=70, lean=6),
    "tuck": _p(leg_r=118, leg_l=124, knee_r=138, knee_l=138, arm_r=70, elbow_r=70, arm_l=74,
               elbow_l=70, lean=36, head=26),
    "jab": _g(aim_l=2, twist=-44, lean=12, leg_l=34, knee_l=30),
    "strong_1": _g(twist=-46, arm_r=4, elbow_r=118, lean=2, arm_l=62, elbow_l=40),
    "strong_2": _g(aim_r=0, twist=40, lean=16, leg_l=42, knee_l=36, leg_r=-36, knee_r=6, arm_l=30,
                   elbow_l=118),
    "fierce_1": _g(twist=-62, arm_r=-46, elbow_r=92, lean=-6, arm_l=28, elbow_l=72, leg_r=-20,
                   knee_r=42, leg_l=30, knee_l=16),
    "fierce_2": _g(aim_r=2, twist=60, lean=28, leg_l=58, knee_l=58, leg_r=-50, knee_r=4, arm_l=-40,
                   elbow_l=90),
    "fierce_3": _g(aim_r=-14, twist=68, lean=30, leg_l=56, knee_l=58, leg_r=-48, knee_r=8,
                   arm_l=-40, elbow_l=90),
    "lunge": _g(foot_r_x=-1.02, foot_r_y=.03, foot_l_x=.78, foot_l_y=0, hip=.5, lean=38, twist=110,
                aim_r=2, arm_l=-46, elbow_l=96, head=-8),  # so deep that the back shows
    "upper_1": _g(foot_l_x=.38, foot_l_y=0, foot_r_x=-.2, foot_r_y=.03, hip=.36, twist=-48,
        arm_r=-14, elbow_r=74, arm_l=34, elbow_l=56, lean=26),
    "upper_2": _g(arm_r=140, elbow_r=22, twist=40, lean=-8, leg_r=-14, leg_l=18, knee_r=8,
                  knee_l=14, head=-16, arm_l=20, elbow_l=110),
    "dragon": _g(arm_r=146, elbow_r=18, twist=46, lean=-10, leg_r=-14, leg_l=80, knee_r=22,
                 knee_l=104, head=-18, arm_l=10, elbow_l=100),
    "short": _g(leg_r=44, knee_r=6, lean=8, leg_l=20, knee_l=42, twist=34, arm_r=-14, elbow_r=60,
                arm_l=56, elbow_l=84),
    "chamber": _g(leg_r=98, knee_r=88, lean=-4, leg_l=-2, knee_l=10, twist=-14, arm_r=40, elbow_r=96,
                  arm_l=60, elbow_l=74),
    "chamber_2": _g(leg_r=118, knee_r=86, lean=-24, leg_l=-2, knee_l=8, twist=34, arm_r=16,
                    elbow_r=70, arm_l=44, elbow_l=84),
    "kick_end": _g(leg_r=84, knee_r=62, lean=-10, leg_l=-2, knee_l=12, twist=30, arm_r=20, elbow_r=80,
                   arm_l=46, elbow_l=72),
    "side_kick": _g(leg_r=98, knee_r=3, lean=-44, leg_l=6, knee_l=16, twist=44, arm_l=30,
                    elbow_l=90, arm_r=-34, elbow_r=30),
    "high_kick": _g(leg_r=152, knee_r=2, lean=-24, leg_l=2, knee_l=6, twist=48, arm_r=-40,
        elbow_r=30, arm_l=40, elbow_l=88),
    "knee": _g(leg_r=106, knee_r=104, lean=-6, leg_l=-14, knee_l=4, arm_r=30, elbow_r=84),
    "axe_1": _g(leg_r=144, knee_r=3, lean=-34, leg_l=2, knee_l=12, arm_r=-30, elbow_r=40, arm_l=26,
                elbow_l=80),
    "axe_2": _g(leg_r=64, knee_r=4, lean=16, leg_l=16, knee_l=34, twist=24, arm_r=-24, elbow_r=50,
                arm_l=52, elbow_l=84),
    "low_jab": _c(aim_l=4, twist=-40, arm_r=6, elbow_r=96, foot_l_x=.4, foot_l_y=0, foot_r_x=-.14,
        foot_r_y=.03, hip=.27, lean=30, head=-14),
    "low_kick": _c(foot_r_x=1.12, foot_r_y=.02, foot_l_x=.12, foot_l_y=0, hip=.27, lean=-34,
        twist=20, arm_r=-36, elbow_r=30),
    "sweep": _g(foot_r_x=1.0, foot_r_y=0, foot_l_x=.14, foot_l_y=0, hip=.42, lean=-50, twist=60,
                aim_r=-100, arm_l=60, elbow_l=90, head=18),  # one hand on the floor
    "air_punch": _g(aim_r=-32, leg_r=40, leg_l=76, knee_r=90, knee_l=100, twist=30, lean=22,
                     arm_l=52, elbow_l=72),
    "air_kick": _g(leg_r=82, knee_r=2, leg_l=48, knee_l=124, lean=-22, twist=40, arm_r=-44, elbow_r=30,
                   arm_l=40, elbow_l=80),
    "ball_1": _g(arm_r=-24, elbow_r=74, arm_l=6, elbow_l=88, twist=-40, lean=16, foot_l_x=.48,
        foot_l_y=0, foot_r_x=-.6, foot_r_y=0, hip=.66),
    "ball_2": _g(aim_r=-7, aim_l=9, twist=-6, lean=26, foot_l_x=.62, foot_l_y=0, foot_r_x=-.86,
        foot_r_y=0, hip=.62),
    "spin_1": _g(**{**_SPIN, "twist": 20}), "spin_2": _g(**_SPIN, turn=90),
    "spin_3": _g(**_SPIN, turn=180), "spin_4": _g(**_SPIN, turn=270),
    "guard": _g(arm_r=54, elbow_r=84, arm_l=78, elbow_l=78, arm_r_out=-4, arm_l_out=-4, lean=-6,
                twist=0),
    "guard_low": _c(**LOW, arm_r=54, elbow_r=84, arm_l=78, elbow_l=78, arm_r_out=-4, arm_l_out=-4,
        twist=0, lean=22, head=-10),
    "hit_high": _g(lean=-24, head=-26, arm_r=10, elbow_r=40, arm_l=40, elbow_l=40, twist=20,
                   leg_l=26, knee_l=8),
    "hit_low": _g(lean=56, head=14, arm_r=46, elbow_r=108, arm_l=56, elbow_l=108, twist=0,
        foot_l_x=.34, foot_l_y=0, foot_r_x=-.34, foot_r_y=0, hip=.84),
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
    "lunge": "punching, from behind, back muscles, lunge, legs spread, shouting",
    "upper_2": "uppercut, fist raised", "dragon": "uppercut, jumping, shouting",
    "side_kick": "side kick, kicking", "high_kick": "high kick, kicking",
    "sweep": "leg sweep, squatting, one leg stretched out, hand on ground",
    "low_jab": "crouching, punching",
    "low_kick": "low kick, sliding",
    "air_kick": "flying kick, jumping", "tuck": "somersault, curled up",
    "ball_1": "hands at hip, gathering", "ball_2": "palms forward, shouting",
    "spin_1": "spinning kick", "guard": "blocking, crossed forearms",
    "hit_high": "in pain, head back", "hit_low": "in pain, hunched over",
    "fall_1": "falling backwards, in pain", "lying": "lying on back, closed eyes",
    "rise": "kneeling, one knee", "win": "raised fist, smile", "taunt": "beckoning, smirk",
    "dash": "running, leaning forward", "crouch": "crouching",
    **dict.fromkeys(("chamber", "chamber_2", "kick_end", "knee"),
                    "standing on one leg, knee up, leg up"),
}
# Poses drawn on one canvas. Neighbours in a clip share a canvas, so their details agree.
SHEETS = [
    ["fierce_1", "fierce_2", "fierce_3"], ["lunge"],
    ["fall_1", "hit_high", "hit_low"],
    ["high_kick", "side_kick", "short"], ["idle2", "idle3"], ["walk1", "walk2", "walk3", "walk4"],
    ["walk5", "walk6", "walk7", "walk8"], ["dash", "backdash", "jump_up"],
    ["crouch", "jump_top", "jump_down"], ["jab", "strong_1", "strong_2"],
    ["upper_1", "upper_2", "dragon"], ["chamber", "chamber_2", "kick_end"],
    ["low_kick", "sweep", "air_kick", "axe_2"], ["low_jab", "air_punch", "tuck"],
    ["ball_1", "ball_2", "throw"], ["spin_1", "spin_2"], ["spin_3", "spin_4"],
    ["guard", "guard_low", "rise"], ["axe_1", "knee"], ["lying", "win", "taunt"],
]


# How much a model may change the mannequin where it tends to draw another leg position.
HARD = {**dict.fromkeys((
    "low_kick", "sweep", "air_kick", "axe_2", "chamber", "chamber_2", "kick_end",
    "axe_1"), 0.65),
        **dict.fromkeys(("knee",), 0.75)}
TURNED = {"spin_2", "spin_3", "spin_4"}  # the face is not seen from the side
# These keep the head, chest and arms of the reference, pixel by pixel. Only the legs are drawn.
LEGS_ONLY = {"idle2", "idle3", *(f"walk{i}" for i in range(1, 9))}


def joints_of(spec: CharacterSpec, name: str) -> dict[str, Vec]:
    """Joints of a key pose in body heights, with the ground point at the origin."""
    pose = KEY_POSES[name]
    body = spec.body.model_copy(update={"height": 1.0})
    spec = spec.model_copy(update={"body": body})
    full = {**sample_pose(CORE["idle"], 0), "sway": 0.0,
            **{k: v for k, v in pose.items() if not k.startswith(("aim_", "foot_", "hip"))}}
    figure = pose_character(spec, full, YAW)
    joints, head = dict(figure.joints), figure.anchors["head"]
    for side in "rl":
        if f"aim_{side}" in pose:
            angle = math.radians(pose[f"aim_{side}"])
            way = np.array([math.cos(angle), math.sin(angle), 0.12]) * body.arm_length / 2
            joints[f"elbow_{side}"] = joints[f"shoulder_{side}"] + way
            joints[f"wrist_{side}"] = joints[f"shoulder_{side}"] + way * 2
    if "hip" in pose:
        head = _plant(joints, head, pose, body.legs * 0.86 / 2)
    front = joints["nose"] - head
    front /= np.linalg.norm(front)
    up = head - joints["neck"]
    up -= front * (up @ front)
    up /= np.linalg.norm(up)
    aside, r = np.cross(up, front), 0.066 * body.head / 0.135
    joints["nose"] = head + front * r - up * 0.1 * r
    for side, sign in (("r", -1), ("l", 1)):
        joints[f"eye_{side}"] = head + (front * 0.88 + aside * sign * 0.4 + up * 0.3) * r
        joints[f"ear_{side}"] = head + (aside * sign * 0.95 + up * 0.05) * r
    gap = float(joints["ear_l"][2] - joints["ear_r"][2])
    if abs(gap) > 0.03:  # the far ear is hidden, which tells the model where the face points
        del joints["ear_l" if gap < 0 else "ear_r"]
    return joints


def _plant(joints: dict[str, Vec], head: Vec, pose: Pose, half: float) -> Vec:
    """Put the feet where the pose says and bend the knees to reach them. Returns the moved head."""
    length = half * 2
    middle = (joints["hip_r"] + joints["hip_l"]) / 2
    move = np.array([0.0, pose["hip"] * length + ANKLE - middle[1], 0.0])
    for name in joints:
        joints[name] = joints[name] + move
    for side in "rl":
        hip = joints[f"hip_{side}"]
        foot = np.array([middle[0] + pose[f"foot_{side}_x"] * length,
                         ANKLE + pose[f"foot_{side}_y"] * length, hip[2]])
        way = foot - hip
        far = min(float(np.linalg.norm(way)), length * 0.998)
        way /= np.linalg.norm(way)
        bend = math.sqrt(half * half - far * far / 4)
        joints[f"knee_{side}"] = hip + way * far / 2 + np.array([-way[1], way[0], 0.0]) * bend
        joints[f"ankle_{side}"] = hip + way * far
    return np.asarray(head + move)
