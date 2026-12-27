"""The bright crescent that a blade leaves behind in the frames where it can hit.

A sword crosses half a circle between two frames. The trail draws the way it went, so the eye reads
one swing instead of two unrelated poses.
"""

from __future__ import annotations

import numpy as np

from spriteforge.animation.armed import way_of
from spriteforge.animation.poses import sample_pose
from spriteforge.animation.rig import Posed, pose_character
from spriteforge.domain.animation_spec import AnimationSpec
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.view_spec import Direction
from spriteforge.render.equipment import BOWS, GUNS
from spriteforge.render.raster import Camera, Vec, vec

STEPS = 9
SPACING = 0.013
SHORTEST = 0.30  # how far the tip has to travel, in body units


def leaves_trail(spec: CharacterSpec) -> bool:
    return spec.appearance.rig == "humanoid" and spec.equipment.weapon not in {
        "none", "whip", *BOWS, *GUNS}


def add_slash(
    figure: Posed, spec: CharacterSpec, clip: AnimationSpec, index: int, direction: Direction,
    camera: Camera, moves: AnimationSpec | None = None,
) -> None:
    """Add the trail to the scene, if this frame is a blow with a held blade.

    ``clip`` has the timing; ``moves`` are the poses, where this weapon has its own.
    """
    moves = moves or clip
    if index == 0 or clip.strike != "weapon" or clip.phase(index) != "active" or not leaves_trail(spec):
        return
    way = way_of(spec.equipment.weapon, moves)
    if way == "spell":
        return
    if way == "push":  # the point goes straight ahead: two thin lines beside the shaft
        if "weapon_tip" in figure.anchors:
            hand, tip = figure.anchors["hand_r"], figure.anchors["weapon_tip"]
            aside = np.cross((tip - hand) / max(float(np.linalg.norm(tip - hand)), 1e-6),
                             camera.view_matrix()[2])
            for sign in (-1, 1):
                start = hand + (tip - hand) * 0.15 + aside * 0.062 * sign
                stop = hand + (tip - hand) * 0.92 + aside * 0.040 * sign
                figure.scene.tube(start, stop, 0.002, 0.013, "slash", "trail", f"trail{sign}")
        return
    path: list[tuple[Vec, Vec]] = []
    for t in np.linspace(clip.time(index - 1), clip.time(index), STEPS):
        then = pose_character(spec, sample_pose(moves, float(t)), spec.view.yaw(direction)).anchors
        if "weapon_tip" in then:
            path.append((then["hand_r"], then["weapon_tip"]))
    hands, tips = np.array([hand for hand, _ in path]), np.array([tip for _, tip in path])
    if len(path) < STEPS:
        return
    travel = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(tips, axis=0), axis=1))])
    if travel[-1] < SHORTEST:
        return
    for at in np.arange(0.12, 0.97, SPACING / travel[-1]):  # 0 is where the swing began
        along = at * travel[-1]
        hand, tip = (vec(*(float(np.interp(along, travel, line[:, axis])) for axis in range(3)))
                     for line in (hands, tips))
        for _ in range(12):  # near the border the arc bends inwards instead of being cut
            if _inside(camera, tip):
                break
            tip = tip + (hand - tip) * 0.06
        wide = 0.40 * at ** 1.3
        inner = tip + (hand - tip) * wide
        if not (_inside(camera, tip) and _inside(camera, inner)):
            continue
        figure.scene.tube(inner, tip, 0.012, 0.012, "slash", "trail", "trail",
                          steps=2 + int(wide * 40))
        figure.scene.ellipsoid(tip, (0.016, 0.016, 0.016), "slash_edge", "trail", group="trail")


def _inside(camera: Camera, point: Vec) -> bool:
    x, y = camera.project(point)
    return 3 <= x < camera.width - 3 and 3 <= y < camera.height - 3
