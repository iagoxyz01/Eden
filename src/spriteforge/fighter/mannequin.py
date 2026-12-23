"""A flat coloured mannequin on a plain backdrop.

The image model starts from it, which fixes the colours, the backdrop and the number of figures.
The skeleton image fixes the pose. The model draws everything else.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from PIL import Image, ImageDraw

from spriteforge.pixel.color import parse_hex
from spriteforge.render.raster import Vec

BACKDROP = (150, 152, 156)
Rgb = tuple[int, int, int]
_HAIR = {
    "spiky": [(.95, .25), (1.0, .95), (.75, .75), (.55, 1.75), (.2, 1.15), (-.3, 2.1), (-.5, 1.2),
              (-1.2, 1.75), (-1.05, .95), (-1.9, 1.05), (-1.25, .4), (-1.8, .05), (-1.0, -.1),
              (-.9, -.6), (-.45, -.1), (-.2, .35), (.35, .45), (.6, .2)],
    "short": [(.98, .3), (1.0, .8), (.6, 1.25), (0, 1.38), (-.6, 1.25), (-1.1, .8), (-1.15, .1),
              (-.95, -.6), (-.5, -.2), (-.25, .35), (.35, .5), (.65, .25)],
    "long": [(.98, .3), (1.0, .8), (.6, 1.3), (0, 1.42), (-.7, 1.25), (-1.2, .7), (-1.4, -.6),
             (-1.8, -2.6), (-1.1, -2.9), (-.6, -1.2), (-.45, -.2), (-.2, .35), (.35, .5), (.65, .25)],
    "ponytail": [(.98, .3), (1.0, .8), (.6, 1.25), (0, 1.38), (-.7, 1.2), (-1.3, 1.35), (-2.3, .6),
                 (-2.7, -1.0), (-1.9, -.1), (-1.2, .6), (-.95, -.5), (-.5, -.2), (-.25, .35),
                 (.35, .5), (.65, .25)],
    "topknot": [(.95, .5), (.8, 1.0), (.25, 1.2), (.35, 1.85), (-.05, 2.15), (-.45, 1.85),
                (-.35, 1.2), (-.95, .85), (-1.12, .1), (-.95, -.5), (-.5, -.1), (-.2, .5), (.4, .65)],
}


def _dark(colour: Rgb, factor: float = 0.8) -> Rgb:
    r, g, b = colour
    return round(r * factor), round(g * factor), round(b * factor)


def _unit(v: Vec) -> Vec:
    return np.asarray(v / max(float(np.linalg.norm(v)), 1e-6))


def draw_mannequin(
    image: Image.Image, joints: Mapping[str, Vec], floor: tuple[float, float], scale: float,
    materials: Mapping[str, str], outfit: str = "gi", hair: str = "spiky", bulk: float = 1.0,
    head_size: float = 0.135, belly: float = 0.0, beard: bool = False, thick_neck: float = 0.0,
) -> None:
    pen = ImageDraw.Draw(image)
    colour = {k: parse_hex(v) for k, v in materials.items()}
    ink, skin = colour["outline"], colour["skin"]
    top = skin if outfit == "bare" else colour["armor" if outfit == "armor" else "cloth"]
    feet = skin if outfit in ("gi", "bare") else colour["boots"]
    belt = colour["cape"] if outfit == "gi" else colour["leather"]
    at = {k: np.array([floor[0] + v[0] * scale, floor[1] - v[1] * scale])
          for k, v in joints.items()}
    depth = {k: float(v[2]) for k, v in joints.items()}
    parts: list[tuple[float, Callable[[], None]]] = []

    def capsule(a: Vec, b: Vec, ra: float, rb: float, fill: Rgb, z: float, line: int = 5) -> None:
        def paint() -> None:
            for grow, tone in ((line, ink), (0, fill)):
                steps = max(2, int(np.linalg.norm(b - a) / 4))
                for i in range(steps + 1):
                    (x, y), r = a + (b - a) * i / steps, (ra + (rb - ra) * i / steps) * scale + grow
                    pen.ellipse([x - r, y - r, x + r, y + r], fill=tone)

        parts.append((z, paint))

    neck, hip = at["neck"], (at["hip_r"] + at["hip_l"]) / 2
    middle = (depth["hip_r"] + depth["hip_l"]) / 2 + 0.02
    ahead = 1.0 if joints["nose"][0] >= joints["neck"][0] - 0.03 else -1.0
    for side in "rl":
        far = depth[f"hip_{side}"] < middle - 0.02
        cloth = _dark(colour["pants"]) if far else colour["pants"]
        a, b, c = (at[f"{j}_{side}"] for j in ("hip", "knee", "ankle"))
        z = (depth[f"knee_{side}"] + depth[f"hip_{side}"]) / 2
        shin = _unit(c - b)
        if shin[1] > 0.35:
            toes = np.array([ahead, 0.12])
        else:
            toes = np.array([0.25, -1.0]) if shin[0] > 0 else np.array([-0.3, 0.95])
        capsule(c + shin * .02 * scale, c + (toes * .075 + shin * .03) * scale, .024, .019,
                _dark(feet) if far else feet, z - .001, 4)
        capsule(a, b, .066 * bulk, .056 * bulk, cloth, z)
        capsule(b, b + (c - b) * 0.82, .056 * bulk, .045, cloth, z + .001)

        a, b, c = (at[f"{j}_{side}"] for j in ("shoulder", "elbow", "wrist"))
        near = depth[f"shoulder_{side}"] > depth["neck"]
        z = (depth[f"elbow_{side}"] + depth[f"shoulder_{side}"]) / 2 + (0.05 if near else -0.05)
        flesh = skin if z > middle else _dark(skin)
        slim = min(1.0, bulk) ** 2  # a model leaves scraps of an arm that is thicker than its own
        capsule(a, b, .042 * max(bulk, 1) * slim, .034 * max(bulk, 1) * slim, flesh, z)
        capsule(b, c, .034 * max(bulk, 1) * slim, .026 * slim, flesh, z + .01)
        if "wraps" in colour:
            capsule(b + (c - b) * 0.5, c, .031 * slim, .027 * slim, colour["wraps"], z + .011, 3)
        fist = c + _unit(c - b) * .032 * scale
        size = .05 if "gloves" in colour else .034
        capsule(fist, fist + 0.5, size, size, colour.get("gloves", flesh), z + .012, 4)
    chest = neck + (hip - neck) * 0.28
    capsule(chest, hip + (neck - hip) * 0.12, .085 * bulk, .066 * bulk, top, middle)
    capsule(neck + (chest - neck) * 0.3, chest, .055 * bulk, .085 * bulk, top, middle + .001, 0)
    if belly:
        paunch = hip + (neck - hip) * 0.3 + np.array([ahead * .025 * scale, 0])
        capsule(paunch, paunch + 0.5, belly, belly, top, middle + .002)
    axis = _unit(neck - hip)
    standing = all(joints[f"knee_{s}"][1] < joints[f"hip_{s}"][1] - 0.08 for s in "rl")
    above = .055 if standing else max(.055, .068 * bulk)  # a raised thigh hides the waist
    across, waist = np.array([-axis[1], axis[0]]), hip + axis * above * scale
    half = max(.05, belly * .8) * scale
    capsule(waist - across * half, waist + across * half, .024, .024, belt,
            middle + (.09 if standing else .012), 4)

    ears = [at[k] for k in ("ear_r", "ear_l") if k in at]
    ear = np.asarray(sum(ears) / len(ears))
    centre = ear * 0.6 + at["nose"] * 0.4 if len(ears) < 2 else ear
    up, front = _unit(centre - neck), _unit(at["nose"] - ear)

    def head() -> None:
        r = .062 * head_size / .135 * scale
        pen.line([tuple(neck), tuple(centre)], fill=_dark(skin), width=int(.05 * scale))
        (x, y) = centre
        for grow, tone in ((4, ink), (0, skin)):
            pen.ellipse([x - r * 1.05 - grow, y - r * 1.1 - grow, x + r * 1.05 + grow,
                         y + r * 1.15 + grow], fill=tone)
        aside = np.array([-up[1], up[0]])
        aside = aside if aside @ front >= 0 else -aside
        if beard:
            pen.polygon([tuple(centre + aside * x * r + up * y * r) for x, y in
                         ((-.4, -.5), (.95, -.35), (1.0, -1.1), (.45, -1.9), (-.2, -1.2))],
                        fill=colour["hair"], outline=ink, width=4)
        if hair not in _HAIR:
            return
        outline = [tuple(centre + aside * x * r * 1.25 + up * (y * 1.25 - 0.1) * r)
                   for x, y in _HAIR[hair]]
        pen.polygon(outline, fill=colour["hair"], outline=ink, width=4)

    if thick_neck:
        capsule(neck + (hip - neck) * 0.12, centre - front * .01 * scale, thick_neck, .042, top,
                middle + .003)
    parts.append((middle + .06 if up[1] < 0.2 else middle + .004 if thick_neck else middle - .01, head))
    for _, paint in sorted(parts, key=lambda part: part[0]):
        paint()
