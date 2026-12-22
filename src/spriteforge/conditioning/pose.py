from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from PIL import Image, ImageDraw

Point = tuple[float, float]

# OpenPose limb order and colours, which pose ControlNets were trained on.
_LIMBS = [
    ("neck", "shoulder_r", (255, 0, 0)), ("neck", "shoulder_l", (255, 85, 0)),
    ("shoulder_r", "elbow_r", (255, 170, 0)), ("elbow_r", "wrist_r", (255, 255, 0)),
    ("shoulder_l", "elbow_l", (170, 255, 0)), ("elbow_l", "wrist_l", (85, 255, 0)),
    ("neck", "hip_r", (0, 255, 0)), ("hip_r", "knee_r", (0, 255, 85)),
    ("knee_r", "ankle_r", (0, 255, 170)), ("neck", "hip_l", (0, 255, 255)),
    ("hip_l", "knee_l", (0, 170, 255)), ("knee_l", "ankle_l", (0, 85, 255)),
    ("neck", "nose", (0, 0, 255)),
]


@dataclass
class PoseConditioner:
    """2D joints in pixels, drawable as an OpenPose control image."""

    joints: Mapping[str, Point]

    def draw(self, image: Image.Image, offset: Point = (0, 0)) -> None:
        pen = ImageDraw.Draw(image)
        width = max(2, image.width // 160)

        def at(name: str) -> Point:
            x, y = self.joints[name]
            return x + offset[0], y + offset[1]

        for a, b, colour in _LIMBS:
            if a in self.joints and b in self.joints:
                dim = (int(colour[0] * 0.6), int(colour[1] * 0.6), int(colour[2] * 0.6))
                pen.line([at(a), at(b)], fill=dim, width=width)
        for a, b, colour in _LIMBS:
            for name in (a, b):
                if name in self.joints:
                    x, y = at(name)
                    pen.ellipse([x - width, y - width, x + width, y + width], fill=colour)
