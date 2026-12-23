from __future__ import annotations

import math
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


_FACE = [
    ("nose", "eye_r", (51, 0, 255)), ("eye_r", "ear_r", (102, 0, 255)),
    ("nose", "eye_l", (153, 0, 255)), ("eye_l", "ear_l", (204, 0, 255)),
]
_POINTS = {
    "nose": (255, 0, 0), "neck": (255, 85, 0), "shoulder_r": (255, 170, 0),
    "elbow_r": (255, 255, 0), "wrist_r": (170, 255, 0), "shoulder_l": (85, 255, 0),
    "elbow_l": (0, 255, 0), "wrist_l": (0, 255, 85), "hip_r": (0, 255, 170),
    "knee_r": (0, 255, 255), "ankle_r": (0, 170, 255), "hip_l": (0, 85, 255),
    "knee_l": (0, 0, 255), "ankle_l": (85, 0, 255), "eye_r": (170, 0, 255),
    "eye_l": (255, 0, 255), "ear_r": (255, 0, 170), "ear_l": (255, 0, 85),
}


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

    def draw_filled(self, image: Image.Image, width: float = 5) -> None:
        """The full OpenPose drawing, with elliptic limbs, eyes and ears, for large figures."""
        pen = ImageDraw.Draw(image)
        for a, b, colour in _LIMBS + _FACE:
            if a not in self.joints or b not in self.joints:
                continue
            (x0, y0), (x1, y1) = self.joints[a], self.joints[b]
            half = math.hypot(x1 - x0, y1 - y0) / 2
            if half < 0.5:
                continue
            c, s = (x1 - x0) / 2 / half, (y1 - y0) / 2 / half
            outline = []
            for i in range(24):
                along = half * math.cos(i * math.pi / 12)
                across = width * math.sin(i * math.pi / 12)
                outline.append(((x0 + x1) / 2 + along * c - across * s,
                                (y0 + y1) / 2 + along * s + across * c))
            dim = (int(colour[0] * 0.6), int(colour[1] * 0.6), int(colour[2] * 0.6))
            pen.polygon(outline, fill=dim)
        for name, colour in _POINTS.items():
            if name in self.joints:
                x, y = self.joints[name]
                pen.ellipse([x - width, y - width, x + width, y + width], fill=colour)
