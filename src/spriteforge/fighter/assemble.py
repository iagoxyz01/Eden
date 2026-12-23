"""Key drawings plus exposure sheets -> finished frames with pivots, boxes and effects."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.domain.character_spec import Anchor
from spriteforge.domain.metadata import Box
from spriteforge.fighter.clips import FIGHT_CLIPS, Clip, Step
from spriteforge.packing.atlas import Overlay, SpriteFrame
from spriteforge.pixel.color import parse_hex
from spriteforge.render.raster import Vec
from spriteforge.storage.images import Rgba

AIRBORNE = {"jump_up", "jump_top", "jump_down", "tuck", "dragon", "air_punch", "air_kick",
            "spin_1", "spin_2", "spin_3", "spin_4", "fall_1"}
SWING_FROM = {"wrist": "shoulder", "ankle": "hip", "blade": "shoulder"}
MIDDLE = {"wrist": "elbow", "blade": "wrist", "ankle": "knee", "knee": "hip"}
SOFT = 2  # frames are composed at twice the final size


@dataclass
class Drawing:
    """A cut-out key pose. ``joints`` are in body heights around the ground point."""

    image: Rgba
    ground: tuple[float, float]
    scale: float  # pixels per body height
    joints: dict[str, Vec]
    limbs: np.ndarray | None = None  # the part of every pixel, see ``hybrid.part_map``
    centre: tuple[float, float] | None = None  # the middle of the body, when it wears gear

    def settled(self, airborne: bool) -> Drawing:
        """Put the soles exactly on the ground, because the model may miss it by a few pixels."""
        rows = np.nonzero((self.image[..., 3] > 128).sum(1) > 3)[0]
        if airborne or self.centre or not len(rows):
            return self
        miss = float(np.clip(rows.max() + 1 - self.ground[1], -0.05 * self.scale, 0.05 * self.scale))
        return Drawing(self.image, (self.ground[0], self.ground[1] + miss), self.scale, self.joints,
                       self.limbs)


@dataclass
class Placed:
    image: Image.Image
    points: dict[str, tuple[float, float]]


class Assembler:
    def __init__(
        self, drawings: dict[str, Drawing], body: int, energy: str = "#3fa9ff",
        clips: dict[str, Clip] | None = None, claws: bool = False,
    ) -> None:
        self.drawings = {k: d.settled(k in AIRBORNE) for k, d in drawings.items()}
        self.body = body
        self.energy = parse_hex(energy)
        self.clips = clips or FIGHT_CLIPS
        self.claws = claws  # a fist leaves three thin marks instead of one broad trail
        self.width, self.height, self.pivot = self._canvas()

    # --- geometry ---------------------------------------------------------------------
    def _matrix(self, step: Step, drawing: Drawing) -> tuple[Vec, Vec]:
        """Linear part and offset from drawing pixels to body heights (y down) at the pivot."""
        a = math.radians(step.rot)
        turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        linear = turn @ np.diag([step.sx, step.sy]) / drawing.scale
        if abs(step.rot) > 20 or step.pose.startswith("fall_1"):
            ys, xs = np.nonzero(drawing.image[::8, ::8, 3] > 128)
            centre = np.array(drawing.centre or (xs.mean() * 8.0, ys.mean() * 8.0))
        else:
            centre = np.array(drawing.ground)
        home = (centre - np.array(drawing.ground)) / drawing.scale
        return linear, home + np.array([step.dx, -step.dy]) - linear @ centre

    def _canvas(self) -> tuple[int, int, tuple[int, int]]:
        low, high = np.zeros(2), np.zeros(2)
        for clip in self.clips.values():
            for step in clip.steps:
                drawing = self.drawings[step.pose]
                ys, xs = np.nonzero(drawing.image[..., 3] > 16)
                box = np.array([[x, y] for x in (xs.min(), xs.max()) for y in (ys.min(), ys.max())])
                linear, offset = self._matrix(step, drawing)
                spots = box @ linear.T + offset
                low, high = np.minimum(low, spots.min(0)), np.maximum(high, spots.max(0))
        left, up = (math.ceil(float(-v) * self.body) + 6 for v in low)
        right, down = (math.ceil(float(v) * self.body) + 6 for v in high)
        width = (left + right + 15) // 16 * 16
        height = (up + down + 15) // 16 * 16
        return width, height, (left, height - down)

    def _place(self, step: Step) -> Placed:
        drawing = self.drawings[step.pose]
        linear, offset = self._matrix(step, drawing)
        zoom = self.body * SOFT
        pivot = np.array(self.pivot, dtype=float) * SOFT
        inverse = np.linalg.inv(linear * zoom)
        start = inverse @ -(offset * zoom + pivot)
        size = (self.width * SOFT, self.height * SOFT)
        pre = drawing.image.astype(np.float32)
        pre[..., :3] *= pre[..., 3:] / 255
        image = Image.fromarray(pre.round().astype(np.uint8)).transform(
            size, Image.Transform.AFFINE,
            (inverse[0, 0], inverse[0, 1], start[0], inverse[1, 0], inverse[1, 1], start[1]),
            Image.Resampling.BICUBIC)
        if step.breath:
            image = self._breathe(image, step.breath, pivot[1])
        points = {}
        for name, joint in drawing.joints.items():
            spot = np.array(drawing.ground) + np.array([joint[0], -joint[1]]) * drawing.scale
            x, y = (linear @ spot + offset) * zoom + pivot
            points[name] = (float(x), float(y))
        return Placed(image, points)

    def _breathe(self, image: Image.Image, amount: float, floor: float) -> Image.Image:
        """Lift the upper body smoothly while the feet stay where they are."""
        rows = np.arange(image.height, dtype=float)
        rise = np.clip((floor - rows) / (self.body * SOFT) - 0.18, 0, 0.45) / 0.45
        source = rows + 0.011 * self.body * SOFT * amount * rise * rise * (3 - 2 * rise)
        low = np.clip(source.astype(int), 0, image.height - 2)
        part = (source - low)[:, None, None]
        a = np.asarray(image, dtype=np.float32)
        return Image.fromarray((a[low] * (1 - part) + a[low + 1] * part).round().astype(np.uint8))

    # --- effects ----------------------------------------------------------------------
    def _trail(self, before: Placed, now: Placed, joint: str) -> Image.Image | None:
        """The path of a fist or foot since the last drawing, as a tapering streak."""
        kind, _, side = joint.partition("_")
        origin = SWING_FROM.get(kind)
        if not origin or joint not in before.points:
            return None
        c0, c1 = np.array(before.points[f"{origin}_{side}"]), np.array(now.points[f"{origin}_{side}"])
        a, b = np.array(before.points[joint]) - c0, np.array(now.points[joint]) - c1
        unit = self.body * SOFT
        if np.linalg.norm((b + c1) - (a + c0)) < 0.15 * unit:
            return None
        turn = math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))
        start, ra, rb = math.atan2(a[1], a[0]), np.linalg.norm(a), np.linalg.norm(b)
        wide = 1.0
        if rb > 1.35 * ra and abs(turn) < 1.9:  # a thrust: the streak follows the arm
            start, turn, wide = math.atan2(b[1], b[0]) - 0.1 * turn, 0.1 * turn, 1.5
            ra = 0.2 * rb
        layer = Image.new("RGBA", now.image.size)
        pen = ImageDraw.Draw(layer)
        marks = [(0.0, 1.0)]
        if self.claws and kind == "wrist":
            marks = [(-0.05 * unit, 0.36), (0.0, 0.42), (0.05 * unit, 0.36)]
        for apart, thick in marks:
            for share, tone, alpha in ((1.0, self.energy, 110), (0.62, (225, 240, 255), 190)):
                outer, inner = [], []
                for t in np.linspace(0.12, 1, 22):
                    angle = start + turn * t
                    way = np.array([math.cos(angle), math.sin(angle)])
                    centre = c0 + (c1 - c0) * t
                    reach = ra + (rb - ra) * t
                    half = 0.05 * wide * share * thick * t**1.5 * unit
                    if wide > 1:
                        across = np.array([-way[1], way[0]])
                        side_step = across * half * 1.5 * (1 - t**5)
                        spot = centre + way * reach * 1.15 + across * apart
                        outer.append(tuple(spot + side_step))
                        inner.append(tuple(spot - side_step))
                        continue
                    outer.append(tuple(centre + way * (reach + apart + half)))
                    inner.append(tuple(centre + way * (reach + apart - half * 1.6)))
                pen.polygon(outer + inner[::-1], fill=(*tone, alpha))
        return layer.filter(ImageFilter.GaussianBlur(1.2 * SOFT))

    def _energy(self, placed: Placed, size: float) -> Image.Image:
        """Cel-shaded energy between the hands."""
        layer = Image.new("RGBA", placed.image.size)
        pen = ImageDraw.Draw(layer)
        hands = np.array([placed.points["wrist_r"], placed.points["wrist_l"]])
        x, y = hands.mean(0)
        r = 0.075 * size * self.body * SOFT
        points = []
        for i in range(24):
            reach = r * (1.75 if i % 2 else 1.2) * (1 + 0.18 * math.sin(i * 2.4 + size * 9))
            angle = i * math.pi / 12
            points.append((x + reach * math.cos(angle), y + reach * math.sin(angle)))
        pen.polygon(points, fill=(*self.energy, 150))
        light = tuple(round(c + (255 - c) * 0.6) for c in self.energy)
        for share, tone in ((1.0, self.energy), (0.78, light), (0.5, (255, 255, 255))):
            pen.ellipse([x - r * share, y - r * share, x + r * share, y + r * share], fill=(*tone, 235))
        return layer.filter(ImageFilter.GaussianBlur(0.8 * SOFT))

    # --- frames -----------------------------------------------------------------------
    def frames(self) -> list[SpriteFrame]:
        out = []
        for name, clip in self.clips.items():
            before: Placed | None = None
            for i, step in enumerate(clip.steps):
                placed = self._place(step)
                effects = []
                if step.trail and before:
                    trail = self._trail(before, placed, step.trail)
                    effects += [_overlay("trail", trail, True)] if trail else []
                if step.glow:
                    effects.append(_overlay("energy", self._energy(placed, step.glow), False))
                canvas = _shrink(placed.image)
                before = placed
                points = {k: (x / SOFT, y / SOFT) for k, (x, y) in placed.points.items()}
                hurt, hit = self._boxes(points, clip.strike if step.phase == "active" else None)
                out.append(SpriteFrame(
                    name=f"{name}_E_{i:02d}", image=canvas,
                    pivot=(float(self.pivot[0]), float(self.pivot[1])), animation=name,
                    direction="E", index=i, duration_ms=step.ms, loop=clip.loop, phase=step.phase,
                    effects=effects, hurtbox=hurt, hitbox=hit, anchors={
                        anchor: Anchor(x=round(points[joint][0], 2), y=round(points[joint][1], 2))
                        for anchor, joint in (("hand_r", "wrist_r"), ("hand_l", "wrist_l"),
                                              ("head", "nose"), ("chest", "neck"))}
                    | {"feet": Anchor(x=self.pivot[0], y=self.pivot[1])}))
        return out

    def _box(self, spots: list[tuple[float, float]], pad: float) -> Box:
        xs, ys = [p[0] for p in spots], [p[1] for p in spots]
        pad *= self.body
        return (max(0, int(min(xs) - pad)), max(0, int(min(ys) - pad)),
                min(self.width, math.ceil(max(xs) + pad)), min(self.height, math.ceil(max(ys) + pad)))

    def _boxes(
        self, points: dict[str, tuple[float, float]], strike: str | None
    ) -> tuple[Box, Box | None]:
        body = [points[k] for k in ("nose", "neck", "shoulder_r", "shoulder_l", "hip_r", "hip_l",
                                    "knee_r", "knee_l", "ankle_l")]
        hurt = self._box(body, 0.06)
        if not strike:
            return hurt, None
        kind, _, side = strike.partition("_")
        tip = points[strike]
        other = points.get(f"{MIDDLE[kind]}_{side}", tip) if kind in MIDDLE else tip
        return hurt, self._box([tip, ((tip[0] + other[0]) / 2, (tip[1] + other[1]) / 2)], 0.07)


def _shrink(image: Image.Image) -> Rgba:
    """A premultiplied drawing at the final size, with straight alpha."""
    a = np.asarray(image, dtype=np.float32) / 255
    h, w = image.height // SOFT, image.width // SOFT
    small = a.reshape(h, SOFT, w, SOFT, 4).mean((1, 3))
    alpha = small[..., 3:]
    rgb = np.where(alpha > 0.004, small[..., :3] / np.maximum(alpha, 0.004), 0)
    return np.asarray((np.concatenate([rgb, alpha], -1) * 255).clip(0, 255).round(), dtype=np.uint8)


def _overlay(kind: str, layer: Image.Image, behind: bool) -> Overlay:
    """An effect cut to its own size."""
    a = np.asarray(layer, dtype=np.float32)
    small = _shrink(Image.fromarray(np.concatenate(
        [a[..., :3] * a[..., 3:] / 255, a[..., 3:]], -1).round().astype(np.uint8)))
    x0, y0, x1, y1 = Image.fromarray(small).getchannel("A").getbbox() or (0, 0, 1, 1)
    return Overlay(kind, small[y0:y1, x0:x1].copy(), x0, y0, behind)
