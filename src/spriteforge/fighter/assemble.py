"""Key drawings plus exposure sheets -> finished frames with pivots, boxes and effects."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.domain.character_spec import Anchor
from spriteforge.domain.metadata import Box
from spriteforge.fighter import bow, elements, follow
from spriteforge.fighter.clips import FIGHT_CLIPS, Clip, Step
from spriteforge.fighter.finish import finish
from spriteforge.fighter.talents import Element
from spriteforge.packing.atlas import Overlay, SpriteFrame
from spriteforge.parallel import spread
from spriteforge.pixel.color import parse_hex
from spriteforge.render.raster import Vec
from spriteforge.storage.images import Rgba

AIRBORNE = {"jump_up", "jump_top", "jump_down", "tuck", "dragon", "air_punch", "air_kick",
            "spin_1", "spin_2", "spin_3", "spin_4", "fall_1"}
SWING_FROM = {"wrist": "shoulder", "ankle": "hip", "blade": "shoulder"}
MIDDLE = {"wrist": "elbow", "elbow": "shoulder", "blade": "wrist", "ankle": "knee", "knee": "hip"}
MADE_OF = ("other", "skin", "hair", "cloth", "belt", "wraps")
STRONG = re.compile(r"heavy|special|super|uppercut|hundred|rush|flying|torpedo|slam|palm|spin_heel|flip|"
                    r"claw|quake|leaping|dance|stomp")
LARGEST = 1024  # pixels of a frame, see ``CharacterSpec``
SOFT = 2  # frames are composed at twice the final size


Relief = Callable[["Drawing"], np.ndarray]


@dataclass(frozen=True)
class Pack:
    """What lies behind the body and what goes over the chest, and the same pose without them."""

    without: Drawing
    under: Rgba
    over: Rgba


def layered(*pictures: Rgba) -> Rgba:
    """Pictures of one size over each other, the lowest first."""
    out = Image.fromarray(pictures[0])
    for picture in pictures[1:]:
        out = Image.alpha_composite(out, Image.fromarray(picture))
    return np.array(out)


@dataclass
class Drawing:
    """A cut-out key pose. ``joints`` are in body heights around the ground point."""

    image: Rgba
    ground: tuple[float, float]
    scale: float  # pixels per body height
    joints: dict[str, Vec]
    limbs: np.ndarray | None = None  # the part of every pixel, see ``hybrid.part_map``
    centre: tuple[float, float] | None = None  # the middle of the body, when it wears gear
    stuff: np.ndarray | None = None  # what every pixel is made of, as an index of ``MADE_OF``
    # the picture before a tie or a collar was laid on the chest, and what lays it on any such picture
    front: tuple[Rgba, Callable[[Rgba, np.ndarray], Rgba]] | None = None
    # Plates or muscles that a plain chest lacks: how much light each pixel gets, or its own colour.
    relief: Relief | None = None
    belly: bool = False  # it hangs over the thighs, and ``limbs`` says exactly where it ends
    # A skirt, also where an arm of ``image`` covers it, and the ground point on that picture.
    under_arms: tuple[Rgba, tuple[float, float]] | None = None
    pack: Pack | None = None  # what the fighter carries on the back
    # The chest as painted without the arms before it, and the ground point on that picture.
    chest: tuple[Rgba, tuple[float, float]] | None = None
    # The body of a mixed fighter without any arms, and the ground point on that picture.
    bare: tuple[Rgba, tuple[float, float]] | None = None
    # The same pose before another body lent it its near arm: its own near arm can play the far one.
    unmixed: Drawing | None = None
    sunk: float = 0.0  # how far ``settled`` has moved the ground, in pixels

    def settled(self, airborne: bool) -> Drawing:
        """Put the soles exactly on the ground, because the model may miss it by a few pixels."""
        rows = np.nonzero((self.image[..., 3] > 128).sum(1) > 3)[0]
        if airborne or self.centre or not len(rows):
            return self
        miss = float(np.clip(rows.max() + 1 - self.ground[1], -0.05 * self.scale, 0.05 * self.scale))

        def moved(
            layer: tuple[Rgba, tuple[float, float]] | None,
        ) -> tuple[Rgba, tuple[float, float]] | None:
            return layer and (layer[0], (layer[1][0], layer[1][1] + miss))

        return replace(self, ground=(self.ground[0], self.ground[1] + miss), sunk=self.sunk + miss,
                       under_arms=moved(self.under_arms), chest=moved(self.chest),
                       bare=moved(self.bare))


@dataclass
class Placed:
    image: Image.Image
    points: dict[str, tuple[float, float]]


def _barrel(step: Step) -> tuple[str, str]:
    """The end of the gun that fires, and a point ahead of it. With two guns the far one can fire."""
    return ("blade_l", "aim_l") if step.strike == "blade_l" else ("blade_r", "aim_r")


class Assembler:
    def __init__(
        self, drawings: dict[str, Drawing], body: int, energy: str = "#3fa9ff",
        clips: dict[str, Clip] | None = None, claws: bool = False, element: Element | None = None,
        strands: Sequence[follow.Strand] = (),
    ) -> None:
        self.drawings = {k: d.settled(k.split("~")[0] in AIRBORNE) for k, d in drawings.items()}
        self.body = body
        self.energy = parse_hex(energy)
        self.clips = clips or FIGHT_CLIPS
        self.element = element
        self.strands = strands  # hair and sash, which swing after the body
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
                left, top, right, bottom = Image.fromarray(drawing.image[..., 3]).point(
                    lambda a: 255 if a > 16 else 0).getbbox() or (0, 0, 1, 1)
                box = np.array([[x, y] for x in (left, right - 1) for y in (top, bottom - 1)])
                linear, offset = self._matrix(step, drawing)
                if step.shot and "aim_r" in drawing.joints:  # the fire needs room
                    barrel, aim = _barrel(step)
                    way = drawing.joints[aim] - drawing.joints[barrel]
                    x, y = (drawing.joints[barrel] + way * 3.2 * step.shot)[:2] * drawing.scale
                    box = np.vstack([box, [drawing.ground[0] + x, drawing.ground[1] - y]])
                spots = box @ linear.T + offset
                low, high = np.minimum(low, spots.min(0)), np.maximum(high, spots.max(0))
        room = max([6, *(math.ceil(0.7 * s.most * self.body) for s in self.strands)])
        if self.element:  # fire is larger than a fist, but a frame has a limit
            free = LARGEST - 16 - float((high - low).max()) * self.body
            room = max(room, min(round(0.17 * self.body), int(free / 2)))
        left, up = (math.ceil(float(-v) * self.body) + room for v in low)
        right, down = (math.ceil(float(v) * self.body) + room for v in high)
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
        # A clear border, so that what touches the end of the drawing gets a soft edge like the rest.
        rim = 2
        pre = np.pad(drawing.image, ((rim, rim), (rim, rim), (0, 0))).astype(np.float32)
        pre[..., :3] *= pre[..., 3:] / 255
        h, w = drawing.image.shape[:2]
        corners = np.array([[x, y] for x in (0, w) for y in (0, h)]) @ (linear * zoom).T + (
            offset * zoom + pivot)
        x0, y0 = (max(0, int(v) - 2) for v in corners.min(0))
        x1, y1 = (min(end, int(v) + 3) for v, end in zip(corners.max(0), size, strict=True))
        start = start + inverse @ np.array([x0, y0]) + rim
        moved = Image.fromarray(pre.round().astype(np.uint8)).transform(
            (max(x1 - x0, 1), max(y1 - y0, 1)), Image.Transform.AFFINE,
            (inverse[0, 0], inverse[0, 1], start[0], inverse[1, 0], inverse[1, 1], start[1]),
            Image.Resampling.BICUBIC)
        image = Image.new("RGBA", size)
        image.paste(moved, (x0, y0))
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
    def _trail(self, before: Placed, now: Placed, joint: str, beat: int = 0) -> Image.Image | None:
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
                if self.element:
                    path = (np.array(outer) + np.array(inner)) / 2
                    return self._elemental(outer, inner, path, self.element, beat)
        return layer.filter(ImageFilter.GaussianBlur(1.2 * SOFT))

    def _elemental(
        self, outer: list[tuple[float, ...]], inner: list[tuple[float, ...]], path: Vec,
        element: Element, beat: int,
    ) -> Image.Image:
        """The same streak, twice as wide and made of the element of the character."""
        unit = self.body * SOFT
        mask = Image.new("L", (self.width * SOFT, self.height * SOFT))
        pen = ImageDraw.Draw(mask)
        for share, light in ((2.0, 150), (1.2, 215), (0.55, 255)):
            edges = [path + (np.array(side) - path) * share for side in (outer, inner)]
            pen.polygon([*map(tuple, edges[0]), *map(tuple, edges[1][::-1])], fill=light)
        layer = elements.paint(
            mask.filter(ImageFilter.GaussianBlur(0.012 * unit)), element, unit, beat)
        elements.bits(layer, element, path, 0.05 * unit, unit, beat)
        return layer

    def _energy(
        self, placed: Placed, size: float, beat: int = 0, tip: str | None = None
    ) -> Image.Image:
        """Cel-shaded energy between the hands, or at the ``tip`` of a staff."""
        layer = Image.new("RGBA", placed.image.size)
        pen = ImageDraw.Draw(layer)
        hands = np.array([placed.points["wrist_r"], placed.points["wrist_l"]])
        x, y = placed.points[tip] if tip in placed.points else hands.mean(0)
        r = 0.075 * size * self.body * SOFT
        if self.element:
            return elements.flare(
                layer.size, (float(x), float(y)), 1.5 * r, self.element, self.body * SOFT, beat)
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

    def _aura(self, placed: Placed, size: float, beat: int) -> Image.Image:
        """The energy or the element of the character, burning around the whole body."""
        unit = self.body * SOFT
        body = placed.image.getchannel("A")
        less = 8  # the outline of a glow does not need more
        small = body.resize((body.width // less, body.height // less), Image.Resampling.BOX)
        wide = max(3, round(0.05 * size * unit / less) * 2 + 1)
        soft = small.filter(ImageFilter.MaxFilter(wide)).filter(
            ImageFilter.GaussianBlur(0.03 * size * unit / less))
        # Held back, so that white stays a thin line beside the body.
        mask = soft.point(lambda a: round(a * 0.74)).resize(body.size, Image.Resampling.BICUBIC)
        dark, light = (tuple(round(c + (to - c) * share) for c in self.energy)
                       for to, share in ((0, 0.25), (255, 0.55)))
        tones = tuple("#{:02x}{:02x}{:02x}".format(*t) for t in (dark, self.energy, light))
        return elements.paint(
            mask, self.element or Element("fogo", "", (tones[0], tones[1], tones[2], "#ffffff"), ""),
            unit, beat)

    def _flash(self, placed: Placed, share: float) -> Image.Image:
        """The body lit up in one flat tone."""
        tone = tuple(round(c + (255 - c) * 0.85) for c in self.energy)
        layer = Image.new("RGBA", placed.image.size, (*tone, 0))
        layer.putalpha(placed.image.getchannel("A").point(lambda a: round(a * share)))
        return layer

    def _muzzle(self, placed: Placed, step: Step, beat: int) -> Image.Image:
        """The fire of a shot: a long star before the barrel, and two short flames beside it."""
        layer = Image.new("RGBA", placed.image.size)
        pen = ImageDraw.Draw(layer)
        root, aim = (np.array(placed.points[k]) for k in _barrel(step))
        size = step.shot
        way = (aim - root) / max(float(np.hypot(*(aim - root))), 1e-6)
        across = np.array([-way[1], way[0]])
        if "bow_r" in placed.points:
            tones = self.element.tones[1:3] if self.element else ("#9fd8f0", "#ffffff")
            return bow.flying(layer.size, (float(root[0]), float(root[1])),
                              (float(way[0]), float(way[1])),
                              self.body * SOFT, (tones[0], tones[1]), size)
        unit = self.body * SOFT * size
        outer, middle = (self.element.tones[1:3] if self.element else ("#ff8a1e", "#ffd84a"))
        long = 0.27 + 0.03 * (beat % 2)
        rays = ((0, long, 0.055), (0.6, 0.13, 0.03), (-0.6, 0.13, 0.03), (1.15, 0.08, 0.022),
                (-1.15, 0.08, 0.022))
        for share, tone in ((1.0, outer), (0.68, middle), (0.4, "#ffffff")):
            for turn, reach, half in rays:
                ray = way * math.cos(turn) + across * math.sin(turn)
                side = np.array([-ray[1], ray[0]]) * half * share * unit
                tip = root + ray * reach * share * unit
                belly = root + ray * reach * share * unit * 0.3
                star = (root - way * 0.01 * unit, belly + side, tip, belly - side)
                pen.polygon([tuple(p) for p in star], fill=(*parse_hex(tone)[:3], 245))
        return layer.filter(ImageFilter.GaussianBlur(0.5 * SOFT))

    def _burning(self, placed: Placed, strike: str, beat: int) -> Image.Image:
        """The fist, foot or blade of a strong blow, wrapped in the element."""
        assert self.element
        unit = self.body * SOFT
        x, y = placed.points[strike]
        if strike.startswith("blade"):
            hand = placed.points[strike.replace("blade", "wrist")]
            root = (hand[0] + (x - hand[0]) * 0.35, hand[1] + (y - hand[1]) * 0.35)
            return elements.along(placed.image.size, root, (x, y), self.element, unit, beat)
        return elements.flare(
            placed.image.size, (x, y), 0.085 * unit, self.element, unit, beat)

    def _swing(self, clip: Clip, strand: follow.Strand) -> list[Vec]:
        """How far the strand lags behind in each step, in body heights with y down."""
        path = []
        for step in clip.steps:
            drawing = self.drawings[step.pose]
            linear, offset = self._matrix(step, drawing)
            spots = {k: tuple(np.array(drawing.ground) + np.array([j[0], -j[1]]) * drawing.scale)
                     for k, j in drawing.joints.items()}
            path.append(linear @ np.array(_root(spots, strand)) + offset)
        return follow.lags(path, [s.ms for s in clip.steps], strand, clip.loop)

    # --- frames -----------------------------------------------------------------------
    def frames(self) -> list[SpriteFrame]:
        return [frame for clip in spread(self._clip, self.clips) for frame in clip]

    def _clip(self, name: str) -> list[SpriteFrame]:
        out = []
        clip = self.clips[name]
        before: Placed | None = None
        swings = [(strand, self._swing(clip, strand)) for strand in self.strands]
        for i, step in enumerate(clip.steps):
            placed = self._place(step)
            for strand, ways in swings:
                root = _root(placed.points, strand)
                follow.bend(placed.image, root, self.body * SOFT, ways[i], strand, [
                    (placed.points[f"shaft_{side}"], placed.points[f"point_{side}"])
                    for side in "rl" if f"shaft_{side}" in placed.points])
            placed.image = finish(placed.image, self.body * SOFT)
            strike = clip.strike and (step.strike or clip.strike)
            effects = []
            if step.trail and before:
                trail = self._trail(before, placed, step.trail, i)
                effects += [_overlay("trail", trail, True)] if trail else []
            if step.aura:
                effects.append(_overlay("aura", self._aura(placed, step.aura, i), True))
            if step.flash:
                effects.append(_overlay("flash", self._flash(placed, step.flash), False))
            if step.shot and not step.into and "aim_r" in placed.points:
                effects.append(_overlay("muzzle", self._muzzle(placed, step, i), False))
            if step.glow:
                effects.append(_overlay("energy", self._energy(
                    placed, step.glow, i, step.strike), False))
            elif self.element and step.phase == "active" and strike and STRONG.search(name):
                effects.append(_overlay("element", self._burning(placed, strike, i), False))
            canvas = _shrink(placed.image)
            if not step.into:  # a trail begins at the last key pose
                before = placed
            points = {k: (x / SOFT, y / SOFT) for k, (x, y) in placed.points.items()}
            hurt, hit = self._boxes(points, strike if step.phase == "active" else None)
            anchors = [("hand_r", "wrist_r"), ("hand_l", "wrist_l"), ("head", "nose"), ("chest", "neck")]
            if step.shot and hit and "aim_r" in points:  # the fire hurts; the bullet is the game's
                barrel, aim = _barrel(step)
                fire = tuple(a + 2.6 * step.shot * (b - a)
                             for a, b in zip(points[barrel], points[aim], strict=True))
                hit = self._box([points[barrel], (fire[0], fire[1])], 0.05)
                anchors += [("muzzle", barrel), ("aim", aim)]  # where it leaves, and a point ahead of it
            out.append(SpriteFrame(
                name=f"{name}_E_{i:02d}", image=canvas,
                pivot=(float(self.pivot[0]), float(self.pivot[1])), animation=name,
                direction="E", index=i, duration_ms=step.ms, loop=clip.loop, phase=step.phase,
                effects=effects, hurtbox=hurt, hitbox=hit, anchors={
                    anchor: Anchor(x=round(points[joint][0], 2), y=round(points[joint][1], 2))
                    for anchor, joint in anchors}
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


def _root(points: dict[str, tuple[float, float]], strand: follow.Strand) -> tuple[float, float]:
    if strand.root != "hips":
        return points[strand.root]
    (a, b), (c, d) = points["hip_r"], points["hip_l"]
    return (a + c) / 2, (b + d) / 2


def _shrink(image: Image.Image) -> Rgba:
    """A premultiplied drawing at the final size, with straight alpha."""
    small = image.reduce(SOFT)
    out = np.zeros((small.height, small.width, 4), np.uint8)
    box = small.getchannel("A").getbbox()
    if box:
        a = np.asarray(small.crop(box), dtype=np.float32)
        rgb = a[..., :3] * (255 / np.maximum(a[..., 3:], 1))
        part = out[box[1]:box[3], box[0]:box[2]]
        part[..., :3] = np.minimum(rgb + 0.5, 255)
        part[..., 3] = a[..., 3]
    return out


def _overlay(kind: str, layer: Image.Image, behind: bool) -> Overlay:
    """An effect cut to its own size."""
    box = layer.getchannel("A").getbbox() or (0, 0, SOFT, SOFT)
    left, top = box[0] // SOFT * SOFT, box[1] // SOFT * SOFT
    right, low = -(-box[2] // SOFT) * SOFT, -(-box[3] // SOFT) * SOFT
    layer = layer.crop((left, top, right, low))
    a = np.asarray(layer, dtype=np.float32).copy()
    a[..., :3] *= a[..., 3:] / 255
    small = _shrink(Image.fromarray((a + 0.5).astype(np.uint8)))
    x0, y0, x1, y1 = Image.fromarray(small).getchannel("A").getbbox() or (0, 0, 1, 1)
    return Overlay(kind, small[y0:y1, x0:x1].copy(), x0 + left // SOFT, y0 + top // SOFT, behind)
