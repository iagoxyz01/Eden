"""A cloak or a scarf behind a painted fighter.

Each is a strip of cloth that hangs from the neck. It falls by its own weight, lies on the floor when the
fighter is low and trails behind when the fighter moves, so every frame draws it again from the pose.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.domain.prompt import read_colors
from spriteforge.fighter.physique import plain
from spriteforge.pixel.color import parse_hex

_SASH = r"faixas?|headband|sash|belt"
BEATS = 8  # drawings of one wave of the cloth
# How hard the air pulls it back: 0 hangs, 1 is level with the neck, more than 1 rises.
_WIND = {
    "run": 0.85, "dash": 0.8, "lunge": 0.5, "walk": 0.16, "fierce_3": 0.45, "strong_2": 0.35,
    "spin": 0.75, "side_kick": 0.4, "high_kick": 0.3, "kick_flat": 0.4, "thai_knee": 0.4,
    "grap_shoot": 0.6, "jump_up": 0.05, "jump_top": 0.5, "jump_down": 1.25, "tuck": 0.9,
    "ball": 0.9, "air": 0.8, "dragon": 0.1, "fall_1": 1.1, "backdash": 0.0, "hit": 0.12,
}
_FLAT = ("lying", "fall_2", "fall_3")
_SCALE = 2  # drawn larger, then shrunk


# The folds: where they are across the cloth, half their width, and how dark.
_FOLDS = ((0.1, 0.07, 0.76), (0.33, 0.075, 0.76), (0.35, 0.03, 0.55), (0.6, 0.06, 0.76),
          (0.62, 0.024, 0.55), (0.86, 0.075, 0.76), (0.89, 0.03, 0.55))


def _tone(base: np.ndarray, light: float) -> tuple[int, int, int]:
    red, green, blue = (int(v) for v in base * light)
    return red, green, blue


@dataclass(frozen=True)
class Kind:
    label: str
    words: str
    long: float  # body heights
    wide: tuple[float, float]  # at the neck, and how much wider at the end
    lift: float  # the least wind it has
    wave: float
    band: float  # half the width of what goes around the neck


KINDS = {
    "capa": Kind("Capa", r"capas?|capes?|cloak|manto", 0.64, (0.10, 0.2), 0.0, 1.0, 0.02),
    "cachecol": Kind("Cachecol", r"cachec(?:ol|ois)|scarf|echarpe", 0.46, (0.034, 0.03), 0.5, 1.9,
                     0.028),
}


@dataclass(frozen=True)
class Cloth:
    kind: str
    colour: str

    @property
    def long(self) -> float:
        return KINDS[self.kind].long


def worn(prompt: str, usual: str) -> tuple[list[Cloth], str | None]:
    """The cloths that a text asks for, and the colour of the sash.

    They share a slot of the palette, so each colour is read with the other words out of the way.
    ``usual`` is the colour of one that has none of its own.
    """
    text = plain(prompt)
    slots = {**{name: kind.words for name, kind in KINDS.items()}, "faixa": _SASH}

    def colour(name: str) -> str | None:
        alone = text
        for other, words in slots.items():
            alone = re.sub(rf"\b(?:{words})\b", "capa" if other == name else "escudo", alone)
        return read_colors(alone)[0].get("cape")

    out = [Cloth(name, colour(name) or usual) for name, kind in KINDS.items()
           if re.search(rf"\b(?:{kind.words})\b", text)
           and not re.search(rf"\b(?:sem|without|no) (?:\w+ )?(?:{kind.words})\b", text)]
    return out, colour("faixa") if out else None


def apart(sash: str, cloth: str) -> str:
    """The colour of a sash that nobody chose: never the one of the clothes, or it would not be seen."""
    one, two = np.array(parse_hex(sash), float), np.array(parse_hex(cloth), float)
    if np.abs(one - two).max() > 48:
        return sash
    return "#2b2830" if two.max() > 110 else "#c8963a"


def wind_of(pose: str) -> float:
    names = sorted((k for k in _WIND if pose.startswith(k)), key=len)
    return _WIND[names[-1]] if names else 0.06


def lies(pose: str) -> bool:
    return pose.startswith(_FLAT)


def draw(
    size: tuple[int, int], ground: tuple[float, float], scale: float, joints: dict[str, np.ndarray],
    wind: float, flat: bool, beat: int, cloth: Cloth,
) -> Image.Image:
    """The cloth alone, on a canvas of ``size``."""
    kind, colour = KINDS[cloth.kind], cloth.colour
    wind = max(wind, kind.lift)
    hips = (joints["hip_r"][:2] + joints["hip_l"][:2]) / 2
    neck = joints["neck"][:2]
    spine = (neck - hips) / max(float(np.hypot(*(neck - hips))), 1e-6)
    behind = np.array([-spine[1], spine[0]])
    time = 2 * math.pi * beat / BEATS
    rows, cols = 26, 10
    points = np.zeros((rows + 1, cols + 1, 2))
    lines = np.zeros((rows + 1, 2 * len(_FOLDS), 2))
    at = neck + behind * 0.02 - spine * 0.01
    for i in range(rows + 1):
        t = i / rows
        wave = math.sin(time - 2.6 * t) * t * (6 + 9 * min(wind, 1)) * kind.wave
        if flat:
            angle, wide = -14 + 14 * t, min(0.08 + 0.05 * t, kind.wide[0] + kind.wide[1])
        else:
            angle = -100 - 34 * wind - (10 + 62 * wind) * t ** 0.8 + wave
            wide = kind.wide[0] + kind.wide[1] * t ** 0.8 * (1 - 0.25 * min(wind, 1))
            if angle > -180:  # the rest of it lies on the floor, behind
                low = float(np.clip(1 - (at[1] - 0.03) / 0.16, 0, 1))
                angle += (-180 - angle) * low
                wide *= 1 - 0.5 * low
        down = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
        back = np.array([down[1], -down[0]])

        def place(u: float, t: float = t, at: np.ndarray = at, back: np.ndarray = back,
                  down: np.ndarray = down, wide: float = wide) -> np.ndarray:
            hem = 0.012 * (kind.wide[1] / 0.2) * math.sin(u * 9 + time) * t ** 3
            spot: np.ndarray = at + back * (u - 0.42) * wide + down * hem
            return spot

        points[i] = [place(j / cols) for j in range(cols + 1)]
        for k, (middle, half, _) in enumerate(_FOLDS):
            bend = 0.035 * math.sin(3.2 * t + 5 * middle + 0.6 * math.sin(time - 2.6 * t))
            open_ = half * min(1.0, 0.25 + 1.3 * t)
            lines[i, 2 * k:2 * k + 2] = [place(middle + bend - open_), place(middle + bend + open_)]
        at = at + down * kind.long / rows
    floor = 0.0 if not flat else -0.01
    points[..., 1] = np.maximum(points[..., 1], floor)
    lines[..., 1] = np.maximum(lines[..., 1], floor)
    around = np.concatenate([points[:, 0], points[-1, 1:-1], points[::-1, -1], points[0, -2:0:-1]])

    def pixel(world: np.ndarray) -> np.ndarray:
        return np.stack([(ground[0] + world[..., 0] * scale) * _SCALE,
                         (ground[1] - world[..., 1] * scale) * _SCALE], -1)

    rim = pixel(around)
    left, top = (math.floor(v) - 8 for v in rim.min(0))
    box = (math.ceil(rim[:, 0].max()) - left + 8, math.ceil(rim[:, 1].max()) - top + 8)
    base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], float)
    picture = Image.new("RGB", box, _tone(base, 1))
    mask = Image.new("L", box)
    paint = ImageDraw.Draw(picture)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in rim - (left, top)], fill=255)
    spots = pixel(lines) - (left, top)
    for k, (_, _, tone) in enumerate(_FOLDS):
        outline = np.concatenate([spots[:, 2 * k], spots[::-1, 2 * k + 1]])
        paint.polygon([tuple(p) for p in outline], fill=_tone(base, tone))
    solid = mask.filter(ImageFilter.MaxFilter(3))
    inner = solid.filter(ImageFilter.MinFilter(7))
    ink = Image.new("RGB", box, _tone(base, 0.16))
    picture = Image.composite(picture, ink, inner)
    picture.putalpha(solid)
    # an even start, so that shrinking keeps the pixels where they belong
    odd = (left % _SCALE, top % _SCALE)
    room = Image.new("RGBA", (box[0] + odd[0] + 1, box[1] + odd[1] + 1), (*_tone(base, 0.16), 0))
    room.paste(picture, odd)
    small = room.resize((room.width // _SCALE, room.height // _SCALE), Image.Resampling.BOX,
                        (0, 0, room.width // _SCALE * _SCALE, room.height // _SCALE * _SCALE))
    out = Image.new("RGBA", size)
    out.paste(small, ((left - odd[0]) // _SCALE, (top - odd[1]) // _SCALE))
    return out


def collar(image: Image.Image, torso: np.ndarray, ground: tuple[float, float], scale: float,
           joints: dict[str, np.ndarray], cloth: Cloth) -> None:
    """The edge of the cloak over the shoulders, only where the chest is what one sees."""
    half, colour = KINDS[cloth.kind].band, cloth.colour
    hips = (joints["hip_r"][:2] + joints["hip_l"][:2]) / 2
    neck = joints["neck"][:2]
    spine = (neck - hips) / max(float(np.hypot(*(neck - hips))), 1e-6)
    ahead = np.array([spine[1], -spine[0]])
    h, w = torso.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y = (x - ground[0]) / scale - neck[0], (ground[1] - y) / scale - neck[1]
    along, across = x * ahead[0] + y * ahead[1], x * spine[0] + y * spine[1]
    middle = -0.008 - 1.8 * along ** 2 - 0.3 * np.maximum(along, 0)
    band = (np.abs(across - middle) < half) & (np.abs(along) < 0.15) & torso
    line = band & (np.abs(across - middle) > half - 2.2 / scale)
    pixels = np.asarray(image).copy()
    base = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], float)
    pixels[band, :3] = (base * 0.92).astype(np.uint8)
    pixels[band & (across < middle - 0.006), :3] = (base * 0.72).astype(np.uint8)
    pixels[line, :3] = (base * 0.16).astype(np.uint8)
    image.paste(Image.fromarray(pixels))
