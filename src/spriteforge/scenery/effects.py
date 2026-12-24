"""Cel-shaded effects as frame sequences: hard tones, dark rims and a soft glow, like the fighters.

Every effect is drawn from shapes in a square of -1 to 1 (y down) at a larger scale and then
reduced. The tones run from the rim to the core, so any effect takes any element or colour.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.domain.prompt import normalise, read_colors
from spriteforge.fighter.talents import ELEMENTS
from spriteforge.pixel.color import parse_hex, ramp
from spriteforge.render.noise import periodic_noise
from spriteforge.storage.images import Rgba

Tone = tuple[int, int, int]
Points = list[tuple[float, float]]
SMOKE = ("#3c3848", "#77727f", "#b4afb8", "#ebe7ea")
DUST = ("#6b5238", "#a98a62", "#d8bf95", "#f6ead0")
FLAME = ELEMENTS["fogo"].tones


@dataclass(frozen=True)
class Effect:
    name: str
    words: str
    tones: tuple[str, ...]
    loop: bool
    frames: int = 12
    duration: int = 60  # milliseconds per frame
    glow: float = 0.55


# The order matters: the first one whose words are in the text is drawn.
EFFECTS: tuple[Effect, ...] = (
    Effect("muzzle_flash", r"clarao|disparo de arma|fogo do cano|muzzle", FLAME, False, 5, 40),
    Effect("explosion", r"explos|explod|\bboom|detona", FLAME, False, 14, 60),
    Effect(
        "beam",
        r"\blaser|raio laser|feixe|\bbeam|kamehameha|rajada continua",
        ELEMENTS["raio"].tones,
        True,
        8,
    ),
    Effect(
        "tornado",
        r"tornado|furacao|redemoinho|ciclone|whirlwind|hurricane",
        ELEMENTS["vento"].tones,
        True,
    ),
    Effect(
        "portal",
        r"\bportal|teletransport|teleport|buraco negro|black hole",
        ELEMENTS["sombra"].tones,
        True,
    ),
    Effect(
        "shield",
        r"barreira|escudo (?:magico|de energia|de forca)|campo de forca|cupula|force ?field|"
        r"barrier|bolha protetora",
        ELEMENTS["raio"].tones,
        True,
    ),
    Effect(
        "ice_spikes",
        r"(?:estacas?|espinhos?|lancas?|cristais) de gelo|ice (?:spikes?|shards?)",
        ELEMENTS["gelo"].tones,
        False,
        12,
    ),
    Effect(
        "rock_spikes",
        r"(?:estacas?|espinhos?|lancas?) de (?:pedra|terra|rocha)|terremoto|earthquake|"
        r"rock spikes?",
        ELEMENTS["terra"].tones,
        False,
        12,
        glow=0,
    ),
    Effect(
        "splash",
        r"respingo|splash|jato d.agua|onda d.agua|mergulho|\bgota",
        ELEMENTS["agua"].tones,
        False,
        12,
        glow=0.15,
    ),
    Effect(
        "projectile",
        r"projetil|projeteis|\btiros?\b|\bbalas?\b|hadouken|fireball|bullet|projectile|"
        r"\bbola de|\besfera|energy ball",
        ("#a8481a", "#f08a2c", "#ffd05a", "#fffbe0"),
        True,
        8,
    ),
    Effect("aura", r"\baura|carregar|power.?up|transforma", ELEMENTS["luz"].tones, True, 10),
    Effect("block", r"bloqueio|defesa|\bblock|\bguard|\bparry", ELEMENTS["raio"].tones, False, 8, 45),
    Effect("dust", r"poeira|\bdust|derrapa|areia", DUST, False, 10, glow=0),
    Effect("smoke", r"fumaca|smoke|nevoa|\bpoof|vapor", SMOKE, False, 12, glow=0),
    Effect(
        "lightning",
        r"\braio|relampago|eletric|lightning|electric|thunder|trovao",
        ELEMENTS["raio"].tones,
        True,
        8,
        50,
        0.8,
    ),
    Effect(
        "slash",
        r"\bcorte|golpe|slash|\bgarra|arranhao",
        ("#3c78c8", "#8fd0ff", "#dff4ff", "#ffffff"),
        False,
        8,
        40,
    ),
    Effect(
        "heal",
        r"\bcura|\bheal|bencao|\bbuff|regenera",
        ("#1f8f4a", "#57d47a", "#b8f7b0", "#ffffff"),
        True,
        12,
    ),
    Effect(
        "level_up", r"subir de nivel|subiu de nivel|level.?up|evolucao", ELEMENTS["luz"].tones, False, 14
    ),
    Effect(
        "sparkle",
        r"brilho|estrelinha|cintila|sparkle|glitter|\bcoleta|pickup",
        ELEMENTS["luz"].tones,
        True,
        10,
    ),
    Effect(
        "impact",
        r"impacto|\bhit\b|impact|faisca|spark|pancada",
        ("#c2541a", "#ffb02e", "#ffe98a", "#ffffff"),
        False,
        7,
        45,
    ),
    Effect("fire", r"\bfogo|chama|\bfire|flame|labareda|incendio|fogueira", FLAME, True, 12),
    Effect(
        "magic",
        r"magi[ac]|magico|magic|arcan|feitico|spell|energia|energy|\brunas?\b|selo|invoca",
        ("#4b1f9c", "#9a5cf0", "#d9b3ff", "#ffffff"),
        True,
        12,
    ),
)


def find(prompt: str) -> tuple[Effect | None, tuple[str, ...]]:
    """The effect that a text names, and its tones: from a colour, an element or its own."""
    text = normalise(prompt)
    effect = next((e for e in EFFECTS if re.search(e.words, text)), None)
    bound, free = read_colors(prompt)
    colour = free or next(iter(bound.values()), None)
    element = next(
        (
            e
            for e in ELEMENTS.values()
            if re.search(rf"\b(?:{e.sure}{'|' + e.loose if e.loose else ''})\b", text)
        ),
        None,
    )
    if colour:
        return effect, tones_of(colour)
    if element and effect and effect.name not in ("dust", "beam"):
        return effect, element.tones
    return effect, effect.tones if effect else ()


def tones_of(colour: str) -> tuple[str, ...]:
    dark, _, body, light = ramp(colour, 4, 1.5)
    return dark, body, light, "#ffffff"


class Sheet:
    """A drawing surface in effect units. ``scale`` is how many pixels one unit has."""

    def __init__(self, width: int, height: int, tones: tuple[str, ...], zoom: int) -> None:
        self.size = (width * zoom, height * zoom)
        self.scale = min(self.size) / 2 * 0.92  # room for the glow
        self.centre = (self.size[0] / 2, self.size[1] / 2)
        self.image = Image.new("RGBA", self.size)
        self.pen = ImageDraw.Draw(self.image)
        self.rim, self.body, self.light, self.core = (parse_hex(t) for t in tones)
        self.tones = [self.rim, self.body, self.light, self.core]

    def at(self, x: float, y: float) -> tuple[float, float]:
        return self.centre[0] + x * self.scale, self.centre[1] + y * self.scale

    def poly(self, points: Points, tone: Tone, alpha: int = 255) -> None:
        if len(points) > 2:
            self.pen.polygon([self.at(*p) for p in points], fill=(*tone, alpha))

    def disc(self, x: float, y: float, r: float, tone: Tone, alpha: int = 255, flat: float = 1) -> None:
        if r * self.scale < 0.5:
            return
        px, py = self.at(x, y)
        rx, ry = r * self.scale, r * self.scale * flat
        self.pen.ellipse([px - rx, py - ry, px + rx, py + ry], fill=(*tone, alpha))

    def ring(
        self,
        x: float,
        y: float,
        r: float,
        wide: float,
        tone: Tone,
        flat: float = 1,
        alpha: int = 255,
        start: float = 0,
        stop: float = 360,
    ) -> None:
        if r <= 0 or wide * self.scale < 0.5:
            return
        steps = 64
        turn = np.radians(np.linspace(start, stop, steps))
        inner = max(r - wide, 0)
        outer = [(x + r * math.cos(a), y + r * flat * math.sin(a)) for a in turn]
        back = [(x + inner * math.cos(a), y + inner * flat * math.sin(a)) for a in turn[::-1]]
        self.poly(outer + back, tone, alpha)

    def streak(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
        wide: float,
        tone: Tone,
        alpha: int = 255,
        middle: float = 0.35,
    ) -> None:
        """A line that is pointed at both ends, widest at ``middle``."""
        dx, dy = b[0] - a[0], b[1] - a[1]
        long = math.hypot(dx, dy) or 1e-6
        nx, ny = -dy / long * wide / 2, dx / long * wide / 2
        mx, my = a[0] + dx * middle, a[1] + dy * middle
        self.poly([a, (mx + nx, my + ny), b, (mx - nx, my - ny)], tone, alpha)

    def star(
        self,
        x: float,
        y: float,
        r: float,
        tone: Tone,
        points: int = 4,
        waist: float = 0.16,
        turn: float = 0,
    ) -> None:
        self.poly(
            [
                (
                    x + r * (1 if i % 2 == 0 else waist) * math.sin(turn + i * math.pi / points),
                    y - r * (1 if i % 2 == 0 else waist) * math.cos(turn + i * math.pi / points),
                )
                for i in range(points * 2)
            ],
            tone,
        )

    def field(
        self, heat: NDArray[np.float64], steps: tuple[float, ...] = (0.12, 0.34, 0.6, 0.85)
    ) -> None:
        """Flat tones where a field of -inf to 1 passes each step."""
        level = np.digitize(heat, steps)
        table = np.array([(0, 0, 0), *self.tones], dtype=np.uint8)
        out = np.zeros((*heat.shape, 4), dtype=np.uint8)
        out[..., :3] = table[level]
        out[..., 3] = np.where(level > 0, 255, 0)
        self.image.alpha_composite(Image.fromarray(out).resize(self.size, Image.Resampling.BICUBIC))
        self.pen = ImageDraw.Draw(self.image)

    def grid(self, shrink: int = 2) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        w, h = self.size[0] // shrink, self.size[1] // shrink
        x = ((np.arange(w) + 0.5) * shrink - self.centre[0]) / self.scale
        y = ((np.arange(h) + 0.5) * shrink - self.centre[1]) / self.scale
        gx, gy = np.meshgrid(x, y)
        return gx, gy

    def puffs(
        self,
        balls: list[tuple[float, float, float]],
        tones: list[Tone],
        light: tuple[float, float] = (-0.35, -0.5),
    ) -> None:
        """Round billows, each with a lit side, inside one dark rim."""
        line = 0.022
        for x, y, r in balls:
            self.disc(x, y, r + line, tones[0])
        for x, y, r in balls:
            self.disc(x, y, r, tones[1])
        for level, (share, shift) in enumerate(((0.78, 0.20), (0.46, 0.42)), 2):
            for x, y, r in balls:
                self.disc(x + light[0] * r * shift, y + light[1] * r * shift, r * share, tones[level])

    def done(self, glow: float, zoom: int) -> Rgba:
        image = self.image
        if glow > 0:
            small = image.resize((max(1, image.width // 4), max(1, image.height // 4)))
            pad = small.getchannel("A").filter(ImageFilter.GaussianBlur(self.scale / 4 * 0.11))
            halo = Image.new("RGBA", small.size, (*self.body, 0))
            halo.putalpha(pad.point(lambda v: round(v * glow)))
            halo = halo.resize(image.size, Image.Resampling.BILINEAR)
            halo.alpha_composite(image)
            image = halo
        made: Rgba = np.asarray(
            image.resize((image.width // zoom, image.height // zoom), Image.Resampling.BOX)
        ).copy()
        made[made[..., 3] < 6] = 0
        return made


Draw = Callable[[Sheet, float, int, np.random.Generator], None]


def _ease(u: float, power: float = 2.4) -> float:
    return float(1 - (1 - min(max(u, 0), 1)) ** power)


def _flow(
    shape: tuple[int, int],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    u: float,
    seed: int,
    tall: float = 0.55,
) -> NDArray[np.float64]:
    """Noise that climbs exactly one tile per loop, so that the last frame meets the first."""
    rng = np.random.default_rng(seed)
    n = 128
    coarse, fine = periodic_noise(n, n, 5, 5, rng), periodic_noise(n, n, 11, 11, rng)

    def look(noise: NDArray[np.float64], turns: int) -> NDArray[np.float64]:
        rows = ((y * tall / 2 + u * turns) % 1 * n).astype(int) % n
        cols = ((x / 2) % 1 * n).astype(int) % n
        return np.asarray(noise[rows, cols])

    return look(coarse, 1) * 0.65 + look(fine, 2) * 0.35


def _fire(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    x, y = s.grid()
    seed = int(rng.integers(1 << 30))
    noise = _flow(x.shape, x, y, u, seed)
    up = np.clip((0.92 - y) / 1.8, 0, 1.2)  # 0 at the foot, 1 at the tip
    sway = 0.10 * np.sin(2 * math.pi * (u + up * 0.9)) * up
    wide = 0.60 * np.clip(up * 9, 0, 1) ** 0.5 * np.clip(1.04 - up, 0, 1) ** 0.75 + 1e-3
    heat = 1.12 - np.abs(x + sway) / wide * 0.95 - up * 0.42 + (noise - 0.52) * (0.8 + 1.9 * up)
    s.field(np.where((y > 0.93) | (up > 1.03), -1, heat))
    for _ in range(7):
        t = (u + rng.random()) % 1
        px, r = rng.uniform(-0.45, 0.45), rng.uniform(0.018, 0.04) * (1 - t)
        s.star(px + 0.08 * math.sin(7 * t + px * 9), 0.2 - 1.1 * t, r * 1.8, s.light, 2, 0.5)


def _aura(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    x, y = s.grid()
    noise = _flow(x.shape, x, y, u, int(rng.integers(1 << 30)), 0.4)
    up = np.clip((0.95 - y) / 1.9, 0, 1)
    edge = 0.72 * np.clip(up * 6, 0, 1) ** 0.4 * np.clip(1.02 - up, 0, 1) ** 0.42 + 1e-3
    side = np.abs(x) / edge
    heat = 1.05 - np.abs(side - 0.86) * 3.4 + (noise - 0.5) * 1.9 - 0.25 * up
    s.field(
        np.where((side > 1.25) | (y > 0.95) | (y < -0.93), -1, heat - 3 * np.clip(up - 0.85, 0, 1)),
        (0.3, 0.5, 0.78, 1.05),
    )
    for _ in range(9):
        t = (u + rng.random()) % 1
        px = rng.uniform(-0.62, 0.62)
        s.streak((px, 0.85 - 1.5 * t), (px, 0.55 - 1.5 * t), 0.03 * math.sin(math.pi * t), s.core)


def _projectile(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    x, y = s.grid()
    noise = _flow(x.shape, y, x, -u, int(rng.integers(1 << 30)), 0.5)  # runs to the left
    back = np.clip((0.42 - x) / 1.35, 0, 1)
    wide = 0.36 * (1 - back) ** 0.7 + 1e-3
    tail = 1.0 - np.abs(y + 0.05 * np.sin(6 * x + 2 * math.pi * u)) / wide * 0.8 - 0.55 * back
    tail += (noise - 0.5) * (0.5 + 1.9 * back)
    ball = 1.32 - np.hypot(x - 0.42, y) / (0.42 + 0.02 * math.sin(2 * math.pi * u)) * 1.18
    s.field(np.maximum(np.where((x < 0.42) & (back < 1), tail, -1), ball))
    for k in range(2):
        a = 360 * u + 180 * k
        s.ring(0.42, 0, 0.27, 0.035, s.core, start=a, stop=a + 100)
    for _ in range(6):
        t = (u + rng.random()) % 1
        py = rng.uniform(-0.3, 0.3)
        s.streak((0.3 - 1.1 * t, py * (1 + t)), (0.02 - 1.1 * t, py * (1 + t)), 0.035 * (1 - t), s.light)


def _explosion(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    grow = _ease(u * 1.35, 3)
    smoke = [parse_hex(t) for t in SMOKE]
    if u < 0.16:  # the flash comes first
        s.star(0, 0, 0.55 + 2.4 * u, s.light, 9, 0.42, 0.2)
        s.star(0, 0, 0.38 + 1.8 * u, s.core, 9, 0.45, 0.2)
        return
    count = 26
    turn = rng.uniform(0, 2 * math.pi, count)
    far, big = np.sqrt(rng.random(count)), rng.uniform(0.17, 0.30, count)
    late = rng.random(count) * 0.22
    order = np.argsort(np.sin(turn) * far)
    cool = np.clip((u - 0.34) / 0.4, 0, 1)
    tones = [
        tuple(int(a + (b - a) * cool) for a, b in zip(hot, cold, strict=True))
        for hot, cold in zip(s.tones, smoke, strict=True)
    ]
    balls = []
    for k in order:
        fade = np.clip((u - 0.52 - late[k]) / 0.27, 0, 1)
        r = big[k] * (0.55 + 0.65 * grow) * (1 - fade)
        if r > 0.02:
            balls.append(
                (
                    far[k] * math.cos(turn[k]) * 0.62 * grow,
                    far[k] * math.sin(turn[k]) * 0.55 * grow - 0.28 * u * u,
                    r,
                )
            )
    if balls:  # the cloud stays around the middle
        off = np.average([b[:2] for b in balls], 0, [b[2] for b in balls]) * (1 - cool)
        balls = [(bx - off[0], by - off[1], r) for bx, by, r in balls]
    if u < 0.55:
        s.ring(0, 0.05, 0.98 * _ease(u * 1.7), 0.07 * (0.55 - u) / 0.4, s.light, 0.95)
    s.puffs(balls, tones)  # type: ignore[arg-type]
    if u < 0.62:  # fire is still inside
        inner = [(bx * 0.72, by * 0.72, r * (0.92 - 1.25 * (u - 0.16))) for bx, by, r in balls[::2]]
        inner = [b for b in inner if b[2] > 0.02]
        for tone, share in ((s.body, 1.0), (s.light, 0.72), (s.core, 0.42)):
            for bx, by, r in inner:
                s.disc(bx, by, r * share, tone)
    for k in range(11):
        a, reach = rng.uniform(0, 2 * math.pi), rng.uniform(0.75, 1.0)
        t = _ease(u * 1.25)
        cx, cy = math.cos(a) * reach * t, math.sin(a) * reach * t + 0.35 * u * u
        if u < 0.8:
            wide = 0.05 * (1 - u)
            s.streak((cx, cy), (cx * 0.74, cy * 0.74), wide, s.light if k % 2 else s.body, middle=0.2)


def _smoke(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    balls = []
    for _ in range(13):
        a, far, late = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()), rng.random() * 0.25
        fade = np.clip((u - 0.42 - late) / 0.35, 0, 1)
        r = rng.uniform(0.16, 0.30) * (0.45 + 0.75 * _ease(u * 1.4)) * (1 - fade)
        if r > 0.015:
            grow = _ease(u * 1.2)
            balls.append(
                (
                    math.cos(a) * far * 0.52 * (0.35 + grow),
                    math.sin(a) * far * 0.36 * (0.35 + grow) + 0.28 - 0.62 * u,
                    r,
                )
            )
    s.puffs(sorted(balls, key=lambda b: b[1]), s.tones)


def _dust(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    balls = []
    for side in (-1, 1):
        for _ in range(7):
            late = rng.random() * 0.25
            fade = np.clip((u - 0.35 - late) / 0.4, 0, 1)
            r = rng.uniform(0.09, 0.2) * (0.5 + 0.7 * _ease(u * 1.5)) * (1 - fade)
            far = rng.uniform(0.1, 0.78) * _ease(u * 1.3)
            if r > 0.012:
                balls.append((side * far, 0.80 - r - 0.32 * u * rng.random(), r))
    s.puffs(balls, s.tones)


def _impact(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    turn = rng.uniform(0, 1)
    if u < 0.6:
        size = 0.35 + 0.62 * _ease(u * 2)
        thin = 0.40 - 0.42 * u
        for tone, share in ((s.rim, 1.0), (s.body, 0.92), (s.light, 0.74), (s.core, 0.52)):
            s.star(0, 0, size * share, tone, 8, thin * (1.1 - 0.2 * share), turn)
            s.star(0, 0, size * share * 0.72, tone, 8, 0.5, turn + 0.35)
    s.ring(0, 0, 0.95 * _ease(u * 1.5), 0.10 * (1 - u), s.light)
    for _ in range(12):
        a, reach = rng.uniform(0, 2 * math.pi), rng.uniform(0.6, 0.98)
        t = _ease(u + 0.12)
        s.streak(
            (math.cos(a) * reach * t, math.sin(a) * reach * t),
            (math.cos(a) * reach * t * 0.6, math.sin(a) * reach * t * 0.6),
            0.05 * (1.05 - u),
            s.light,
        )


def _block(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    grow, thin = 0.5 + 0.42 * _ease(u * 1.6), 1 - u
    for wide, tone in ((0.20, s.rim), (0.15, s.body), (0.09, s.light), (0.04, s.core)):
        turn = np.linspace(-1.15, 1.15, 40)
        outer = [(-0.42 + grow * 1.15 * math.cos(a), grow * math.sin(a)) for a in turn]
        inner = [
            (
                -0.42 + (grow * 1.15 - wide * thin * math.cos(a * 1.3)) * math.cos(a),
                (grow - wide * thin * 0.3) * math.sin(a),
            )
            for a in turn[::-1]
        ]
        s.poly(outer + inner, tone)
    if u < 0.5:
        s.star(0.22, 0, 0.42 * (1 - u), s.light, 4, 0.14, 0.3)
        s.star(0.22, 0, 0.28 * (1 - u), s.core, 4, 0.2, 0.3)
    for _ in range(9):
        a = rng.uniform(-1.1, 1.1)
        r = 0.3 + 0.65 * _ease(u + 0.1) * rng.uniform(0.7, 1.1)
        s.streak(
            (r * math.cos(a), r * math.sin(a)),
            (r * 0.7 * math.cos(a), r * 0.7 * math.sin(a)),
            0.04 * thin,
            s.light,
        )


def _slash(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    head = -2.6 + 3.9 * _ease(u * 1.7, 2)
    tail = -2.6 + 3.9 * np.clip(u * 1.5 - 0.42, 0, 1) ** 0.9
    if head - tail < 0.05:
        return
    for tone, wide, trim in (
        (s.rim, 0.36, 0.0),
        (s.body, 0.32, 0.03),
        (s.light, 0.23, 0.08),
        (s.core, 0.12, 0.14),
    ):
        turn = np.linspace(tail + trim, head - trim * 0.3, 48)
        share = np.linspace(0, 1, 48)
        thick = wide * np.sin(math.pi * share**1.6) * (1.05 - 0.55 * u)
        outer = [(0.93 * math.cos(a), 0.93 * math.sin(a) * 0.86) for a in turn]
        inner = [
            ((0.93 - t) * math.cos(a), (0.93 - t) * math.sin(a) * 0.86)
            for a, t in zip(turn[::-1], thick[::-1], strict=True)
        ]
        s.poly(outer + inner, tone)
    for k in range(3):  # speed lines inside the arc
        r = 0.62 - 0.12 * k
        s.ring(
            0,
            0,
            r,
            0.016,
            s.light,
            0.86,
            200,
            math.degrees(tail + 0.5 + 0.2 * k),
            math.degrees(max(head - 0.35 * k, tail + 0.5)),
        )
    for _ in range(8):
        a = tail + (head - tail) * rng.random()
        r = 0.93 + 0.12 * u * rng.random()
        s.star(r * math.cos(a), r * math.sin(a) * 0.86, 0.06 * (1.1 - u), s.core, 4, 0.25)


def _zigzag(
    rng: np.random.Generator,
    a: tuple[float, float],
    b: tuple[float, float],
    rough: float,
    depth: int = 5,
) -> Points:
    points = [np.array(a, float), np.array(b, float)]
    for _ in range(depth):
        more = [points[0]]
        for p, q in pairwise(points):
            way = q - p
            shift = rng.normal(0, rough) * np.array([-way[1], way[0]])
            more += [(p + q) / 2 + shift, q]
        points = more
    return [(float(p[0]), float(p[1])) for p in points]


def _bolt(s: Sheet, path: Points, wide: float) -> None:
    for tone, share in ((s.rim, 1.0), (s.body, 0.72), (s.light, 0.46), (s.core, 0.24)):
        n = len(path)
        left, right = [], []
        for k, (x, y) in enumerate(path):
            ax, ay = path[max(k - 1, 0)]
            bx, by = path[min(k + 1, n - 1)]
            long = math.hypot(bx - ax, by - ay) or 1e-6
            r = wide * share * (1 - 0.8 * k / (n - 1))
            nx, ny = -(by - ay) / long * r, (bx - ax) / long * r
            left.append((x + nx, y + ny))
            right.append((x - nx, y - ny))
        s.poly(left + right[::-1], tone)


def _lightning(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    beat = np.random.default_rng([int(rng.integers(1 << 30)), i // 2])
    power = (1.0, 0.7, 0.95, 0.5)[i % 4]
    path = _zigzag(beat, (beat.uniform(-0.25, 0.25), -1.2), (0, 0.86), 0.13)
    for _ in range(4):
        k = int(beat.integers(5, len(path) - 6))
        x, y = path[k]
        side = beat.choice([-1, 1])
        _bolt(
            s,
            _zigzag(
                beat, (x, y), (x + side * beat.uniform(0.25, 0.55), y + beat.uniform(0.2, 0.5)), 0.15, 4
            ),
            0.030 * power,
        )
    _bolt(s, path, 0.075 * power)
    s.star(0, 0.86, 0.34 * power, s.light, 6, 0.3, beat.random())
    s.star(0, 0.86, 0.22 * power, s.core, 6, 0.35, beat.random())
    for _ in range(6):
        a = beat.uniform(math.pi, 2 * math.pi)
        s.streak(
            (math.cos(a) * 0.5, 0.86 + math.sin(a) * 0.35),
            (math.cos(a) * 0.25, 0.86 + math.sin(a) * 0.17),
            0.035,
            s.light,
        )


def _heal(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    for k in range(2):
        t = (u + k / 2) % 1
        s.ring(0, 0.72, 0.30 + 0.55 * t, 0.07 * (1 - t), s.body, 0.32)
    s.ring(0, 0.72, 0.74, 0.05, s.light, 0.32)
    for _ in range(8):
        t = (u + rng.random()) % 1
        x, size = rng.uniform(-0.62, 0.62), rng.uniform(0.08, 0.15) * math.sin(math.pi * t) ** 0.6
        y = 0.7 - 1.45 * t
        for tone, grow in ((s.rim, 1.25), (s.body, 1.0), (s.core, 0.6)):
            a, b = size * grow, size * (0.36 * grow + 0.05)
            s.poly([(x - a, y - b), (x + a, y - b), (x + a, y + b), (x - a, y + b)], tone)
            s.poly([(x - b, y - a), (x + b, y - a), (x + b, y + a), (x - b, y + a)], tone)
    _twinkle(s, u, rng, 8)


def _twinkle(s: Sheet, u: float, rng: np.random.Generator, count: int, spread: float = 0.8) -> None:
    for _ in range(count):
        t = (u + rng.random()) % 1
        x, y = rng.uniform(-spread, spread, 2)
        r = rng.uniform(0.06, 0.16) * math.sin(math.pi * t)
        s.star(x, y, r, s.light, 4, 0.18)
        s.star(x, y, r * 0.6, s.core, 4, 0.25)


def _sparkle(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    for _ in range(9):
        t = (u + rng.random()) % 1
        a, far = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.72)
        r = rng.uniform(0.14, 0.34) * math.sin(math.pi * t)
        x, y = far * math.cos(a), far * math.sin(a) - 0.12 * t
        for tone, share in ((s.body, 1.0), (s.light, 0.8), (s.core, 0.5)):
            s.star(x, y, r * share, tone, 4, 0.16)


def _level_up(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    fade = 1 - np.clip((u - 0.6) / 0.4, 0, 1)
    tall = _ease(u * 2.2)
    for tone, wide, alpha in ((s.body, 0.52, 110), (s.light, 0.40, 150), (s.core, 0.24, 190)):
        wide *= fade
        s.poly(
            [
                (-wide, 0.8),
                (wide, 0.8),
                (wide * 0.86, 0.8 - 1.75 * tall),
                (-wide * 0.86, 0.8 - 1.75 * tall),
            ],
            tone,
            alpha,
        )
    s.ring(0, 0.8, 0.3 + 0.65 * _ease(u * 1.3), 0.09 * (1 - u), s.light, 0.28)
    for _ in range(14):
        t = u * 1.2 - rng.random() * 0.35
        x = rng.uniform(-0.6, 0.6)
        if 0 < t < 1:
            s.streak((x, 0.75 - 1.6 * t), (x, 1.05 - 1.6 * t), 0.04 * (1 - t), s.core)
    _twinkle(s, u, rng, 7)


def _magic(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    turn = 2 * math.pi * u / 6
    for tone, extra in ((s.rim, 0.022), (s.body, 0.0)):
        s.ring(0, 0, 0.92 + extra, 0.05 + 2 * extra, tone)
        s.ring(0, 0, 0.70 + extra, 0.03 + 2 * extra, tone)
        s.ring(0, 0, 0.30 + extra, 0.03 + 2 * extra, tone)
    for side in (0, 1):  # two triangles
        corner = [
            (
                0.68 * math.cos(turn + side * math.pi + k * 2 * math.pi / 3),
                0.68 * math.sin(turn + side * math.pi + k * 2 * math.pi / 3),
            )
            for k in range(3)
        ]
        for a, b in zip(corner, corner[1:] + corner[:1], strict=True):
            s.streak(a, b, 0.035, s.light, middle=0.5)
    marks = [rng.integers(0, 2, 6) for _ in range(12)]
    for k, bits in enumerate(marks):  # made-up runes between the rings
        way = -turn + k * math.pi / 6
        ux, uy = math.cos(way), math.sin(way)
        for j, on in enumerate(bits):
            across, along = (j % 2 - 0.5) * 0.09, 0.755 + (j // 2) * 0.035
            if on:
                p = (ux * along - uy * across, uy * along + ux * across)
                q = (ux * (along + 0.05) + uy * across * 0.4, uy * (along + 0.05) - ux * across * 0.4)
                s.streak(p, q, 0.03, s.core, middle=0.5)
    for k in range(6):
        way = turn + k * math.pi / 3
        s.disc(0.70 * math.cos(way), 0.70 * math.sin(way), 0.055, s.light)
        s.disc(0.70 * math.cos(way), 0.70 * math.sin(way), 0.03, s.core)
    beat = 0.5 + 0.5 * math.sin(2 * math.pi * u)
    s.star(0, 0, 0.26 + 0.05 * beat, s.light, 4, 0.2)
    s.star(0, 0, 0.17 + 0.04 * beat, s.core, 4, 0.25)
    _twinkle(s, u, rng, 8, 0.7)


def _portal(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    x, y = s.grid()
    x = x / 0.72
    r, a = np.hypot(x, y), np.arctan2(y, x)
    noise = periodic_noise(128, 32, 6, 4, np.random.default_rng(int(rng.integers(1 << 30))))
    ripple = noise[(np.clip(r, 0, 1) * 31).astype(int), ((a / (2 * math.pi) + u) % 1 * 127).astype(int)]
    swirl = np.sin(3 * a + 9 * r - 2 * math.pi * u)
    edge = 1.15 - np.abs(r - 0.80 - 0.05 * np.sin(5 * a + 2 * math.pi * u)) / 0.17
    inside = np.where(r < 0.78, 0.30 + 0.22 * swirl + 0.35 * (ripple - 0.5) + 0.25 * r, -1)
    s.field(np.maximum(edge, inside), (0.05, 0.42, 0.72, 0.98))
    for _ in range(10):
        t = (u + rng.random()) % 1
        b = rng.uniform(0, 2 * math.pi) + 1.6 * t
        far = 1.0 - 0.75 * t
        s.star(
            far * 0.72 * math.cos(b), far * math.sin(b), 0.07 * math.sin(math.pi * t), s.core, 4, 0.25
        )


def _shield(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    s.disc(0, 0, 0.9, s.body, 70)
    wave = -1.1 + 2.2 * u
    step = 0.21
    for row in range(-5, 6):
        for col in range(-5, 6):
            cx, cy = (col + (row % 2) / 2) * step * 1.0, row * step * 0.87
            far = math.hypot(cx, cy)
            if far > 0.80:
                continue
            near = max(0.0, 1 - abs((cx + cy) / 1.5 - wave) * 2.6)
            hexagon = [
                (cx + 0.105 * math.sin(k * math.pi / 3), cy + 0.105 * math.cos(k * math.pi / 3))
                for k in range(6)
            ]
            s.poly(hexagon, s.light, round(35 + 60 * far + 130 * near))
    for tone, r, wide in ((s.rim, 0.95, 0.10), (s.body, 0.94, 0.075), (s.core, 0.92, 0.03)):
        s.ring(0, 0, r, wide, tone)
    s.ring(0, 0, 0.82, 0.07, s.core, 1, 210, 200, 250)
    s.ring(0, 0, 0.82, 0.05, s.core, 1, 210, 258, 268)


def _beam(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    x, y = s.grid()
    reach = s.size[0] / 2 / s.scale
    n = 128
    noise = periodic_noise(n, n, 6, 8, np.random.default_rng(int(rng.integers(1 << 30))))
    flow = noise[((y / 2) % 1 * n).astype(int) % n, ((x / (2 * reach) - u) % 1 * n).astype(int) % n]
    wide = 0.34 + 0.04 * math.sin(2 * math.pi * u)
    s.field(1.25 - np.abs(y) / wide * 1.05 + (flow - 0.5) * 0.7)
    for _ in range(9):
        t = (u + rng.random()) % 1
        py = rng.choice([-1, 1]) * rng.uniform(0.2, 0.5)
        px = -reach + 2 * reach * t
        s.streak((px, py), (px - 0.35, py), 0.035 * math.sin(math.pi * t), s.light)


def _tornado(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    rows = 11
    for k in range(rows):
        t = k / (rows - 1)  # 0 at the foot
        cx = 0.13 * math.sin(2 * math.pi * (u + t * 0.8)) * (0.3 + t)
        r = 0.10 + 0.68 * t**1.3
        y = 0.85 - 1.55 * t
        s.disc(cx, y, r + 0.03, s.rim, 255, 0.24)
        s.disc(cx, y, r, s.body, 255, 0.24)
        for j in range(3):
            a = 360 * (u * (1 + j % 2) + j / 3 + t * 0.7)
            s.ring(
                cx,
                y,
                r * (0.95 - 0.2 * j),
                0.05 + 0.05 * t,
                s.light if j else s.core,
                0.24,
                255,
                a,
                a + 120,
            )
    for _ in range(12):
        t, a = rng.random(), 2 * math.pi * (u + rng.random())
        r = 0.25 + 0.72 * t
        s.star(r * math.cos(a), 0.85 - 1.5 * t + 0.2 * r * math.sin(a), 0.045, s.light, 3, 0.5, a)
    s.puffs([(0.42 * math.cos(2 * math.pi * (u + k / 5)), 0.86, 0.10) for k in range(5)], s.tones)


def _spikes(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    rise = _ease(u * 4, 3)
    fade = np.clip((u - 0.72) / 0.28, 0, 1)
    spots = sorted(
        (
            (x + rng.uniform(-0.07, 0.07), (1.55 - 1.35 * abs(x)) * rng.uniform(0.65, 1.0))
            for x in np.linspace(-0.72, 0.72, 9)
        ),
        key=lambda p: -p[1],
    )
    for x, tall in spots:
        tall *= rise * (1 - fade)
        lean, wide = x * 0.55, 0.10 + 0.06 * tall
        foot, tip = 0.88, (x + lean * tall, 0.88 - tall)
        if tall < 0.03:
            continue
        s.poly([(x - wide - 0.02, foot), (tip[0], tip[1] - 0.05), (x + wide + 0.02, foot)], s.rim)
        s.poly([(x - wide, foot), tip, (x + wide, foot)], s.body)
        s.poly([(x - wide, foot), tip, (x - wide * 0.05, foot)], s.light)
        s.poly([(x - wide * 0.8, foot), (tip[0] - 0.005, tip[1] + 0.1), (x - wide * 0.45, foot)], s.core)
    s.puffs(
        [
            (x, 0.87, rng.uniform(0.05, 0.13) * (1 - fade) * min(1.0, u * 6))
            for x in np.linspace(-0.8, 0.8, 11)
        ],
        s.tones,
    )
    for _ in range(12):
        a, power = rng.uniform(-2.7, -0.4), rng.uniform(0.7, 1.5)
        t = u * 1.1
        px, py = math.cos(a) * power * t * 0.8, 0.75 + math.sin(a) * power * t * 1.5 + 1.7 * t * t
        if py < 0.88:
            r = rng.uniform(0.03, 0.065) * (1 - fade)
            s.star(px, py, r * 1.3, s.rim, 3, 0.6, 5 * t + power)
            s.star(px, py, r, s.light, 3, 0.6, 5 * t + power)


def _splash(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    s.ring(0, 0.8, 0.25 + 0.7 * _ease(u * 1.2), 0.09 * (1 - u), s.light, 0.24)
    for x0, tall in ((-0.42, 0.75), (0.42, 0.75), (-0.2, 1.1), (0.2, 1.05), (0, 1.35)):
        top = tall * math.sin(math.pi * min(u * 1.15, 1))
        lean = x0 * (0.7 + 0.9 * u)
        if top < 0.04:
            continue
        for tone, share in ((s.rim, 1.12), (s.body, 1.0), (s.light, 0.62), (s.core, 0.25)):
            wide = 0.17 * share
            s.poly(
                [
                    (x0 - wide, 0.82),
                    (x0 + lean * 0.5 - wide * 0.55, 0.82 - top * 0.6),
                    (x0 + lean, 0.82 - top * (0.94 + 0.06 * share)),
                    (x0 + lean * 0.5 + wide * 0.55, 0.82 - top * 0.6),
                    (x0 + wide, 0.82),
                ],
                tone,
            )
            s.disc(x0 + lean, 0.82 - top, 0.045 * share, tone)
    for _ in range(15):
        a, power = rng.uniform(-2.6, -0.5), rng.uniform(0.9, 1.7)
        x, y = math.cos(a) * power * u, 0.75 + math.sin(a) * power * u * 1.7 + 1.9 * u * u
        if y < 0.85:
            r = rng.uniform(0.025, 0.06)
            s.disc(x, y, r * 1.35, s.rim)
            s.disc(x, y, r, s.body)
            s.disc(x - r * 0.3, y - r * 0.3, r * 0.45, s.core)


def _muzzle(s: Sheet, u: float, i: int, rng: np.random.Generator) -> None:
    size = (0.75, 1.0, 0.8, 0.5, 0.25)[min(i, 4)]
    for tone, share in ((s.rim, 1.0), (s.body, 0.9), (s.light, 0.7), (s.core, 0.45)):
        for a, long in ((0, 1.6), (0.55, 0.85), (-0.55, 0.85), (1.15, 0.5), (-1.15, 0.5)):
            end = (-0.75 + math.cos(a) * long * size * share, math.sin(a) * long * size * share)
            s.streak((-0.8, 0), end, 0.36 * size * share, tone, middle=0.35)
        s.disc(-0.62, 0, 0.17 * size * share, tone)
    for _ in range(5):
        a, r = rng.uniform(-0.6, 0.6), 0.5 + 1.1 * u * rng.random()
        s.star(-0.7 + r * math.cos(a), r * math.sin(a), 0.05 * (1 - u), s.light, 4, 0.3)


DRAW: dict[str, Draw] = {
    "muzzle_flash": _muzzle,
    "explosion": _explosion,
    "beam": _beam,
    "tornado": _tornado,
    "portal": _portal,
    "shield": _shield,
    "ice_spikes": _spikes,
    "rock_spikes": _spikes,
    "splash": _splash,
    "projectile": _projectile,
    "aura": _aura,
    "block": _block,
    "dust": _dust,
    "smoke": _smoke,
    "lightning": _lightning,
    "slash": _slash,
    "heal": _heal,
    "level_up": _level_up,
    "sparkle": _sparkle,
    "impact": _impact,
    "fire": _fire,
    "magic": _magic,
}


def frames(
    effect: Effect, tones: tuple[str, ...], width: int, height: int, count: int, seed: int
) -> list[Rgba]:
    """Loops close: the frame after the last one is the first."""
    zoom = 4 if max(width, height) <= 160 else 2
    out = []
    for i in range(count):
        sheet = Sheet(width, height, tones, zoom)
        u = i / count if effect.loop else (i + 0.5) / count
        DRAW[effect.name](sheet, u, i, np.random.default_rng([seed, 41]))
        out.append(sheet.done(effect.glow, zoom))
    return out
