"""More effects in pixel art: water, ice, wind, weather, status signs and spells.

Each one returns the heat of every pixel, from 0 (empty) to about 1.2 (white), at one moment.
``effects.effect_frames`` turns the heat into the five tones of the colour. ``u`` goes round for effects
that repeat and ``v`` runs from start to end for those that play once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

Heat = Any
TAU = 2 * np.pi
PAPER = "#f070b0"  # confetti with no colour named comes in five


@dataclass(frozen=True)
class Grid:
    x: Heat  # -1 at the left, 1 at the right
    y: Heat  # -1 at the top, 1 at the bottom
    r: Heat
    a: Heat
    noise: Heat
    parts: Heat  # random numbers in rows of four, the same in every frame


Spell = Callable[[Grid, float, float], Heat]


def _none(g: Grid) -> Heat:
    return np.zeros_like(g.x)


def _dot(g: Grid, cx: float, cy: float, size: float, power: float = 1.15) -> Heat:
    return power * (1.25 - np.hypot(g.x - cx, g.y - cy) / max(size, 0.02))


def _line(g: Grid, ax: float, ay: float, bx: float, by: float, wide: float,
          thin: float | None = None) -> Heat:
    """A stroke from a to b, as thick as ``wide`` at a and ``thin`` at b."""
    dx, dy = bx - ax, by - ay
    t = np.clip(((g.x - ax) * dx + (g.y - ay) * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
    size = wide + ((wide if thin is None else thin) - wide) * t
    return 1.2 - np.hypot(g.x - ax - t * dx, g.y - ay - t * dy) / np.maximum(size, 0.012)


def tornado(g: Grid, u: float, v: float) -> Heat:
    t = (g.y + 0.95) / 1.85  # 0 at the top, 1 on the ground
    middle = 0.10 * np.sin(TAU * u + 4.5 * t)
    wide = 0.13 + 0.62 * np.clip(1 - t, 0, 1) ** 1.25
    side = (g.x - middle) / wide
    bands = np.sin(TAU * (4.2 * t + 0.35 * side - 2 * u))
    heat = 0.62 + 0.40 * bands - 0.25 * side
    heat = np.where((np.abs(side) < 1) & (t > 0.02) & (t < 0.98), np.maximum(heat, 0.2), 0)
    for i in range(6):
        turn = TAU * (u + g.parts[i, 0])
        heat = np.maximum(heat, _dot(g, 0.42 * np.cos(turn), 0.80 + 0.10 * np.sin(turn), 0.055, 0.7))
    return heat


def splash(g: Grid, u: float, v: float) -> Heat:
    fade = np.clip((1.08 - v) * 3, 0, 1)
    heat = 1 - np.abs(np.hypot(g.x, (g.y - 0.72) * 2.8) - 0.85 * v ** 0.6) / (0.16 * (1.15 - v))
    for i in range(11):
        side = (i - 5) / 5
        speed = 2.05 + 0.7 * g.parts[i, 0] - 0.6 * abs(side)
        x, y = 0.80 * side * v, 0.70 - speed * v + 2.2 * v * v
        if y < 0.75:
            heat = np.maximum(heat, _dot(g, x, y, 0.10 * (1.15 - 0.6 * v)))
            heat = np.maximum(heat, _line(g, x, y, x - 0.10 * side, y + 0.22 * (1 - v),
                                          0.08 * (1.1 - v), 0.02))
    crown = np.abs(g.x) < 0.42 * (0.4 + v)
    rise = 0.95 * np.sin(np.pi * min(v * 1.5, 1.0))
    tall = 0.72 - rise * (0.55 + 0.45 * np.abs(np.cos(9 * g.x))) * (1 - 0.6 * np.abs(g.x))
    return np.maximum(heat, np.where(crown & (g.y > tall) & (g.y < 0.72), 0.45 + 0.7 * (0.72 - g.y),
                                     0)) * fade


def ice(g: Grid, u: float, v: float) -> Heat:
    grow = min(1.0, v * 2.6)
    heat = _none(g)
    for i, (at, lean, tall) in enumerate(((-0.55, -0.30, 0.75), (0.55, 0.30, 0.80), (-0.26, -0.13, 1.25),
                                          (0.28, 0.14, 1.15), (0.0, 0.0, 1.60))):
        high = tall * grow
        t = (0.82 - g.y) / max(high, 0.02)
        side = (g.x - at - lean * t * grow) / (0.17 * np.clip((1 - t) * 2.2, 0, 1) + 1e-6)
        inside = (t > 0) & (t < 1) & (np.abs(side) < 1)
        heat = np.where(inside, np.where(side < -0.15, 1.05, 0.62) - 0.12 * (i % 2) + 0.15 * t, heat)
    if v > 0.72:  # it breaks into pieces that fall
        gone = (v - 0.72) / 0.28
        heat = np.where(g.noise > 1.02 - gone, 0, heat)
    for i in range(8):
        turn = TAU * g.parts[i, 0]
        heat = np.maximum(heat, _dot(g, 0.85 * v * np.cos(turn), 0.1 + 0.75 * v * np.sin(turn), 0.05,
                                     1.1 - v))
    return heat


def poison(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(8):  # a cloud that boils on the ground
        turn = TAU * (u + g.parts[i, 0])
        x = (i - 3.5) / 3.5 * 0.62
        size = 0.27 + 0.05 * np.sin(turn) - 0.10 * abs(x)
        heat = np.maximum(heat, 0.95 * (1 - np.hypot(g.x - x,
                                                     g.y - 0.42 - 0.04 * np.cos(turn)) / size) + 0.18)
    heat = np.where(heat > 0.19, heat + 0.4 * (g.noise - 0.5), 0)
    for i in range(7):
        t = (u + g.parts[i, 1]) % 1
        size = 0.05 + 0.06 * g.parts[i, 2]
        far = np.hypot(g.x - (g.parts[i, 3] - 0.5) * 1.2, g.y - 0.35 + 1.15 * t)
        ring = np.where(far < size, 0.45 + 0.5 * (far > size * 0.55), 0)
        heat = np.maximum(heat, ring * (t < 0.9))
    return heat


def _fall(g: Grid, u: float, i: int) -> tuple[float, float]:
    """Where drop ``i`` is; it leaves below and comes back above, so the loop has no jump."""
    return (g.parts[i, 0] - 0.5) * 2.1, ((u + g.parts[i, 1]) % 1) * 2.4 - 1.2


def rain(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(18):
        x, y = _fall(g, u, i)
        heat = np.maximum(heat, _line(g, x - 0.12 * y, y, x - 0.12 * y + 0.05, y - 0.30, 0.040, 0.014)
                          * (0.65 + 0.35 * g.parts[i, 2]))
        if y > 0.72:
            wide = (y - 0.72) * 0.6 + 0.04
            heat = np.maximum(heat, 0.8 - np.abs(np.hypot(g.x - x, (g.y - 0.88) * 2.6) - wide) / 0.05)
    return heat


def snowfall(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(20):
        x, y = _fall(g, u, i)
        size = 0.045 + 0.055 * g.parts[i, 2]
        x += 0.10 * np.sin(TAU * (u + g.parts[i, 3]))
        cross = np.minimum(np.abs(g.x - x), np.abs(g.y - y)) < 0.022
        flake = np.hypot(g.x - x, g.y - y) < size * (1.5 if i % 3 == 0 else 1.0)
        heat = np.maximum(heat, np.where(flake & (cross | (i % 3 > 0)), 0.75 + 0.4 * g.parts[i, 2], 0))
    return heat


def _heart(g: Grid, cx: float, cy: float, size: float) -> Heat:
    x, y = (g.x - cx) / size, (cy - g.y) / size + 0.15
    return np.where((x * x + y * y - 1) ** 3 - x * x * y ** 3 < 0, 0.72 + 0.35 * (y - x) * 0.6, 0)


def hearts(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(6):
        t = (u + i / 6) % 1
        x = (g.parts[i, 0] - 0.5) * 1.15 + 0.10 * np.sin(TAU * (t + g.parts[i, 1]))
        heat = np.maximum(heat, _heart(g, x, 0.85 - 1.65 * t, 0.055 + 0.20 * np.sin(np.pi * t) ** 0.6))
    return heat


def sparkle(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(9):
        power = max(0.0, np.sin(TAU * (u + g.parts[i, 0])))
        x, y = np.abs(g.x - (g.parts[i, 1] - 0.5) * 1.55), np.abs(g.y - (g.parts[i, 2] - 0.5) * 1.55)
        size = (0.18 + 0.20 * g.parts[i, 3]) * power
        if size > 0.04:  # a star with four thin points
            heat = np.maximum(heat, 1.3 - (np.sqrt(x / size) + np.sqrt(y / size)) ** 2 * 1.0)
    return heat


def shockwave(g: Grid, u: float, v: float) -> Heat:
    out = 0.95 * (1 - (1 - v) ** 2)
    far = np.hypot(g.x, (g.y - 0.15) * 1.9)
    ring = 1.25 - np.abs(far - out) / (0.17 * (1.12 - v))
    second = 0.9 - np.abs(far - out * 0.62) / (0.09 * (1.12 - v))
    heat = np.maximum(ring, second)
    for i in range(10):
        turn = TAU * i / 10
        lift = 0.55 * np.sin(np.pi * v) * (0.5 + g.parts[i, 0])
        heat = np.maximum(heat, _dot(g, out * np.cos(turn), 0.15 + out * np.sin(turn) / 1.9 - lift,
                                     0.06, 0.8))
    return heat * np.clip((1.05 - v) * 4, 0, 1)


def black_hole(g: Grid, u: float, v: float) -> Heat:
    arms = np.sin(3 * g.a + 7.5 * np.sqrt(g.r) + TAU * u)
    disc = (0.72 + 0.45 * arms) * np.clip((0.98 - g.r) * 2.4, 0, 1)
    rim = 1.35 - np.abs(g.r - 0.36) / 0.07
    heat = np.maximum(np.where(g.r > 0.34, disc, 0), rim)
    return np.where(g.r < 0.31, 0.14, heat)  # the darkest tone, not a gap


def leaves(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(12):
        t = (u + g.parts[i, 0]) % 1
        turn = TAU * (t + g.parts[i, 1])
        far = 0.30 + 0.55 * g.parts[i, 2]
        dx, dy = g.x - far * np.cos(turn), g.y - far * np.sin(turn) * 0.75
        spin = turn * 2 + i
        along, across = dx * np.cos(spin) + dy * np.sin(spin), dy * np.cos(spin) - dx * np.sin(spin)
        leaf = 1 - (along / 0.17) ** 2 - np.abs(across) / 0.075
        heat = np.maximum(heat, np.where(leaf > 0, 0.45 + 0.36 * (across > 0) + 0.12 * (i % 2), 0))
    return heat


def bubbles(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(9):
        t = (u + i / 9) % 1
        size = (0.10 + 0.12 * g.parts[i, 2]) * min(1.0, 4 * t + 0.2)
        x = (g.parts[i, 0] - 0.5) * 1.4 + 0.07 * np.sin(TAU * (t + g.parts[i, 1]))
        y = 0.95 - 1.8 * t
        far = np.hypot(g.x - x, g.y - y)
        heat = np.maximum(heat, 0.95 - np.abs(far - size) / 0.045)
        heat = np.maximum(heat, _dot(g, x - size * 0.4, y - size * 0.4, 0.045))
    return heat


def teleport(g: Grid, u: float, v: float) -> Heat:
    wide = 0.52 * np.sin(np.pi * min(1.0, v * 1.04)) ** 0.7
    side = np.abs(g.x) / max(wide, 0.02)
    beam = np.where((side < 1) & (g.y < 0.80),
                    1.15 - 0.75 * side + 0.25 * np.sin(18 * g.y + 6 * TAU * v), 0)
    base = 1.2 - np.abs(np.hypot(g.x, (g.y - 0.78) * 3.2) - wide * 1.45) / 0.10
    heat = np.maximum(beam * (0.45 + 0.6 * wide), base)
    for i in range(10):
        t = (2 * v + g.parts[i, 0]) % 1
        heat = np.maximum(heat, _dot(g, (g.parts[i, 1] - 0.5) * 1.5, 0.8 - 1.7 * t,
                                     0.05 * (wide + 0.2) * 2, 0.9))
    return heat


def meteor(g: Grid, u: float, v: float) -> Heat:
    fall = min(v / 0.55, 1.0)
    x, y = 0.75 - 0.75 * fall, -0.95 + 1.45 * fall
    heat = _none(g)
    if v < 0.6:
        heat = np.maximum(_line(g, x, y, x + 0.62, y - 1.10, 0.23, 0.02) + 0.5 * (g.noise - 0.6),
                          _dot(g, x, y, 0.24))
    else:
        t = (v - 0.6) / 0.4
        far = np.hypot(g.x, (g.y - 0.5) * 1.25)
        heat = (0.55 + 0.45 * t + 0.35 * (g.noise - 0.5) - far) * (3.0 - 2.4 * t)
        heat -= np.clip(t - 0.45, 0, 1) * 3.4 * np.clip(1.3 - far, 0,
                                                        1) * g.noise  # it burns out from inside
        for i in range(9):
            turn = np.pi * (1 + i / 8)
            out = 0.35 + 0.65 * t
            spark = _dot(g, out * np.cos(turn), 0.55 + out * np.sin(turn) + 0.4 * t * t, 0.08,
                         1.1 - 0.5 * t)
            heat = np.maximum(heat, spark)
        heat = np.where(g.y > 0.80, 0, heat)
    return heat


def laser(g: Grid, u: float, v: float) -> Heat:
    """A beam to the right that joins end to end, so the engine can repeat it."""
    wide = 0.24 + 0.04 * np.sin(TAU * u)
    beam = 1.35 - np.abs(g.y) / wide
    wave = 0.85 - np.abs(np.abs(g.y) - 0.34 - 0.07 * np.sin(TAU * (g.x - 2 * u))) / 0.06
    return np.maximum(beam, wave)


def confetti(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(24):
        turn = -np.pi * (0.12 + 0.76 * g.parts[i, 0])
        speed = 1.2 + 1.1 * g.parts[i, 1]
        x, y = speed * v * np.cos(turn) * 0.8, 0.75 + speed * v * np.sin(turn) + 1.35 * v * v
        flat = abs(np.cos(TAU * (v * 2 + g.parts[i, 2])))
        piece = (np.abs(g.x - x) < 0.055) & (np.abs(g.y - y) < 0.022 + 0.05 * flat)
        heat = np.where(piece, (0.2, 0.40, 0.65, 0.90, 1.1)[i % 5], heat)
    return heat


def rocks(g: Grid, u: float, v: float) -> Heat:
    """Spikes of rock that come out of the ground, one after the other to the right."""
    heat = _none(g)
    for i in range(5):
        start = 0.10 * i
        rise = np.clip((v - start) / 0.18, 0, 1) * np.clip((1.02 - v) / 0.24, 0, 1)
        tall = (0.65 + 0.20 * i) * rise
        t = (0.82 - g.y) / max(tall, 0.02)
        side = (g.x + 0.72 - 0.36 * i - 0.16 * t) / (0.23 * np.clip(1 - t, 0, 1) + 1e-6)
        inside = (t > 0) & (t < 1) & (np.abs(side) < 1)
        heat = np.where(inside, np.where(side < 0.05, 0.90, 0.42) + 0.25 * (g.noise - 0.5), heat)
        if 0 < v - start < 0.4:
            for sign in (-1, 1):
                far = (v - start) * 1.1
                heat = np.maximum(heat, _dot(g, -0.72 + 0.36 * i + sign * far,
                                             0.70 - far * (0.9 - 1.6 * far), 0.07, 0.7))
    return heat


def _note(g: Grid, x: float, y: float, size: float) -> Heat:
    head = 1.15 * (np.hypot((g.x - x) * 0.8, g.y - y) < size)
    stem = _line(g, x + size, y, x + size, y - size * 4, size * 0.38)
    flag = _line(g, x + size, y - size * 4, x + size * 2.6, y - size * 2.6, size * 0.6, size * 0.2)
    return np.maximum(head, np.maximum(stem, flag))


def music(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(4):
        t = (u + i / 4) % 1
        high = 0.115 * np.sin(np.pi * min(t * 1.02, 1.0)) ** 0.5
        x = (-0.55, 0.30, -0.15, 0.55)[i] + 0.10 * np.sin(TAU * t)
        heat = np.maximum(heat, _note(g, x - 0.05, 0.95 - 1.45 * t, high))
    return np.where(heat > 0.3, heat, 0)


def sleep(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(3):
        t = (u + i / 3) % 1
        size = 0.09 + 0.17 * t
        x, y = -0.45 + 0.95 * t, 0.65 - 1.25 * t
        for a, b in (((-1, -1), (1, -1)), ((1, -1), (-1, 1)), ((-1, 1), (1, 1))):
            stroke = _line(g, x + a[0] * size, y + a[1] * size, x + b[0] * size, y + b[1] * size, 0.055)
            heat = np.maximum(heat, stroke * (1 if t < 0.92 else 0.4))
    return heat


def level_up(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(5):
        t = (u + i / 5) % 1
        x = (-0.60, 0.52, -0.05, -0.36, 0.30)[i]
        y = 0.80 - 1.55 * t
        size = 0.20 * np.sin(np.pi * t) ** 0.5
        head = (g.y - y > -size) & (np.abs(g.x - x) < (g.y - y + size)) & (g.y - y < 0)
        stem = (np.abs(g.x - x) < size * 0.38) & (g.y - y >= 0) & (g.y - y < size * 1.1)
        heat = np.maximum(heat, np.where(head | stem, 0.65 + 0.5 * (g.x < x), 0))
    base = 0.95 - np.abs(np.hypot(g.x, (g.y - 0.80) * 3.2) - 0.70 - 0.06 * np.sin(TAU * u)) / 0.09
    return np.maximum(heat, base)


def stun(g: Grid, u: float, v: float) -> Heat:
    """Stars that go round over the head of someone dizzy."""
    heat = 0.40 * (np.abs(np.hypot(g.x, g.y * 2.6) - 0.70) < 0.035)
    order = sorted(range(4), key=lambda i: np.sin(TAU * (u / 4 + i / 4)))
    for i in order:  # a quarter turn per loop looks the same as a whole one
        turn = TAU * (u / 4 + i / 4)
        x, y = 0.70 * np.cos(turn), 0.70 * np.sin(turn) / 2.6
        size = 0.20 + 0.06 * np.sin(turn)
        around, far = np.arctan2(g.x - x, y - g.y), np.hypot(g.x - x, g.y - y)
        edge = size * (0.70 + 0.42 * np.cos(5 * around))
        heat = np.where(far < edge, 1.25 - 0.55 * far / size, heat)
    return heat


# name, words without accents, colour, whether it repeats, how to draw it
SPELLS: list[tuple[str, str, str, bool, Spell]] = [
    ("tornado", r"tornado|furacao|redemoinho|ciclone|\bvento|hurricane|whirlwind|\bwind", "#a9c3cf",
     True, tornado),
    ("splash", r"respingo|jato d.?agua|\bagua|\bonda d.?agua|mergulho|splash|\bwater", "#4fa8f0", False,
     splash),
    ("ice", r"\bgelo|congel|\bice\b|freez|frost", "#7fd4f8", False, ice),
    ("poison", r"veneno|envenen|toxic|\bacido|poison|\bacid\b", "#7ac943", True, poison),
    ("snowfall", r"\bneve|nevasca|\bsnow|blizzard", "#cfe6fa", True, snowfall),
    ("rain", r"\bchuva|tempestade|\brain\b", "#5f9fe0", True, rain),
    ("hearts", r"coracao|coracoes|\bamor\b|\bhearts?\b|\blove", "#f0507a", True, hearts),
    ("stun", r"tont(?:o|ura)|atordoa\w+|\bstun|dizzy", "#ffd34a", True, stun),
    ("sleep", r"\bsono\b|dormi\w+|\bzzz|\bsleep", "#9ab4f4", True, sleep),
    ("music", r"\bmusica|notas? musica\w+|\bmusic", "#c07af0", True, music),
    ("level_up", r"subi\w* de nivel|level.?up|evolu\w+", "#ffc83a", True, level_up),
    ("sparkle", r"\bbrilho|cintil\w+|\bestrel\w+|sparkl|twinkl|\bstars?\b", "#ffe07a", True, sparkle),
    ("shockwave", r"onda de choque|terremoto|\btremor|pisao|shock ?wave|earthquake|stomp", "#e0b070",
     False, shockwave),
    ("black_hole", r"buraco negro|vortice|black hole|vortex", "#7a4ae0", True, black_hole),
    ("leaves", r"\bfolhas?\b|\bpetalas?\b|\bleaves|\bpetals?", "#6abf4a", True, leaves),
    ("bubbles", r"\bbolhas?\b|\bbubbles?", "#7ad0f0", True, bubbles),
    ("teleport", r"teletransport\w*|teleporte|teleport|\bsurgi\w+|\bspawn", "#5fd8f0", False, teleport),
    ("meteor", r"\bmeteor\w*|cometa|\bcomet", "#e8702a", False, meteor),
    ("laser", r"\blaser|raio de energia|\bbeam", "#ff4a5a", True, laser),
    ("confetti", r"confete|confetti|\bfesta|\bparty", PAPER, False, confetti),
    ("rocks",
     r"espinhos? de (?:pedra|terra)|golpe de terra|pilares? de pedra|rock spikes?|earth spikes?",
     "#b08a5a", False, rocks),
]
