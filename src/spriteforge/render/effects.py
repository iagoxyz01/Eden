"""Frame sequences for VFX. Position, size and direction are normalised on purpose."""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

from spriteforge.domain.prompt import normalise, read_colors
from spriteforge.pixel.color import parse_hex, ramp
from spriteforge.render.charms import CHARMS, OWN_TONES
from spriteforge.render.noise import fractal
from spriteforge.render.spells import PAPER, SPELLS, Grid

EFFECTS: list[tuple[str, str, str, bool]] = [
    ("projectile", r"projetil|projeteis|\btiros?\b|\bbalas?\b|hadouken|fireball|bullet|projectile|"
                   r"(?:bola|flecha|esfera) de (?:fogo|energia|gelo|agua|veneno|luz|raio)", "#ffb13a",
                   True),
    ("aura", r"\baura|carregar|power.?up", "#ffd75a", True),
    ("block", r"bloqueio|defesa|\bblock|\bguard", "#6fb8ff", False),
    ("explosion", r"explos|explod|\bboom", "#e8702a", False),
    ("smoke", r"fumaca|poeira|smoke|dust", "#9b9dab", False),
    ("lightning", r"\braio|relampago|eletric|lightning|electric|thunder", "#6fb8ff", True),
    ("slash", r"\bcorte|golpe|slash", "#bfe6ff", False),
    ("heal", r"\bcura|\bheal|bencao|buff", "#5fd67a", True),
    ("impact", r"impacto|\bsoco|\bchute|\bpunch|\bkick|\bhit\b|impact|faisca|spark", "#ffd75a", False),
    ("fire", r"\bfogo|chama|\bfire|flame|labareda|queimando|incendio|burning", "#e8702a", True),
    ("magic", r"magi[ac]|magico|magic|arcan|feitico|spell|energia|energy", "#9a5ce0", True),
]


# What an effect can be made of, when no colour is named.
ELEMENTS: list[tuple[str, str, str]] = [
    ("fire", r"\bfogo|\bfire|flame", "#e8702a"), ("ice", r"\bgelo|\bice\b|frost", "#7fd4f8"),
    ("splash", r"\bagua|\bwater", "#4fa8f0"), ("poison", r"veneno|\bacido|poison", "#7ac943"),
    ("lightning", r"\braio|eletric|lightning|electric", "#6fb8ff"),
]


def find_effect(prompt: str) -> tuple[str, str, bool, bool]:
    """Return kind, colour, loop and whether the prompt named a known effect."""
    text = normalise(prompt)
    bound, free = read_colors(re.sub(r"buraco negro|black hole", "", text))
    named = free or next(iter(bound.values()), None)
    found = sorted((m.start(), i, *rule) for i, rule in enumerate(
        [*((name, words, colour, loop) for name, words, colour, loop, _ in CHARMS), *EFFECTS,
         *((name, words, colour, loop) for name, words, colour, loop, _ in SPELLS)])
        if rule[0] != "magic" and (m := re.search(rule[1], text)))
    if found:
        # The first one named gives the shape: "explosão de gelo" is an explosion in the colour of ice.
        _, _, kind, _, colour, loop = found[0]
        element = next((c for name, words, c in ELEMENTS if name != kind and re.search(words, text)),
                       colour)
        return kind, named or element, loop, True
    known = bool(re.search(EFFECTS[-1][1], text))
    return "magic", named or "#9a5ce0", True, known


def _polar(size: tuple[int, int]) -> tuple[NDArray[np.float64], ...]:
    h, w = size
    x = (np.arange(w) + 0.5 - w / 2) / (min(w, h) / 2)
    y = (np.arange(h) + 0.5 - h / 2) / (min(w, h) / 2)
    gx, gy = np.meshgrid(x, y)
    return gx, gy, np.hypot(gx, gy), np.arctan2(gy, gx)


def effect_frames(
    kind: str, colour: str, width: int, height: int, count: int, seed: int, binary: bool
) -> list[NDArray[np.uint8]]:
    rng = np.random.default_rng(seed)
    x, y, r, a = _polar((height, width))
    noise = fractal(width, height, 4, 3, rng)
    noise2 = fractal(width, height, 5, 2, rng)
    if kind in ("fire", "explosion", "meteor") and colour == "#e8702a":
        tones = ["#7c2424", "#c9402a", "#f08a2c", "#ffd75a", "#fff6cf"]
    else:
        tones = [*ramp(colour, 4, 1.1), "#ffffff" if kind != "smoke" else ramp(colour, 4)[3]]
    if kind == "confetti" and colour == PAPER:
        tones = ["#e8483f", "#3f8fe0", "#4fc060", "#ffd34a", "#f8f4ff"]
    own = OWN_TONES.get(kind)
    if own and colour == own[0]:
        tones = own[1]
    table = np.array([parse_hex(c) for c in tones])
    parts = rng.random((26, 4))
    spell = next((draw for name, *_, draw in [*SPELLS, *CHARMS] if name == kind), None)
    grid = Grid(x, y, r, a, noise, parts)
    frames = []
    for i in range(count):
        u = i / count
        v = (i + 0.5) / count
        heat = np.zeros((height, width))
        if spell:
            heat = spell(grid, u, v)
        elif kind == "fire":
            flow = np.roll(noise, -round(u * height), 0) * 0.6
            flow += np.roll(noise2, -round(u * height) * 2, 0) * 0.4
            yy = (y + 0.95) / 1.85  # 0 at the tip, 1 at the base
            wide = 0.62 * np.clip(yy, 0, 1) ** 0.62 * np.clip((1.06 - yy) * 5, 0, 1) ** 0.5
            wobble = 0.16 * np.sin(2 * np.pi * (u + yy * 0.9)) * (1 - yy)
            heat = (1 - np.abs(x + wobble) / np.maximum(wide, 0.02)) * 1.25 + (flow - 0.62) * 1.1
            heat[(yy <= 0.03) | (yy >= 1.05)] = 0
        elif kind == "projectile":  # flies to the right; rotate it in the engine
            wave = 0.05 * np.sin(2 * np.pi * u)
            ball = 1.55 - np.hypot(x - 0.42, y) / (0.36 + wave)
            behind = np.clip((0.45 - x) / 1.35, 0, 1)
            wide = 0.30 * (1 - behind) ** 0.8
            flow = np.roll(noise, -round(u * width), 1)
            tail = (1 - np.abs(y + 0.07 * np.sin(5 * x + 2 * np.pi * u)) / np.maximum(wide, 0.02))
            tail = np.where((x < 0.42) & (behind < 1), tail * (1.1 - behind) + (flow - 0.6) * 0.8, 0)
            heat = np.maximum(ball * (ball > 0.3), tail)
        elif kind == "aura":
            yy = (y + 1) / 2  # 0 at the top
            flow = np.roll(noise, -round(u * height), 0)
            tongues = 0.10 * np.sin(9 * x + 2 * np.pi * u) + 0.22 * (flow - 0.5)
            edge = 0.82 * np.clip(yy - 0.04, 0, 1) ** 0.55 * (0.88 + tongues)
            heat = 1.05 - np.abs(np.abs(x) - edge + 0.10) / 0.16 + (flow - 0.6) * 0.6
            heat = np.where((yy < 0.05) | (np.abs(x) > edge + 0.04), 0, heat)
        elif kind == "block":
            grow = 0.45 + 0.5 * (1 - (1 - v) ** 2)
            arc = 1.2 - np.abs(np.hypot(x * 1.5 + 0.35, y) - grow) / 0.13
            heat = np.where(x > -0.25, arc, 0) * np.clip((1.1 - v) * 2, 0, 1)
            heat = np.maximum(heat, np.maximum(1 - r / 0.35, 0) * max(1.2 - 1.6 * v, 0))
        elif kind == "explosion":
            radius = 0.92 * (1 - (1 - v) ** 2.6)
            shell = (radius * (0.72 + 0.5 * noise) - r) / max(radius, 0.1)
            hole = np.clip((v - 0.45) * 2.1, 0, 1.3)
            heat = shell * (2.5 - 1.7 * v) - hole * (1.15 - r / max(radius, 0.1)) * noise2 * 2.4
            heat = heat * np.clip((1.05 - v) * 4, 0, 1)
        elif kind == "smoke":
            for p in parts[:9]:
                cx, cy = (p[0] - 0.5) * (0.5 + 0.7 * v), 0.55 - v * (0.5 + 0.9 * p[1])
                size = (0.16 + 0.26 * p[2]) * (0.6 + 0.9 * v)
                blob = 1 - np.hypot(x - cx, y - cy) / size
                heat = np.maximum(heat, blob * 1.1 + (noise - 0.5) * 0.6 - v * 0.55)
        elif kind == "magic":
            ring = 1 - np.abs(r - 0.66 - 0.03 * np.sin(6 * a + 2 * np.pi * u)) / 0.085
            runes = (np.sin(8 * a + 2 * np.pi * u) > 0.55) & (np.abs(r - 0.47) < 0.055)
            star = 1 - np.abs(np.cos(1.5 * (a - 2 * np.pi * u / 3)) ** 2 * 0.33 + 0.1 - r) / 0.07
            heat = np.maximum(ring, np.maximum(runes * 0.75, star * 0.8))
            for p in parts[:12]:
                t = (u + p[0]) % 1
                ang = 2 * np.pi * p[1] + t * 2
                cx, cy = (0.25 + 0.62 * t) * np.cos(ang), (0.25 + 0.62 * t) * np.sin(ang)
                size = 0.075 * np.sin(np.pi * t) + 0.01
                heat = np.maximum(heat, 1.5 - np.hypot(x - cx, y - cy) / size)
        elif kind == "heal":
            for p in parts[:9]:
                t = (u + p[0]) % 1
                cx, cy = (p[1] - 0.5) * 1.35, 0.8 - 1.6 * t
                size = (0.12 + 0.08 * p[2]) * np.sin(np.pi * t) ** 0.5
                dx, dy = np.abs(x - cx), np.abs(y - cy)
                cross = ((dx < size) & (dy < size * 0.36)) | ((dy < size) & (dx < size * 0.36))
                heat = np.maximum(heat, cross * (0.95 - 0.55 * np.hypot(dx, dy) / max(size, 0.01)))
            base = 1 - np.abs(np.hypot(x, (y - 0.78) * 3) - 0.6 - 0.08 * np.sin(2 * np.pi * u)) / 0.1
            heat = np.maximum(heat, base * 0.8)
        elif kind == "lightning":
            frame_rng = np.random.default_rng([seed, i])
            rows = np.linspace(0, 1, 8)
            knots = frame_rng.uniform(-0.34, 0.34, 8) * np.array([0.3, 1, 1, 1, 1, 1, 0.8, 0.1])
            path = np.interp((y + 1) / 2, rows, knots)
            power = (1.0, 0.65, 0.95, 0.45)[i % 4]
            heat = 1.35 * power - np.abs(x - path) / 0.10
            fork = np.interp((y + 1) / 2, rows, knots * -1.4 + knots[3] * 2)
            heat = np.maximum(heat, (0.9 * power - np.abs(x - fork) / 0.06) * (np.abs(y) < 0.5))
        elif kind == "slash":
            head = -2.5 + 3.6 * min(v * 1.5, 1)
            tail = -2.5 + 3.6 * np.clip(v * 1.7 - 0.62, 0, 1)
            span = np.clip((a - tail) / max(head - tail, 0.05), 0, 1)
            width_at = 0.30 * np.sin(np.pi * np.clip(span, 0, 1) ** 1.7) * (1.1 - 0.5 * v)
            inside = (a > tail) & (a < head)
            heat = np.where(inside, 1.15 - np.abs(r - 0.86 + width_at) / np.maximum(width_at, 0.012), 0)
        else:  # impact
            rays = np.abs(np.cos(4 * a + parts[0, 0] * 6)) ** 5
            reach = (0.32 + 0.63 * rays) * (1 - (1 - v) ** 2.2)
            heat = (reach - r) / 0.24 * (1.2 - v) + 0.1
            heat = np.where(r < (v - 0.35) * 1.1, 0, heat) * np.clip((1.1 - v) * 3, 0, 1)
        level = np.digitize(heat, [0.12, 0.32, 0.55, 0.8, 1.02]) - 1
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        on = level >= 0
        rgba[on, :3] = table[np.minimum(level[on], 4)]
        fade = 255.0 if binary else 255 * np.clip(heat * 2.2, 0.15, 1)
        rgba[..., 3] = np.where(on, fade, 0).astype(np.uint8)
        frames.append(rgba)
    return frames
