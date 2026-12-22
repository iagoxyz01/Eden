"""Parallax backgrounds: separate layers that repeat horizontally without a seam."""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

from spriteforge.domain.prompt import normalise
from spriteforge.pixel.color import parse_hex
from spriteforge.render.noise import periodic_noise

Theme = tuple[list[str], list[str], str]
# sky (top to horizon), silhouettes (far to near), foreground decoration
THEMES: list[tuple[str, str, Theme]] = [
    ("night", r"noite|noturn|night|lua\b|moon",
     (["#0d1030", "#1a1d4a", "#2c2f66", "#454a86"], ["#2f3568", "#232850", "#171a38"], "pines")),
    ("desert", r"deserto|desert|\bduna|\bdune",
     (["#5fa8d8", "#93c8e0", "#d8e0c4", "#f4dfa8"], ["#dcae6e", "#c98f50", "#a86f3c"], "none")),
    ("cave", r"caverna|\bcave|masmorra|dungeon",
     (["#14121f", "#1b1830", "#252140", "#2e294e"], ["#3a3360", "#2a2549", "#19162e"], "spikes")),
    ("snow", r"\bneve|nevad|\bgelo|snow|\bice\b|inverno|winter",
     (["#6d9fd0", "#96c0e2", "#c0dcee", "#e6f1f6"], ["#b8cfe2", "#8fb0cc", "#5d86a8"], "pines")),
    ("sunset", r"por do sol|entardecer|sunset|dusk",
     (["#3a2a62", "#8a3f74", "#dd6a5c", "#f8b45e"], ["#8a4a72", "#5a3260", "#331f45"], "pines")),
    ("forest", r"floresta|bosque|forest|campo|montanha|mountain|field|colina|hill",
     (["#4f9fd6", "#7fc0e2", "#aedcea", "#dbf0e4"], ["#7fb0b8", "#4d8c74", "#2f6a4a"], "pines")),
]


def find_theme(prompt: str) -> tuple[str, Theme, bool]:
    text = normalise(prompt)
    for name, pattern, theme in THEMES:
        if re.search(pattern, text):
            return name, theme, True
    return "forest", THEMES[-1][2], False


BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16


def background_layers(
    theme: Theme, w: int, h: int, seed: int, night: bool
) -> list[tuple[str, NDArray[np.uint8]]]:
    rng = np.random.default_rng(seed)
    sky, hills, decoration = theme
    table = np.array([parse_hex(c) for c in sky])
    tile = np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]
    pos = np.linspace(0, len(sky) - 1, h)[:, None]
    level = np.clip(np.floor(pos + tile), 0, len(sky) - 1).astype(int)
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba[..., :3] = table[level]
    if night:
        stars = rng.random((h, w)) > 0.994
        stars[h // 2:] = False
        rgba[stars, :3] = (240, 240, 210)
    layers = [("sky", rgba)]
    rows = np.arange(h)[:, None]
    for i, colour in enumerate(hills):
        cells = 3 + 2 * i
        line = periodic_noise(w, 1, cells, 1, rng)[0] * 0.7
        line += periodic_noise(w, 1, cells * 4, 1, rng)[0] * 0.3
        top = h * (0.40 + 0.17 * i) + (0.5 - line) * h * (0.34 - 0.07 * i)
        if decoration == "pines" and i > 0:
            # A whole number of trees per width keeps the layer seamless.
            count = max(3, round(w / (h * (0.055 + 0.045 * i))))
            step = w / count
            for k in range(count):
                centre = (k + 0.5) * step
                size = h * (0.08 + 0.07 * i) * rng.uniform(0.7, 1.25)
                dist = np.abs((np.arange(w) + 0.5 - centre + w / 2) % w - w / 2)
                jag = 1 - 0.22 * ((dist * 9 / max(size, 1)) % 1)
                tree = np.where(dist < size * 0.33, size * (1 - dist / (size * 0.33)) * jag, 0)
                base = top[int(centre) % w]
                top = np.where(tree > 0, np.minimum(top, base - tree), top)
        layer = np.zeros((h, w, 4), dtype=np.uint8)
        mask = rows >= top[None, :]
        layer[mask] = (*parse_hex(colour), 255)
        if decoration == "spikes":
            ceiling = h * (0.28 - 0.07 * i) * (0.4 + line)
            layer[rows < ceiling[None, :]] = (*parse_hex(colour), 255)
        rim = mask & (rows < top[None, :] + max(1, h // 90))
        lighter = np.clip(np.array(parse_hex(colour)) * 1.18 + 8, 0, 255).astype(np.uint8)
        layer[rim, :3] = lighter
        layers.append((f"layer_{i + 1}", layer))
    return layers
