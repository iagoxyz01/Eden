"""Interface elements with bevels that stay crisp at any size."""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

from spriteforge.domain.prompt import normalise, read_colors
from spriteforge.pixel.color import parse_hex, ramp
from spriteforge.render.widgets import SIGNS, WIDGETS, widget_frames

UI_KINDS = [
    ("bar", r"barra|\bbar\b|\bvida|mana|health|\bhp\b|\bxp\b|progress"),
    ("slot", r"\bslot|inventario|inventory|moldura|\bframe|icone|icon"),
    ("panel", r"painel|janela|panel|window|dialog|menu|caixa de"),
    ("button", r"botao|botoes|button"),
]


def find_ui(prompt: str) -> tuple[str, str, bool]:
    text = normalise(prompt)
    bound, free = read_colors(prompt)
    kind = next((k for k, pattern in UI_KINDS if re.search(pattern, text)), None)
    widget = next(((name, colour) for name, words, colour, *_ in WIDGETS if re.search(words, text)
                   and not (kind == "slot" or (name in SIGNS and kind in ("bar", "panel")))), None)
    if widget:
        return widget[0], free or next(iter(bound.values()), widget[1]), True
    default = {"bar": "#c93b46", "slot": "#5d6072", "panel": "#4a5478"}.get(kind or "", "#3a78c4")
    if kind == "bar" and re.search(r"mana", text):
        default = "#3a78c4"
    return kind or "button", free or next(iter(bound.values()), default), kind is not None


def _rounded(w: int, h: int, inset: int, radius: int) -> NDArray[np.bool_]:
    y, x = np.mgrid[0:h, 0:w]
    dx = np.maximum(np.maximum(inset + radius - x - 0.5, x + 0.5 - (w - inset - radius)), 0)
    dy = np.maximum(np.maximum(inset + radius - y - 0.5, y + 0.5 - (h - inset - radius)), 0)
    box = (x >= inset) & (x < w - inset) & (y >= inset) & (y < h - inset)
    return np.asarray(box & (np.hypot(dx, dy) <= radius))


def ui_frames(kind: str, colour: str, w: int, h: int) -> list[tuple[str, NDArray[np.uint8]]]:
    if any(kind == name for name, *_ in WIDGETS):
        return widget_frames(kind, colour, w, h)
    unit = max(1, min(w, h) // 24)
    out = []
    states = {
        "button": ["normal", "hover", "pressed", "disabled"], "panel": ["normal"],
        "slot": ["normal", "selected"], "bar": ["empty", "p25", "p50", "p75", "full"],
    }[kind]
    if kind == "bar":
        h = max(8, min(h, w // 5))
        unit = max(1, h // 10)
    for state in states:
        base = {"disabled": "#7b7d88"}.get(state, colour)
        tones = [np.array([*parse_hex(c), 255]) for c in ramp(base, 5)]
        line = np.array([*parse_hex("#1b1526"), 255])
        img = np.zeros((h, w, 4))
        radius = max(1, min(w, h) // (6 if kind != "slot" else 10))
        push = unit if state == "pressed" else 0
        shapes = [_rounded(w, h, unit * i, max(radius - unit * i, 0)) for i in range(4)]
        img[shapes[0]] = line
        fill = 3 if state == "hover" else (1 if state == "pressed" else 2)
        if kind in ("button", "panel"):
            img[shapes[1]] = tones[fill]
            rows = np.arange(h)[:, None] * np.ones((1, w))
            img[shapes[1] & (rows >= h - 3 * unit + push)] = tones[max(fill - 2, 0)]
            img[shapes[1] & ~shapes[2] & (rows < h // 2)] = tones[4 if state != "pressed" else 0]
            if kind == "panel":
                img[shapes[3]] = tones[1]
        elif kind == "slot":
            edge = np.array([*parse_hex("#ffd75a"), 255]) if state == "selected" else tones[3]
            img[shapes[1]] = edge
            img[shapes[2]] = tones[0]
            img[shapes[3]] = tones[1]
            img[shapes[3] & (np.arange(h)[:, None] < 5 * unit)] = tones[0]
        else:
            frame = np.array([*parse_hex("#c9ccd8"), 255])
            img[shapes[1]] = frame
            img[shapes[2]] = line
            share = states.index(state) / (len(states) - 1)
            cols = np.arange(w)[None, :] * np.ones((h, 1))
            full = shapes[3] & (cols < 3 * unit + round((w - 6 * unit) * share))
            img[full] = tones[2]
            rows = np.arange(h)[:, None] * np.ones((1, w))
            img[full & (rows < h * 0.45)] = tones[4]
            img[full & (rows > h * 0.65)] = tones[1]
        out.append((state, img.astype(np.uint8)))
    return out
