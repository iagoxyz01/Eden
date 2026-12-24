"""Interface pieces in the line of the anime objects: a dark outline, a metal edge and a cut corner."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from spriteforge.domain.prompt import normalise, read_colors
from spriteforge.pixel.color import ramp
from spriteforge.storage.images import Rgba

_FINE = 4  # drawn larger and then shrunk, for clean edges
_INK, _HOLLOW = "#17141c", "#24202c"
_METAL = ("#5c6278", "#a9b1c4", "#f0f3fa")
_GOLD = ("#a8671a", "#f0b93a", "#fff0a8")
Spot = tuple[float, float]

KINDS = (
    ("bar", r"barra|\bbar\b|\bvida\b|\bmana\b|health|\bhp\b|\bxp\b|energia|progress"),
    ("dialog", r"dialogo|dialog|\bfala\b|balao"),
    ("slot", r"\bslot|inventario|inventory|moldura|\bframe|\bicone|\bicon\b"),
    ("panel", r"painel|janela|panel|window|\bmenu\b|caixa de"),
    ("cursor", r"cursor|ponteiro|pointer"),
    ("button", r"botao|botoes|button"),
)
BARS = (  # what fills the bar, its colour and its sign
    ("mana", r"mana|magia|magic", "#3a78e0", "drop"),
    ("xp", r"\bxp\b|experiencia|experience|nivel|level", "#54b848", "star"),
    ("vida", r"\bvida|health|\bhp\b|\blife\b", "#d8283c", "heart"),
    ("energia", r"", "#f0a52a", "bolt"),
)
SIGNS = (
    ("play", r"jogar|\bplay\b|iniciar|comecar|start|continuar|resume"),
    ("pause", r"pausa|pausar|pause"),
    ("close", r"fechar|\bsair\b|cancelar|close|\bexit|cancel"),
    ("check", r"confirmar|\bok\b|aceitar|confirm|accept"),
    ("plus", r"\bmais\b|adicionar|\bplus\b|\badd\b"),
    ("minus", r"\bmenos\b|minus"),
    ("back", r"voltar|\bback\b|esquerda|anterior|\bleft\b"),
    ("next", r"proximo|avancar|\bnext\b|direita|\bright\b"),
    ("home", r"\binicio\b|\bhome\b"),
    ("gear", r"configura|ajustes|opcoes|settings|options"),
    ("star", r"estrela|\bstar\b"),
    ("heart", r"coracao|heart"),
)


def find(prompt: str) -> str | None:
    text = normalise(prompt)
    return next((k for k, words in KINDS if re.search(words, text)), None)


def _star(points: int, outer: float, inner: float) -> list[Spot]:
    turn = np.linspace(-math.pi / 2, 1.5 * math.pi, points * 2, endpoint=False)
    reach = [outer, inner] * points
    return [(r * math.cos(a), r * math.sin(a)) for a, r in zip(turn, reach, strict=True)]


def _outlines(sign: str) -> list[list[Spot]]:
    """The shapes of a sign, around 0, 0 and within -1 and 1."""
    if sign == "heart":
        turn = np.linspace(0, 2 * math.pi, 60)
        return [[
            (
                math.sin(a) ** 3,
                (5 * math.cos(2 * a) + 2 * math.cos(3 * a) + math.cos(4 * a) - 13 * math.cos(a)) / 16
                - 0.1,
            )
            for a in turn
        ]]
    if sign == "drop":
        turn = np.linspace(-0.25 * math.pi, 1.25 * math.pi, 40)
        return [[(0, -1), *((0.64 * math.cos(a), 0.34 + 0.64 * math.sin(a)) for a in turn)]]
    if sign == "gear":
        shape = []
        for i in range(8):
            for off, reach in ((-0.3, 0.68), (-0.2, 1), (0.2, 1), (0.3, 0.68)):
                angle = (i + off) * math.pi / 4
                shape.append((reach * math.cos(angle), reach * math.sin(angle)))
        return [shape]
    shapes: dict[str, list[list[Spot]]] = {
        "star": [_star(5, 1, 0.45)],
        "bolt": [[(0.3, -1), (-0.62, 0.16), (-0.08, 0.16), (-0.3, 1), (0.62, -0.2), (0.08, -0.2)]],
        "play": [[(-0.6, -0.9), (0.9, 0), (-0.6, 0.9)]],
        "next": [[(-0.6, -0.9), (0.9, 0), (-0.6, 0.9), (-0.25, 0)]],
        "back": [[(0.6, -0.9), (-0.9, 0), (0.6, 0.9), (0.25, 0)]],
        "pause": [
            [(-0.75, -0.9), (-0.2, -0.9), (-0.2, 0.9), (-0.75, 0.9)],
            [(0.2, -0.9), (0.75, -0.9), (0.75, 0.9), (0.2, 0.9)],
        ],
        "minus": [[(-0.9, -0.25), (0.9, -0.25), (0.9, 0.25), (-0.9, 0.25)]],
        "plus": [[
            (-0.25, -0.9), (0.25, -0.9), (0.25, -0.25), (0.9, -0.25), (0.9, 0.25), (0.25, 0.25),
            (0.25, 0.9), (-0.25, 0.9), (-0.25, 0.25), (-0.9, 0.25), (-0.9, -0.25), (-0.25, -0.25),
        ]],
        "close": [[
            (-0.85, -0.5), (-0.5, -0.85), (0, -0.35), (0.5, -0.85), (0.85, -0.5), (0.35, 0),
            (0.85, 0.5), (0.5, 0.85), (0, 0.35), (-0.5, 0.85), (-0.85, 0.5), (-0.35, 0),
        ]],
        "check": [[
            (-0.95, 0.05), (-0.6, -0.3), (-0.25, 0.05), (0.6, -0.8), (0.95, -0.45), (-0.25, 0.75),
        ]],
        "home": [[
            (0, -0.95), (1, -0.05), (0.7, -0.05), (0.7, 0.85), (0.22, 0.85), (0.22, 0.25),
            (-0.22, 0.25), (-0.22, 0.85), (-0.7, 0.85), (-0.7, -0.05), (-1, -0.05),
        ]],
        "cursor": [[
            (-0.6, -1), (0.75, 0.3), (0.12, 0.36), (0.45, 0.95), (0.12, 1), (-0.18, 0.48), (-0.6, 0.85),
        ]],
    }
    return shapes[sign]


class _Sheet:
    """A drawing at several times its final size."""

    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.image = Image.new("RGBA", (w * _FINE, h * _FINE))
        self.pen = ImageDraw.Draw(self.image)

    def plate(self, inset: float, tone: str, cut: float, box: Sequence[float] | None = None) -> None:
        """A box whose corners are cut off."""
        x0, y0, x1, y1 = box or (0, 0, self.w, self.h)
        x0, y0, x1, y1 = x0 + inset, y0 + inset, x1 - inset, y1 - inset
        if x1 - x0 < 0.5 or y1 - y0 < 0.5:
            return
        c = max(min(cut - inset * 0.59, (x1 - x0) / 2, (y1 - y0) / 2), 0)  # keeps the edge as wide there
        self.shape(
            [(x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c),
             (x1 - c, y1), (x0 + c, y1), (x0, y1 - c), (x0, y0 + c)], tone)  # fmt: skip

    def shape(self, points: Sequence[Spot], tone: str) -> None:
        self.pen.polygon([(x * _FINE, y * _FINE) for x, y in points], fill=tone)

    def band(self, top: float, low: float, tone: str) -> None:
        """A stripe from one side to the other."""
        self.shape([(0, top), (self.w, top), (self.w, low), (0, low)], tone)

    def inside(self, draw: Callable[[_Sheet], None], keep: Callable[[_Sheet], None]) -> None:
        """What ``draw`` makes, only where ``keep`` has drawn."""
        top, mask = _Sheet(self.w, self.h), _Sheet(self.w, self.h)
        draw(top)
        keep(mask)
        alpha = ImageChops.multiply(top.image.getchannel("A"), mask.image.getchannel("A"))
        top.image.putalpha(alpha)
        self.image.alpha_composite(top.image)

    def sign(self, sign: str, at: Spot, size: float, tones: Sequence[str], line: float) -> None:
        """An outlined sign with its lower part in the shade."""
        for shape in _outlines(sign):
            points = [(at[0] + x * size, at[1] + y * size) for x, y in shape]
            fat = [(x * _FINE, y * _FINE) for x, y in [*points, points[0], points[1]]]
            self.pen.line(fat, fill=_INK, width=max(round(line * 2 * _FINE), 1), joint="curve")
        for shape in _outlines(sign):
            points = [(at[0] + x * size, at[1] + y * size) for x, y in shape]

            def body(sheet: _Sheet, points: list[Spot] = points) -> None:
                sheet.shape(points, tones[1])

            def shade(sheet: _Sheet) -> None:
                low, wide = at[1] + 0.25 * size, 2 * size
                sheet.shape([(at[0] - wide, low + size), (at[0] + wide, low - size),
                             (at[0] + wide, low + 3 * size), (at[0] - wide, low + 3 * size)], tones[0])

            body(self)
            self.inside(shade, body)
        if sign == "gear":
            x, y, r = at[0], at[1], 0.34 * size
            self.pen.ellipse([v * _FINE for v in (x - r, y - r, x + r, y + r)], fill=_INK)

    def done(self) -> Rgba:
        soft = np.asarray(self.image).astype(np.float32)
        soft = soft.reshape(self.h, _FINE, self.w, _FINE, 4)
        alpha = soft[..., 3:]
        cover = alpha.mean((1, 3))
        colour = (soft[..., :3] * alpha).mean((1, 3)) / np.maximum(cover, 1e-3)
        made: Rgba = np.rint(np.concatenate([colour, cover], -1)).clip(0, 255).astype(np.uint8)
        made[made[..., 3] == 0] = 0
        return made


def _tones(colour: str) -> tuple[str, str, str]:
    dark, _, body, light = ramp(colour, 4, 0.85)
    return dark, body, light


def _edge(sheet: _Sheet, u: float, cut: float, metal: Sequence[str] = _METAL) -> None:
    """The outline and a metal edge, lit from above."""
    w, h = sheet.w, sheet.h
    sheet.plate(0, _INK, cut)
    sheet.plate(u, metal[0], cut)
    sheet.inside(
        lambda s: s.shape([(0, 0), (w, 0), (w - h * 0.4, h * 0.55), (0, h * 0.7)], metal[1]),
        lambda s: s.plate(u, _INK, cut))
    sheet.inside(lambda s: s.band(0, 1.6 * u, metal[2]),
                 lambda s: s.plate(u, _INK, cut))


def _button(w: int, h: int, colour: str, sign: str | None, state: str) -> Rgba:
    sheet, u = _Sheet(w, h), max(min(w, h) / 26, 0.75)
    cut = min(w, h) * 0.24
    dark, body, light = _tones("#7b7d88" if state == "disabled" else colour)
    _edge(sheet, u, cut, _GOLD if state == "hover" else _METAL)
    sheet.plate(2.6 * u, _INK, cut)
    down = state == "pressed"

    def face(s: _Sheet) -> None:
        s.plate(3.5 * u, _INK, cut)

    sheet.plate(3.5 * u, dark if down else body, cut)
    sheet.inside(lambda s: s.band(h - 7 * u, h, body if down else dark), face)
    if not down:
        sheet.inside(lambda s: s.band(0, 4.6 * u, light), face)
        gloss = [(w * 0.1, 0), (w * 0.1 + h * 0.5, 0), (w * 0.1, h), (w * 0.1 - h * 0.5, h)]
        if state != "disabled":
            sheet.inside(lambda s: s.shape(gloss, light + "66"), face)
    if sign:
        shift = u if down else -u
        tones = ("#8d8f9a", "#b9bbc4") if state == "disabled" else ("#c3c9da", "#ffffff")
        sheet.sign(sign, (w / 2, h / 2 + shift), h * 0.22, tones, 1.4 * u)
    return sheet.done()


def _panel(w: int, h: int, colour: str, tab: bool) -> Rgba:
    sheet, u = _Sheet(w, h), max(min(w, h) / 48, 0.75)
    cut, (dark, body, light) = 6 * u, _tones(colour)
    top = 9 * u if tab else 0.0
    box = (0, top, w, h)
    for inset, tone in ((0, _INK), (u, _METAL[1]), (2.2 * u, _METAL[0]), (3 * u, _INK), (4 * u, dark)):
        sheet.plate(inset, tone, cut, box)
    sheet.inside(lambda s: s.band(top, top + 1.7 * u, _METAL[2]),
                 lambda s: s.plate(u, _INK, cut, box))
    sheet.inside(lambda s: s.band(top, top + 5 * u, body),
                 lambda s: s.plate(4 * u, _INK, cut, box))
    for x, y, a, b in ((0, top, 1, 1), (w, top, -1, 1), (0, h, 1, -1), (w, h, -1, -1)):
        big = [(x, y + 11 * u * b), (x, y + 5 * u * b), (x + 5 * u * a, y), (x + 11 * u * a, y)]
        sheet.shape(big, _INK)
        inner = [(x + a * u, y + 9 * u * b), (x + a * u, y + 5.6 * u * b), (x + 5.6 * u * a, y + b * u),
                 (x + 9 * u * a, y + b * u)]
        sheet.shape(inner, _GOLD[1] if b > 0 else _GOLD[0])
    if tab:
        name = (7 * u, 0, max(w * 0.38, 20 * u), 18 * u)
        for inset, tone in ((0, _INK), (u, _GOLD[1]), (2 * u, _INK), (2.8 * u, body)):
            sheet.plate(inset, tone, 5 * u, name)
        sheet.inside(lambda s: s.band(0, 4 * u, light),
                     lambda s: s.plate(2.8 * u, _INK, 5 * u, name))
        sheet.sign("play", (w - 10 * u, h - 9 * u), 3 * u, _GOLD, u)
    return sheet.done()


def _slot(w: int, h: int, colour: str, chosen: bool) -> Rgba:
    sheet, u = _Sheet(w, h), max(min(w, h) / 32, 0.75)
    cut, (dark, body, _) = min(w, h) * 0.14, _tones(colour)
    _edge(sheet, u, cut, _GOLD if chosen else _METAL)
    sheet.plate(3 * u, _INK, cut)
    sheet.plate(4 * u, body if chosen else dark, cut)

    def well(s: _Sheet) -> None:
        s.plate(4 * u, _INK, cut)

    sheet.inside(lambda s: s.band(0, 6.5 * u, _HOLLOW), well)
    sheet.inside(lambda s: s.band(h - 5 * u, h, body), well)
    return sheet.done()


def _bar(w: int, h: int, colour: str, sign: str, share: float | None, frame: bool = True) -> Rgba:
    """``share`` of the bar filled. The frame and the filling can also be drawn alone."""
    sheet, u = _Sheet(w, h), max(h / 20, 0.6)
    badge = h * 1.02 if w >= 4 * h else 0.0
    box = (badge * 0.62, h * 0.14, w, h * 0.86)
    cut = h * 0.22
    dark, body, light = _tones(colour)
    if frame:
        for inset, tone in ((0, _INK), (u, _METAL[1]), (2.1 * u, _INK), (3 * u, _HOLLOW)):
            sheet.plate(inset, tone, cut, box)
        sheet.inside(lambda s: s.band(0, box[1] + 1.6 * u, _METAL[2]),
                     lambda s: s.plate(u, _INK, cut, box))
    left, right = max(badge, box[0] + 3 * u), w - 3 * u
    if share:
        end, lean = left + (right - left) * share, h * 0.16

        def filled(s: _Sheet) -> None:
            tail = lean if share < 1 else 0
            s.shape([(0, 0), (end + tail, 0), (end - tail, h), (0, h)], _INK)

        def fill(s: _Sheet) -> None:
            s.plate(3 * u, body, cut, box)
            s.inside(lambda t: t.band(h * 0.62, h, dark),
                     lambda t: t.plate(3 * u, _INK, cut, box))
            s.inside(lambda t: t.band(0, h * 0.38, light),
                     lambda t: t.plate(3 * u, _INK, cut, box))

        sheet.inside(fill, filled)
    if frame:
        for i in range(1, 4):  # quarters, to read the bar at a glance
            x = left + (right - left) * i / 4
            top, low = h * 0.66, h * 0.86 - 2 * u
            sheet.shape([(x, top), (x + u, top), (x + u, low), (x, low)], _INK)
        if badge:
            round_ = (0, 0, h, h)
            for inset, tone in ((0, _INK), (u, _METAL[1]), (2.2 * u, _INK), (3 * u, _HOLLOW)):
                sheet.plate(inset, tone, h * 0.3, round_)
            sheet.sign(sign, (h / 2, h / 2), h * 0.25, (dark, body), 0.9 * u)
    return sheet.done()


def frames(prompt: str, w: int, h: int) -> list[tuple[str, Rgba]] | None:
    """Every state of the piece that a text names."""
    kind, text = find(prompt), normalise(prompt)
    if not kind:
        return None
    bound, free = read_colors(prompt)
    colour = free or next(iter(bound.values()), None)
    if kind == "bar":
        _, _, usual, sign = next(b for b in BARS if re.search(b[1], text))
        tall = max(8, min(h, w // 5))
        tint = colour or usual
        levels = [("vazia", 0.0), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("cheia", 1.0)]
        made = [(n, _bar(w, tall, tint, sign, share)) for n, share in levels]
        return [*made, ("preenchimento", _bar(w, tall, tint, sign, 1.0, frame=False))]
    if kind == "button":
        found = next((s for s, words in SIGNS if re.search(words, text)), None)
        states = {"normal": "normal", "foco": "hover", "apertado": "pressed", "desligado": "disabled"}
        return [(n, _button(w, h, colour or "#c2283c", found, s)) for n, s in states.items()]
    if kind == "slot":
        return [("normal", _slot(w, h, colour or "#4a4f63", False)),
                ("escolhido", _slot(w, h, colour or "#7a2433", True))]
    if kind == "cursor":
        sheet, size = _Sheet(w, h), min(w, h) * 0.42
        sheet.sign("cursor", (w / 2, h / 2), size, _tones(colour or "#e4e8f0")[:2], size / 11)
        return [("normal", sheet.done())]
    return [("normal", _panel(w, h, colour or "#4a2433", kind == "dialog"))]
