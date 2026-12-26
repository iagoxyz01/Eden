"""More interface pieces in pixel art, cut from plain shapes and given one same relief.

A piece is a list of states, each a function from the pixel grid to a picture. Every shape gets a dark
outline, a lit upper left rim and a shaded lower right one, so all the pieces look like one set.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import parse_hex, ramp

Mask = NDArray[np.bool_]
Rgba = NDArray[np.uint8]
LINE = "#1b1526"
GOLD, PAPER, STEEL, GREY = "#f2b838", "#f0dcae", "#8f98b0", "#5a5d70"


class Pad:
    """A canvas whose shapes are written on a scale of -1 to 1 of the shorter side."""

    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.half = min(w, h) / 2
        self.unit = max(1, min(w, h) // 32)
        self.wide, self.high = w / 2 / self.half, h / 2 / self.half
        self.x = np.broadcast_to((np.arange(w) + 0.5 - w / 2)[None, :] / self.half, (h, w))
        self.y = np.broadcast_to((np.arange(h) + 0.5 - h / 2)[:, None] / self.half, (h, w))
        self.image: Rgba = np.zeros((h, w, 4), np.uint8)

    def box(self, x0: float, y0: float, x1: float, y1: float, corner: float = 0.0) -> Mask:
        dx = np.maximum(np.maximum(x0 + corner - self.x, self.x - x1 + corner), 0)
        dy = np.maximum(np.maximum(y0 + corner - self.y, self.y - y1 + corner), 0)
        inside = (self.x > x0) & (self.x < x1) & (self.y > y0) & (self.y < y1)
        return np.asarray(inside & (np.hypot(dx, dy) <= max(corner, 1e-6)))

    def disc(self, cx: float, cy: float, r: float) -> Mask:
        return np.asarray(np.hypot(self.x - cx, self.y - cy) < r)

    def shape(self, *points: tuple[float, float]) -> Mask:
        """The inside of a polygon."""
        inside = np.zeros((self.h, self.w), bool)
        for (ax, ay), (bx, by) in zip(points, (*points[1:], points[0]), strict=True):
            if ay != by:
                crosses = (ay > self.y) != (by > self.y)
                inside ^= crosses & (self.x < (bx - ax) * (self.y - ay) / (by - ay) + ax)
        return inside

    def heart(self, cx: float, cy: float, r: float) -> Mask:
        x, y = (self.x - cx) / r * 1.12, (cy - self.y) / r * 1.12 + 0.12
        return np.asarray((x * x + y * y - 1) ** 3 - x * x * y ** 3 < 0)

    def star(self, cx: float, cy: float, r: float) -> Mask:
        tips = [((r if i % 2 == 0 else r * 0.46), np.pi * i / 5) for i in range(10)]
        return self.shape(*((cx + far * np.sin(a), cy + 0.06 * r - far * np.cos(a)) for far, a in tips))

    def moved(self, mask: Mask, dy: int, dx: int) -> Mask:
        out = np.zeros_like(mask)
        h, w = mask.shape
        out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
            mask[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
        return out

    def fill(self, mask: Mask, colour: str) -> None:
        self.image[mask] = (*parse_hex(colour), 255)

    def relief(self, mask: Mask, colour: str, sunk: bool = False, outline: bool = True) -> None:
        """The shape in five tones with its rims; ``sunk`` lights it from below, as a hole."""
        tones, u = ramp(colour, 5), self.unit
        core = mask
        if outline:
            for dy, dx in ((u, 0), (-u, 0), (0, u), (0, -u)):
                core = core & self.moved(mask, dy, dx)
            self.fill(mask, LINE)
        self.fill(core, tones[1] if sunk else colour)
        light = core & ~(self.moved(core, u, 0) & self.moved(core, 0, u))
        shade = core & ~(self.moved(core, -u, 0) & self.moved(core, 0, -u))
        self.fill(light, tones[0 if sunk else 4])
        self.fill(shade & ~light, tones[3 if sunk else 1])


Draw = Callable[[Pad, str, str], None]


def _row(p: Pad, count: int) -> list[tuple[float, float]]:
    """Centres and radius for a row of equal signs that fills the canvas."""
    step = min(2 * p.wide / count, 2 * p.high)
    return [((i - (count - 1) / 2) * step, step * 0.46) for i in range(count)]


def _count(p: Pad) -> int:
    return max(1, min(10, round(p.w / p.h)))


def _hearts(p: Pad, colour: str, state: str) -> None:
    share = {"empty": 0.0, "half": 0.5, "full": 1.0}[state]
    places = _row(p, _count(p))
    for i, (x, r) in enumerate(places):
        whole = p.heart(x, 0, r)
        p.relief(whole, "#3a3648", sunk=True)
        filled = share * len(places) - i
        if filled > 0:
            part = whole if filled >= 1 else whole & (p.x < x)
            p.relief(part, colour)
            p.fill(p.disc(x - r * 0.42, -r * 0.34, r * 0.17), "#ffffff")


def _stars(p: Pad, colour: str, state: str) -> None:
    count = _count(p)
    lit = {"empty": 0, "one": 1, "two": 2,
           "three": 3}[state] if count == 3 else (0 if state == "empty" else count)
    for i, (x, r) in enumerate(_row(p, count)):
        p.relief(p.star(x, 0, r * 1.06), colour if i < lit else "#3a3648", sunk=i >= lit)


def _bubble(p: Pad, colour: str, state: str) -> None:
    w, h = p.wide * 0.97, p.high * 0.95
    body = p.box(-w, -h, w, h - 0.42, 0.34)
    if state == "speech":
        body |= p.shape((-w * 0.55, h - 0.50), (-w * 0.55 + 0.42, h - 0.50), (-w * 0.62, h))
    elif state == "thought":
        body |= p.disc(-w * 0.50, h - 0.30, 0.17) | p.disc(-w * 0.72, h - 0.10, 0.10)
    else:  # a shout: the border has points all round
        angle = np.arctan2(p.y + 0.21, p.x * h / w)
        far = np.hypot(p.x / w, (p.y + 0.02) / h)
        body = far < 0.80 + 0.19 * np.abs(((angle * 7 / np.pi) % 1) * 2 - 1)
    p.relief(body, colour)


def _parchment(p: Pad, colour: str, state: str) -> None:
    w, h = p.wide * 0.97, p.high * 0.97
    wave = 0.03 * np.sin(p.y * 9) + 0.02 * np.sin(p.y * 23)
    sheet = (np.abs(p.x) < w - 0.16 + wave) & (np.abs(p.y) < h - 0.12)
    p.relief(np.asarray(sheet), colour)
    tones = ramp(colour, 5)
    p.fill(np.asarray(sheet & (np.abs(p.y) > h - 0.36) & (np.abs(p.x) < w - 0.24)), tones[1])
    for y in (-h + 0.14, h - 0.14):
        p.relief(p.box(-w, y - 0.14, w, y + 0.14, 0.12), colour)


def _ribbon(p: Pad, colour: str, state: str) -> None:
    w, h = p.wide * 0.98, min(p.high * 0.90, 0.72)
    tail, dark = 0.52, ramp(colour, 5)[1]
    for side in (-1, 1):
        p.relief(p.shape((side * w, -h + 0.30), (side * (w - tail), -h + 0.30), (side * (w - tail), h),
                         (side * w, h), (side * (w - 0.24), 0.15)), dark)
        p.fill(p.shape((side * (w - tail), h - 0.28), (side * (w - tail - 0.20), h - 0.28),
                       (side * (w - tail), h)), LINE)
    p.relief(p.box(-w + tail - 0.20, -h, w - tail + 0.20, h - 0.28), colour)


def _checkbox(p: Pad, colour: str, state: str) -> None:
    p.relief(p.box(-0.86, -0.86, 0.86, 0.86, 0.20), STEEL)
    p.relief(p.box(-0.62, -0.62, 0.62, 0.62, 0.10), "#3a3d50", sunk=True)
    if state == "on":
        p.relief(p.shape((-0.70, -0.02), (-0.42, -0.30), (-0.14, 0.02), (0.56, -0.86), (0.86, -0.58),
                         (-0.12, 0.60)),
                 colour)


def _toggle(p: Pad, colour: str, state: str) -> None:
    w, h = min(p.wide * 0.96, 1.7), 0.62 if p.wide > 1.2 else 0.46
    w = max(w, h + 0.4)
    p.relief(p.box(-w, -h, w, h, h), colour if state == "on" else GREY, sunk=True)
    p.relief(p.disc((w - h) if state == "on" else h - w, 0, h * 1.12), "#e8eaf2")


def _slider(p: Pad, colour: str, state: str) -> None:
    w = p.wide * 0.94
    at = {"low": -0.7, "middle": 0.0, "high": 0.7}[state] * (w - 0.2)
    p.relief(p.box(-w, -0.24, w, 0.24, 0.22), "#3a3d50", sunk=True)
    p.relief(p.box(-w, -0.24, at, 0.24, 0.22), colour)
    p.relief(p.box(at - 0.30, -0.72, at + 0.30, 0.72, 0.18), "#e8eaf2")


def _cursor(p: Pad, colour: str, state: str) -> None:
    if state == "arrow":
        p.relief(p.shape((-0.66, -0.94), (0.66, 0.28), (0.12, 0.34), (0.44, 0.84), (0.16, 0.96), (-0.16,
                                                                                                  0.44),
                         (-0.66, 0.80)), colour)
        return
    palm = p.box(-0.40, 0.02, 0.62, 0.94, 0.22)
    pointing = state == "point"
    for i, x in enumerate((-0.27, 0.02, 0.28, 0.52)):
        top = -0.10 if pointing or state == "grab" else -0.62 + 0.10 * abs(i - 1)
        if i == 0 and pointing:
            top = -0.94
        palm |= p.box(x - 0.15, top, x + 0.15, 0.40, 0.14)
    palm |= p.shape((-0.72, 0.18), (-0.50, 0.06), (-0.22, 0.44), (-0.22, 0.80))
    p.relief(palm, colour)
    for x in (-0.12, 0.15, 0.40):
        p.fill(p.box(x - 0.03, -0.02, x + 0.03, 0.30), LINE)


def _arrow(p: Pad, colour: str, state: str) -> None:
    off = state == "disabled"
    p.relief(p.box(-0.92, -0.92, 0.92, 0.92, 0.26), GREY if off else colour, sunk=state == "pressed")
    chevron = p.shape((-0.40, -0.36), (-0.16, -0.60), (0.44, 0.0), (-0.16, 0.60), (-0.40, 0.36), (-0.04,
                                                                                                  0.0))
    p.relief(chevron, STEEL if off else "#f4f4fa")


def _dpad(p: Pad, colour: str, state: str) -> None:
    p.relief(p.box(-0.95, -0.34, 0.95, 0.34, 0.10) | p.box(-0.34, -0.95, 0.34, 0.95, 0.10), colour)
    signs = {"up": (0, -1), "right": (1, 0), "down": (0, 1), "left": (-1, 0)}
    for name, (dx, dy) in signs.items():
        tip = p.shape((dx * 0.80, dy * 0.80), (dx * 0.50 - dy * 0.19, dy * 0.50 + dx * 0.19),
                      (dx * 0.50 + dy * 0.19, dy * 0.50 - dx * 0.19))
        p.fill(tip, "#ffe07a" if name == state else ramp(colour, 5)[4])
    p.relief(p.disc(0, 0, 0.20), colour, sunk=True, outline=False)


def _stick(p: Pad, colour: str, state: str) -> None:
    p.relief(p.disc(0, 0, 0.96), "#4a4d60", sunk=True)
    p.fill(p.disc(0, 0, 0.72) & ~p.disc(0, 0, 0.66), "#6a6e84")
    dx, dy = {"center": (0.0, 0.0), "up": (0.0, -0.34), "right": (0.34, 0.0), "down": (0.0, 0.34),
              "left": (-0.34, 0.0)}[state]
    p.relief(p.disc(dx, dy, 0.52), colour)
    p.fill(p.disc(dx - 0.18, dy - 0.20, 0.10), "#ffffff")


def _keycap(p: Pad, colour: str, state: str) -> None:
    w, h, push = p.wide * 0.94, p.high * 0.94, 0.14 if state == "pressed" else 0.0
    p.relief(p.box(-w, -h + push, w, h, 0.20), ramp(colour, 5)[1])
    p.relief(p.box(-w + 0.14, -h + push + 0.04, w - 0.14, h - 0.34 + push, 0.16), colour)


def _minimap(p: Pad, colour: str, state: str) -> None:
    p.relief(p.disc(0, 0, 0.97), colour)
    p.relief(p.disc(0, 0, 0.78), "#4f9a50", sunk=True)
    ground = p.disc(0, 0, 0.72)
    p.fill(ground & (np.abs(p.y - 0.30 * np.sin(p.x * 3 + 0.6) - 0.16) < 0.11), "#4a9ad4")
    p.fill(ground & (np.abs(p.x + 0.16 - 0.22 * np.sin(p.y * 2.4)) < 0.055), "#d8b878")
    for x, y in ((0.40, -0.32), (0.28, -0.44), (-0.50, -0.20), (-0.44, 0.50), (0.44, 0.52)):
        p.fill(p.disc(x, y, 0.10), "#2f6a45")
    p.relief(p.shape((0.02, -0.26), (0.20, 0.16), (0.02, 0.06), (-0.16, 0.16)), "#f4f4fa")
    for a in range(4):
        dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[a]
        p.relief(p.disc(dx * 0.86, dy * 0.86, 0.12), "#d8323c" if a == 0 else GOLD)


def _dial(p: Pad, colour: str, state: str) -> None:
    share = {"empty": 0.0, "p25": 0.25, "p50": 0.5, "p75": 0.75, "full": 1.0}[state]
    p.relief(p.disc(0, 0, 0.96), STEEL)
    p.relief(p.disc(0, 0, 0.78), "#2c2e40", sunk=True)
    turn = (np.arctan2(p.x, -p.y) / (2 * np.pi)) % 1
    p.relief(p.disc(0, 0, 0.70) & (turn < share), colour, outline=False)
    p.relief(p.disc(0, 0, 0.34), STEEL)


def _orb(p: Pad, colour: str, state: str) -> None:
    share = {"empty": 0.0, "p25": 0.25, "p50": 0.5, "p75": 0.75, "full": 1.0}[state]
    p.relief(p.disc(0, 0, 0.97), GOLD)
    glass = p.disc(0, 0, 0.77)
    p.relief(glass, "#2c2438", sunk=True)
    level = 0.72 - 1.44 * share + 0.04 * np.sin(p.x * 9)
    wet = np.asarray(p.disc(0, 0, 0.72) & (p.y > level))
    tones = ramp(colour, 5)
    p.fill(wet, tones[2])
    p.fill(wet & (np.hypot(p.x + 0.12, p.y + 0.12) > 0.62), tones[1])
    if 0 < share < 1:
        p.fill(wet & (p.y < level + 0.12), tones[4])
    p.fill(p.disc(-0.32, -0.36, 0.13), "#ffffff")


def _crosshair(p: Pad, colour: str, state: str) -> None:
    gap = 0.22 if state == "locked" else 0.34
    marks = p.disc(0, 0, 0.74) & ~p.disc(0, 0, 0.56)
    for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        a, b = sorted((dx * gap, dx * 0.96)) if dx else (-0.09, 0.09)
        c, d = sorted((dy * gap, dy * 0.96)) if dy else (-0.09, 0.09)
        marks |= p.box(a, c, b, d)
    p.relief(marks, "#e8323c" if state == "locked" else colour)
    p.fill(p.disc(0, 0, 0.09), "#e8323c")


def _tabs(p: Pad, colour: str, state: str) -> None:
    w, h = p.wide * 0.96, p.high * 0.96
    tone = colour if state == "active" else GREY
    p.relief(p.box(-w, -h + (0 if state == "active" else 0.16), w, h + 1.0, 0.30), tone)


def _badge(p: Pad, colour: str, state: str) -> None:
    p.relief(p.disc(0, 0, 0.92), colour)
    p.fill(p.box(-0.13, -0.58, 0.13, 0.14, 0.06) | p.box(-0.13, 0.30, 0.13, 0.56, 0.06), "#ffffff")


_CLOSE = ((-0.55, -0.30), (-0.30, -0.55), (0.0, -0.25), (0.30, -0.55), (0.55, -0.30), (0.25, 0.0),
          (0.55, 0.30),
          (0.30, 0.55), (0.0, 0.25), (-0.30, 0.55), (-0.55, 0.30), (-0.25, 0.0))


def _signed(sign: str) -> Draw:
    """A square button with a drawn sign, which needs no words."""

    def draw(p: Pad, colour: str, state: str) -> None:
        p.relief(p.box(-0.94, -0.94, 0.94, 0.94, 0.26), GREY if state == "disabled" else colour,
                 sunk=state == "pressed")
        marks: dict[str, Callable[[], NDArray[np.bool_]]] = {
            "close": lambda: p.shape(*_CLOSE), "play": lambda: p.shape((-0.38, -0.58), (0.58, 0.0),
                                                                       (-0.38, 0.58)),
            "pause": lambda: p.box(-0.48, -0.54, -0.12, 0.54) | p.box(0.12, -0.54, 0.48, 0.54),
            "plus": lambda: p.box(-0.56, -0.17, 0.56, 0.17) | p.box(-0.17, -0.56, 0.17, 0.56),
            "minus": lambda: p.box(-0.56, -0.17, 0.56, 0.17),
            "home": lambda: p.shape((0, -0.64), (0.66, 0.0), (-0.66, 0.0)) | (
                p.box(-0.44, -0.04, 0.44, 0.56) & ~p.box(-0.13, 0.14, 0.13, 0.56)),
            "menu": lambda: p.box(-0.56, -0.50, 0.56, -0.26) | p.box(-0.56, -0.12, 0.56, 0.12)
            | p.box(-0.56, 0.26, 0.56, 0.50),
            "sound": lambda: p.box(-0.62, -0.20, -0.30, 0.20) | p.shape(
                (-0.34, -0.20), (0.02, -0.52), (0.02, 0.52), (-0.34, 0.20)) | (
                p.disc(0.0, 0, 0.62) & ~p.disc(0.0, 0, 0.44) & (p.x > 0.24) & (np.abs(p.y) < p.x)),
            "gear": lambda: np.asarray(np.hypot(p.x, p.y) < 0.46 + 0.16 * (
                np.cos(8 * np.arctan2(p.y, p.x)) > 0)) & ~p.disc(0, 0, 0.20),
            "back": lambda: p.shape((-0.62, 0), (-0.02, -0.52), (-0.02, -0.20), (0.56, -0.20), (0.56,
                                                                                                0.20),
                                    (-0.02, 0.20), (-0.02, 0.52)),
        }
        p.relief(np.asarray(marks[sign]()), "#f4f4fa" if state != "disabled" else STEEL)

    return draw


# Signs of a button. A panel, a bar or a slot named with one of these words stays what it is.
SIGNS = frozenset({"close", "play", "pause", "plus", "minus", "home", "gear", "sound", "back", "menu",
                   "arrow", "tab",
                   "badge"})
PRESS = ("normal", "pressed", "disabled")
LEVELS = ("empty", "p25", "p50", "p75", "full")
# name, words without accents, colour, states, how to draw it
WIDGETS: list[tuple[str, str, str, tuple[str, ...], Draw]] = [
    ("hearts", r"\bcoracao|\bcoracoes|\bhearts?\b", "#e0384a", ("empty", "half", "full"), _hearts),
    ("stars", r"\bestrelas?\b|\bstars?\b|avaliacao", "#f4c02c", ("empty", "one", "two", "three"),
     _stars),
    ("bubble", r"bala\w* de (?:fala|dialogo|pensamento)|balao\b|baloes|speech|bubble", "#f6f4ee",
     ("speech", "thought", "shout"), _bubble),
    ("parchment", r"pergaminho|\bparchment|\bscroll\b|papel antigo", PAPER, ("normal",), _parchment),
    ("ribbon", r"\bfaixa|\bfita\b|\bribbon|\bbanner|titulo", "#c8323c", ("normal",), _ribbon),
    ("checkbox", r"caixa de selecao|check ?box|marcador", "#4fc060", ("off", "on"), _checkbox),
    ("toggle", r"interruptor|liga.?desliga|\btoggle|\bswitch", "#4fc060", ("off", "on"), _toggle),
    ("slider", r"deslizante|\bslider|controle de volume", "#3a9ad8", ("low", "middle", "high"), _slider),
    ("cursor", r"\bcursor|ponteiro|\bpointer|mouse", "#f4f4fa", ("arrow", "point", "open", "grab"),
     _cursor),
    ("dpad", r"direcional|d.?pad|setas do controle|\bgamepad", "#4a4d60",
     ("center", "up", "right", "down", "left"), _dpad),
    ("stick", r"joystick|analogico|virtual stick", "#d8424a", ("center", "up", "right", "down", "left"),
     _stick),
    ("keycap", r"\btecla|\bkeycap|keyboard key", "#e4e6ee", ("normal", "pressed"), _keycap),
    ("minimap", r"mini.?mapa?|\bradar", GOLD, ("normal",), _minimap),
    ("orb", r"\borbe|\besfera de|\borb\b|\bglobe", "#d8323c", LEVELS, _orb),
    ("dial", r"recarga|cooldown|medidor redondo|relogio de|circular|\bdial\b", "#3a9ad8", LEVELS, _dial),
    ("crosshair", r"\bmira\b|crosshair|reticle|\balvo\b", "#f4f4fa", ("normal", "locked"), _crosshair),
    ("tab", r"\babas?\b|\btabs?\b", "#3a78c4", ("inactive", "active"), _tabs),
    ("badge", r"notificacao|\bbadge|\baviso|\balerta|\bexclamacao", "#e0383f", ("normal",), _badge),
    ("close", r"\bfechar|\bclose\b|botao x\b|cancelar", "#d8424a", PRESS, _signed("close")),
    ("play", r"\bjogar|\bplay\b|iniciar", "#4fae54", PRESS, _signed("play")),
    ("pause", r"\bpausa|\bpausar|\bpause", "#3a78c4", PRESS, _signed("pause")),
    ("plus", r"botao (?:de )?mais|\bplus\b|adicionar", "#4fae54", PRESS, _signed("plus")),
    ("minus", r"botao (?:de )?menos|\bminus\b|remover", "#d8424a", PRESS, _signed("minus")),
    ("home", r"tela inicial|\binicio\b|\bhome\b", "#3a78c4", PRESS, _signed("home")),
    ("gear", r"configurac\w+|\bajustes|opcoes|settings|options", "#7a7f94", PRESS, _signed("gear")),
    ("sound", r"botao de (?:som|musica|volume)|\bsound button", "#8a5ad0", PRESS, _signed("sound")),
    ("back", r"\bvoltar|\bback button", "#e08a34", PRESS, _signed("back")),
    ("menu", r"botao (?:de|do) menu|menu button|hamburger", "#3a78c4", PRESS, _signed("menu")),
    ("arrow", r"\bsetas?\b|\barrow", "#3a78c4", PRESS, _arrow),
]


def widget_frames(kind: str, colour: str, w: int, h: int) -> list[tuple[str, Rgba]]:
    states, draw = next((states, draw) for name, _, _, states, draw in WIDGETS if name == kind)
    if kind == "stars" and _count(Pad(w, h)) != 3:
        states = ("empty", "full")
    out = []
    for state in states:
        pad = Pad(w, h)
        draw(pad, colour, state)
        out.append((state, pad.image))
    return out
