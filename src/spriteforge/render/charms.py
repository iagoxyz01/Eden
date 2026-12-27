"""Yet more effects in pixel art: signs over a head, marks of a blow, curses, light and weather.

The same rules as ``spells``: each one gives the heat of each pixel at ``u`` of a loop or ``v`` of a run.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from spriteforge.render.spells import TAU, Grid, Heat, Spell, _dot, _line, _none

FLAMES = ["#7c2424", "#c9402a", "#f08a2c", "#ffd75a", "#fff6cf"]


def portal(g: Grid, u: float, v: float) -> Heat:
    """A door to another place: a tall whirl with a rim that flickers."""
    x, y = g.x / 0.62, g.y / 0.92
    far, turn = np.hypot(x, y), np.arctan2(y, x)
    arms = 0.5 + 0.5 * np.sin(3 * turn + 8 * far - TAU * u)
    deep = 0.62 * arms * np.clip(far * 1.5, 0, 1) + 0.9 * np.clip(0.30 - far, 0, 1)
    inner = np.where(far < 0.84, 0.16 + deep, 0)
    rim = 1.25 - np.abs(far - 0.88 - 0.035 * np.sin(7 * turn + TAU * u)) / 0.12
    heat = np.maximum(inner, rim)
    for i in range(8):  # sparks that are pulled in
        t = (u + g.parts[i, 0]) % 1
        a = TAU * g.parts[i, 1] + 1.5 * t
        x0, y0 = 0.95 * (1 - 0.6 * t) * np.cos(a), 0.98 * (1 - 0.5 * t) * np.sin(a)
        heat = np.maximum(heat, _dot(g, x0, y0, 0.05 * np.sin(np.pi * t) + 0.004))
    return heat


def _pop(v: float) -> float:
    """The size of a sign that jumps out, overshoots and stays."""
    return float(min(1.0, 5 * v) * (1 + 0.35 * np.sin(np.pi * min(1.0, 5 * v)) * (v < 0.2)))


def _inside(g: Grid, points: list[tuple[float, float]]) -> Heat:
    """Where a polygon covers the canvas."""
    on = np.zeros(g.x.shape, bool)
    for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1], strict=True):
        if ay != by:
            on ^= ((ay > g.y) != (by > g.y)) & (g.x < (bx - ax) * (g.y - ay) / (by - ay) + ax)
    return on


# --- signs over a head ------------------------------------------------------------------------------
def alert(g: Grid, u: float, v: float) -> Heat:
    k = _pop(v)
    top, low = -0.85 * k, 0.28 * k
    t = np.clip((g.y - top) / max(low - top, 0.02), 0, 1)
    bar = (g.y > top) & (g.y < low) & (np.abs(g.x) < (0.26 - 0.13 * t) * k)
    dot = np.hypot(g.x, g.y - 0.62 * k) < 0.17 * k
    heat = np.where(bar | dot, 0.95 - 0.5 * (g.x > 0.05), 0)
    for i in range(6):  # short strokes round it, only while it jumps
        a = np.pi * (1.10 + 0.80 * i / 5)
        far = 0.55 + 0.9 * v
        if v < 0.45:
            heat = np.maximum(heat, _line(g, far * np.cos(a), 0.1 + far * np.sin(a),
                                          1.25 * far * np.cos(a), 0.1 + 1.25 * far * np.sin(a), 0.05,
                                          0.02))
    return heat


def question(g: Grid, u: float, v: float) -> Heat:
    k = _pop(v)
    tilt = 0.10 * np.sin(TAU * v)
    heat = _none(g)
    path = [(0.36 * np.cos(a), -0.42 + 0.36 * np.sin(a)) for a in np.linspace(-np.pi, 0.35 * np.pi, 12)]
    path += [(0.04, 0.10), (0.0, 0.30)]
    for (ax, ay), (bx, by) in pairwise(path):
        heat = np.maximum(heat, _line(g, (ax - tilt * ay) * k, ay * k, (bx - tilt * by) * k, by * k,
                                      0.15 * k))
    dot = 1.2 - np.hypot(g.x, g.y - 0.66 * k) / max(0.15 * k, 0.02)
    heat = np.maximum(heat, dot)
    return np.where(heat > 0.25, 0.95 - 0.35 * (g.x > 0.08), 0)


def anger(g: Grid, u: float, v: float) -> Heat:
    """The mark of a throbbing vein: four bent strokes round a gap."""
    k = 0.82 + 0.16 * np.sin(TAU * u)
    heat = _none(g)
    for sx in (-1, 1):
        for sy in (-1, 1):
            corner = (0.20 * sx * k, 0.20 * sy * k)
            for end in ((0.86 * sx * k, 0.30 * sy * k), (0.30 * sx * k, 0.86 * sy * k)):
                heat = np.maximum(heat, _line(g, *corner, *end, 0.17 * k, 0.07 * k))
    return np.where(heat > 0.2, 0.62 + 0.35 * (g.y < 0), 0)


def idea(g: Grid, u: float, v: float) -> Heat:
    lit = 0.5 + 0.5 * np.sin(TAU * u)
    bulb = np.hypot(g.x, g.y + 0.16) < 0.42
    neck = (np.abs(g.x) < 0.24 - 0.10 * np.clip(g.y - 0.2, 0, 1)) & (g.y > 0.1) & (g.y < 0.42)
    heat = np.where(bulb | neck, 0.95 + 0.15 * lit - 0.35 * np.hypot(g.x + 0.12, g.y + 0.28), 0)
    base = (np.abs(g.x) < 0.20) & (g.y > 0.42) & (g.y < 0.70)
    heat = np.where(base, np.where((g.y * 11).astype(int) % 2, 0.15, 0.40), heat)
    for i in range(7):
        a = np.pi * (0.95 + 1.10 * i / 6)
        one, two = 0.56, 0.72 + 0.14 * lit
        heat = np.maximum(heat, _line(g, one * np.cos(a), -0.16 + one * np.sin(a), two * np.cos(a),
                                      -0.16 + two * np.sin(a), 0.055, 0.03))
    return heat


def sweat(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i, (x0, lean) in enumerate(((-0.45, -0.35), (0.0, 0.0), (0.45, 0.35))):
        t = (u + i / 3) % 1
        x, y = x0 + lean * t, 0.45 - 1.6 * t + 1.45 * t * t
        size = 0.20 * np.sin(np.pi * min(1, t * 1.1 + 0.05)) ** 0.5
        heat = np.maximum(heat, _dot(g, x, y, size, 0.95))
        heat = np.maximum(heat, _line(g, x, y, x - lean * 0.5, y - size * 2.2, size * 0.75, 0.015) * 0.9)
    return heat


def target(g: Grid, u: float, v: float) -> Heat:
    k = 0.74 + 0.10 * np.sin(TAU * u)
    spin = g.a + TAU * u / 4
    ring = (np.abs(g.r - k) < 0.075) & (np.abs(np.cos(2 * spin)) > 0.28)
    marks = (g.r > k * 0.52) & (g.r < k * 1.24) & (np.minimum(np.abs(g.x), np.abs(g.y)) < 0.05)
    dot = g.r < 0.085
    return np.where(dot, 1.05, np.where(ring, 0.85, np.where(marks, 0.60, 0)))


# --- the marks of a blow ----------------------------------------------------------------------------
def claw(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(3):
        late = 0.10 * i
        head, tail = np.clip((v - late) / 0.28, 0, 1), np.clip((v - late - 0.38) / 0.40, 0, 1)
        if head <= tail:
            continue
        for a, b in zip(np.linspace(tail, head, 9), np.linspace(tail, head, 9)[1:], strict=False):
            one, two = ((-0.62 + 0.42 * i + 0.62 * t - 0.22 * np.sin(np.pi * t),
                         -0.82 + 1.60 * t) for t in (float(a), float(b)))
            wide = 0.115 * float(np.sin(np.pi * np.clip(0.08 + 0.86 * a, 0, 1))) * (1.1 - 0.5 * v)
            heat = np.maximum(heat, _line(g, *one, *two, wide))
    return heat


def bite(g: Grid, u: float, v: float) -> Heat:
    """Two rows of teeth that close, then a flash."""
    shut = min(1.0, v / 0.42) ** 1.6
    gap = 0.62 * (1 - shut)
    fade = np.clip((1.05 - v) * 3.2, 0, 1)
    heat = _none(g)
    for sign in (-1, 1):
        edge = sign * (gap + 0.10 + 0.32 * (1 - g.x * g.x))  # the gum, a curve
        deep = (edge - g.y) * sign
        reach = 0.12 + 0.34 * np.abs(((g.x * 3.4 + 0.5 * (sign > 0)) % 1) - 0.5) * 2
        on = (deep > 0) & (deep < reach) & (np.abs(g.x) < 0.80)
        heat = np.where(on, np.where(deep < 0.13, 0.30, 1.1 - 0.7 * deep), heat)
    if v > 0.40:
        rays = np.abs(np.cos(3 * g.a + 0.5)) ** 6
        heat = np.maximum(heat, ((0.25 + 0.75 * rays) * (1.2 - v) - g.r) * 5 * (v < 0.72))
    return heat * fade


def shards(g: Grid, u: float, v: float) -> Heat:
    heat = np.where(v < 0.2, 1.2 - g.r / 0.45, 0) if v < 0.2 else _none(g)
    for i in range(15):
        a = TAU * (i + 0.7 * g.parts[i, 0]) / 15
        out = (0.35 + 0.75 * g.parts[i, 1]) * (1 - (1 - v) ** 2.2)
        x, y = out * np.cos(a), out * np.sin(a) + 0.35 * v * v
        size, spin = (0.12 + 0.13 * g.parts[i, 2]) * (1.15 - 0.75 * v), TAU * (g.parts[i, 3] + v)
        piece = [
            (x + size * f * np.cos(spin + b), y + size * f * np.sin(spin + b))
            for b, f in ((0, 1.35), (2.3, 0.75), (3.9, 0.95))
        ]
        shine = 0.55 + 0.5 * abs(np.cos(spin + i))
        heat = np.where(_inside(g, piece), shine, heat)
    return heat * np.clip((1.05 - v) * 4, 0, 1)


def crack(g: Grid, u: float, v: float) -> Heat:
    """The ground splits, seen a little from above, and the light below goes out."""
    grow, heat = min(1.0, v / 0.35), _none(g)
    fade = np.clip((1.05 - v) * 2.4, 0, 1)
    for i in range(7):
        a = TAU * (i + 0.5 * g.parts[i, 0]) / 7
        x, y = 0.0, 0.1
        for j in range(4):
            if grow * 4 <= j:
                break
            bend = a + 0.75 * (g.parts[i, 1 + j % 3] - 0.5) * (1 if j % 2 else -1) * 1.6
            step = 0.27 * min(1.0, grow * 4 - j)
            nx, ny = x + step * np.cos(bend), y + step * np.sin(bend) * 0.58
            wide = 0.105 * (1 - 0.23 * j)
            heat = np.maximum(heat, _line(g, x, y, nx, ny, wide, wide * 0.7))
            if j == 1:
                heat = np.maximum(heat, 0.8 * _line(g, x, y, x + 0.20 * np.cos(bend + 1),
                                                    y + 0.13 * np.sin(bend + 1), 0.05, 0.015))
            x, y = nx, ny
    return heat * fade


def splat(g: Grid, u: float, v: float) -> Heat:
    """A thick drop that hits and runs: blood, ink, slime or paint, as its colour says."""
    grow = 1 - (1 - min(1.0, v / 0.4)) ** 3
    edge = 0.46 + 0.10 * np.cos(5 * g.a + 1) + 0.07 * np.cos(9 * g.a + 2.2)
    heat = np.where(g.r < edge * grow, 0.72, 0)
    for i in range(12):
        a = TAU * (i + 0.6 * g.parts[i, 0]) / 12
        far = (0.55 + 0.42 * g.parts[i, 1]) * grow
        x, y = far * np.cos(a), far * np.sin(a)
        size = 0.055 + 0.07 * g.parts[i, 2]
        spot = np.hypot(g.x - x, g.y - y) < size
        neck = _line(g, x * 0.45, y * 0.45, x, y, 0.09, size * 0.5) > 0.2
        heat = np.where(spot | (neck & (i % 2 == 0)), 0.66, heat)
    run = np.clip((v - 0.35) / 0.65, 0, 1)
    for i, x in enumerate((-0.27, 0.02, 0.29)):
        low = 0.25 + run * (0.30 + 0.18 * i % 0.4)
        heat = np.where((np.abs(g.x - x) < 0.062) & (g.y > 0) & (g.y < low), 0.66, heat)
        heat = np.where(np.hypot(g.x - x, g.y - low) < 0.080 * min(1, run * 3), 0.66, heat)
    below = np.roll(heat, -max(1, g.x.shape[0] // 24), 0) <= 0
    heat = np.where((heat > 0) & below, 0.40, heat)
    glint = np.hypot(g.x + 0.17, (g.y + 0.20) * 1.6) < 0.115 * grow
    return np.where(glint, 1.1, heat)


def fissure(g: Grid, u: float, v: float) -> Heat:
    """A column of lava that bursts from the floor."""
    rise = np.sin(np.pi * min(1.0, v * 1.12 + 0.05)) ** 0.7
    top = 0.80 - 1.45 * rise
    t = np.clip((g.y - top) / max(0.80 - top, 0.03), 0, 1)
    wide = 0.17 + 0.17 * t**3 + 0.10 * np.clip(1 - 4 * t, 0, 1)
    flow = np.roll(g.noise, -round(v * 2.2 * g.x.shape[0]), 0)
    heat = np.where((g.y > top) & (g.y < 0.84), (1 - np.abs(g.x) / wide) * 1.3 + (flow - 0.45) * 0.9, 0)
    for i in range(13):
        side = (g.parts[i, 0] - 0.5) * 2
        s = np.clip((v - 0.05 - 0.25 * g.parts[i, 1]) / 0.62, 0, 1)
        if 0 < s < 1:
            heat = np.maximum(
                heat,
                _dot(
                    g,
                    0.85 * side * s,
                    0.55 - (2.7 + g.parts[i, 2]) * s + 3.1 * s * s,
                    0.10 * (1.2 - 0.6 * s),
                    1.1 - 0.4 * s,
                ),
            )
    pool = 1.05 - np.hypot(g.x / 0.72, (g.y - 0.82) / 0.14)
    return np.where(g.y > 0.98, 0, np.maximum(heat, pool * rise * 1.2))


def mushroom_cloud(g: Grid, u: float, v: float) -> Heat:
    grow = 1 - (1 - v) ** 2.2
    cool = 0.55 * np.clip(v - 0.35, 0, 1)
    y0 = 0.55 - 1.05 * grow
    lumps = 0.11 * np.cos(7 * g.a) + 0.30 * (g.noise - 0.5)
    cap = 1.25 - np.hypot(g.x / (0.24 + 0.56 * grow), (g.y - y0) / (0.18 + 0.27 * grow)) + lumps
    stem_wide = 0.13 + 0.09 * grow + 0.22 * np.clip(g.y - 0.45, 0, 1)
    stem = np.where((g.y > y0) & (g.y < 0.88), 1.15 - np.abs(g.x) / stem_wide + lumps, 0)
    skirt = 1.0 - np.hypot(g.x / (0.35 + 0.60 * grow), (g.y - 0.80) / 0.16) + lumps
    roll = 0.22 * np.sin(14 * np.hypot(g.x, g.y - y0) - 9 * v)
    heat = np.maximum(cap + np.where(cap > 0, roll, 0), np.maximum(stem, skirt * 0.9)) * (1.12 - cool)
    flash = (0.95 - g.r) * 3 * np.clip(1 - 5 * v, 0, 1)
    gone = np.clip((v - 0.80) / 0.20, 0, 1)
    return np.where(g.noise < gone * 0.95, 0, np.maximum(heat, flash))


# --- light, curses and magic ------------------------------------------------------------------------
def pillar(g: Grid, u: float, v: float) -> Heat:
    wide = 0.40 + 0.03 * np.sin(TAU * u)
    side = np.abs(g.x) / wide
    streaks = 0.16 * np.sin(17 * g.x + 2.0 * np.sin(TAU * u)) + 0.12 * np.sin(5 * g.y - TAU * u)
    heat = np.where((side < 1) & (g.y < 0.78), 1.12 - 0.72 * side + streaks, 0)
    ring = 1.15 - np.abs(np.hypot(g.x, (g.y - 0.76) * 3.2) - 0.68) / 0.10
    heat = np.maximum(heat, ring)
    for i in range(11):
        t = (u + g.parts[i, 0]) % 1
        x = (g.parts[i, 1] - 0.5) * 1.7
        size = 0.06 * np.sin(np.pi * t)
        heat = np.maximum(heat, _dot(g, x, 0.75 - 1.6 * t, size + 0.005))
    return heat


def dome(g: Grid, u: float, v: float) -> Heat:
    """A bubble that protects, made of six-sided plates that light up in turn."""
    k = 0.90
    far = g.r / k
    bulge = 1 / np.sqrt(np.clip(1.18 - far * far, 0.18, None))
    px, py = g.x * bulge * 2.3, g.y * bulge * 2.3
    # The nearest centre of a honeycomb is the nearer one of two plain grids.
    ax, ay = px - np.round(px), py - np.round(py / 1.732) * 1.732
    bx, by = (px - 0.5) - np.round(px - 0.5), (py - 0.866) - np.round((py - 0.866) / 1.732) * 1.732
    first = np.hypot(ax, ay) < np.hypot(bx, by)
    hx, hy = np.abs(np.where(first, ax, bx)), np.abs(np.where(first, ay, by))
    edge = np.maximum(hx, hx * 0.5 + hy * 0.866)
    beat = np.sin(TAU * u + 2.4 * (px - np.where(first, ax, bx)) + 1.1 * (py - np.where(first, ay, by)))
    seams = np.where((edge > 0.435) & (far < 1), 0.38, 0)
    lit = np.where((edge < 0.40) & (far < 0.96) & (beat > 0.80), 0.24, 0)
    rim = 1.10 - np.abs(far - 0.96) / 0.10
    shine = np.where(np.abs(far - 0.74) < 0.045, 1.05, 0) * (np.abs(g.a + 2.2) < 0.45)
    return np.maximum(np.maximum(seams, lit), np.maximum(rim, shine))


def runes(g: Grid, u: float, v: float) -> Heat:
    """A circle to summon from: two rings, a star and signs that go round."""
    heat = np.maximum(1.05 - np.abs(g.r - 0.90) / 0.055, 0.9 - np.abs(g.r - 0.64) / 0.045)
    turn = TAU * u / 5
    tips = [(0.62 * np.sin(turn + TAU * i / 5), -0.62 * np.cos(turn + TAU * i / 5)) for i in range(5)]
    for i in range(5):
        heat = np.maximum(heat, 0.85 * _line(g, *tips[i], *tips[(i + 2) % 5], 0.040))
    for i in range(10):
        a = -TAU * u / 10 + TAU * i / 10
        x, y = 0.77 * np.sin(a), -0.77 * np.cos(a)
        dx, dy = g.x - x, g.y - y
        along, across = dx * np.sin(a) - dy * np.cos(a), dx * np.cos(a) + dy * np.sin(a)
        stem = (np.abs(across) < 0.022) & (np.abs(along) < 0.075)
        bar = (np.abs(along - (0.035 if i % 2 else -0.03)) < 0.022) & (np.abs(across) < 0.055)
        heat = np.where(stem | bar, 0.95, heat)
    glow = 0.40 * (g.r < 0.22 + 0.04 * np.sin(TAU * u)) + 0.65 * (g.r < 0.12)
    return np.maximum(heat, glow)


def curse(g: Grid, u: float, v: float) -> Heat:
    """A skull in smoke that opens its mouth."""
    y0 = -0.10 + 0.05 * np.sin(TAU * u)
    smoke = _none(g)
    for i in range(12):
        t = (u + i / 12) % 1
        x = 0.62 * np.sin(2.4 * i) * (1 - 0.35 * t)
        smoke = np.maximum(
            smoke,
            0.42 * (1.2 - np.hypot(g.x - x, g.y - 0.75 + 1.45 * t) / (0.30 * np.sin(np.pi * t) + 0.02)),
        )
    heat = np.minimum(smoke, 0.42)
    head = np.hypot(g.x / 0.50, (g.y - y0 + 0.08) / 0.46) < 1
    jaw = (np.abs(g.x) < 0.30) & (g.y > y0 + 0.2) & (g.y < y0 + 0.50)
    drop = 0.10 + 0.05 * np.sin(TAU * u)
    chin = (np.abs(g.x) < 0.24) & (g.y > y0 + 0.50 + drop) & (g.y < y0 + 0.62 + drop)
    heat = np.where(head | jaw | chin, 0.98 - 0.22 * (g.x > 0.18), heat)
    for sign in (-1, 1):
        heat = np.where(np.hypot((g.x - sign * 0.20) / 0.135, (g.y - y0 - 0.02) / 0.155) < 1, 0.14, heat)
    heat = np.where((np.abs(g.x) < 0.05) & (np.abs(g.y - y0 - 0.23) < 0.055), 0.14, heat)
    teeth = (
        (g.y > y0 + 0.37)
        & (g.y < y0 + 0.50)
        & (np.abs(g.x) < 0.30)
        & ((np.abs(g.x) * 9.4 + 0.5) % 1 < 0.28)
    )
    return np.where(teeth, 0.2, heat)


def drain(g: Grid, u: float, v: float) -> Heat:
    """Drops of life pulled from the right to the left, with a glow where they arrive."""
    heat = 1.1 - np.hypot(g.x + 0.62, g.y) / (0.24 + 0.03 * np.sin(TAU * u))
    for k, bend in enumerate((-0.55, 0.0, 0.55)):
        for i in range(7):
            t = (u + i / 7 + 0.05 * k) % 1
            x, y = 0.88 - 1.50 * t, bend * np.sin(np.pi * t) + 0.05 * np.sin(TAU * (t + u))
            size = 0.10 * (0.35 + 0.65 * np.sin(np.pi * t))
            heat = np.maximum(heat, _dot(g, x, y, size, 0.95))
            heat = np.maximum(heat, 0.6 * _line(g, x, y, x + 0.16, y + bend * 0.12, size * 0.6, 0.01))
    return heat


def darkness(g: Grid, u: float, v: float) -> Heat:
    """Hands of shadow that climb from a pool."""
    pool = 0.30 * (np.hypot(g.x / 0.92, (g.y - 0.78) / 0.18) < 1 + 0.06 * np.sin(6 * g.a + TAU * u))
    heat = np.asarray(pool, dtype=float)
    for i, (x0, tall) in enumerate(((-0.62, 0.85), (-0.22, 1.35), (0.24, 1.15), (0.62, 0.75))):
        high = tall * (0.80 + 0.20 * np.sin(TAU * (u + 0.27 * i)))
        px, py = x0, 0.78
        for j in range(1, 7):
            t = j / 6
            x, y = x0 + 0.10 * np.sin(TAU * (u + 0.2 * i) + 3 * t) * t, 0.78 - high * t
            heat = np.maximum(heat, 0.55 * (_line(g, px, py, x, y, 0.13 - 0.07 * t,
                                                  0.12 - 0.07 * t) > 0.2))
            px, py = x, y
        for f in (-0.7, -0.25, 0.25, 0.7):  # the fingers
            tip = (px + 0.17 * np.sin(f), py - 0.19 * np.cos(f))
            heat = np.maximum(heat, 0.72 * (_line(g, px, py, *tip, 0.045, 0.02) > 0.2))
    for i in range(6):
        t = (u + g.parts[i, 0]) % 1
        heat = np.maximum(heat, 0.9 * _dot(g, (g.parts[i, 1] - 0.5) * 1.6, 0.7 - 1.5 * t,
                                           0.05 * np.sin(np.pi * t) + 0.004))
    return heat


def web(g: Grid, u: float, v: float) -> Heat:
    """Thrown, it opens; then it hangs and trembles."""
    grow = 1 - (1 - min(1.0, v / 0.35)) ** 3
    k, spokes = 0.95 * grow, 8
    shake = 0.02 * np.sin(5 * TAU * v) * (1 - v)
    a = g.a + 0.2 + shake
    near = np.abs(((a / TAU * spokes) + 0.5) % 1 - 0.5) * TAU / spokes
    spoke = (near * g.r < 0.030) & (g.r < k)
    sag = 1 - 0.20 * np.sin(near * spokes / 2) ** 2
    rings = np.zeros(g.x.shape, bool)
    for i in (1, 2, 3, 4):
        rings |= np.abs(g.r - k * i / 4.3 * sag) < 0.028
    return np.where(spoke, 0.90, np.where(rings & (g.r < k), 0.68, 0))


def roots(g: Grid, u: float, v: float) -> Heat:
    """Vines that come out of the ground, wind and hold."""
    grow, back = min(1.0, v / 0.45), np.clip((v - 0.82) / 0.18, 0, 1)
    heat = _none(g)
    for i, (x0, lean, tall) in enumerate(((-0.62, 0.62, 1.30), (0.64, -0.60, 1.35), (-0.15, -0.30, 1.05),
                                          (0.22, 0.42, 1.10))):
        reach = grow * (1 - back)
        px, py = x0, 0.88
        for j in range(1, 13):
            t = j / 12
            if t > reach:
                break
            x = x0 + lean * t + 0.17 * np.sin(6.5 * t + 1.6 * i)
            y = 0.88 - tall * np.sin(np.pi / 2 * min(1, t * 1.15)) + 0.35 * max(t - 0.7, 0)
            wide = 0.115 * (1 - 0.72 * t)
            stem = _line(g, px, py, x, y, wide)
            heat = np.where(stem > 0.2, np.where(stem > 0.75, 0.62, 0.36), heat)
            if j % 3 == 0:  # thorns and leaves
                side = 1 if (i + j // 3) % 2 else -1
                leaf = _line(g, x, y, x + side * 0.17, y - 0.10, 0.065, 0.015)
                heat = np.where(leaf > 0.2, 0.90, heat)
            px, py = x, y
    dust = 0.5 * (np.hypot(g.x / 0.85, (g.y - 0.88) / 0.10) < min(1, 6 * v) * (1 - back))
    return np.maximum(heat, dust * 0.5)


def crystals(g: Grid, u: float, v: float) -> Heat:
    """A cluster that grows from the middle, turns to the light and stays."""
    grow = min(1.0, v / 0.40)
    heat = _none(g)
    for i, (a, tall, wide) in enumerate(
        ((-58, 0.85, 0.15), (56, 0.80, 0.15), (-30, 1.20, 0.19), (27, 1.10, 0.18), (-2, 1.60, 0.23))
    ):
        way = np.radians(a)
        long = tall * np.clip(grow * 1.5 - 0.10 * (4 - i), 0, 1)
        dx, dy = g.x, 0.80 - g.y
        along, across = dx * np.sin(way) + dy * np.cos(way), dx * np.cos(way) - dy * np.sin(way)
        edge = wide * np.minimum(np.clip((long - along) / 0.30, 0, 1), 0.72 + 0.4 * np.clip(along, 0, 1))
        on = (along > 0) & (along < long) & (np.abs(across) < edge)
        face = np.where(across < -0.25 * wide, 1.05, np.where(across < 0.35 * wide, 0.72, 0.42))
        heat = np.where(on, face, heat)
    gleam = (v * 2.4) % 1.2 - 0.6
    return np.where((heat > 0) & (np.abs(g.x * 0.7 + g.y * 0.7 - gleam * 1.6) < 0.05) & (v > 0.4), 1.15,
                    heat)


def clock(g: Grid, u: float, v: float) -> Heat:
    heat = np.where(g.r < 0.82, 0.30, 0)
    heat = np.maximum(heat, 1.05 - np.abs(g.r - 0.86) / 0.075)
    for i in range(12):
        a = TAU * i / 12
        long = 0.62 if i % 3 == 0 else 0.70
        heat = np.maximum(heat, 0.9 * _line(g, long * np.cos(a), long * np.sin(a), 0.76 * np.cos(a),
                                            0.76 * np.sin(a), 0.04))
    for a, long, wide in ((TAU * u, 0.60, 0.050), (TAU * 0.12, 0.38, 0.065)):
        heat = np.maximum(heat, 1.1 * (_line(g, 0, 0, long * np.sin(a), -long * np.cos(a), wide) > 0.25))
    return np.maximum(heat, 1.15 * (g.r < 0.08))


def sonic(g: Grid, u: float, v: float) -> Heat:
    """Waves that leave from the left; turn it in the engine."""
    far = np.hypot(g.x + 0.95, g.y)
    angle = np.abs(np.arctan2(g.y, g.x + 0.95))
    heat = _none(g)
    for i in range(4):
        t = (u + i / 4) % 1
        wide = 0.11 * np.sin(np.pi * t) ** 0.6 + 0.005
        heat = np.maximum(heat, np.where(angle < 0.62, 1.15 - np.abs(far - 0.15 - 1.70 * t) / wide,
                                         0) * (1.05 - 0.45 * t))
    return heat


def flame_ring(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    order = sorted(range(18), key=lambda i: np.sin(TAU * i / 18))
    for i in order:  # those in front cover those behind
        a = TAU * i / 18
        x, y = 0.74 * np.cos(a), 0.42 + 0.34 * np.sin(a)
        tall = (
            0.58
            + 0.16 * np.sin(TAU * (u + g.parts[i, 0]))
            + 0.08 * np.sin(2 * TAU * (u + g.parts[i, 1]))
        )
        t = (y + 0.10 - g.y) / tall
        wide = 0.145 * np.clip(1 - t, 0, 1) ** 0.8 * np.clip(6 * t + 0.6, 0, 1)
        side = np.abs(g.x - x - 0.07 * np.sin(TAU * (u + t) + i) * t) / np.maximum(wide, 0.012)
        on = (t > 0) & (t < 1) & (side < 1)
        heat = np.where(on, np.maximum(1.25 - 0.55 * side - 0.65 * t, 0.2), heat)
    return heat


def flame_wall(g: Grid, u: float, v: float) -> Heat:
    """A wall that joins with itself at the sides."""
    heat = _none(g)
    for row, (low, tall, dim) in enumerate(((0.66, 1.45, 0.25), (0.92, 1.15, 0.0))):
        lick = (
            0.18 * np.sin(np.pi * (3 * g.x + row) + TAU * u)
            + 0.12 * np.sin(np.pi * (5 * g.x + 2 * row) - TAU * u)
            + 0.08 * np.sin(np.pi * 8 * g.x + 2 * TAU * u)
        )
        t = (low - g.y) / (tall * (0.72 + lick))
        heat = np.where((t > 0) & (t < 1), np.maximum(1.30 - 1.1 * t - dim, 0.16), heat)
    for i in range(8):
        t = (u + g.parts[i, 0]) % 1
        heat = np.maximum(heat, _dot(g, (g.parts[i, 1] - 0.5) * 1.8, 0.1 - 1.0 * t,
                                     0.05 * np.sin(np.pi * t) + 0.004, 0.9))
    return heat


# --- in the air -------------------------------------------------------------------------------------
def feathers(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(6):
        t = (u + i / 6) % 1
        swing = np.sin(TAU * (t + g.parts[i, 1]))
        x, y = (g.parts[i, 0] - 0.5) * 1.3 + 0.22 * swing, -1.15 + 2.3 * t
        a = 0.45 * np.cos(TAU * (t + g.parts[i, 1])) + (0.5 if i % 2 else -0.5)
        dx, dy = g.x - x, g.y - y
        along, across = dx * np.cos(a) + dy * np.sin(a), dy * np.cos(a) - dx * np.sin(a) + 0.35 * dx * dx
        vane = (np.abs(along) < 0.27) & (
            np.abs(across) < 0.105 * np.sqrt(np.clip(1 - (along / 0.27) ** 2, 0, 1))
        )
        vane &= ~((np.abs(along - 0.10) < 0.02) & (across > 0.02))
        quill = (np.abs(across) < 0.02) & (along > -0.40) & (along < 0.20)
        heat = np.where(vane, 0.95 - 0.30 * (across > 0), heat)
        heat = np.where(quill, 0.45, heat)
    return heat


def coins(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(11):
        a = -np.pi * (0.16 + 0.68 * (i + g.parts[i, 0]) / 11)
        speed = 2.5 + 0.9 * g.parts[i, 1]
        x, y = 0.62 * speed * v * np.cos(a), 0.80 + speed * v * np.sin(a) * 1.25 + 2.9 * v * v
        turn = np.abs(np.cos(TAU * (1.5 * v + g.parts[i, 2])))
        wide = 0.115 * (0.22 + 0.78 * turn)
        far = np.hypot((g.x - x) / wide, (g.y - y) / 0.125)
        heat = np.where(far < 1, np.where(far > 0.72, 0.42, 0.72 + 0.35 * (g.x - x < -0.02)), heat)
        heat = np.where((far < 0.5) & (np.abs(g.x - x) < 0.022) & (turn > 0.5), 0.42, heat)
    return heat * (1 if v < 0.95 else 0.8)


def embers(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(20):
        t = (u + g.parts[i, 0]) % 1
        x = (g.parts[i, 1] - 0.5) * 1.8 + 0.13 * np.sin(TAU * (t + g.parts[i, 2]))
        size = (0.035 + 0.05 * g.parts[i, 3]) * np.sin(np.pi * t) ** 0.6
        heat = np.maximum(heat, _dot(g, x, 0.95 - 1.9 * t, size + 0.004, 1.2 - 0.6 * t))
    return heat


def fog(g: Grid, u: float, v: float) -> Heat:
    """Banks that slide sideways and join with themselves."""
    heat = _none(g)
    for i in range(12):
        x = ((g.parts[i, 0] + u * (1 if i % 2 else -1)) % 1) * 2 - 1
        y = -0.55 + 1.3 * (i % 4) / 3 + 0.05 * np.sin(TAU * u + i)
        dx = (g.x - x + 1) % 2 - 1
        size = 0.52 + 0.26 * g.parts[i, 2]
        heat = np.maximum(heat, 0.82 * (1 - np.hypot(dx / size, (g.y - y) / (0.36 * size))) + 0.10)
    return np.where(heat > 0.14, np.minimum(heat, 0.80), 0)


def sandstorm(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(17):  # gusts, thick in the middle, that leave at one side and come back at the other
        x = ((g.parts[i, 0] + u * (1 + i % 2)) % 1) * 2 - 1
        dx = (g.x - x + 1) % 2 - 1
        y = -0.90 + 1.8 * i / 16 + 0.09 * np.sin(np.pi * 2 * g.x + 0.7 * i)
        long = 0.55 + 0.35 * g.parts[i, 2]
        gust = 1 - np.abs(dx) / long - np.abs(g.y - y) / (0.10 + 0.08 * g.parts[i, 3])
        heat = np.maximum(heat, np.where(gust > 0, 0.20 + (0.65 + 0.3 * (i % 2)) * gust, 0))
    for i in range(22):
        x = ((g.parts[i, 0] + u * (1 + i % 2)) % 1) * 2.4 - 1.2
        y = (g.parts[i, 1] - 0.5) * 1.9
        heat = np.maximum(heat, _line(g, x, y, x - 0.17, y + 0.02, 0.035, 0.012) * 0.95)
    return heat


def hail(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(13):
        t = (u + g.parts[i, 1]) % 1
        x, y = (g.parts[i, 0] - 0.5) * 2.0, -1.2 + 2.6 * t
        size = 0.06 + 0.07 * g.parts[i, 2]
        if y < 0.78:
            heat = np.maximum(heat, _line(g, x, y, x + 0.03, y - 0.26, size * 0.5, 0.01) * 0.45)
            stone = np.hypot(g.x - x, g.y - y) < size
            heat = np.where(stone, 0.70 + 0.4 * (g.x - x + g.y - y < -size * 0.2), heat)
        else:  # it breaks on the ground
            out = (y - 0.78) * 0.9
            for sign in (-1, 0, 1):
                heat = np.maximum(heat, _dot(g, x + sign * out, 0.82 - 0.5 * out * (1 - 1.5 * out), 0.05,
                                             0.9))
    return heat


def rainbow(g: Grid, u: float, v: float) -> Heat:
    """Five bands that open from left to right."""
    far = np.hypot(g.x, (g.y - 0.72) * 0.72)
    band = np.floor((far - 0.42) / 0.105)
    opened = np.arctan2(0.72 - g.y, -g.x) < np.pi * min(1.0, v / 0.55) + 0.02
    on = (band >= 0) & (band < 5) & (g.y < 0.72) & opened
    heat = np.where(on, np.array([0.2, 0.40, 0.65, 0.90, 1.1])[np.clip(band, 0, 4).astype(int)], 0)
    return np.where((v > 0.85) & (g.noise < (v - 0.85) * 4.5), 0, heat)


def aurora(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(3):
        low = 0.40 - 0.42 * i + 0.17 * np.sin(np.pi * (g.x * (1 + i % 2) + 0.6 * i) + TAU * u)
        tall = 0.80 + 0.12 * np.sin(np.pi * 6 * g.x + TAU * u + i)
        t = (low - g.y) / tall
        rays = 0.80 + 0.20 * np.sin(np.pi * 9 * g.x + 2 * np.sin(TAU * u) + 2 * i)
        heat = np.maximum(heat, np.where((t > 0) & (t < 1), (1.10 - 1.05 * t) * rays * (1 - 0.15 * i),
                                         0))
    return heat


def shooting_star(g: Grid, u: float, v: float) -> Heat:
    x, y = 1.0 - 2.3 * v, -0.85 + 1.35 * v
    heat = _line(g, x, y, x + 0.95 * min(1, 3 * v), y - 0.56 * min(1, 3 * v), 0.085, 0.01) * 0.85
    around, far = np.arctan2(g.x - x, y - g.y), np.hypot(g.x - x, g.y - y)
    star = far < 0.21 * (0.68 + 0.40 * np.cos(5 * around + 6 * v))
    heat = np.where(star, 1.15 - 1.2 * far, heat)
    for i in range(9):
        t = v - 0.08 * i
        if t > 0 and i:
            px, py = 1.0 - 2.3 * t, -0.85 + 1.35 * t
            heat = np.maximum(heat, _dot(g, px + 0.16 * (g.parts[i, 0] - 0.5),
                                         py + 0.12 * i * 0.3 + 0.16 * (g.parts[i, 1] - 0.5),
                                         0.045 * (1.1 - 0.1 * i), 0.8))
    return heat


def fireworks(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    if v < 0.28:
        y = 0.95 - 1.15 * v / 0.28
        return np.maximum(_line(g, 0, y, 0.03, y + 0.40, 0.06, 0.012), _dot(g, 0, y, 0.09))
    t = (v - 0.28) / 0.72
    for ring, (reach, count) in enumerate(((0.88, 14), (0.50, 9))):
        out = reach * (1 - (1 - t) ** 2.6)
        for i in range(count):
            a = TAU * (i + 0.5 * ring) / count
            fall = 0.26 * t * t
            x, y = out * np.cos(a), -0.20 + out * np.sin(a) + fall
            tail = max(0.0, 0.55 - 0.5 * t)
            heat = np.maximum(heat, _line(g, x, y, x * (1 - tail),
                                          -0.20 + (y + 0.20 - fall) * (1 - tail) + fall * 0.5,
                                          0.060 * (1.15 - 0.7 * t), 0.01) * (1.12 - 0.55 * t))
    flash = 1.3 - np.hypot(g.x, g.y + 0.20) / 0.28 - 5 * t
    return np.where((t > 0.75) & (g.noise < (t - 0.75) * 2.4), 0, np.maximum(heat, flash))


def arrows(g: Grid, u: float, v: float) -> Heat:
    """Arrows that rain down and stick in the ground."""
    heat = _none(g)
    for i in range(9):
        late = 0.55 * g.parts[i, 0]
        t = np.clip((v - late) / 0.28, 0, 1)
        if v < late or v > late + 0.72:
            continue
        x0, land = -0.80 + 1.6 * ((i * 4 % 9) + 0.5) / 9, 0.45 + 0.42 * (i % 3) / 2
        x, y = x0 - 0.35 * (1 - t), land - 1.7 * (1 - t)
        tx, ty = x - 0.115, y - 0.56
        shaft = _line(g, x, y, tx, ty, 0.034) > 0.2
        heat = np.where(shaft, 0.42, heat)
        for sign in (-1, 1):
            fan = _line(g, tx + 0.02, ty + 0.12, tx + sign * 0.075 - 0.01, ty - 0.02, 0.040) > 0.2
            heat = np.where(fan, 0.95, heat)
        if t < 1:
            heat = np.where(_line(g, x, y, x - 0.03, y - 0.14, 0.02, 0.085) > 0.2, 0.75, heat)
        elif v - late < 0.40:
            heat = np.maximum(heat, 0.6 * (np.hypot((g.x - x) / 0.15, (g.y - y) / 0.045) < 1))
    return heat


def bats(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(6):
        t = v + 0.05 * i
        a = TAU * i / 6 + 0.6
        far = 0.12 + 0.95 * v
        x, y = far * np.cos(a), far * np.sin(a) * 0.8 - 0.1
        size, flap = 0.17 + 0.05 * (i % 3), np.sin(3 * TAU * t + i)
        dx, dy = np.abs(g.x - x) / size, (g.y - y) / size
        top = -0.55 * flap * dx + 0.18 * np.abs(np.sin(5 * dx))
        wing = (dx < 1.5) & (dy > top - 0.42 * (1 - dx / 1.6)) & (dy < top + 0.18)
        body = np.hypot(dx / 0.30, dy / 0.45) < 1
        ears = (np.abs(dx - 0.18) < 0.10) & (dy > -0.72) & (dy < -0.2)
        heat = np.where(wing, 0.40, heat)
        heat = np.where(body | ears, 0.62, heat)
        heat = np.where((np.abs(dx - 0.12) < 0.075) & (np.abs(dy + 0.12) < 0.09), 1.1, heat)
    return heat * np.clip((1.08 - v) * 5, 0, 1)


def butterflies(g: Grid, u: float, v: float) -> Heat:
    heat = _none(g)
    for i in range(5):
        a = TAU * (u + i / 5)
        x, y = 0.58 * np.cos(a), 0.45 * np.sin(2 * a + i) * 0.7 - 0.05
        size, open_ = 0.21, 0.30 + 0.70 * abs(np.cos(2 * TAU * u + i))
        dx, dy = np.abs(g.x - x) / (size * open_), (g.y - y) / size
        upper = np.hypot((dx - 0.62) / 0.60, (dy + 0.38) / 0.52) < 1
        lower = np.hypot((dx - 0.45) / 0.42, (dy - 0.42) / 0.40) < 1
        spot = np.hypot((dx - 0.70) / 0.24, (dy + 0.38) / 0.22) < 1
        heat = np.where(lower, 0.50, heat)
        heat = np.where(upper, 0.78, heat)
        heat = np.where(spot, 1.1, heat)
        heat = np.where((np.abs(g.x - x) < 0.026) & (np.abs(dy) < 0.62), 0.16, heat)
    return heat


def speed_lines(g: Grid, u: float, v: float) -> Heat:
    """Strokes towards the middle, for a dash or a shock."""
    heat = _none(g)
    for i in range(22):
        a = TAU * (i + 0.7 * g.parts[i, 0]) / 22
        beat = (u * 2 + g.parts[i, 1]) % 1
        inner = 0.52 + 0.25 * g.parts[i, 2] + 0.12 * beat
        heat = np.maximum(heat, _line(g, 1.45 * np.cos(a), 1.45 * np.sin(a), inner * np.cos(a),
                                      inner * np.sin(a), 0.085, 0.008))
    return heat


# name, words without accents, colour, whether it repeats, how to draw it
CHARMS: list[tuple[str, str, str, bool, Spell]] = [
    ("portal", r"\bporta(?:l|is)\b", "#8a5cf0", True, portal),
    (
        "alert",
        r"exclama\w+|\balerta|susto|surpres[oa]|\balert|exclamation|surprised?",
        "#f0483a",
        False,
        alert,
    ),
    ("question", r"interroga\w+|\bduvida|confus\w+|question|confused?", "#4a9af0", False, question),
    (
        "anger",
        r"\braiva|\bfuria\b|irritad\w+|zangad\w+|\banger|\brage\b|\bangry",
        "#e8404a",
        True,
        anger,
    ),
    ("idea", r"\bideia|lampada|\bidea\b|light ?bulb", "#ffd34a", True, idea),
    ("sweat", r"\bsuor|gotas? de suor|nervos\w+|\bsweat", "#6cc3f4", True, sweat),
    ("target", r"\bmiras?\b|\balvos?\b|mira laser|\btarget|crosshair|lock.?on", "#f0483a", True, target),
    ("claw", r"garras?\b|arranh\w+|\bunhadas?|\bclaws?\b|scratch", "#f06a5a", False, claw),
    ("bite", r"mordid\w+|\bbocada|\bdentadas?|\bbite", "#e8e4f0", False, bite),
    (
        "shards",
        r"estilhac\w+|(?:vidro|escudo|gelo) quebrad\w+|cacos?\b|"
        r"quebra de (?:escudo|vidro|gelo)|shatter|\bshards?|"
        r"broken glass",
        "#8fd8f0",
        False,
        shards,
    ),
    (
        "crack",
        r"rachadura|fenda|\bfissura|chao (?:quebrad|rachad)\w+|\bcrack|\bfissure",
        "#f0a03a",
        False,
        crack,
    ),
    ("splat", r"\bsangue|\bblood", "#c8283a", False, splat),
    ("splat", r"\bgosma|\blama\b|geleca|\bslime|\bmud\b", "#7ac943", False, splat),
    ("splat", r"\btinta|borrao|mancha|\bink\b|\bpaint|\bsplat", "#4a3f8a", False, splat),
    (
        "fissure",
        r"erupcao|jorro de lava|geiser|gueiser|pilar de (?:fogo|lava)|eruption|geyser",
        "#e8702a",
        False,
        fissure,
    ),
    (
        "mushroom_cloud",
        r"cogumelo atomico|(?:explosao|bomba|nuvem) (?:nuclear|atomica)|\bnuke|"
        r"nuclear explosion|mushroom cloud",
        "#e8702a",
        False,
        mushroom_cloud,
    ),
    (
        "pillar",
        r"(?:pilar|raio|feixe|coluna|luz) (?:de luz|sagrad[ao]|divin[ao])|ressurreicao|ressuscit\w+|"
        r"holy light|light pillar|resurrect\w*|revive",
        "#ffd75a",
        True,
        pillar,
    ),
    (
        "dome",
        r"cupula|barreira|campo de forca|(?:escudo|bolha) (?:magic[oa]|de (?:protecao|energia|forca))|"
        r"\bbarrier|force ?field|magic shield|\bdome\b",
        "#5fb8f8",
        True,
        dome,
    ),
    (
        "runes",
        r"\brunas?\b|circulo (?:magico|de invocacao)|invoca\w+|pentagrama|\brunes?\b|summon\w*|"
        r"magic circle",
        "#b06af0",
        True,
        runes,
    ),
    ("curse", r"maldicao|amaldicoad\w+|\bcaveira|\bcurse|\bskull|\bhex\b", "#9a6ae0", True, curse),
    (
        "drain",
        r"dren\w+|roub\w+ (?:de )?(?:vida|mana|energia)|vampirismo|suga\w+|life ?steal|\bdrain",
        "#e0304a",
        True,
        drain,
    ),
    (
        "darkness",
        r"\btrevas|escuridao|\bsombras?\b|maos? sombri\w+|darkness|\bshadow",
        "#6a3fb0",
        True,
        darkness,
    ),
    ("web", r"\bteias?\b|(?:spider ?)?\bweb\b", "#dfe6f2", False, web),
    (
        "roots",
        r"\braiz(?:es)?\b|\bvinhas?\b|\bcipos?\b|espinheiro|\broots?\b|\bvines?\b|entangle",
        "#5aa83e",
        False,
        roots,
    ),
    ("crystals", r"\bcristal|\bcristais|crystals?", "#a06af0", False, crystals),
    (
        "clock",
        r"relogio|parar? o tempo|congelar o tempo|\btempo parado|time ?stop|\bclock",
        "#e8c04a",
        True,
        clock,
    ),
    (
        "sonic",
        r"ondas? (?:sonoras?|de som)|\bgrito|\brugido|ultrassom|\bsonic|\bscream|\broar|sound ?wave",
        "#f0a8e0",
        True,
        sonic,
    ),
    (
        "flame_ring",
        r"(?:anel|circulo|roda|coroa) de (?:fogo|chamas)|ring of fire|fire ring",
        "#e8702a",
        True,
        flame_ring,
    ),
    (
        "flame_wall",
        r"(?:parede|muro|muralha|barreira) de (?:fogo|chamas)|fire ?wall|wall of fire",
        "#e8702a",
        True,
        flame_wall,
    ),
    ("feathers", r"\bpenas?\b|\bplumas?\b|\bfeathers?", "#e4e8f4", True, feathers),
    ("coins", r"\bmoedas?|dinheiro|\bcoins?\b|\bmoney", "#f0b83a", False, coins),
    ("embers", r"\bbrasas?|\bcinzas|fagulhas?|\bembers?|\bashes", "#e8702a", True, embers),
    ("fog", r"neblina|\bnevoa|\bvapor|cerracao|\bfog\b|\bmist\b|\bsteam", "#b8c4d8", True, fog),
    ("sandstorm", r"tempestade de areia|\bareia|sand ?storm|\bsand\b", "#dcae6a", True, sandstorm),
    ("hail", r"granizo|chuva de (?:gelo|pedras?)|\bhail", "#a8d8f4", True, hail),
    ("rainbow", r"arco.?iris|rainbow", "#f05a5a", False, rainbow),
    ("aurora", r"aurora(?: boreal)?|northern lights", "#4ae0a0", True, aurora),
    (
        "shooting_star",
        r"(?:estrela|estrelas) cadentes?|shooting star|falling star",
        "#ffe07a",
        False,
        shooting_star,
    ),
    (
        "fireworks",
        r"fogos? de artificio|fogos\b(?! fatuos)|\brojao|foguetorio|fireworks?",
        "#f06ab0",
        False,
        fireworks,
    ),
    (
        "arrows",
        r"(?:chuva|saraivada) de flechas|flechas|arrow rain|rain of arrows|\barrows\b",
        "#c89a5a",
        False,
        arrows,
    ),
    ("bats", r"morcegos?|\bbats?\b", "#5a4a8a", False, bats),
    ("butterflies", r"borboletas?|butterfl(?:y|ies)", "#5a9af0", True, butterflies),
    (
        "speed_lines",
        r"linhas? de (?:velocidade|acao|impacto)|velocidade|speed ?lines?|\bspeed\b",
        "#e8ecf8",
        True,
        speed_lines,
    ),
]
# Effects with tones of their own, while nobody names another colour.
OWN_TONES: dict[str, tuple[str, list[str]]] = {
    **{
        kind: ("#e8702a", FLAMES)
        for kind in ("fissure", "mushroom_cloud", "flame_ring", "flame_wall", "embers")
    },
    "rainbow": ("#f05a5a", ["#8a5ae0", "#3f9ae8", "#4fc060", "#ffd34a", "#f05048"]),
}
