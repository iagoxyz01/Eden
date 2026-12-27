"""Parallax backgrounds in pixel art: separate layers that repeat horizontally without a seam."""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

from spriteforge.domain.prompt import normalise
from spriteforge.pixel.color import parse_hex, ramp
from spriteforge.render import scapes
from spriteforge.render.noise import periodic_noise
from spriteforge.render.vistas import LAND, PLACES, VISTAS, draw_layer

Theme = tuple[list[str], list[str], str]
Rgba = NDArray[np.uint8]
Floats = NDArray[np.float64]
# sky (top to horizon), silhouettes (far to near), what stands on them
THEMES: list[tuple[str, str, Theme]] = [
    *scapes.FIRST,
    *PLACES,
    ("night", r"noite|noturn|night|lua\b|moon",
     (["#0d1030", "#1a1d4a", "#2c2f66", "#454a86"], ["#3a4180", "#28305e", "#171c3c"], "pines")),
    ("city", r"cidade|\bcity|urban|metropole|predios",
     (["#2a2350", "#5a3a72", "#b8587a", "#f2a07a"], ["#6b4a7c", "#463560", "#2a2140"], "towers")),
    ("desert", r"deserto|desert|\bduna|\bdune",
     (["#5fa8d8", "#93c8e0", "#d8e0c4", "#f4dfa8"], ["#d99a6a", "#dcae6e", "#c98f50"], "mesas")),
    ("volcano", r"vulca|\blava|magma|inferno|volcan",
     (["#1c0f1e", "#4a1a2a", "#96322c", "#e8783a"], ["#6a2c34", "#48202c", "#2c1622"], "mesas")),
    ("cave", r"caverna|\bcave|masmorra|dungeon",
     (["#14121f", "#1b1830", "#252140", "#2e294e"], ["#3f386c", "#2e2a54", "#1d1a36"], "spikes")),
    ("snow", r"\bneve|nevad|\bgelo|snow|\bice\b|inverno|winter",
     (["#6d9fd0", "#96c0e2", "#c0dcee", "#e6f1f6"], ["#a8c4dc", "#7ba0c0", "#dfeaf4"], "snowpines")),
    ("sunset", r"por do sol|entardecer|sunset|dusk",
     (["#3a2a62", "#8a3f74", "#dd6a5c", "#f8b45e"], ["#8a4a72", "#5a3260", "#331f45"], "pines")),
    ("space", r"espaco|espacial|galaxia|\bspace|galaxy|nebulosa",
     (["#0a0a1e", "#120f30", "#1d1544", "#2a1c58"], ["#4a3a86", "#6a4a8c", "#5c5670"], "stars")),
    *scapes.LAST,
    ("forest", r"floresta|bosque|forest|campo|montanha|mountain|field|colina|hill",
     (["#4f9fd6", "#7fc0e2", "#aedcea", "#dbf0e4"], ["#7fb0b8", "#4d8c74", "#3f7f45"], "woods")),
]
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16


HOURS = ("night", "sunset")
CLOSED = ("sea", "cave", "space", *scapes.CLOSED)  # places that keep their own light


def find_theme(prompt: str) -> tuple[str, Theme, bool]:
    text = normalise(prompt)
    named = {name: theme for name, pattern, theme in THEMES if re.search(pattern, text)}
    hour = next((name for name in HOURS if name in named), None)
    place = next((name for name in named if name not in HOURS and name != "forest"), None)
    if place and hour and place not in CLOSED:  # "praia ao entardecer": the place in that light
        return place, _in_light(named[place], hour), True
    for name in ([place] if place else named):
        return name, named[name], True
    return "forest", THEMES[-1][2], False


def _light(sky: list[str]) -> tuple[tuple[int, int, int], float] | None:
    """The colour that night or dusk gives to a place, told by its sky."""
    for name, _, theme in THEMES:
        if name in HOURS and theme[0] == sky:
            return (parse_hex(sky[1]), 0.58) if name == "night" else (parse_hex(sky[2]), 0.28)
    return None


def _in_light(theme: Theme, hour: str) -> Theme:
    sky = next(t[0] for name, _, t in THEMES if name == hour)
    light = _light(sky)
    if light is None or theme[2] in VISTAS:  # these take the light once they are drawn
        return sky, theme[1], theme[2]
    tint, much = light
    hills = ["#" + "".join(f"{round(a * (1 - much) + b * much):02x}" for a, b in zip(
        parse_hex(colour), tint, strict=True)) for colour in theme[1]]
    return sky, hills, theme[2]


def _tones(colour: str) -> NDArray[np.uint8]:
    """Shade, base, light and rim. Kept close together, so the background stays behind the game."""
    return np.array([parse_hex(c) for c in ramp(colour, 4, 0.62)], dtype=np.uint8)


def _put(layer: Rgba, y: NDArray[np.int64], x: NDArray[np.int64], colour: NDArray[np.uint8]) -> None:
    keep = (y >= 0) & (y < layer.shape[0])
    layer[y[keep], x[keep] % layer.shape[1], :3] = colour
    layer[y[keep], x[keep] % layer.shape[1], 3] = 255


def _disc(layer: Rgba, cx: float, cy: float, r: float, colour: NDArray[np.uint8], flat: float = 1.0,
          floor: float = np.inf) -> None:
    ys, xs = np.mgrid[int(cy - r * flat) - 1:int(cy + r * flat) + 2, int(cx - r) - 1:int(cx + r) + 2]
    on = (np.hypot(xs + 0.5 - cx, (ys + 0.5 - cy) / flat) < r) & (ys < floor)
    _put(layer, ys[on], xs[on], colour)


def _sky(sky: list[str], w: int, h: int, name: str, rng: np.random.Generator) -> Rgba:
    table = np.array([parse_hex(c) for c in sky], dtype=np.uint8)
    # In-between colours make short bands, and only the border of a band is dithered.
    fine = np.array([table[i // 2] if i % 2 == 0 else (
        table[i // 2].astype(int) + table[i // 2 + 1]) // 2 for i in range(2 * len(sky) - 1)], np.uint8)
    tile = np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]
    pos = np.linspace(0, (len(fine) - 1) * 1.25, h)[:, None]
    level = np.clip(np.floor(pos + 0.5 + (tile - 0.47) * 0.5), 0, len(fine) - 1).astype(int)
    out = np.full((h, w, 4), 255, dtype=np.uint8)
    out[..., :3] = fine[level]
    if name not in ("spikes", "sea") and sum(parse_hex(sky[0])) < 160:
        count = w * h // (260 if name == "stars" else 700)
        ys, xs = rng.integers(0, h if name == "stars" else h // 2, count), rng.integers(0, w, count)
        for y, x, bright in zip(ys, xs, rng.random(count), strict=True):
            tone = np.array([250, 248, 225] if bright > 0.6 else [150, 156, 205], np.uint8)
            _put(out, np.array([y]), np.array([x]), tone)
            if bright > 0.93:  # a few larger stars twinkle in a cross
                _put(out, np.array([y - 1, y + 1, y, y]), np.array([x, x, x - 1, x + 1]),
                     np.array([150, 156, 205], np.uint8))
    return out


def _clouds(out: Rgba, sky: list[str], rng: np.random.Generator, count: int) -> None:
    h, w = out.shape[:2]
    light = np.array(parse_hex(sky[-1]), float) * 0.35 + 255 * 0.65
    shade = np.array(parse_hex(sky[-2]), float) * 0.6 + light * 0.4
    for i in range(count):
        cx, cy = (i + rng.uniform(0.2, 0.8)) * w / count, h * rng.uniform(0.12, 0.36)
        size = h * rng.uniform(0.045, 0.085)
        puffs = [(k * size * 0.95, size * (1.15 - 0.22 * abs(k)) * rng.uniform(0.8, 1.15))
                 for k in range(-3, 4)]
        for tone, down in ((shade, 0.0), (light, -size * 0.32)):
            for dx, r in puffs:
                _disc(out, cx + dx, cy + down, r, tone.astype(np.uint8), 0.8,
                      floor=cy + size * (0.45 if down == 0 else 0.10))


def _ridge(w: int, cells: int, rng: np.random.Generator) -> Floats:
    """A jagged line in 0..1 with straight slopes, for mountains."""
    knots = rng.random(cells) * 0.55
    knots[::2] += 0.45
    x = (np.arange(w) + 0.5) / w * cells
    a = np.floor(x).astype(int)
    line = knots[a % cells] + (knots[(a + 1) % cells] - knots[a % cells]) * (x - a)
    return np.asarray(line + (periodic_noise(w, 1, cells * 6, 1, rng)[0] - 0.5) * 0.09)


def _peaks(top: Floats, reach: int) -> list[int]:
    """The columns where a skyline is highest among its neighbours."""
    around = np.stack([np.roll(top, k) for k in range(-reach, reach + 1)])
    return [int(x) for x in np.flatnonzero(top <= around.min(0)) if top[x] < top[x - 1]]


def _mountains(
    layer: Rgba, top: Floats, tones: NDArray[np.uint8], snow: bool, ribbed: bool = True
) -> None:
    """Peaks with a lit and a shaded face; the lower ones stand in front of the higher ones."""
    h, w = layer.shape[:2]
    rows, cols = np.mgrid[:h, :w].astype(float)
    depth = rows - top[None, :]
    on = depth >= 0
    peaks = _peaks(top, max(3, w // 26))
    lit = np.roll(top, -2) < np.roll(top, 2)
    level = np.broadcast_to(np.where(lit, 2, 1), (h, w)).copy()
    for x in sorted(peaks, key=lambda x: top[x]) if ribbed else ():
        down = rows - top[x]
        aside = (cols - x + w / 2) % w - w / 2
        # The ridge zigzags down from the peak, and spurs leave it on both sides.
        fold = h * 0.075
        zigzag = np.abs((down / fold + 0.5) % 2 - 1) - 0.5
        crest = zigzag * np.minimum(down * 0.55, fold * 0.8) + down * 0.10
        mine = down > np.abs(aside) * 0.80
        face = np.where(aside < crest, 2, 1)
        spur = (down - np.abs(aside - crest) * 1.5) % (fold * 2)
        face = np.where((face == 1) & (spur < fold * 0.55), 0, face)
        face = np.where((face == 2) & (spur > fold * 1.65), 1, face)
        level = np.where(mine, face, level)
    # The foot of the range fades into the haze.
    haze = (depth / h - 0.20) / 0.16
    checks = (np.indices((h, w)).sum(0) % 2) * 0.5 + 0.25
    level = np.where(haze > checks, 1, level)
    layer[on, :3] = tones[level][on]
    layer[on, 3] = 255
    if snow:
        teeth = np.abs(np.arange(w) % 10 - 5) / 5 * h * 0.035
        line = h * 0.075 + teeth - (top - top.min()) * 0.32
        cap = on & (depth < line[None, :])
        layer[cap, :3] = np.where(level[..., None] == 2, np.array([244, 249, 252]),
                                  np.array([190, 211, 229]))[cap]


def _pine(layer: Rgba, x: float, foot: float, tall: float, tones: NDArray[np.uint8],
          snow: bool) -> None:
    rows = np.arange(int(foot - tall), int(foot) + 1)
    tiers = 4
    for y in rows:
        t = (y - (foot - tall)) / tall
        step = (t * tiers) % 1
        half = float(tall * 0.27 * (0.10 + 0.90 * t) * (0.62 + 0.48 * step))
        if t > 0.93:
            half = tall * 0.035  # trunk
        xs = np.arange(int(np.floor(x - half)), int(np.ceil(x + half)))
        side = (xs + 0.5 - x) / max(half, 0.5)
        level = np.where(side < -0.25, 2, np.where(side < 0.45, 1, 0))
        level = np.where(step > 0.86, 0, level)
        if t > 0.93:
            level[:] = 0
        for i in range(3):
            on = xs[level == i]
            _put(layer, np.full(len(on), y), on, tones[i])
        if snow and step < 0.42 and t < 0.93:
            on = xs[side < 0.5]
            _put(layer, np.full(len(on), y), on, np.array([240, 246, 251], np.uint8))


def _oak(layer: Rgba, x: float, foot: float, tall: float, tones: NDArray[np.uint8],
         rng: np.random.Generator, brown: bool = False) -> None:
    trunk = np.arange(int(x - tall * 0.045), int(x + tall * 0.045) + 1)
    for y in range(int(foot - tall * 0.5), int(foot) + 1):
        _put(layer, np.full(len(trunk), y), trunk, _tones("#7a5240")[0] if brown else tones[0])
    puffs = [(dx * tall, foot - tall * up, tall * r * rng.uniform(0.9, 1.1)) for dx, up, r in (
        (-0.20, 0.52, 0.17), (0.20, 0.52, 0.17), (0.0, 0.56, 0.22), (-0.13, 0.72, 0.17),
        (0.13, 0.70, 0.17), (0.0, 0.82, 0.15))]
    for tone, grow, off in ((0, 1.12, 0.03), (1, 1.0, 0.0), (2, 0.55, -0.055)):
        for dx, cy, r in puffs:
            _disc(layer, x + dx + off * tall, cy + off * tall, r * grow, tones[tone])


def _towers(layer: Rgba, foot: float, tall: float, tones: NDArray[np.uint8], near: bool,
            rng: np.random.Generator) -> None:
    h, w = layer.shape[:2]
    x = 0
    while x < w:
        wide = int(min(max(8, tall * rng.uniform(0.22, 0.42)), w - x))
        top = int(foot - tall * rng.uniform(0.45, 1.0))
        ys, xs = np.mgrid[max(top, 0):h, x:x + wide]
        _put(layer, ys.ravel(), xs.ravel(), tones[1])
        edge = max(1, wide // 7)
        _put(layer, ys[:, :edge].ravel(), xs[:, :edge].ravel(), tones[2])
        _put(layer, ys[:, -edge:].ravel(), xs[:, -edge:].ravel(), tones[0])
        if rng.random() > 0.5:  # aerial
            up = np.arange(max(top - int(tall * 0.14), 0), max(top, 0))
            _put(layer, up, np.full(len(up), x + wide // 2), tones[0])
        for wy in range(top + 4, h, 6 if near else 5):
            for wx in range(x + edge + 2, x + wide - edge - 2, 5 if near else 4):
                if rng.random() < 0.42:
                    on = np.array([255, 214, 130], np.uint8) if rng.random() < 0.7 else tones[3]
                    a, b = np.mgrid[wy:wy + (3 if near else 2), wx:wx + 2]
                    _put(layer, a.ravel(), b.ravel(), on)
        x += wide


def background_layers(
    theme: Theme, w: int, h: int, seed: int, night: bool
) -> list[tuple[str, Rgba]]:
    rng = np.random.default_rng(seed)
    sky, hills, kind = theme
    back = _sky(sky, w, h, kind, rng)
    dark = sum(parse_hex(sky[0])) < 160
    if kind not in ("spikes", "sea", *scapes.OWN_SKY):
        x, y, r = w * 0.74, h * 0.22, h * (0.085 if dark else 0.075)
        glow = np.array(parse_hex(sky[-1]), float)
        disc = np.array([246, 240, 214] if dark else [255, 246, 200], float)
        if kind == "stars":
            _planet(back, w * 0.72, h * 0.30, h * 0.15, hills[1])
        else:
            here = np.array(parse_hex(sky[1]), float)
            for grow, mix in ((1.9, 0.18), (1.45, 0.36)):
                _disc(back, x, y, r * grow, (here * (1 - mix) + (glow if not dark else disc) * mix)
                      .astype(np.uint8))
            _disc(back, x, y, r, disc.astype(np.uint8))
            if dark:
                for dx, dy, size in ((-0.3, -0.2, 0.24), (0.32, 0.25, 0.18), (0.12, -0.5, 0.13)):
                    _disc(back, x + dx * r, y + dy * r, r * size, (disc * 0.86).astype(np.uint8))
            else:
                _clouds(back, sky, rng, 4)
    layers = [("sky", back)]
    rows = np.arange(h)[:, None]
    for i, colour in enumerate(hills):
        layer = np.zeros((h, w, 4), dtype=np.uint8)
        tones = _tones(colour)
        land = _tones(LAND[kind]) if kind in LAND else tones
        soft = periodic_noise(w, 1, 3 + 2 * i, 1, rng)[0] * 0.7 + (
            periodic_noise(w, 1, 4 * (3 + 2 * i), 1, rng)[0] * 0.3)
        top = h * (0.46 + 0.16 * i) + (0.5 - soft) * h * (0.22 - 0.05 * i)
        if kind in VISTAS:
            draw_layer(kind, layer, tones, i, sky, rng, _light(sky))
        elif kind == "stars":
            _rocks(layer, tones, i, rng)
        elif kind == "spikes":
            _cavern(layer, tones, i, soft, rng)
        elif i == 0 and kind in ("pines", "snowpines", "woods", "mesas", *LAND):
            if kind == "mesas":
                line = np.clip((soft - 0.42) * 7, 0, 1)
                _mountains(layer, np.asarray(h * 0.60 - line * h * 0.20), tones, False, False)
                strata = (layer[..., 3] > 0) & (rows % max(5, h // 18) == 0)
                layer[strata, :3] = tones[0]
            else:
                _mountains(layer, np.asarray(h * 0.62 - _ridge(w, 7, rng) * h * 0.36), tones,
                           kind not in ("pines", *LAND))
        elif kind == "towers":
            _towers(layer, h * (0.72 + 0.12 * i), h * (0.56 - 0.10 * i), tones, i > 0, rng)
        else:
            on = rows >= top[None, :]
            layer[on] = (*land[1], 255)
            if kind == "mesas":  # dunes: a sharp crest, lit on one side
                depth = rows - top[None, :]
                layer[on & (depth < max(2, h // 60)), :3] = tones[3]
                for x in _peaks(top, w // 12):
                    along = ((np.arange(w) - x) % w) / (w * 0.24)
                    lee = np.sin(np.pi * np.clip(along, 0, 1) ** 0.6) * h * 0.13
                    layer[on & (depth < lee[None, :]), :3] = tones[0]
            if kind != "mesas":
                step = h * (0.13 + 0.085 * i)
                count = max(3, round(w / step))
                order = rng.permutation(count)
                for k in order:
                    x = (k + rng.uniform(0.25, 0.75)) * w / count
                    foot = float(top[int(x) % w]) + h * 0.03
                    tall = h * (0.20 + 0.13 * (i - 1)) * rng.uniform(0.75, 1.25)
                    if kind in LAND or (kind == "woods" and rng.random() < 0.55):
                        _oak(layer, x, foot, tall * 0.95, tones, rng, kind in LAND)
                    else:
                        _pine(layer, x, foot, tall, tones, kind == "snowpines")
                if i == 2:  # the nearest ground has its own edge of grass or snow
                    tuft = top + h * 0.03 - (np.arange(w) * 7 % 5 < 2) * max(1, h // 90)
                    ground = rows >= tuft[None, :]
                    layer[ground] = (*land[1], 255)
                    layer[ground & (rows < tuft[None, :] + max(2, h // 60)), :3] = land[2]
                    speck = ground & ((rows * 13 + np.arange(w)[None, :] * 7) % 61 < 2)
                    layer[speck, :3] = land[0]
        rim = (layer[..., 3] > 0) & (np.roll(layer[..., 3], 1, 0) == 0)
        rim[0] = False
        if kind not in ("spikes", "stars", "towers", *VISTAS):
            layer[rim & (layer[..., :3] == tones[1]).all(-1), :3] = tones[2]
        layers.append((f"layer_{i + 1}", layer))
    return layers


def _planet(back: Rgba, x: float, y: float, r: float, colour: str) -> None:
    tones = _tones(colour)
    _disc(back, x, y, r, tones[0])
    for k, tone in ((0.93, 1), (0.62, 2)):
        ys, xs = np.mgrid[int(y - r):int(y + r) + 1, int(x - r):int(x + r) + 1]
        on = (np.hypot(xs - x, ys - y) < r) & (np.hypot(xs - x + r * (1 - k) * 0.7,
                                                       ys - y + r * (1 - k) * 0.7) < r * k)
        _put(back, ys[on], xs[on], tones[tone])
    ys, xs = np.mgrid[int(y - r * 0.6):int(y + r * 0.6) + 1, int(x - 2 * r):int(x + 2 * r) + 1]
    d = np.hypot((xs - x) / 1.75, (ys - y - (xs - x) * 0.16) / 0.34) / r
    behind = (ys - (xs - x) * 0.16 < y) & (np.hypot(xs - x, ys - y) < r)
    for low, high, tone in ((0.80, 0.90, 2), (0.93, 1.0, 3)):
        on = (d > low) & (d < high) & ~behind
        _put(back, ys[on], xs[on], tones[tone])


def _rocks(layer: Rgba, tones: NDArray[np.uint8], i: int, rng: np.random.Generator) -> None:
    h, w = layer.shape[:2]
    if i == 0:  # a nebula, dithered so that the stars shine through
        cloud = periodic_noise(w, h, 4, 3, rng) * 0.65 + periodic_noise(w, h, 11, 8, rng) * 0.35
        tile = np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]
        for low, tone in ((0.56, 0), (0.66, 1), (0.76, 2)):
            on = cloud + (tile - 0.5) * 0.16 > low
            layer[on] = (*tones[tone], 255)
        return
    for _ in range(w // (34 if i == 1 else 80)):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = h * rng.uniform(0.012, 0.03) * (1 if i == 1 else 2.2)
        bumps = [(rng.uniform(-0.6, 0.6) * r, rng.uniform(-0.4, 0.4) * r, r * rng.uniform(0.6, 1))
                 for _ in range(4)]
        for tone, off, grow in ((0, 0.0, 1.0), (1, -0.18, 0.82), (2, -0.42, 0.42)):
            for dx, dy, size in bumps:
                _disc(layer, x + dx + off * r, y + dy + off * r, size * grow, tones[tone])


def _cavern(
    layer: Rgba, tones: NDArray[np.uint8], i: int, soft: Floats, rng: np.random.Generator
) -> None:
    """Floor and ceiling of rock with stalagmites, stalactites and a few glowing crystals."""
    h, w = layer.shape[:2]
    rows = np.arange(h)[:, None]
    floor = h * (0.70 + 0.09 * i) - soft * h * 0.10
    roof = h * (0.24 - 0.06 * i) + soft * h * 0.08
    layer[(rows >= floor[None, :]) | (rows < roof[None, :])] = (*tones[1], 255)
    count = max(4, round(w / (h * (0.10 + 0.05 * i))))
    for k in range(count):
        for up in (True, False):
            x = (k + rng.uniform(0.1, 0.9)) * w / count
            tall = h * rng.uniform(0.07, 0.24)
            wide = tall * rng.uniform(0.16, 0.26) + 1.5
            base = float((floor if up else roof)[int(x) % w])
            for d in range(-2, int(tall)):
                half = wide * (1 - max(d, 0) / tall) ** 0.75
                xs = np.arange(int(np.floor(x - half)), int(np.ceil(x + half)))
                side = (xs + 0.5 - x) / max(half, 0.5)
                y = int(base - d if up else base + d)
                middle = (side >= -0.3) & (side < 0.4)
                for level, on in ((2, side < -0.3), (1, middle), (0, side >= 0.4)):
                    _put(layer, np.full(int(on.sum()), y), xs[on], tones[level])
    if i == 1:
        glow = [np.array(parse_hex(c), np.uint8) for c in ("#2f6f9c", "#4fb4d8", "#b4f0ff")]
        for _ in range(max(2, w // 90)):
            x = rng.uniform(0, w)
            foot = float(floor[int(x) % w]) + 2
            for lean, tall in ((-0.35, 0.07), (0.3, 0.06), (0.0, 0.11)):
                for d in range(int(tall * h)):
                    half = max(1.0, h * 0.013 * min(1, (tall * h - d) / (h * 0.03)))
                    xs = np.arange(int(x + lean * d - half), int(x + lean * d + half) + 1)
                    for tone, part in enumerate((xs[-1:], xs[1:-1], xs[:1])):
                        _put(layer, np.full(len(part), int(foot - d)), part, glow[tone])
