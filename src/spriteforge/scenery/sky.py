"""The sky behind a scene: a gradient, sun or moon, stars and cel-shaded clouds. All of it wraps."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.pixel.color import parse_hex
from spriteforge.scenery.light import Hour
from spriteforge.storage.images import Rgba


def gradient(hour: Hour, width: int, height: int, horizon: float = 0.72) -> Rgba:
    table = np.array([parse_hex(c) for c in hour.sky], dtype=np.float64)
    at = np.clip(np.linspace(0, 1 / horizon, height), 0, 1) * (len(table) - 1)
    rows = np.stack([np.interp(at, np.arange(len(table)), table[:, c]) for c in range(3)], -1)
    out = np.full((height, width, 4), 255, dtype=np.uint8)
    out[..., :3] = np.rint(rows)[:, None]
    return out


def heavens(hour: Hour, width: int, height: int, seed: int) -> Rgba:
    """Gradient with the sun or the moon, and stars at night."""
    rng = np.random.default_rng([seed, 5])
    image = Image.fromarray(gradient(hour, width, height))
    big = Image.new("RGBA", (width * 2, height * 2))
    pen = ImageDraw.Draw(big)
    if hour.stars:
        for _ in range(round(width * height / 900)):
            x, y = rng.uniform(0, 2 * width), rng.uniform(0, 1) ** 1.5 * height * 1.3
            r = height / 420 * (1 + 2.4 * rng.random() ** 4)
            light = int(rng.integers(120, 255))
            if r > height / 160:  # the bright ones twinkle
                for a, b in ((3.2 * r, 0.5 * r), (0.5 * r, 3.2 * r)):
                    pen.polygon(
                        [(x - a, y), (x, y - b), (x + a, y), (x, y + b)], fill=(255, 252, 232, light)
                    )
            pen.ellipse([x - r, y - r, x + r, y + r], fill=(255, 250, 230, light))
    if hour.disc:
        low = hour.name in ("entardecer", "amanhecer")
        x, y = width * 2 * rng.uniform(0.55, 0.8), height * 2 * (0.52 if low else 0.22)
        r = height * (0.17 if low else 0.13)
        glow = Image.new("L", (width // 2, height // 2))
        g = r / 4
        ImageDraw.Draw(glow).ellipse(
            [x / 4 - 1.7 * g, y / 4 - 1.7 * g, x / 4 + 1.7 * g, y / 4 + 1.7 * g], fill=170
        )
        glow = glow.filter(ImageFilter.GaussianBlur(g * 0.8)).resize((width, height))
        halo = Image.new("RGBA", (width, height), (*parse_hex(hour.disc), 0))
        halo.putalpha(glow)
        image.alpha_composite(halo)
        pen.ellipse([x - r, y - r, x + r, y + r], fill=(*parse_hex(hour.disc), 255))
        if hour.stars:  # craters
            for dx, dy, s in (
                (-0.35, -0.2, 0.22),
                (0.3, 0.25, 0.28),
                (0.1, -0.5, 0.13),
                (-0.2, 0.5, 0.15),
            ):
                pen.ellipse(
                    [x + (dx - s) * r, y + (dy - s) * r, x + (dx + s) * r, y + (dy + s) * r],
                    fill=(222, 214, 176, 255),
                )
    image.alpha_composite(big.resize((width, height), Image.Resampling.BOX))
    made: Rgba = np.asarray(image).copy()
    return made


def clouds(hour: Hour, width: int, height: int, seed: int, amount: float = 1.0) -> Rgba:
    """Piled billows with flat feet, lit from above. The layer repeats from side to side."""
    rng = np.random.default_rng([seed, 9])
    big = Image.new("RGBA", (width * 2, height * 2))
    lit, dark = (np.array(parse_hex(c), float) for c in hour.cloud)
    count = max(1, round(width / height * 3.2 * amount))
    for k in range(count):
        depth = rng.random()  # 0 is far, near the horizon, and small
        size = height * (0.12 + 0.34 * depth)
        cx = (k + rng.uniform(0.2, 0.8)) / count * 2 * width
        foot = height * 2 * (0.62 - 0.40 * depth + rng.uniform(-0.05, 0.05))
        balls = []
        for _ in range(int(16 + 12 * depth)):
            t = rng.normal(0, 0.42)
            hill = math.exp(-((t / 0.5) ** 2))
            r = size * rng.uniform(0.16, 0.34) * (0.45 + 0.75 * hill)
            balls.append((t * size * 1.9, -rng.random() * size * 0.75 * hill - r * 0.35, r))
        balls.sort(key=lambda b: b[1])
        box = round(size * 3.4)
        cloud = Image.new("RGBA", (2 * box, box + 4))
        pen = ImageDraw.Draw(cloud)
        mix = [tuple(int(v) for v in dark + (lit - dark) * s) for s in (0.12, 0.45, 0.80, 1.0)]
        for level, (share, up) in enumerate(((1.0, 0.0), (0.93, 0.10), (0.78, 0.24), (0.52, 0.42))):
            for x, y, r in balls:
                q, cy = r * share, box * 0.8 + y - up * r
                pen.ellipse(
                    [box + x - q - up * r * 0.3, cy - q, box + x + q - up * r * 0.3, cy + q],
                    fill=(*mix[level], 255),
                )
        veil = np.asarray(cloud).copy()
        rows = np.arange(veil.shape[0])[:, None]
        veil[..., 3] = (
            veil[..., 3] * np.clip((box * 0.86 - rows) / (0.16 * size), 0, 1) * (0.55 + 0.45 * depth)
        ).astype(np.uint8)
        cloud = Image.fromarray(veil)
        for turn in (-2 * width, 0, 2 * width):
            left, top = round(cx - box + turn), round(foot - box * 0.8)
            if left < 2 * width and left + 2 * box > 0:
                spare = max(0, -left), max(0, -top)
                big.alpha_composite(cloud.crop((*spare, *cloud.size)), (max(left, 0), max(top, 0)))
    made: Rgba = np.asarray(big.resize((width, height), Image.Resampling.BOX)).copy()
    return made
