"""Weather in front of a scene, as a picture that repeats in both directions while it scrolls."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.pixel.color import parse_hex
from spriteforge.render.noise import periodic_noise
from spriteforge.storage.images import Rgba


@dataclass(frozen=True)
class Weather:
    name: str
    label: str
    words: str
    colours: tuple[str, ...]
    scroll: tuple[float, float]  # screen heights per second, x to the right and y down


KINDS: tuple[Weather, ...] = (
    Weather("chuva", "Chuva", r"\bchuv|tempestade|temporal|\brain|\bstorm", ("#d6ebff",), (-0.35, 2.4)),
    Weather(
        "nevasca",
        "Neve caindo",
        r"nevando|nevasca|neve caindo|snowing|snowfall|blizzard",
        ("#ffffff",),
        (-0.08, 0.22),
    ),
    Weather(
        "petalas",
        "Pétalas",
        r"petala|petal|cerejeira|sakura|blossom",
        ("#f7a8c4", "#ffd0e0", "#e87fa6"),
        (-0.14, 0.16),
    ),
    Weather(
        "folhas",
        "Folhas",
        r"folhas|outono|autumn|falling leaves",
        ("#d9772b", "#e8a63a", "#b3482a"),
        (-0.18, 0.2),
    ),
    Weather(
        "brasas",
        "Brasas",
        r"brasas?|faiscas|cinzas|\bembers?|vulca|lava|infern",
        ("#ffb02e", "#ff7a2a", "#fff0a8"),
        (0.05, -0.2),
    ),
    Weather(
        "vagalumes",
        "Vaga-lumes",
        r"vaga.?lumes?|firefl|encantad|magic[oa]\b",
        ("#f4ffa0", "#c8ff8a"),
        (0.03, -0.03),
    ),
    Weather("nevoa", "Névoa", r"nevoa|neblina|nevoeiro|\bfog|\bmist", ("#e8eef4",), (0.05, 0.0)),
)


def find(text: str) -> Weather | None:
    return next((w for w in KINDS if re.search(w.words, text)), None)


def layer(kind: Weather, width: int, height: int, seed: int) -> Rgba:
    rng = np.random.default_rng([seed, 23])
    if kind.name == "nevoa":
        fog = (
            periodic_noise(width, height, 4, 5, rng) * 0.6
            + periodic_noise(width, height, 9, 11, rng) * 0.4
        )
        out = np.zeros((height, width, 4), np.uint8)
        out[..., :3] = parse_hex(kind.colours[0])
        out[..., 3] = np.round(np.clip((fog - 0.30) * 1.8, 0, 1) * 135)
        return out
    w, h = width * 2, height * 2
    image = Image.new("RGBA", (w, h))
    pen = ImageDraw.Draw(image)
    count = {"chuva": 230, "nevasca": 170, "vagalumes": 34, "brasas": 90}.get(kind.name, 55)
    for _ in range(round(count * width / height / 1.8)):
        x, y, near = rng.uniform(0, w), rng.uniform(0, h), rng.random()
        tone = parse_hex(kind.colours[int(rng.integers(len(kind.colours)))])
        size = h / 100 * (0.35 + 0.9 * near**2)
        shape: list[tuple[float, float]]
        if kind.name == "chuva":
            long = h * (0.05 + 0.10 * near)
            lean = kind.scroll[0] / kind.scroll[1] * long
            shape = [(0, 0), (size * 0.22, 0), (lean + size * 0.22, long), (lean, long)]
        elif kind.name in ("petalas", "folhas"):
            turn, big = rng.uniform(0, 2 * math.pi), size * 1.7
            c, s = math.cos(turn), math.sin(turn)
            flat = rng.uniform(0.25, 0.6)
            leaf = [(-1, 0), (-0.3, -flat), (0.5, -flat * 0.8), (1, 0), (0.5, flat * 0.8), (-0.3, flat)]
            shape = [(big * (a * c - b * s), big * (a * s + b * c)) for a, b in leaf]
        elif kind.name == "brasas":
            shape = [(0, -size), (size * 0.6, 0), (0, size), (-size * 0.6, 0)]
        else:
            shape = [
                (size * 0.6 * math.cos(a), size * 0.6 * math.sin(a))
                for a in np.linspace(0, 2 * math.pi, 13)[:-1]
            ]
        alpha = round(90 + 165 * near)
        for dx in (-w, 0, w):  # whatever leaves on one side comes in on the other
            for dy in (-h, 0, h):
                pen.polygon([(x + dx + a, y + dy + b) for a, b in shape], fill=(*tone, alpha))
    if kind.name in ("brasas", "vagalumes"):
        spread = np.asarray(image)
        pad = h // 8
        wide = Image.fromarray(np.pad(spread, ((pad, pad), (pad, pad), (0, 0)), mode="wrap"))
        glow = wide.filter(ImageFilter.GaussianBlur(h / 90)).crop((pad, pad, pad + w, pad + h))
        halo = np.asarray(glow).copy()
        halo[..., :3] = parse_hex(kind.colours[0])
        halo[..., 3] = np.minimum(halo[..., 3].astype(int) * 2, 200)
        base = Image.fromarray(halo)
        base.alpha_composite(image)
        image = base
    made: Rgba = np.asarray(image.resize((width, height), Image.Resampling.BOX)).copy()
    return made
