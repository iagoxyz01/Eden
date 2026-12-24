"""Colours of painted pieces: dyeing one of them, and the light of an hour of the day."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import Rgba

Floats = NDArray[np.float32]
_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _hue(rgb: Floats) -> tuple[Floats, Floats, Floats]:
    """Hue in degrees, saturation and value."""
    top, low = rgb.max(-1), rgb.min(-1)
    span = np.maximum(top - low, 1e-4)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = np.where(
        top == r, (g - b) / span % 6, np.where(top == g, (b - r) / span + 2, (r - g) / span + 4)
    )
    return np.asarray(hue * 60, np.float32), np.asarray(span / np.maximum(top, 1e-4), np.float32), top


def dye(image: Rgba, hues: tuple[tuple[float, float], ...], colour: str) -> Rgba:
    """Give the parts whose hue lies in one of the ranges another colour. Light and shade stay."""
    rgb: Floats = np.asarray(image[..., :3] / 255, dtype=np.float32)
    hue, vivid, value = _hue(rgb)
    part = np.zeros_like(hue)
    for low, high in hues:
        middle, half = (low + high) / 2, (high - low) / 2
        away = np.abs((hue - middle + 180) % 360 - 180)
        part = np.maximum(part, np.clip((half + 8 - away) / 8, 0, 1))
    part *= np.clip((vivid - 0.18) / 0.15, 0, 1) * np.clip((value - 0.10) / 0.10, 0, 1)
    seen = (part > 0.6) & (image[..., 3] > 128)
    if not seen.any():
        return image
    light = rgb @ _WEIGHTS
    level = light / max(float(np.median(light[seen])), 0.05)
    goal = np.array(parse_hex(colour), np.float32) / 255
    shade = goal * np.minimum(level, 1)[..., None]
    shine = np.clip((level - 1) / 1.6, 0, 1)[..., None]
    made = shade + (1 - shade) * shine
    out = image.copy()
    out[..., :3] = np.rint(np.clip(rgb + (made - rgb) * part[..., None], 0, 1) * 255).astype(np.uint8)
    return out


@dataclass(frozen=True)
class Hour:
    name: str
    label: str
    words: str
    sky: tuple[str, ...]  # top to horizon
    cloud: tuple[str, str]  # lit side, shaded side
    tint: tuple[float, float, float]
    shade: str  # what the shadows lean towards
    faded: float = 0.0  # how much colour is lost
    haze: str = "#dcecf5"
    stars: bool = False
    disc: str | None = None  # sun or moon


HOURS: dict[str, Hour] = {
    h.name: h
    for h in (
        Hour(
            "noite",
            "Noite",
            r"\bnoites?\b|noturn|\bnight|\blua\b|luar|\bmoon|madrugada|meia.noite",
            ("#070b26", "#101a4a", "#1f3272", "#38559a"),
            ("#5a74b8", "#2b3d7c"),
            (0.42, 0.52, 0.86),
            "#0a1038",
            0.30,
            "#22376f",
            True,
            "#f4f1d0",
        ),
        Hour(
            "entardecer",
            "Entardecer",
            r"por do sol|entardecer|\bfim de tarde|crepusculo|sunset|dusk",
            ("#3b2a6b", "#8b3f7d", "#e0635c", "#ffb75e", "#ffe0a0"),
            ("#ffd3a0", "#b9567c"),
            (1.05, 0.74, 0.66),
            "#4a1f5c",
            0.05,
            "#f59a6a",
            False,
            "#fff1c0",
        ),
        Hour(
            "amanhecer",
            "Amanhecer",
            r"amanhecer|nascer do sol|alvorada|aurora|sunrise|\bdawn",
            ("#5f7fc4", "#a7a2d8", "#f0b8c4", "#ffe3c0"),
            ("#fff0e4", "#dba0b8"),
            (1.0, 0.90, 0.90),
            "#5a4a8a",
            0.05,
            "#f7cfc8",
            False,
            "#fff6d8",
        ),
        Hour(
            "nublado",
            "Nublado",
            r"nublad|cinzent|tempestade|temporal|chuv|\bstorm|\brain|cloudy|overcast",
            ("#4f5b6e", "#76859a", "#a3b0bf", "#c3ccd4"),
            ("#c9d0d8", "#7d8898"),
            (0.76, 0.82, 0.90),
            "#2a3448",
            0.35,
            "#a9b6c2",
        ),
        Hour(
            "sombrio",
            "Sombrio",
            r"sombri[oa]|assombrad|macabr|\bterror|horror|haunted|spooky|infern|\bhell",
            ("#16040c", "#3c0a18", "#7a1a22", "#c24a2c"),
            ("#8a3038", "#3a0f1c"),
            (0.72, 0.50, 0.55),
            "#1a0414",
            0.25,
            "#6b1c26",
            False,
            "#e8503a",
        ),
        Hour(
            "dia",
            "Dia",
            r"\bdia\b|ensolarad|\bmanha|\btarde|\bday\b|sunny|noon",
            ("#2f7fe0", "#5aa8f0", "#94d0f8", "#d6f0fb"),
            ("#ffffff", "#b4d2ee"),
            (1, 1, 1),
            "#ffffff",
        ),
    )
}


def relight(image: Rgba, hour: Hour, share: float = 1.0, lamps: bool = False) -> Rgba:
    """Paint the light of the hour over a piece that was painted by day. ``lamps`` stay lit in the dark:
    the pale yellow of a window or of a flame, the orange of lava."""
    if hour.name == "dia" or share <= 0:
        return image
    rgb = image[..., :3].astype(np.float32) / 255
    grey = (rgb @ _WEIGHTS)[..., None]
    made = rgb + (grey - rgb) * hour.faded
    made = made * np.array(hour.tint, np.float32)
    dark = np.array(parse_hex(hour.shade), np.float32) / 255
    made += (dark - made) * (0.45 * (1 - grey) ** 2)
    if lamps and hour.name in ("noite", "sombrio"):
        red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        lit = np.clip(np.minimum(red - 0.80, green - 0.56) / 0.12, 0, 1)
        lit *= np.clip((red - blue - 0.25) / 0.1, 0, 1)
        hot = np.clip(np.minimum((red - 0.86) / 0.08, (red - blue - 0.6) / 0.1), 0, 1)
        lit = np.maximum(lit, hot * np.clip((green - 0.3) / 0.1, 0, 1))  # lava
        made += (rgb - made) * (0.9 * lit[..., None])
    out = image.copy()
    out[..., :3] = np.rint(np.clip(rgb + (made - rgb) * share, 0, 1) * 255).astype(np.uint8)
    return out


def haze(image: Rgba, colour: str, amount: float) -> Rgba:
    """Air between the viewer and a far layer, thicker near its foot."""
    if amount <= 0:
        return image
    rows = np.linspace(0.55, 1.0, len(image), dtype=np.float32)[:, None, None] * amount
    rgb = image[..., :3].astype(np.float32)
    out = image.copy()
    out[..., :3] = np.rint(rgb + (np.array(parse_hex(colour), np.float32) - rgb) * rows).astype(np.uint8)
    return out
