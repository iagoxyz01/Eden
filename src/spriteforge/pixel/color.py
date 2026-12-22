"""Colour maths: hex parsing, OKLab conversion and hue-shifted shading ramps."""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
_HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")

_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def parse_hex(value: str) -> tuple[int, int, int]:
    match = _HEX.match(value.strip())
    if not match:
        raise ValueError(f"invalid hex colour: {value!r}")
    raw = match.group(1)
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def to_hex(rgb: tuple[int, int, int] | NDArray[np.uint8]) -> str:
    r, g, b = (int(c) for c in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_oklab(rgb: NDArray[np.generic]) -> Array:
    """Convert uint8 sRGB values (..., 3) to OKLab."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.asarray(np.cbrt(linear @ _M1.T) @ _M2.T, dtype=np.float64)


def oklab_to_rgb(lab: Array) -> NDArray[np.uint8]:
    linear = np.clip(((np.asarray(lab) @ _M2_INV.T) ** 3) @ _M1_INV.T, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.asarray(np.rint(np.clip(srgb, 0, 1) * 255), dtype=np.uint8)


def ramp(base: str, steps: int = 4, contrast: float = 1.0) -> list[str]:
    """Dark-to-light ramp: shadows drift towards violet and lights towards yellow."""
    lab = rgb_to_oklab(np.array(parse_hex(base)))
    offsets = np.linspace(-0.24, 0.13, steps) * contrast
    offsets -= offsets[np.abs(offsets).argmin()]
    colours = []
    for off in offsets:
        shift = np.array([0.0, 0.012, -0.045]) if off < 0 else np.array([0.0, -0.005, 0.06])
        level = lab + shift * abs(off) / 0.24
        level[0] = np.clip(lab[0] + off * (0.6 + 0.5 * lab[0]), 0.08, 0.985)
        colours.append(to_hex(oklab_to_rgb(level)))
    return colours
