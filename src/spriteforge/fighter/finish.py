"""The last hand on every frame: one clean contour, one light and richer tones.

The key poses were painted one by one and the gear is drawn over them, so contours and contrast differ
a little from piece to piece. This pass treats the finished body as one drawing. It has no chance in it
and depends on nothing but the picture, so a character looks the same in every frame.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

LIGHT = (-0.62, -0.78)  # from above and behind the fighter, who looks to the right
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def finish(picture: Image.Image, unit: float) -> Image.Image:
    """A premultiplied picture in, the same out. ``unit`` is the height of the body in its pixels."""
    box = picture.getchannel("A").getbbox()
    if box is None:
        return picture
    thick = 0.0052 * unit
    room = int(3 * thick) + 2
    box = (max(box[0] - room, 0), max(box[1] - room, 0),
           min(box[2] + room, picture.width), min(box[3] + room, picture.height))
    rgba = np.asarray(picture.crop(box), np.float32)
    given = rgba[..., 3] / 255
    alpha, colour = _smoothed(rgba, given, thick)

    colour = _toned(colour, alpha, unit)
    colour = _rim(colour, alpha, thick)
    colour = _contour(colour, alpha, thick)

    made = np.dstack((colour.clip(0, 255) * alpha[..., None], alpha * 255))
    out = Image.new("RGBA", picture.size)
    out.paste(Image.fromarray(np.rint(made).astype(np.uint8)), box[:2])
    return out


def _smoothed(rgba: np.ndarray, given: np.ndarray, thick: float) -> tuple[np.ndarray, np.ndarray]:
    """An edge without steps and frayed threads, and the colours carried out to it."""
    alpha = _step(_blur(given, 0.5 * thick), 0.32, 0.68)
    spread: np.ndarray = np.asarray(Image.fromarray(rgba.astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(thick)), np.float32)
    spread = spread[..., :3] * (255 / np.maximum(spread[..., 3:], 1))
    return alpha, rgba[..., :3] + spread * (1 - given[..., None])


def _toned(colour: np.ndarray, alpha: np.ndarray, unit: float) -> np.ndarray:
    """Folds and muscles stand out, shadows turn a little cooler and lights a little warmer."""
    light = colour @ _LUMA
    wide = 0.022 * unit
    near = _blur(light * alpha / 255, wide) * 255 / np.maximum(_blur(alpha, wide), 0.02)
    relief = np.clip((light - near) / 255, -0.35, 0.35)
    gain = 1 + 0.55 * relief
    grey = light[..., None]
    rich = grey + (colour - grey) * 1.08
    tint = np.array([1.0, 0.15, -0.9], np.float32) * np.clip(relief, -0.2, 0.2)[..., None] * 26
    return np.asarray(rich * gain[..., None] + tint * (alpha > 0)[..., None])


def _rim(colour: np.ndarray, alpha: np.ndarray, thick: float) -> np.ndarray:
    """A thin band of light just inside the contour, on the side the light comes from."""
    far = 3.1 * thick
    band = np.clip(alpha - _shifted(alpha, -LIGHT[0] * far, -LIGHT[1] * far), 0, 1)
    band = _blur(band, 0.35 * thick) * 0.36
    lit = colour + (255 - colour) * 0.5 + colour * 0.25
    return np.asarray(colour + (lit - colour) * band[..., None])


def _contour(colour: np.ndarray, alpha: np.ndarray, thick: float) -> np.ndarray:
    """A line in a dark tone of the colour beside it, heavier on the side away from the light."""
    soft = _blur(alpha, thick)
    away = _shifted(soft, LIGHT[0] * 0.4 * thick, LIGHT[1] * 0.4 * thick)
    line = 1 - _step(away, 0.68, 0.92)
    light = (colour @ _LUMA)[..., None]
    ink = np.minimum(colour * 0.2 + np.array([6, 4, 12], np.float32), light * 0.5)
    return np.asarray(colour + (np.minimum(ink, colour) - colour) * line[..., None])


def _step(values: np.ndarray, low: float, high: float) -> np.ndarray:
    share = np.clip((values - low) / (high - low), 0, 1)
    return np.asarray(share * share * (3 - 2 * share))


def _shifted(values: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """The values moved by whole pixels. Nothing comes in from outside."""
    x, y = round(dx), round(dy)
    h, w = values.shape
    out = np.zeros_like(values)
    out[max(y, 0):h + min(y, 0), max(x, 0):w + min(x, 0)] = values[
        max(-y, 0):h + min(-y, 0), max(-x, 0):w + min(-x, 0)]
    return out


def _blur(values: np.ndarray, radius: float) -> np.ndarray:
    """Of values from 0 to 1."""
    picture = Image.fromarray(np.rint(values.clip(0, 1) * 255).astype(np.uint8))
    return np.asarray(picture.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255
