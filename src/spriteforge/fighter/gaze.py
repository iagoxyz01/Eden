"""The eyes of the painted creatures in the colour that the text asks for: "lobo de olhos azuis".

The joints of a creature say only roughly where its eyes are, because its snout is longer than a face.
So the eye is found by its own colour on the head. An empty socket gets a light in it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from spriteforge.fighter.assemble import Drawing
from spriteforge.fighter.hybrid import PARTS, box_mean
from spriteforge.fighter.masks import grow
from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import Rgba
from spriteforge.validation.defects import pieces

BODIES = ("leao", "lobo", "demonio", "crocodilo", "robo", "esqueleto", "golem")
_HEAD = PARTS.index("head") + 1


def keep(
    dyed: Mapping[str, Drawing], before: Mapping[str, Drawing], plain: Mapping[str, Drawing],
) -> dict[str, Drawing]:
    """The eyes as they were ``before`` the hide was dyed. ``plain`` has the eyes that were painted."""
    return {pose: replace(d, image=np.where(
        (before[pose].image != plain[pose].image).any(-1, keepdims=True), before[pose].image, d.image))
        for pose, d in dyed.items()}


def _like_an_eye(rgb: np.ndarray, body: str) -> np.ndarray:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if body == "lobo":  # beige to orange, in cold fur; its tongue is pinker
        return np.asarray((red > 105) & (red > blue + 20) & (green > blue + 8))
    if body == "crocodilo":
        return np.asarray((red > 140) & (green > 0.45 * red) & (green < 0.9 * red) & (blue < 0.5 * red))
    if body == "demonio":
        return np.asarray((red > 175) & (green > 0.72 * red) & (blue < 0.78 * red))
    if body == "golem":
        return np.asarray((blue > red + 22) & (blue > 140))
    if body == "robo":
        return np.asarray((red < 0.4 * blue) & (blue > 150) & (green > 0.4 * blue))
    if body == "leao":
        return np.asarray((rgb.min(-1) > 150) & (blue > 0.88 * red))
    return np.asarray(rgb.max(-1) < 34)


def eyed(image: Rgba, limbs: np.ndarray, body: str, colour: str, scale: float) -> Rgba:
    """The drawing with eyes of this ``colour``, or as it was where no eye is seen."""
    if body not in BODIES:
        return image
    head = (limbs == _HEAD) & (image[..., 3] > 200)
    rgb = image[..., :3].astype(np.float32)
    marks, sizes = pieces(head & _like_an_eye(rgb, body))
    if not len(sizes) or sizes.max() < 6:
        return image
    if body == "golem":
        tags = [int(t) + 1 for t in np.argsort(-sizes)[:2] if sizes[t] > 0.35 * sizes.max()]
    elif body == "demonio":  # its teeth are pale too, and lie lower
        tags = [min((int(t) + 1 for t in np.flatnonzero(sizes > 0.3 * sizes.max())),
                    key=lambda t: float(np.nonzero(marks == t)[0].mean()))]
    else:
        tags = [int(sizes.argmax()) + 1]
    eye = np.isin(marks, tags)
    base = np.array(parse_hex(colour), np.float32)
    out = image.copy()
    if body == "esqueleto":  # a small light deep in the socket
        ys, xs = np.nonzero(eye)
        y, x = np.mgrid[: eye.shape[0], : eye.shape[1]]
        far = np.hypot(x - np.median(xs), y - np.median(ys)) / (0.0115 * scale)
        glow = (np.clip(1.6 - far, 0, 1) * 0.55 + np.clip(1.4 - 1.6 * far, 0, 1) * 0.45)[..., None]
        glow = glow * eye[..., None]
        core = np.clip(1.5 - 3.2 * far, 0, 1)[..., None]
        lit = base + (255 - base) * 0.75 * core
        out[..., :3] = (rgb * (1 - glow) + lit * glow).round().clip(0, 255)
        return out
    if body == "golem":  # the white heart of the light belongs to it
        ys, xs = np.nonzero(eye)
        box = np.zeros_like(eye)
        box[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1] = True
        eye = box & head & (rgb[..., 2] > rgb[..., 0] + 8) & (rgb[..., 2] > 100)
    # a soft edge, so that no rim of the old colour stays
    share = np.clip(box_mean((grow(eye, 3) & head)[..., None].astype(np.float32), 1)[..., 0] / 9, 0, 1)
    share = np.where(eye, 1, share * (rgb.max(-1) > 70))[..., None]
    top = rgb.max(-1, keepdims=True)
    light = np.clip(top / max(float(np.quantile(top[eye], 0.8)), 1), 0.3, 1)
    grey = rgb.min(-1, keepdims=True) / np.maximum(top, 1)  # what was nearly white stays paler
    white = np.clip((grey - 0.7) / 0.3, 0, 1) * (0.25 if body == "leao" else 0.7)
    made = (base + (255 - base) * white) * light
    out[..., :3] = (rgb * (1 - share) + made * share).round().clip(0, 255)
    return out
