"""A painted fighter that ships with the program: 52 key poses, dyed for each character.

It gives an anime fighter to a computer without a video card. The drawing stays the same, with
spiky hair and a sleeveless uniform, and only the colours follow the character.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from spriteforge.fighter.assemble import Drawing
from spriteforge.storage.images import Rgba

FOLDER = Path(__file__).parent.parent / "data" / "fighter_kit"
# How bright the lit side of each part is in the paintings, 0 to 1.
PARTS = ("other", "skin", "hair", "cloth", "belt", "wraps")
LIT = {"skin": 0.80, "hair": 0.93, "cloth": 0.27, "belt": 0.55, "wraps": 0.90}


def paint(materials: dict[str, str]) -> dict[str, Drawing]:
    """Every pose in the colours of a character."""
    colours = {
        "skin": materials["skin"], "hair": materials["hair"], "cloth": materials["cloth"],
        "belt": materials["cape"],  # the same colour as the sash of the drawn fighters
        "wraps": materials.get("gloves", "#dee8f0")}
    notes = json.loads((FOLDER / "poses.json").read_text("utf-8"))
    out = {}
    for name, note in notes.items():
        with Image.open(FOLDER / f"{name}.webp") as image, Image.open(FOLDER / f"{name}.png") as parts:
            out[name] = Drawing(
                dye(np.asarray(image.convert("RGBA")), np.asarray(parts), colours),
                tuple(note["ground"]), note["scale"],
                {k: np.array(v) for k, v in note["joints"].items()})
    return out


def dye(image: Rgba, parts: np.ndarray, colours: dict[str, str]) -> Rgba:
    """Give each part a new base colour and keep the painted light and shadow."""
    out = image.copy()
    light = image[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255
    for index, part in enumerate(PARTS):
        mask = parts == index
        if part not in colours or not mask.any():
            continue
        base = np.array([int(colours[part][i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
        level = (light[mask] / LIT[part])[:, None]
        shine = np.clip(level - 1, 0, 1) * 0.6
        made = np.minimum(level, 1) ** 0.9 * base * (1 - shine) + shine
        out[mask, :3] = np.clip(made * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


# --- making a kit from a painted fighter ----------------------------------------------------
def save(drawings: dict[str, Drawing], folder: Path = FOLDER) -> None:
    """Store painted poses, trimmed, with a map of their parts. Needs scipy."""
    folder.mkdir(parents=True, exist_ok=True)
    notes = {}
    for name, d in drawings.items():
        ys, xs = np.nonzero(d.image[..., 3])
        top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        Image.fromarray(d.image[top:bottom, left:right]).save(
            folder / f"{name}.webp", quality=90, method=6)
        Image.fromarray(find_parts(d)[top:bottom, left:right]).save(
            folder / f"{name}.png", optimize=True)
        notes[name] = {
            "ground": [float(d.ground[0] - left), float(d.ground[1] - top)], "scale": d.scale,
            "joints": {k: [round(float(c), 4) for c in v] for k, v in d.joints.items()}}
    (folder / "poses.json").write_text(json.dumps(notes, indent=0), "utf-8")


def _distance(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """From every pixel to the segment between two points."""
    line = b - a
    t = np.clip(((x - a[0]) * line[0] + (y - a[1]) * line[1]) / max(1e-6, float(line @ line)), 0, 1)
    return np.asarray(np.hypot(x - a[0] - t * line[0], y - a[1] - t * line[1]))


def find_parts(drawing: Drawing) -> np.ndarray:
    """Which pixels are cloth, belt, skin, hair and wraps, from colour and from the joints."""
    from scipy import ndimage

    rgb = drawing.image[..., :3].astype(np.float32) / 255
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    top, low = rgb.max(-1), rgb.min(-1)
    vivid = (top - low) / np.maximum(top, 1e-3)
    cloth = (blue >= red) & (blue > green) & (vivid > 0.42)
    warm = (red > green) & (green >= blue * 0.8) & (vivid > 0.12) & (top > 0.2)
    belt = warm & (vivid > 0.62) & (top > 0.3)
    pale = ~cloth & ~warm & (vivid <= 0.42) & (top > 0.42)
    h, w = pale.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)

    def spot(name: str) -> np.ndarray:
        point = drawing.joints[name]
        return np.array([drawing.ground[0] + point[0] * drawing.scale,
                         drawing.ground[1] - point[1] * drawing.scale], dtype=np.float32)

    neck = spot("neck")
    faces = [spot(k) for k in ("nose", "eye_r", "eye_l", "ear_r", "ear_l") if k in drawing.joints]
    spine = neck - (spot("hip_r") + spot("hip_l")) / 2
    up = spine / max(1.0, float(np.hypot(*spine))) * drawing.scale
    middle = np.mean(faces, axis=0) if faces else neck + up * 0.06
    head = _distance(x, y, middle, middle + up * 0.05) / (0.13 * drawing.scale)
    arm = np.minimum(*(_distance(x, y, spot(f"elbow_{s}"), spot(f"wrist_{s}")) for s in "rl"))
    hair = pale & (head < 1.35) & (head < arm / (0.045 * drawing.scale))
    if "nose" in drawing.joints:  # teeth are as pale as the hair
        mouth = spot("nose") - up * 0.035
        hair &= np.hypot(x - mouth[0], y - mouth[1]) > 0.034 * drawing.scale
    waist = (spot("hip_r") + spot("hip_l")) / 2
    dull = warm & (vivid > 0.45) & (np.hypot(x - waist[0], y - waist[1]) < 0.36 * drawing.scale)
    belt = _large(belt, ndimage)
    belt = np.asarray(ndimage.binary_propagation(belt, mask=dull | belt))
    solid = drawing.image[..., 3] > 0
    out = np.zeros(pale.shape, np.uint8)
    for name, mask in (("skin", warm & ~belt), ("wraps", pale & ~hair), ("cloth", cloth),
                       ("hair", _large(hair, ndimage)), ("belt", belt)):
        out[mask & solid] = PARTS.index(name)
    return out


def _large(mask: np.ndarray, ndimage: Any) -> np.ndarray:
    """Drop specks: teeth and eyes are as pale as the hair, lips as red as the belt."""
    marks, count = ndimage.label(mask, np.ones((3, 3)))
    sizes = np.asarray(ndimage.sum_labels(mask, marks, range(count + 1)))
    return np.asarray(sizes[marks] > max(150, 0.06 * sizes.max(initial=0)))
