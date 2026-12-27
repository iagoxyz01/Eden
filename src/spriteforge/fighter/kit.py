"""Painted fighters that ship with the program: 58 key poses per body, dyed for each character.

They give anime fighters to a computer without a video card. Each body has its own drawings, hair
and uniform, and the colours follow the character.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from spriteforge.fighter import gaze, heads, shorts
from spriteforge.fighter.assemble import MADE_OF, Drawing
from spriteforge.fighter.hybrid import PARTS as LIMBS
from spriteforge.fighter.hybrid import Part, box_mean, combine, rough_parts, trace_parts
from spriteforge.fighter.masks import grow, odd, shrink, waist_of
from spriteforge.fighter.physique import DEFAULT, PHYSIQUES, Physique
from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import Rgba
from spriteforge.validation.defects import pieces

FOLDER = Path(__file__).parent.parent / "data" / "fighter_kit"
# How bright the lit side of each part is in the paintings, 0 to 1.
LIT = {"skin": 0.80, "hair": 0.93, "cloth": 0.27, "belt": 0.55, "wraps": 0.90}
FAR_LEG = 0.85  # how bright the leg in the shade is beside the one in the light, in every pose
_PATCH = 0.003  # the largest patch of cloth in the wrong colour, in squares of the body height
_INK = 0.2  # lines and deep folds are darker than this and stay as they are


def ready(physique: str) -> bool:
    """Whether the drawings of this body came with the program."""
    return (FOLDER / physique / "poses.json").is_file()


def poses_of(physique: str, parts: Mapping[Part, str] | None = None) -> list[str]:
    """The names of the poses that are drawn for a body, and for the ones that lend it ``parts``."""
    first, *others = (json.loads((FOLDER / name / "poses.json").read_text("utf-8"))
                      for name in (physique, *(parts or {}).values()))
    return [pose for pose in first if all(pose in other for other in others)]


def paint(
    materials: dict[str, str], physique: str = DEFAULT, parts: Mapping[Part, str] | None = None,
    trousers: str | None = None, poses: Collection[str] | None = None, head: str | None = None,
    bare_legs: bool = False,
) -> dict[str, Drawing]:
    """Every pose of one body in the colours of a character, with parts of other bodies if asked.

    A person wears one colour from neck to ankles, unless ``trousers`` gives the legs their own.
    ``poses`` asks for a few of them only, which is quick. ``head`` is a style of ``heads``.
    ``bare_legs`` gives shorts to whichever creature lends the legs.
    """
    colours = {
        "skin": materials["skin"], "hair": materials["hair"], "cloth": materials["cloth"],
        "belt": materials["cape"],  # the same colour as the sash of the drawn fighters
        "wraps": materials.get("gloves", "#dee8f0")}
    if "gaze" in materials:  # the eyes of a creature, when the text names their colour
        colours["gaze"] = materials["gaze"]

    if poses is not None:  # a mixed body borrows the arms of another pose
        poses = {*poses, *(p.arm_from for p in PHYSIQUES.values() if p.arm_from)}

    def load(name: str) -> dict[str, Drawing]:
        beast = PHYSIQUES[name].creature  # it wears nothing but trousers
        if beast:
            made = _load(name, {**colours, "cloth": materials["pants"]}, poses)
            legs = bare_legs and name == (parts or {}).get("legs", physique)
            return shorts.wear(made, None, name) if legs else made
        made = _load(name, {**colours, "trousers": trousers} if trousers else colours, poses)
        if not head or name != physique:
            return made
        other = heads.load(name, head)
        assert other.stuff is not None
        worn = replace(other, image=dye(other.image, other.stuff, colours))
        return heads.wear(made, PHYSIQUES[name], worn)

    return combine(PHYSIQUES[physique], parts or {}, load)


def lend(
    dressed: Mapping[str, Drawing], materials: dict[str, str], physique: str,
    parts: Mapping[Part, str], poses: Collection[str] | None = None, bare_legs: bool = False,
) -> dict[str, Drawing]:
    """A dressed person who gets ``parts`` of other bodies, so that the clothes stay on the rest.

    ``bare_legs`` ends the trousers of the lent legs above the knee, where they are drawn.
    """
    kits: dict[str, dict[str, Drawing]] = {}

    def load(name: str) -> dict[str, Drawing]:
        if name == physique:
            return dict(dressed)
        if name not in kits:
            kits[name] = paint(materials, name, poses=None if poses is None else {
                *poses, *(p.arm_from for p in PHYSIQUES.values() if p.arm_from)},
                bare_legs=bare_legs and name == parts.get("legs"))
        return kits[name]

    return combine(PHYSIQUES[physique], parts, load)


def _load(
    physique: str, colours: dict[str, str], only: Collection[str] | None = None,
) -> dict[str, Drawing]:
    folder = FOLDER / physique
    notes = json.loads((folder / "poses.json").read_text("utf-8"))
    out = {}
    for name, note in notes.items():
        if only is not None and name not in only:
            continue
        with Image.open(folder / f"{name}.webp") as image, Image.open(folder / f"{name}.png") as map_:
            parts = np.asarray(map_)
            stuff = parts & 15
            joints = {k: np.array(v) for k, v in note["joints"].items()}
            legs = None
            if "trousers" in colours:
                cloth = stuff == MADE_OF.index("cloth")
                sash = np.nonzero(stuff == MADE_OF.index("belt"))[0]
                legs = _one_garment(_trousers(parts, joints, note) & cloth, cloth, note["scale"],
                                    float(np.median(sash)) if len(sash) else 0.0)
            painted = np.asarray(image.convert("RGBA"))
            if "gaze" in colours:
                painted = gaze.eyed(painted, parts >> 4, physique, colours["gaze"], note["scale"])
            if "cloth" in colours:
                painted = even_legs(painted, stuff, parts >> 4, note["scale"])
            out[name] = Drawing(
                dye(painted, stuff, colours, legs),
                tuple(note["ground"]), note["scale"],
                joints, parts >> 4,
                stuff=stuff, belly=bool(note.get("belly")),
                chest=_chest(folder / "chest" / f"{name}.webp", note))
    return out


def _chest(path: Path, note: dict[str, Any]) -> tuple[Rgba, tuple[float, float]] | None:
    """What the arms hide in this pose, for the bodies that have it painted."""
    if not path.is_file():
        return None
    with Image.open(path) as image:
        x, y = note["chest"]
        return np.asarray(image.convert("RGBA")), (note["ground"][0] - x, note["ground"][1] - y)


def _trousers(parts: np.ndarray, joints: dict[str, np.ndarray], note: dict[str, Any]) -> np.ndarray:
    """What lies below the sash or on a thigh, also on one that is lifted before the chest."""
    hips = ((joints["hip_r"] + joints["hip_l"]) / 2)[:2]
    neck = joints["neck"][:2]
    long = max(float(np.hypot(*(neck - hips))), 1e-6)
    spine = (neck - hips) / long
    y, x = np.mgrid[: parts.shape[0], : parts.shape[1]].astype(np.float32)
    x, y = (x - note["ground"][0]) / note["scale"], (note["ground"][1] - y) / note["scale"]
    up = (x - hips[0]) * spine[0] + (y - hips[1]) * spine[1]
    side = (x - hips[0]) * spine[1] - (y - hips[1]) * spine[0]
    belt = parts & 15 == MADE_OF.index("belt")
    sash = up[belt & (np.abs(side) < 0.12) & (up > 0) & (up < 0.5 * long)]
    waist = float(np.median(sash)) if len(sash) > 50 else 0.03 * long
    line, belly = waist_of(up, side, belt & (np.abs(up) < 0.5 * long)) or (waist, 0.0)

    def away(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        way = b - a
        share = np.clip(((x - a[0]) * way[0] + (y - a[1]) * way[1]) / max(float(way @ way), 1e-6), 0, 1)
        return np.asarray(np.hypot(x - a[0] - share * way[0], y - a[1] - share * way[1]))

    chest = away(hips + spine * waist, neck) / max(0.09, 0.45 * belly)
    thigh = np.minimum(*(np.minimum(away(joints[f"hip_{s}"][:2], joints[f"knee_{s}"][:2]),
                                    away(joints[f"knee_{s}"][:2], joints[f"ankle_{s}"][:2]))
                         for s in "rl")) / 0.06
    legs = parts >> 4 == LIMBS.index("legs") + 1
    if note.get("belly"):  # it hangs over the thighs, so the limbs were marked by hand
        return np.asarray((up < line) | legs)
    return np.asarray((up < line) | (thigh < chest) | legs)


def _one_garment(legs: np.ndarray, cloth: np.ndarray, scale: float, sash: float) -> np.ndarray:
    """The trousers without patches of jacket, and the jacket without patches of trousers.

    A small piece that touches the other garment more than its own belongs to the other one.
    What lies above the row of the ``sash`` never turns into trousers.
    """
    legs, reach = legs.copy(), _odd(0.012 * scale)
    for mine in (True, False):
        own = cloth & (legs == mine)
        marks, sizes = pieces(own)
        for tag in np.flatnonzero(sizes < _PATCH * scale**2) + 1:
            rows, cols = np.nonzero(marks == tag)
            if not mine and rows.mean() < sash:
                continue
            box = (slice(max(rows.min() - reach, 0), rows.max() + reach + 1),
                   slice(max(cols.min() - reach, 0), cols.max() + reach + 1))
            patch = marks[box] == tag
            around = grow(patch, reach) & cloth[box] & ~patch
            others = around & (legs[box] != mine)
            if others.sum() > 2 * (around.sum() - others.sum()):
                legs[box][patch] = not mine
    return legs


def even_legs(image: Rgba, stuff: np.ndarray, limbs: np.ndarray, scale: float) -> Rgba:
    """Give the leg in the shade the same tone in every pose.

    The model painted it nearly black in one pose and as bright as the other leg in the next, so it
    blinked when the poses followed each other. Only broad shadows change, not folds and lines.
    """
    cloth = stuff == MADE_OF.index("cloth")
    if not cloth.any():
        return image
    light = _light(image)
    level = light / _lit(light[cloth], "cloth")
    legs = cloth & (limbs == LIMBS.index("legs") + 1)
    less = 4  # broad shapes do not need every pixel
    size = (image.shape[1], image.shape[0])
    dim = Image.fromarray((legs & (level < 0.8)).astype(np.uint8) * 255).reduce(less)
    core = shrink(np.asarray(dim) > 140, _odd(0.03 * scale / less))
    marks, sizes = pieces(core)
    if not len(sizes):
        return image
    grey = Image.fromarray((np.clip(level, 0, 1) * 255).astype(np.uint8))
    soft = np.asarray(grey.filter(ImageFilter.BoxBlur(2)), np.float32) / 255
    gain = np.ones(light.shape, np.float32)
    for tag in range(1, len(sizes) + 1):  # each patch has its own darkness
        wide = Image.fromarray(grow(marks == tag, _odd(0.055 * scale / less)).astype(np.uint8) * 255)
        share = np.asarray(wide.filter(ImageFilter.BoxBlur(1)).resize(
            size, Image.Resampling.BILINEAR), np.float32) / 255
        here = legs & (share > 0)
        shade = here & (share > 0.5) & (level < 0.8)
        tone = float(np.quantile(level[shade], 0.75)) if shade.any() else 1.0
        if tone < FAR_LEG:
            ink = min(_INK, 0.5 * tone)  # a few legs are nearly black
            goal = min(FAR_LEG, 3.2 * tone)  # beyond that the grain of the picture shows
            old = np.clip(soft[here], 1e-3, 1)  # smooth, so that lines stay
            new = np.interp(old, (0, ink, tone, 1), (0, ink, goal, 1))
            gain[here] = np.maximum(gain[here], 1 + (new / old - 1) * share[here])
    out = image.copy()
    # Much more light would also show the squares that the compression left in the dark.
    rgb = image[..., :3].astype(np.float32)
    calm = _calm(rgb, legs & (gain > 1.2))
    share = np.clip((gain - 1.25) / 0.6, 0, 1) * 0.9
    # A leg that was nearly black has only a few steps of light: it gets one broad tone, and its lines.
    deep = legs & (gain > 1.5)
    if deep.any():
        layers = np.dstack([rgb * deep[..., None], gain * deep, deep]).astype(np.float32)
        broad = box_mean(box_mean(layers, 9), 9)
        broad = broad / np.maximum(broad[..., 4:], 1e-3)
        lift = broad[..., 3]
        wide_tone, own_tone = broad[..., :3] * lift[..., None], calm * gain[..., None]
        apart = np.abs(own_tone - wide_tone).max(-1) / np.maximum(wide_tone.max(-1), 1)
        flat = np.clip((lift - 1.7) / 0.4, 0, 1) * np.clip((0.65 - apart) / 0.25, 0, 1) * deep
        calm = calm * (1 - flat[..., None]) + broad[..., :3] * flat[..., None]
        gain = gain * (1 - flat) + lift * flat
        share = np.maximum(share, flat)
    share = share[legs][:, None]
    out[legs, :3] = np.clip(
        (rgb[legs] * (1 - share) + calm[legs] * share) * gain[legs][:, None] + 0.5, 0, 255
    ).astype(np.uint8)
    return out


def _calm(rgb: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """The mean of the pixels around, but only of those inside."""
    layers = np.dstack([rgb * inside[..., None], inside]).astype(np.float32)
    around = box_mean(box_mean(layers, 3), 2)
    count = around[..., 3]
    mean = around[..., :3] / np.maximum(count, 1e-3)[..., None]
    return np.asarray(np.where((count > 0.01)[..., None], mean, rgb))


def _odd(pixels: float) -> int:
    return max(1, round(pixels / 2)) * 2 + 1


def _light(image: Rgba) -> np.ndarray:
    weights = np.array([0.299, 0.587, 0.114], np.float32)
    return np.asarray(image[..., :3].astype(np.float32) @ weights / 255)


def _lit(light: np.ndarray, part: str) -> float:
    """The lit side of a part, in this drawing, so that one pose is not darker than the next."""
    usual, bright = np.quantile(light, (0.75, 0.96))
    return float(np.clip(max(usual, 0.8 * bright), 0.4 * LIT[part], 2 * LIT[part]))


def _pale(level: np.ndarray, mask: np.ndarray, bright: float) -> np.ndarray:
    """The light and shadow of cloth in a pale colour.

    The uniforms were painted dark blue. On white, their deep shadows look like dirt, and so does the
    grain of the picture. The shadows get lighter, and thin lines stay.
    """
    share = min(max((bright - 0.5) / 0.3, 0.0), 1.0)
    if share == 0:
        return level
    top, left = (int(v.min()) for v in np.nonzero(mask))
    bottom, right = (int(v.max()) + 1 for v in np.nonzero(mask))
    inside = mask[top:bottom, left:right]
    tones = np.full(inside.shape, 255, np.uint8)
    tones[inside] = (np.clip(level, 0, 1) * 255).astype(np.uint8)
    size = odd(0.014 * max(mask.shape))
    even = Image.fromarray(tones).filter(ImageFilter.MedianFilter(5))
    broad = np.asarray(even.filter(ImageFilter.MaxFilter(size)).filter(ImageFilter.MinFilter(size)))
    # Only cloth counts at its edge, not the paper around it.
    around = box_mean(box_mean(np.dstack([broad * inside, inside]).astype(np.float32), 3), 3)
    shade = np.clip((around[..., 0] / np.maximum(around[..., 1], 1e-3))[inside] / 255, 0.05, 1)
    grain = level / shade
    calm = np.asarray(even, np.float32)[inside] / 255 / shade
    grain = np.where(np.abs(grain - calm) < 0.3, calm, grain)
    lifted = np.interp(shade, (0, 0.15, 0.4, 0.75, 1), (0.6, 0.62, 0.74, 0.92, 1))
    lifted = lifted * np.minimum(grain, 1.15)
    return np.asarray(level * (1 - share) + np.minimum(lifted, np.maximum(level, 1)) * share)


def dye(image: Rgba, parts: np.ndarray, colours: dict[str, str], legs: np.ndarray | None = None) -> Rgba:
    """Give each part a new base colour and keep the painted light and shadow."""
    if legs is not None and "trousers" in colours:
        out = dye(image, parts, colours)
        out[legs] = dye(image, parts, {"cloth": colours["trousers"]})[legs]
        return out
    out = image.copy()
    light = _light(image)
    for index, part in enumerate(MADE_OF):
        mask = parts == index
        if part not in colours or not mask.any():
            continue
        base = np.array([int(colours[part][i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
        level = light[mask] / _lit(light[mask], part)
        if part == "cloth":
            level = _pale(level, mask, float(base @ (0.299, 0.587, 0.114)))
        level = level[:, None]
        shine = np.clip(level - 1, 0, 1) * 0.6
        made = np.minimum(level, 1) ** 0.9 * base * (1 - shine) + shine
        out[mask, :3] = np.clip(made * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


# --- making a kit from a painted fighter ----------------------------------------------------
def save(drawings: dict[str, Drawing], physique: Physique) -> None:
    """Store painted poses, trimmed, with a map of their parts. Needs scipy."""
    folder = FOLDER / physique.name
    folder.mkdir(parents=True, exist_ok=True)
    notes = {}
    for name, d in drawings.items():
        feet = [(d.ground[0] + d.joints[f"ankle_{side}"][0] * d.scale,
                 d.ground[1] - d.joints[f"ankle_{side}"][1] * d.scale) for side in "rl"]
        d = replace(d, image=_one_piece(d.image, feet, 0.09 * d.scale))
        ys, xs = np.nonzero(d.image[..., 3])
        top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        Image.fromarray(d.image[top:bottom, left:right]).save(
            folder / f"{name}.webp", quality=90, method=6)
        limbs = trace_parts(d, physique)
        parts = find_parts(d) if not physique.creature else find_clothes(d, limbs, physique)
        Image.fromarray((parts | limbs << 4)[top:bottom, left:right]).save(
            folder / f"{name}.png", optimize=True)
        notes[name] = {
            "ground": [float(d.ground[0] - left), float(d.ground[1] - top)], "scale": d.scale,
            "joints": {k: [round(float(c), 4) for c in v] for k, v in d.joints.items()}}
    (folder / "poses.json").write_text(json.dumps(notes, indent=0), "utf-8")


def _join(image: Rgba, spot: tuple[float, float], reach: float) -> None:
    """Close the thin gap between a foot and its cuff with the darkest colour next to it."""
    from scipy import ndimage

    y, x = np.mgrid[: image.shape[0], : image.shape[1]]
    near = np.hypot(x - spot[0], y - spot[1]) < reach
    there = image[..., 3] > 200
    gap = ndimage.binary_closing(there & near, np.ones((3, 3)), iterations=6) & near & ~there
    dark = np.where(there & near, image[..., :3].max(-1).astype(int), 256)
    ink = np.stack(np.unravel_index(int(dark.argmin()), dark.shape))
    image[gap] = (*image[ink[0], ink[1], :3], 255)


def _one_piece(image: Rgba, feet: Iterable[tuple[float, float]] = (), reach: float = 0) -> Rgba:
    """Drop what the model drew away from the fighter, but not a foot just below its cuff."""
    from scipy import ndimage

    step = 3  # a thread one pixel wide does not hold a hand
    small = np.asarray(Image.fromarray(image[..., 3]).reduce(step)) > 40
    marks, count = ndimage.label(small)
    if count < 2:
        return image
    sizes = np.asarray(ndimage.sum_labels(small, marks, range(count + 1)))
    others = small & (marks != int(sizes.argmax()))
    y, x = np.mgrid[: small.shape[0], : small.shape[1]]
    out = image.copy()
    for spot in feet:
        around = np.hypot(x * step - spot[0], y * step - spot[1]) < reach
        for tag in np.unique(marks[others & around]):
            if sizes[tag] > 0.01 * sizes.max():
                others &= marks != tag
                _join(out, spot, reach * 1.5)
    drop = np.repeat(np.repeat(others, step, 0), step, 1)[: image.shape[0], : image.shape[1]]
    out[ndimage.binary_dilation(drop, iterations=2)] = 0
    return out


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
    cloth = (blue >= red) & (blue > green) & (vivid > 0.42) & (top < 0.62)  # not blue-white hair
    faded = (blue >= red) & (blue >= green - 0.01) & (vivid > 0.15) & (top < 0.5)
    cloth = np.asarray(ndimage.binary_propagation(cloth, mask=cloth | faded))
    warm = (red > green) & (green >= blue * 0.8) & (vivid > 0.12) & (top > 0.2)
    warm |= (red - blue > 0.033) & (red >= green) & (green >= blue) & (top > 0.7)  # light on pale skin
    belt = warm & (vivid > 0.62) & (top > 0.3)
    pale = ~cloth & ~warm & ((vivid <= 0.42) | (blue >= red) & (top >= 0.62)) & (top > 0.42)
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
    waist = (spot("hip_r") + spot("hip_l")) / 2
    hair = pale & (head < 1.35) & (head < arm / (0.045 * drawing.scale))
    loose = pale & (blue >= red) & (arm > 0.075 * drawing.scale) & (y < waist[1])
    hair = np.asarray(ndimage.binary_propagation(hair, mask=hair | loose))  # a long ponytail
    if "nose" in drawing.joints:  # teeth are as pale as the hair
        mouth = spot("nose") - up * 0.035
        hair &= np.hypot(x - mouth[0], y - mouth[1]) > 0.034 * drawing.scale
    # Wraps are on the forearms only: a pale upper arm, fist or foot is lit skin.
    bare = np.minimum(*(_distance(x, y, spot(f"shoulder_{s}"),
                                  (spot(f"shoulder_{s}") + 3 * spot(f"elbow_{s}")) / 4) for s in "rl"))
    foot = np.minimum(*(np.hypot(x - at[0], y - at[1]) for at in (spot("ankle_r"), spot("ankle_l"))))
    fists = [spot(f"wrist_{s}") * 1.27 - spot(f"elbow_{s}") * 0.27 for s in "rl"]
    fist = np.minimum(*(np.hypot(x - at[0], y - at[1]) for at in fists))
    warm |= pale & ~hair & ((fist < 0.042 * drawing.scale)
                            | ((bare < arm) & (bare < 0.07 * drawing.scale))
                            | ((foot < 0.13 * drawing.scale) & (foot < arm)))
    pale &= ~warm
    limb = np.minimum(arm, bare) < 0.06 * drawing.scale  # tanned skin in the shade is as vivid as a belt
    limb |= head < 1.2
    belt &= ~limb | (vivid > 0.85)
    dull = warm & ~limb & (vivid > 0.45) & (np.hypot(x - waist[0], y - waist[1]) < 0.36 * drawing.scale)
    belt = _large(belt, ndimage)
    belt = np.asarray(ndimage.binary_propagation(belt, mask=dull | belt))
    solid = drawing.image[..., 3] > 0
    out = np.zeros(pale.shape, np.uint8)
    for name, mask in (("skin", warm & ~belt), ("wraps", pale & ~hair), ("cloth", cloth),
                       ("hair", _large(hair, ndimage)), ("belt", belt)):
        out[mask & solid] = MADE_OF.index(name)
    return out


def find_clothes(drawing: Drawing, limbs: np.ndarray, physique: Physique) -> np.ndarray:
    """The trousers and the belt of a creature. The rest keeps the colours it was painted in."""
    from scipy import ndimage

    rgb = drawing.image[..., :3].astype(np.float32) / 255
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    vivid = (rgb.max(-1) - rgb.min(-1)) / np.maximum(rgb.max(-1), 1e-3)
    h, w = limbs.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    unit = drawing.scale

    def spot(name: str) -> np.ndarray:
        point = drawing.joints[name]
        return np.array([drawing.ground[0] + point[0] * unit, drawing.ground[1] - point[1] * unit],
                        dtype=np.float32)

    legs = limbs == 1 + LIMBS.index("legs")
    waist = (spot("hip_r") + spot("hip_l")) / 2
    near = np.hypot(x - waist[0], y - waist[1])
    low = legs | (near < 0.16 * unit)
    coat = parse_hex(physique.hide)
    cold = coat[2] >= coat[0]  # black fur is a little blue
    sure, maybe = (0.6, 0.46) if cold else (0.42, 0.12)
    cloth = (blue >= red) & (blue > green) & (vivid > sure) & low
    pale = (blue >= red) & (blue >= green - 0.01) & (vivid > maybe) & low  # its lights and shadows
    between = np.zeros(limbs.shape, bool)  # from the thigh to the shin there is nothing but trousers
    for side in "rl":
        knee = spot(f"knee_{side}")
        thigh = float(np.hypot(*(spot(f"hip_{side}") - knee)))
        between |= np.hypot(x - knee[0], y - knee[1]) < 0.7 * thigh
    for side in "rl":
        ankle = spot(f"ankle_{side}")
        between &= np.hypot(x - ankle[0], y - ankle[1]) > 0.13 * unit
    orange = (red > green * 1.3) & (vivid > 0.5)
    region = cloth | pale | (legs & between & ~orange)
    if cold:  # the shadows of the fur are as blue as the trousers, but darker
        arms = [2 + LIMBS.index(n) for n in ("arm_near", "arm_far")]
        arm = np.isin(rough_parts(drawing, physique), arms)
        lit = rgb.max(-1) > np.where(vivid > 0.66, 0.2, 0.3)
        deep = (vivid > 0.85) & (blue > 0.13) & (y > waist[1] + 0.06 * unit)  # the far trouser leg
        region = (region & (lit | (legs & ~arm))) | deep
        cloth &= region
    cloth = ndimage.binary_propagation(cloth, mask=region)
    golden = 1.62 if coat[0] > coat[2] * 1.5 else 1.12  # golden fur is not a belt
    belt = ((red > green * golden) & (green > blue) & (vivid > (0.7 if golden > 1.5 else 0.55))
            & (red > 0.25) & (near < 0.3 * unit))
    if physique.red:  # shaded red skin is as vivid as a sash, but not as yellow
        belt &= green - blue > 0.18 * red
    if cold:  # nothing else on a black body is red
        belt |= (red > green * 1.5) & (red > blue * 1.3) & (red > 0.35) & (near < 0.5 * unit)
    out = np.zeros(limbs.shape, np.uint8)
    out[_large(cloth, ndimage)] = MADE_OF.index("cloth")
    out[_large(belt, ndimage)] = MADE_OF.index("belt")
    out[(drawing.image[..., 3] == 0) | np.isin(limbs, [
        1 + LIMBS.index("arm_near"), 1 + LIMBS.index("arm_far")])] = 0
    return out


def _large(mask: np.ndarray, ndimage: Any) -> np.ndarray:
    """Drop specks: teeth and eyes are as pale as the hair, lips as red as the belt."""
    marks, count = ndimage.label(mask, np.ones((3, 3)))
    sizes = np.asarray(ndimage.sum_labels(mask, marks, range(count + 1)))
    return np.asarray(sizes[marks] > max(150, 0.06 * sizes.max(initial=0)))
