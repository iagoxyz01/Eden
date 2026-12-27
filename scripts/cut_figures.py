"""Cut painted turnarounds (front, side, back) into the layers that ``spriteforge.overworld`` moves.

    python scripts/cut_figures.py SHEET.png NAME [NAME.json]

The sheet is 1216 x 832 with the three views standing at the columns of ``VIEWS``. The figures were
painted over the mannequin of ``joints``, so the bones are known. The optional JSON moves joints of a
view, in shares of the body height, after the side view was turned to the right:
{"side": {"wrist_r": [0.02, 0.35]}, "faces_left": true, "robe": true}. Needs SciPy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from spriteforge.fighter.matte import cut_out
from spriteforge.overworld.skin import FOLDER, STUFF
from spriteforge.storage.images import Rgba

VIEWS = {"S": 210, "E": 610, "N": 1010}
FLOOR, BODY = 780, 700
KEPT = 0.6  # the layers are stored at this share of the sheet
Point = tuple[float, float]


def joints(view: str, wide: float = 1.0) -> dict[str, Point]:
    """Where the mannequin has its joints: to the right and up, in body heights."""
    if view == "E":
        return {"neck": (-.01, .60), "hips": (0, .335),
                "shoulder_r": (-.012, .585), "elbow_r": (-.045, .465), "wrist_r": (-.03, .35),
                "hip_r": (0, .335), "knee_r": (.005, .185), "ankle_r": (0, .045)}
    out: dict[str, Point] = {"neck": (0, .60), "hips": (0, .335)}
    first = -1 if view == "S" else 1
    for side, sign in (("r", first), ("l", -first)):
        shoulder, hip = sign * .095 * wide, sign * .05 * wide
        out |= {f"shoulder_{side}": (shoulder, .585), f"elbow_{side}": (shoulder + sign * .06, .475),
                f"wrist_{side}": (shoulder + sign * .115, .365), f"hip_{side}": (hip, .335),
                f"knee_{side}": (hip + sign * .012, .185), f"ankle_{side}": (hip + sign * .018, .045)}
    return out


def materials(rgb: np.ndarray, note: dict[str, object]) -> np.ndarray:
    """What every pixel is made of, told by the hue that it was painted with."""
    pixels = np.asarray(Image.fromarray(rgb).convert("HSV"), np.float32)
    hue, rich, light = pixels[..., 0] * 360 / 255, pixels[..., 1] / 255, pixels[..., 2] / 255
    out = np.zeros(hue.shape, np.uint8)
    seen = (rich > .22) & (light > .12)
    faint = .23 if "cream" in note else .3
    for name, low, high, least in (  # the lines take a little of the colour beside them
            ("hair", 70, 172, .22), ("cloth", 172, 262, faint), ("accent", 285, 348, .3)):
        tinted = (hue >= low) & (hue < high) & (rich > .5) & (light > .05)
        out[tinted] = STUFF.index(name)
        out[seen & (hue >= low) & (hue < high) & (rich > least)] = STUFF.index(name)
    if "hide" in note:  # a green creature: what is painted like hair is its skin
        out[out == STUFF.index("hair")] = STUFF.index("skin")
    if "hair_light" in note:  # trimmings in the green of the hair, only darker
        dull = (out == STUFF.index("hair")) & (light < float(note["hair_light"]))  # type: ignore[arg-type]
        out[dull] = STUFF.index(str(note.get("green", "leather")))
    scarlet = seen & (hue >= 334) & (rich > .5) & (light > .35)
    out[scarlet] = STUFF.index("accent")
    warm = seen & ~scarlet & ((hue < 48) | (hue > 348))
    # Skin is light and pale, leather is dark or rich.
    palest = float(note.get("skin_rich", .06))  # type: ignore[arg-type]
    skin = (light > .72) & (rich > palest) & (rich < .55) & ((hue < 48) | (hue > 348))
    out[skin] = STUFF.index("skin")
    out[warm & ~skin & (light < .8)] = STUFF.index("leather")
    grey = ~seen & ~skin & (light > .16)
    out[grey] = STUFF.index("skin" if "bone" in note else "grey")
    if "cream" in note:  # an apron or a hem that keeps its colour
        pale = (light > .72) & (rich < .45)
        out[pale & (hue > float(note["cream"])) & (hue < 62)] = 0  # type: ignore[arg-type]
        white = (light > .8) & (rich < float(note.get("white", .035)))  # type: ignore[arg-type]
        glint = white & ~ndimage.binary_opening(white, iterations=2) & ndimage.binary_dilation(
            out == STUFF.index("skin"), iterations=3)
        out[white] = 0
        out[glint] = STUFF.index("skin")
        out[seen & (hue > 38) & (hue < 69)] = 0  # gold and khaki
        out[grey] = 0
        out[(light > .5) & (rich > .1) & (hue > 172) & (hue < 230)] = STUFF.index("cloth")
    if "pale" in note:  # a face as white as the clothes, told apart by its warmth
        out[(light > float(note["pale"])) & (rich > .015) & (rich < .16) & (  # type: ignore[arg-type]
            hue < 44)] = STUFF.index("skin")
    return np.asarray(ndimage.median_filter(out, 5))


def _far(shape: tuple[int, int], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of every pixel to the bone from ``a`` to ``b``."""
    ys, xs = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    along = b - a
    t = np.clip(((xs - a[0]) * along[0] + (ys - a[1]) * along[1]) / max(float(along @ along), 1), 0, 1)
    return np.asarray(np.hypot(xs - a[0] - t * along[0], ys - a[1] - t * along[1]))


def _filled(image: Rgba, hidden: np.ndarray) -> Rgba:
    """What an arm covered gets the colours around it."""
    out = image.copy()
    light = image[..., :3].astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    known = (image[..., 3] > 200) & (light > 62) & ~ndimage.binary_dilation(hidden, iterations=5)
    if not known.any():
        return out
    rows, cols = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    spread = image[rows, cols]
    soft = np.stack([ndimage.gaussian_filter(spread[..., c].astype(np.float32), (5, 2))
                     for c in range(3)], -1)
    out[hidden, :3] = soft[hidden]
    out[hidden, 3] = 255
    return out


def whole(figure: Rgba, painted: np.ndarray, turned: object, thick: int) -> Rgba:
    """Grey trimmings look like the backdrop. Thin gaps inside the figure get their pixels back."""
    solid = np.pad(figure[..., 3] > 128, 40)
    gaps = (ndimage.binary_closing(solid, iterations=thick) & ~solid)[40:-40, 40:-40]
    out = figure.copy()
    out[gaps, :3] = (painted[:, ::-1] if turned else painted)[gaps]
    out[gaps, 3] = 255
    return out


def lifted(painted: np.ndarray, share: float) -> Rgba:
    """Cut out a figure whose grey trousers are nearly the backdrop, only lighter."""
    light = ndimage.median_filter(painted.astype(np.float32).mean(2), 7)
    base = float(np.median(light[:40]))
    grey = ndimage.median_filter(np.ptp(painted.astype(np.float32), 2), 7) < 30
    legs = grey & (light > base * share) & (light < base * 1.5)
    legs[:int(FLOOR - .36 * BODY)] = False
    legs = ndimage.binary_opening(legs, iterations=3)
    spots, _ = ndimage.label(legs)
    sizes = np.bincount(spots.ravel())
    sizes[0] = 0
    legs = ndimage.binary_dilation(sizes[spots] > 400, iterations=2)
    bright = painted.copy()
    bright[legs] = 235
    figure = cut_out(bright)
    figure[legs, :3] = painted[legs]
    return figure


def iris(figure: Rgba, foot: Point, spot: list[float], colour: str = "#5a2f33") -> None:
    """An eye that the model left empty: x, y, width and height in body heights."""
    x, y, wide, high = (c * BODY for c in spot)
    big = Image.new("RGBA", (figure.shape[1] * 4, figure.shape[0] * 4))
    pen = ImageDraw.Draw(big)

    def oval(dx: float, dy: float, share: float, fill: str) -> None:
        cx, cy = (foot[0] + x + dx * wide) * 4, (foot[1] - y - dy * high) * 4
        pen.ellipse((cx - 2 * wide * share, cy - 2 * high * share,
                     cx + 2 * wide * share, cy + 2 * high * share), fill=fill)

    oval(0, 0, 1, "#1c1016")
    oval(0, -.04, .8, colour)
    oval(0, .02, .45, "#1c1016")
    oval(.05, .26, .3, "#ffffff")
    drawn = Image.alpha_composite(Image.fromarray(figure), big.resize(
        (figure.shape[1], figure.shape[0]), Image.Resampling.LANCZOS))
    figure[:] = np.asarray(drawn)


def layers(view: str, figure: Rgba, foot: Point, note: dict[str, object]) -> tuple[
        dict[str, Rgba], dict[str, np.ndarray]]:
    """The pictures of all parts of one view and the joints in pixels of the figure."""
    wide = float(note.get("wide", 1))  # type: ignore[arg-type]
    moved = note.get({"S": "front", "E": "side", "N": "back"}[view], {})
    at = {k: np.array([foot[0] + x * BODY, foot[1] - y * BODY], np.float32)
          for k, (x, y) in {**joints(view, wide), **moved}.items()}  # type: ignore[dict-item]
    solid = figure[..., 3] > 0
    shape = solid.shape
    robe, plated = bool(note.get("robe")), bool(note.get("plated"))
    ys, xs = np.mgrid[:shape[0], :shape[1]]
    reach = {}
    thick = float(note.get("thick", 1)) * BODY  # type: ignore[arg-type]
    for side in "rl":
        if f"shoulder_{side}" not in at:
            continue
        hand = at[f"wrist_{side}"] + (at[f"wrist_{side}"] - at[f"elbow_{side}"]) * .7
        reach[f"arm_{side}_1"] = _far(shape, at[f"shoulder_{side}"], at[f"elbow_{side}"]) / (
            .052 * thick)
        reach[f"arm_{side}_2"] = _far(shape, at[f"elbow_{side}"], hand) / (.056 * thick)
        sole = at[f"ankle_{side}"] + np.array([0, .03 * BODY])
        reach[f"leg_{side}_1"] = _far(shape, at[f"hip_{side}"], at[f"knee_{side}"]) / (.055 * thick)
        shin = _far(shape, at[f"knee_{side}"], sole) / (.06 * thick)
        if view == "E":
            shin = np.minimum(shin, _far(shape, sole, sole + np.array([.075 * BODY, 0])) / (.05 * BODY))
        reach[f"leg_{side}_2"] = shin
    girth = (.085 if view == "E" else .1 * wide) * BODY
    reach["body"] = _far(shape, at["neck"] + np.array([0, girth * .8]), at["hips"]) / girth
    if view == "E" and "over" in note:  # the arm hangs in the middle of the chest and lies over it
        for half in ("arm_r_1", "arm_r_2"):
            near = reach[half] < float(note["over"])  # type: ignore[arg-type]
            reach[half] = np.where(near, reach[half] * .05, reach[half] + 2)
    names = list(reach)
    nearest = np.argmin(np.stack(list(reach.values())), 0)
    part = np.array(names)[nearest]

    chin = at["neck"][1] - .03 * BODY
    stuff = materials(figure[..., :3], note)
    hair = ndimage.binary_opening(stuff == STUFF.index("hair"), iterations=1) & solid
    head = solid & (ys < chin)
    arm_up = np.isin(part, [n for n in names if n.startswith("arm")]) & (ys > chin - .02 * BODY)
    head &= ~arm_up | hair
    # Hair that hangs below the chin belongs to the head; seen from the front it lies behind the body.
    locks, _ = ndimage.label(hair)
    hair = np.isin(locks, np.unique(locks[hair & (ys < chin - .03 * BODY)]))
    tails = hair & (ys >= chin) & (ys < at["hips"][1] + .1 * BODY)
    hem = at["hips"][1] + float(note.get("hem", .28 if robe else .055)) * BODY  # type: ignore
    skirt = np.isin(part, [n for n in names if n.startswith("leg")]) & (
        (ys < hem) | ((stuff == STUFF.index("cloth")) & (ys < at["knee_r"][1] + .03 * BODY)))
    if note.get("long"):  # a dress down to the ground: only the shoes move under it
        shoe = ndimage.binary_dilation(ndimage.binary_opening(
            (stuff == STUFF.index("leather")) & (ys > hem), iterations=2), iterations=5)
        skirt = np.isin(part, [n for n in names if n.startswith("leg")]) & ~shoe
        hem = float(ys.max())
    owner = np.where(head | tails, "head", np.where(skirt, "body", part))
    if "arm_of" in note:  # a bare arm or a sleeve beside a waistcoat of another colour
        def near(names_: object) -> np.ndarray:
            same = np.isin(stuff, [STUFF.index(m) for m in names_])  # type: ignore[attr-defined]
            return np.asarray(ndimage.binary_dilation(
                ndimage.binary_opening(same, iterations=2),
                iterations=int(note.get("rim", 5))))  # type: ignore[call-overload]

        fore = np.char.startswith(owner, "arm") & np.char.endswith(owner, "_2")
        strange = np.char.startswith(owner, "arm") & ~near(note["arm_of"]) & (
            reach["body"] < (1.1 if view != "E" else 1.3 if "bone" in note else 99))
        if "fore" in note:
            strange |= fore & ~near(note["fore"]) & ((reach["body"] < 1.7) | (view == "E"))
        if view == "E" and "hand_end" in note:
            under = at["wrist_r"][1] + float(note["hand_end"]) * BODY  # type: ignore[arg-type]
            strange |= fore & (ys > under)
        behind_it = np.where((view != "E") | (ys < hem), "body", "leg_r_1")
        owner = np.where(strange, behind_it, owner)
    if view == "E":  # one painted leg serves for both, so the other one goes
        astray = np.char.startswith(owner, "leg") & (np.minimum(
            reach["leg_r_1"], reach["leg_r_2"]) > float(note.get("leg", 1.0)))  # type: ignore[arg-type]
        owner = np.where(astray, "", owner)
    if view == "E":  # the whole hand and its cuff go along with the arm
        by_hand = (np.abs(ys - at["wrist_r"][1] - .02 * BODY) < .1 * BODY) & (owner == "body") & (
            "hand_end" not in note)
        cuff = (reach["arm_r_2"] < 1.7) & (stuff == STUFF.index("leather")) & ("over" not in note)
        owner = np.where(by_hand & (cuff | (
            (reach["arm_r_2"] < 3.5) & (stuff == STUFF.index("skin")))), "arm_r_2", owner)
    if robe:  # a sleeve ends at the hand, and the robe behind it goes on
        palm = ndimage.binary_dilation(ndimage.binary_opening(
            stuff == STUFF.index("skin"), iterations=2), iterations=int(
                note.get("palm", 4) if view != "E" else 4))  # type: ignore[call-overload]
        for side in "rl" if view != "E" else "r":
            past = (ys > at[f"wrist_{side}"][1] - .01 * BODY) & ~palm & (
                (stuff == STUFF.index("cloth")) | ("cream" in note and view != "E"))
            past = ndimage.binary_dilation(past, iterations=3) & ~palm
            owner = np.where(past & np.char.startswith(owner, f"arm_{side}"), "body", owner)
    elif view == "E" and not (plated or note.get("gloves")):  # what lies behind the hand is no hand
        palm = ndimage.binary_dilation(ndimage.binary_opening(
            stuff == STUFF.index("skin"), iterations=2), iterations=4)
        low = ys > at["wrist_r"][1] + float(note.get("low", .045)) * BODY  # type: ignore
        owner = np.where(low & ~palm & np.char.startswith(owner, "arm"), "", owner)
    loose = solid & (owner != "head") & (stuff == STUFF.index("accent")) & (
        np.min(np.stack(list(reach.values())), 0) > 1.25)  # a cape beside the body
    if view == "E" and note.get("cape") == "cloth":  # one of the colour of the tabard
        limb = np.char.startswith(owner, "arm") | np.char.startswith(owner, "leg") | (owner == "")
        cloak = ndimage.binary_opening(stuff == STUFF.index("cloth"), iterations=3)
        loose |= solid & limb & ndimage.binary_dilation(cloak, iterations=9) & (
            ys > at["shoulder_r"][1]) & (xs < at["elbow_r"][0])
        lining = (stuff == STUFF.index("leather")) | (stuff == STUFF.index("skin"))
        loose |= solid & limb & ndimage.binary_dilation(lining, iterations=4) & (
            ys > at["elbow_r"][1]) & (xs < at["wrist_r"][0] - .035 * BODY)
    owner = np.where(loose, "back", owner)

    out: dict[str, Rgba] = {}

    def keep(name: str, mask: np.ndarray, source: Rgba = figure) -> None:
        spots, count = ndimage.label(mask)
        if count > 1:  # crumbs of the neighbours
            sizes = np.bincount(spots.ravel())[1:]
            mask = np.isin(spots, np.nonzero(sizes > .2 * sizes.max())[0] + 1)
        mask = ndimage.binary_dilation(mask, iterations=3) & (source[..., 3] > 0)  # closes the seams
        soft = ndimage.gaussian_filter(mask.astype(np.float32), .8)
        layer = source.copy()
        layer[..., 3] = np.minimum(layer[..., 3], (soft * 255).round()).astype(np.uint8)
        out[name] = layer

    behind = tails if view == "S" and not note.get("beard") else np.zeros_like(tails)
    keep("back", (behind | loose) & solid)
    keep("head", solid & (owner == "head") & ~behind)
    trunk = solid & (owner == "body") & ~loose
    if "palm" in note:  # crumbs of the cuffs
        trunk &= ndimage.binary_opening(trunk, iterations=7) | (np.abs(xs - at["neck"][0]) < .12 * BODY)
    if view == "E" and "cream" in note:  # the outline of the hand does not stay on the coat
        trunk &= ~ndimage.binary_dilation(np.char.startswith(owner, "arm"), iterations=5)
    if view == "E" and note.get("clean"):  # nor does a piece of the hand itself
        trunk &= ~(ndimage.binary_dilation(ndimage.binary_opening(
            stuff == STUFF.index("skin"), iterations=2), iterations=6) & (ys > at["elbow_r"][1]))
    middle = ndimage.binary_closing(np.pad(trunk, 60), iterations=26)[60:-60, 60:-60]
    sides = np.where(trunk, xs, xs.max()).min(1), np.where(trunk, xs, 0).max(1)
    middle |= (xs >= sides[0][:, None]) & (xs <= sides[1][:, None]) & np.char.startswith(owner, "arm")
    middle |= reach["body"] < .92
    covered = middle & solid & ~trunk & ~loose & (ys > chin) & (ys < hem)
    # Below the chin the chest goes on for a little, so that a nod opens no gap.
    neckline = (np.abs(xs - at["neck"][0]) < .07 * BODY) & (ys >= chin - .04 * BODY) & (
        ys < chin + 8) & solid
    body = _filled(figure, (covered | neckline) & ~trunk)
    keep("body", trunk | covered | neckline, body)
    for name in names:
        if name == "body":
            continue
        kind, side, half = name.split("_")
        joint = at[f"{'elbow' if kind == 'arm' else 'knee'}_{side}"]
        own = owner == name
        round_joint = (np.hypot(xs - joint[0], ys - joint[1]) < .045 * BODY) & np.char.startswith(
            owner.astype(str), f"{kind}_{side}")
        mask = solid & (own | round_joint)
        if kind == "leg" and half == "1":  # the thigh goes on under the clothes
            mask |= solid & (reach[name] < .8)
            palm = np.char.startswith(owner, "arm") & mask  # the hand that hung before it
            keep(name, mask, _filled(figure, ndimage.binary_dilation(palm, iterations=2) & solid)
                 if view == "E" and "arm_of" in note else figure)
            continue
        if kind == "arm" and note.get("comb"):  # the outline of long hair is no part of the sleeve
            wide = ndimage.binary_opening(mask, iterations=6)
            mask &= ndimage.binary_dilation(wide, iterations=5)
        keep(name, mask)
        if kind == "leg" and "shin" in note:  # the skirt hides it: it goes on in the colour of the sock
            layer = out[name]
            rows = np.nonzero((layer[..., 3] > 200).sum(1) > .04 * BODY)[0]
            if not len(rows):
                raise ValueError(f"{name} ({view}) is all under the clothes: make \"hem\" smaller")
            top = int(rows[0]) + 5
            rise = int(float(note["shin"]) * BODY)  # type: ignore[arg-type]
            layer[top - rise:top] = layer[top]
    return out, at


def cut(sheet: Path, name: str, note: dict[str, object]) -> None:
    picture = np.asarray(Image.open(sheet).convert("RGB"))
    for x, y, w, h in note.get("mend", []):  # type: ignore[attr-defined]
        picture = picture.copy()  # a mistake of the painter gets the colour on its left
        picture[y:y + h, x:x + w] = np.median(picture[y:y + h, x - 6:x].reshape(-1, 3), 0)
    for patch in note.get("patch", []):  # type: ignore[attr-defined]
        whole_sheet = Image.fromarray(picture)  # a shape in the colour of a spot, with one inked edge
        pen = ImageDraw.Draw(whole_sheet)
        pen.polygon([tuple(p) for p in patch["shape"]], fill=whole_sheet.getpixel(tuple(patch["like"])))
        pen.line([tuple(p) for p in patch["ink"]], fill="#0c1410", width=patch.get("width", 5),
                 joint="curve")
        picture = np.asarray(whole_sheet)
    pieces: list[tuple[str, str, Rgba]] = []
    saved: dict[str, object] = {}
    span = int(note.get("window", 235))  # type: ignore[call-overload]
    for view, column in VIEWS.items():
        left, right = column - span, column + span
        painted = picture[:, max(left, 0):right]
        lift = float(note.get("lift", 0))  # type: ignore[arg-type]
        figure = lifted(painted, lift) if lift else cut_out(painted)
        if view == "E" and note.get("faces_left"):
            figure = figure[:, ::-1].copy()
        figure = whole(figure, painted,
                       note.get("faces_left") and view == "E", int(
                           note.get("close_back" if view == "N" else "close", note.get("close", 6))))  # type: ignore
        rows = np.nonzero((figure[..., 3] > 128).sum(1) > 4)[0]
        foot = (column - max(left, 0), float(rows.max() + 1))
        if view == "E" and "iris" in note:
            iris(figure, foot, note["iris"])  # type: ignore[arg-type]
        if "fringe" in note:  # stray colours of the clothes under the hair
            stray = ndimage.binary_dilation(
                materials(figure[..., :3], note) == STUFF.index("cloth"), iterations=2)
            stray[int(foot[1] - float(note["fringe"]) * BODY):] = False  # type: ignore[arg-type]
            figure = _filled(figure, stray & (figure[..., 3] > 0))
        for eye in note.get("eyes", {}).get(view, []):  # type: ignore[attr-defined]
            iris(figure, foot, eye, "#a3201c")
        made, at = layers(view, figure, foot, note)
        own = {}
        for part, layer in made.items():
            solid = layer[..., 3] > 8
            if solid.sum() < (400 if part == "back" else 40):
                continue
            ys, xs = np.nonzero(solid)
            box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            pieces.append((view, part, layer[box[1]:box[3], box[0]:box[2]]))
            own[part] = {"at": [round(float(box[0]) * KEPT, 2), round(float(box[1]) * KEPT, 2)]}
        saved[view] = {
            "foot": [round(c * KEPT, 2) for c in foot], "layers": own,
            "joints": {k: [round(float(c) * KEPT, 2) for c in v] for k, v in at.items()}}
    # All layers on one sheet, in rows.
    small = [(v, p, Image.fromarray(i).convert("RGBa").resize(
        (max(1, round(i.shape[1] * KEPT)), max(1, round(i.shape[0] * KEPT))),
        Image.Resampling.LANCZOS).convert("RGBA")) for v, p, i in pieces]
    small.sort(key=lambda s: -s[2].height)
    x = y = row = 0
    width = 900
    spots = []
    for _, _, layer in small:
        if x + layer.width > width:
            x, y, row = 0, y + row + 2, 0
        spots.append((x, y))
        x, row = x + layer.width + 2, max(row, layer.height)
    atlas = Image.new("RGBA", (width, y + row))
    for (view, part, layer), spot in zip(small, spots, strict=True):
        atlas.paste(layer, spot)
        saved[view]["layers"][part]["box"] = [*spot, layer.width, layer.height]  # type: ignore[index]
    FOLDER.mkdir(parents=True, exist_ok=True)
    atlas.save(FOLDER / f"{name}.webp", quality=92, method=6)
    made_of = materials(np.asarray(atlas.convert("RGB")), note) * (np.asarray(atlas)[..., 3] > 0)
    for (_, part, layer), (x, y) in zip(small, spots, strict=True):  # olive trimmings are no hair
        if part not in ("head", "back"):
            piece = made_of[y:y + layer.height, x:x + layer.width]
            piece[piece == STUFF.index("hair")] = STUFF.index(str(note.get("green", "leather")))
            if part.startswith("leg") and note.get("leggings"):
                piece[(piece == STUFF.index("cloth")) | (piece == 0)] = STUFF.index("grey")
    if not note.get("plated"):  # the white of the eyes is not a piece of the trousers
        for (_, part, layer), (x, y) in zip(small, spots, strict=True):
            if part == "head":
                face = made_of[y:y + layer.height, x:x + layer.width]
                face[face == STUFF.index("grey")] = 0
                if "hide" in note:
                    face[face == STUFF.index("leather")] = 0
    Image.fromarray(made_of.astype(np.uint8)).save(FOLDER / f"{name}.png", optimize=True)
    (FOLDER / f"{name}.json").write_text(json.dumps(
        {"scale": BODY * KEPT, "robe": bool(note.get("robe")), "views": saved}), "utf-8")


if __name__ == "__main__":
    extra = json.loads(Path(sys.argv[3]).read_text("utf-8")) if len(sys.argv) > 3 else {}
    cut(Path(sys.argv[1]), sys.argv[2], extra)
