"""Draw the key poses of a fighter with a neural model, always next to the same reference."""

from __future__ import annotations

import colorsys
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
from PIL import Image, ImageFilter

from spriteforge.backends.base import BackendRequest, GenerationBackend
from spriteforge.conditioning.controlnet import ControlNetConditioner
from spriteforge.conditioning.masks import MaskConditioner
from spriteforge.conditioning.pose import PoseConditioner
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.fighter.assemble import Drawing
from spriteforge.fighter.hybrid import PARTS, covered, snapped, trace_parts, turned_head
from spriteforge.fighter.keyposes import HARD, LEGS_ONLY, SHEETS, TURNED, WORDS, joints_of
from spriteforge.fighter.kit import find_clothes, find_parts
from spriteforge.fighter.mannequin import BACKDROP, draw_mannequin
from spriteforge.fighter.matte import cut_out
from spriteforge.fighter.physique import Physique
from spriteforge.pixel.color import parse_hex
from spriteforge.render.character import character_materials
from spriteforge.render.raster import Vec
from spriteforge.storage.images import Rgba

BODY, FLOOR, HEIGHT = 512, 664, 704  # pixels on the canvas
REFERENCE, STAND = 480, 215  # width of the reference beside every sheet, and where it stands
# CLIP reads 77 tokens, so what matters most comes first.
STYLE = ("full body, from side, simple grey background, multiple views, anime coloring, cel shading, "
         "masterpiece")
AVOID = ("aura, glow, headband, blindfold, motion lines, white outline, extra arms, extra legs, bad "
         "anatomy, bad hands, missing finger, extra digits, two-tone, torn clothes, text, logo, lowres, "
         "worst quality, signature, blurry, sketch, monochrome, drop shadow, floor")
OUTFITS = {
    "gi": "solid {cloth} sleeveless kimono, {cloth} shirt, {pants} pants, {cape} karate belt, "
          "barefoot",
    "bare": "topless, bare chest, {pants} pants, barefoot",
    "shirt": "{cloth} sleeveless shirt, {pants} pants, {boots} boots",
    "tunic": "{cloth} sleeveless tunic, {pants} pants, {boots} boots",
    "armor": "{armor} armor, {pants} pants, {boots} boots",
    "robe": "{cloth} robe, {pants} pants",
}
HAIRS = {"spiky": "spiky {hair} hair", "short": "short {hair} hair", "long": "long {hair} hair",
         "ponytail": "{hair} hair, high ponytail", "topknot": "{hair} hair, topknot, chonmage",
         "none": "bald"}
Step = Callable[[float, str], None]


def colour_name(value: str) -> str:
    """The plain colour word that an image model understands."""
    r, g, b = (c / 255 for c in parse_hex(value))
    hue, light, vivid = colorsys.rgb_to_hls(r, g, b)
    if light < 0.13 or (light < 0.24 and vivid < 0.25):
        return "black"
    if light > 0.84:
        return "white"
    if vivid < 0.14:
        return "grey"
    names = [(15, "red"), (43, "orange"), (68, "yellow"), (165, "green"), (195, "aqua"),
             (255, "blue"), (292, "purple"), (342, "pink"), (361, "red")]
    name = next(n for top, n in names if hue * 360 < top)
    if name in ("orange", "red") and light < 0.42 and vivid < 0.6:
        return "brown"
    if name == "orange" and light > 0.6 and vivid < 0.75:
        return "beige"
    return "navy blue" if name == "blue" and light < 0.32 else name


def tags(spec: CharacterSpec, poses: list[str], physique: Physique) -> str:
    """The prompt in the tag style that anime models were trained on."""
    look = spec.appearance
    colour = {k: colour_name(v) for k, v in look.materials.items()}
    if physique.creature:
        parts = [physique.who, "muscular", "topless", f"{colour['pants']} pants",
                 f"{colour['cape']} karate belt", "barefoot", "clenched hands"]
        parts += list(dict.fromkeys(WORDS[p] for p in poses if p in WORDS))
        return ", ".join([*parts, STYLE])
    hair = HAIRS.get(look.hair, HAIRS["short"]).format(**colour)
    parts = [physique.who, "martial artist", hair, "sharp blue eyes"]
    parts += ["dark skin"] if sum(parse_hex(look.materials["skin"])) < 360 else []
    parts += [f"{colour['hair']} beard"] if look.beard else []
    parts += [f"{colour['cape']} headband"] if spec.equipment.headgear == "headband" else []
    parts += [OUTFITS.get(look.outfit, OUTFITS["shirt"]).format(**colour)]
    parts += [f"{colour['gloves']} boxing gloves"] if "gloves" in colour else ["bandaged forearms"]
    parts += list(dict.fromkeys(WORDS[p] for p in poses if p in WORDS))
    return ", ".join([*parts, STYLE])


@dataclass
class Cell:
    pose: str
    ground: int  # x of the ground point on the canvas
    left: int
    right: int


class FighterPainter:
    def __init__(
        self, backend: GenerationBackend, spec: CharacterSpec, seed: int,
        run: Callable[[BackendRequest], Rgba], physique: Physique,
    ) -> None:
        self.physique = physique
        self.backend = backend
        self.spec = spec
        self.seed = seed
        self.run = run
        self.materials = character_materials(spec)
        if physique.creature:
            self.materials["skin"] = physique.hide
            self.materials.pop("gloves", None)
        elif "gloves" not in self.materials:
            self.materials["wraps"] = "#dee8f0"
        self._idle: Drawing | None = None
        self._heads: list[Image.Image] = []
        self.reference: Image.Image | None = None

    def _joints(self, pose: str) -> dict[str, Vec]:
        return joints_of(self.spec, pose, self.physique.name)

    def cells(self, poses: list[str], start: int) -> tuple[list[Cell], int]:
        x, out = float(start), []
        flowing = self.spec.appearance.hair in ("ponytail", "long")
        pad = 75 * max(1.0, self.spec.body.bulk) + (25 if flowing else 0)  # flesh and hair
        for pose in poses:
            joints = self._joints(pose)
            low = min(float(v[0]) for v in joints.values()) * BODY - pad
            high = max(float(v[0]) for v in joints.values()) * BODY + pad + 5
            spare = max(0.0, (330 - high + low) / 2)
            low, high = low - spare, high + spare
            out.append(Cell(pose, round(x - low), round(x), round(x + high - low)))
            x += high - low
        return out, math.ceil(x / 64) * 64

    def _sheet(self, poses: list[str], start: int) -> tuple[Rgba, list[Cell]]:
        cells, width = self.cells(poses, start)
        canvas = Image.new("RGB", (width, HEIGHT), self._backdrop())
        bones = Image.new("RGB", canvas.size)
        look = self.spec.appearance
        for cell in cells:
            joints, floor = self._joints(cell.pose), (float(cell.ground), float(FLOOR))
            draw_mannequin(canvas, joints, floor, BODY, self.materials, look.outfit, look.hair,
                           self.spec.body.bulk, self.spec.body.head, self.physique.belly,
                           look.beard, self.physique.neck)
            PoseConditioner({k: (floor[0] + v[0] * BODY, floor[1] - v[1] * BODY)
                             for k, v in joints.items()}).draw_filled(bones)
        mask = None
        self._heads, self._empty = [], np.zeros((HEIGHT, width), bool)
        if self.reference is not None:
            canvas.paste(self.reference, (0, 0))
            floor = (float(STAND), float(FLOOR))
            PoseConditioner({k: (floor[0] + v[0] * BODY, floor[1] - v[1] * BODY)
                             for k, v in self._joints("idle").items()}).draw_filled(bones)
            area = np.zeros((HEIGHT, width), dtype=bool)
            area[:, REFERENCE:] = True
            for cell in cells:
                if cell.pose in LEGS_ONLY:
                    self._keep_body(canvas, area, cell)
                elif cell.pose not in TURNED:
                    self._keep_head(canvas, area, cell)
            mask = MaskConditioner.from_mask(area, width, HEIGHT)
        assert self.backend.pose_controlnet
        hard = min((HARD[p] for p in poses if p in HARD), default=0.0)
        if hard and not self.physique.creature:  # slimmer legs are easier to read
            hard = max(hard, 0.77)
        made = self.run(BackendRequest(
            prompt=tags(self.spec, poses, self.physique),
            negative_prompt=", ".join(filter(None, [self.physique.avoid, AVOID])),
            width=width, height=HEIGHT,
            seed=self.seed, steps=self.backend.default_steps, strength=hard or 0.87,
            init_image=canvas, mask=mask, controlnets=[ControlNetConditioner(
                self.backend.pose_controlnet, bones, 1.0 if hard else 0.8)]))
        made = made.copy()  # the model repaints a little of what it should keep
        made[self._empty, :3] = np.median(made[4:12, REFERENCE:, :3].reshape(-1, 3), 0)
        whole = Image.fromarray(made)
        for head in self._heads:
            whole.alpha_composite(head)
        return np.asarray(whole), cells

    def _backdrop(self) -> tuple[int, ...]:
        """The grey of the reference, so that the model does not blend two of them."""
        if self.reference is None:
            return BACKDROP
        edge = np.asarray(self.reference)[: HEIGHT // 2, :8].reshape(-1, 3)
        return tuple(int(v) for v in np.median(edge, 0))

    def _keep_body(self, canvas: Image.Image, area: np.ndarray, cell: Cell) -> None:
        """Copy the reference from the waist up, moved with the hips, and protect it."""
        assert self.reference
        here, there = (self._joints(p)["hip_r"] for p in (cell.pose, "idle"))
        dx = round(cell.ground - STAND + float(here[0] - there[0]) * BODY)
        dy = round(float(there[1] - here[1]) * BODY)
        waist = round(FLOOR - float(there[1] + 0.06) * BODY)  # just above the belt
        left, right = max(cell.left, dx), min(cell.right, dx + REFERENCE)
        canvas.paste(self.reference.crop((left - dx, 0, right - dx, waist)), (left, dy))
        area[: waist + dy, cell.left: cell.right] = False

    def _keep_head(self, canvas: Image.Image, area: np.ndarray, cell: Cell) -> None:
        """Copy the head of the reference, turned as the pose asks, and protect most of it."""
        assert self.reference
        if self._idle is None:
            self._idle = Drawing(cut_out(np.asarray(self.reference)), (float(STAND), float(FLOOR)),
                                 BODY, self._joints("idle"))
            self._idle.limbs = trace_parts(self._idle, self.physique)
        joints, ground = self._joints(cell.pose), (float(cell.ground), float(FLOOR))
        head = turned_head(self._idle, self.physique, joints, ground, BODY, canvas.size)
        arms, body = covered(joints, ground, BODY, canvas.size, self.physique)
        head[arms, 3] = 0
        solid = Image.fromarray((head[..., 3] > 200).astype(np.uint8) * 255)
        around = np.asarray(solid.filter(ImageFilter.MaxFilter(17))) > 0
        inside = np.asarray(solid.filter(ImageFilter.MinFilter(5))) > 0
        x, y = ground[0] + joints["nose"][0] * BODY, ground[1] - joints["nose"][1] * BODY
        rows, cols = np.ogrid[: canvas.height, : canvas.width]
        around |= np.hypot(cols - x, rows - y) < 0.2 * BODY  # no room for a second face
        area[inside | (around & ~body)] = False
        old = np.asarray(canvas).copy()  # the plain head of the mannequin goes away
        old[around & ~body] = self._backdrop()
        canvas.paste(Image.fromarray(old))
        canvas.paste(Image.fromarray(head[..., :3]), (0, 0), Image.fromarray(head[..., 3]))
        self._heads.append(Image.fromarray(head))
        self._empty[inside | (around & ~body)] = True
        self._empty[head[..., 3] > 0] = False

    def paint(self, step: Step) -> dict[str, Drawing]:
        """Every key pose, cut out. The first sheet decides how the fighter looks."""
        step(0.02, "Desenhando a referência")
        first, _ = self._sheet(["idle", "idle", "idle"], 0)
        cells, _ = self.cells(["idle"], 0)
        middle = cells[0].right + cells[0].ground
        image = Image.new("RGB", (REFERENCE, HEIGHT), tuple(int(v) for v in first[4, 4, :3]))
        image.paste(Image.fromarray(first[..., :3]).crop(
            (middle - STAND, 0, middle - STAND + REFERENCE, HEIGHT)), (0, 0))
        self.reference = image
        out = {"idle": Drawing(cut_out(np.asarray(image)), (float(STAND), float(FLOOR)), BODY,
                               self._joints("idle"))}
        for i, poses in enumerate(SHEETS):
            step(0.06 + 0.8 * i / len(SHEETS), f"Desenhando os golpes: folha {i + 1} de {len(SHEETS)}")
            sheet, cells = self._sheet(poses, REFERENCE)
            for cell in cells:
                cut = cut_out(sheet[:, cell.left: cell.right, :3])
                made = Drawing(
                    cut, (float(cell.ground - cell.left), float(FLOOR)), BODY,
                    self._joints(cell.pose))
                made = made if cell.pose in LEGS_ONLY else snapped(made, self.physique)
                made = without_scraps(made, self.physique)
                out[cell.pose] = even_tones(made, out["idle"], self.physique, cell.pose in TURNED)
        return out


def without_scraps(drawing: Drawing, physique: Physique) -> Drawing:
    """Erase the grey and black scraps of the mannequin that a model may leave around a thin arm."""
    if physique.creature:  # fur can be grey
        return drawing
    rgb = drawing.image[..., :3].astype(np.float32) / 255
    top, low = rgb.max(-1), rgb.min(-1)
    dull = (((top - low) / np.maximum(top, 1e-3) < 0.38) & (top < 0.5)) | (top < 0.2)
    h, w = dull.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)

    def near(joints: list[str], reach: float) -> np.ndarray:
        at = [np.array([drawing.ground[0] + drawing.joints[j][0] * drawing.scale,
                        drawing.ground[1] - drawing.joints[j][1] * drawing.scale]) for j in joints]
        out = np.zeros(dull.shape, bool)
        for a, b in pairwise(at):
            line = b - a
            t = np.clip(((x - a[0]) * line[0] + (y - a[1]) * line[1]) / max(1.0, line @ line), 0, 1)
            out |= np.hypot(x - a[0] - t * line[0], y - a[1] - t * line[1]) < reach * drawing.scale
        return out

    arms = [[f"{j}_{s}" for j in ("shoulder", "elbow", "wrist")] for s in "rl"]
    zone = np.any([near(arm, 0.1) for arm in arms], 0) & ~np.any([near(arm, 0.026) for arm in arms], 0)
    hip = drawing.ground[1] - drawing.joints["hip_r"][1] * drawing.scale
    zone &= y < hip - 0.1 * drawing.scale
    outside = drawing.image[..., 3] < 40
    grey = zone & dull & ~outside
    peeled = outside
    for _ in range(60):
        grown = _grow(peeled, 1) & (grey | outside)
        if (grown == peeled).all():
            break
        peeled = grown
    stays = ~outside & ~peeled
    solid = _grow(~_grow(~stays, 2), 2)  # what is thinner than a finger is a scrap too
    keep = _grow(solid, 3) | (stays & (top > 0.55))  # with the ink around it
    image = drawing.image.copy()
    image[zone & ~outside & ~keep] = 0
    return replace(drawing, image=image)


def _grow(mask: np.ndarray, by: int) -> np.ndarray:
    grown = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * by + 1))
    return np.asarray(grown) > 0


def even_tones(drawing: Drawing, reference: Drawing, physique: Physique, turned: bool) -> Drawing:
    """Give a pose the light, contrast and colour strength of the reference, so clips do not flicker.

    Skin, hair, cloth and fur are matched one by one, because a pose may show more of one of them.
    """
    def groups(d: Drawing) -> np.ndarray:
        limbs = trace_parts(d, physique)
        parts = find_clothes(d, limbs, physique) if physique.creature else find_parts(d)
        head = limbs == PARTS.index("head") + 1
        return parts if turned else np.where(head, 99, parts)  # a copied head is right already

    raw = drawing.image
    if physique.creature:  # fur and trousers can be close in colour, so start with a fair light
        fair = _match(raw, reference.image, raw[..., 3] > 0, reference.image[..., 3] > 200, limit=25)
        drawing = replace(drawing, image=fair)
    ours, model = groups(drawing), groups(reference)
    image = np.where((ours == 99)[..., None], raw, drawing.image)
    for part in set(np.unique(model)) - {99}:
        image = _match(image, reference.image, (ours == part) & (drawing.image[..., 3] > 0),
                       (model == part) & (reference.image[..., 3] > 200), limit=80)
    return replace(drawing, image=image)


def _match(image: Rgba, reference: Rgba, here: np.ndarray, there: np.ndarray, limit: float) -> Rgba:
    body = image[here & (image[..., 3] > 200)][:, :3].astype(np.float32)
    model = reference[there][:, :3].astype(np.float32)
    if len(body) < 100 or len(model) < 100:
        return image
    out = image[..., :3].astype(np.float32)
    ours, right = (np.percentile(v, (20, 50, 80), axis=0) for v in (body, model))
    spread = (right[2] - right[0]).mean() / max(1.0, float((ours[2] - ours[0]).mean()))
    middle = ours.mean(0)
    out = (out - middle) * np.clip(spread, 0.85, 1.25) + middle
    out += np.clip(right.mean(0) - middle, -limit, limit)
    free = ((image[..., :3].max(-1, keepdims=True) - 25.0) / 45).clip(0, 1)  # the ink stays dark
    out = np.minimum(out, image[..., :3]) * (1 - free) + out * free
    done = image.copy()
    done[here, :3] = out.clip(0, 255).round().astype(np.uint8)[here]
    return done
