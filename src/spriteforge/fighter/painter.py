"""Draw the key poses of a fighter with a neural model, always next to the same reference."""

from __future__ import annotations

import colorsys
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from spriteforge.backends.base import BackendRequest, GenerationBackend
from spriteforge.conditioning.controlnet import ControlNetConditioner
from spriteforge.conditioning.masks import MaskConditioner
from spriteforge.conditioning.pose import PoseConditioner
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.fighter.assemble import Drawing
from spriteforge.fighter.keyposes import SHEETS, WORDS, joints_of
from spriteforge.fighter.mannequin import BACKDROP, draw_mannequin
from spriteforge.fighter.matte import cut_out
from spriteforge.pixel.color import parse_hex
from spriteforge.render.character import character_materials
from spriteforge.storage.images import Rgba

BODY, FLOOR, HEIGHT, REFERENCE = 512, 664, 704, 400  # pixels on the canvas
STYLE = ("multiple views, full body, from side, anime coloring, cel shading, bold outlines, "
         "vivid colors, simple grey background, masterpiece")
AVOID = ("multicolored clothes, two-tone, torn clothes, lowres, bad anatomy, bad hands, text, error, "
         "missing finger, extra digits, fewer digits, cropped, worst quality, low quality, signature, "
         "watermark, blurry, sketch, painterly, extra arms, extra legs, monochrome, drop shadow, "
         "cast shadow, floor, emblem, logo, print")
OUTFITS = {
    "gi": "solid {cloth} sleeveless kimono, {cloth} shirt, {pants} pants, thin {cape} sash belt, "
          "barefoot",
    "bare": "topless, bare chest, {pants} pants, barefoot",
    "shirt": "{cloth} sleeveless shirt, {pants} pants, {boots} boots",
    "tunic": "{cloth} sleeveless tunic, {pants} pants, {boots} boots",
    "armor": "{armor} armor, {pants} pants, {boots} boots",
    "robe": "{cloth} robe, {pants} pants",
}
HAIRS = {"spiky": "spiky {hair} hair", "short": "short {hair} hair", "long": "long {hair} hair",
         "ponytail": "{hair} hair, ponytail", "none": "bald"}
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


def tags(spec: CharacterSpec, poses: list[str]) -> str:
    """The prompt in the tag style that anime models were trained on."""
    look = spec.appearance
    colour = {k: colour_name(v) for k, v in look.materials.items()}
    parts = ["1girl, young woman" if _is_woman(spec.prompt) else "1boy, young man, muscular",
             "fighter, martial artist", HAIRS[look.hair].format(**colour), "sharp eyes"]
    parts += ["dark skin"] if sum(parse_hex(look.materials["skin"])) < 360 else []
    parts += ["beard"] if look.beard else []
    parts += [f"{colour['cape']} headband"] if spec.equipment.headgear == "headband" else []
    parts += [OUTFITS[look.outfit].format(**colour)]
    parts += [f"{colour['gloves']} boxing gloves"] if "gloves" in colour else ["bandaged forearms"]
    parts += list(dict.fromkeys(WORDS[p] for p in poses if p in WORDS))
    return ", ".join([*parts, STYLE])


def _is_woman(prompt: str) -> bool:
    words = prompt.lower().split()
    return any(w.startswith(("lutadora", "guerreira", "mulher", "menina", "garota", "girl", "woman",
                             "female", "ninja feminina")) for w in words)


@dataclass
class Cell:
    pose: str
    ground: int  # x of the ground point on the canvas
    left: int
    right: int


class FighterPainter:
    def __init__(
        self, backend: GenerationBackend, spec: CharacterSpec, seed: int,
        run: Callable[[BackendRequest], Rgba],
    ) -> None:
        self.backend = backend
        self.spec = spec
        self.seed = seed
        self.run = run
        self.materials = character_materials(spec)
        if "gloves" not in self.materials:
            self.materials["wraps"] = "#dee8f0"
        self.reference: Image.Image | None = None

    def cells(self, poses: list[str], start: int) -> tuple[list[Cell], int]:
        x, out = float(start), []
        for pose in poses:
            joints = joints_of(self.spec, pose)
            low = min(float(v[0]) for v in joints.values()) * BODY - 75
            high = max(float(v[0]) for v in joints.values()) * BODY + 80
            spare = max(0.0, (330 - high + low) / 2)
            low, high = low - spare, high + spare
            out.append(Cell(pose, round(x - low), round(x), round(x + high - low)))
            x += high - low
        return out, math.ceil(x / 64) * 64

    def _sheet(self, poses: list[str], start: int) -> tuple[Rgba, list[Cell]]:
        cells, width = self.cells(poses, start)
        canvas = Image.new("RGB", (width, HEIGHT), BACKDROP)
        bones = Image.new("RGB", canvas.size)
        look = self.spec.appearance
        for cell in cells:
            joints, floor = joints_of(self.spec, cell.pose), (float(cell.ground), float(FLOOR))
            draw_mannequin(canvas, joints, floor, BODY, self.materials, look.outfit, look.hair,
                           self.spec.body.bulk)
            PoseConditioner({k: (floor[0] + v[0] * BODY, floor[1] - v[1] * BODY)
                             for k, v in joints.items()}).draw_filled(bones)
        mask = None
        if self.reference is not None:
            canvas.paste(self.reference, (0, 0))
            floor = (200.0, float(FLOOR))
            PoseConditioner({k: (floor[0] + v[0] * BODY, floor[1] - v[1] * BODY)
                             for k, v in joints_of(self.spec, "idle").items()}).draw_filled(bones)
            area = np.zeros((HEIGHT, width), dtype=bool)
            area[:, REFERENCE:] = True
            mask = MaskConditioner.from_mask(area, width, HEIGHT)
        assert self.backend.pose_controlnet
        made = self.run(BackendRequest(
            prompt=tags(self.spec, poses), negative_prompt=AVOID, width=width, height=HEIGHT,
            seed=self.seed, steps=self.backend.default_steps, strength=0.87, init_image=canvas,
            mask=mask, controlnets=[ControlNetConditioner(self.backend.pose_controlnet, bones, 0.8)]))
        return made, cells

    def paint(self, step: Step) -> dict[str, Drawing]:
        """Every key pose, cut out. The first sheet decides how the fighter looks."""
        step(0.02, "Desenhando a referência")
        first, _ = self._sheet(["idle", "idle", "idle"], 0)
        cells, _ = self.cells(["idle"], 0)
        middle = cells[0].right + cells[0].ground
        image = Image.new("RGB", (REFERENCE, HEIGHT), tuple(int(v) for v in first[4, 4, :3]))
        image.paste(Image.fromarray(first[..., :3]).crop(
            (middle - 200, 0, middle + 200, HEIGHT)), (0, 0))
        self.reference = image
        out: dict[str, Drawing] = {}
        for i, poses in enumerate(SHEETS):
            step(0.06 + 0.8 * i / len(SHEETS), f"Desenhando os golpes: folha {i + 1} de {len(SHEETS)}")
            sheet, cells = self._sheet(poses, REFERENCE)
            for cell in cells:
                cut = cut_out(sheet[:, cell.left: cell.right, :3])
                out[cell.pose] = Drawing(cut, (float(cell.ground - cell.left), float(FLOOR)), BODY,
                                         joints_of(self.spec, cell.pose))
        return out
