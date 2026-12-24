"""Paint pose sheets of fighter bodies with Animagine XL, on one GPU or on the processor.

The model, the steps and the seeds are those of the bodies already in ``data/fighter_kit``. The
noise is always drawn on the processor in bfloat16, so a seed gives the same drawing on any machine,
apart from rounding.

    python scripts/paint_sheets.py QUEUE REFS OUT [--device cuda:0] [--part 0/2]

QUEUE has one job per line: ``body pose+pose+pose seed``. REFS holds ``body_ref.png``.
A ``looks.json`` beside QUEUE can give a body its own words: ``who`` and ``avoid`` as in its physique,
``swap`` (prompt text to replace), ``bones`` (an open rib cage), ``colours``, and ``strength`` per hard
pose with a ``default``.
A line ``fill SET/PICTURE seed`` repaints the masked part of a finished picture instead, such as the
chest behind the arms. ``fills/SET/jobs.json`` beside QUEUE lists the pictures: ``image``, ``mask``,
``prompt`` and ``negative_prompt``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from spriteforge.config import Settings
from spriteforge.engine import SpriteForge
from spriteforge.fighter import painter as P
from spriteforge.fighter.physique import PHYSIQUES, Physique
from spriteforge.pixel.color import parse_hex

MODEL, VAE = "cagliostrolab/animagine-xl-4.0", "madebyollin/sdxl-vae-fp16-fix"
POSE, FAST = "xinsir/controlnet-openpose-sdxl-1.0", "ByteDance/SDXL-Lightning"
COLOURS = {"skin": "#eebe96", "hair": "#e4eaf4", "cloth": "#26325c", "pants": "#2a3662",
           "cape": "#f08c28"}
# Words that give a face to a body that has none.
HUMAN = {"smile", "smirk", "closed eyes", "angry", "open mouth", "shouting", "in pain", "back muscles",
         "head back"}
PLAIN_MANNEQUIN = P.draw_mannequin
PLAIN_TAGS, PLAIN_WORDS, PLAIN_HARD = P.tags, dict(P.WORDS), dict(P.HARD)
STEPS, GUIDANCE, FULL_GUIDANCE_STEPS = 8, 3.0, 4
FILL_STEPS, FILL_STRENGTH = 9, .8


def same_noise_everywhere() -> None:
    """bfloat16 and float16 read the random generator differently; always read it as bfloat16."""
    import diffusers.utils.torch_utils as utils

    original = utils.randn_tensor

    def randn(shape: Any, generator: Any = None, device: Any = None, dtype: Any = None,
              layout: Any = None) -> torch.Tensor:
        noise = original(shape, generator=generator, device=torch.device("cpu"),
                         dtype=torch.bfloat16, layout=layout)
        return noise.to(device=device, dtype=dtype)

    for module in list(sys.modules.values()):
        if getattr(module, "randn_tensor", None) is original:
            module.randn_tensor = randn  # type: ignore[attr-defined]


def load(device: str) -> Any:
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        EulerDiscreteScheduler,
        StableDiffusionXLControlNetInpaintPipeline,
        StableDiffusionXLPipeline,
    )
    from huggingface_hub import hf_hub_download

    kind = torch.float16 if device.startswith("cuda") else torch.bfloat16
    pipe = StableDiffusionXLPipeline.from_single_file(
        hf_hub_download(MODEL, "animagine-xl-4.0-opt.safetensors"), config=MODEL, torch_dtype=kind)
    pipe.vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=kind)
    pipe.load_lora_weights(hf_hub_download(FAST, "sdxl_lightning_8step_lora.safetensors"))
    pipe.fuse_lora()
    pipe.unload_lora_weights()
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config,
                                                        timestep_spacing="trailing")
    control = ControlNetModel.from_pretrained(POSE, torch_dtype=kind)
    pipe = StableDiffusionXLControlNetInpaintPipeline.from_pipe(pipe, controlnet=control,
                                                                torch_dtype=kind)
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.controlnet.to(memory_format=torch.channels_last)
    pipe.to(device)
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    same_noise_everywhere()
    return pipe


def cheap(pipe: Any, step: int, _: Any, kw: dict[str, Any]) -> dict[str, Any]:
    """Guidance decides the drawing in the first steps; the last ones only refine it."""
    if step == FULL_GUIDANCE_STEPS - 1:
        pipe._guidance_scale = 1.0
        for name in ("add_text_embeds", "add_time_ids", "mask"):
            kw[name].data = kw[name].data.chunk(2)[1]
        for name in ("prompt_embeds", "control_image"):
            kw[name] = kw[name].chunk(2)[1]
    return kw


def runner(pipe: Any) -> Any:
    texts: dict[tuple[str, str], Any] = {}

    @torch.no_grad()
    def run(request: Any) -> np.ndarray:
        key = (request.prompt, request.negative_prompt)
        if key not in texts:
            texts[key] = pipe.encode_prompt(key[0], negative_prompt=key[1])
        words, avoid, pooled, pooled_avoid = texts[key]
        control = request.controlnets[0]
        made = pipe(
            prompt_embeds=words, negative_prompt_embeds=avoid, pooled_prompt_embeds=pooled,
            negative_pooled_prompt_embeds=pooled_avoid, image=request.init_image,
            mask_image=request.mask.image, control_image=control.image, width=request.width,
            height=request.height, strength=request.strength, num_inference_steps=STEPS,
            guidance_scale=GUIDANCE, controlnet_conditioning_scale=control.scale,
            generator=torch.Generator().manual_seed(request.seed), callback_on_step_end=cheap,
            callback_on_step_end_tensor_inputs=["latents", "prompt_embeds", "control_image",
                                                "add_text_embeds", "add_time_ids", "mask"])
        return np.asarray(made.images[0].convert("RGBA"))

    return run


def draw_with_bones(canvas: Image.Image, joints: Any, floor: Any, scale: float, colours: Any,
                    *rest: Any) -> None:
    """The mannequin with an open rib cage. On a plain chest the model paints a shirt."""
    inside = joints["neck"] * .6 + joints["hip_r"] * .4  # hides the thick arms in the chest
    tucked = {k: inside if k.startswith(("shoulder", "elbow", "wrist")) else v
              for k, v in joints.items()}
    PLAIN_MANNEQUIN(canvas, tucked, floor, scale, colours, *rest)
    at = {k: np.array([floor[0] + v[0] * scale, floor[1] - v[1] * scale])
          for k, v in joints.items()}
    pen, bone, dark = ImageDraw.Draw(canvas), parse_hex(colours["skin"]), (52, 44, 48)
    neck, hip = at["neck"], (at["hip_r"] + at["hip_l"]) / 2
    along = neck - hip
    across = np.array([-along[1], along[0]]) / max(float(np.hypot(*along)), 1) * scale
    across = across if across[0] >= 0 else -across

    def spot(high: float, side: float) -> tuple[float, float]:
        x, y = hip + along * high + across * side
        return float(x), float(y)

    def arm(side: str, tone: tuple[int, int, int]) -> None:
        line = [tuple(map(float, at[f"{k}_{side}"])) for k in ("shoulder", "elbow", "wrist")]
        for width, colour in ((.05, dark), (.034, tone)):
            pen.line(line, fill=colour, width=round(width * scale), joint="curve")
        for (x, y), r in zip(line, (.024, .021, .034), strict=True):
            pen.ellipse([x - r * scale, y - r * scale, x + r * scale, y + r * scale], fill=tone,
                        outline=dark, width=4)

    near, far = sorted("rl", key=lambda s: -joints[f"elbow_{s}"][2] - joints[f"shoulder_{s}"][2])
    arm(far, (178, 172, 150))
    pen.polygon([spot(h, s) for h, s in ((.97, -.05), (.9, .07), (.6, .085), (.42, .05), (.2, .025),
                                         (.2, -.03), (.42, -.06), (.7, -.085))], fill=dark)
    pen.line([spot(h, s) for h, s in ((.98, -.02), (.7, -.045), (.4, -.03), (.18, 0))], fill=bone,
             width=round(.026 * scale))
    for i in range(6):
        high = .92 - i * .085
        reach = (.06, .075, .083, .083, .075, .06)[i]
        pen.line([spot(high, -reach), spot(high + .015, 0), spot(high - .05, reach)], fill=bone,
                 width=round(.013 * scale), joint="curve")
    arm(near, bone)


def dress(physique: Physique, look: dict[str, Any]) -> Physique:
    """Set the painter up for one body: its own words and strengths, or the plain ones."""
    P.draw_mannequin = draw_with_bones if look.get("bones") else PLAIN_MANNEQUIN
    P.WORDS.clear()
    P.HARD.clear()
    if not look:
        P.WORDS.update(PLAIN_WORDS)
        P.HARD.update(PLAIN_HARD)
        P.tags = PLAIN_TAGS
        return physique
    for pose, words in PLAIN_WORDS.items():
        P.WORDS[pose] = ", ".join(w for w in words.split(", ") if w not in HUMAN) or "standing"
    strength = look.get("strength", {})
    P.HARD.update({pose: strength.get(pose, strength.get("default", plain))
                   for pose, plain in PLAIN_HARD.items()})

    def tags(*args: Any) -> str:
        words = PLAIN_TAGS(*args)
        for old, new in look.get("swap", {}).items():
            words = words.replace(old, new)
        return words

    P.tags = tags
    return dataclasses.replace(physique, **{k: look[k] for k in ("who", "avoid") if k in look})


def find_fill(folder: Path, name: str) -> dict[str, Any]:
    home, stem = (folder / name).parent, Path(name).name
    for job in json.loads((home / "jobs.json").read_text()):
        if Path(job["image"]).stem == stem:
            return {**job, "image": home / job["image"], "mask": home / job["mask"]}
    raise SystemExit(f"No picture to fill: {name}")


@torch.no_grad()
def fill(pipe: Any, job: dict[str, Any], seed: int) -> Image.Image:
    """Repaint what the mask covers; everything else stays as it was."""
    picture, mask = Image.open(job["image"]).convert("RGB"), Image.open(job["mask"]).convert("L")
    words, avoid, pooled, pooled_avoid = pipe.encode_prompt(
        job["prompt"], negative_prompt=job["negative_prompt"])
    made = pipe(
        prompt_embeds=words, negative_prompt_embeds=avoid, pooled_prompt_embeds=pooled,
        negative_pooled_prompt_embeds=pooled_avoid, image=picture, mask_image=mask,
        control_image=Image.new("RGB", picture.size), width=picture.width, height=picture.height,
        strength=FILL_STRENGTH, num_inference_steps=FILL_STEPS, guidance_scale=GUIDANCE,
        controlnet_conditioning_scale=0.0, generator=torch.Generator().manual_seed(seed)).images[0]
    return Image.composite(made, picture, mask.filter(ImageFilter.GaussianBlur(2)))


def character(physique: Physique, colours: dict[str, str]) -> Any:
    home = Settings(home=Path(tempfile.mkdtemp()))
    spec = SpriteForge(home).create_character("lutador de karate", character_id="k", width=128,
                                              height=128, view="side")[0]
    look = spec.appearance.model_copy(update={
        "hair": physique.hair, "beard": physique.beard,
        "outfit": "bare" if physique.creature else "gi",
        "materials": {**spec.appearance.materials, **COLOURS, **colours}})
    look.materials.pop("gloves", None)
    return spec.model_copy(update={"body": physique.body, "appearance": look})


def jobs(queue: Path, refs: Path) -> list[tuple[str, list[str], int]]:
    out = []
    for line in queue.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        body, poses, seed = line.split()
        if body == "fill":
            find_fill(queue.with_name("fills"), poses)
            out.append((body, [poses], int(seed)))
            continue
        if body not in PHYSIQUES or not (refs / f"{body}_ref.png").exists():
            raise SystemExit(f"No body or reference: {line}")
        out.append((body, poses.split("+"), int(seed)))
    return out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("queue", type=Path)
    ask.add_argument("refs", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ask.add_argument("--part", default="0/1", help="share of the queue, as 0/2 and 1/2")
    args = ask.parse_args()
    part, parts = map(int, args.part.split("/"))
    extra = args.queue.with_name("looks.json")
    looks = json.loads(extra.read_text()) if extra.exists() else {}
    todo = jobs(args.queue, args.refs)[part::parts]
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    pipe = load(args.device)
    run = runner(pipe)
    print(f"ready in {time.time() - start:.0f} s on {args.device}", flush=True)
    failed = 0
    for body, poses, seed in todo:
        name = f"{body}_{'-'.join(poses)}@{seed}".replace("/", "_")
        if (args.out / f"{name}.png").exists():
            continue
        start, look = time.time(), looks.get(body, {})
        if body == "fill":
            try:
                fill(pipe, find_fill(args.queue.with_name("fills"), poses[0]), seed).save(
                    args.out / f"{name}.png")
            except Exception:
                traceback.print_exc()
                failed += 1
                continue
            print(f"ok {name} {time.time() - start:.1f} s", flush=True)
            continue
        physique = dress(PHYSIQUES[body], look)
        try:
            backend: Any = SimpleNamespace(pose_controlnet="pose", default_steps=STEPS)
            painter = P.FighterPainter(backend, character(physique, look.get("colours", {})),
                                      seed, run, physique)
            painter.reference = Image.open(args.refs / f"{body}_ref.png").convert("RGB")
            made, cells = painter._sheet(poses, P.REFERENCE)
        except Exception:
            traceback.print_exc()
            failed += 1
            continue
        (args.out / f"{name}.json").write_text(json.dumps([vars(c) for c in cells]))
        Image.fromarray(made[..., :3]).save(args.out / f"{name}.png")
        print(f"ok {name} {made.shape[1]}x{made.shape[0]} {time.time() - start:.1f} s", flush=True)
    if failed:
        raise SystemExit(f"{failed} sheets failed")


if __name__ == "__main__":
    main()
