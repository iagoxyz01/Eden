"""Paint pose sheets of fighter bodies with Animagine XL, on one GPU or on the processor.

The model, the steps and the seeds are those of the bodies already in ``data/fighter_kit``. The
noise is always drawn on the processor in bfloat16, so a seed gives the same drawing on any machine,
apart from rounding.

    python scripts/paint_sheets.py QUEUE REFS OUT [--device cuda:0] [--part 0/2]

QUEUE has one job per line: ``body pose+pose+pose seed``. REFS holds ``body_ref.png``.
"""

from __future__ import annotations

import argparse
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
from PIL import Image

from spriteforge.config import Settings
from spriteforge.engine import SpriteForge
from spriteforge.fighter import painter as P
from spriteforge.fighter.physique import PHYSIQUES, Physique

MODEL, VAE = "cagliostrolab/animagine-xl-4.0", "madebyollin/sdxl-vae-fp16-fix"
POSE, FAST = "xinsir/controlnet-openpose-sdxl-1.0", "ByteDance/SDXL-Lightning"
COLOURS = {"skin": "#eebe96", "hair": "#e4eaf4", "cloth": "#26325c", "pants": "#2a3662",
           "cape": "#f08c28"}
STEPS, GUIDANCE, FULL_GUIDANCE_STEPS = 8, 3.0, 4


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


def character(physique: Physique) -> Any:
    home = Settings(home=Path(tempfile.mkdtemp()))
    spec = SpriteForge(home).create_character("lutador de karate", character_id="k", width=128,
                                              height=128, view="side")[0]
    look = spec.appearance.model_copy(update={
        "hair": physique.hair, "beard": physique.beard,
        "outfit": "bare" if physique.creature else "gi",
        "materials": {**spec.appearance.materials, **COLOURS}})
    look.materials.pop("gloves", None)
    return spec.model_copy(update={"body": physique.body, "appearance": look})


def jobs(queue: Path, refs: Path) -> list[tuple[str, list[str], int]]:
    out = []
    for line in queue.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        body, poses, seed = line.split()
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
    todo = jobs(args.queue, args.refs)[part::parts]
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    run = runner(load(args.device))
    print(f"ready in {time.time() - start:.0f} s on {args.device}", flush=True)
    failed = 0
    for body, poses, seed in todo:
        name = f"{body}_{'-'.join(poses)}@{seed}"
        if (args.out / f"{name}.png").exists():
            continue
        start, physique = time.time(), PHYSIQUES[body]
        try:
            backend: Any = SimpleNamespace(pose_controlnet="pose", default_steps=STEPS)
            painter = P.FighterPainter(backend, character(physique), seed, run, physique)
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
