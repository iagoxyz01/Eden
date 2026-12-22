"""Stable Diffusion XL, and SD 1.5 for small GPUs."""

from __future__ import annotations

from typing import Any, ClassVar

from PIL import Image

from spriteforge.backends.base import BackendRequest, BackendUnavailable
from spriteforge.backends.diffusers_common import DiffusersBackend, is_cached


class SDXLBackend(DiffusersBackend):
    name: ClassVar[str] = "sdxl"
    default_model: ClassVar[str] = "stabilityai/stable-diffusion-xl-base-1.0"
    capabilities: ClassVar[frozenset[str]] = frozenset(
        {"text2img", "img2img", "inpaint", "reference", "pose", "lora"})
    min_vram_gb: ClassVar[float] = 7
    pose_controlnet: ClassVar[str | None] = "xinsir/controlnet-openpose-sdxl-1.0"
    ip_adapter_weights: ClassVar[tuple[str, str, str] | None] = (
        "h94/IP-Adapter", "sdxl_models", "ip-adapter-plus_sdxl_vit-h.safetensors")
    pipelines: ClassVar[dict[str, str]] = {
        "text2img": "StableDiffusionXLPipeline",
        "text2img_control": "StableDiffusionXLControlNetPipeline",
        "img2img": "StableDiffusionXLImg2ImgPipeline",
        "img2img_control": "StableDiffusionXLControlNetImg2ImgPipeline",
        "inpaint": "StableDiffusionXLInpaintPipeline",
        "inpaint_control": "StableDiffusionXLControlNetInpaintPipeline",
    }


class SD15Backend(DiffusersBackend):
    name: ClassVar[str] = "sd15"
    default_model: ClassVar[str] = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    motion_model: ClassVar[str] = "guoyww/animatediff-motion-adapter-v1-5-2"
    capabilities: ClassVar[frozenset[str]] = frozenset(
        {"text2img", "img2img", "inpaint", "reference", "pose", "lora", "motion"})
    canvas: ClassVar[int] = 768
    min_vram_gb: ClassVar[float] = 3.5
    pose_controlnet: ClassVar[str | None] = "lllyasviel/control_v11p_sd15_openpose"
    ip_adapter_weights: ClassVar[tuple[str, str, str] | None] = (
        "h94/IP-Adapter", "models", "ip-adapter-plus_sd15.safetensors")
    pipelines: ClassVar[dict[str, str]] = {
        "text2img": "StableDiffusionPipeline",
        "text2img_control": "StableDiffusionControlNetPipeline",
        "img2img": "StableDiffusionImg2ImgPipeline",
        "img2img_control": "StableDiffusionControlNetImg2ImgPipeline",
        "inpaint": "StableDiffusionInpaintPipeline",
        "inpaint_control": "StableDiffusionControlNetInpaintPipeline",
    }

    def generate_clip(self, request: BackendRequest, frames: list[Image.Image]) -> list[Image.Image]:
        """Experimental: refine all frames together with AnimateDiff's temporal attention."""
        import torch
        from diffusers import AnimateDiffVideoToVideoPipeline, DDIMScheduler, MotionAdapter

        if not self.allow_downloads and not is_cached(self.motion_model):
            raise BackendUnavailable(f"weights not downloaded: {self.motion_model}")
        base = self._load_base()
        adapter = MotionAdapter.from_pretrained(self.motion_model, **self._load_kwargs())
        pipe: Any = AnimateDiffVideoToVideoPipeline(
            vae=base.vae, text_encoder=base.text_encoder, tokenizer=base.tokenizer, unet=base.unet,
            motion_adapter=adapter.to(self.device()),
            scheduler=DDIMScheduler.from_config(
                base.scheduler.config, clip_sample=False, timestep_spacing="linspace",
                beta_schedule="linear", steps_offset=1))
        pipe.to(self.device())
        size = (request.width, request.height)
        steps = max(request.steps or self.default_steps, int(1 / request.strength) + 1)
        result = pipe(
            video=[f.convert("RGB").resize(size) for f in frames], prompt=request.prompt,
            negative_prompt=request.negative_prompt, strength=request.strength, width=size[0],
            height=size[1], num_inference_steps=steps, guidance_scale=self.default_guidance,
            generator=torch.Generator("cpu").manual_seed(request.seed))
        return list(result.frames[0])
