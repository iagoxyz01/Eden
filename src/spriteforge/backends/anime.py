"""Animagine XL 4.0: an SDXL model for anime drawings, sped up with the SDXL-Lightning LoRA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from spriteforge.backends.diffusers_common import is_cached
from spriteforge.backends.sdxl import SDXLBackend

CHECKPOINT = "animagine-xl-4.0-opt.safetensors"
FAST_LORA = ("ByteDance/SDXL-Lightning", "sdxl_lightning_8step_lora.safetensors")
VAE = "madebyollin/sdxl-vae-fp16-fix"


class AnimeBackend(SDXLBackend):
    name: ClassVar[str] = "anime"
    default_model: ClassVar[str] = "cagliostrolab/animagine-xl-4.0"
    default_steps: ClassVar[int] = 8
    default_guidance: ClassVar[float] = 3.0
    capabilities: ClassVar[frozenset[str]] = frozenset(
        {"text2img", "img2img", "inpaint", "pose", "lora", "fighter"})
    ip_adapter_weights: ClassVar[tuple[str, str, str] | None] = None
    downloads: ClassVar[dict[str, list[str]]] = {
        "cagliostrolab/animagine-xl-4.0": [
            "*.json", "*.txt", "README.md", "text_encoder*/*", "vae/*", CHECKPOINT],
        FAST_LORA[0]: [FAST_LORA[1], "README.md"],
        VAE: ["config.json", "README.md", "diffusion_pytorch_model.safetensors"],
        "xinsir/controlnet-openpose-sdxl-1.0": [
            "config.json", "README.md", "diffusion_pytorch_model.safetensors"],
    }

    def auxiliary_models(self) -> list[str]:
        return [*super().auxiliary_models(), FAST_LORA[0], VAE]

    def availability(self) -> tuple[bool, str]:
        ready, reason = super().availability()
        missing = [m for m in self.auxiliary_models() if not is_cached(m)]
        if ready and missing and not self.allow_downloads:
            return False, f"weights not downloaded: spriteforge models download {self.name}"
        return ready, reason

    def dtype(self) -> Any:
        import torch

        if self.device() == "cpu" and torch.backends.cpu.get_cpu_capability().startswith("AVX512"):
            return torch.bfloat16  # half the memory; fast on processors with AMX
        return super().dtype()

    def _load_base(self) -> Any:
        if self._base is not None or Path(self.model_id).is_dir():
            return super()._load_base()
        ready, reason = self.availability()
        if not ready:
            from spriteforge.backends.base import BackendUnavailable

            raise BackendUnavailable(reason)
        from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline
        from huggingface_hub import hf_hub_download

        local = not self.allow_downloads
        options = {"torch_dtype": self.dtype(), "local_files_only": local}
        pipe: Any = StableDiffusionXLPipeline.from_single_file(
            hf_hub_download(self.model_id, CHECKPOINT, revision=self.revision, local_files_only=local),
            config=self.model_id, **options)
        pipe.vae = AutoencoderKL.from_pretrained(VAE, **options)
        pipe.load_lora_weights(hf_hub_download(*FAST_LORA, local_files_only=local))
        pipe.fuse_lora()
        pipe.unload_lora_weights()
        pipe.scheduler = EulerDiscreteScheduler.from_config(
            pipe.scheduler.config, timestep_spacing="trailing")
        if self.device() == "cpu":
            pipe.vae.enable_tiling()  # decoding a wide canvas is the peak of memory use
        self._base = pipe
        self._place(pipe)
        return pipe
