"""FLUX.1 Schnell. FLUX.1 Dev is non-commercial, so strict licence mode refuses it."""

from __future__ import annotations

from typing import Any, ClassVar

from spriteforge.backends.base import BackendRequest
from spriteforge.backends.diffusers_common import DiffusersBackend


class FluxBackend(DiffusersBackend):
    name: ClassVar[str] = "flux"
    default_model: ClassVar[str] = "black-forest-labs/FLUX.1-schnell"
    capabilities: ClassVar[frozenset[str]] = frozenset({"text2img", "img2img", "inpaint", "lora"})
    min_vram_gb: ClassVar[float] = 24
    dtype_name: ClassVar[str] = "bfloat16"
    default_steps: ClassVar[int] = 4
    default_guidance: ClassVar[float] = 0.0
    pipelines: ClassVar[dict[str, str]] = {
        "text2img": "FluxPipeline", "img2img": "FluxImg2ImgPipeline",
        "inpaint": "FluxInpaintPipeline",
    }

    def _model_kwargs(self, request: BackendRequest) -> dict[str, Any]:
        # Schnell is distilled: no guidance, no negative prompt, at most 256 text tokens.
        return {"guidance_scale": 0.0, "max_sequence_length": 256}
