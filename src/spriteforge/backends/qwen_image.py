"""Qwen-Image (20B). Optional and heavy. Version 2.1 is refused in strict licence mode."""

from __future__ import annotations

from typing import Any, ClassVar

from spriteforge.backends.base import BackendRequest
from spriteforge.backends.diffusers_common import DiffusersBackend


class QwenImageBackend(DiffusersBackend):
    name: ClassVar[str] = "qwen"
    default_model: ClassVar[str] = "Qwen/Qwen-Image"
    capabilities: ClassVar[frozenset[str]] = frozenset({"text2img", "img2img", "inpaint", "lora"})
    min_vram_gb: ClassVar[float] = 40
    dtype_name: ClassVar[str] = "bfloat16"
    default_steps: ClassVar[int] = 40
    default_guidance: ClassVar[float] = 4.0
    pipelines: ClassVar[dict[str, str]] = {
        "text2img": "QwenImagePipeline", "img2img": "QwenImageImg2ImgPipeline",
        "inpaint": "QwenImageInpaintPipeline",
    }

    def _model_kwargs(self, request: BackendRequest) -> dict[str, Any]:
        guidance = self.default_guidance if request.guidance is None else request.guidance
        return {"negative_prompt": request.negative_prompt or " ", "true_cfg_scale": guidance}
