"""Shared Diffusers integration. Heavy imports happen only when a model is loaded."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image

from spriteforge.backends.base import BackendRequest, BackendUnavailable, GenerationBackend

INSTALL_HINT = 'install the neural extras: pip install -e ".[ml]"'


def ml_installed() -> bool:
    return all(importlib.util.find_spec(m) for m in ("torch", "diffusers", "transformers"))


def is_cached(model_id: str) -> bool:
    """True for a local folder or a model that is already in the Hugging Face cache."""
    if Path(model_id).is_dir():
        return True
    if not importlib.util.find_spec("huggingface_hub"):
        return False
    from huggingface_hub import try_to_load_from_cache

    return any(
        isinstance(try_to_load_from_cache(model_id, name), str)
        for name in ("model_index.json", "config.json", "README.md"))


class DiffusersBackend(GenerationBackend):
    """Loads one set of weights and reuses it for text2img, img2img and inpainting."""

    pipelines: ClassVar[dict[str, str]] = {}
    min_vram_gb: ClassVar[float] = 8
    dtype_name: ClassVar[str] = "float16"
    default_guidance: ClassVar[float] = 6.0

    def __init__(
        self, model_id: str | None = None, revision: str | None = None, *,
        allow_downloads: bool = False, pose_controlnet: str | None = None, device: str | None = None,
    ) -> None:
        super().__init__(model_id, revision)
        self.allow_downloads = allow_downloads
        self.pose_override = pose_controlnet
        self.device_override = device
        self._base: Any = None
        self._controlnets: dict[str, Any] = {}
        self._adapter: tuple[str, str] | None = None
        self._loras: list[str] = []

    # --- environment ------------------------------------------------------------------
    def availability(self) -> tuple[bool, str]:
        if not ml_installed():
            return False, INSTALL_HINT
        if not self.allow_downloads and not is_cached(self.model_id):
            return False, f"weights not downloaded: spriteforge models download {self.name}"
        return True, "ready"

    def device(self) -> str:
        import torch

        if self.device_override:
            return self.device_override
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"

    def dtype(self) -> Any:
        import torch

        return torch.float32 if self.device() == "cpu" else getattr(torch, self.dtype_name)

    def _load_kwargs(self) -> dict[str, Any]:
        # use_safetensors refuses pickle checkpoints.
        return {"torch_dtype": self.dtype(), "local_files_only": not self.allow_downloads,
                "use_safetensors": True}

    # --- loading ----------------------------------------------------------------------
    def _load_base(self) -> Any:
        if self._base is None:
            ok, reason = self.availability()
            if not ok:
                raise BackendUnavailable(reason)
            import diffusers

            cls = getattr(diffusers, self.pipelines["text2img"])
            self._base = cls.from_pretrained(
                self.model_id, revision=self.revision, **self._load_kwargs())
            self.revision = getattr(self._base.config, "_commit_hash", None) or self.revision
            self._place(self._base)
        return self._base

    def _place(self, pipe: Any) -> None:
        import torch

        device = self.device()
        tight = False
        if device == "cuda":
            total = torch.cuda.mem_get_info()[1] / 2**30
            tight = total < self.min_vram_gb * 2
            if total < self.min_vram_gb:
                pipe.enable_sequential_cpu_offload()
            elif tight:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(device)
        else:
            pipe.to(device)
        # Tiles can leave faint seams, so they are used only when memory is short.
        if tight and hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    def _load_controlnet(self, model_id: str) -> Any:
        if model_id not in self._controlnets:
            from diffusers import ControlNetModel

            net = ControlNetModel.from_pretrained(model_id, **self._load_kwargs())
            self._controlnets[model_id] = net.to(self.device())
        return self._controlnets[model_id]

    def _pipeline(self, mode: str, controlnets: list[Any]) -> Any:
        import diffusers

        base = self._load_base()
        key = mode + ("_control" if controlnets else "")
        cls = getattr(diffusers, self.pipelines[key])
        if type(base) is cls:
            return base
        extra: dict[str, Any] = {}
        if controlnets:
            extra["controlnet"] = controlnets if len(controlnets) > 1 else controlnets[0]
        # from_pipe would cast to float32 by default, and it does not carry offload hooks over.
        pipe = cls.from_pipe(base, torch_dtype=self.dtype(), **extra)
        self._place(pipe)
        return pipe

    def _apply_adapters(self, request: BackendRequest) -> dict[str, Any]:
        base = self._load_base()
        if request.lora_paths != self._loras:
            if self._loras:
                base.unload_lora_weights()
            for i, path in enumerate(request.lora_paths):
                base.load_lora_weights(path, adapter_name=f"lora{i}")
            self._loras = list(request.lora_paths)
        adapter = request.ip_adapter
        wanted = (adapter.model_id, adapter.weight_name) if adapter else None
        if wanted != self._adapter:
            if self._adapter:
                base.unload_ip_adapter()
            if adapter:
                base.load_ip_adapter(
                    adapter.model_id, subfolder=adapter.subfolder, weight_name=adapter.weight_name,
                    image_encoder_folder=adapter.image_encoder_folder,
                    local_files_only=not self.allow_downloads)
            self._adapter = wanted
        if not adapter:
            return {}
        base.set_ip_adapter_scale(adapter.reference.scale)
        # One adapter accepts several reference images as a nested list.
        return {"ip_adapter_image": [adapter.reference.images]}

    # --- generation -------------------------------------------------------------------
    def _model_kwargs(self, request: BackendRequest) -> dict[str, Any]:
        guidance = self.default_guidance if request.guidance is None else request.guidance
        return {"negative_prompt": request.negative_prompt, "guidance_scale": guidance}

    def generate(self, request: BackendRequest) -> Image.Image:
        import torch

        mode = "text2img"
        if request.init_image is not None:
            mode = "inpaint" if request.mask is not None else "img2img"
        nets = [c for c in request.controlnets if mode + "_control" in self.pipelines]
        adapters = self._apply_adapters(request)
        pipe = self._pipeline(mode, [self._load_controlnet(c.model_id) for c in nets])
        steps = request.steps or self.default_steps
        kwargs: dict[str, Any] = {
            "prompt": request.prompt, "num_inference_steps": steps, "width": request.width,
            "height": request.height, **self._model_kwargs(request), **adapters,
            "generator": torch.Generator("cpu").manual_seed(request.seed),
        }
        if request.init_image is not None:
            size = (request.width, request.height)
            kwargs["image"] = request.init_image.convert("RGB").resize(size)
            kwargs["strength"] = request.strength
            # Diffusers runs int(steps * strength) steps, so tiny settings could run none.
            kwargs["num_inference_steps"] = max(steps, int(1 / request.strength) + 1)
            if request.mask is not None:
                kwargs["mask_image"] = request.mask.image.convert("L").resize(size)
        if nets:
            images = [c.image.convert("RGB").resize((request.width, request.height)) for c in nets]
            scales = [c.scale for c in nets]
            key = "image" if mode == "text2img" else "control_image"
            kwargs[key] = images if len(nets) > 1 else images[0]
            kwargs["controlnet_conditioning_scale"] = scales if len(nets) > 1 else scales[0]
        self._accepts(pipe, kwargs)
        image = pipe(**kwargs).images[0]
        return image if isinstance(image, Image.Image) else Image.fromarray(image)

    @staticmethod
    def _accepts(pipe: Any, kwargs: dict[str, Any]) -> None:
        """Drop width/height for the pipelines that take the size from the image."""
        import inspect

        known = inspect.signature(pipe.__call__).parameters
        for name in ("width", "height"):
            if name not in known:
                kwargs.pop(name, None)

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        if ml_installed():
            info["dtype"] = str(self.dtype())
            info["device"] = self.device()
        if self._base is not None:
            info["scheduler"] = type(self._base.scheduler).__name__
        return info
