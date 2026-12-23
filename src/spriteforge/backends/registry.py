"""Backend lookup, automatic choice and explicit weight downloads."""

from __future__ import annotations

from typing import Any

from spriteforge.backends.anime import AnimeBackend
from spriteforge.backends.base import BackendUnavailable, GenerationBackend
from spriteforge.backends.diffusers_common import (
    INSTALL_HINT,
    DiffusersBackend,
    is_cached,
    ml_installed,
)
from spriteforge.backends.flux import FluxBackend
from spriteforge.backends.kit import KitBackend
from spriteforge.backends.mock import MockBackend, ProceduralBackend
from spriteforge.backends.qwen_image import QwenImageBackend
from spriteforge.backends.sdxl import SD15Backend, SDXLBackend
from spriteforge.config import Settings
from spriteforge.licenses import check_license

BACKENDS: dict[str, type[GenerationBackend]] = {
    c.name: c for c in (
        ProceduralBackend, MockBackend, KitBackend, AnimeBackend, SDXLBackend, SD15Backend, FluxBackend,
        QwenImageBackend)
}
_LOADED: dict[tuple[str, str | None, str | None, bool], GenerationBackend] = {}


def create_backend(
    name: str, settings: Settings, model_id: str | None = None, revision: str | None = None
) -> GenerationBackend:
    """Return a backend after checking the licence of everything it would load."""
    if name == "auto":
        name = choose_backend(settings)
    if name not in BACKENDS:
        raise BackendUnavailable(f"unknown backend {name!r}; available: {', '.join(BACKENDS)}")
    cls = BACKENDS[name]
    check_license(model_id or cls.default_model, settings.strict_license_mode)
    key = (name, model_id, revision, settings.allow_downloads)
    if key not in _LOADED:
        if issubclass(cls, DiffusersBackend):
            _LOADED[key] = cls(model_id, revision, allow_downloads=settings.allow_downloads)
        else:
            _LOADED[key] = cls(model_id, revision)
    return _LOADED[key]


def choose_backend(settings: Settings) -> str:
    """Use a neural backend only with a CUDA GPU and weights the person already downloaded."""
    if ml_installed():
        import torch

        if torch.cuda.is_available():
            vram = torch.cuda.mem_get_info()[1] / 2**30
            for cls in (SDXLBackend, SD15Backend):
                if vram >= cls.min_vram_gb and is_cached(cls.default_model):
                    return cls.name
    return "procedural"


def list_backends(settings: Settings) -> list[dict[str, Any]]:
    rows = []
    for name, cls in BACKENDS.items():
        entry = check_license(cls.default_model, strict=False)
        backend = create_backend(name, settings)
        ready, reason = backend.availability()
        rows.append({
            "name": name, "model_id": cls.default_model, "neural": cls.neural, "ready": ready,
            "status": reason, "license": entry["license"],
            "license_status": entry["license_status"],
            "commercial_use": entry.get("commercial_use", False),
            "capabilities": sorted(cls.capabilities),
        })
    return rows


def download_models(name: str, settings: Settings, extras: bool = True) -> list[str]:
    """Download weights because the person asked for it by name."""
    cls = BACKENDS.get(name)
    if cls is None or not issubclass(cls, DiffusersBackend):
        raise BackendUnavailable(f"{name!r} has no weights to download")
    if not ml_installed():
        raise BackendUnavailable(INSTALL_HINT)
    from huggingface_hub import snapshot_download

    check_license(cls.default_model, settings.strict_license_mode)
    if issubclass(cls, AnimeBackend):
        done = []
        for repo, wanted in cls.downloads.items():
            check_license(repo, settings.strict_license_mode)
            done.append(snapshot_download(repo, allow_patterns=wanted))
        return done
    patterns = ["*.json", "*.txt", "*.model", "*/*.safetensors", "README.md", "LICENSE*"]
    ignore = ["*.fp16.*", "*.non_ema.*", "*lora*", "*.bin", "*.ckpt"]
    done = [snapshot_download(cls.default_model, allow_patterns=patterns, ignore_patterns=ignore)]
    if extras and cls.pose_controlnet:
        check_license(cls.pose_controlnet, settings.strict_license_mode)
        done.append(snapshot_download(
            cls.pose_controlnet, allow_patterns=["config.json", "README.md", "*.safetensors"],
            ignore_patterns=["*fp16*", "*twins*"]))
    if extras and cls.ip_adapter_weights:
        repo, folder, weight = cls.ip_adapter_weights
        check_license(repo, settings.strict_license_mode)
        done.append(snapshot_download(repo, allow_patterns=[
            "README.md", f"{folder}/{weight}", "models/image_encoder/*.json",
            "models/image_encoder/*.safetensors"]))
    return done
