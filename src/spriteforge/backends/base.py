"""The contract every image backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from PIL import Image

from spriteforge.conditioning.controlnet import ControlNetConditioner
from spriteforge.conditioning.ip_adapter import IPAdapterConditioner
from spriteforge.conditioning.masks import MaskConditioner


class BackendUnavailable(RuntimeError):
    """The backend cannot run here; the message says what to do about it."""


@dataclass
class BackendRequest:
    prompt: str
    negative_prompt: str
    width: int
    height: int
    seed: int
    steps: int | None = None
    guidance: float | None = None
    strength: float = 0.55
    init_image: Image.Image | None = None
    mask: MaskConditioner | None = None
    controlnets: list[ControlNetConditioner] = field(default_factory=list)
    ip_adapter: IPAdapterConditioner | None = None
    lora_paths: list[str] = field(default_factory=list)


class GenerationBackend(ABC):
    name: ClassVar[str]
    neural: ClassVar[bool] = True
    default_model: ClassVar[str]
    capabilities: ClassVar[frozenset[str]] = frozenset()
    canvas: ClassVar[int] = 1024
    default_steps: ClassVar[int] = 25
    pose_controlnet: ClassVar[str | None] = None
    ip_adapter_weights: ClassVar[tuple[str, str, str] | None] = None

    def __init__(self, model_id: str | None = None, revision: str | None = None) -> None:
        self.model_id = model_id or self.default_model
        self.revision = revision

    @abstractmethod
    def availability(self) -> tuple[bool, str]:
        """Whether it can run now, and why not."""

    @abstractmethod
    def generate(self, request: BackendRequest) -> Image.Image:
        """Create an image, or refine ``init_image`` when there is one."""

    def generate_clip(self, request: BackendRequest, frames: list[Image.Image]) -> list[Image.Image]:
        raise BackendUnavailable(f"{self.name} has no generative_motion support")

    def auxiliary_models(self) -> list[str]:
        """Models loaded next to the base one; their licences are checked too."""
        extra = [self.pose_controlnet, self.ip_adapter_weights and self.ip_adapter_weights[0]]
        return [m for m in extra if m]

    def describe(self) -> dict[str, Any]:
        """Facts that affect the pixels, used in cache keys and manifests."""
        return {"backend": self.name, "model_id": self.model_id, "revision": self.revision,
                "scheduler": None, "dtype": None}
