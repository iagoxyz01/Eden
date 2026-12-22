"""Generation profiles and environment records."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import sys
from typing import Any

import numpy as np

from spriteforge import __version__
from spriteforge.domain.metadata import Profile

STEPS_FACTOR: dict[Profile, float] = {"fast": 0.5, "balanced": 1.0, "deterministic": 1.0}


def apply_profile(profile: Profile, seed: int, uses_torch: bool) -> None:
    """``deterministic`` fails on nondeterministic operations. It does not promise equal bits
    on different hardware or library versions."""
    if profile != "deterministic":
        if uses_torch:
            import torch

            torch.use_deterministic_algorithms(False)
        return
    random.seed(seed)
    np.random.seed(seed)
    if uses_torch:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def environment(uses_torch: bool) -> dict[str, Any]:
    info: dict[str, Any] = {
        "spriteforge": __version__, "python": sys.version.split()[0],
        "platform": platform.system(), "machine": platform.machine(),
        "numpy": np.__version__, "pillow": importlib.metadata.version("pillow"),
    }
    if uses_torch:
        import torch

        info.update({
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "diffusers": importlib.metadata.version("diffusers"),
            "transformers": importlib.metadata.version("transformers")})
    return info
