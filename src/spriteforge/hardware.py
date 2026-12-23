"""What this computer has, and which profile suits it."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

PROFILES = (  # least video memory, profile, models that fit
    (40.0, "production", "qwen, flux ou sdxl"), (24.0, "high_quality", "flux ou sdxl"),
    (7.0, "balanced", "sdxl"), (3.5, "low_memory", "sd15"))


def memory_gb() -> float | None:
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                        *[(f"other{i}", ctypes.c_ulonglong) for i in range(5)]]

        status = Status()
        status.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.total / 2**30, 1)
        return None
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (AttributeError, ValueError, OSError):
        return None


def detect(home: Path) -> dict[str, Any]:
    gpu, vram = None, 0.0
    if find_spec("torch"):
        import torch

        if torch.cuda.is_available():
            gpu, vram = torch.cuda.get_device_name(0), torch.cuda.mem_get_info()[1] / 2**30
    profile, fits = next(((p, text) for least, p, text in PROFILES if vram >= least), ("cpu", ""))
    root = next(p for p in (home, *home.parents) if p.exists())
    return {
        "cores": os.cpu_count() or 1, "memory_gb": memory_gb(), "gpu": gpu,
        "vram_gb": round(vram, 1), "disk_free_gb": round(shutil.disk_usage(root).free / 2**30, 1),
        "profile": profile,
        "card_reader": bool(find_spec("rapidocr") and find_spec("onnxruntime")),
        "advice": f"Cabem nesta placa: {fits}." if fits else
        "Sem placa CUDA: o desenho por código funciona, e os lutadores anime podem ser feitos em outro "
        "computador ou no Colab e importados.",
    }
