"""Frozen benchmark cases, measured on the machine that runs them."""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from spriteforge.data import read_json
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.view_spec import Direction
from spriteforge.engine import SpriteForge
from spriteforge.storage.artifacts import write_json
from spriteforge.validation.report import HIGHER_IS_BETTER

IDENTITIES = [
    "cavaleiro com capa vermelha", "mago roxo", "arqueira loira", "viking ruivo", "goblin",
    "orc", "esqueleto", "fazendeiro", "rei", "ladrao", "slime azul", "fantasma", "morcego", "lobo",
    "elfa com cajado", "demonio", "minerador", "mercador", "heroi de cabelo espetado", "zumbi",
]
ANIMATIONS = ["idle", "walk", "run", "attack", "hurt", "death"]
SEEDS = [1, 2, 3]


def _memory_mb() -> float | None:
    """Peak RAM of this process, when the platform exposes it."""
    try:
        import resource
    except ImportError:
        return None  # Windows
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def _vram_mb() -> float | None:
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return round(float(torch.cuda.max_memory_allocated()) / 2**20, 1)


def run_benchmark(
    forge: SpriteForge, backend: str, out: Path, *, identities: int = 20, seeds: int = 3,
    size: int = 64, directions: list[Direction] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Write ``benchmark.json`` and ``benchmark.csv``. Returns rows and samples per metric."""
    rows: list[dict[str, Any]] = []
    samples: dict[str, list[float]] = {}
    for number, prompt in enumerate(IDENTITIES[:identities]):
        for seed in SEEDS[:seeds]:
            ident = f"bench_{number:02d}_{seed}"
            spec, _ = forge.create_character(
                prompt, character_id=ident, seed=seed, width=size, height=size, backend=backend,
                overwrite=True)
            for animation in ANIMATIONS:
                started = time.perf_counter()
                result = forge.generate(GenerationRequest(
                    task="character_animation", character_id=spec.id, animations=[animation],
                    directions=directions, backend=backend))
                seconds = time.perf_counter() - started
                meta = result.metadata
                assert meta.validation is not None
                scores = {m.name: m.value for m in meta.validation.metrics}
                for name, value in scores.items():
                    samples.setdefault(name, []).append(value)
                rows.append({
                    "prompt": prompt, "animation": animation, "seed": seed,
                    "backend": meta.backend, "model": meta.model, "revision": meta.model_revision,
                    "resolution": f"{size}x{size}", "steps": meta.request.get("steps"),
                    "device": meta.environment.get("device", "cpu"), "frames": len(meta.frames),
                    "wall_seconds": round(seconds, 4), "vram_peak_mb": _vram_mb(),
                    "ram_peak_mb": _memory_mb(), "passed": meta.validation.passed, **scores})
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "spriteforge.benchmark.v1", "measured_at": datetime.now(UTC).isoformat(),
        "machine": platform.processor() or platform.machine(), "system": platform.platform(),
        "rows": rows}
    write_json(out / "benchmark.json", report)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows, samples


def calibrate(samples: dict[str, list[float]], out: Path, percentile: float = 99) -> Path:
    """Propose thresholds from measured data. A person should still look at the sprites."""
    config = json.loads(json.dumps(read_json("benchmarks/calibration.json")))
    for name, entry in config["metrics"].items():
        values = samples.get(name)
        if entry["kind"] != "calibrated" or not values:
            continue
        q = 100 - percentile if name in HIGHER_IS_BETTER else percentile
        entry.update({"threshold": round(float(np.percentile(values, q)), 6),
                      "samples": len(values), "percentile": q})
    path = out / "calibration.json"
    write_json(path, config)
    return path
