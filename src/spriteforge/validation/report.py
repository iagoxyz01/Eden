"""Combine metrics and thresholds into a ValidationReport."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from spriteforge.data import read_json
from spriteforge.domain.metadata import MetricResult, ValidationReport
from spriteforge.pixel.palette import coverage, violation_rate
from spriteforge.tiles.seamless import corner_error, seam_error
from spriteforge.validation import metrics as m
from spriteforge.validation.defects import METRICS, Spots, find_defects

Rgba = NDArray[np.uint8]
HIGHER_IS_BETTER = {"silhouette_iou", "identity_similarity", "palette_coverage"}
Thresholds = dict[str, float | None]


def load_thresholds(path: Path | None = None) -> Thresholds:
    raw: dict[str, Any] = read_json("benchmarks/calibration.json", path)
    return {k: v["threshold"] for k, v in raw["metrics"].items()}


def _result(name: str, value: float, limits: Thresholds, detail: str = "") -> MetricResult:
    limit = limits.get(name)
    passed = None
    if limit is not None:
        passed = value >= limit - 1e-9 if name in HIGHER_IS_BETTER else value <= limit + 1e-9
    return MetricResult(name=name, value=round(float(value), 6), threshold=limit, passed=passed,
                        detail=detail)


def _finish(results: list[MetricResult], failed: list[str]) -> ValidationReport:
    return ValidationReport(
        passed=all(r.passed is not False for r in results), metrics=results,
        failed_frames=sorted(set(failed)),
    )


def validate_frames(
    clips: dict[str, list[tuple[str, Rgba, tuple[float, float]]]], *,
    palette: list[str] | None = None, binary: bool = True, references: list[Rgba] | None = None,
    looping: dict[str, bool] | None = None, check_clipping: bool = True,
    area_limits: tuple[float, float] | None = None, thresholds: Thresholds | None = None,
    painted: bool = False, hands: dict[str, Spots] | None = None,
) -> tuple[ValidationReport, dict[str, dict[str, float]]]:
    """Validate clips of ``(name, image, pivot)``. The worst clip decides each score.

    Returns the report and the metrics of each frame. For ``painted`` fighters it also points at
    frames that a person should look at; those hints do not fail the asset.
    """
    limits = thresholds if thresholds is not None else load_thresholds()
    looping = looping or {}
    everything = [frame for clip in clips.values() for frame in clip]
    images = [f[1] for f in everything]
    per_frame: dict[str, dict[str, float]] = {}
    for name, image, _ in everything:
        row = {"alpha_leakage": m.alpha_leakage(image), "area_ratio": float(m.solid(image).mean())}
        if check_clipping:
            row["clipped_pixels"] = float(m.clipped_pixels(image))
        if palette:
            row["palette_violation_rate"] = violation_rate(image, palette)
        if references:
            row["identity_similarity"] = m.identity_similarity(image, references)
        per_frame[name] = {k: round(v, 6) for k, v in row.items()}

    results: list[MetricResult] = []
    failed: list[str] = []

    def frame_metric(name: str, enforce: bool = True) -> None:
        values = {k: v[name] for k, v in per_frame.items() if name in v}
        if not values:
            return
        pick = min if name in HIGHER_IS_BETTER else max
        worst = pick(values, key=lambda k: values[k])
        result = _result(name, values[worst], limits if enforce else {}, f"worst frame: {worst}")
        results.append(result)
        if result.passed is False:
            failed.extend(
                k for k, v in values.items() if _result(name, v, limits).passed is False)

    frame_metric("alpha_leakage", enforce=binary)
    frame_metric("palette_violation_rate")
    frame_metric("clipped_pixels")
    frame_metric("identity_similarity")
    if palette:
        results.append(_result("palette_coverage", coverage(images, palette), limits))
    if area_limits:
        ratios = {k: v["area_ratio"] for k, v in per_frame.items()}
        bad = [k for k, v in ratios.items() if not area_limits[0] <= v <= area_limits[1]]
        results.append(MetricResult(
            name="silhouette_area_out_of_range", value=len(bad), threshold=0, passed=not bad))
        failed.extend(bad)

    if painted:
        found = find_defects({k: [f[:2] for f in v] for k, v in clips.items()}, hands)
        for d in found:
            per_frame[d.frame][METRICS[d.kind]] = d.amount
        failed.extend(d.frame for d in found)
        for kind, metric in METRICS.items():
            names = [d.frame for d in found if d.kind == kind]
            results.append(MetricResult(name=f"{metric}_frames", value=len(names),
                                        detail=", ".join(names[:12])))

    def clip_metric(name: str, values: dict[str, float]) -> None:
        if values:
            pick = min if name in HIGHER_IS_BETTER else max
            worst = pick(values, key=lambda k: values[k])
            results.append(_result(name, values[worst], limits, f"worst clip: {worst}"))

    many = {k: v for k, v in clips.items() if len(v) > 1}
    frames = {k: [f[1] for f in v] for k, v in many.items()}
    clip_metric("silhouette_iou", {k: m.min_neighbour_iou(v) for k, v in frames.items()})
    clip_metric("edge_churn", {k: m.edge_churn(v) for k, v in frames.items()})
    clip_metric("bbox_jitter", {k: m.bbox_jitter(v) for k, v in frames.items()})
    clip_metric("foot_contact_jitter", {k: m.foot_contact_jitter(v) for k, v in frames.items()})
    clip_metric("frame_area_variance", {k: m.frame_area_variance(v) for k, v in frames.items()})
    clip_metric("loop_closure_error", {
        k: m.loop_closure_error(v) for k, v in frames.items() if looping.get(k, True)})
    results.append(_result("pivot_jitter", m.pivot_jitter([f[2] for f in everything]), limits))
    return _finish(results, failed), per_frame


def validate_tiles(
    tiles: list[tuple[str, Rgba]], seamless: set[str], *, thresholds: Thresholds | None = None
) -> ValidationReport:
    """Check wrapping for the tiles that must repeat against themselves."""
    limits = thresholds if thresholds is not None else load_thresholds()
    results, failed = [], []
    checks = {
        "tile_seam_error_horizontal": lambda t: seam_error(t, 1),
        "tile_seam_error_vertical": lambda t: seam_error(t, 0),
        "tile_corner_error": corner_error,
    }
    for name, check in checks.items():
        values = {n: float(check(t)) for n, t in tiles if n in seamless}
        if not values:
            continue
        worst = max(values, key=lambda k: values[k])
        result = _result(name, values[worst], limits, f"worst tile: {worst}")
        results.append(result)
        if result.passed is False:
            failed.append(worst)
    leak = max(m.alpha_leakage(t) for _, t in tiles)
    results.append(_result("alpha_leakage", leak, limits))
    return _finish(results, failed)
