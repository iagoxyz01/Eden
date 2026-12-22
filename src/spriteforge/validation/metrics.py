"""Local consistency metrics. None of them needs a neural model.

Every function takes RGBA uint8 frames that share one canvas size.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

from spriteforge.pixel.cleanup import inner_edge

Rgba = NDArray[np.uint8]


def solid(image: Rgba) -> NDArray[np.bool_]:
    return np.asarray(image[..., 3] >= 128)


def bbox(image: Rgba) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(image[..., 3])
    if not len(ys):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def silhouette_iou(a: Rgba, b: Rgba) -> float:
    ma, mb = solid(a), solid(b)
    union = int((ma | mb).sum())
    return float((ma & mb).sum() / union) if union else 1.0


def min_neighbour_iou(frames: list[Rgba]) -> float:
    pairs = itertools.pairwise(frames)
    return min((silhouette_iou(a, b) for a, b in pairs), default=1.0)


def edge_churn(frames: list[Rgba]) -> float:
    """Mean share of silhouette-edge pixels that differ between neighbouring frames."""
    edges = [inner_edge(solid(f)) for f in frames]
    values = []
    for a, b in itertools.pairwise(edges):
        union = (a | b).sum()
        values.append(float((a ^ b).sum() / union) if union else 0.0)
    return float(np.mean(values)) if values else 0.0


def bbox_jitter(frames: list[Rgba]) -> float:
    """Mean movement of the bounding-box sides between neighbours, relative to the canvas."""
    boxes = [b for b in map(bbox, frames) if b]
    if len(boxes) < 2:
        return 0.0
    h, w = frames[0].shape[:2]
    return float(np.abs(np.diff(np.array(boxes, float), axis=0) / (w, h, w, h)).mean())


def foot_contact_jitter(frames: list[Rgba]) -> float:
    """Standard deviation of the lowest opaque row, relative to the canvas height."""
    bottoms = [b[3] for b in map(bbox, frames) if b]
    return float(np.std(bottoms) / frames[0].shape[0]) if bottoms else 0.0


def pivot_jitter(pivots: list[tuple[float, float]]) -> float:
    """Largest distance, in pixels, from the first pivot."""
    if not pivots:
        return 0.0
    return float(np.linalg.norm(np.array(pivots, float) - pivots[0], axis=1).max())


def frame_area_variance(frames: list[Rgba]) -> float:
    """Coefficient of variation of the opaque area."""
    areas = np.array([solid(f).sum() for f in frames], float)
    return float(areas.std() / areas.mean()) if areas.mean() else 0.0


def alpha_leakage(image: Rgba) -> float:
    """Share of visible pixels that are only partly opaque."""
    alpha = image[..., 3]
    visible = (alpha > 0).sum()
    return float(((alpha > 0) & (alpha < 255)).sum() / visible) if visible else 0.0


def frame_difference(a: Rgba, b: Rgba) -> float:
    pa = a[..., :3] * (a[..., 3:] / 255.0)
    pb = b[..., :3] * (b[..., 3:] / 255.0)
    return float(np.abs(pa - pb).mean() / 255)


def loop_closure_error(frames: list[Rgba]) -> float:
    """How much larger the last-to-first step is than the largest inner step; 0 is ideal."""
    if len(frames) < 3:
        return 0.0
    inner = max(frame_difference(a, b) for a, b in itertools.pairwise(frames))
    return max(0.0, frame_difference(frames[-1], frames[0]) - inner)


def _histogram(image: Rgba) -> NDArray[np.float64]:
    pixels = image[solid(image)][:, :3].astype(int) // 32
    hist = np.bincount(pixels @ np.array([64, 8, 1]), minlength=512).astype(float)
    return np.asarray(hist / max(hist.sum(), 1))


def identity_similarity(image: Rgba, references: list[Rgba]) -> float:
    """Best colour-histogram overlap with a reference (0..1).

    It notices a changed costume or palette. It does not recognise a face; the optional DINOv2
    score exists for that.
    """
    mine = _histogram(image)
    return max((float(np.minimum(mine, _histogram(r)).sum()) for r in references), default=1.0)


def clipped_pixels(image: Rgba) -> int:
    """Opaque pixels on the canvas border, which usually mean a cut-off sprite."""
    m = solid(image)
    return int(m[0].sum() + m[-1].sum() + m[1:-1, 0].sum() + m[1:-1, -1].sum())


def left_right_asymmetry_error(image: Rgba, mirrored: Rgba) -> float:
    """1 - IoU between a frame and the flipped opposite direction."""
    return 1 - silhouette_iou(image, np.asarray(mirrored[:, ::-1]))
