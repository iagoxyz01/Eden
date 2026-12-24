"""Cut a figure off the plain backdrop it was drawn on. Needs SciPy, from the neural extras."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from spriteforge.storage.images import Rgba


def cut_out(rgb: NDArray[np.uint8]) -> Rgba:
    """The backdrop is found from the border inwards, so grey clothes stay.

    Shadows near the floor count as backdrop. Edge pixels lose the backdrop's colour.
    """
    from scipy import ndimage

    painted = rgb[..., :3].astype(np.float32)
    h, w = painted.shape[:2]
    a = _even_backdrop(painted)
    border = np.concatenate([
        a[:6].reshape(-1, 3), a[: h // 2, :4].reshape(-1, 3), a[: h // 2, -4:].reshape(-1, 3)])
    backdrop = np.median(border, 0)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    light, base = a @ weights, float(backdrop @ weights)
    ratio = light / base
    tint = np.abs((a - light[..., None]) - (backdrop - base) * ratio[..., None]).max(-1)
    alike = (tint < 11) & (np.abs(ratio - 1) < 0.10)
    labels, _ = ndimage.label(alike)
    touching = np.unique(np.concatenate([labels[0], labels[:, 0], labels[:, -1]]))
    outside = np.isin(labels, touching[touching > 0])
    # Gaps between an arm and the body: closed areas, which the model tints a little.
    holes, count = ndimage.label((tint < 26) & (np.abs(ratio - 1) < 0.16) & ~outside)
    for i, spot in enumerate(ndimage.find_objects(holes), 1):
        hole = holes[spot] == i
        if (hole.sum() > 60 and light[spot][hole].std() < 9 and tint[spot][hole].mean() < 22
                and ratio[spot][hole].mean() < 1.03):
            outside[spot] |= hole
    # The backdrop, slightly shaded by the model. On a dark one, its glow is as strong.
    halo = (tint < 11) & (np.abs(light - base) < max(0.18 * base, 30))
    outside = ndimage.binary_propagation(outside, mask=outside | halo)
    rows = np.nonzero(~outside)[0]
    if len(rows):
        low = np.zeros((h, w), dtype=bool)
        low[int(rows.min() + (rows.max() - rows.min()) * 0.72):] = True
        shadow = (tint < 13) & (ratio > 0.42) & (ratio < 1.12) & low
        outside = ndimage.binary_propagation(outside, mask=outside | shadow)
    figure = ndimage.binary_opening(~outside)
    labels, count = ndimage.label(figure, np.ones((3, 3)))
    if count > 1:  # specks, and hands that the model drew away from the body
        sizes = np.asarray(ndimage.sum(figure, labels, range(1, count + 1)))
        body = labels == int(sizes.argmax()) + 1
        close = np.unique(labels[ndimage.binary_dilation(body, iterations=6)])  # a foot below its cuff
        figure = np.isin(labels, [i for i in close if i and sizes[i - 1] > 0.008 * sizes.max()])
    figure = ndimage.binary_erosion(figure)
    alpha = np.clip(ndimage.gaussian_filter(figure.astype(np.float32), 0.8) * 1.6 - 0.3, 0, 1)
    part, a = alpha[..., None], painted
    clean = np.where(part > 0.05, (a - backdrop * (1 - part)) / np.maximum(part, 0.05), a)
    return np.asarray(np.dstack([np.clip(clean, 0, 255), alpha * 255]).round(), dtype=np.uint8)


def _even_backdrop(a: NDArray[np.float32]) -> NDArray[np.float32]:
    """Level a backdrop that is darker from the waist down, as beside a body that was copied."""
    from scipy import ndimage

    h = len(a)
    plain = np.median(a[: h // 2, [0, 1, 2, 3, -4, -3, -2, -1]].reshape(-1, 3), 0)
    rows = np.median(a[:, [0, 1, 2, 3, 4, 5, -6, -5, -4, -3, -2, -1]], 1)
    rows = np.asarray(ndimage.median_filter(rows, (15, 1)))
    gain = plain / np.maximum(rows, 1)
    grey = np.ptp(gain, 1) < 0.16  # a leg at the border is not backdrop
    fair = grey & (np.abs(gain.mean(1) - 1) < 0.4)
    return np.asarray(a * np.where(fair[:, None], gain, 1)[:, None], dtype=np.float32)
