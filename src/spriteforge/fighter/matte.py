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

    a = rgb[..., :3].astype(np.float32)
    h, w = a.shape[:2]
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
    halo = (tint < 11) & (np.abs(ratio - 1) < 0.18)  # the backdrop, slightly shaded by the model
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
        figure = labels == int(sizes.argmax()) + 1
    figure = ndimage.binary_erosion(figure)
    alpha = np.clip(ndimage.gaussian_filter(figure.astype(np.float32), 0.8) * 1.6 - 0.3, 0, 1)
    part = alpha[..., None]
    clean = np.where(part > 0.05, (a - backdrop * (1 - part)) / np.maximum(part, 0.05), a)
    return np.asarray(np.dstack([np.clip(clean, 0, 255), alpha * 255]).round(), dtype=np.uint8)
