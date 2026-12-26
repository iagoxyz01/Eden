"""A small neural classifier for the silhouette of a single, isolated character."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import Field, model_validator

from spriteforge.domain.base import SpecModel
from spriteforge.intelligence.look import _ground
from spriteforge.storage.images import Rgba

LABELS = ("humanoid", "slime", "ghost", "bat", "quadruped", "other")
WORDS = ("humanoide", "slime", "fantasma", "morcego", "quadrúpede", "outro")
OTHER = len(LABELS) - 1
SIDE = 16
HIDDEN = 32
PIXELS = SIDE * SIDE
EPOCHS = 60
Matrix = NDArray[np.float32]
Example = tuple[bytes, int]


def silhouette(image: Rgba) -> bytes | None:
    """Discard colour and position. Abstain on noisy backgrounds, pages and cropped figures."""
    thumb = Image.fromarray(image)
    thumb.thumbnail((192, 192), Image.Resampling.BOX)
    rgba = np.asarray(thumb)
    edge = np.concatenate((rgba[0], rgba[-1], rgba[:, 0], rgba[:, -1]))
    opaque = edge[edge[:, 3] >= 128, :3].astype(np.float32)
    if len(opaque) > len(edge) * 0.06:
        if len(opaque) < len(edge) * 0.94:
            return None
        if np.percentile(np.abs(opaque - np.median(opaque, axis=0)), 95) > 20:
            return None
    visible = ~_ground(rgba)
    y, x = np.nonzero(visible)
    if len(y) < 36 or min(x.min(), y.min()) < 1:
        return None
    if x.max() + 1 >= thumb.width or y.max() + 1 >= thumb.height:
        return None
    box = visible[y.min():y.max() + 1, x.min():x.max() + 1]
    height, width = box.shape
    if min(height, width) < 5 or not 0.15 < box.mean() < 0.965:
        return None
    # A page of text has many empty lines, unlike a whole body.
    if box.any(axis=1).mean() < 0.9 or box.any(axis=0).mean() < 0.9:
        return None
    side = max(width, height)
    canvas = Image.new("L", (side, side))
    mask = Image.fromarray(box.astype(np.uint8) * 255)
    canvas.paste(mask, ((side - width) // 2, (side - height) // 2))
    return canvas.resize((SIDE, SIDE), Image.Resampling.BOX).tobytes()


def mirror(data: bytes) -> bytes:
    return np.frombuffer(data, dtype=np.uint8).reshape(SIDE, SIDE)[:, ::-1].tobytes()


def _inputs(rows: list[bytes]) -> Matrix:
    images = np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(len(rows), PIXELS)
    return np.asarray(images.astype(np.float32) / 255.0, dtype=np.float32)


def _dot(left: Matrix, right: Matrix) -> Matrix:
    # Tiny matrices. Avoid waking a pool of BLAS threads on laptops.
    return np.asarray(np.einsum("ik,kj->ij", left, right), dtype=np.float32)


def _forward(x: Matrix, weights: list[Matrix]) -> tuple[Matrix, Matrix]:
    w, b, v, c = weights
    hidden = np.tanh(_dot(x, w) + b)
    logits = _dot(hidden, v) + c
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    return np.asarray(hidden, dtype=np.float32), np.asarray(probs, dtype=np.float32)


@dataclass(frozen=True)
class Guess:
    label: int
    score: float


class Network(SpecModel):
    """Plain JSON numbers. No executable model files or user images."""

    version: int = Field(ge=1)
    weights: list[list[float]]
    anchors: list[list[str]]

    def matrices(self) -> list[Matrix]:
        shapes = [(PIXELS, HIDDEN), (1, HIDDEN), (HIDDEN, len(LABELS)), (1, len(LABELS))]
        return [np.asarray(layer, np.float32).reshape(shape)
                for layer, shape in zip(self.weights, shapes, strict=True)]

    @model_validator(mode="after")
    def check_model(self) -> Self:
        if any(not np.isfinite(m).all() or np.max(np.abs(m)) > 100 for m in self.matrices()):
            raise ValueError("invalid model parameters")
        if len(self.anchors) != len(LABELS) or any(not 1 <= len(row) <= 80 for row in self.anchors):
            raise ValueError("invalid reference counts")
        for row in self.anchors:
            if any(len(bytes.fromhex(code)) != PIXELS for code in row):
                raise ValueError("invalid reference size")
        return self

    def predict(self, rows: list[bytes]) -> list[Guess]:
        if not rows:
            return []
        weights = self.matrices()
        x = _inputs(rows)
        flipped = _inputs([mirror(row) for row in rows])
        scores = (_forward(x, weights)[1] + _forward(flipped, weights)[1]) / 2
        references = [_inputs([bytes.fromhex(code) for code in group]) for group in self.anchors]
        out = []
        for i, row in enumerate(scores):
            label = int(row.argmax())
            confidence = float(row[label])
            ref = references[label]
            distance = min(float(np.square(ref - trial).mean(axis=1).min())
                           for trial in (x[i], flipped[i]))
            # High softmax alone is unreliable for drawings unlike the renderer's training data.
            if confidence < 0.80 or distance > 0.085:
                label = OTHER
            out.append(Guess(label, confidence))
        return out


def fit(
    samples: list[Example], version: int, tick: Callable[[int], None],
) -> Network:
    """Train a 256 -> 32 -> 6 MLP with cross-entropy, AdaGrad and horizontal augmentation."""
    rng = np.random.default_rng(104729 + version)
    examples = samples + [(mirror(data), label) for data, label in samples]
    x = _inputs([data for data, _ in examples])
    y = np.eye(len(LABELS), dtype=np.float32)[[label for _, label in examples]]
    weights = [
        rng.normal(0, 0.075, (PIXELS, HIDDEN)).astype(np.float32),
        np.zeros((1, HIDDEN), dtype=np.float32),
        rng.normal(0, 0.18, (HIDDEN, len(LABELS))).astype(np.float32),
        np.zeros((1, len(LABELS)), dtype=np.float32)]
    sums = [np.full_like(param, 1e-5) for param in weights]
    for epoch in range(EPOCHS):
        tick(epoch)
        order = rng.permutation(len(examples))
        for start in range(0, len(order), 64):
            indices = order[start:start + 64]
            batch = x[indices]
            hidden, probs = _forward(batch, weights)
            error = (probs - y[indices]) / len(indices)
            delta = _dot(error, weights[2].T) * (1 - hidden * hidden)
            gradients = [_dot(batch.T, delta), delta.sum(axis=0, keepdims=True),
                         _dot(hidden.T, error), error.sum(axis=0, keepdims=True)]
            for param, acc, grad in zip(weights, sums, gradients, strict=True):
                acc += grad * grad
                param -= 0.035 * grad / np.sqrt(acc)
    return Network(version=version, weights=[m.ravel().tolist() for m in weights],
                   anchors=[[d.hex() for d, k in samples if k == c] for c in range(len(LABELS))])
