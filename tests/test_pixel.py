from __future__ import annotations

import numpy as np
import pytest

from spriteforge.pixel.cleanup import binary_alpha, key_background, remove_specks
from spriteforge.pixel.color import oklab_to_rgb, parse_hex, ramp, rgb_to_oklab
from spriteforge.pixel.grid import detect_scale, dominant_resize, nearest_resize
from spriteforge.pixel.palette import extract_palette, reduce_palette, violation_rate
from spriteforge.pixel.pipeline import pixelize
from spriteforge.pixel.quantize import quantize

PALETTE = ["#101010", "#e03030", "#30a040", "#f0f0f0"]


def noisy(size: int = 64) -> np.ndarray:
    return np.random.default_rng(5).integers(0, 256, (size, size, 4), dtype=np.uint8)


def test_oklab_round_trip() -> None:
    rgb = np.random.default_rng(1).integers(0, 256, (500, 3), dtype=np.uint8)
    assert np.abs(oklab_to_rgb(rgb_to_oklab(rgb)).astype(int) - rgb).max() <= 1


@pytest.mark.parametrize("space", ["oklab", "rgb"])
def test_quantize_locks_the_palette(space: str) -> None:
    image = noisy()
    assert violation_rate(image, PALETTE) > 0.9
    out = quantize(image, PALETTE, space)  # type: ignore[arg-type]
    assert violation_rate(out, PALETTE) == 0
    assert np.array_equal(out[..., 3], image[..., 3])


@pytest.mark.parametrize("size", [16, 24, 32, 48, 64, 128, 50])
def test_pixelize_keeps_palette_and_binary_alpha(size: int) -> None:
    out = pixelize(noisy(size * 4), size, size, PALETTE)
    assert out.shape == (size, size, 4)
    assert violation_rate(out, PALETTE) == 0
    assert set(np.unique(out[..., 3])) <= {0, 255}


def test_resizing_never_invents_colours() -> None:
    image = noisy(40)
    small = nearest_resize(image, 16, 16)
    source = {tuple(c) for c in image.reshape(-1, 4)}
    assert all(tuple(c) in source for c in small.reshape(-1, 4))


def test_dominant_resize_votes() -> None:
    labels = np.array([[2, 2, -1, -1], [2, 0, -1, 1]])
    assert dominant_resize(labels, 2, 1).tolist() == [[2, -1]]


def test_grid_detection() -> None:
    small = noisy(8)
    big = np.repeat(np.repeat(small, 6, 0), 6, 1)
    assert detect_scale(big) == 6
    assert detect_scale(small) == 1


def test_palette_helpers_are_deterministic() -> None:
    images = [noisy()]
    assert extract_palette(images, 12) == extract_palette(images, 12)
    assert len(extract_palette(images, 12)) <= 12
    assert reduce_palette(["#000000", "#010101", "#ff0000"], 2) == ["#000000", "#ff0000"]


def test_ramp_goes_from_dark_to_light_and_keeps_the_base() -> None:
    colours = ramp("#3a68c4")
    light = [rgb_to_oklab(np.array(parse_hex(c)))[0] for c in colours]
    assert light == sorted(light)
    assert "#3a68c4" in colours


def test_cleanup() -> None:
    image = np.zeros((8, 8, 4), np.uint8)
    image[1, 1] = 255
    image[4:6, 4:6] = 255
    assert remove_specks(image)[1, 1, 3] == 0
    assert remove_specks(image)[4, 4, 3] == 255
    image[4, 4, 3] = 100
    assert binary_alpha(image)[4, 4].tolist() == [0, 0, 0, 0]


def test_background_key_keeps_enclosed_background_colour() -> None:
    image = np.full((20, 20, 3), 236, np.uint8)
    image[5:15, 5:15] = (200, 30, 30)
    image[9:11, 9:11] = 236
    mask = key_background(image)
    assert mask[5:15, 5:15].all()
    assert mask.sum() == 100
