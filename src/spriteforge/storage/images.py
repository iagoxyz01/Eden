"""PNG reading and writing. Untrusted images are size-checked before they are decoded."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Rgba = NDArray[np.uint8]


class ImageRejected(ValueError):
    pass


def png_bytes(image: Rgba) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def write_png(path: Path, image: Rgba) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(image))


def read_image(source: Path | bytes, max_pixels: int = 4096 * 4096) -> Rgba:
    data = source if isinstance(source, bytes) else source.read_bytes()
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "WEBP", "JPEG", "GIF")) as image:
            if image.width * image.height > max_pixels:
                raise ImageRejected("image has too many pixels")
            return np.asarray(image.convert("RGBA")).copy()
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ImageRejected(f"not a supported image: {error}") from error
