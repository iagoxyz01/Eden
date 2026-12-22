"""Optional neural similarity scores. They never download weights on their own."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Rgba = NDArray[np.uint8]
DINO = "facebook/dinov2-small"
CLIP = "openai/clip-vit-base-patch32"


class PerceptualUnavailable(RuntimeError):
    pass


def _on_grey(image: Rgba, size: int = 224) -> Image.Image:
    alpha = image[..., 3:] / 255.0
    rgb = (image[..., :3] * alpha + 128 * (1 - alpha)).astype(np.uint8)
    return Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)


def _need(*modules: str) -> None:
    missing = [m for m in modules if not importlib.util.find_spec(m)]
    if missing:
        raise PerceptualUnavailable(f"missing packages: {', '.join(missing)}")


def _load(cls: Any, name: str, allow_downloads: bool) -> Any:
    try:
        return cls.from_pretrained(name, local_files_only=not allow_downloads)
    except OSError as error:
        raise PerceptualUnavailable(f"weights of {name} are not on this computer") from error


def dino_similarity(image: Rgba, reference: Rgba, allow_downloads: bool = False) -> float:
    """Cosine similarity of DINOv2 embeddings (identity)."""
    _need("torch", "transformers")
    import torch
    from transformers import AutoImageProcessor, AutoModel

    processor = _load(AutoImageProcessor, DINO, allow_downloads)
    model = _load(AutoModel, DINO, allow_downloads).eval()
    with torch.no_grad():
        batch = processor(images=[_on_grey(image), _on_grey(reference)], return_tensors="pt")
        a, b = model(**batch).last_hidden_state[:, 0]
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def clip_score(image: Rgba, prompt: str, allow_downloads: bool = False) -> float:
    """Agreement with the text. Not an identity metric."""
    _need("torch", "transformers")
    import torch
    from transformers import CLIPModel, CLIPProcessor

    processor = _load(CLIPProcessor, CLIP, allow_downloads)
    model = _load(CLIPModel, CLIP, allow_downloads).eval()
    with torch.no_grad():
        batch = processor(
            text=[prompt], images=_on_grey(image), return_tensors="pt", truncation=True)
        out = model(**batch)
    return float(torch.nn.functional.cosine_similarity(out.image_embeds, out.text_embeds)[0])


def lpips_distance(a: Rgba, b: Rgba, network: Any = None) -> float:
    """LPIPS perceptual distance. Pass a loaded ``lpips.LPIPS`` network to reuse it."""
    _need("torch")
    import torch

    if network is None:
        _need("lpips")
        import lpips

        network = lpips.LPIPS(net="alex", verbose=False)
    pair = [torch.from_numpy(np.asarray(_on_grey(x)).copy()).permute(2, 0, 1)[None] / 127.5 - 1
            for x in (a, b)]
    with torch.no_grad():
        return float(network(*pair))
