from __future__ import annotations

from dataclasses import dataclass

from spriteforge.conditioning.reference import ReferenceConditioner


@dataclass
class IPAdapterConditioner:
    """Which adapter weights inject the reference images into the model."""

    reference: ReferenceConditioner
    model_id: str
    subfolder: str
    weight_name: str
    image_encoder_folder: str = "models/image_encoder"
