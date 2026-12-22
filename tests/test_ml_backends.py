"""Neural adapters against tiny random weights: real Diffusers code, meaningless pictures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("diffusers")

from spriteforge.backends.base import BackendRequest, BackendUnavailable
from spriteforge.backends.flux import FluxBackend
from spriteforge.backends.sdxl import SD15Backend, SDXLBackend
from spriteforge.conditioning.controlnet import ControlNetConditioner
from spriteforge.conditioning.masks import MaskConditioner
from spriteforge.config import Settings
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.engine import SpriteForge
from tests import tiny_models

pytestmark = pytest.mark.ml


def request(**more: object) -> BackendRequest:
    values: dict[str, object] = {
        "prompt": "a red knight", "negative_prompt": "blurry", "width": 64, "height": 64,
        "seed": 3, "steps": 2, "strength": 0.6}
    return BackendRequest(**{**values, **more})  # type: ignore[arg-type]


GUIDE = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8)[:, None, None] * 3, (1, 64, 3)))


@pytest.fixture(scope="module")
def sdxl(tmp_path_factory: pytest.TempPathFactory) -> tuple[SDXLBackend, Path]:
    model, control = tiny_models.make_sdxl(tmp_path_factory.mktemp("sdxl"))
    return SDXLBackend(str(model), device="cpu"), control


def test_sdxl_modes_and_seed(sdxl: tuple[SDXLBackend, Path]) -> None:
    backend, control = sdxl
    first = np.asarray(backend.generate(request()))
    assert first.shape == (64, 64, 3)
    assert np.array_equal(first, np.asarray(backend.generate(request())))
    assert not np.array_equal(first, np.asarray(backend.generate(request(seed=4))))
    assert backend.generate(request(init_image=GUIDE)).size == (64, 64)
    mask = MaskConditioner(Image.new("L", (64, 64), 255))
    assert backend.generate(request(init_image=GUIDE, mask=mask)).size == (64, 64)
    net = [ControlNetConditioner(str(control), GUIDE)]
    for extra in ({}, {"init_image": GUIDE}, {"init_image": GUIDE, "mask": mask}):
        assert backend.generate(request(controlnets=net, **extra)).size == (64, 64)
    assert backend.describe()["scheduler"] == "EulerDiscreteScheduler"


def test_sdxl_drives_the_whole_pipeline(
    sdxl: tuple[SDXLBackend, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, _ = sdxl
    monkeypatch.setattr(SDXLBackend, "canvas", 128)
    monkeypatch.setattr(SDXLBackend, "pose_controlnet", None)
    monkeypatch.setattr(SDXLBackend, "ip_adapter_weights", None)
    monkeypatch.setattr("spriteforge.engine.create_backend", lambda *a, **k: backend)
    forge = SpriteForge(Settings(home=tmp_path, strict_license_mode=False))
    forge.create_character("cavaleiro", character_id="k", width=32, height=32)
    result = forge.generate(GenerationRequest(
        task="character_animation", character_id="k", animations=["idle"], directions=["S"],
        steps=2))
    assert result.metadata.validation is not None and result.metadata.validation.passed
    fixed = forge.regenerate(result.asset_id, ["idle_S_01"], region="layer", layer="weapon")
    assert fixed.metadata.parent_asset == result.asset_id


def test_sd15_img2img_and_motion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, motion = tiny_models.make_sd15(tmp_path)
    monkeypatch.setattr(SD15Backend, "motion_model", str(motion))
    backend = SD15Backend(str(model), device="cpu")
    assert backend.generate(request(init_image=GUIDE)).size == (64, 64)
    clip = backend.generate_clip(request(), [GUIDE] * 4)
    assert len(clip) == 4 and clip[0].size == (64, 64)
    # The motion pipeline wraps the UNet; the still pipeline must keep working afterwards.
    assert backend.generate(request(init_image=GUIDE)).size == (64, 64)


def test_flux_modes(tmp_path: Path) -> None:
    backend = FluxBackend(str(tiny_models.make_flux(tmp_path)), device="cpu")
    mask = MaskConditioner(Image.new("L", (64, 64), 255))
    for extra in ({}, {"init_image": GUIDE}, {"init_image": GUIDE, "mask": mask}):
        assert backend.generate(request(**extra)).size == (64, 64)


def test_missing_weights_are_never_downloaded() -> None:
    backend = SDXLBackend("nobody/not-a-model")
    assert backend.availability()[0] is False
    with pytest.raises(BackendUnavailable, match="models download"):
        backend.generate(request())
