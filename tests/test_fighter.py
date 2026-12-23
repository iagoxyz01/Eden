"""The painted fighter, with a stand-in for the image model that returns its guide untouched."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image

from spriteforge.backends import registry
from spriteforge.backends.base import BackendRequest, GenerationBackend
from spriteforge.domain.genres import get_genre
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.engine import SpriteForge
from spriteforge.fighter import clips
from spriteforge.fighter.keyposes import KEY_POSES, SHEETS, WORDS
from spriteforge.fighter.matte import cut_out
from spriteforge.fighter.painter import colour_name
from spriteforge.storage.images import read_image


class TracingBackend(GenerationBackend):
    name: ClassVar[str] = "tracing"
    default_model: ClassVar[str] = "spriteforge/mock"
    pose_controlnet: ClassVar[str | None] = "xinsir/controlnet-openpose-sdxl-1.0"
    capabilities: ClassVar[frozenset[str]] = frozenset({"fighter"})
    calls: ClassVar[list[BackendRequest]] = []

    def availability(self) -> tuple[bool, str]:
        return True, "ready"

    def generate(self, request: BackendRequest) -> Image.Image:
        self.calls.append(request)
        assert request.init_image
        return request.init_image


def test_tables_agree() -> None:
    sheeted = [p for sheet in SHEETS for p in sheet]
    assert sorted(sheeted) == sorted(KEY_POSES)
    assert clips.drawings() <= set(KEY_POSES) and set(WORDS) <= set(KEY_POSES)
    known = set(get_genre("luta").animations)
    assert set(clips.FIGHT_CLIPS) <= known
    for name, clip in clips.FIGHT_CLIPS.items():
        phases = [s.phase for s in clip.steps]
        assert ("active" in phases) == bool(clip.strike), name


def test_cut_out_removes_backdrop_and_shadow() -> None:
    image = np.full((200, 160, 3), 150, np.uint8)
    image[40:180, 60:100] = (40, 50, 90)
    image[100:120, 70:90] = (150, 150, 150)  # a gap that shows the backdrop
    image[176:186, 20:140] = np.where(
        image[176:186, 20:140] == 150, 90, image[176:186, 20:140])  # shadow
    alpha = cut_out(image)[..., 3]
    assert alpha[60, 80] == 255 and alpha[110, 80] == 0
    assert alpha[180, 30] == 0 and alpha[5, 5] == 0


@pytest.mark.parametrize(("value", "name"), [
    ("#e4e4ea", "white"), ("#34323f", "black"), ("#c23b3b", "red"), ("#26325c", "navy blue"),
    ("#e0802f", "orange"), ("#6d4527", "brown"), ("#3fb9c6", "aqua"), ("#868a96", "grey")])
def test_colour_names(value: str, name: str) -> None:
    assert colour_name(value) == name


def test_fighter_end_to_end(forge: SpriteForge, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry.BACKENDS, "tracing", TracingBackend)
    TracingBackend.calls.clear()
    result = forge.generate(GenerationRequest(
        task="fighter", prompt="lutador de karatê azul com cabelo branco espetado", seed=3,
        backend="tracing"))
    meta = result.metadata
    assert len(TracingBackend.calls) == 1 + len(SHEETS)
    assert "blue" in TracingBackend.calls[1].prompt and "white hair" in TracingBackend.calls[1].prompt
    assert TracingBackend.calls[0].mask is None and TracingBackend.calls[1].mask is not None
    assert {f.animation for f in meta.frames} == set(clips.FIGHT_CLIPS)
    active = [f for f in meta.frames if f.phase == "active"]
    assert active and all(f.hitbox for f in active)
    punch = next(f for f in active if f.animation == "heavy_punch")
    assert punch.hitbox and punch.hitbox[2] > punch.pivot[0] + 80  # it reaches forward
    idle = read_image(Path(result.directory) / "frames" / "fight_idle_E_00.png")
    rows = np.nonzero((idle[..., 3] > 128).any(1))[0]
    assert abs(rows.max() + 1 - meta.frames[0].pivot[1]) <= 2  # the soles stand on the pivot
    page = forge.playtest([result.asset_id])
    assert "data:image/webp" in page


def test_import_package(forge: SpriteForge, tmp_path: Path, knight: str) -> None:
    import io
    import zipfile

    from spriteforge.config import Settings

    made = forge.generate(GenerationRequest(
        task="character_animation", character_id=knight, directions=["S"]))
    buffer = io.BytesIO()
    root = Path(made.directory)
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in root.rglob("*"):
            if path.is_file():
                archive.write(path, f"pack/{path.relative_to(root).as_posix()}")
    other = SpriteForge(Settings(home=tmp_path / "other")).workspace
    assert other.import_zip(buffer.getvalue()) == made.asset_id
    assert other.list_assets()[0].asset_id == made.asset_id and other.character_exists(knight)

    with zipfile.ZipFile(buffer, "a") as archive:
        archive.writestr("pack/../../evil.png", b"x")
    third = SpriteForge(Settings(home=tmp_path / "third")).workspace
    with pytest.raises(ValueError, match="invalid path"):
        third.import_zip(buffer.getvalue())
    assert not (tmp_path / "evil.png").exists() and not third.list_assets()
