"""The painted fighter, with a stand-in for the image model that returns its guide untouched."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image, ImageDraw

from spriteforge.backends import registry
from spriteforge.backends.base import BackendRequest, GenerationBackend
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.genres import get_genre
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.engine import SpriteForge
from spriteforge.fighter import clips, gear
from spriteforge.fighter.assemble import Assembler, Drawing
from spriteforge.fighter.gear import gear_of
from spriteforge.fighter.hybrid import _capsules, _spot, graft, parts_of
from spriteforge.fighter.keyposes import KEY_POSES, SHEETS, WORDS, joints_of
from spriteforge.fighter.matte import cut_out
from spriteforge.fighter.painter import colour_name
from spriteforge.fighter.physique import PHYSIQUES, physique_of, stature_of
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
    assert sorted([*sheeted, "idle"]) == sorted(KEY_POSES)  # the idle pose is the reference itself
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


@pytest.mark.parametrize(("text", "body", "stature"), [
    ("lutador de karatê", "atletico", 1.0), ("lutadora de cabelo azul", "feminino", 0.94),
    ("sumô vermelho", "pesado", 1.04), ("velho mestre", "baixinho", 0.72),
    ("gigante de 2,10 m", "gigante", 1.18), ("lutador magro", "alto", 1.14),
    ("gordo baixinho", "pesado", 0.832), ("lutador com soco baixo e salto alto", "atletico", 1.0),
    ("cabelo curto, short hair", "atletico", 1.0),
    ("gorila gigante com martelo", "gorila", 1.438),
    ("minotauro enorme com machado", "touro", 1.488),
    ("guerreiro com espada enorme e asas de dragão", "atletico", 1.0),
    ("homem de pedra", "golem", 1.24)])
def test_body_from_text(text: str, body: str, stature: float) -> None:
    found = physique_of(text)
    assert (found.name, stature_of(text, found)) == (body, stature)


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


def test_parts_and_gear_from_text() -> None:
    text = "um personagem com um braço de gorila, o outro braço de crovodilo, e o corpo, de um leao"
    body, parts, rest = parts_of(text)
    assert body == "leao" and parts == {"arm_near": "gorila", "arm_far": "crocodilo"}
    assert "gorila" not in rest
    short = "corpo de leão, um braço de gorila e o outro de crocodilo, calça azul"
    assert parts_of(short)[:2] == (body, parts)
    assert parts_of("lutador com cabeça de tubarão")[:2] == (None, {"head": "tubarao"})
    assert gear_of("samurai com asas de dragão e rabo") == ["katana", "asa_dragao", "cauda_leao"]
    assert gear_of("karateca de azul") == [] and gear_of("ninja sem arma") == []


def _figure(colour: tuple[int, int, int]) -> Drawing:
    """The mannequin in one flat colour."""
    spec = CharacterSpec(id="k", prompt="k", seed=1)
    joints = joints_of(spec, "idle")
    image = Image.new("RGBA", (400, 620))
    pen = ImageDraw.Draw(image)
    flat = Drawing(np.zeros((620, 400, 4), np.uint8), (200.0, 590.0), 512, joints)
    for _, _, a, b, radius in _capsules(joints, PHYSIQUES["atletico"]):
        r = radius * 512
        ends = [_spot(flat, a), _spot(flat, b)]
        pen.line(ends, fill=colour, width=round(2 * r))
        for x, y in ends:
            pen.ellipse([x - r, y - r, x + r, y + r], fill=colour)
    return Drawing(np.asarray(image), flat.ground, flat.scale, joints)


def test_graft_takes_only_the_asked_part() -> None:
    who = PHYSIQUES["atletico"]
    red, blue = _figure((200, 20, 20)), _figure((20, 20, 200))
    made = graft(red, who, {"arm_far": (blue, who)})
    solid = made.image[made.image[..., 3] > 200]
    share = float((solid[:, 2] > solid[:, 0]).mean())
    assert 0.02 < share < 0.3
    hand = _spot(made, made.joints["wrist_l"])
    assert made.image[round(hand[1]), round(hand[0]), 2] > 100
    head = _spot(made, made.joints["nose"])
    assert made.image[round(head[1]), round(head[0]), 0] > 100


def test_gear_changes_the_moves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gear, "FOLDER", tmp_path)
    Image.new("RGBA", (300, 30), "white").save(tmp_path / "lanca.webp", lossless=True)
    (tmp_path / "gear.json").write_text('{"lanca": {"y": 0.5}}', "utf-8")
    gear._art.cache_clear()
    gear._note.cache_clear()
    clip = clips.Clip([clips.Step("idle", 80), clips.Step("idle", 80, phase="active", trail="wrist_r")],
                      strike="wrist_r")
    drawings = {"idle": _figure((200, 20, 20))}
    bare = Assembler(drawings, 200, clips={"heavy_punch": clip}).frames()
    worn, moves = gear.equip(drawings, {"heavy_punch": clip}, ["lanca"], PHYSIQUES["atletico"])
    armed = Assembler(worn, 200, clips=moves).frames()
    gear._art.cache_clear()
    gear._note.cache_clear()
    one, two = bare[1].hitbox, armed[1].hitbox
    assert one and two
    assert (two[3] - two[1]) > (one[3] - one[1]) + 40  # the box follows the whole spear
    assert armed[0].image.shape[0] > bare[0].image.shape[0]
