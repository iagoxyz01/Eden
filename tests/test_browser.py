"""One move at a time, as the phone page makes them."""

import json
from pathlib import Path

import numpy as np
import pytest

from spriteforge.browser import NeedsBody, Studio
from spriteforge.config import Settings
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt, read_colors
from spriteforge.engine import SpriteForge
from spriteforge.fighter import heads, kit
from spriteforge.fighter.gear import gear_of
from spriteforge.fighter.physique import physique_of, plain
from spriteforge.fighter.talents import told
from spriteforge.scenery.scene import find_place

ASKED = "velho mestre baixinho de kimono branco"


def _request():
    return GenerationRequest(task="fighter", prompt=ASKED, backend="kit", seed=1)


def _around_pivot(frame):
    """The picture with the feet in the middle, because the canvas fits the moves that were made."""
    room = np.zeros((1200, 1200, 4), np.uint8)
    x, y = (600 - int(c) for c in frame.pivot)
    h, w = frame.image.shape[:2]
    room[y:y + h, x:x + w] = frame.image
    return room


def test_one_move_is_drawn_as_in_the_whole_set(tmp_path):
    engine = SpriteForge(Settings(home=tmp_path))
    whole = engine.fighter_take(_request())
    first = engine.fighter_take(_request(), only=["fight_idle"])
    second = engine.fighter_take(_request(), only=["heavy_punch"], before=first.painted)
    assert first.moves == second.moves == whole.moves
    known = {f.name: f for f in whole.frames}
    for frame in (*first.frames, *second.frames):
        apart = np.abs(_around_pivot(known[frame.name]).astype(int) - _around_pivot(frame)).max(-1)
        assert (apart > 2).sum() < 5, frame.name  # another canvas rounds a few pixels differently


def test_the_sheet_holds_every_frame_and_names_the_moves(tmp_path):
    studio = Studio(tmp_path)
    text, sheet = studio.make(ASKED, ["fight_idle"])
    notes = json.loads(text)
    assert notes["size"] == [sheet.shape[1], sheet.shape[0]]
    assert notes["moves"][0] == {
        "name": "fight_idle", "usual": True, "label": "Guarda", "group": "Luta: movimento"}
    for f in notes["frames"]:
        cut = sheet[f["y"]:f["y"] + f["h"], f["x"]:f["x"] + f["w"], 3]
        assert cut[0].any() and cut[-1].any() and cut[:, 0].any() and cut[:, -1].any()
    with pytest.raises(ValueError, match="golpe desconhecido"):
        studio.make(ASKED, ["nada"])


def test_a_body_that_is_not_here_yet_is_asked_for(tmp_path, monkeypatch):
    folder = tmp_path / "kit"
    (folder / "baixinho").mkdir(parents=True)
    poses = (kit.FOLDER / "baixinho" / "poses.json").read_bytes()
    (folder / "baixinho" / "poses.json").write_bytes(poses)
    monkeypatch.setattr(kit, "FOLDER", folder)
    monkeypatch.setattr("spriteforge.browser.FOLDER", folder)
    with pytest.raises(NeedsBody) as missing:
        Studio(tmp_path / "home").make(ASKED, ["fight_idle"])
    assert missing.value.body == "baixinho"


def test_the_builder_offers_only_what_the_generator_reads():
    page = json.loads((Path(__file__).parent.parent / "mobile" / "options.json").read_text("utf-8"))
    groups = {g["id"]: g["options"] for g in page["groups"]}
    drawn = {p.name for p in kit.FOLDER.iterdir() if p.is_dir()}
    assert {b["id"] for b in groups["body"]} == drawn
    words = {b["id"]: b["words"] for b in groups["body"]}
    for body, asked in words.items():
        assert physique_of(asked).name == body
    for hair in groups["hair"]:
        for body in hair["bodies"]:
            assert heads.style_of(f"{words[body]}, {hair['words']}", body) == hair["id"]
    for option in groups["weapon"] + groups["more"]:
        assert gear_of(f"lutador, {option['words']}"), option["id"]
        design = design_from_prompt(f"lutador, {option['words']}")
        assert design.appearance.rig == "humanoid", option["id"]
    for power in groups["power"]:
        element = told(power["words"]).element
        assert element and element.name == power["id"]
    for style in groups["style"]:
        assert told(style["words"]).school, style["id"]
    for colour in page["colours"]:
        assert "cloth" in read_colors(f"roupa {colour['f']}")[0], colour["id"]
    for place in page["places"]:
        assert not place["words"] or find_place(plain(place["words"]))


def test_a_stooping_gorilla_fits_in_one_move(tmp_path):
    notes = json.loads(Studio(tmp_path).make("gorila", ["fight_idle"])[0])
    assert notes["body"] > max(f["h"] for f in notes["frames"])


def test_a_plain_wolf_stands_on_two_legs(tmp_path):
    take = SpriteForge(Settings(home=tmp_path)).fighter_take(
        GenerationRequest(task="fighter", prompt="lobo com machado", backend="kit", seed=1),
        only=["fight_idle"])
    assert take.spec.appearance.rig == "humanoid"
    assert any("lobo" in line.lower() for line in take.warnings)


def test_a_hunter_of_wolves_is_a_person(tmp_path):
    take = SpriteForge(Settings(home=tmp_path)).fighter_take(
        GenerationRequest(task="fighter", prompt="caçador de lobos com espada", backend="kit", seed=1),
        only=["fight_idle"])
    assert not any("lobo" in line.lower() for line in take.warnings)
