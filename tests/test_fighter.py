"""The painted fighter, with a stand-in for the image model that returns its guide untouched."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image, ImageDraw

from spriteforge.backends import registry
from spriteforge.backends.base import BackendRequest, GenerationBackend
from spriteforge.config import Settings
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.genres import get_genre
from spriteforge.domain.looks import jeans
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.domain.prompt import design_from_prompt, read_colors
from spriteforge.engine import SpriteForge
from spriteforge.fighter import (
    arms,
    backpack,
    bandage,
    clips,
    clothes,
    follow,
    footwear,
    gaze,
    gear,
    headgear,
    heads,
    hide,
    jewels,
    kit,
    marks,
    outfit,
    pairs,
    rags,
    ribbon,
    shorts,
    skirt,
)
from spriteforge.fighter.armour import chest_frame
from spriteforge.fighter.assemble import MADE_OF, Assembler, Drawing
from spriteforge.fighter.elements import icon, impact
from spriteforge.fighter.gear import GEAR, gear_of
from spriteforge.fighter.hybrid import (
    PARTS,
    _capsules,
    _spot,
    graft,
    largest,
    near_side,
    part_map,
    parts_of,
    turned_head,
    without_arms,
)
from spriteforge.fighter.keyposes import KEY_POSES, SHEETS, STAND_INS, WORDS, joints_of
from spriteforge.fighter.masks import closed
from spriteforge.fighter.matte import cut_out
from spriteforge.fighter.painter import colour_name
from spriteforge.fighter.physique import PHYSIQUES, physique_of, stand_in, stature_of
from spriteforge.fighter.puppet import Layer, Puppet, _before_back, _drawn_back, _from_line, _leaning
from spriteforge.fighter.talents import (
    _MOVES,
    ELEMENTS,
    SCHOOLS,
    Element,
    Talents,
    known_moves,
    talents_of,
)
from spriteforge.fighter.torso import bare
from spriteforge.packing.atlas import SpriteFrame
from spriteforge.packing.exporters import playtest
from spriteforge.pixel.color import parse_hex
from spriteforge.storage.images import read_image
from spriteforge.validation import defects
from spriteforge.validation.defects import loose_share, pieces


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
    assert {f.animation for f in meta.frames} == set(clips.moves_of("atletico"))
    active = [f for f in meta.frames if f.phase == "active"]
    assert active and all(f.hitbox for f in active)
    punch = next(f for f in active if f.animation == "heavy_punch")
    assert punch.hitbox and punch.hitbox[2] > punch.pivot[0] + 80  # it reaches forward
    idle = read_image(Path(result.directory) / "frames" / "fight_idle_E_00.png")
    rows = np.nonzero((idle[..., 3] > 128).any(1))[0]
    assert abs(rows.max() + 1 - meta.frames[0].pivot[1]) <= 2  # the soles stand on the pivot
    page = forge.playtest([result.asset_id])
    assert "data:image/webp" in page
    data = json.loads(page.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    city = next(a for a in data["arenas"] if a["title"] == "Cidade com chuva")
    assert 0.6 < city["ground"] < 0.95 and city["layers"][-1]["tiled"]  # the rain falls in a loop
    assert all(layer["image"] in data["images"] for a in data["arenas"] for layer in a["layers"])


def test_import_package(forge: SpriteForge, tmp_path: Path, knight: str) -> None:
    import io
    import zipfile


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
    assert gear_of("lutadora com rabo de cavalo") == [] and gear_of("girl with a pony tail") == []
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


COLOURS = {
    "skin": "#e8b48c", "hair": "#2a2230", "cloth": "#b3262e", "belt": "#222222", "wraps": "#eeeeee",
    "cape": "#d9a520", "leather": "#444422", "pants": "#333366", "outline": "#111111",
    "glow": "#3fa9ff"}


@pytest.fixture(scope="module")
def athlete() -> dict[str, Drawing]:
    return kit.paint(COLOURS, "atletico", {})


@pytest.mark.parametrize("body", ["atletico", "gigante", "gorila"])
def test_the_fist_points_where_the_arm_does(body: str) -> None:
    puppet = Puppet(kit.paint(COLOURS, body, {}), PHYSIQUES[body])
    wrist = np.array([200.0, 200.0])
    for angle in (0, 60, 90, 180, -90):
        layer, _ = puppet.hand(wrist, angle)
        y, x = np.nonzero(layer.pixels[..., 3] > 128)
        way = np.array([np.cos(np.radians(angle)), -np.sin(np.radians(angle))])
        ahead = (x + layer.x - wrist[0]) * way[0] + (y + layer.y - wrist[1]) * way[1]
        assert ahead.max() > 2 * -ahead.min(), angle


@pytest.mark.parametrize("weapon", sorted(arms.STYLES))
def test_weapon_stays_in_the_hand(
    athlete: dict[str, Drawing], weapon: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown = ("fight_idle", "heavy_punch", "victory")
    moves = arms.armed_moves(weapon, clips.FIGHT_CLIPS)
    assert set(moves) >= {*arms.STYLES[weapon].clips(), *arms.STYLES[weapon].extras}
    monkeypatch.setattr(gear, "armed_moves", lambda *_: {n: moves[n] for n in shown})
    drawings, worn = gear.dress(athlete, moves, [weapon], PHYSIQUES["atletico"])
    for name in shown:
        for step in worn[name].steps:
            joints = drawings[step.pose].joints
            tip, wrist, elbow = (joints[k][:2] for k in ("blade_r", *(
                f"{part}_{near_side(joints)}" for part in ("wrist", "elbow"))))
            length = float(np.hypot(*(tip - wrist)))
            assert 0.15 < length < 1.4, (name, step.pose)
            assert float(np.hypot(*(wrist - elbow))) > 0.05


def test_weapon_makes_the_hit_longer(
    athlete: dict[str, Drawing], monkeypatch: pytest.MonkeyPatch,
) -> None:
    who, moves = PHYSIQUES["atletico"], {"heavy_punch": clips.FIGHT_CLIPS["heavy_punch"]}
    long = {"heavy_punch": arms.armed_moves("lanca", moves)["heavy_punch"]}
    monkeypatch.setattr(gear, "armed_moves", lambda *_: long)
    bare = Assembler(athlete, 200, clips=moves).frames()
    drawings, worn = gear.dress(athlete, moves, ["lanca"], who)
    armed = Assembler(drawings, 200, clips=worn).frames()

    def reach(frames: list[SpriteFrame]) -> int:
        return max(f.hitbox[2] - f.pivot[0] for f in frames if f.hitbox)

    assert reach(armed) > reach(bare) + 30


def test_every_body_has_its_own_moves() -> None:
    sets = {body: set(clips.moves_of(body)) for body in PHYSIQUES}
    assert all(set(clips.FIGHT_CLIPS) <= found for found in sets.values())
    own = {body: frozenset(found - set(clips.FIGHT_CLIPS)) for body, found in sets.items()}
    assert min(len(found) for found in own.values()) >= 8
    for body in PHYSIQUES:
        for school in (None, *SCHOOLS.values()):
            taught = (school.moves, school.instead) if school else ()
            found = clips.moves_of(body, *taught)
            drawn = [clip.steps for name, clip in found.items() if name in clips.EXTRA_CLIPS or (
                school and name in school.instead)]
            assert all(drawn.count(steps) == 1 for steps in drawn), body
    assert len(set(own.values())) >= 6
    for style in arms.STYLES.values():
        assert set(style.extras) <= set(arms.EXTRA_ARMED) <= set(playtest.OWN_MOVES)
    assert set(clips.EXTRA_CLIPS) <= set(playtest.OWN_MOVES)


def test_fluid_moves_keep_their_rhythm() -> None:
    for name, clip in clips.FIGHT_CLIPS.items():
        smooth = clips.fluid(clip)
        assert len(smooth.steps) >= len(clip.steps)
        whole, now = (sum(s.ms for s in c.steps) for c in (clip, smooth))
        assert abs(now - whole) <= 0.15 * whole + 60, name
        assert ("active" in [s.phase for s in smooth.steps]) == bool(clip.strike)


def test_between_two_poses_the_limbs_keep_their_length(athlete: dict[str, Drawing]) -> None:
    puppet = Puppet(athlete, PHYSIQUES["atletico"], {})
    half = puppet.between("idle", "jab", 0.5)
    for a, b in (("shoulder_r", "elbow_r"), ("knee_l", "ankle_l")):
        first, second = (float(np.linalg.norm(athlete[p].joints[a] - athlete[p].joints[b]))
                         for p in ("idle", "jab"))
        found = float(np.linalg.norm(half[a] - half[b]))
        assert min(first, second) * 0.9 <= found <= max(first, second) * 1.1
    made = puppet.draw(clips.Step("idle", 30, into="jab", share=0.5))
    solid, before = ((d.image[..., 3] > 128).sum() / d.scale ** 2 for d in (made, athlete["idle"]))
    assert 0.8 < solid / before < 1.25  # nothing tears off or smears



def test_no_arm_floats_beside_the_body() -> None:
    body = PHYSIQUES["feminino"]
    puppet = Puppet(kit.paint(COLOURS, "feminino", {}), body)
    for name in ("axe_kick", "air_kick", "knee_strike"):
        for step in clips.fluid(clips.FIGHT_CLIPS[name]).steps:
            solid = puppet.draw(step).image[..., 3] > 128
            assert (solid & largest(solid)).sum() > 0.985 * solid.sum(), (name, step)


def test_trousers_have_their_own_colour() -> None:
    plain, dyed = (kit.paint(COLOURS, "atletico", {}, legs)["idle"] for legs in (None, "#2040c0"))
    changed = (plain.image != dyed.image).any(-1)
    ground, scale = plain.ground[1], plain.scale
    belt = round(ground - (plain.joints["hip_r"][1] + 0.08) * scale)
    assert changed[belt:].any() and not changed[:belt].any()


def test_lower_arms_fight_too() -> None:
    puppet = Puppet(kit.paint(COLOURS, "gigante", {}), PHYSIQUES["gigante"], {})
    two, four, moving = (puppet.draw(step, None, extra).image for step, extra in (
        (clips.Step("guard", 40), False), (clips.Step("guard", 40), True),
        (clips.Step("guard", 40, into="jab", share=0.6), True)))
    assert (four[..., 3] > 128).sum() > 1.03 * (two[..., 3] > 128).sum()
    assert moving.any()
    assert pairs.lower_pair(clips.Step("jab", 40), False).first
    assert pairs.lower_pair(clips.Step("jab", 40, hold=arms.STYLES["espada"].stance), True).first is None


def test_a_missing_pose_has_a_stand_in(athlete: dict[str, Drawing]) -> None:
    old = {k: d for k, d in athlete.items() if k not in STAND_INS}
    assert set(STAND_INS) <= set(KEY_POSES) and not set(STAND_INS.values()) & set(STAND_INS)
    moves = {n: clips.EXTRA_CLIPS[n] for n in ("roundhouse", "power_slam", "elbow_strike")}
    drawings, worn = gear.dress(old, moves, [], PHYSIQUES["atletico"])
    assert {s.pose for c in worn.values() for s in c.steps} <= set(drawings)


def test_talents_come_from_the_text() -> None:
    card = ("Estilo de luta: muay thai; Poderes: controle da água, regeneração; "
            "Golpes: Lança Glacial (projétil), Joelhada do Tigre, Dança estranha")
    found = talents_of(card)
    assert found.school and found.school.name == "muay_thai"
    assert found.element and found.element.name == "agua"
    assert found.names == {"special_projectile": "Lança Glacial", "flying_knee": "Joelhada do Tigre"}
    assert found.unknown == ("Dança estranha",)  # it says so instead of making something up
    assert talents_of("mulher de olhos de fogo e cabelo azul").element is None
    assert talents_of("lutador de karate, faixa preta, pele clara") == Talents()
    for name, element in ELEMENTS.items():
        assert talents_of(f"guerreiro com poder de {element.label.lower()}").element == element, name


def test_every_named_move_is_drawn() -> None:
    known = known_moves()
    assert {clip for _, found in _MOVES for clip in found} <= known
    for school in SCHOOLS.values():
        assert {*school.moves, *school.instead, *school.instead.values()} <= known, school.name
        for body in ("atletico", "gorila"):
            moves = clips.moves_of(body, school.moves, school.instead)
            assert set(clips.FIGHT_CLIPS) <= set(moves) and len(moves) >= len(clips.FIGHT_CLIPS) + 8
            taught = clips.moves_of(body, also=school.moves)
            shown = [clip.steps for clip in moves.values()]
            assert all(taught[name].steps in shown for name in school.moves)
    assert "bite" in clips.moves_of("atletico", also=["bite"])


@pytest.mark.parametrize("element", list(ELEMENTS.values()), ids=lambda e: e.name)
def test_an_element_wraps_the_strong_blows(athlete: dict[str, Drawing], element: Element) -> None:
    moves = {n: clips.FIGHT_CLIPS[n] for n in ("light_punch", "heavy_punch")}
    frames = Assembler(athlete, 160, clips=moves, element=element).frames()
    kinds = {n: {e.kind for f in frames if f.animation == n for e in f.effects} for n in moves}
    assert "element" in kinds["heavy_punch"] and "element" not in kinds["light_punch"]
    for f in frames:  # the element never touches the pixels of the body, nor the edge of the frame
        for e in f.effects:
            assert e.image[..., 3].any()
            assert e.x >= 0 and e.y >= 0
            assert e.x + e.image.shape[1] <= f.image.shape[1]
            assert e.y + e.image.shape[0] <= f.image.shape[0]
    assert icon(element, 96).shape == impact(element, 96, 0.5).shape == (96, 96, 4)


def test_defects_are_found_and_crumbs_swept() -> None:
    def frame(*spots: tuple[int, int, int, int, str]) -> np.ndarray:
        image = Image.new("RGBA", (240, 300))
        for *box, colour in spots:
            image.paste(colour, tuple(box))
        return np.asarray(image).copy()

    body = (80, 40, 160, 280, "#d08040")
    crumb = (20, 60, 29, 69, "#d08040")
    clean = frame(body)
    assert (defects.sweep_crumbs(frame(body, crumb)) == clean).all()
    torn = frame(body, (10, 60, 50, 110, "#d08040"))
    assert (defects.sweep_crumbs(torn) == torn).all()  # large: a person has to look
    stained = frame(body, (90, 60, 130, 100, "#20c040"))
    small = frame((100, 120, 140, 280, "#d08040"))
    clip = [clean] * 12 + [torn, clean, stained, clean, small, clean]
    found = defects.find_defects({"idle": [(str(i), image) for i, image in enumerate(clip)]})
    assert {(d.frame, d.kind) for d in found} == {("12", "loose"), ("14", "colour"), ("16", "pop")}
    held = {"0": [(120.0, 100.0), (170.0, 100.0)], "1": [(120.0, 100.0), (215.0, 100.0)]}
    found = defects.find_defects({"idle": [("0", clean), ("1", clean)]}, held)
    assert [(d.frame, d.kind) for d in found] == [("1", "limb")]


def test_pieces_are_labelled_like_a_flood_fill() -> None:
    mask = np.array([[1, 0, 1, 0, 1], [1, 0, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 1, 0]], bool)
    marks, sizes = defects.pieces(mask)
    assert sorted(sizes.tolist()) == [1, 8]
    assert (marks > 0).tolist() == mask.tolist() and marks[3, 3] == marks[0, 0] != marks[0, 4]


def test_a_bad_frame_takes_the_nearest_good_drawing(
    forge: SpriteForge, monkeypatch: pytest.MonkeyPatch
) -> None:
    punch = {"heavy_punch": clips.moves_of("atletico")["heavy_punch"]}
    monkeypatch.setattr("spriteforge.engine.moves_of", lambda *_: punch)
    made = forge.generate(GenerationRequest(task="fighter", prompt="lutador", seed=3, backend="kit"))
    names = [f.name for f in made.metadata.frames]
    healed = forge.regenerate(made.asset_id, [names[3]])
    before, after = ([read_image(Path(r.directory) / "frames" / f"{n}.png") for n in names]
                     for r in (made, healed))
    assert healed.metadata.parent_asset == made.asset_id
    assert not (after[3] == before[3]).all()
    assert (after[3] == before[2]).all() or (after[3] == before[4]).all()
    assert all((a == b).all() for i, (a, b) in enumerate(zip(before, after, strict=True)) if i != 3)
    assert [f.duration_ms for f in healed.metadata.frames] == [
        f.duration_ms for f in made.metadata.frames]
    with pytest.raises(ValueError, match="todos os quadros"):
        forge.regenerate(made.asset_id, names)


def test_far_arm_of_a_hybrid_is_not_cut_off() -> None:
    lion, reptile, ape = (kit._load(n, {})["chamber_2"] for n in ("leao", "crocodilo", "gorila"))
    made = graft(lion, PHYSIQUES["leao"], {
        "arm_far": (reptile, PHYSIQUES["crocodilo"]), "arm_near": (ape, PHYSIQUES["gorila"])})
    assert loose_share(made.image) < 0.01


@pytest.mark.parametrize("body, weapon", [("atletico", None), ("gorila", None), ("gigante", "machado")])
def test_supreme_chains_the_own_attacks(body: str, weapon: str | None) -> None:
    moves = clips.moves_of(body)
    if weapon:
        moves = arms.armed_moves(weapon, moves)
    supreme, last = moves["super_combo"], moves["heavy_punch"]
    hits = [s for s in supreme.steps if s.phase == "active"]
    assert len({s.strike for s in hits}) >= 2  # fists or a blade, and feet
    assert [s.pose for s in hits][-1] == [s.pose for s in last.steps if s.phase == "active"][-1]
    assert hits[-1].aura and not hits[0].aura
    assert supreme.steps[-1].phase == "recovery"


def test_transformation_burns_around_the_body() -> None:
    from spriteforge.fighter import gear, kit
    from spriteforge.fighter.assemble import Assembler

    who = PHYSIQUES["atletico"]
    moves = {n: clips.FIGHT_CLIPS[n] for n in ("transform", "defeat", "thrown")}
    colours = {"skin": "#f0c8a0", "hair": "#e8e8f0", "cloth": "#27406e", "cape": "#e07a20"}
    drawings, moves = gear.dress(kit.paint(colours), moves, [], who)
    frames = Assembler(drawings, 160, clips=moves).frames()
    kinds = {n: [e.kind for f in frames if f.animation == n for e in f.effects] for n in moves}
    assert kinds["transform"].count("aura") > 12 and "flash" in kinds["transform"]
    assert not kinds["defeat"] and not kinds["thrown"]


@pytest.mark.parametrize("body", sorted(p.name for p in kit.FOLDER.iterdir() if p.is_dir()))
def test_every_joint_lies_on_its_drawing(body: str) -> None:
    lost = []
    for pose, note in json.loads((kit.FOLDER / body / "poses.json").read_text("utf-8")).items():
        with Image.open(kit.FOLDER / body / f"{pose}.webp") as image:
            alpha = np.asarray(image.convert("RGBA"))[..., 3]
        (left, low), scale = note["ground"], note["scale"]
        reach = round(0.05 * scale)
        for joint, (x, y, *_) in note["joints"].items():
            if joint.startswith(("wrist", "elbow", "knee", "ankle")):
                at, down = round(left + x * scale), round(low - y * scale)
                near = alpha[max(0, down - reach):max(0, down + reach + 1),
                             max(0, at - reach):max(0, at + reach + 1)]
                lost += [] if near.size and near.max() > 128 else [f"{pose}: {joint}"]
    assert not lost


def test_a_lifted_knee_wears_the_trousers() -> None:
    materials = {"skin": "#f0c8a0", "hair": "#e8e8f0", "cloth": "#c03030", "cape": "#e0c020"}
    for body in ("atletico", "feminino", "gigante"):
        for name, drawing in kit.paint(materials, body, trousers="#2050c0").items():
            if name not in ("thai_knee", "tuck", "high_kick", "rise", "box_dip"):
                continue
            for side in "rl":
                (hx, hy, _), (kx, ky, _) = drawing.joints[f"hip_{side}"], drawing.joints[f"knee_{side}"]
                x = round(drawing.ground[0] + (hx + 2 * kx) / 3 * drawing.scale)
                y = round(drawing.ground[1] - (hy + 2 * ky) / 3 * drawing.scale)
                if drawing.stuff[y, x] == kit.MADE_OF.index("cloth"):
                    red, _, blue, _ = drawing.image[y, x].astype(int)
                    assert blue >= red, (body, name, side)


def test_a_text_chooses_the_haircut() -> None:
    assert {"careca", "moicano", "longo", "coque"} <= set(heads.styles("atletico"))
    for text, style in (("lutador careca de faixa preta", "careca"), ("punk de rua", "moicano"),
                        ("cabelo branco comprido", "longo"), ("samurai com katana", "coque"),
                        ("lutador de roupa azul", None)):
        assert heads.chosen("atletico", text) == style, text
    assert heads.chosen("atletico", "careca", "own") is None
    with pytest.raises(ValueError, match="cabeça"):
        heads.chosen("atletico", "", "peruca")


def test_the_short_man_has_a_neck_under_every_head_without_his_beard() -> None:
    assert {"careca", "moicano", "longo", "ninja", "afro"} <= set(heads.styles("baixinho"))
    assert heads.chosen("baixinho", "anão careca barbudo") is None  # painted that way
    assert marks.asked("anão de moicano com barba", "baixinho", "moicano") == ["barba"]
    assert marks.asked("anão com barba", "baixinho") == []
    for pose, drawing in kit.paint(COLOURS, "baixinho", poses=["idle", "jab", "sweep", "tuck", "win"],
                                   head="careca").items():
        at, k = drawing.joints, drawing.scale
        ear = np.mean([at[e][:2] for e in ("ear_r", "ear_l") if e in at], axis=0)
        under = (ear * 0.72 + at["nose"][:2] * 0.28) * 0.6 + at["neck"][:2] * 0.4
        x, y = round(drawing.ground[0] + under[0] * k), round(drawing.ground[1] - under[1] * k)
        assert drawing.image[y, x, 3] > 200, pose


def test_black_power_and_dreads_fit_every_person_that_has_them() -> None:
    hair = kit.MADE_OF.index("hair")
    colours = {"skin": "#e0a070", "hair": "#30a040", "cloth": "#f0f0f4", "cape": "#b02030"}
    for body, text in (("pesado", "lutador gordo"), ("alto", "lutador magro"), ("feminino", "lutadora")):
        for style, words in (("afro", "de black power"), ("dreads", "de dreads")):
            assert heads.chosen(body, f"{text} {words}") == style
            worn = kit.paint(colours, body, poses=["idle"], head=style)["idle"]
            green = worn.image[(worn.stuff == hair) & (worn.limbs == 1)][:, :3].astype(int)
            assert len(green) > 1500 and (green[:, 1] > green[:, 0]).mean() > 0.6, (body, style)


def test_white_cloth_has_light_shadows_and_dark_lines() -> None:
    light = {}
    for name, colour in (("white", "#f0f0f4"), ("navy", "#203060")):
        worn = kit.paint({"skin": "#e0a070", "hair": "#302018", "cloth": colour, "cape": "#202024"},
                         "alto", poses=["walk1"])["walk1"]
        cloth = worn.image[(worn.stuff == kit.MADE_OF.index("cloth")) & (worn.image[..., 3] > 200)]
        light[name] = cloth[:, :3].max(-1).astype(float) / int(colour[-2:], 16)
    assert np.quantile(light["white"], 0.1) > 0.55 > np.quantile(light["navy"], 0.1)
    assert light["white"].min() < 0.35


def test_a_woman_has_as_many_haircuts_as_a_man() -> None:
    assert {"curto", "coque", "careca", "moicano", "afro", "ninja", "kasa", "bandana"} <= set(
        heads.styles("feminino"))
    for text, style in (("lutadora careca", "careca"), ("ninja mulher", "ninja"),
                        ("lutadora de cabelo curto", "curto"), ("lutadora de chapéu de palha", "kasa")):
        assert heads.chosen("feminino", text) == style, text
    colours = {"skin": "#e0a070", "hair": "#30a040", "cloth": "#f0f0f4", "cape": "#b02030"}
    hair, belt = (kit.MADE_OF.index(k) for k in ("hair", "belt"))
    worn = {style: kit.paint(colours, "feminino", poses=["idle"], head=style)["idle"]
            for style in ("careca", "afro", "bandana")}
    amount = {style: int((drawing.stuff == hair).sum()) for style, drawing in worn.items()}
    assert amount["careca"] < 0.1 * amount["bandana"] < 0.1 * amount["afro"]
    band = (worn["bandana"].stuff == belt) & (worn["bandana"].limbs == 1)
    red, green, _ = np.median(worn["bandana"].image[band][:, :3], axis=0)
    assert band.sum() > 200 and red > 2 * green  # the band takes the colour of the belt


def test_another_head_leaves_the_body_alone() -> None:
    colours = {"skin": "#f0c8a0", "hair": "#c02020", "cloth": "#2040c0", "cape": "#e0c020"}
    poses = ["idle", "guard", "spin_3", "hit_low", "fall_2"]
    before = kit.paint(colours, poses=poses)
    after = kit.paint(colours, poses=poses, head="careca")
    hair = kit.MADE_OF.index("hair")
    for pose, old in before.items():
        new = after[pose]
        assert old.stuff is not None and new.stuff is not None
        assert (new.stuff == hair).sum() < 0.05 * (old.stuff == hair).sum(), pose
        assert all((new.joints[k] == old.joints[k]).all() for k in old.joints)
        for part in (3, 4):  # arms may only gain what hair was covering
            left, had = (((d.limbs == part) & (d.image[..., 3] > 128)).sum() for d in (new, old))
            assert left >= 0.9 * had, pose


def test_a_foot_at_the_chin_leaves_the_jaw_alone() -> None:
    """The jaw of the dragon touches the foot of its high kick, and must not stretch after it."""
    dragon = PHYSIQUES["dragao"]
    bent = Puppet(kit.paint(COLOURS, "dragao"), dragon)
    kick = bent.drawings["high_kick"]
    legs, face = ((kick.limbs == part) & (kick.image[..., 3] > 128) for part in (4, 1))
    made = bent.bend("high_kick", bent.between("chamber_2", "high_kick", 0.6))
    solid = made.image[..., 3] > 128
    assert largest(solid).sum() > 0.995 * solid.sum()  # the foot is not there twice
    # between the jaw and the foot there is air again
    tip = np.nonzero(face)[1].max()
    low = np.nonzero(face[:, tip])[0].max()
    x = round(tip - kick.ground[0] + made.ground[0]) + 6
    y = round(low - kick.ground[1] + made.ground[1])
    assert legs[low - 5:low + 5, tip + 6].any() and not solid[y - 5:y + 5, x].any()


def test_a_hat_is_whole_behind_a_raised_arm() -> None:
    """Soles that miss the floor move the ground, and the head behind the arm must not move with it."""
    drawings = kit.paint(COLOURS, "atletico", poses=["idle", "upper_2", "dragon"], head="kasa")
    painted = Puppet(drawings, PHYSIQUES["atletico"])
    standing = Puppet({k: d.settled(False) for k, d in drawings.items()}, PHYSIQUES["atletico"])
    for pose in ("upper_2", "dragon"):
        assert (standing.pieces(pose).body == painted.pieces(pose).body).all(), pose


def test_the_wings_of_a_demon_are_of_its_hide() -> None:
    demon = kit.paint(COLOURS, "demonio", poses=["idle"])["idle"]
    names, moves = ["asa_dragao"], {"fight_idle": clips.Clip([clips.Step("idle", 100)])}
    for tint, purple in (("#6030a0", True), (None, False)):
        drawings, _ = gear.dress({"idle": demon}, moves, names, PHYSIQUES["demonio"], tint=tint)
        wing = next(iter(drawings.values()))
        x = round(wing.ground[0]) - round(0.3 * wing.scale)  # behind the back there is nothing but wing
        part = wing.image[: round(wing.ground[1] - 0.6 * wing.scale), :x]
        red, _, blue = np.median(part[part[..., 3] > 200][:, :3], axis=0)
        assert (blue > red) == purple


def test_no_fist_floats_beside_its_forearm() -> None:
    """The arm of another pose can be drawn shorter than the arm it stands in for."""
    moves = {name: clips.moves_of("feminino")[name] for name in ("block_air", "high_knee")}
    drawings = kit.paint({"skin": "#e0b088", "hair": "#302028", "cloth": "#3050a0", "pants": "#27478a",
                          "cape": "#a02030", "gloves": "#dee8f0"}, "feminino")
    drawn, worn = gear.dress(drawings, moves, [], PHYSIQUES["feminino"])
    for name, move in worn.items():
        for step in move.steps:
            assert loose_share(drawn[step.pose].image) < 0.005, (name, step.pose)


def test_a_mane_is_whole_when_the_raised_arm_moves_away() -> None:
    drawings, lion = kit.paint(COLOURS, "leao", {}), PHYSIQUES["leao"]
    win = drawings["win"]
    size = (win.image.shape[1], win.image.shape[0])
    head = turned_head(drawings["idle"], lion, win.joints, win.ground, win.scale, size)
    assert head is not None
    solid = head[..., 3] > 200
    assert (part_map(win, lion)[solid] == 1).mean() < 0.6  # the arm hides much of it in the drawing
    assert (Puppet(drawings, lion).pieces("win").body[solid][:, 3] > 128).mean() > 0.97


def test_a_crocodile_arm_on_a_lion_goes_on_behind_the_snout_it_had() -> None:
    lion, croc = (kit.paint(COLOURS, b, {})["grap_lift"] for b in ("leao", "crocodilo"))
    mixed = graft(lion, PHYSIQUES["leao"], {"arm_far": (croc, PHYSIQUES["crocodilo"])})
    assert loose_share(mixed.image) < 0.005


def test_sampling_at_the_very_edge_stays_inside() -> None:
    from spriteforge.fighter.puppet import sample

    art = np.full((300, 400, 4), 255, np.uint8)
    edge = np.nextafter(np.float32([400, 300]), np.float32(0))
    pixel = sample(art, edge[:1], edge[1:])
    assert pixel.shape == (1, 4) and pixel.max() < 1


@pytest.mark.parametrize(("asked", "found"), [
    ("ninja com duas adagas", ["adagas"]), ("ninja com adaga", ["adaga"]), ("samurai", ["katana"]),
    ("viking com clava", ["clava"]), ("samurai com lança", ["lanca"]),
    ("samurai com duas katanas", ["katanas"]), ("guerreiro com 2 espadas", ["espadas"]),
    ("cavaleiro com espada", ["espada"]), ("knight with twin swords", ["espadas"]),
])
def test_a_pair_of_blades_is_read_from_the_text(asked: str, found: list[str]) -> None:
    assert gear.gear_of(asked) == found


def test_a_pair_shows_a_blade_in_each_hand(
    athlete: dict[str, Drawing], monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown = ("fight_idle", "heavy_punch", "medium_kick")
    drawn: list[tuple[tuple[float, float], float]] = []
    blade = gear._blade

    def count(what: gear.Gear, at: tuple[float, float], angle: float, scale: float) -> gear.Layer:
        drawn.append((at, scale))
        return blade(what, at, angle, scale)

    monkeypatch.setattr(gear, "_blade", count)
    monkeypatch.setattr(gear, "spread", lambda work, jobs: [work(j) for j in jobs])
    for name, hands in (("adaga", 1), ("adagas", 2)):
        moves = arms.armed_moves(name, clips.FIGHT_CLIPS)
        monkeypatch.setattr(gear, "armed_moves", lambda *_, m=moves: {n: m[n] for n in shown})
        drawn.clear()
        drawings, _ = gear.dress(athlete, moves, [name], PHYSIQUES["atletico"])
        assert len(drawn) == hands * len(drawings)
        if hands == 2:
            for (one, scale), (other, _) in zip(drawn[::2], drawn[1::2], strict=True):
                assert np.hypot(one[0] - other[0], one[1] - other[1]) > 0.05 * scale


@pytest.mark.parametrize("text, pieces", [
    ("boxeador de luvas vermelhas", {"gloves": "#c23b3b"}),
    ("super-heroína de traje colado azul, faixa branca",
     {"gloves": "#e4e4ea", "sleeves": "#3a68c4", "shoes": "#e4e4ea"}),
    ("lutador mexicano mascarado de máscara dourada", {"mask": "#e0ac35"}),
    ("mulher de manga comprida verde e botas pretas", {"sleeves": "#3f9a4a", "shoes": "#34323f"}),
    ("lutadora com máscara nos olhos preta", {"eyemask": "#34323f"}),
    ("lutador sem luvas", {}), ("samurai com katana", {}),
])
def test_clothes_come_from_the_words(text, pieces):
    materials = design_from_prompt(text, 1).appearance.materials
    assert clothes.pieces_of(text, materials, read_colors(text)[0]) == pieces


def test_what_cannot_be_drawn_is_told():
    assert clothes.not_drawn("rei de capa vermelha e tornozeleira") == ["tornozeleiras"]
    assert clothes.not_drawn("rei de capa vermelha e brincos") == []
    assert clothes.not_drawn("lutador de quimono azul") == []


@pytest.mark.parametrize("body", ["atletico", "feminino", "gigante"])
def test_gloves_and_sleeves_cover_the_whole_arm_and_nothing_else(body):
    poses = ["idle", "fierce_3", "high_kick", "upper_2"]
    before = kit.paint(COLOURS, body, poses=poses)
    after = clothes.wear(before, {"gloves": "#00ff00", "sleeves": "#0000ff"})
    for pose in poses:
        old, new = before[pose], after[pose]
        changed = (old.image != new.image).any(-1)
        skin = old.stuff == MADE_OF.index("skin")
        arms = np.isin(old.limbs, [2, 3])
        assert (new.image[..., 3] == old.image[..., 3]).all()
        assert changed[skin & arms & (old.image[..., 3] > 0)].mean() > 0.97, pose
        assert not changed[np.isin(old.limbs, [1, 4]) & skin].any(), pose
        rgb = new.image[skin & arms][:, :3].astype(int)
        green = (rgb[:, 1] > rgb[:, 2] + 30).mean()
        assert 0.05 < green < 0.7, (pose, green)  # a hand, not half of the arm


def test_a_demon_has_no_feathers():
    assert gear.gear_of("demônio vermelho com asas") == ["asa_dragao"]
    assert gear.gear_of("anjo com asas") == ["asa_anjo"]


def test_a_mixed_body_keeps_its_sash_and_both_feet():
    parts = {"arm_near": "gorila", "arm_far": "crocodilo"}
    poses = ["upper_1", "win", "fall_2", "fall_3"]
    lion, mixed = (kit.paint(COLOURS, "leao", p, poses=poses) for p in ({}, parts))
    for pose in poses:
        whole, new = lion[pose], mixed[pose]
        dx, dy = (round(new.ground[i] - whole.ground[i]) for i in (0, 1))
        here = np.isin(whole.limbs, [4]) & (whole.image[..., 3] > 200)
        there = np.zeros(here.shape, bool)
        ys, xs = np.nonzero(here)
        there[ys, xs] = (new.image[ys + dy, xs + dx, :3].astype(int)
                         - whole.image[ys, xs, :3] < 40).all(-1) & (new.image[ys + dy, xs + dx, 3] > 128)
        behind = np.isin(new.limbs[ys + dy, xs + dx], [2, 3])  # an arm may hang before the legs
        assert there[ys, xs][~behind].mean() > 0.97, pose


def test_a_mask_is_trimmed_around_the_eye_in_every_pose():
    poses = ["idle", "fierce_3", "high_kick", "spin_3", "hit_high"]
    bald = {p: d for p, d in kit.paint(COLOURS, poses=poses, head="careca").items() if p in poses}
    for pose, drawing in clothes.wear(bald, {"mask": "#0000ff"}, trim="#00ff00").items():
        face = (drawing.stuff == MADE_OF.index("skin")) & (drawing.limbs == 1)
        rgb = drawing.image[face][:, :3].astype(int)
        green = (rgb[:, 1] > rgb[:, 2] + 40).mean()
        assert 0.03 < green < 0.25, (pose, green)
        assert (rgb[:, 0] < 170).mean() > 0.97, pose  # no bare skin is left


@pytest.mark.parametrize("text, pieces", [
    ("demônio de chifres", ["chifres"]), ("elfa de cabelo verde", ["orelhas"]),
    ("rei de barba branca", ["coroa"]), ("lutador de óculos", ["oculos"]), ("pirata", ["tapa_olho"]),
    ("rei sem coroa", []), ("lutador sem óculos", []), ("lutadora de azul", []),
])
def test_what_sits_on_a_head_comes_from_the_words(text, pieces):
    assert headgear.gear_of(text) == pieces


@pytest.mark.parametrize("body", ["atletico", "feminino", "gigante"])
def test_glasses_cover_the_eye_in_every_pose(body):
    poses = ["idle", "high_kick", "upper_2", "spin_3", "hit_high", "tuck"]
    before = {p: d for p, d in kit.paint(COLOURS, body, poses=poses).items() if p in poses}
    after = headgear.wear(before, ["oculos"], COLOURS, body)
    for pose in poses:
        eye, _ = headgear.eye_of(before[pose], body, pose)
        new = after[pose]
        x, y = round(new.ground[0] + eye[0] * new.scale), round(new.ground[1] - eye[1] * new.scale)
        patch = new.image[y - 2: y + 3, x - 2: x + 3, :3].astype(int)
        assert patch.mean() < 140 and np.median(patch[..., 2] - patch[..., 0]) > 0, pose
        assert new.image.shape[0] >= before[pose].image.shape[0], pose


@pytest.mark.parametrize(("text", "pieces"), [
    ("cowboy pistoleiro de colete vermelho", ["chapeu"]), ("detetive de chapéu preto", ["chapeu"]),
    ("samurai de chapéu de palha", []), ("bruxa de chapéu preto", ["chapeu_mago"]),
    ("mago sem chapéu", []), ("lutador de boné azul", ["bone"]), ("cowboy sem chapéu", [])])
def test_hats_come_from_the_text(text, pieces):
    assert headgear.gear_of(text) == pieces


@pytest.mark.parametrize("name", ["chapeu", "chapeu_mago", "bone"])
def test_a_hat_sits_on_the_hair_in_its_own_colour(name):
    poses = ["idle", "fierce_3", "fall_1", "spin_2", "spin_4"]
    before = {p: d for p, d in kit.paint(COLOURS, "atletico", poses=poses).items() if p in poses}
    after = headgear.wear(before, [name], {**COLOURS, "hat": "#20c040"}, "atletico")
    for pose in poses:
        rgb, own = after[pose].image.astype(int), after[pose].limbs == 1
        green = own & (rgb[..., 1] > rgb[..., 0] + 40) & (rgb[..., 1] > rgb[..., 2] + 40)
        assert green.sum() > 600, pose
        arms = [(np.isin(d[pose].limbs, [2, 3]) & (d[pose].image[..., 3] > 0)).sum()
                for d in (before, after)]
        assert arms[0] == arms[1], pose
        assert not after[pose].image[[0, -1]][..., 3].all(-1).any(), pose


def test_horns_rise_above_the_head_and_no_arm_is_covered():
    poses = ["idle", "win"]
    before = {p: d for p, d in kit.paint(COLOURS, "gigante", poses=poses).items() if p in poses}
    after = headgear.wear(before, ["chifres"], COLOURS, "gigante")
    for pose in poses:
        arms = [np.isin(d[pose].limbs, [2, 3]).sum() for d in (before, after)]
        assert arms[0] == arms[1], pose
        heads_ = [int((d[pose].limbs == 1).sum()) for d in (before, after)]
        assert heads_[1] > heads_[0], pose


def test_a_demon_has_a_body_of_its_own_but_a_she_demon_is_a_woman_with_horns():
    demon = PHYSIQUES["demonio"]
    assert kit.ready("demonio")
    who, extra = stand_in(demon, "mulher demônio vermelha", drawn=True)
    assert (who.name, extra) == ("feminino", ["chifres"])
    assert stand_in(demon, "demônio gigante", drawn=True) == (demon, [])
    assert stand_in(PHYSIQUES["robo"], "robô") == (PHYSIQUES["robo"], [])


@pytest.mark.parametrize(("body", "text", "worn"), [
    ("demonio", "demônio", ["cauda_demonio"]), ("demonio", "demônio sem cauda", []),
    ("demonio", "demônio com asas e lança", ["lanca", "asa_dragao", "cauda_demonio"]),
    ("dragao", "dragão", ["asa_dragao", "cauda_dragao_rubra"]),
    ("dragao", "dragão sem asas", ["cauda_dragao_rubra"]),
    ("dragao", "dragão com cauda de escorpião", ["cauda_escorpiao", "asa_dragao"]),
    ("leao", "leão", [])])
def test_wings_and_tails_that_a_body_is_born_with(body, text, worn):
    assert gear.born_with(body, text, gear.gear_of(text)) == worn


@pytest.mark.parametrize(("body", "text", "colour"), [
    ("demonio", "demônio azul", "#3a68c4"), ("demonio", "demônio com calça verde", None),
    ("demonio", "demônio vermelho", None), ("dragao", "dragão verde com asas", "#3f9a4a"),
    ("leao", "leão azul", "#3a68c4"), ("robo", "robô de batalha vermelho com espada", "#c23b3b"),
    ("lobo", "lobisomem de calça preta", None), ("gorila", "gorila com luvas verdes", None)])
def test_the_colour_of_a_hide_comes_from_the_text(body, text, colour):
    assert hide.asked(text, PHYSIQUES[body]) == colour


def test_a_robot_of_two_colours_has_the_second_on_its_arms() -> None:
    robot = PHYSIQUES["robo"]
    assert hide.asked("robô de batalha azul e dourado", robot) == "#3a68c4"
    assert hide.second("robô de batalha azul e dourado", robot) == "#e0ac35"
    assert hide.second("robô azul e prata com punhos elétricos", robot) == "#b3bcca"
    assert hide.second("robô azul e gigante", robot) is None
    assert hide.second("robô azul de calça preta e branca", robot) is None


@pytest.mark.parametrize("body", ["leao", "gorila", "crocodilo", "lobo", "robo", "esqueleto", "golem"])
def test_every_creature_takes_a_colour_and_keeps_its_clothes(body: str) -> None:
    before = kit.paint(COLOURS, body, poses=["idle", "jab"])
    after = hide.wear(before, "#c23b3b", None, body)
    for pose, old in before.items():
        new, there = after[pose].image.astype(int), old.image[..., 3] > 200
        own = there & (old.stuff == 0) & (new[..., :3].max(-1) > 90)
        red = new[..., 0] > 1.5 * np.maximum(new[..., 1], new[..., 2])
        assert red[own].mean() > 0.7, pose
        assert np.array_equal(new[there & (old.stuff == 3)], old.image[there & (old.stuff == 3)])


def test_the_bent_back_of_the_short_master_is_whole_behind_his_arm():
    from spriteforge.fighter.hybrid import without_arms

    drawing = kit.paint(COLOURS, "baixinho", poses=["low_jab"])["low_jab"]
    solid = without_arms(drawing, PHYSIQUES["baixinho"])[..., 3] > 128
    hip = drawing.joints["hip_r"]
    middle = round(drawing.ground[1] - (hip[1] + 0.12) * drawing.scale)
    row = np.nonzero(solid[middle])[0]
    assert len(row) > 0.95 * (row.max() - row.min())  # no gap between the back and the side


def test_a_pale_crystal_does_not_swing_like_white_hair():
    from PIL import Image

    from spriteforge.fighter import follow

    white = follow.hair((230, 230, 235))
    art = np.zeros((400, 600, 4), np.uint8)
    art[100:140, 210:260] = (230, 230, 235, 255)  # hair beside the nose at (200, 120)
    art[100:140, 300:340] = (230, 230, 235, 255)  # the head of a staff
    image = Image.fromarray(art)
    follow.bend(image, (200, 120), 400, np.array([0.04, 0.0]), white)
    assert np.array_equal(np.asarray(image)[:, 290:], art[:, 290:])
    assert not np.array_equal(np.asarray(image), art)


def test_a_blue_demon_keeps_its_horns_its_clothes_and_a_borrowed_arm():
    parts = {"arm_far": "leao"}
    red = {"idle": kit.paint(COLOURS, "demonio", parts, poses=["idle"])["idle"]}
    blue = hide.wear(red, "#3a68c4", parts)["idle"]
    old, new = red["idle"].image.astype(int), blue.image.astype(int)
    changed = np.abs(old - new).max(-1) > 40
    skin = (old[..., 0] > 150) & (old[..., 1] < 70) & (old[..., 2] < 80)
    limbs = red["idle"].limbs
    assert changed[skin & (limbs == 2)].mean() > 0.95  # its own arm
    assert not changed[limbs == 3].any()  # the arm of a lion
    assert not changed[old[..., :3].max(-1) < 24].any()  # ink and horns
    assert (blue.image[..., 3] == red["idle"].image[..., 3]).all()


def test_the_chest_behind_the_arms_of_a_blue_demon_is_blue():
    idle = hide.wear(kit.paint(COLOURS, "demonio", poses=["idle"]), "#3a68c4")["idle"]
    assert idle.chest is not None
    chest = idle.chest[0]  # half clear where the drawing saw only its backdrop
    lit = chest[(chest[..., 3] > 200) & (chest[..., :3].max(-1) > 90)].astype(int)
    assert (lit[:, 2] > lit[:, 0]).mean() > 0.9


def test_the_head_of_a_dragon_brings_its_neck():
    lion = kit.paint(COLOURS, "leao", {"head": "dragao"}, poses=["idle"])["idle"]
    y, x = np.mgrid[:lion.image.shape[0], :lion.image.shape[1]]
    u, v, _ = (np.array(lion.joints["neck"]) + lion.joints["ear_r"]) / 2
    for back in (0.03, 0):
        there = np.hypot(x - lion.ground[0] - (u - back) * lion.scale,
                         y - lion.ground[1] + (v + 0.02) * lion.scale)
        red, green, _ = lion.image[there < 0.02 * lion.scale][:, :3].astype(int).T
        assert np.median(red - green) > 90  # red scales, not the tawny hide of the lion



@pytest.mark.parametrize("pose", ["idle", "high_kick", "sweep"])
def test_a_boot_hides_the_toes(pose: str) -> None:
    from spriteforge.fighter import clothes, kit

    colours = {"skin": "#e0b088", "hair": "#302028", "cloth": "#3a3a44", "cape": "#a02030",
               "gloves": "#dee8f0"}
    bare = kit.paint(colours, "atletico", poses=[pose])[pose]
    shod = clothes.wear({pose: bare}, {"shoes": "#80532f"}, body="atletico")[pose]
    legs = bare.limbs == 4
    skin = np.array([224, 176, 136])
    left = np.abs(shod.image[..., :3].astype(int) - skin).max(-1) < 24
    assert (left & legs & (bare.image[..., 3] > 0)).sum() < 30
    assert (shod.image[..., 3] > 0).sum() >= (bare.image[..., 3] > 0).sum()  # gaps close, nothing is cut
    above = slice(0, bare.image.shape[0] // 3)
    if pose != "high_kick":
        assert (shod.image[above] == bare.image[above]).all()


def test_the_cloak_and_the_sash_keep_their_own_colours() -> None:
    from spriteforge.fighter import cloak

    (cape, scarf), sash = cloak.worn(
        "rei de capa azul, roupa branca, cachecol verde e faixa vermelha", "#123456")
    assert (cape.kind, scarf.kind) == ("capa", "cachecol")
    assert len({cape.colour, scarf.colour, sash}) == 3 and sash
    assert cloak.worn("rei de capa azul", "#123456") == ([cape], None)
    assert cloak.worn("rei de capa", "#123456")[0][0].colour == "#123456"
    assert cloak.worn("lutador sem capa, faixa azul", "#123456")[0] == []
    assert cloak.worn("lutador capaz de voar", "#123456")[0] == []


def test_the_cloak_hangs_trails_and_never_goes_under_the_floor() -> None:
    from spriteforge.fighter import cloak
    from spriteforge.fighter.clips import Clip, Step

    drawings = kit.paint(COLOURS, "atletico")
    moves = {p: Clip([Step(p, 60), Step(p, 60)]) for p in ("idle", "run2", "crouch", "lying")}
    plain, a = gear.dress(drawings, moves, [], PHYSIQUES["atletico"])
    worn, b = gear.dress(drawings, moves, [], PHYSIQUES["atletico"],
                         cloths=[cloak.Cloth("capa", "#00c040")])

    def green(pose: str):
        made = worn[b[pose].steps[0].pose]
        y, x = np.nonzero((made.image[..., 1] > made.image[..., 0].astype(int) + 40)
                          & (made.image[..., 1] > made.image[..., 2].astype(int) + 40))
        return (x - made.ground[0]) / made.scale, (made.ground[1] - y) / made.scale

    still, running = green("idle"), green("run2")
    assert len(still[0]) > 3000 and running[0].min() < still[0].min() - 0.1  # it trails
    assert running[1].min() > 0.3 > still[1].min()
    for pose in moves:
        assert green(pose)[1].min() > -0.03
        body = plain[a[pose].steps[0].pose]
        assert worn[b[pose].steps[0].pose].scale == body.scale


@pytest.mark.parametrize("body", ["atletico", "feminino", "gigante"])
def test_armour_covers_the_chest_and_the_shins_but_not_the_face(body: str) -> None:
    from spriteforge.fighter import armour

    assert armour.asked("cavaleiro de cabelo loiro") and not armour.asked("cavaleiro sem armadura")
    before = kit.paint(COLOURS, body, poses=["idle", "crouch", "fall_1"])
    after = armour.wear(before, "#00d060", body)
    for pose, old in before.items():
        new = after[pose]
        assert abs(new.scale - old.scale) < 1e-6 and new.limbs.shape == new.image.shape[:2]
        rgb = new.image[..., :3].astype(int)
        metal = (rgb[..., 1] > rgb[..., 0] + 20) & (rgb[..., 1] > rgb[..., 2] + 20)
        assert metal.sum() > 0.12 * (new.image[..., 3] > 0).sum()
        face = (new.limbs == 1) & np.isin(new.stuff, (1, 2))
        assert face.sum() > 1000 and (metal & face).sum() < 20


def test_a_knight_wears_a_helmet() -> None:
    from spriteforge.fighter import headgear

    assert "elmo" in headgear.gear_of("cavaleiro de armadura dourada")
    assert "elmo" not in headgear.gear_of("cavaleiro sem elmo de armadura dourada")


def test_the_plates_go_on_behind_an_arm_that_moves_away() -> None:
    from spriteforge.fighter import armour
    from spriteforge.fighter.hybrid import without_arms

    who = PHYSIQUES["atletico"]
    worn = armour.wear(kit.paint(COLOURS, "atletico", poses=["idle"]), "#a9b4c6")["idle"]
    assert worn.relief is not None
    plate = worn.relief(worn)
    lines = (plate[..., 3] > 0) & (plate[..., 1] < 0.3 * 0xb4)
    chest = without_arms(worn, who)
    smooth = without_arms(replace(worn, relief=None), who)
    under = lines & np.isin(worn.limbs, (2, 3)) & (chest[..., 3] > 200)
    assert under.sum() > 40
    assert np.median(chest[under][:, 1]) < 0.6 * np.median(smooth[under][:, 1])


@pytest.mark.parametrize("body", ["atletico", "gigante", "pesado"])
def test_without_a_shirt_the_chest_is_skin_and_the_trousers_stay(body: str) -> None:
    from spriteforge.fighter import torso

    assert torso.asked("lutador sem camisa") and torso.asked("bárbaro ruivo")
    assert not torso.asked("lutador de camisa azul")
    before = kit.paint({**COLOURS, "cloth": "#2040c0"}, body, poses=["fierce_3", "win"])
    for pose, new in torso.bare(before, body).items():
        old = before[pose]
        jacket = (old.stuff == 3) & (old.limbs == 0)
        warm = new.image[..., 0].astype(int) > new.image[..., 2].astype(int) + 20
        assert warm[jacket].mean() > 0.6
        assert (new.stuff[jacket] == 3).mean() > 0.7  # so that an arm never takes a piece of the back
        trousers = (old.stuff == 3) & (old.limbs == 4)
        assert (new.image[trousers] == old.image[trousers]).all(-1).mean() > 0.97
        assert new.relief is not None and new.relief(new).shape == new.limbs.shape


def test_the_belly_wears_the_shirt_and_loses_it_whole() -> None:
    colours = {**COLOURS, "cloth": "#e0e020", "pants": "#2030d0", "cape": "#a02030"}
    poses = ["crouch", "chamber_2", "guard_low"]
    painted = kit.paint(colours, "pesado", trousers="#2030d0", poses=poses)
    shirtless = bare(painted, "pesado")

    def yellow(image: np.ndarray) -> int:
        rgb = image[..., :3].astype(int)
        shirt = (rgb[..., 0] > 150) & (rgb[..., 1] > 150) & (rgb[..., 2] < 70)
        return int((shirt & (image[..., 3] > 0)).sum())

    for pose in poses:
        drawing = painted[pose]
        assert drawing.belly
        assert yellow(drawing.image) > 5000, pose
        assert yellow(shirtless[pose].image) < 0.03 * yellow(drawing.image), pose


@pytest.mark.parametrize(("prompt", "body"), [
    ("exploradora ruiva com mochila", "feminino"), ("maga de capa azul", "feminino"),
    ("ladra de adaga", "feminino"), ("aventureira", "feminino"),
    ("lutador com chute voadora", "atletico"), ("soldado com metralhadora", "atletico"),
    ("explorador de barba", "atletico"),
])
def test_the_word_for_a_woman_gives_a_woman(prompt: str, body: str) -> None:
    assert physique_of(prompt).name == body


@pytest.mark.parametrize(("prompt", "weapon"), [
    ("cowboy de chapéu", "pistola"), ("soldado com metralhadora", "fuzil"),
    ("pistoleira com duas pistolas", "pistolas"), ("cowboy com dois revólveres", "pistolas"),
    ("mago de fogo", "cajado"), ("feiticeira com adaga", "adaga"),
    ("arqueira elfa", "arco"), ("arqueiro com espada", "espada"), ("caçador de arco e flecha", "arco"),
    ("caçadora com escopeta", "escopeta"), ("pistoleiro com espada", "espada"),
])
def test_guns_come_from_the_text(prompt: str, weapon: str) -> None:
    assert gear_of(prompt) == [weapon]


@pytest.mark.parametrize("weapon", ["pistola", "escopeta"])
def test_a_gun_fires_from_its_barrel(weapon: str) -> None:
    own = clips.moves_of("atletico")
    moves = {n: own[n] for n in ("light_punch", "crouch_light_punch")}
    drawings, made = gear.dress(kit.paint(COLOURS, "atletico"), moves, [weapon], PHYSIQUES["atletico"])
    assert {"roll_shot", "reload"} <= set(made)
    frames = Assembler(drawings, 200, clips={n: made[n] for n in moves}).frames()
    shots = [f for f in frames if any(e.kind == "muzzle" for e in f.effects)]
    assert {f.animation for f in shots} == set(moves)
    for frame in shots:
        fire = next(e for e in frame.effects if e.kind == "muzzle")
        muzzle = frame.anchors["muzzle"]
        assert frame.phase == "active" and frame.hitbox is not None
        assert abs(fire.x - muzzle.x) < 12 and fire.y < muzzle.y < fire.y + fire.image.shape[0]
        assert frame.hitbox[2] > muzzle.x + 20  # it hurts before the barrel, not at the hand
        around = frame.image[int(muzzle.y) - 6:int(muzzle.y) + 7, int(muzzle.x) - 9:int(muzzle.x) + 2, 3]
        assert (around > 128).any()  # the barrel ends there


def test_two_pistols_fire_in_turn() -> None:
    own = clips.moves_of("atletico")
    drawings, made = gear.dress(kit.paint(COLOURS, "atletico"), {"heavy_punch": own["heavy_punch"]},
                                ["pistolas"], PHYSIQUES["atletico"])
    frames = Assembler(drawings, 200, clips={"heavy_punch": made["heavy_punch"]}).frames()
    shots = [f.anchors["muzzle"] for f in frames if "muzzle" in f.anchors]
    assert len(shots) == 4
    assert abs(shots[0].y - shots[1].y) > 3 and abs(shots[0].y - shots[2].y) < 2


def test_a_rainbow_is_no_bow() -> None:
    assert gear_of("lutador com capa de arco-íris") == []


@pytest.mark.parametrize("body", ["feminino", "gigante"])
def test_an_archer_draws_the_string_and_lets_the_arrow_go(body: str) -> None:
    own = clips.moves_of(body)
    drawings, made = gear.dress(
        kit.paint(COLOURS, body), {"heavy_punch": own["heavy_punch"]}, ["arco"], PHYSIQUES[body])
    steps = [s for s in made["heavy_punch"].steps if not s.into]

    def apart(step: clips.Step) -> float:
        joints = drawings[step.pose].joints
        return float(np.hypot(*(joints["bow_r"] - joints["wrist_r"])[:2]))

    nocked = [s for s in steps if s.hold and s.hold.nocked and s.phase == "startup"]
    assert apart(nocked[-1]) > apart(nocked[0]) + 0.15  # the string comes back with the hand
    shot = next(s for s in steps if s.shot)
    assert shot.hold and not shot.hold.nocked
    frames = Assembler(drawings, 200, clips={"heavy_punch": made["heavy_punch"]}).frames()
    flying = [f for f in frames if any(e.kind == "muzzle" for e in f.effects)]
    assert len(flying) == 1 and {"muzzle", "aim"} <= set(flying[0].anchors) and flying[0].hitbox


def test_a_quiver_lies_on_the_back() -> None:
    plain_one = kit.paint(COLOURS, "feminino", poses=["idle"])
    worn = backpack.wear(plain_one, "#8b5a2b", "feminino", quiver=True)["idle"]
    bag = backpack.wear(plain_one, "#8b5a2b", "feminino")["idle"]
    solid = [(d.image[..., 3] > 128).sum() for d in (plain_one["idle"], worn, bag)]
    assert solid[0] < solid[1] < solid[2]


def test_skirts_come_from_the_text() -> None:
    assert skirt.asked("lutadora de blusa branca", "#ffffff") is None
    assert skirt.asked("guerreira sem saia", "#ffffff") is None
    red = skirt.asked("lutadora de saia vermelha e blusa branca", "#ffffff")
    assert red and red.label == "saia" and red.colour != "#ffffff"
    long, short = (skirt.asked(t, "#334455") for t in ("vestido longo", "minissaia"))
    assert long and short and long.long > red.long > short.long
    assert long.colour == "#334455"


@pytest.mark.parametrize("body", ["feminino", "pesado"])
def test_a_skirt_covers_both_thighs_and_lies_behind_the_arms(body: str) -> None:
    poses = ["idle", "ball_1", "side_kick"]
    painted = kit.paint(COLOURS, body, trousers=skirt.LEGGINGS, poses=poses)
    worn = skirt.wear(painted, skirt.Skirt("saia", "#20c040", 0.75))
    for pose in poses:
        before, after = painted[pose], worn[pose]
        assert before.limbs is not None and after.under_arms is not None

        def green(image: np.ndarray) -> np.ndarray:
            rgb = image[..., :3].astype(int)
            return (rgb[..., 1] > rgb[..., 0] + 40) & (rgb[..., 1] > rgb[..., 2] + 20)

        assert green(after.image).sum() > 0.1 * (before.limbs == 4).sum(), pose
        dx, dy = (round(a - b) for a, b in zip(after.ground, before.ground, strict=True))
        h, w = before.limbs.shape
        same = after.image[dy:dy + h, dx:dx + w]
        skin = np.isin(before.limbs, (2, 3)) & (before.stuff == 1)
        assert (same[skin] == before.image[skin]).mean() > 0.98, pose
    bent = Puppet(worn, PHYSIQUES[body]).pieces("ball_1").body
    assert bent.shape == worn["ball_1"].image.shape


@pytest.mark.parametrize("body", ["atletico", "pesado"])
def test_a_backpack_is_on_the_back_and_not_before_the_body(body: str) -> None:
    assert backpack.asked("aventureiro com mochila marrom") and not backpack.asked("herói sem mochila")
    poses = ["idle", "lying", "spin_3"]
    painted = kit.paint(COLOURS, body, poses=poses)
    worn = backpack.wear(painted, "#8a5a34", body)
    for pose in poses:
        before, after = painted[pose], worn[pose]
        dx, dy = (round(a - b) for a, b in zip(after.ground, before.ground, strict=True))
        h, w = before.image.shape[:2]
        same = after.image[dy:dy + h, dx:dx + w]
        full = before.image[..., 3] == 255
        changed = (same[full] != before.image[full]).any(-1).mean()
        added = (after.image[..., 3] > 128).sum() - (before.image[..., 3] > 128).sum()
        assert changed < (0.25 if pose == "spin_3" else 0.1), pose  # one sees the back in the last
        assert added > 400 or pose == "spin_3", pose
    lying = worn["lying"].image[..., 3] > 128  # on the back, so the pack is under it
    assert np.nonzero(lying.any(1))[0][-1] > np.nonzero(
        (painted["lying"].image[..., 3] > 128).any(1))[0][-1] + 5


def test_glasses_stay_off_the_back_of_a_head() -> None:
    painted = kit.paint(COLOURS, "pesado", poses=["idle", "spin_3"])
    worn = headgear.wear(painted, ["oculos"], COLOURS, "pesado")
    assert np.array_equal(worn["spin_3"].image, painted["spin_3"].image)
    assert not np.array_equal(worn["idle"].image, painted["idle"].image)
    crowned = headgear.wear(painted, ["coroa"], COLOURS, "pesado")
    assert not np.array_equal(crowned["spin_3"].image, painted["spin_3"].image)


def test_marks_come_from_the_text() -> None:
    assert marks.asked("pirata de barba preta com cicatriz e tatuagem") == [
        "barba", "cicatriz", "tatuagem"]
    assert marks.asked("lutador sem barba") == []
    assert marks.asked("gigante barbudo", "gigante") == []  # he is painted with one
    white = marks.beard_colour("cabelo preto e barba branca", "#101010")
    assert int(white[1:3], 16) > 200
    assert marks.beard_colour("cabelo preto, barbudo", "#101010") == "#101010"


@pytest.mark.parametrize("body", ["atletico", "pesado"])
def test_marks_stay_on_the_skin(body: str) -> None:
    painted = kit.paint(COLOURS, body, poses=["idle", "fierce_3", "dash"])
    for pose, new in marks.wear(painted, ["barba", "tatuagem"], "#5a3420", body).items():
        old = painted[pose]
        changed = (new.image != old.image).any(-1)
        assert np.array_equal(new.image[..., 3], old.image[..., 3])
        assert set(np.unique(old.stuff[changed])) <= {0, 1}, "clothes and hair keep their paint"
        beard = (new.stuff == 2) & (old.stuff != 2)
        arms = changed & np.isin(old.limbs, (2, 3))
        assert beard.sum() > 150 and not (beard & (old.limbs != 1)).any()
        assert arms.sum() > 150 and (arms | beard).sum() > 0.9 * changed.sum()


def _dressed(text: str) -> tuple[outfit.Worn, dict[str, str], dict[str, str]]:
    from spriteforge.domain.prompt import design_from_prompt, read_colors
    from spriteforge.fighter import clothes

    materials, named = dict(design_from_prompt(text, 3).appearance.materials), read_colors(text)[0]
    pieces = clothes.pieces_of(text, materials, named)
    return outfit.asked(text, materials, pieces, named), materials, pieces


def test_a_job_brings_its_own_clothes() -> None:
    worn, materials, pieces = _dressed("empresário de terno preto e gravata azul")
    assert worn.front == ["shirt", "tie"] and set(pieces) == {"sleeves", "shoes"}
    assert pieces["sleeves"] == materials["cloth"] != materials["tie"]
    worn, materials, pieces = _dressed("cowboy de colete vermelho, calça preta e botas brancas")
    assert worn.trousers is None and pieces["shoes"] == materials["boots"]
    assert pieces["sleeves"] != materials["cloth"]  # the shirt under the vest
    _, materials, pieces = _dressed("pistoleiro de camisa azul e colete preto")
    assert pieces["sleeves"] == materials["shirt"] == read_colors("roupa azul")[0]["cloth"]
    worn, _, pieces = _dressed("policial descalço")
    assert "badge" in worn.front and "shoes" not in pieces
    assert _dressed("empresário sem gravata")[0].front == ["shirt"]
    assert _dressed("monge de roupa laranja com colar")[0].necklace
    worn, _, pieces = _dressed("karateca de azul")
    assert not worn.label and not worn.front and not pieces


@pytest.mark.parametrize("body", ["atletico", "feminino", "gigante", "pesado"])
def test_a_tie_hangs_on_the_chest_of_every_pose_but_the_back(body: str) -> None:
    poses = ["idle", "walk3", "fierce_3", "spin_3", "spin_4"]
    before = kit.paint(COLOURS, body, poses=poses)
    after = outfit.wear(before, outfit.Worn(front=["shirt", "tie"]), {**COLOURS, "tie": "#20c040"}, body)
    for pose in poses:
        rgb = after[pose].image.astype(int)
        tie = (rgb[..., 1] > rgb[..., 0] + 40) & (rgb[..., 1] > rgb[..., 2] + 40)
        if pose == "spin_3":
            assert not tie.any()
            continue
        assert tie.sum() > 40, pose
        same = np.isin(after[pose].stuff, [MADE_OF.index(m) for m in ("skin", "hair", "wraps")])
        assert (after[pose].image[same] == before[pose].image[same]).all(), pose


@pytest.mark.parametrize("text", ["lutador de short", "boxeador", "lutadora de muay thai de bermuda"])
def test_shorts_come_from_the_text(text: str) -> None:
    assert shorts.asked(text)
    assert not shorts.asked("boxeador de calça preta") and not shorts.asked("lutador sem short")
    assert not shorts.asked("ninja de roupa curta")


@pytest.mark.parametrize("body", ["atletico", "feminino", "gigante", "pesado"])
def test_shorts_leave_the_shin_bare_and_join_the_foot(body: str) -> None:
    poses = ["idle", "walk3", "high_kick", "fierce_3"]
    before = kit.paint(COLOURS, body, poses=poses)
    after = shorts.wear({p: before[p] for p in poses}, COLOURS["skin"], body)
    for pose in poses:
        old, new = before[pose], after[pose]
        assert new.image.shape == old.image.shape
        for side in "rl":
            knee, ankle = (new.joints[f"{j}_{side}"][:2] for j in ("knee", "ankle"))
            x, y = knee * 0.35 + ankle * 0.65
            row, col = round(new.ground[1] - y * new.scale), round(new.ground[0] + x * new.scale)
            assert (new.stuff[row - 3:row + 4, col - 3:col + 4] == MADE_OF.index("skin")).any(), pose
        above = (old.stuff == MADE_OF.index("skin")) & np.isin(old.limbs, [1, 2, 3])
        above &= old.image[..., 3] == 255
        assert (new.image[above] == old.image[above]).all(-1).mean() > 0.99, pose
        cloth = [(d.stuff == MADE_OF.index("cloth")).sum() for d in (old, new)]
        assert cloth[1] < cloth[0] * 0.85, pose


def test_what_goes_without_saying_is_added_to_the_text() -> None:
    assert outfit.fuller("lutador de quimono azul") == "lutador de quimono azul"
    assert outfit.fuller("rei velho").endswith("capa vermelha, cabelo branco")
    assert "capa" not in outfit.fuller("rei sem capa").replace("sem capa", "")
    princess = skirt.asked(outfit.fuller("princesa loira"), "#ffffff")
    assert princess and princess.long > 1.5
    assert skirt.asked(outfit.fuller("princesa guerreira de armadura"), "#ffffff") is None
    assert "coroa" in headgear.gear_of(outfit.fuller("princesa"))
    robe = skirt.asked(outfit.fuller("mago de roupa azul"), "#ffffff")
    assert skirt.asked(outfit.fuller("mago velho de túnica azul"), "#ffffff").label == "túnica longa"  # type: ignore[union-attr]
    assert robe and robe.label == "túnica longa" and not skirt.shows_legs(outfit.fuller("mago"))
    assert skirt.shows_legs("mulher de saia azul") and not skirt.shows_legs("saia azul e meia-calça")


def test_a_colour_that_belongs_to_nothing_leaves_the_named_clothes_alone() -> None:
    made = design_from_prompt("punk de moicano verde e jaqueta preta", 1).appearance.materials
    named = read_colors("cabelo verde e roupa preta")[0]
    assert made["hair"] == named["hair"] and made["cloth"] == named["cloth"]


def test_the_chest_of_a_creature_behind_its_arms_is_painted() -> None:
    """An arm that moves away shows drawn muscles, and nothing where the painter saw nothing."""
    from spriteforge.fighter.hybrid import without_arms

    who = PHYSIQUES["crocodilo"]
    drawing = kit.paint(design_from_prompt("lutador crocodilo").appearance.materials, "crocodilo",
                        poses=["jab"])["jab"]
    assert drawing.chest is not None
    with_, plain = without_arms(drawing, who), without_arms(replace(drawing, chest=None), who)
    assert (with_ != plain).any(-1).sum() > 2000
    # Moved ground, as when the soles are put on the floor, keeps the paint on its place.
    moved = replace(drawing, ground=(drawing.ground[0], drawing.ground[1] + 6.0),
                    chest=(drawing.chest[0], (drawing.chest[1][0], drawing.chest[1][1] + 6.0)))
    assert (without_arms(moved, who)[..., 3] > 0).sum() > 0.95 * (with_[..., 3] > 0).sum()


def test_a_dragon_that_moves_its_arm_has_a_whole_waist() -> None:
    """The gap inside a bent arm and the spot under the hand are hide, not holes."""
    from spriteforge.fighter.hybrid import _pinholes, without_arms

    drawing = kit.paint(design_from_prompt("dragão").appearance.materials, "dragao",
                        poses=["low_jab"])["low_jab"]
    body = without_arms(drawing, PHYSIQUES["dragao"])[..., 3] > 0
    assert _pinholes(body, 2 * round(0.08 * drawing.scale) + 1).sum() < 100


@pytest.mark.parametrize("body", ["atletico", "feminino", "pesado", "baixinho", "alto"])
def test_no_leg_blinks_from_one_pose_to_the_next(body: str, monkeypatch: pytest.MonkeyPatch) -> None:
    grey = {"skin": "#e0a070", "hair": "#a03020", "cloth": "#808080", "cape": "#222222",
            "pants": "#808080"}

    def dark() -> int:
        """Broad dark patches on the legs. Folds and lines vanish when they shrink."""
        count = 0
        for drawing in kit.paint(grey, body).values():
            assert drawing.limbs is not None and drawing.stuff is not None
            legs = (drawing.limbs == 1 + kit.LIMBS.index("legs")) & (
                drawing.stuff == MADE_OF.index("cloth"))
            side = round(0.045 * drawing.scale) | 1
            count += int(kit.shrink(legs & (drawing.image[..., 0] < 0.6 * 128), side).sum())
        return count

    evened = dark()
    monkeypatch.setattr(kit, "even_legs", lambda image, *_: image)
    assert evened < 0.03 * dark()


def test_hair_stays_behind_and_swings_past() -> None:
    strand = follow.hair((200, 30, 30))
    path = [np.zeros(2), np.array([0.2, 0.0]), *[np.array([0.2, 0.0])] * 6]
    ways = follow.lags(path, [60] * len(path), strand, loop=False)
    assert not ways[0].any()
    assert ways[1][0] < -0.02  # the head has gone and the hair is still coming
    assert max(w[0] for w in ways[2:]) > 0.003  # and then it goes too far
    assert all(np.hypot(*w) <= strand.most for w in ways)
    assert not any(w.any() for w in follow.lags([np.ones(2)] * 5, [60] * 5, strand, loop=True))


def test_only_the_hair_is_bent() -> None:
    red = (200, 30, 30)
    picture = Image.new("RGBA", (400, 400))
    pen = ImageDraw.Draw(picture)
    pen.rectangle([190, 100, 260, 390], fill=(40, 60, 200, 255))  # the body
    pen.rectangle([40, 90, 190, 120], fill=(*red, 255))  # a long braid behind the head
    before = np.asarray(picture).copy()
    follow.bend(picture, (230, 110), 500, np.array([0.0, 0.04]), follow.hair(red))
    after = np.asarray(picture)
    assert (after[:, 230:] == before[:, 230:]).all()
    end = [np.nonzero(a[:, 60, 3] > 128)[0].mean() for a in (before, after)]
    root = [np.nonzero(a[:, 188, 3] > 128)[0].mean() for a in (before, after)]
    assert end[1] - end[0] > 12 and abs(root[1] - root[0]) < 3


def test_borrowed_legs_leave_the_trousers_on_the_hips() -> None:
    lion = kit.paint(COLOURS, "leao", poses=["idle"])["idle"]
    mixed = kit.paint(COLOURS, "leao", {"legs": "robo"}, poses=["idle"])["idle"]

    def at_hips(drawing: Drawing) -> np.ndarray:
        x, y = ((drawing.joints["hip_r"] + drawing.joints["hip_l"]) / 2)[:2] * drawing.scale
        x, y = round(drawing.ground[0] + x), round(drawing.ground[1] - y)
        return np.median(drawing.image[y: y + 24, x - 12: x + 12, :3], (0, 1))

    assert np.abs(at_hips(mixed) - at_hips(lion)).max() < 40


def test_a_part_of_a_body_with_fewer_poses_can_be_borrowed() -> None:
    few, parts = kit.poses_of("lobo"), {"arm_near": "lobo"}
    assert set(kit.poses_of("esqueleto")) - set(few)
    made = kit.paint(COLOURS, "esqueleto", parts)
    assert set(made) == set(kit.poses_of("esqueleto", parts)) <= set(few)


@pytest.mark.parametrize("body", sorted(p.name for p in kit.FOLDER.iterdir() if p.is_dir()))
def test_every_weapon_asks_only_for_poses_that_the_body_has(body: str) -> None:
    drawn = set(kit.poses_of(body))
    for weapon in (g.name for g in gear.GEAR.values() if g.weapon):
        moves = gear.timed(clips.moves_of(body), [weapon], PHYSIQUES[body], drawn)
        asked = {p for c in moves.values() for s in c.steps for p in (s.pose, s.into) if p}
        assert asked <= drawn, weapon


def test_a_fist_on_the_hip_hides_trousers() -> None:
    from spriteforge.fighter.hybrid import without_arms

    wolf = kit.paint(COLOURS, "lobo", poses=["fierce_3"])["fierce_3"]
    x, y = wolf.joints["wrist_l"][:2] * wolf.scale
    x, y = round(wolf.ground[0] + x), round(wolf.ground[1] - y)
    whole = without_arms(wolf, PHYSIQUES["lobo"])
    cloth = np.median(wolf.image[wolf.stuff == kit.MADE_OF.index("cloth")][:, :3], 0)
    assert np.abs(np.median(whole[y + 24: y + 38, x + 20: x + 36, :3], (0, 1)) - cloth).max() < 40


@pytest.mark.parametrize("pose", ["run3", "side_kick"])
def test_a_fist_on_the_hip_leaves_no_hole_when_it_moves_away(pose: str) -> None:
    from spriteforge.fighter.hybrid import without_arms

    drawing = kit.paint(COLOURS, "golem", poses=[pose])[pose]
    hip = (drawing.joints["hip_r"] + drawing.joints["hip_l"]) / 2
    x = round(drawing.ground[0] + hip[0] * drawing.scale)
    y = round(drawing.ground[1] - hip[1] * drawing.scale)
    left = without_arms(drawing, PHYSIQUES["golem"])[y - 20: y + 20, x - 20: x + 20, 3]
    assert (left > 128).mean() > 0.97


def test_the_sash_of_a_creature_goes_on_where_a_hand_lay_on_it() -> None:
    materials = {"skin": "#8a8a88", "hair": "#8a4a20", "cloth": "#2b6a4a", "cape": "#d03030",
                 "pants": "#2b6a4a"}
    drawing = kit.paint(materials, "golem", poses=["taunt"])["taunt"]
    body = without_arms(drawing, PHYSIQUES["golem"])
    red, green, _ = np.moveaxis(body[..., :3].astype(int), -1, 0)
    sash = (red > 1.8 * green) & (red > 80) & (body[..., 3] > 0)
    full = body[..., 3] > 0
    rows = np.flatnonzero(sash.any(1))
    widest = max((np.ptp(np.flatnonzero(sash[r])) + 1) / np.ptp(np.flatnonzero(full[r])) for r in rows)
    assert widest > 0.8  # from the back to the front, not only beside the hand


@pytest.mark.parametrize("pose", ["run3", "box_dip"])
def test_the_far_arm_of_another_creature_hangs_from_the_shoulder(pose: str) -> None:
    arms = {"arm_near": "gorila", "arm_far": "crocodilo"}
    mixed = kit.paint(COLOURS, "leao", arms, poses=[pose])[pose]
    solid = mixed.image[..., 3] > 128
    assert solid[~largest(solid, 0.9)].sum() < 0.002 * solid.sum()
    far = {"r": "l", "l": "r"}[near_side(mixed.joints)]
    x, y = _spot(mixed, (mixed.joints[f"shoulder_{far}"] + mixed.joints[f"elbow_{far}"]) / 2)
    assert solid[round(y) - 4: round(y) + 5, round(x) - 4: round(x) + 5].mean() > 0.9


def test_the_sash_stays_on_in_every_painted_pose() -> None:
    """A pose without the sash makes it vanish for a frame. An arm or a knee may cover it."""
    covered = {
        ("baixinho", "axe_1"),
        ("crianca", "axe_1"),  # the same painted body
        ("gorila", "run5"),
        ("pesado", "low_jab"),
        ("gigante", "thai_knee"),
        ("golem", "high_kick"),  # the arm lies on it
        ("golem", "low_jab"),
    }
    root = Path(kit.__file__).parents[1] / "data" / "fighter_kit"
    bare = set()
    for file in sorted(root.glob("*/poses.json")):
        for pose in json.loads(file.read_text(encoding="utf-8")):
            with Image.open(file.with_name(f"{pose}.png")) as drawn:
                if not ((np.asarray(drawn) & 15) == 4).any():
                    bare.add((file.parent.name, pose))
    assert bare <= covered


def test_no_hide_shows_on_the_trousers_under_a_lifted_arm() -> None:
    """The lion of a high kick had orange scraps at the hip as soon as his hand moved."""
    dyes = {"skin": "#c89a70", "hair": "#8a4a20",
            "cloth": "#2b6a4a", "pants": "#2b6a4a", "cape": "#d03030"}
    lion = kit.paint(dyes, "leao", poses=["high_kick"])["high_kick"]
    body = without_arms(lion, PHYSIQUES["leao"])
    x, y = (round(v) for v in _spot(lion, lion.joints["hip_r"]))
    reach = round(0.08 * lion.scale)
    hip = body[y: y + reach, x - reach: x + reach].astype(int)
    seen = hip[hip[..., 3] > 0]
    assert len(seen) > 200
    assert not (seen[:, 0] > seen[:, 1] + 30).any()


def test_the_body_under_a_borrowed_arm_is_the_painted_one() -> None:
    """A lion with the arm of a gorilla had a smear of sash and a notch at the hip in the kick."""
    dyes = {"skin": "#c89a70", "hair": "#8a4a20",
            "cloth": "#2b6a4a", "pants": "#2b6a4a", "cape": "#d03030"}
    lion = kit.paint(dyes, "leao", poses=["side_kick"])["side_kick"]
    ape = kit.paint(dyes, "gorila", poses=["side_kick"])["side_kick"]
    mixed = graft(lion, PHYSIQUES["leao"], {"arm_near": (ape, PHYSIQUES["gorila"])})
    assert mixed.bare is not None
    own, under = without_arms(lion, PHYSIQUES["leao"]), without_arms(mixed, PHYSIQUES["leao"])
    dx, dy = (round(a - b) for a, b in zip(mixed.ground, lion.ground, strict=True))
    y, x = np.nonzero(own[..., 3] > 200)
    y, x = y + dy, x + dx
    inside = (y >= 0) & (x >= 0) & (y < under.shape[0]) & (x < under.shape[1])
    seen = under[y[inside], x[inside]].astype(int)
    same = np.abs(seen - own[y[inside] - dy, x[inside] - dx]).max(axis=-1) < 24
    assert same.mean() > 0.97


def test_a_child_has_its_own_body_and_young_heads() -> None:
    assert physique_of("menino lutador de roupa azul").name == "crianca"
    assert physique_of("menina ninja").name == "crianca"
    assert physique_of("mulher ninja").name == "feminino"
    assert stature_of("menino lutador", PHYSIQUES["crianca"]) == PHYSIQUES["crianca"].height
    assert heads.chosen("crianca", "menino lutador") is None
    assert heads.chosen("crianca", "menina lutadora") == "chanel"
    assert heads.chosen("crianca", "menina de maria-chiquinha") == "chiquinhas"
    assert set(kit.poses_of("crianca", {})) == set(kit.poses_of("baixinho", {}))


def test_a_body_that_flies_face_down_looks_ahead() -> None:
    drawing = kit.paint(COLOURS, "robo", poses=["fierce_2"])["fierce_2"]
    turned = _leaning(drawing.joints, 0, look=34)
    nose, neck = turned["nose"], turned["neck"]
    assert np.allclose(neck, drawing.joints["neck"])
    assert nose[1] > drawing.joints["nose"][1] + 0.02
    assert np.isclose(np.hypot(*(nose - neck)[:2]), np.hypot(*(drawing.joints["nose"] - neck)[:2]))


@pytest.mark.parametrize(("prompt", "names"), [
    ("ninja com kunai", ["kunai"]), ("ninja com duas kunais", ["kunais"]),
    ("cavaleiro com espada e escudo", ["espada", "escudo"]), ("espartano", ["lanca", "escudo"]),
])
def test_kunai_and_shield_come_from_the_text(prompt: str, names: list[str]) -> None:
    assert gear_of(prompt) == names


@pytest.mark.parametrize(("prompt", "name", "element"), [
    ("samurai com katana flamejante", "katana", "fogo"), ("orc com martelo de gelo", "martelo", "gelo"),
    ("samurai com katana e poder de fogo", "katana", ""), ("samurai com katana", "katana", ""),
])
def test_only_the_weapon_named_burns(prompt: str, name: str, element: str) -> None:
    assert gear.element_of(prompt, name) == element


@pytest.mark.parametrize(("prompt", "name"), [
    ("lenhador com motosserra", "motosserra"), ("sobrevivente com moto serra", "motosserra"),
    ("palhaço com guarda-chuva", "guarda_chuva"), ("lady with an umbrella", "guarda_chuva"),
])
def test_chainsaw_and_umbrella_are_weapons(prompt: str, name: str) -> None:
    assert gear_of(prompt) == [name]
    assert GEAR[name].ready
    assert not clothes.not_drawn(prompt)


def test_the_colour_of_a_chainsaw_goes_on_its_case() -> None:
    assert read_colors("lenhador com moto serra verde")[0] == {"weapon": "#3f9a4a"}
    assert read_colors("palhaço com guarda-chuva vermelho")[0] == {"weapon": "#c23b3b"}
    plain_one, green = (gear.art_of("motosserra", "", c)[..., :3].astype(int) for c in ("", "#3f9a4a"))
    changed = (plain_one != green).any(-1)
    assert 0.1 < changed.mean() < 0.5  # the case, and neither the blade nor the handles
    assert (green[changed][:, 1] >= green[changed][:, 0]).all()


def test_a_cyborg_is_a_person_with_a_metal_arm() -> None:
    assert parts_of("ciborgue")[:2] == (None, {"arm_near": "robo"})
    assert parts_of("lutadora com braço mecânico")[1] == {"arm_near": "robo"}
    assert parts_of("lutador com pernas de metal")[1] == {"legs": "robo"}


@pytest.mark.parametrize("body", ["atletico", "feminino"])
def test_lent_legs_begin_under_the_jacket_without_a_patch(body: str) -> None:
    """The hips of a person with metal legs are not covered by what the old legs were hiding."""
    colours = {"cloth": "#2f6fcf", "pants": "#22aa22", "belt": "#dd2222"}
    whole = kit.paint(COLOURS | colours, body)
    mixed = kit.paint(COLOURS | colours, body, {"legs": "robo"})
    for pose in ("idle", "walk3", "high_kick", "jab"):
        blue, was = ((d.image[..., 2] > 150) & (d.image[..., 0] < 90) & (d.image[..., 3] > 200)
                     for d in (mixed[pose], whole[pose]))
        assert blue.sum() < 1.25 * was.sum(), pose


def test_eyes_take_the_colour_asked_and_nothing_else_moves() -> None:
    plain_ = {"idle": kit.paint(COLOURS, "atletico")["idle"]}
    green = marks.eyes(plain_, "#22cc44", "atletico")["idle"].image
    changed = (green != plain_["idle"].image).any(-1)
    ys, xs = np.nonzero(changed)
    assert len(ys) > 5
    assert np.ptp(ys) < 0.06 * green.shape[0] and np.ptp(xs) < 0.1 * green.shape[1]


def test_a_mixed_person_keeps_the_clothes_that_were_put_on() -> None:
    """Shoes on the feet and a dyed glove stay when the near arm is a robot's."""
    plain_ = kit.paint(COLOURS, "atletico", poses=["idle"])
    dressed = clothes.wear(plain_, {"shoes": "#00ff00"}, "#cc0000", "atletico")
    mixed = kit.lend(dressed, COLOURS, "atletico", {"arm_near": "robo"}, ["idle"])["idle"]

    def green(image: np.ndarray) -> int:
        rgb = image[..., :3].astype(int)
        return int(((rgb[..., 1] > rgb[..., 0] + 60) & (image[..., 3] > 200)).sum())

    assert green(mixed.image) > 0.95 * green(dressed["idle"].image) > 500
    assert mixed.stuff is not None and mixed.stuff.shape == mixed.image.shape[:2]


@pytest.mark.parametrize("body", ["robo", "lobo", "gorila", "leao", "crocodilo", "esqueleto"])
def test_a_creature_in_shorts_shows_its_shins(body: str) -> None:
    long = kit.paint(COLOURS, body, poses=["idle", "strong_2"])
    short = kit.paint(COLOURS, body, poses=["idle", "strong_2"], bare_legs=True)
    cloth = MADE_OF.index("cloth")
    for pose, drawing in short.items():
        was, now = long[pose].stuff, drawing.stuff
        assert was is not None and now is not None
        assert 0.35 * (was == cloth).sum() < (now == cloth).sum() < 0.9 * (was == cloth).sum(), pose
        assert largest(drawing.image[..., 3] > 128).sum() > 0.97 * (drawing.image[..., 3] > 128).sum()


def test_the_arm_of_a_demon_does_not_make_the_face_red(tmp_path: Path) -> None:
    forge = SpriteForge(Settings(home=tmp_path))
    skins = [forge.fighter_take(GenerationRequest(
        task="fighter", backend="kit", character_id=ident, prompt=prompt, seed=3), only=["fight_idle"],
    ).spec.appearance.materials["skin"] for ident, prompt in (
        ("a", "cavaleiro"), ("b", "cavaleiro com braço de demônio"))]
    assert skins[0] == skins[1]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("body", sorted(n for n, p in PHYSIQUES.items() if p.creature and kit.ready(n)))
def test_every_pose_of_a_creature_can_wear_shorts(body: str) -> None:
    long, short = kit.paint(COLOURS, body), kit.paint(COLOURS, body, bare_legs=True)
    assert long.keys() == short.keys()
    for pose, drawing in short.items():
        solid = drawing.image[..., 3] > 128
        assert solid.sum() > 0.7 * (long[pose].image[..., 3] > 128).sum(), pose


def test_torn_clothes_come_from_the_text() -> None:
    assert rags.asked("zumbi com roupa rasgada") == ("chest", "legs")
    assert rags.asked("lutador de calça jeans rasgada") == ("legs",)
    assert rags.asked(outfit.fuller("lutadora de calça jeans rasgada")) == ("legs",)
    assert rags.asked("street fighter with a torn shirt") == ("chest",)
    assert rags.asked("lutador sem roupa rasgada") == rags.asked("karateca") == ()


@pytest.mark.parametrize("body", ["atletico", "feminino", "pesado", "lobo"])
def test_rips_show_on_every_standing_pose_and_never_leave_the_clothes(body: str) -> None:
    whole = kit.paint(COLOURS, body, poses=["idle", "strong_1", "jab", "high_kick"])
    for pose, drawing in rags.wear(whole, ("legs",), "#00ff00").items():
        new = drawing.image[..., 1].astype(int) - whole[pose].image[..., 1] > 60
        assert new.sum() > 0.0008 * drawing.scale**2, pose
        stuff, limbs = whole[pose].stuff, whole[pose].limbs
        assert stuff is not None and limbs is not None
        assert not (new & np.isin(limbs, (1, 2, 3))).any(), pose
        assert ((drawing.image[..., 3] > 0) <= (whole[pose].image[..., 3] > 0)).all()


@pytest.mark.parametrize(("text", "body", "tall"), [
    ("mulher gigante", "gigante", 1.24), ("guerreira musculosa", "gigante", 1.24),
    ("lutadora gorda", "pesado", 1.04), ("rainha", "feminino", 0.94),
    ("uma ruiva de espada", "feminino", 0.94), ("lutador de pele morena", "atletico", 1.0),
    ("samurai com espada velha", "atletico", 1.0),
])
def test_who_is_a_woman_and_how_tall(text: str, body: str, tall: float) -> None:
    found = physique_of(text)
    assert (found.name, stature_of(text, found)) == (body, tall)


@pytest.mark.parametrize("body", ["gigante", "pesado"])
def test_a_strong_or_heavy_woman_has_the_face_of_a_woman(body: str) -> None:
    assert heads.style_of("guerreira de tranças", body) == "mulher_tranca"
    assert heads.style_of("guerreira", body) == "mulher_longo"
    assert not heads.of_woman(heads.style_of("guerreiro de cabelo longo", body))
    assert {"longo", "mulher_longo", "mulher_curto"} <= set(heads.styles(body))
    assert "mulher_longo" not in heads.styles("feminino")
    looks = [kit.paint(COLOURS, body, poses=["idle"], head=h)["idle"] for h in (None, "mulher_longo")]
    sizes = [(d.limbs == heads.HEAD).sum() for d in looks if d.limbs is not None]
    assert 0.6 < sizes[1] / sizes[0] < 2.2


def test_jeans_are_blue_unless_the_text_says_otherwise() -> None:
    assert jeans("Calça jeans rasgada") == "Calça azul escuro rasgada"
    assert jeans("calça jeans preta") == "calça jeans preta"
    assert "azul escuro" in outfit.fuller("lutadora de calça jeans")


def test_clown_and_native_chief_come_dressed() -> None:
    clown = outfit.fuller("palhaço assassino")
    assert "black power" in clown and "luvas brancas" in clown
    assert "nariz_palhaco" in headgear.gear_of(clown)
    assert "cocar" in headgear.gear_of(outfit.fuller("cacique velho"))
    assert "cocar" not in headgear.gear_of(outfit.fuller("cacique sem cocar"))
    assert "cabelo preto" not in outfit.fuller("cacique de cabelo branco")
    assert "calça marrom" not in outfit.fuller("lutador indiano")


def test_a_weapon_in_the_colour_of_the_sash_stays_straight() -> None:
    art = np.zeros((800, 800, 4), np.uint8)
    art[391:409, 80:720] = (*RED, 255)
    for lines, moved in (((), True), ([((80.0, 400.0), (720.0, 400.0))], False)):
        picture = Image.fromarray(art.copy())
        follow.bend(picture, (400.0, 400.0), 800.0, np.array([0.0, 0.05]), follow.sash(RED), lines)
        assert (np.asarray(picture) != art).any() == moved


RED = (178, 58, 58)


def test_an_arm_drawn_back_takes_its_shoulder_along() -> None:
    joints = {k: np.array([*v, 0.0]) for k, v in {
        "neck": (0.0, 0.8), "nose": (0.05, 0.85), "ear_r": (0.0, 0.86),
        "shoulder_r": (0.08, 0.76)}.items()}
    ahead = {k: v.copy() for k, v in joints.items()}
    _drawn_back(joints, "r", clips.Reach(180, 0.8), 1.4)
    _drawn_back(ahead, "r", clips.Reach(0, 0.8), 1.4)
    assert joints["shoulder_r"][0] < 0 and ahead["shoulder_r"][0] == 0.08


def test_no_rim_of_trousers_floats_where_a_far_arm_was() -> None:
    drawing = kit.paint(COLOURS, "gigante", poses=["crouch"])["crouch"]
    seen = without_arms(drawing, PHYSIQUES["gigante"])[..., 3] > 0
    assert seen[184:225, 184:230].sum() < 500  # it was 1,112 with the rim


@pytest.mark.parametrize("pose", ["crouch", "upper_1"])
def test_a_kneeling_woman_in_a_dress_has_two_feet(pose: str) -> None:
    bare = shorts.wear(kit.paint(COLOURS, "feminino", poses=[pose]), "#e2a67e", "feminino")[pose]
    high, wide = bare.image.shape[:2]
    x, y = np.arange(wide) - bare.ground[0], bare.ground[1] - np.arange(high)
    for side in "rl":
        at = bare.joints[f"ankle_{side}"]
        near = np.hypot(x[None] / bare.scale - at[0], y[:, None] / bare.scale - at[1]) < 0.15
        foot = near & (bare.stuff == 1) & (y[:, None] / bare.scale < at[1])
        assert foot.sum() > 0.004 * bare.scale**2


@pytest.mark.parametrize("body", ["atletico", "feminino"])
def test_the_knee_does_not_leave_with_the_arm(body: str) -> None:
    drawing = kit.paint(COLOURS, body, poses=["crouch"])["crouch"]
    knee = drawing.joints["knee_l"]
    column, row = (round(drawing.ground[0] + knee[0] * drawing.scale),
                   round(drawing.ground[1] - (knee[1] - 0.05) * drawing.scale))
    beside = np.s_[row - 6:row + 6, column - 6:column + 6]
    assert set(np.unique(drawing.limbs[beside])) <= {0, 1, shorts._LEGS}


def test_the_sash_goes_on_behind_the_arm_of_a_kick() -> None:
    drawing = kit.paint(COLOURS, "pesado", poses=["thai_kick"])["thai_kick"]
    body = Puppet({"idle": drawing, "thai_kick": drawing}, PHYSIQUES["pesado"], None, None).pieces(
        "thai_kick").body
    red = parse_hex(COLOURS["cape"])
    sash = (np.abs(body[..., :3].astype(int) - red).max(-1) < 60) & (body[..., 3] > 0)
    columns = np.nonzero(sash.any(0))[0]
    assert np.diff(columns).max() < 0.03 * drawing.scale


def test_mummy_astronaut_and_uniforms_come_dressed() -> None:
    assert bandage.asked("múmia gigante") and not bandage.asked("ninja")
    assert "careca" in outfit.fuller("múmia")
    space = headgear.gear_of(outfit.fuller("astronauta"))
    assert space == ["capacete_espacial"]
    assert headgear.gear_of("bombeiro com machado") == ["capacete_bombeiro"]
    assert headgear.gear_of("policial") == ["quepe"]
    assert headgear.gear_of("cozinheira") == ["chapeu_cozinheiro"]
    assert headgear.gear_of("policial de boné") == ["bone"]
    assert headgear.gear_of("soldado de capacete") == ["elmo"]


@pytest.mark.parametrize("body", ["atletico", "feminino", "gigante"])
def test_the_eye_of_a_mummy_shines_in_every_pose_that_shows_it(body: str) -> None:
    linen = dict.fromkeys(COLOURS, bandage.LINEN)
    whole = kit.paint(COLOURS | linen, body, poses=["idle", "strong_1", "jab", "win", "crouch"])
    for pose, drawing in bandage.wear(whole, "#00ff00", body).items():
        green = (drawing.image[..., 1] > 200) & (drawing.image[..., 0] < 60)
        assert green.sum() > 5e-5 * drawing.scale**2, pose
        puppet = without_arms(drawing, PHYSIQUES[body])
        assert ((puppet[..., 1] > 200) & (puppet[..., 0] < 60)).any(), pose


def test_no_piece_of_a_hand_stays_in_the_air() -> None:
    boots = clothes.wear(kit.paint(COLOURS, "atletico", poses=["idle", "upper_1"]), {"shoes": "#222222"})
    body = Puppet(boots, PHYSIQUES["atletico"]).pieces("upper_1").body
    _, sizes = pieces(np.asarray(Image.fromarray(body[..., 3]).reduce(3)) > 60)
    assert len(sizes) == 1


def test_a_weapon_on_the_shoulder_never_blinks_over_the_face(tmp_path: Path) -> None:
    engine = SpriteForge(Settings(home=tmp_path))
    made = engine.fighter_take(GenerationRequest(
        task="fighter", backend="kit", character_id="k", prompt="lutador com machado", seed=3),
        only=["fight_idle"])
    skin = []
    for frame in made.frames:
        top = frame.image[: frame.image.shape[0] // 2].astype(int)
        skin.append(((top[..., 0] > top[..., 2] + 50) & (top[..., 3] > 200)).sum())
    assert max(skin) < 1.12 * min(skin)


@pytest.mark.parametrize(("text", "body"), [
    ("bombeira com machado", "feminino"), ("enfermeira", "feminino"), ("bombeiro", "atletico"),
    ("policial feminina", "feminino"), ("lutador com mão mecânica", "atletico")])
def test_a_trade_tells_who_is_a_woman(text: str, body: str) -> None:
    assert physique_of(text).name == body


@pytest.mark.parametrize(("body", "pose"), [
    ("atletico", "dash"), ("feminino", "dash"), ("alto", "short")])
def test_what_an_arm_hid_below_the_sash_is_trousers(body: str, pose: str) -> None:
    colours = {"cloth": "#e04040", "pants": "#4060d0"}
    drawing = kit.paint(COLOURS | colours, body, trousers="#4060d0", poses=[pose])[pose]
    bare = without_arms(drawing, PHYSIQUES[body]).astype(int)
    hips = [_spot(drawing, drawing.joints[f"hip_{s}"]) for s in "rl"]
    low = int(max(h[1] for h in hips) + 0.02 * drawing.scale)
    red = (bare[low:, :, 0] > bare[low:, :, 2] + 60) & (bare[low:, :, 1] < 90) & (bare[low:, :, 3] > 200)
    assert red.sum() < 0.0004 * drawing.scale**2


def test_a_wrist_has_no_hole_between_bandage_and_hand() -> None:
    painted = kit.paint(COLOURS, "atletico", poses=["idle", "idle2", "walk1", "walk5"])
    for pose, drawing in painted.items():
        side = max("rl", key=lambda s: drawing.joints[f"wrist_{s}"][0])
        x, y = (int(v) for v in _spot(drawing, drawing.joints[f"wrist_{side}"]))
        near = int(0.04 * drawing.scale)
        solid = drawing.image[y - near:y + near, x - near:x + near, 3] > 60
        inside = closed(solid, 11) & ~solid
        assert inside.sum() < 0.0003 * drawing.scale**2, pose


def test_rings_are_drawn_on_the_hand_and_nowhere_else() -> None:
    assert jewels.asked("rei com anéis de ouro", {}) == {"rings": jewels.GOLD}
    whole = kit.paint(COLOURS, "atletico", poses=["idle", "jab"])
    for pose, drawing in jewels.wear(whole, {"rings": "#00ff00"}).items():
        new = (drawing.image != whole[pose].image).any(-1)
        assert 20 < new.sum() < 0.002 * drawing.scale**2, pose
        assert np.isin(whole[pose].limbs[new], (2, 3)).all(), pose  # type: ignore[index]


def test_the_ends_of_the_sash_are_the_same_in_every_pose() -> None:
    """The painter gave each pose its own ends, so they came and went while the fighter moved."""
    from spriteforge.fighter import ribbon

    colours = {"skin": "#c89a70", "hair": "#8a4a20", "cloth": "#2f6fcf", "cape": "#ff2222",
               "pants": "#2f6fcf"}
    names = ["idle", "guard", "walk1", "jab", "crouch", "side_kick"]
    for body in ("atletico", "feminino", "gigante", "leao", "crocodilo", "golem"):
        plain = kit.paint(colours, body, poses=set(names))
        tied = ribbon.wear(plain, "#ff2222")
        sizes = []
        for name in names:
            changed = (plain[name].image != tied[name].image).any(-1)
            assert changed.any(), (body, name)
            arms = np.isin(plain[name].limbs, [2, 3]) & (plain[name].image[..., 3] > 0)
            assert not (changed & arms).any(), (body, name)
            before, lay = tied[name].front  # without the arms the ends are whole
            whole = (lay(before.copy(), before[..., 3] > 0) != before).any(-1)
            sizes.append(whole.sum() / plain[name].scale ** 2)
        assert max(sizes) < 1.35 * min(sizes), (body, sizes)


def test_the_limb_maps_know_only_five_parts() -> None:
    """A sixth number left holes in the trousers of a fighter with the arm of another body."""
    for path in kit.FOLDER.glob("*/*.png"):
        with Image.open(path) as picture:
            assert int(np.asarray(picture).max() >> 4) <= 4, path


def test_the_own_arm_of_a_mixed_fighter_is_whole_behind_a_weapon() -> None:
    from spriteforge.fighter.puppet import LENDERS, Puppet

    colours = {"skin": "#c89a70", "hair": "#8a4a20", "cloth": "#2f6fcf", "pants": "#22aa22",
               "cape": "#dd2222"}
    dressed = kit.paint(colours, "atletico", poses=set(LENDERS))
    mixed = kit.lend(dressed, colours, "atletico", {"arm_near": "gorila"}, set(LENDERS))
    puppet = Puppet(mixed, PHYSIQUES["atletico"], {"arm_near": "gorila"})
    assert puppet.own is not None and puppet.own.twins
    other = kit.lend(dressed, colours, "atletico", {"arm_far": "gorila"}, set(LENDERS))
    assert Puppet(other, PHYSIQUES["atletico"], {"arm_far": "gorila"}).own is None


def test_no_piece_of_a_raised_arm_stays_before_the_nose() -> None:
    """The uppercut of a fighter with a borrowed arm had a long nose."""
    from spriteforge.fighter.puppet import Puppet

    colours = {"skin": "#c89a70", "hair": "#8a4a20", "cloth": "#2f6fcf", "pants": "#22aa22",
               "cape": "#dd2222"}
    poses = {"idle", "upper_2"}
    mixed = kit.lend(kit.paint(colours, "atletico", poses=poses), colours, "atletico",
                     {"arm_near": "gorila"}, poses)
    body = Puppet(mixed, PHYSIQUES["atletico"], {"arm_near": "gorila"}).pieces("upper_2").body
    pose = mixed["upper_2"]
    x = round(pose.ground[0] + (pose.joints["nose"][0] + 0.03) * pose.scale)
    y = round(pose.ground[1] - pose.joints["nose"][1] * pose.scale)
    reach = round(0.06 * pose.scale)
    assert not (body[y - reach:y + round(0.02 * pose.scale), x:x + 2 * reach, 3] > 128).any()


@pytest.mark.parametrize("body", gaze.BODIES)
def test_a_creature_has_eyes_of_the_colour_asked(body: str) -> None:
    """Only a small spot on the head changes, and never the teeth, the fur or the clothes."""
    plain = kit.paint(COLOURS, body, poses=["idle", "jab"])
    green = kit.paint({**COLOURS, "gaze": "#20e040"}, body, poses=["idle", "jab"])
    for pose, drawing in green.items():
        before = plain[pose].image[..., :3].astype(int)
        changed = np.abs(drawing.image[..., :3].astype(int) - before).max(-1) > 40
        assert 8 < changed.sum() < 0.012 * drawing.scale**2
        assert drawing.limbs is not None and (drawing.limbs[changed] == 1).mean() > 0.95
        red, high, blue = drawing.image[changed][:, :3].astype(int).T
        assert np.median(high - np.maximum(red, blue)) > 30


def test_a_new_hide_does_not_dye_the_eyes(tmp_path: Path) -> None:
    forge = SpriteForge(Settings(home=tmp_path))
    take = forge.fighter_take(GenerationRequest(
        task="fighter", backend="kit", prompt="demônio verde de olhos vermelhos", seed=1),
        only=["fight_idle"])
    body = take.frames[0].image.astype(int)
    top = body[: body.shape[0] // 2]
    red = (top[..., 0] > 150) & (top[..., 0] > 1.8 * top[..., 1]) & (top[..., 3] > 200)
    assert 5 < red.sum() < 0.01 * (top[..., 3] > 0).sum()


def test_white_trousers_show_no_blocks_in_the_shade() -> None:
    """The far leg of the crocodile was painted nearly black, and its few tones became squares."""
    made = kit.paint({**COLOURS, "pants": "#f0f0f0"}, "crocodilo", poses=["idle"])["idle"]
    assert made.stuff is not None and made.limbs is not None
    level = made.image[..., :3].astype(float).mean(-1)
    leg = (made.stuff == MADE_OF.index("cloth")) & (made.limbs == PARTS.index("legs") + 1)
    y, x = (int(v) for v in (made.image.shape[0] * 0.72, made.image.shape[1] * 0.60))
    patch = (slice(y - 14, y + 14), slice(x - 10, x + 10))
    assert leg[patch].all() and level[patch].std() < 5


@pytest.mark.parametrize("text, colour", [("lutadora de tênis vermelho", "#c23b3b"),
                                          ("lutador de chuteira verde", "#3f9a4a")])
def test_the_colour_of_the_shoes_stays_on_the_shoes(text: str, colour: str) -> None:
    assert read_colors(text) == ({"boots": colour}, None)
    assert read_colors("jogador de tênis de mesa azul")[1]


def test_trainers_have_a_white_sole_and_no_specks() -> None:
    poses = ["idle", "jump_up", "fall_2", "axe_1", "sweep"]
    plain = kit.paint(COLOURS, "atletico", poses=poses)
    shod, sport = (clothes.wear(plain, {"shoes": "#c02020"}, rubber=r) for r in (False, True))
    for pose in poses:
        dark, white = shod[pose], sport[pose]
        solid = (dark.image[..., 3] > 128, plain[pose].image[..., 3] > 128)
        assert len(pieces(solid[0])[1]) <= len(pieces(solid[1])[1]), pose
        sole = (white.image != dark.image).any(-1) & (white.image[..., :3].min(-1) > 120)
        assert sole.sum() > 0.0008 * white.scale**2, pose
        assert white.limbs is not None and (white.limbs[sole] == PARTS.index("legs") + 1).mean() > 0.9
    assert footwear.sporty("lutador de tênis azul") and not footwear.sporty("lutador de botas")


def test_a_pony_tail_that_flies_up_stays_on_the_head_under_a_hat() -> None:
    before = {"spin_3": kit.paint(COLOURS, "feminino", poses=["spin_3"])["spin_3"]}
    after = headgear.wear(before, ["chapeu_cozinheiro"], COLOURS, "feminino")["spin_3"]
    _, sizes = pieces(after.image[..., 3] > 128)
    assert (sizes > 200).sum() == 1


def test_the_mouth_behind_a_fist_is_whole_when_the_arm_leaves() -> None:
    drawings = kit.paint(COLOURS, "pesado", poses=["idle", "run2", "high_kick"], head="careca")
    head = Puppet(drawings, PHYSIQUES["pesado"]).pieces("high_kick").head[..., 3] > 128
    nose = drawings["high_kick"]
    x = round(nose.ground[0] + nose.joints["nose"][0] * nose.scale)
    y = round(nose.ground[1] - nose.joints["nose"][1] * nose.scale)
    mouth = head[y + 10:y + 20, x:x + 10]
    assert mouth.all(), (~mouth).sum()


def test_dark_trousers_stay_dark_behind_a_hand_above_a_white_apron() -> None:
    drawings = kit.paint(COLOURS | {"cloth": "#30323c"}, "pesado", poses=["idle", "run2", "high_kick"])
    dressed = skirt.wear(drawings, skirt.Skirt("avental", "#f0ece4", 0.9))
    body = Puppet(dressed, PHYSIQUES["pesado"]).pieces("high_kick").body
    pose = dressed["high_kick"]
    assert pose.limbs is not None
    hand = (pose.limbs == 3) & (np.arange(body.shape[1]) > pose.ground[0])
    seen = hand & (body[..., 3] > 200)
    assert seen.sum() > 200
    assert np.median(body[seen][:, :3].max(-1)) < 90


@pytest.mark.parametrize(("text", "body"), [
    ("espadachim loira com espada", "feminino"), ("ninja ruiva", "feminino"),
    ("samurai de barba ruiva", "atletico"), ("pirata loiro", "atletico")])
def test_the_ending_of_a_word_tells_a_woman_from_a_man(text: str, body: str) -> None:
    assert physique_of(text).name == body


def test_the_sash_of_a_giant_hangs_from_his_sash_in_a_high_kick() -> None:
    drawing = kit.paint(COLOURS, "gigante", poses=["high_kick"])["high_kick"]
    assert drawing.stuff is not None
    knot = ribbon._knot(drawing, "high_kick").spot
    y, x = np.nonzero(drawing.stuff == MADE_OF.index("belt"))
    assert np.hypot(x - knot[0], y - knot[1]).min() < 0.02 * drawing.scale


def test_no_shreds_of_a_sash_show_on_a_skirt_in_a_kick() -> None:
    drawings = kit.paint(COLOURS, "pesado", poses=["idle", "side_kick", "high_kick"])
    dressed = skirt.wear(drawings, skirt.Skirt("avental", "#f0ece4", 0.9))
    sash = MADE_OF.index("belt")
    for pose in ("side_kick", "high_kick"):
        assert (drawings[pose].stuff == sash).any()
        assert not (dressed[pose].stuff == sash).any(), pose
    assert (dressed["idle"].stuff == sash).sum() > 1000  # standing, the whole sash is there


def test_nothing_floats_before_the_nose_when_the_shoulder_leaves_the_chin() -> None:
    drawings = kit.paint(COLOURS, "pesado", poses=["idle", "side_kick", "run2"], head="careca")
    body = Puppet(drawings, PHYSIQUES["pesado"]).pieces("side_kick").body
    kick = drawings["side_kick"]
    x = round(kick.ground[0] + (kick.joints["nose"][0] + 0.05) * kick.scale)
    y = round(kick.ground[1] - kick.joints["nose"][1] * kick.scale)
    ahead = body[y - 10:y + 10, x:, 3]
    assert not ahead.any()


def test_the_far_elbow_does_not_stick_out_behind_a_back_that_leans() -> None:
    joints = {"neck": (-0.2, 0.8), "nose": (-0.15, 0.85), "hip_r": (0.0, 0.5), "hip_l": (0.0, 0.5),
              "elbow_l": (-0.1, 0.55), "wrist_l": (0.2, 0.7)}
    spots = {name: np.array([*spot, 0.0]) for name, spot in joints.items()}
    chest, arm = np.zeros((20, 40, 4), np.float32), np.zeros((20, 40, 4), np.float32)
    chest[5:, 15:25] = arm[:, 5:35] = 255
    shown = _before_back(Layer(arm, 0, 0), Layer(chest, 0, 0, True), spots, "l").pixels[..., 3]
    assert not shown[5:, :15].any()  # behind the back
    assert (shown[5:, 15:35] == 255).all()
    assert (shown[:5, 5:35] == 255).all()  # a fist above the shoulder
    spots["wrist_l"][0] = -0.4  # an arm that swings back stays whole
    assert (_before_back(Layer(arm, 0, 0), Layer(chest, 0, 0, True), spots, "l").pixels == arm).all()


def test_the_jacket_ends_at_the_sash_also_behind_a_lowered_arm() -> None:
    drawing = kit.paint(COLOURS | {"cloth": "#f0f0f0"}, "pesado", poses=["idle", "run2", "high_kick"],
                        trousers="#3a5a90")
    body = Puppet(drawing, PHYSIQUES["pesado"]).pieces("high_kick").body
    pose = drawing["high_kick"]
    assert pose.stuff is not None
    trousers = (body[..., 3] > 200) & (body[..., 2] > body[..., 0].astype(int) + 40)
    assert not trousers[180:235, 90:150].any()  # nothing blue on the shirt
    white = (body[..., 3] > 200) & (body[..., :3].min(-1) > 190)
    assert not white[258:, 100:180].any()  # nor white on the sash and below


def test_a_bare_giant_who_leans_back_has_no_ribs_beside_his_arm() -> None:
    drawings = bare(kit.paint(COLOURS, "gigante", poses=["guard", "side_kick"]), "gigante")
    ribs = {}
    for pose in ("guard", "side_kick"):
        muscles = drawings[pose].relief
        assert muscles is not None
        front, rear = muscles.keywords["front"], muscles.keywords["rear"]
        up, side, _ = chest_frame(drawings[pose])
        across = (side - rear) / (front - rear)
        there = (up > 0.42) & (up < 0.54) & (across > 0.24) & (across < 0.34)
        ribs[pose] = float((muscles(drawings[pose]) < 0.4)[there].mean())
    assert ribs["guard"] > 0.05 and ribs["side_kick"] == 0, ribs


def test_the_nape_does_not_move_with_the_arm():
    """Skin behind the neck was taken for a bit of the upper arm and rose above the shoulder with it."""
    puppet = Puppet(kit.paint(COLOURS, "pesado"), PHYSIQUES["pesado"])
    drawing = puppet.drawings["jump_up"]
    joints = drawing.joints
    side = near_side(joints)
    nape = _from_line(drawing, joints["neck"], joints["ear_r"])
    arm = _from_line(drawing, joints[f"shoulder_{side}"], joints[f"elbow_{side}"])
    near = puppet.pieces("jump_up").near[..., 3] > 128
    assert (near & (drawing.stuff == MADE_OF.index("skin")) & (nape < .8 * arm)).sum() < 40


def test_the_jacket_has_no_corner_behind_a_shoulder_that_moves():
    drawing = kit.paint(COLOURS, "pesado", poses=["jump_up"])["jump_up"]
    solid = without_arms(drawing, PHYSIQUES["pesado"])[..., 3] > 0
    assert solid[95, 45]  # the shoulder is there
    assert not solid[84:87, 38:42].any()


def test_an_arm_raised_before_the_face_stays_whole():
    puppet = Puppet(kit.paint(COLOURS, "pesado"), PHYSIQUES["pesado"])
    drawing, arm = puppet.drawings["upper_2"], puppet.pieces("upper_2").near
    side = near_side(drawing.joints)
    for one, two in (("shoulder", "elbow"), ("elbow", "wrist")):
        for share in (.2, .4, .6, .8):
            start, end = (drawing.joints[f"{n}_{side}"] for n in (one, two))
            spot = start * (1 - share) + end * share
            x = round(drawing.ground[0] + spot[0] * drawing.scale)
            assert arm[round(drawing.ground[1] - spot[1] * drawing.scale), x, 3] > 128, (one, share)


@pytest.mark.parametrize("body", ["feminino", "atletico"])
def test_the_back_behind_an_arm_has_no_step(body):
    """Where the arm was, the back went in by a hand's width and came out again at the elbow."""
    drawing = kit.paint(COLOURS, body, poses=["idle"])["idle"]
    solid = without_arms(drawing, PHYSIQUES[body])[..., 3] > 0
    shoulder, hip = (round(drawing.ground[1] - drawing.joints[n][1] * drawing.scale)
                     for n in ("shoulder_r", "hip_r"))
    edge = solid[shoulder:round(shoulder + (hip - shoulder) * .8)].argmax(1)
    assert np.abs(np.diff(edge)).max() < 8
