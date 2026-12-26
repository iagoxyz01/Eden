"""From a card to a character that an engine can play, without the studio."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from collections.abc import Iterator
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from spriteforge.adapters import ADAPTERS
from spriteforge.adapters.testbed import run
from spriteforge.api.app import create_app
from spriteforge.cli import app as cli
from spriteforge.compiler.bundle import Bundle
from spriteforge.compiler.check import check
from spriteforge.compiler.gameplay import Tuning, to_ticks
from spriteforge.compiler.graph import affected
from spriteforge.config import Settings
from spriteforge.contracts.models import CharacterSpec
from spriteforge.contracts.schemas import CONTRACTS, IncompatibleVersion, json_schema, load, problems
from spriteforge.domain.metadata import GenerationRequest
from spriteforge.engine import SpriteForge
from spriteforge.fighter import kit
from spriteforge.fighter.anatomy import in_words
from spriteforge.fighter.hybrid import parts_of
from spriteforge.fighter.keyposes import KEY_POSES, STAND_INS
from spriteforge.fighter.kit import FOLDER, MADE_OF, dye
from spriteforge.fighter.physique import DEFAULT, PHYSIQUES, physique_of
from spriteforge.intelligence import card as cards
from spriteforge.intelligence import prose, web
from spriteforge.intelligence.canon import Canon, Locked
from spriteforge.intelligence.card import CardRejected, read_card
from spriteforge.intelligence.look import look_of
from spriteforge.intelligence.ocr import Line, TextReader, join_rows
from spriteforge.intelligence.web import Wikipedia
from spriteforge.jobs.queue import CharacterTask, Job, JobStatus, LocalJobQueue
from spriteforge.pixel.pipeline import Rgba
from spriteforge.production import NotApproved, Production
from spriteforge.storage.artifacts import NotFound

CARD = """Nome: Kael Veyra
Classe: lutador de karatê
Cabelo: branco espetado
Olhos: azuis
Roupa: quimono azul sem mangas
Arma: nenhuma
"""
MOVES = ["fight_idle", "light_punch", "heavy_kick", "special_projectile", "hit_high", "hit_heavy"]


class FakeReader(TextReader):
    name = "fake"

    def available(self) -> tuple[bool, str]:
        return True, "ready"

    def read(self, image: Rgba) -> list[Line]:
        return [Line(text, 0.9) for text in CARD.splitlines()]


def encyclopedia(url: str) -> bytes:
    page = {"title": "Samurai", "fullurl": "https://example.org/samurai", "index": 1,
            "extract": "O samurai usa cabelo preto preso. A arma do samurai era a espada."}
    return json.dumps({"query": {"pages": [page]}}).encode()


def factory(home: Path) -> Production:
    forge = SpriteForge(Settings(home=home))
    return Production(
        forge, Canon(forge.workspace, FakeReader(), Wikipedia(("pt",), encyclopedia)))


def card_png() -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.full((80, 60, 3), 200, np.uint8)).save(out, "PNG")
    return out.getvalue()


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Production:
    """One character, produced from a card once and only read by the tests."""
    made = factory(tmp_path_factory.mktemp("made"))
    made.canon.create(character_id="kael")
    made.canon.add_source("kael", card_png(), "card.png")
    made.canon.analyze("kael")
    made.canon.approve("kael")
    made.produce("kael", MOVES)
    return made


# --- contracts ----------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CONTRACTS))
def test_schemas_are_versioned(name: str) -> None:
    schema = json_schema(name)
    assert schema["$id"].startswith(f"spriteforge:{name}:")
    assert "schema_version" in schema["properties"]


def test_other_major_version_is_refused() -> None:
    part = {"stable_id": "a"}
    spec = CharacterSpec.model_validate({**part, "visual": part, "combat": part})
    document = spec.model_dump(mode="json")
    assert load("character-spec", document).stable_id == "a"
    with pytest.raises(IncompatibleVersion):
        load("character-spec", {**document, "schema_version": "99.0.0"})
    assert problems("character-spec", {**document, "stable_id": 5})


# --- cards --------------------------------------------------------------------------------
def test_card_kinds_are_found_by_content() -> None:
    assert read_card(CARD.encode(), "x.png").kind == "text"
    assert read_card(b'{"name": "Kael"}').kind == "json"
    assert read_card(card_png(), "x.pdf", FakeReader()).lines[0].text == "Nome: Kael Veyra"
    for bad in (b"\x00\x01\x02", b"{broken", b"MZ\x90\x00\xff\xfe"):
        with pytest.raises(CardRejected):
            read_card(bad)


def test_mixed_pdf_reads_scans_in_page_order(monkeypatch: pytest.MonkeyPatch) -> None:
    class Reader(FakeReader):
        def read(self, image: Rgba) -> list[Line]:
            return [Line("Roupa: azul", 0.9)]

    def mixed(card: cards.Card, data: bytes, max_pixels: int) -> list[list[Line]]:
        card.pages = [np.zeros((8, 8, 4), np.uint8) for _ in range(3)]
        return [[Line("Nome: Brisa", 1)], [], [Line("Arma: espada", 1)]]

    monkeypatch.setattr(cards, "_read_pdf", mixed)
    found = read_card(b"%PDF-1.7", "mixed.pdf", Reader())
    assert [line.text for line in found.lines] == ["Nome: Brisa", "Roupa: azul", "Arma: espada"]
    without_ocr = read_card(b"%PDF-1.7", "mixed.pdf")
    assert [line.text for line in without_ocr.lines] == ["Nome: Brisa", "Arma: espada"]
    assert any("páginas sem texto extraível (2)" in warning for warning in without_ocr.warnings)


def test_pieces_on_one_row_are_joined() -> None:
    lines = join_rows([(10, 20, 60, 90, "azul", 0.8), (11, 21, 0, 50, "Roupa:", 0.9),
                       (40, 50, 0, 50, "Fim", 1.0)])
    assert [line.text for line in lines] == ["Roupa: azul", "Fim"]


def test_card_becomes_a_draft_with_evidence(tmp_path: Path) -> None:
    canon = factory(tmp_path).canon
    canon.create(character_id="kael")
    canon.add_source("kael", card_png(), "card.png")
    spec = canon.analyze("kael")
    assert spec.status == "draft" and spec.name == "Kael Veyra"
    hair = spec.attributes()["hair"]
    assert hair.value == "branco espetado" and hair.source == "card"
    assert any(e.id == hair.evidence_id and "branco" in e.text for e in spec.evidence)


def drawn_card(**colours: str) -> Rgba:
    """A painted fighter of the program on the plain background of a card."""
    look = {"skin": "#f0c8a8", "hair": "#c2562a", "cloth": "#3f9a4a", "pants": "#3f9a4a",
            "cape": "#e0ac35", "gloves": "#dee8f0"} | colours
    figure = Image.fromarray(kit.paint(look, "feminino", poses=["idle"])["idle"].image)
    card = Image.new("RGBA", (800, 1000), (60, 66, 90, 255))
    card.alpha_composite(figure, (150, 200))
    return np.asarray(card)


def test_colours_of_the_drawing_fill_what_the_card_does_not_say(tmp_path: Path) -> None:
    class Quiet(FakeReader):
        def read(self, image: Rgba) -> list[Line]:
            return [Line("Nome: Brisa", 0.9), Line("Cabelo: azul curto", 0.9)]

    forge = SpriteForge(Settings(home=tmp_path))
    canon = Canon(forge.workspace, Quiet(), Wikipedia(("pt",), encyclopedia))
    out = io.BytesIO()
    Image.fromarray(drawn_card()).save(out, "PNG")
    canon.create(character_id="brisa")
    canon.add_source("brisa", out.getvalue(), "card.png")
    spec = canon.analyze("brisa")
    found = spec.attributes()
    assert found["hair"].value == "azul curto"  # words come before colours
    assert (found["skin"].value, found["outfit"].value) == ("pele clara", "roupa verde")
    assert found["skin"].source == "inferred" and found["skin"].confidence < 0.5
    assert any("palpite" in w for w in spec.warnings)


def test_card_uses_a_later_pdf_page_with_a_visible_character(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mixed(card: cards.Card, data: bytes, max_pixels: int) -> list[list[Line]]:
        card.pages = [np.full((80, 60, 4), 255, np.uint8), drawn_card()]
        return [[Line("Nome: Brisa", 1)], [Line("Classe: lutadora", 1)]]

    monkeypatch.setattr(cards, "_read_pdf", mixed)
    made = factory(tmp_path)
    made.canon.create(character_id="brisa")
    made.canon.add_source("brisa", b"%PDF-1.7", "mixed.pdf")
    spec = made.canon.analyze("brisa")
    assert spec.attributes()["outfit"].value == "roupa verde"
    assert any("página 2" in e.text and e.source == "inferred" for e in spec.evidence)
    with Image.open(tmp_path / "characters" / "brisa" / "references" / "card.png") as image:
        assert image.size == (800, 1000)


def test_a_look_is_only_told_when_there_is_a_face() -> None:
    assert dict(look_of(drawn_card()).items()) == {
        "skin": "pele clara", "hair": "cabelo ruivo", "outfit": "roupa verde"}
    dark = dict(look_of(drawn_card(skin="#7a4a30", hair="#e4e4ea", cloth="#c23b3b",
                                   pants="#c23b3b")).items())
    assert dark == {"skin": "pele negra", "hair": "cabelo branco", "outfit": "roupa vermelha"}
    parchment = np.full((300, 200, 4), (226, 196, 150, 255), np.uint8)
    assert not look_of(parchment).items()
    gorilla = kit.paint({"skin": "#e0b088", "hair": "#302028", "cloth": "#3a68c4", "pants": "#3a68c4",
                         "cape": "#c23b3b", "gloves": "#dee8f0"}, "gorila", poses=["idle"])["idle"]
    assert not look_of(gorilla.image).items()


def test_a_typed_description_reaches_the_generator_whole(tmp_path: Path) -> None:
    canon = factory(tmp_path).canon
    text = "Lutadora de fogo com espada, braço de gorila e cabelo ruivo longo"
    assert canon.create(text=text, character_id="a").prompt == text
    assert canon.edit("a", {"hair": "azul curto"}).prompt == (
        "lutadora de fogo com espada, braco de gorila e cabelo azul curto")
    assert canon.edit("a", {"weapon": None}).prompt == (
        "lutadora de fogo, braco de gorila e cabelo azul curto")
    assert canon.edit("a", {"skin": "morena"}).prompt.endswith("cabelo azul curto, pele morena")
    labelled = canon.create(text="Nome: Kael\nCabelo: branco\nArma: espada", character_id="b")
    assert labelled.prompt == "cabelo branco, espada"


def test_approved_attributes_need_confirmation(tmp_path: Path) -> None:
    canon = factory(tmp_path).canon
    canon.create(text=CARD, character_id="kael")
    canon.approve("kael")
    with pytest.raises(Locked):
        canon.edit("kael", {"hair": "preto"})
    assert canon.edit("kael", {"hair": "preto"}, unlock=True).attributes()["hair"].value == "preto"
    first = canon.revisions("kael")[0]
    canon.undo("kael")
    assert canon.get("kael").attributes()["hair"].value == "branco espetado"
    assert first in canon.revisions("kael")


def test_research_stays_apart_until_accepted(tmp_path: Path) -> None:
    canon = factory(tmp_path).canon
    canon.create(text=CARD, character_id="kael")
    before = canon.get("kael")
    found = canon.research("kael", "samurai")
    assert canon.get("kael") == before
    assert {c.attribute for c in found.conflicts} >= {"weapon"}
    assert all(e.url and e.text for e in found.evidence)
    after = canon.accept("kael", ["weapon"])
    assert after.attributes()["weapon"].source == "web"
    assert after.attributes()["hair"] == before.attributes()["hair"]


def library_of_names(url: str) -> bytes:
    """Answers like Wikipedia and Wikidata for one made-up character."""
    asked = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
    if asked["action"] == "wbgetentities":
        if asked["props"] == "claims":
            claim = {"mainsnak": {"datavalue": {"value": {"id": "Q9"}}}}
            return json.dumps({"entities": {"Q7": {"claims": {"P1884": [claim]}}}}).encode()
        return json.dumps({"entities": {"Q9": {"labels": {"pt": {"value": "cabelo ruivo"}}}}}).encode()
    page = {"title": "Ryza Tanaka", "fullurl": "https://example.org/ryza", "index": 2,
            "pageprops": {"wikibase_item": "Q7"}, "extract": "Ryza Tanaka nasceu em uma ilha."}
    if "titles" in asked:
        page["extract"] += ("\n== Luta ==\nEla treina capoeira e usa uma lança. "
                            "É capaz de lançar bolas de fogo. Sua personalidade é calma.")
        return json.dumps({"query": {"pages": [page]}}).encode()
    other = {"title": "Ilha", "fullurl": "https://example.org/ilha", "index": 1,
             "extract": "Na ilha há um cavaleiro com espada."}
    return json.dumps({"query": {"pages": [other, page]}}).encode()


PROSE = """Tamiro Ishi (田; c. 1584 – 13 de junho de 1645) foi um espadachim e ronin do Japão.
Ele nunca cortou o cabelo, segundo a lenda. O poder de Ieyasu no Japão crescia.
Tamiro lutava com duas espadas. Sua espada era longa, e a espada curta ficava na outra mão.
Ele tinha cabelos longos e pretos e uma cicatriz na testa. Era capaz de cortar uma flecha no ar.
Seu livro saiu pela Arms and Armour Press, e as mudanças foram scarce.
== Na cultura popular ==
No filme ele tem olhos verdes, usa um machado e luta kung fu.
=== Jogos ===
Ele veste um casaco azul.
"""


def test_a_page_is_read_as_prose_and_not_as_a_card() -> None:
    got: dict[str, list[str]] = {}
    for told in prose.read("Tamiro Ishi", PROSE):
        got.setdefault(told.attribute, []).append(told.value)
    assert got["weapon"] == ["duas espadas"] and got["hair"] == ["cabelos longos e pretos"]
    assert got["face"] == ["cicatriz na testa"] and "ronin" in got["archetype"][0]
    assert got["abilities"] == ["cortar uma flecha no ar"]
    assert got["origin"][0].endswith("ronin do Japão.") and "1584" not in got["origin"][0]
    assert not {"eyes", "outfit", "combat_style", "accessories", "personality"} & set(got)


@pytest.mark.parametrize(("sentence", "powers"), [
    ("He survived the sacred fire of the furnace and gained great power.", []),
    ("She has the power to control fire and the wind.", ["Fogo"]),
    ("Ele tem poder sobre o gelo.", ["Gelo"]), ("Ela lança raios pelas mãos.", ["Raio"]),
])
def test_only_what_is_mastered_is_a_power(sentence: str, powers: list[str]) -> None:
    told = prose.read("Tamiro", f"Tamiro is a hero. {sentence}")
    assert [t.value for t in told if t.attribute == "powers"] == powers


def test_what_a_course_asks_for_is_no_ability() -> None:
    page = "Tamiro is a hero. Students on the course must be able to read his old documents."
    assert not [t for t in prose.read("Tamiro", page) if t.attribute == "abilities"]


def test_a_power_handed_to_somebody_is_no_ability() -> None:
    page = "Tamiro is a hero. The master taught this power to the monkey to give him a style of flying."
    assert not [t for t in prose.read("Tamiro", page) if t.attribute == "abilities"]


def test_a_busy_site_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def busy(request: Any, timeout: float) -> Any:
        calls.append(request.get_header("User-agent"))
        if len(calls) < 3:
            raise HTTPError(request.full_url, 429, "Too Many Requests", Message(), None)
        return io.BytesIO(b"{}")

    monkeypatch.setattr(web, "PATIENCE", (0.0, 0.0))
    monkeypatch.setattr(web.urllib.request, "urlopen", busy)
    assert web.fetch("https://example.org") == b"{}" and len(calls) == 3
    assert "spriteforge" not in str(calls).lower()
    calls.clear()
    monkeypatch.setattr(web, "PATIENCE", ())
    with pytest.raises(web.SearchFailed, match="esperar"):
        web.fetch("https://example.org")


def test_research_on_a_name_becomes_a_character(tmp_path: Path) -> None:
    canon = factory(tmp_path).canon
    canon.provider = Wikipedia(("pt",), library_of_names)
    found = canon.look_up("Ryza")
    got = {k: a.value for k, a in found.attributes.items()}
    assert got["hair"] == "cabelo ruivo" and got["combat_style"] == "capoeira"
    assert got["powers"] == ["Fogo"] and got["weapon"] == "lança"
    assert str(got["origin"]).startswith("Ryza Tanaka nasceu") and "calma" in str(got["personality"])
    assert found.attributes["hair"].confidence > found.attributes["weapon"].confidence
    assert not canon.all()  # nothing is a character before a person chooses

    spec = canon.adopt(found.character_id, ["hair", "powers", "combat_style"], "Rubra")
    assert spec.name == "Rubra" and spec.status == "draft"
    assert set(spec.attributes()) == {"name", "hair", "powers", "combat_style"}
    assert all(e.url for e in spec.evidence)
    with pytest.raises(NotFound):
        canon.adopt("src_nothing", ["hair"])


# --- compiler -----------------------------------------------------------------------------
def test_ticks_do_not_drift() -> None:
    assert sum(to_ticks([33] * 60)) == round(33 * 60 * 60 / 1000)


def test_a_new_weapon_keeps_the_body() -> None:
    redo = affected(["weapon"])
    assert redo and set(affected(["personality"])).isdisjoint(redo)


def test_generation_waits_for_approval(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=CARD, character_id="kael")
    with pytest.raises(NotApproved):
        made.animation_request("kael")
    with pytest.raises(NotApproved):
        made.compile("kael")
    made.canon.approve("kael")
    with pytest.raises(NotFound):
        made.compile("kael")


def test_package_is_complete_and_does_not_depend_on_an_engine(made: Production) -> None:
    bundle = made.bundle("kael")
    assert check(bundle) == []
    names = set(bundle.files)
    assert {"manifest.json", "state_machine.json", "physics/hitboxes.json",
            "physics/hurtboxes.json", "license.json"} <= names, sorted(names)
    assert not [n for n in names if n.endswith((".tres", ".tscn", ".cs", ".gd"))]
    punch = bundle.animations()["light_punch"].gameplay
    assert punch and punch.startup_frames and punch.active_frames and punch.recovery_frames
    assert len(bundle.effects()) >= 2


def test_compiling_again_writes_nothing(made: Production) -> None:
    time.sleep(1.1)  # the effects are drawn again, later than the first time
    again = made.compile("kael")
    assert again["written"] == 0 and again["kept"] > 10


def test_damaged_packages_are_found(made: Production) -> None:
    whole = made.bundle("kael").files
    for path in ("physics/hitboxes.json", next(n for n in whole if n.endswith(".png"))):
        assert check(Bundle({**whole, path: whole[path] + b" "}))
        assert check(Bundle({k: v for k, v in whole.items() if k != path}))


def test_testbed_plays_the_package(made: Production) -> None:
    me, foe = run(made.bundle("kael"), {5: "input_light_punch"}, 60)
    assert foe.health < 100 and me.health == 100
    assert me.state == me.machine.initial


@pytest.mark.parametrize("adapter", list(ADAPTERS))
def test_adapters_only_translate(made: Production, adapter: str) -> None:
    before = dict(made.bundle("kael").files)
    files = made.export("kael", adapter).files
    assert files and all(not n.startswith(("/", "..")) and "\\" not in n for n in files)
    assert made.bundle("kael").files == before


def test_render_recipe_changes_backend_without_reusing_the_old_spec(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=CARD, character_id="kael")
    made.canon.approve("kael")
    original = made.render_spec("kael", backend="procedural")
    same = made.render_spec("kael", backend="procedural")
    assert same == original
    changed = made.render_spec("kael", backend="mock")
    assert changed.backend == "mock" and changed.version > original.version
    assert changed.seed == original.seed and changed.body == original.body
    assert made.render_spec("kael", backend="mock") == changed


def test_package_sources_stay_with_the_current_character_and_recipe(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=CARD, character_id="kael")
    made.canon.approve("kael")
    options = {"backend": "procedural", "size": 128}
    sheet = made.forge.generate(made.model_sheet_request("kael", **options))
    made.forge.approve_references(sheet.asset_id)
    idle = made.forge.generate(made.animation_request("kael", ["fight_idle"], **options))
    hit = made.forge.generate(made.animation_request("kael", ["light_punch"], **options))
    clips, reference = made.sources("kael")
    assert {s.meta.asset_id for s in clips} == {idle.asset_id, hit.asset_id}
    assert reference and reference.meta.asset_id == sheet.asset_id

    # A change in size must not mix one new move with old, incompatible moves.
    new = made.forge.generate(made.animation_request(
        "kael", ["fight_idle"], backend="procedural", size=96))
    clips, reference = made.sources("kael")
    assert [s.meta.asset_id for s in clips] == [new.asset_id]
    assert reference is None

    # An edited, approved identity is not the same as the previously rendered one.
    made.canon.edit("kael", {"hair": "preto"}, unlock=True)
    made.canon.approve("kael")
    assert made.sources("kael") == ([], None)
    with pytest.raises(NotFound, match="configuração atuais"):
        made.compile("kael")


def test_reference_approval_refuses_a_stale_model_sheet(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=CARD, character_id="kael")
    made.canon.approve("kael")
    sheet = made.forge.generate(made.model_sheet_request("kael", backend="procedural", size=96))
    current = made.render_spec("kael", backend="procedural", size=128)
    with pytest.raises(ValueError, match="gere uma model sheet atual"):
        made.forge.approve_references(sheet.asset_id)
    assert made.workspace.load_character("kael") == current


def test_compatible_partial_updates_preserve_other_animations(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=CARD, character_id="kael")
    made.canon.approve("kael")
    options = {"backend": "procedural", "genre": "plataforma"}
    old = made.forge.generate(made.animation_request("kael", ["idle", "walk"], **options))
    fresh = made.forge.generate(made.animation_request("kael", ["walk"], **options))
    clips, _ = made.sources("kael")
    by_asset = {s.meta.asset_id: {f.animation for f in s.meta.frames} for s in clips}
    assert by_asset == {old.asset_id: {"idle"}, fresh.asset_id: {"walk"}}


def test_partial_direction_updates_keep_other_directions(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=CARD, character_id="kael")
    made.canon.approve("kael")
    request = made.animation_request("kael", ["idle", "walk"], backend="procedural", genre="rpg")
    old = made.forge.generate(GenerationRequest.model_validate({
        **request.model_dump(mode="json"), "directions": ["S", "N"]}))
    fresh = made.forge.generate(GenerationRequest.model_validate({
        **request.model_dump(mode="json"), "directions": ["N"], "animations": ["walk"]}))
    clips, _ = made.sources("kael")
    by_asset = {s.meta.asset_id: {(f.animation, f.direction) for f in s.meta.frames} for s in clips}
    assert by_asset == {old.asset_id: {("idle", "S"), ("idle", "N"), ("walk", "S")},
                        fresh.asset_id: {("walk", "N")}}
    made.compile("kael")
    assert set(made.bundle("kael").animations()) == {"idle_S", "idle_N", "walk_S", "walk_N"}
    repaired = made.repair("kael", "walk_N", [0])
    assert len(repaired["redone"]) == 1
    assert set(made.bundle("kael").animations()) == {"idle_S", "idle_N", "walk_S", "walk_N"}


def test_consistent_mode_explicitly_requires_a_complete_fighter(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=CARD, character_id="kael")
    made.canon.approve("kael")
    with pytest.raises(ValueError, match="CONSISTENT pinta personagens de"):
        made.animation_request("kael", mode="CONSISTENT", genre="plataforma")
    with pytest.raises(ValueError, match="não aceita uma lista"):
        made.animation_request("kael", ["idle"], mode="CONSISTENT")


def test_designer_numbers_reach_the_package(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=CARD, character_id="kael")
    made.canon.approve("kael")
    made.produce("kael", ["fight_idle", "light_punch"])
    made.tune("kael", "light_punch", Tuning(damage=42, hitstop_frames=9))
    changed = made.compile("kael")
    play = made.bundle("kael").animations()["light_punch"].gameplay
    assert play and (play.damage, play.hitstop_frames) == (42, 9)
    assert changed["written"] == 2  # this animation and the manifest
    made.canon.edit("kael", {"weapon": "espada"}, unlock=True)
    assert made.pending("kael")["changed"] == ["weapon"]
    # Deleting the last sprite keeps the reviewed character; deleting the character takes all.
    for asset in made.workspace.list_assets():
        made.workspace.delete_asset(asset.asset_id)
    assert made.canon.exists("kael")
    made.workspace.delete_character("kael")
    assert not made.canon.exists("kael") and not (tmp_path / "bundles" / "kael").exists()


def test_painted_fighter_without_a_model(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=f"{CARD.replace('azul sem', 'vermelho sem')}\nPoderes: gelo\n"
                      "Golpes: Palma Glacial, Mordida do Lobo", character_id="kael")
    made.canon.approve("kael")
    request = made.animation_request("kael", mode="CONSISTENT")
    assert request.task == "fighter" and "Palma Glacial" in request.talents
    result = made.forge.generate(request)
    assert result.metadata.backend == "kit" and len({f.animation for f in result.metadata.frames}) > 50
    package = made.compile("kael")
    assert package["animations"] > 50
    assert {"bite", "double_palm"} <= {f.animation for f in result.metadata.frames}
    assert "elemento gelo" in " ".join(result.metadata.warnings)
    assert "Palma Glacial" in made.forge.playtest([result.asset_id])
    recipe = made.bundle("kael").manifest.recipe
    assert (recipe.mode, recipe.model) == ("CONSISTENT", "spriteforge/fighter-kit")


def test_painted_poses_have_no_loose_pieces() -> None:
    ready = {p.name for p in FOLDER.iterdir()}
    assert ready <= set(PHYSIQUES) and DEFAULT in ready
    poses = sorted(FOLDER.glob("*/*.webp"))
    for body in ready:  # poses that came later may still be on their way
        assert set(KEY_POSES) - set(STAND_INS) <= {p.stem for p in poses if p.parent.name == body}
    for path in poses:
        with Image.open(path) as image:
            solid = image.getchannel("A").reduce(3).point(lambda a: 255 if a > 40 else 0)
        body = Image.new("L", (solid.width + 2, solid.height + 2))
        body.paste(solid, (1, 1))
        start = next(i for i, a in enumerate(body.tobytes()) if a)
        ImageDraw.floodfill(body, (start % body.width, start // body.width), 100)
        loose = body.tobytes().count(255)
        assert loose < 5, f"{path.parent.name}/{path.stem}: {loose}"


def test_body_and_height_come_from_the_character(tmp_path: Path) -> None:
    made = factory(tmp_path)
    made.canon.create(text=f"{CARD}\nCorpo: gigante\nAltura: 2,20 m", character_id="titan")
    made.canon.approve("titan")
    tall = made.forge.generate(made.animation_request("titan", mode="CONSISTENT")).metadata
    small = made.forge.generate(made.animation_request(
        "titan", mode="CONSISTENT", physique="baixinho", stature=0.7)).metadata

    def size(meta: Any) -> int:
        idle = next(f for f in meta.frames if f.animation == "fight_idle")
        assert idle.bbox
        return int(idle.bbox[3] - idle.bbox[1])

    assert size(tall) > 1.5 * size(small)
    with pytest.raises(ValueError, match="físico desconhecido"):
        made.forge.generate(GenerationRequest(task="fighter", prompt="x", physique="nada"))


def test_dye_keeps_light_and_leaves_other_parts() -> None:
    image = np.zeros((1, 3, 4), np.uint8)
    image[0] = [[20, 40, 90, 255], [10, 20, 45, 255], [5, 5, 5, 255]]
    parts = np.array([[MADE_OF.index("cloth"), MADE_OF.index("cloth"), 0]], np.uint8)
    out = dye(image, parts, {"cloth": "#ff0000"})
    assert out[0, 0, 0] > out[0, 1, 0] > 0 and out[0, 0, 2] < 40
    assert (out[0, 2] == image[0, 2]).all()


# --- queue --------------------------------------------------------------------------------
def test_priority_timeout_and_retry(tmp_path: Path) -> None:
    order: list[str] = []
    gate, busy, fail = threading.Event(), threading.Event(), {"bad"}

    def handler(job: Job, progress: Any, cancelled: Any) -> str:
        name = str(getattr(job.request, "character_id", ""))
        if name == "first":
            busy.set()
            gate.wait(5)
        while name == "slow":
            cancelled()
            time.sleep(0.01)
        order.append(name)
        if name in fail:
            raise ValueError("broken")
        return name

    queue = LocalJobQueue(tmp_path, handler)

    def submit(name: str, **options: Any) -> Job:
        return queue.submit(CharacterTask(kind="compile", character_id=name), **options)

    def wait(job: Job) -> Job:
        for _ in range(500):
            if queue.get(job.id).finished_at:
                return queue.get(job.id)
            time.sleep(0.01)
        raise AssertionError("job did not finish")

    submit("first")
    assert busy.wait(5)  # the others have to arrive while the worker is taken
    low, high = submit("low"), submit("high", priority=5)
    gate.set()
    wait(low)
    assert order == ["first", "high", "low"] and queue.get(high.id).priority == 5
    late = wait(submit("slow", timeout_s=0.05))
    assert late.status is JobStatus.FAILED and "0.05" in str(late.error)
    bad = wait(submit("bad"))
    fail.clear()
    assert bad.status is JobStatus.FAILED
    assert queue.retry(bad.id).attempt == 2
    again = wait(bad)
    assert again.status is JobStatus.SUCCEEDED
    seen = [e for e in queue.events(bad.id) if e]
    assert seen[-1]["type"].endswith("succeeded") and seen[-1]["specversion"] == "1.0"
    with pytest.raises(ValueError):
        queue.retry(bad.id)
    queue.close()


# --- API and command line -----------------------------------------------------------------
@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    made = factory(tmp_path)
    with TestClient(create_app(Settings(home=tmp_path), made.canon)) as c:
        yield c


def finish(client: TestClient, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    response = client.post(f"/v1{path}", json=body or {})
    assert response.status_code == 202, response.text
    for _ in range(1200):
        job = client.get(f"/v1/jobs/{response.json()['id']}").json()
        if job["finished_at"]:
            assert job["status"] == "succeeded", job
            return dict(job)
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_card_to_playable_character_over_http(client: TestClient) -> None:
    hero = "/v1/characters/kael"
    assert client.post("/v1/characters", json={"id": "kael"}).status_code == 201
    sent = client.post(f"{hero}/sources", files={"file": ("card.png", card_png())})
    assert sent.status_code == 201
    finish(client, "/characters/kael/analyze")
    assert client.get(hero).json()["name"] == "Kael Veyra"
    assert client.post(f"{hero}/animations", json={}).status_code == 409
    assert client.post(f"{hero}/approve-spec", json={}).json()["status"] == "locked"
    assert client.patch(hero, json={"attributes": {"hair": "preto"}}).status_code == 409
    finish(client, "/characters/kael/model-sheet")
    finish(client, "/characters/kael/animations", {"animations": MOVES[:2]})
    assert client.post(f"{hero}/animations", json={"mode": "CONSISTENT", "head_style": "peruca"}
                       ).status_code == 422
    tuned = client.put(f"{hero}/combat/light_punch", json={"damage": 30})
    assert tuned.json()["light_punch"]["damage"] == 30
    finish(client, "/characters/kael/compile")
    first = client.get(f"{hero}/manifest").json()
    assert client.get(f"{hero}/validate").json() == {"passed": True, "problems": []}
    finish(client, "/characters/kael/animations/light_punch/regenerate")
    assert finish(client, "/characters/kael/compile")["result"]["written"] == 1  # only the manifest
    assert client.get(f"{hero}/manifest").json()["content_hash"] == first["content_hash"]
    archive = client.get(f"{hero}/export/generic").content
    names = zipfile.ZipFile(io.BytesIO(archive)).namelist()
    assert any(n.endswith("manifest.json") for n in names)
    text = client.get("/v1/metrics").text
    assert "spriteforge_http_requests_total" in text and "Kael" not in text


def test_http_errors_and_correlation(client: TestClient) -> None:
    answer = client.get("/v1/characters/nobody", headers={"X-Correlation-ID": "abc-1"})
    assert answer.status_code == 404 and answer.headers["x-correlation-id"] == "abc-1"
    bad = client.get("/v1/health", headers={"X-Correlation-ID": "a b\tc"})
    assert " " not in bad.headers["x-correlation-id"]
    client.post("/v1/characters", json={"id": "a", "text": CARD})
    sent = client.post("/v1/characters/a/sources", files={"file": ("a.png", b"\x00\x01")})
    assert sent.status_code == 422
    assert client.get("/v1/characters/a/manifest").status_code == 404
    assert client.get("/v1/characters/a/export/nothing").status_code == 422
    assert client.get("/v1/contracts/character-spec").json()["properties"]
    assert "character-spec" in client.get("/v1/contracts").json()["contracts"]


def test_command_line(tmp_path: Path) -> None:
    home = ["--home", str(tmp_path / "home")]
    card = tmp_path / "card.txt"
    card.write_text(CARD, "utf-8")
    runner = CliRunner()

    def call(*words: str) -> str:
        result = runner.invoke(cli, [*home, *words])
        assert result.exit_code == 0, (words, result.output, result.exception)
        return result.output

    assert "Kael Veyra" in call("character", "import-card", str(card), "--id", "kael")
    refused = runner.invoke(cli, [*home, "character", "generate", "kael"])
    assert isinstance(refused.exception, NotApproved)
    call("character", "approve", "kael")
    call("character", "generate", "kael", "-a", "fight_idle,light_punch")
    call("asset", "validate", "kael")
    out = tmp_path / "out"
    call("asset", "export", "kael", "--out", str(out))
    call("asset", "validate", str(out))
    next(out.rglob("hitboxes.json")).write_text("{}", "utf-8")
    assert runner.invoke(cli, [*home, "asset", "validate", str(out)]).exit_code == 1
    call("contracts", str(tmp_path / "schemas"))
    assert len(list((tmp_path / "schemas").glob("*.json"))) == len(CONTRACTS)


def test_sdk_from_text_to_files(tmp_path: Path) -> None:
    import socket
    import threading

    import uvicorn

    from spriteforge.client import SpriteForgeClient, SpriteForgeError

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        create_app(Settings(home=tmp_path / "home")), port=port, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            time.sleep(0.02)
        sdk = SpriteForgeClient(f"http://127.0.0.1:{port}")
        seen: list[float] = []
        folder = sdk.make("ninja azul com espada", tmp_path / "ninja", character_id="ninja",
                          animations=MOVES[:2], mode="PRODUCTION",
                          on_progress=lambda job: seen.append(job["progress"]))
        assert list(folder.rglob("manifest.json")) and 1.0 in seen
        assert sdk.manifest("ninja")["character_id"] == "ninja"
        assert "generic" in {a["name"] for a in sdk.adapters()}
        card = tmp_path / "card.txt"
        card.write_text(CARD, "utf-8")
        sdk.create(character_id="kael")
        sdk.wait(sdk.send_card("kael", card))
        assert sdk.character("kael")["name"] == "Kael Veyra"
        with pytest.raises(SpriteForgeError) as refused:
            sdk.animate("kael")
        assert refused.value.status == 409
    finally:
        server.should_exit = True
        thread.join()
    with pytest.raises(SpriteForgeError, match="spriteforge serve"):
        sdk.character("kael")


def test_anatomy_lab_shows_any_mix_and_writes_it_down(tmp_path: Path) -> None:
    with TestClient(create_app(Settings(home=tmp_path))) as http:
        table = http.get("/v1/anatomy").json()
        ask = {"body": "leao", "pose": "side_kick", "cloth": table["colours"][3]["value"],
               "parts": {"arm_near": "gorila", "arm_far": "crocodilo"}}
        seen = http.post("/v1/anatomy/pose", json=ask).json()
        ready = [b["name"] for b in table["bodies"]]
        assert http.post("/v1/anatomy/pose", json={**ask, "body": "nada"}).status_code == 422
        assert http.post("/v1/anatomy/pose", json={**ask, "pose": "nada"}).status_code == 422
    assert seen["image"].startswith("data:image/webp") and seen["balance"]["state"] == "leaning"
    assert all(0 <= x <= seen["width"] for x, _ in seen["joints"].values())
    assert {j for bone in table["bones"] for j in bone} <= set(seen["joints"])
    assert "calça vermelha" in seen["text"]
    mixes: list[dict[Any, str]] = [
        {"arm_near": a, "arm_far": b, "head": c, "legs": a} for a in ready for b in ready for c in ready]
    for body in ready:
        for parts in [{}, *mixes, *({p: a} for a in ready for p in ("arm_near", "arm_far"))]:
            found, borrowed, rest = parts_of(in_words(body, parts, ask))
            assert (found or physique_of(rest).name) == body
            assert borrowed == {k: v for k, v in parts.items() if v != body}


def test_atlas_holds_only_what_the_drawings_show() -> None:
    from spriteforge.packing.atlas import shelves

    sizes = [(30, 80), (90, 20), (40, 60), (25, 25), (60, 78)]
    spots, (wide, tall) = shelves(sizes)
    seen = np.zeros((tall, wide), int)
    for (x, y), (w, h) in zip(spots, sizes, strict=True):
        seen[y:y + h, x:x + w] += 1
    assert seen.max() == 1 and seen.sum() == sum(w * h for w, h in sizes)


def test_a_long_combo_shares_its_damage() -> None:
    from spriteforge.compiler import gameplay

    combo = gameplay.gameplay(
        "super_combo", [("startup", 4), *[("active", 3)] * 10, ("recovery", 6)], gameplay.Tuning())
    single = gameplay.gameplay(
        "heavy_punch", [("startup", 4), ("active", 3), ("recovery", 6)], gameplay.Tuning())
    assert combo and single and combo.damage * 10 == 30 and single.damage == 10


@pytest.mark.parametrize(("text", "known"), [
    ("mestre velho baixinho de roupa laranja com poder de fogo",
     {"body_type": "baixinho", "outfit": "roupa laranja"}),
    ("arqueira ruiva de capa verde", {"archetype": "arqueira ruiva", "outfit": "capa verde"}),
    ("leão lutador de muay thai", {"archetype": "lutador", "species": "leao"}),
    ("um braço de gorila e o corpo de leão", {}),
])
def test_any_description_can_be_approved_and_reaches_the_painter_whole(
    tmp_path: Path, text: str, known: dict[str, str]
) -> None:
    made = factory(tmp_path)
    made.canon.create(text=text, character_id="novo")
    spec = made.canon.approve("novo")
    assert spec.status == "locked" and spec.prompt == text
    assert {k: v.value for k, v in spec.attributes().items()} == known
