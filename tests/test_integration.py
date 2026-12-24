"""What an external engine relies on: versions, cache, repair, import, the SDKs and the exports."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import uvicorn
from typer.testing import CliRunner

from spriteforge.adapters import ADAPTERS, get_adapter
from spriteforge.api.app import create_app
from spriteforge.cli import app as cli
from spriteforge.client import JobCancelled, SpriteForgeClient, SpriteForgeError
from spriteforge.compiler import versions as versions_module
from spriteforge.compiler.bundle import Bundle
from spriteforge.compiler.check import check
from spriteforge.compiler.gameplay import Tuning
from spriteforge.config import Settings
from spriteforge.engine import SpriteForge
from spriteforge.production import Production
from spriteforge.storage.images import png_bytes, read_image

ROOT = Path(__file__).parents[1]
MOVES = ["fight_idle", "light_punch"]


def produced(home: Path, moves: list[str] = MOVES) -> Production:
    made = Production(SpriteForge(Settings(home=home)))
    made.canon.create(text="ninja azul com espada", character_id="ninja")
    made.canon.approve("ninja")
    made.forge.generate(made.animation_request("ninja", moves, size=48))
    made.compile("ninja")
    return made


@pytest.fixture(scope="module")
def ready(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A home with one compiled character, to be copied by the tests that change it."""
    home = tmp_path_factory.mktemp("ready")
    produced(home, [*MOVES, "special_projectile", "hit_high"])
    return home


@pytest.fixture
def home(ready: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(ready, tmp_path / "home"))


@pytest.fixture
def factory(home: Path) -> Production:
    return Production(SpriteForge(Settings(home=home)))


@pytest.fixture
def sdk(home: Path) -> Iterator[SpriteForgeClient]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        create_app(Settings(home=home)), port=port, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            time.sleep(0.02)
        yield SpriteForgeClient(f"http://127.0.0.1:{port}")
    finally:
        server.should_exit = True
        thread.join()


# --- versions -----------------------------------------------------------------------------
def test_versions_are_kept_and_can_come_back(factory: Production) -> None:
    first = factory.export("ninja", "generic").files
    factory.tune("ninja", "light_punch", Tuning(damage=33))
    assert factory.compile("ninja")["version"] == 2
    assert factory.compile("ninja")["version"] == 2  # equal content keeps its number
    current, known = factory.versions("ninja")
    assert current == 2 and [v.version for v in known] == [2, 1]
    assert factory.export("ninja", "generic", 1).files == first
    assert factory.export("ninja", "generic").files != first
    factory.use_version("ninja", 1)
    assert factory.versions("ninja")[0] == 1 and factory.validate("ninja") == []
    assert factory.export("ninja", "generic").files == first
    assert factory.compile("ninja")["version"] == 2
    with pytest.raises(LookupError):
        factory.use_version("ninja", 9)


def test_equal_files_are_stored_once_and_old_versions_are_dropped(
    factory: Production, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(versions_module, "KEEP", 2)
    blobs = factory.workspace.character_dir("ninja") / "packages" / "blobs"
    before = len(list(blobs.glob("*/*")))
    for damage in (31, 32, 33):
        factory.tune("ninja", "light_punch", Tuning(damage=damage))
        factory.compile("ninja")
    _, known = factory.versions("ninja")
    assert [v.version for v in known] == [4, 3]
    assert len(list(blobs.glob("*/*"))) < before + 6
    for v in known:
        assert check(factory._history("ninja").read(v.version)) == []
    next(blobs.glob("*/*")).write_bytes(b"x")
    with pytest.raises(ValueError, match="changed on disk"):
        for v in known:
            factory._history("ninja").read(v.version)


def test_a_package_from_before_versions_becomes_the_first(factory: Production) -> None:
    shutil.rmtree(factory.workspace.character_dir("ninja") / "packages")
    old = factory.export("ninja", "generic").files
    factory.tune("ninja", "light_punch", Tuning(damage=33))
    assert factory.compile("ninja")["version"] == 2
    assert factory.export("ninja", "generic", 1).files == old


# --- repair -------------------------------------------------------------------------------
def spoil(factory: Production, animation: str, position: int) -> tuple[str, bytes]:
    """Paint over one frame of the sheet, as a bad drawing would."""
    meta = next(a for a in factory.workspace.list_assets() if a.task == "character_animation"
                and any(f.animation == animation for f in a.frames))
    name = [f.name for f in meta.frames if f.animation == animation][position]
    path = factory.workspace.asset_dir(meta.asset_id) / "frames" / f"{name}.png"
    good = path.read_bytes()
    image = read_image(path)
    image[10:20, 10:20] = (255, 0, 255, 255)
    path.write_bytes(png_bytes(image))
    return name, good


def test_repair_changes_only_the_chosen_drawing(factory: Production) -> None:
    clean = dict(factory.bundle("ninja").files)
    name, _ = spoil(factory, "light_punch", 1)
    broken = factory.compile("ninja")
    assert broken["version"] == 2
    made = factory.repair("ninja", "light_punch", [1])
    assert made["redone"] == made["changed"] == [name]
    after = factory.bundle("ninja").files
    assert {p for p in after if after[p] != clean[p]} <= {"manifest.json"}
    assert made["version"] == 1  # the good content again
    again = factory.repair("ninja", "light_punch", [1])
    assert again["redone"] == [name] and again["changed"] == []


def test_repair_does_not_cover_a_newer_sheet(factory: Production) -> None:
    newer = factory.forge.generate(factory.animation_request("ninja", ["fight_idle"], size=48))
    spoil(factory, "fight_idle", 0)  # tells the newer sheet from the old one
    factory.compile("ninja")
    idle = factory.bundle("ninja").files["animations/fight_idle/atlas.png"]
    old = next(a for a in factory.workspace.list_assets()
               if any(f.animation == "light_punch" for f in a.frames))
    assert old.asset_id != newer.asset_id
    spoil(factory, "light_punch", 0)
    assert factory.repair("ninja", "light_punch", [0])["changed"]
    assert factory.bundle("ninja").files["animations/fight_idle/atlas.png"] == idle


def test_repair_says_what_is_wrong(factory: Production) -> None:
    for animation, frames, words in (
            ("dança", [], "no animation"), ("light_punch", [99], "drawings"), (None, [1], "which")):
        with pytest.raises(ValueError, match=words):
            factory.repair("ninja", animation, frames)
    assert factory.repair("ninja")["redone"] == []  # the checker marked nothing


# --- cache and cancelling -----------------------------------------------------------------
def test_an_equal_request_is_answered_from_the_cache(sdk: SpriteForgeClient) -> None:
    ask: dict[str, Any] = {"animations": MOVES, "mode": "PRODUCTION", "size": 48}
    first = sdk.wait(sdk.animate("ninja", **ask))
    second = sdk.wait(sdk.animate("ninja", **ask))
    assert first["message"] != "Já estava pronto" == second["message"]
    assert first["asset_id"] == second["asset_id"]
    assert sdk.wait(sdk.animate("ninja", **ask, reuse=False))["message"] != "Já estava pronto"
    assert sdk.wait(sdk.animate("ninja", **{**ask, "animations": MOVES[:1]}))["asset_id"] != (
        first["asset_id"])
    sdk._send("DELETE", f"/assets/{first['asset_id']}")
    assert sdk.wait(sdk.animate("ninja", **ask))["message"] != "Já estava pronto"


def test_a_job_is_cancelled_from_the_program_that_asked(sdk: SpriteForgeClient) -> None:
    job = sdk.animate("ninja", mode="PRODUCTION")
    with pytest.raises(JobCancelled):
        sdk.wait(job, should_cancel=lambda: True, every_s=0.02)
    assert sdk.job(job["id"])["stage"] == "cancelled"
    assert sdk.wait(sdk.compile("ninja"))["result"]["version"] == 1  # the queue goes on


# --- import -------------------------------------------------------------------------------
def test_import_brings_only_what_changed(
    sdk: SpriteForgeClient, factory: Production, tmp_path: Path
) -> None:
    game = tmp_path / "jogo"
    first = sdk.sync("ninja", game, "adam")
    assert "ninja.lua" in first["written"] and first["version"] == 1
    assert sdk.sync("ninja", game, "adam")["written"] == []
    factory.tune("ninja", "light_punch", Tuning(damage=33))
    sdk.wait(sdk.compile("ninja"))
    second = sdk.sync("ninja", game, "adam")
    assert second == {"version": 2, "written": ["ninja.lua"], "removed": [], "edited": []}

    picture = game / "assets" / "ninja_light_punch.png"
    picture.write_bytes(b"mine")
    assert sdk.sync("ninja", game, "adam", version=1)["edited"] == [
        "assets/ninja_light_punch.png"]
    assert picture.read_bytes() == b"mine"
    assert sdk.sync("ninja", game, "adam", overwrite_edits=True)["written"] == [
        "assets/ninja_light_punch.png", "ninja.lua"]

    extra = game / "assets" / "ninja_old.png"
    extra.write_bytes(b"old")
    note = game / ".spriteforge" / "ninja.adam.json"
    known = json.loads(note.read_text("utf-8"))
    known["files"]["assets/ninja_old.png"] = (
        "cba06b5736faf67e54b07b561eae94395e774c517a7d910a54369e1263ccfbd4")  # of b"old"
    note.write_text(json.dumps(known), "utf-8")
    assert sdk.sync("ninja", game, "adam")["removed"] == ["assets/ninja_old.png"]
    assert not extra.exists() and not list(game.rglob("*.part"))


def test_follow_waits_for_the_package_and_imports_each_version(
    sdk: SpriteForgeClient, factory: Production, tmp_path: Path
) -> None:
    limit = time.monotonic() + 60
    news = sdk.follow("ninja", tmp_path / "jogo", every_s=0.02,
                      should_stop=lambda: time.monotonic() > limit)
    assert next(news)["version"] == 1
    factory.tune("ninja", "light_punch", Tuning(damage=33))
    sdk.wait(sdk.compile("ninja"))
    done = next(news)
    assert done["version"] == 2 and "animations/light_punch/animation.json" in " ".join(done["written"])


def test_paths_that_leave_the_game_folder_are_refused(tmp_path: Path) -> None:
    from spriteforge.client import _inside

    for path in ("../x", "a/../../x", str(tmp_path.parent / "x"), "."):
        with pytest.raises(SpriteForgeError, match="unsafe"):
            _inside(tmp_path.resolve(), path)


def test_import_from_the_command_line(
    sdk: SpriteForgeClient, home: Path, tmp_path: Path
) -> None:
    def call(*words: str) -> str:
        result = CliRunner().invoke(cli, ["--home", str(home), "asset", *words])
        assert result.exit_code == 0, (words, result.output, result.exception)
        return result.output

    game = tmp_path / "jogo"
    assert "versão 1" in call("sync", "ninja", "--out", str(game), "--server", sdk.url)
    call("validate", str(game))
    assert "* " in call("versions", "ninja")
    assert "1 quadros refeitos, 0 mudaram" in call(
        "repair", "ninja", "-a", "light_punch", "--frames", "0")
    call("use", "ninja", "1")


def test_cpp_sdk_against_a_live_server(sdk: SpriteForgeClient, tmp_path: Path) -> None:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no C++ compiler here")
    libraries = ["-static", "-lws2_32"] if os.name == "nt" else ["-pthread"]
    header = sdk._send("GET", "/sdk/cpp")
    (tmp_path / "spriteforge.hpp").write_bytes(header)
    built = []
    for source in (ROOT / "tests" / "sdk_check.cpp", ROOT / "examples/cpp/import_character.cpp"):
        built.append(str(tmp_path / f"{source.stem}.exe"))
        subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{tmp_path}",
                        str(source), "-o", built[-1], *libraries], check=True)

    def run(*words: str) -> None:
        ended = subprocess.run(words, capture_output=True, text=True, timeout=300, check=False)
        assert ended.returncode == 0, ended.stdout + ended.stderr

    run(built[0], sdk.url, str(tmp_path / "generic"))
    assert sdk.sync("ninja", tmp_path / "generic")["written"] == []  # both SDKs agree on the note
    assert check(Bundle.read(tmp_path / "generic" / "characters" / "ninja")) == []
    run(built[1], "cavaleiro vermelho", "red", str(tmp_path / "game"), "adam", "fight_idle", sdk.url)
    assert (tmp_path / "game" / "red.lua").is_file()


# --- exported files -----------------------------------------------------------------------
def pictures(files: dict[str, bytes]) -> dict[str, Any]:
    return {p: read_image(d) for p, d in files.items() if p.endswith(".png")}


@pytest.mark.parametrize("adapter", list(ADAPTERS))
def test_every_export_is_transparent_png_with_portable_names(ready: Path, adapter: str) -> None:
    files = Production(SpriteForge(Settings(home=ready))).export("ninja", adapter).files
    found = pictures(files)
    assert found
    for path, image in found.items():
        assert files[path][24:26] == b"\x08\x06", path  # 8-bit RGBA
        assert image[..., 3].min() == 0 < image[..., 3].max(), path
    assert len({p.lower() for p in files}) == len(files)  # Windows ignores the case
    assert all(re.fullmatch(r"[\w.-]+(/[\w.-]+)*", p, re.ASCII) for p in files)


def test_godot_scene_only_names_files_that_exist(ready: Path) -> None:
    bundle = Production(SpriteForge(Settings(home=ready))).bundle("ninja")
    files = get_adapter("godot").export(bundle)
    root = "characters/ninja/"
    images = pictures(files)
    for path, data in files.items():
        if not path.endswith((".tres", ".tscn")):
            continue
        text = data.decode()
        named = dict(re.findall(r'\[ext_resource [^\]]*path="([^"]+)" id="([^"]+)"', text))
        assert named and all(root + p in files for p in named)
        assert set(re.findall(r'ExtResource\("([^"]+)"\)', text)) == set(named.values())
        parts = re.findall(r'\[sub_resource type="AtlasTexture" id="([^"]+)"\]\n'
                           r'atlas = ExtResource\("([^"]+)"\)\n'
                           r"region = Rect2\((\d+), (\d+), (\d+), (\d+)\)", text)
        assert {p[0] for p in parts} == set(re.findall(r'SubResource\("([^"]+)"\)', text))
        where = {ident: p for p, ident in named.items()}
        for _, sheet, *box in parts:
            x, y, w, h = map(int, box)
            tall, wide = images[root + where[sheet]].shape[:2]
            assert x + w <= wide and y + h <= tall
    data = json.loads(files[root + "character_data.json"])
    assert {s["animation"] for s in data["states"].values()} <= set(data["clips"])


def test_unity_rectangles_show_the_same_pixels(ready: Path) -> None:
    bundle = Production(SpriteForge(Settings(home=ready))).bundle("ninja")
    files = get_adapter("unity").export(bundle)
    root = "Assets/SpriteForge/ninja/"
    images = pictures(files)
    data = json.loads(files[root + "ninja.spriteforge.json"])
    clips = {**bundle.animations(), **bundle.effects()}
    assert {c["name"] for c in data["clips"]} == set(clips)
    for clip in data["clips"]:
        sheet = images[root + clip["texture"]]
        source = bundle.image(f"{clip['kind']}/{clip['name']}/atlas.png")
        for sprite, frame in zip(clip["sprites"], clips[clip["name"]].frames, strict=True):
            r = sprite["rect"]
            top = sheet.shape[0] - r["y"] - r["height"]  # Unity counts from the bottom
            x, y, w, h = frame.region
            assert np.array_equal(sheet[top:top + r["height"], r["x"]:r["x"] + r["width"]],
                                  source[y:y + h, x:x + w])
            assert sprite["pivot"]["x"] * w == pytest.approx(frame.pivot[0], abs=0.01)


def test_adam_module_fights_in_real_lua(ready: Path) -> None:
    """The exported module runs in Lua 5.4 with stand-ins for what Adam gives to a game."""
    lua54 = pytest.importorskip("lupa.lua54")
    bundle = Production(SpriteForge(Settings(home=ready))).bundle("ninja")
    files = get_adapter("adam").export(bundle)
    images = pictures(files)
    drawn: list[str] = []

    def image(name: str, x: float, y: float, w: float, h: float, options: Any) -> None:
        sheet = images[f"assets/{name}.png"]
        left, top, wide, tall = (options.src[i] for i in range(1, 5))
        assert left + wide <= sheet.shape[1] and top + tall <= sheet.shape[0]
        assert w == wide * 2 and h == tall * 2
        drawn.append(name)

    lua = lua54.LuaRuntime(register_eval=False, register_builtins=False)
    lua.globals().image = image
    lua.execute("""
        adam = {overlap=function(a, b)
          return a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h
        end}""")
    module = lua.execute(files["ninja.lua"].decode())
    lua.globals().M = module
    fist = bundle.json("physics/hitboxes.json")["animations"]["light_punch"][0]
    lua.globals().reach = 2 * (fist["x"] + fist["w"] / 2)
    damage, events, state = lua.execute("""
        local a, b = M.new(200, 400, {scale=2}), M.new(200 + reach, 400, {scale=2, flip=true})
        local total, seen = 0, {}
        assert(M.send(a, "input_light_punch"))
        for _ = 1, 120 do
          for _, e in ipairs(M.step(a)) do seen[#seen + 1] = e.type end
          M.step(b)
          total = total + (M.strike(a, b) or 0)
          M.draw(b) M.draw(a)
        end
        assert(b.health == 100 - total)
        return total, table.concat(seen, " "), a.state
        """)
    play = bundle.animations()["light_punch"].gameplay
    assert play and damage == play.damage
    assert "hitbox_enable" in events and "sound" in events
    machine = bundle.json("state_machine.json")
    assert machine["states"][state]["animation"] == "fight_idle"
    assert {"ninja_light_punch", "ninja_fight_idle", "ninja_hit_high"} <= set(drawn)
