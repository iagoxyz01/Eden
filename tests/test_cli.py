from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spriteforge.storage.images import write_png


def cli(home: Path, *args: str, code: int = 0) -> str:
    done = subprocess.run(
        [sys.executable, "-m", "spriteforge.cli", "--home", str(home), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == code, done.stdout + done.stderr
    return done.stdout + done.stderr


def test_full_session(tmp_path: Path) -> None:
    assert "procedural" in cli(tmp_path, "doctor")
    assert json.loads(cli(tmp_path, "models", "list"))[0]["ready"]
    cli(tmp_path, "character", "create", "goblin com adaga", "--id", "gob", "--size", "32")
    assert json.loads(cli(tmp_path, "character", "inspect", "gob"))["id"] == "gob"
    out = cli(tmp_path, "generate", "animation", "gob", "-a", "idle", "--directions", "S")
    asset = out.split()[1]
    assert "palette_violation_rate" in cli(tmp_path, "validate", asset)
    cli(tmp_path, "character", "equip", "gob", "--weapon", "axe")
    cli(tmp_path, "regenerate", asset, "--frames", "all", "--layer", "weapon")
    cli(tmp_path, "generate", "sprite", "baú", "--size", "32")
    cli(tmp_path, "generate", "tileset", "grama sobre terra", "--size", "16", "--layout", "wang16")


def test_errors_are_one_line(tmp_path: Path) -> None:
    out = cli(tmp_path, "generate", "animation", "ghost", code=1)
    assert out.startswith("Erro:") and "Traceback" not in out
    assert "Erro:" in cli(tmp_path, "models", "download", "mock", code=1)


def test_pack_and_benchmark(tmp_path: Path) -> None:
    source = tmp_path / "in"
    for i in range(3):
        write_png(source / f"f{i}.png", np.full((8, 8, 4), 50 * i, np.uint8))
    cli(tmp_path, "pack", str(source), "--out", str(tmp_path / "a.png"), "--columns", "2")
    assert len(json.loads((tmp_path / "a.json").read_text("utf-8"))["frames"]) == 3
    out = tmp_path / "bench"
    cli(tmp_path, "benchmark", "--identities", "1", "--size", "32", "--directions", "S", "--out",
        str(out), "--calibrate")
    rows = json.loads((out / "benchmark.json").read_text("utf-8"))["rows"]
    assert len(rows) == 6 and rows[0]["wall_seconds"] > 0
    assert (out / "benchmark.csv").read_text("utf-8").count("\n") == 7
    assert json.loads((out / "calibration.json").read_text("utf-8"))["metrics"]["edge_churn"][
        "threshold"] is not None


@pytest.mark.parametrize("command", [
    "doctor", "models", "character", "generate", "validate", "regenerate", "pack", "serve",
    "benchmark", "dataset"])
def test_documented_commands_exist(command: str, tmp_path: Path) -> None:
    cli(tmp_path, command, "--help")


def test_game_pack(tmp_path: Path) -> None:
    assert "luta" in cli(tmp_path, "genres") and "Rasteira" in cli(tmp_path, "moves")
    out = cli(tmp_path, "game", "jogo de luta", "ninja azul", "--id", "nin", "--size", "48",
              "--no-extras")
    assert "394" in out and "aprovada" in out
    assert "tipo de jogo desconhecido" in cli(tmp_path, "game", "xadrez", code=1)
