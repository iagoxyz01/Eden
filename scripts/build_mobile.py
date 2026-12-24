"""Gather the phone page: ``python scripts/build_mobile.py PYODIDE_FOLDER OUT_FOLDER``.

PYODIDE_FOLDER is the unpacked release from github.com/pyodide/pyodide (tested with 0.28.3). The result
is a folder of static files: any web server can serve it, and nothing in it talks to another computer.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent.parent
PACKAGE = ROOT / "src" / "spriteforge"
KIT = PACKAGE / "data" / "fighter_kit"
NEEDED = ("numpy", "pillow", "pydantic")
SKIPPED = re.compile(r"(^|/)(tests?|_pyrepl|idlelib|f2py)/"
                     r"|\.(pyi|pyc|pxd|h|a|c|bat|rst)$|/(RECORD|WHEEL)$")
SAMPLES = {"exemplo": ("samurai de armadura vermelha com katana e poder de fogo", "fight_idle")}
CELL, ACROSS = (168, 196), 10  # a picture of an option, drawn at twice its size on the page
PLACE = (1600, 900)
HEAD_AT = 0.04  # how far the head leans before the feet in guard, in body heights


def pack(files: dict[str, bytes], out: Path) -> None:
    """One JSON list with a file per line: its text, its picture, or the name of its WebAssembly.

    Some hosts, such as the one of the private page, do not serve archives. Here everything is what
    it is, and anyone can read it.
    """
    lines = []
    for path, data in sorted(files.items()):
        kind = path.rsplit(".", 1)[-1]
        if SKIPPED.search(path):
            continue
        if kind in ("webp", "png"):
            body = {"image": f"data:image/{kind};base64,{base64.b64encode(data).decode()}"}
        elif kind == "so":
            name = path.rsplit("/", 1)[-1].split(".")[0] + ".wasm"
            (out.parent / name).write_bytes(data)
            body = {"wasm": name}
        else:
            body = {"text": data.decode("utf-8")}
        lines.append(json.dumps({"path": path, **body}, ensure_ascii=False))
    out.write_text("[\n" + ",\n".join(lines) + "\n]\n", "utf-8")


def unzipped(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}


def runtime(source: Path, out: Path) -> None:
    lock = json.loads((source / "pyodide-lock.json").read_text("utf-8"))
    files: dict[str, bytes] = {}
    seen, queue = set(), list(NEEDED)
    while queue:
        name = queue.pop().replace("_", "-")
        if name not in seen:
            seen.add(name)
            package = lock["packages"][name]
            queue += package["depends"]
            files |= unzipped(source / package["file_name"])
    out.mkdir(parents=True)
    for file in ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm"):
        shutil.copyfile(source / file, out / file)
    (out / "pyodide-lock.json").write_text(json.dumps({**lock, "packages": {}}), "utf-8")
    pack(unzipped(source / "python_stdlib.zip"), out / "python.json")
    pack(files, out / "packages.json")


def _guard(prompt: str) -> tuple[np.ndarray, list[int], int]:
    """The character standing in guard, as the generator draws it, the point between its feet and
    the height of its body."""
    from spriteforge.browser import Studio

    with tempfile.TemporaryDirectory() as home:
        text, sheet = Studio(Path(home)).make(prompt, ["fight_idle"])
    notes = json.loads(text)
    f = notes["frames"][0]
    return sheet[f["y"]:f["y"] + f["h"], f["x"]:f["x"] + f["w"]], f["pivot"], notes["body"]


def _cell(picture: np.ndarray, feet: list[int], body: int, crop: str) -> Image.Image:
    """A picture of an option: the whole character, or only the head."""
    image = Image.fromarray(picture)
    if crop == "head":
        x, y, wide = feet[0] + HEAD_AT * body, feet[1] - 0.66 * body, 0.36 * body
        high = wide * CELL[1] / CELL[0]
        image = image.crop((round(x - wide / 2), round(y - high), round(x + wide / 2), round(y)))
        return image.resize(CELL, Image.Resampling.LANCZOS)
    image.thumbnail(CELL, Image.Resampling.LANCZOS)
    cell = Image.new("RGBA", CELL)
    cell.paste(image, ((CELL[0] - image.width) // 2, CELL[1] - image.height))
    return cell


def _weapon(art: str) -> Image.Image:
    name, _, count = art.partition("*")
    with Image.open(PACKAGE / "data" / "fighter_gear" / f"{name}.webp") as image:
        turned = image.convert("RGBA").rotate(52, expand=True, resample=Image.Resampling.BICUBIC)
    turned = turned.crop(turned.getbbox())
    turned.thumbnail((CELL[0] - 8, CELL[1] - 30), Image.Resampling.LANCZOS)
    cell = Image.new("RGBA", CELL)
    spot = ((CELL[0] - turned.width) // 2, (CELL[1] - turned.height) // 2)
    cell.alpha_composite(turned, spot)
    if count:
        mirrored = turned.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        cell.alpha_composite(mirrored, spot)
    return cell


def options(out: Path) -> None:
    """The choices of the builder with their pictures, all made by the generator itself."""
    from spriteforge.fighter.talents import ELEMENTS

    found: dict[str, Any] = json.loads((ROOT / "mobile" / "options.json").read_text("utf-8"))
    bodies = {o["id"]: o["words"] for o in found["groups"][0]["options"]}
    wanted: list[tuple[dict[str, Any], str, str]] = [(i, i["words"], "") for i in found["ideas"]]
    ready: list[tuple[dict[str, Any], Image.Image]] = []
    for group in found["groups"]:
        for option in group["options"]:
            if option.get("tones"):
                option["tones"] = ELEMENTS[option["id"]].tones
            elif option.get("art"):
                ready.append((option, _weapon(option.pop("art"))))
            elif "hex" not in option and group["id"] not in ("arm_near", "arm_far", "style"):
                who = bodies[option.get("bodies", ["atletico"])[0]] + ", "
                words = option["words"] if group["id"] == "body" else who + option["words"]
                wanted.append((option, words, option.get("crop", group.get("crop", ""))))
    with ProcessPoolExecutor() as pool:
        pictures = pool.map(_guard, [words for _, words, _ in wanted])
        for (option, _, crop), drawn in zip(wanted, pictures, strict=True):
            ready.append((option, _cell(*drawn, crop)))
    atlas = Image.new("RGBA", (ACROSS * CELL[0], -(-len(ready) // ACROSS) * CELL[1]))
    for i, (option, cell) in enumerate(ready):
        option["cell"] = i
        atlas.paste(cell, (i % ACROSS * CELL[0], i // ACROSS * CELL[1]))
    atlas.save(out / "opcoes.webp", quality=86, method=6)
    text = json.dumps({**found, "across": ACROSS}, ensure_ascii=False)
    (out / "opcoes.json").write_text(text, "utf-8")


def places(out: Path) -> None:
    from spriteforge.fighter.physique import plain
    from spriteforge.scenery.scene import compose, find_place

    for place in json.loads((ROOT / "mobile" / "options.json").read_text("utf-8"))["places"]:
        if place["words"]:
            where = find_place(plain(place["words"]))
            assert where, place["words"]
            image = Image.fromarray(compose(place["words"], where, *PLACE, seed=1).full)
        else:  # the arena has it painted whole
            image = Image.open(PACKAGE / "api" / "static" / "stages" / "luta.webp")
        image.convert("RGB").save(out / f"lugar-{place['id']}.webp", quality=82, method=6)


def main(pyodide: Path, out: Path) -> None:
    sys.path.insert(0, str(PACKAGE.parent))
    from spriteforge.browser import Studio

    shutil.copytree(ROOT / "mobile", out, ignore=shutil.ignore_patterns("options.json"))
    shutil.copytree(PACKAGE / "api" / "static" / "fonts", out / "fonts")
    runtime(pyodide, out / "runtime")
    data = out / "data"
    data.mkdir()
    app = {f"spriteforge/{p.relative_to(PACKAGE).as_posix()}": p.read_bytes() for p in PACKAGE.rglob("*")
           if p.is_file() and "__pycache__" not in p.parts and "static" not in p.parts
           and (KIT not in p.parents or p.name == "poses.json")
           and not (p.parent.name == "scenery" and p.suffix == ".webp")}  # the page has its own places
    app["spriteforge/data/MODEL_LICENSES.json"] = (ROOT / "MODEL_LICENSES.json").read_bytes()
    pack(app, data / "app.json")
    for body in sorted(p for p in KIT.iterdir() if p.is_dir()):
        pack({f"spriteforge/{p.relative_to(PACKAGE).as_posix()}": p.read_bytes()
              for p in body.rglob("*") if p.is_file()}, data / f"{body.name}.json")
    for name, (prompt, move) in SAMPLES.items():
        notes, sheet = Studio(out / "tmp").make(prompt, [move])
        (data / f"{name}.json").write_text(notes, "utf-8")
        Image.fromarray(sheet).save(data / f"{name}.webp", quality=90, method=6)
    shutil.rmtree(out / "tmp")
    options(data)
    places(data)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
