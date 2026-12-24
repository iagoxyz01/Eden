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
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parent.parent
PACKAGE = ROOT / "src" / "spriteforge"
KIT = PACKAGE / "data" / "fighter_kit"
NEEDED = ("numpy", "pillow", "pydantic")
SKIPPED = re.compile(r"(^|/)(tests?|_pyrepl|idlelib|f2py)/"
                     r"|\.(pyi|pyc|pxd|h|a|c|bat|rst)$|/(RECORD|WHEEL)$")
SAMPLES = {"exemplo": ("samurai de armadura vermelha com katana e poder de fogo", "fight_idle")}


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


def main(pyodide: Path, out: Path) -> None:
    sys.path.insert(0, str(PACKAGE.parent))
    from spriteforge.browser import Studio

    shutil.copytree(ROOT / "mobile", out)
    shutil.copytree(PACKAGE / "api" / "static" / "fonts", out / "fonts")
    runtime(pyodide, out / "runtime")
    data = out / "data"
    data.mkdir()
    app = {f"spriteforge/{p.relative_to(PACKAGE).as_posix()}": p.read_bytes() for p in PACKAGE.rglob("*")
           if p.is_file() and "__pycache__" not in p.parts and "static" not in p.parts
           and (KIT not in p.parents or p.name == "poses.json")}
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


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
