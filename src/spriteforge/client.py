"""The SDK: ask a running SpriteForge for characters from a game editor, a tool or a build script.

It uses only the Python standard library and nothing else of this package, so the file can also be
copied into another project. The server is started with ``spriteforge serve``.

    from spriteforge.client import SpriteForgeClient

    forge = SpriteForgeClient()
    folder = forge.make("lutadora de fogo com espada", "assets/lutadora", on_progress=print)
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

Json = dict[str, Any]
Progress = Callable[[Json], None]
Stop = Callable[[], bool]


class SpriteForgeError(Exception):
    """The server refused a request, or a job failed. ``status`` is the HTTP code, if there is one."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class JobCancelled(SpriteForgeError):
    """Someone cancelled the job: this program, another one or a person in the studio."""


class SpriteForgeClient:
    def __init__(self, url: str = "http://127.0.0.1:8000", timeout_s: float = 60) -> None:
        if not url.startswith(("http://", "https://")):
            raise ValueError("the address starts with http:// or https://")
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    # --- characters -----------------------------------------------------------------------
    def create(self, text: str = "", name: str = "", character_id: str | None = None) -> Json:
        """A new character sheet from free text. It waits for approval before anything is drawn."""
        return self._json("POST", "/characters", {"name": name, "text": text, "id": character_id})

    def send_card(self, character_id: str, card: str | Path) -> Json:
        """Attach a card (picture, text or JSON). Returns the job that reads it."""
        path = Path(card)
        mark = uuid.uuid4().hex
        head = (f'--{mark}\r\nContent-Disposition: form-data; name="file"; '
                f'filename="{quote(path.name)}"\r\n\r\n')
        body = head.encode() + path.read_bytes() + f"\r\n--{mark}--\r\n".encode()
        self._send("POST", f"/characters/{quote(character_id)}/sources", body,
                   f"multipart/form-data; boundary={mark}")
        return self._json("POST", f"/characters/{quote(character_id)}/analyze", {})

    def research(self, name: str) -> Json:
        """What the web says about a name. Nothing becomes a character until ``adopt``."""
        return self._json("POST", "/research", {"query": name})

    def adopt(self, research: Json, attributes: Sequence[str], name: str = "") -> Json:
        """A draft character made of the findings that you chose."""
        return self._json("POST", f"/research/{research['character_id']}/character",
                          {"attributes": list(attributes), "name": name})

    def character(self, character_id: str) -> Json:
        return self._json("GET", f"/characters/{quote(character_id)}")

    def edit(self, character_id: str, **attributes: Any) -> Json:
        return self._json("PATCH", f"/characters/{quote(character_id)}", {"attributes": attributes})

    def approve(self, character_id: str) -> Json:
        return self._json("POST", f"/characters/{quote(character_id)}/approve-spec", {})

    # --- drawing --------------------------------------------------------------------------
    def animate(self, character_id: str, animations: Sequence[str] | None = None,
                mode: str = "CONSISTENT", **options: Any) -> Json:
        """Draw the animations. ``CONSISTENT`` is the anime fighter. Returns a job.

        Options are those of the route: genre, style, backend, size, physique, stature, gear, parts,
        definition (``hd`` for larger frames).
        Asking for the same thing twice does not draw again; ``reuse=False`` insists.
        """
        return self._json("POST", f"/characters/{quote(character_id)}/animations", {
            "animations": list(animations) if animations else None, "mode": mode, **options})

    def compile(self, character_id: str) -> Json:
        """Put everything that was drawn into the package that an engine imports. Returns a job."""
        return self._json("POST", f"/characters/{quote(character_id)}/compile", {})

    def replace_frames(self, asset_id: str, frames: Sequence[str]) -> Json:
        """Redo some frames and leave the rest alone. The result is a new asset."""
        return self._json("POST", "/regenerate", {"asset_id": asset_id, "frames": list(frames)})

    def repair(self, character_id: str, animation: str | None = None, frames: Sequence[int] = (),
               seed: int | None = None) -> Json:
        """Redo some drawings of the package and compile its next version. Returns a job.

        ``frames`` are positions in ``animation.json``. Without them, the server redoes the drawings
        that its own checker marked as defective.
        """
        return self._json("POST", f"/characters/{quote(character_id)}/repair", {
            "animation": animation, "frames": list(frames), "seed": seed})

    def cast(self, genre: str, size: int = 6, seed: int = 0) -> list[Json]:
        """Varied enemies and a boss for ``briga_de_rua``, ``rpg_turnos`` or ``rpg``, with numbers
        for the game. Give the ``request`` of each one to ``draw``."""
        return list(json.loads(self._send(
            "GET", f"/genres/{quote(genre)}/cast?size={size}&seed={seed}")))

    def draw(self, request: Json) -> Json:
        """Any generation request, such as the ones of ``cast``. Returns a job."""
        return self._json("POST", "/jobs", request)

    # --- jobs -----------------------------------------------------------------------------
    def job(self, job_id: str) -> Json:
        return self._json("GET", f"/jobs/{quote(job_id)}")

    def cancel(self, job_id: str) -> Json:
        return self._json("POST", f"/jobs/{quote(job_id)}/cancel", {})

    def wait(self, job: Json, on_progress: Progress | None = None, every_s: float = 0.5,
             timeout_s: float | None = None, should_cancel: Stop | None = None) -> Json:
        """Wait for a job and return it finished. ``on_progress`` gets the job at each change.

        When ``should_cancel`` answers true the job is cancelled, and ``JobCancelled`` is raised.
        """
        asked = False
        limit = None if timeout_s is None else time.monotonic() + timeout_s
        seen = None
        while True:
            now = (job["status"], job["progress"], job["message"])
            if on_progress and now != seen:
                on_progress(job)
            seen = now
            if job["finished_at"]:
                break
            if should_cancel and not asked and should_cancel():
                job, asked = self.cancel(job["id"]), True
                continue
            if limit is not None and time.monotonic() > limit:
                raise TimeoutError(f"job {job['id']} is still {job['status']}")
            time.sleep(every_s)
            job = self.job(job["id"])
        if job["status"] == "cancelled":
            raise JobCancelled(f"job {job['id']} was cancelled")
        if job["status"] != "succeeded":
            raise SpriteForgeError(job["error"] or f"job {job['status']}")
        return job

    # --- package --------------------------------------------------------------------------
    def manifest(self, character_id: str) -> Json:
        return self._json("GET", f"/characters/{quote(character_id)}/manifest")

    def adapters(self) -> list[Json]:
        """The formats that ``download`` knows, such as generic, godot, unity and adam."""
        return list(self._json("GET", "/contracts")["adapters"])

    def download(self, character_id: str, folder: str | Path, adapter: str = "generic") -> Path:
        """Export the package of a character into a folder and return that folder."""
        data = self._send("GET", f"/characters/{quote(character_id)}/export/{quote(adapter)}")
        target = Path(folder)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            root = target.resolve()
            for name in archive.namelist():
                if not (root / name).resolve().is_relative_to(root):
                    raise SpriteForgeError(f"unsafe path in the package: {name}")
            target.mkdir(parents=True, exist_ok=True)
            archive.extractall(target)
        return target

    def versions(self, character_id: str) -> Json:
        """``current`` and ``versions``, newest first."""
        return self._json("GET", f"/characters/{quote(character_id)}/versions")

    def use_version(self, character_id: str, version: int) -> Json:
        """Put an earlier package back in use."""
        return self._json("POST", f"/characters/{quote(character_id)}/versions/{int(version)}/use", {})

    def sync(self, character_id: str, folder: str | Path, adapter: str = "generic",
             version: int | None = None, overwrite_edits: bool = False) -> Json:
        """Bring a game folder up to date, downloading only the files that are different.

        A note in ``.spriteforge/`` remembers what was imported. A file that someone edited by hand
        after that is left alone and listed in ``edited``, unless ``overwrite_edits``.
        Returns ``version``, ``written``, ``removed`` and ``edited``.
        """
        base = f"/characters/{quote(character_id)}/export/{quote(adapter)}/files"
        ask = "" if version is None else f"?version={int(version)}"
        wanted = self._json("GET", base + ask)
        root = Path(folder).resolve()
        note = root / ".spriteforge" / f"{character_id}.{adapter}.json"
        before: Json = json.loads(note.read_text("utf-8"))["files"] if note.is_file() else {}
        after: Json = {}
        fresh: list[tuple[str, Path, bytes]] = []
        edited: list[str] = []
        for file in wanted["files"]:
            path, digest = file["path"], file["sha256"]
            target = _inside(root, path)
            here = _digest(target)
            after[path] = digest
            if here == digest:
                continue
            if here and path in before and here != before[path] and not overwrite_edits:
                after[path] = before[path]
                edited.append(path)
                continue
            data = self._send("GET", f"{base}/{quote(path)}?version={wanted['version']}")
            if hashlib.sha256(data).hexdigest() != digest:
                raise SpriteForgeError(f"{path} changed on the server during the import; try again")
            fresh.append((path, target, data))
        # Pictures first: an engine that reloads by itself finds them when the text files change.
        for _, target, data in sorted(fresh, key=lambda f: not f[0].endswith(".png")):
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            partial.write_bytes(data)
            os.replace(partial, target)
        removed = []
        for path in before.keys() - after.keys():
            target = _inside(root, path)
            here = _digest(target)
            if here and here != before[path] and not overwrite_edits:
                edited.append(path)
            elif here:
                target.unlink()
                removed.append(path)
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps({
            "character_id": character_id, "adapter": adapter, "version": wanted["version"],
            "files": after}, indent=1), "utf-8")
        return {"version": wanted["version"], "written": sorted(f[0] for f in fresh),
                "removed": sorted(removed), "edited": sorted(edited)}

    def follow(self, character_id: str, folder: str | Path, adapter: str = "generic",
               every_s: float = 2, should_stop: Stop = lambda: False) -> Iterator[Json]:
        """Keep a game folder up to date. Gives the result of ``sync`` each time that files change."""
        path = f"/characters/{quote(character_id)}/export/{quote(adapter)}/files"
        seen = None
        while not should_stop():
            try:
                now = self._json("GET", path)["delivery_hash"]
                if now != seen:
                    done = self.sync(character_id, folder, adapter)
                    seen = now
                    if done["written"] or done["removed"]:
                        yield done
            except SpriteForgeError as error:
                if error.status not in (None, 404):  # not started, or not compiled yet
                    raise
            time.sleep(every_s)

    def make(self, text: str, folder: str | Path, character_id: str | None = None,
             adapter: str = "generic", on_progress: Progress | None = None,
             should_cancel: Stop | None = None, **options: Any) -> Path:
        """From a description to the files of a playable character, in one call.

        The sheet is approved without a person looking at it. Use the single steps to review it.
        """
        made = self.create(text, character_id=character_id)["stable_id"]
        self.approve(made)
        self.wait(self.animate(made, **options), on_progress, should_cancel=should_cancel)
        self.wait(self.compile(made), on_progress, should_cancel=should_cancel)
        self.sync(made, folder, adapter)
        return Path(folder)

    # --- transport ------------------------------------------------------------------------
    def _json(self, method: str, path: str, body: Json | None = None) -> Json:
        data = None if body is None else json.dumps(body).encode()
        return dict(json.loads(self._send(method, path, data)))

    def _send(self, method: str, path: str, body: bytes | None = None,
              kind: str = "application/json") -> bytes:
        request = urllib.request.Request(
            f"{self.url}/v1{path}", body, {"Content-Type": kind} if body is not None else {},
            method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as answer:
                return bytes(answer.read())
        except urllib.error.HTTPError as error:
            raise SpriteForgeError(_detail(error.read()) or str(error), error.code) from error
        except urllib.error.URLError as error:
            raise SpriteForgeError(
                f"no SpriteForge at {self.url} ({error.reason}); start it with: spriteforge serve"
            ) from error


def _inside(root: Path, path: str) -> Path:
    target = (root / path).resolve()
    if not target.is_relative_to(root) or target == root:
        raise SpriteForgeError(f"unsafe path in the package: {path}")
    return target


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _detail(raw: bytes) -> str:
    try:
        detail = json.loads(raw)["detail"]
    except (ValueError, KeyError, TypeError):
        return ""
    if isinstance(detail, list):
        return "; ".join(f"{'.'.join(map(str, d['loc'][1:]))}: {d['msg']}" for d in detail)
    return str(detail)
