"""The SDK: ask a running SpriteForge for characters from a game editor, a tool or a build script.

It uses only the Python standard library and nothing else of this package, so the file can also be
copied into another project. The server is started with ``spriteforge serve``.

    from spriteforge.client import SpriteForgeClient

    forge = SpriteForgeClient()
    folder = forge.make("lutadora de fogo com espada", "assets/lutadora", on_progress=print)
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

Json = dict[str, Any]
Progress = Callable[[Json], None]


class SpriteForgeError(Exception):
    """The server refused a request, or a job failed. ``status`` is the HTTP code, if there is one."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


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

        Options are those of the route: genre, style, backend, size, physique, stature, gear, parts.
        """
        return self._json("POST", f"/characters/{quote(character_id)}/animations", {
            "animations": list(animations) if animations else None, "mode": mode, **options})

    def compile(self, character_id: str) -> Json:
        """Put everything that was drawn into the package that an engine imports. Returns a job."""
        return self._json("POST", f"/characters/{quote(character_id)}/compile", {})

    def replace_frames(self, asset_id: str, frames: Sequence[str]) -> Json:
        """Redo some frames and leave the rest alone. The result is a new asset."""
        return self._json("POST", "/regenerate", {"asset_id": asset_id, "frames": list(frames)})

    # --- jobs -----------------------------------------------------------------------------
    def job(self, job_id: str) -> Json:
        return self._json("GET", f"/jobs/{quote(job_id)}")

    def cancel(self, job_id: str) -> Json:
        return self._json("POST", f"/jobs/{quote(job_id)}/cancel", {})

    def wait(self, job: Json, on_progress: Progress | None = None, every_s: float = 0.5,
             timeout_s: float | None = None) -> Json:
        """Wait for a job and return it finished. ``on_progress`` gets the job at each change."""
        limit = None if timeout_s is None else time.monotonic() + timeout_s
        seen = None
        while True:
            now = (job["status"], job["progress"], job["message"])
            if on_progress and now != seen:
                on_progress(job)
            seen = now
            if job["finished_at"]:
                break
            if limit is not None and time.monotonic() > limit:
                raise TimeoutError(f"job {job['id']} is still {job['status']}")
            time.sleep(every_s)
            job = self.job(job["id"])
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

    def make(self, text: str, folder: str | Path, character_id: str | None = None,
             adapter: str = "generic", on_progress: Progress | None = None, **options: Any) -> Path:
        """From a description to the files of a playable character, in one call.

        The sheet is approved without a person looking at it. Use the single steps to review it.
        """
        made = self.create(text, character_id=character_id)["stable_id"]
        self.approve(made)
        self.wait(self.animate(made, **options), on_progress)
        self.wait(self.compile(made), on_progress)
        return self.download(made, folder, adapter)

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


def _detail(raw: bytes) -> str:
    try:
        detail = json.loads(raw)["detail"]
    except (ValueError, KeyError, TypeError):
        return ""
    if isinstance(detail, list):
        return "; ".join(f"{'.'.join(map(str, d['loc'][1:]))}: {d['msg']}" for d in detail)
    return str(detail)
