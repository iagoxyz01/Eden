"""The collection: files that a person brings in, with their origin, licence and purpose.

There are four things that must never be mixed up:

- ``knowledge``: documents to search and read. Reading one trains nothing.
- ``reference``: pictures to look at while a character is made.
- ``training``: files that may enter a fine-tuning set, if their licence allows it.
- weights: models. They are not files of this collection; ``licenses.py`` lists them.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import unicodedata
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import Field

from spriteforge.datasets import LICENSE_ALLOWLIST, DatasetEntry
from spriteforge.domain.base import SAFE_ID, SpecModel, sha256_bytes
from spriteforge.intelligence.card import CardRejected, detect
from spriteforge.storage.artifacts import NotFound, Workspace, write_json
from spriteforge.storage.images import read_image
from spriteforge.storage.paths import check_id, safe_join

Purpose = Literal["knowledge", "reference", "training"]
Topic = Literal["anatomy", "animation", "pose", "sprites", "model_sheet", "effects", "engine", "style",
                "other"]
MAX_PAGES = 600
MAX_BYTES = 100 * 1024 * 1024
_SUFFIX = {"pdf": ".pdf", "json": ".json", "text": ".txt", "image": ".png"}


class Notes(SpecModel):
    """What the person says about a file."""

    title: str = Field(default="", max_length=200)
    purpose: Purpose = "reference"
    topic: Topic = "other"
    source: str = Field(default="", max_length=300)
    source_url: str = Field(default="", max_length=500)
    author: str = Field(default="", max_length=200)
    license: str = Field(default="", max_length=80)
    attribution: str = Field(default="", max_length=500)
    training_allowed: bool = False
    reviewed: bool = False
    notes: str = Field(default="", max_length=2000)


class Item(Notes):
    id: str = Field(pattern=SAFE_ID)
    file: str
    kind: Literal["pdf", "image", "json", "text"]
    sha256: str
    size: int
    added: str
    pages: int = 0  # of text that can be searched
    width: int = 0
    height: int = 0


class Found(SpecModel):
    item: str
    title: str
    page: int
    text: str


class Library:
    def __init__(self, workspace: Workspace) -> None:
        self.root = workspace.root / "library"
        self.trash = workspace.root / "trash" / "library"

    def add(self, data: bytes, name: str, notes: Notes | None = None) -> Item:
        """Keep a file. The same bytes twice are one item."""
        digest = sha256_bytes(data)
        ident = f"lib_{digest[:16]}"
        folder = safe_join(self.root, ident)
        if (folder / "item.json").is_file():
            return self.get(ident)
        kind = detect(data)
        facts: dict[str, Any] = {}
        pages: list[str] = []
        if kind == "image":
            image = read_image(data)
            facts = {"height": image.shape[0], "width": image.shape[1]}
        elif kind == "pdf":
            pages = _pdf_pages(data)
        else:
            text = data.decode("utf-8-sig")
            if kind == "json":
                try:
                    json.loads(text)
                except json.JSONDecodeError as error:
                    raise CardRejected(f"the JSON is not valid: {error}") from error
            pages = [text[i:i + 4000] for i in range(0, len(text), 4000)]
        given = (notes or Notes()).model_dump()
        given["title"] = given["title"] or Path(name).stem[:200] or ident
        if notes is None:
            given["purpose"] = "reference" if kind == "image" else "knowledge"
        item = Item(**given, **facts, id=ident, file=f"{ident}{_suffix(kind, data)}", kind=kind,
                    sha256=digest, size=len(data), added=datetime.now(UTC).isoformat(timespec="seconds"),
                    pages=sum(bool(p.strip()) for p in pages))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / item.file).write_bytes(data)
        if kind == "image":
            _small(data).save(folder / "small.webp", "WEBP", quality=85)
        if pages:
            write_json(folder / "text.json", pages)
        write_json(folder / "item.json", item.model_dump())
        return item

    def get(self, ident: str) -> Item:
        path = safe_join(self.root, check_id(ident)) / "item.json"
        if not path.is_file():
            raise NotFound(f"library item {ident!r} does not exist")
        return Item.model_validate_json(path.read_text("utf-8"))

    def items(self) -> list[Item]:
        found = [self.get(p.parent.name) for p in self.root.glob("lib_*/item.json")]
        return sorted(found, key=lambda i: i.added, reverse=True)

    def path(self, ident: str, small: bool = False) -> Path:
        item = self.get(ident)
        folder = safe_join(self.root, ident)
        return folder / ("small.webp" if small and item.kind == "image" else item.file)

    def edit(self, ident: str, notes: Notes) -> Item:
        item = Item(**{**self.get(ident).model_dump(), **notes.model_dump()})
        write_json(safe_join(self.root, ident) / "item.json", item.model_dump())
        return item

    def remove(self, ident: str) -> None:
        self.get(ident)
        shutil.rmtree(self.trash / ident, ignore_errors=True)
        shutil.move(safe_join(self.root, ident), self.trash / ident)

    def search(self, words: str, limit: int = 20) -> list[Found]:
        """Pages of the documents that have the words, the best first. No model is involved."""
        # without its ending, "proporção" also finds "proporções"
        wanted = [w[:max(4, len(w) - 2)] for w in re.findall(r"\w+", _plain(words)) if len(w) > 2]
        if not wanted:
            return []
        ranked: list[tuple[float, Found]] = []
        for item in self.items():
            path = safe_join(self.root, item.id) / "text.json"
            if not path.is_file():
                continue
            for number, page in enumerate(json.loads(path.read_text("utf-8")), 1):
                text = _plain(page)
                hits = [len(re.findall(rf"\b{re.escape(w)}", text)) for w in wanted]
                if not all(hits):
                    continue
                score = sum(min(h, 8) for h in hits) / (1 + len(text) / 4000)
                ranked.append((score, Found(item=item.id, title=item.title, page=number,
                                            text=_around(page, text, wanted))))
        ranked.sort(key=lambda r: -r[0])
        return [f for _, f in ranked[:limit]]

    def export(self) -> bytes:
        """A training set: the allowed files and their manifest, checked by the dataset rules."""
        chosen = [i for i in self.items() if i.purpose == "training" and not problems(i)]
        if not chosen:
            raise ValueError("no item of the collection may be used for training")
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as pack:
            for item in chosen:
                pack.write(self.path(item.id), f"files/{item.file}")
            pack.writestr("dataset_manifest.jsonl", "".join(
                _entry(i).model_dump_json() + "\n" for i in chosen))
        return out.getvalue()


def problems(item: Item) -> list[str]:
    """Why an item may not enter a training set, in words. Empty when it may."""
    out = []
    if not item.source:
        out.append("falta dizer de onde veio")
    if not item.author:
        out.append("falta o autor")
    if not item.license:
        out.append("falta a licença")
    elif item.license not in LICENSE_ALLOWLIST:
        out.append(f"a licença {item.license} não está entre as que permitem treinar")
    if item.license == "CC-BY-4.0" and not item.attribution:
        out.append("a CC-BY pede o texto de crédito")
    if not item.training_allowed:
        out.append("o autor não liberou para treino")
    if not item.reviewed:
        out.append("ninguém conferiu ainda")
    return out


def _entry(item: Item) -> DatasetEntry:
    return DatasetEntry(
        asset_id=item.id, file=f"files/{item.file}", sha256=item.sha256, source=item.source,
        source_url=item.source_url, author=item.author, license=item.license,
        attribution=item.attribution, commercial_use=True, derivatives=True,
        training_allowed=item.training_allowed, review_status="approved" if item.reviewed else "pending",
        obtained_on=item.added[:10], notes=item.notes)


def _suffix(kind: str, data: bytes) -> str:
    if kind != "image":
        return _SUFFIX[kind]
    return ".jpg" if data[:3] == b"\xff\xd8\xff" else ".webp" if data[:4] == b"RIFF" else ".png"


def _small(data: bytes) -> Image.Image:
    image = Image.fromarray(read_image(data))
    image.thumbnail((480, 480))
    return image


def _pdf_pages(data: bytes) -> list[str]:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise CardRejected('PDF files need: pip install -e ".[cards]"') from None
    try:
        document = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as error:
        raise CardRejected(f"the PDF could not be opened: {error}") from error
    try:
        last = min(len(document), MAX_PAGES)
        return [document[n].get_textpage().get_text_range() for n in range(last)]
    finally:
        document.close()


def _plain(text: str) -> str:
    """Lower case without accents, letter by letter, so that positions stay the same."""
    return "".join((unicodedata.normalize("NFD", c)[0].lower() or c)[0] for c in text)


def _around(page: str, text: str, wanted: list[str]) -> str:
    """The stretch of a page with most of the words."""
    spots = sorted(m.start() for w in wanted for m in re.finditer(rf"\b{re.escape(w)}", text))
    best = max(spots, key=lambda s: sum(s <= other < s + 260 for other in spots))
    start = max(best - 60, 0)
    return " ".join(page[start:start + 340].split())
