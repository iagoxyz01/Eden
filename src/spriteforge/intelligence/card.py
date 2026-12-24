"""Open a character card: work out what the file is, and get its text and its picture out."""

from __future__ import annotations

import base64
import binascii
import io
import json
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from PIL import Image

from spriteforge.domain.base import sha256_bytes
from spriteforge.intelligence.ocr import Line, TextReader
from spriteforge.storage.images import ImageRejected, Rgba, read_image

Kind = Literal["image", "pdf", "json", "text"]
MAX_PAGES = 8
PDF_SCALE = 2.0  # 144 dots per inch: enough for small print


class CardRejected(ValueError):
    pass


@dataclass
class Card:
    kind: Kind
    content_hash: str
    name: str = ""
    lines: list[Line] = field(default_factory=list)
    pages: list[Rgba] = field(default_factory=list)
    data: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)


def detect(data: bytes) -> Kind:
    """By content, never by the file name."""
    head = data[:16]
    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith((b"\x89PNG", b"\xff\xd8\xff")) or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
        return "image"
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CardRejected("use a PNG, JPG, WEBP, PDF, JSON or text file") from None
    if "\x00" in text:
        raise CardRejected("use a PNG, JPG, WEBP, PDF, JSON or text file")
    return "json" if text.lstrip().startswith("{") else "text"


def read_card(
    data: bytes, name: str = "", reader: TextReader | None = None, max_pixels: int = 4096 * 4096
) -> Card:
    kind = detect(data)
    card = Card(kind=kind, content_hash=f"sha256:{sha256_bytes(data)}", name=name)
    if kind == "json":
        try:
            loaded = json.loads(data.decode("utf-8-sig"))
        except json.JSONDecodeError as error:
            raise CardRejected(f"the JSON is not valid: {error}") from error
        card.data = _inner(loaded)
    elif kind == "text":
        card.lines = _plain(data.decode("utf-8-sig"))
    elif kind == "pdf":
        extracted = _read_pdf(card, data, max_pixels)
        _text_from_pdf(card, extracted, reader)
    else:
        card.pages = [read_image(data, max_pixels)]
        card.data = _embedded(data)
    if kind == "image" and not card.data:
        _read_pixels(card, reader)
    return card


def _plain(text: str) -> list[Line]:
    return [Line(t.strip(), 1.0) for t in text.splitlines() if t.strip()]


def _inner(loaded: Any) -> dict[str, Any]:
    if not isinstance(loaded, dict):
        raise CardRejected("the JSON must be an object")
    inner = loaded.get("data")
    return inner if isinstance(inner, dict) else loaded


def _embedded(data: bytes) -> dict[str, Any] | None:
    """Some PNG cards carry their sheet as base64 JSON in a text chunk called ``chara``."""
    with Image.open(io.BytesIO(data)) as image:
        raw = getattr(image, "text", {}).get("chara")
    if not raw:
        return None
    try:
        return _inner(json.loads(base64.b64decode(raw, validate=True)))
    except (binascii.Error, ValueError):
        return None


def _read_pdf(card: Card, data: bytes, max_pixels: int) -> list[list[Line]]:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise CardRejected('PDF cards need: pip install -e ".[cards]"') from None
    try:
        document = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as error:
        raise CardRejected(f"the PDF could not be opened: {error}") from error
    extracted = []
    try:
        if len(document) > MAX_PAGES:
            card.warnings.append(f"O PDF tem {len(document)} páginas; li as {MAX_PAGES} primeiras.")
        for number in range(min(len(document), MAX_PAGES)):
            page = document[number]
            width, height = page.get_size()
            scale = min(PDF_SCALE, (max_pixels / max(width * height, 1)) ** 0.5)
            image = page.render(scale=scale).to_pil().convert("RGBA")
            card.pages.append(np.asarray(image).copy())
            extracted.append(_plain(page.get_textpage().get_text_range()))
    finally:
        document.close()
    return extracted


def _text_from_pdf(card: Card, extracted: list[list[Line]], reader: TextReader | None) -> None:
    """A PDF may mix selectable text and scanned pages; OCR only the latter, in page order."""
    missing = [i for i, lines in enumerate(extracted) if not lines]
    ready = bool(missing and reader is not None and reader.available()[0])
    for i, lines in enumerate(extracted):
        if lines:
            card.lines.extend(lines)
        elif ready and reader is not None:
            try:
                card.lines.extend(reader.read(card.pages[i]))
            except RuntimeError as error:
                raise ImageRejected(f"the text reader failed on PDF page {i + 1}: {error}") from error
    if missing and not ready:
        pages = ", ".join(str(i + 1) for i in missing)
        card.warnings.append(f"PDF: páginas sem texto extraível ({pages}); instale o OCR "
                             'com pip install -e ".[cards]" ou preencha os campos na revisão.')
    if not card.lines:
        card.warnings.append("Não encontrei texto no Card. Preencha os campos na revisão.")


def _read_pixels(card: Card, reader: TextReader | None) -> None:
    if reader is None or not reader.available()[0]:
        card.warnings.append(
            "Não consegui ler o texto da imagem: o leitor de texto (OCR) não está instalado. "
            'Use pip install -e ".[cards]" ou preencha os campos na revisão.')
        return
    for page in card.pages:
        try:
            card.lines += reader.read(page)
        except RuntimeError as error:
            raise ImageRejected(f"the text reader failed: {error}") from error
    if not card.lines:
        card.warnings.append("Não encontrei texto no Card. Preencha os campos na revisão.")
