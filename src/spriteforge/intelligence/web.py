"""Research on the web, kept apart from the card.

A search returns a supplement: facts, each with its page and passage. Nothing reaches the
character until a person accepts it, and only text is fetched, never pictures.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from spriteforge import __version__
from spriteforge.contracts.models import (
    Attribute,
    CharacterSpec,
    CharacterSpecSupplement,
    Conflict,
    Evidence,
    now,
)
from spriteforge.domain.prompt import normalise
from spriteforge.intelligence.normalise import facts

Fetch = Callable[[str], bytes]
CONFIDENCE = 0.5  # a sentence that mentions a word is a hint, not a fact
PROTECTED = re.compile(
    r"\b(?:trademark|copyright|franchise|video ?game character|fictional character|personagem fictici|"
    r"personagem de|jogo eletronico|franquia|marca registrada|capcom|bandai|netherrealm|nintendo)")


class SearchFailed(RuntimeError):
    pass


@dataclass
class Page:
    title: str
    url: str
    text: str


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[Page]: ...


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": f"SpriteForge/{__version__}"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return bytes(response.read(2 * 2**20))
    except (urllib.error.URLError, TimeoutError) as error:
        raise SearchFailed(f"a pesquisa não respondeu: {error}") from error


class Wikipedia:
    """The public API of Wikipedia: free, without a key, and its text may be quoted (CC BY-SA)."""

    name = "wikipedia"

    def __init__(self, languages: tuple[str, ...] = ("pt", "en"), fetch: Fetch = fetch) -> None:
        self.languages = languages
        self.fetch = fetch

    def search(self, query: str, limit: int) -> list[Page]:
        pages: list[Page] = []
        for language in self.languages:
            values = urllib.parse.urlencode({
                "action": "query", "format": "json", "formatversion": 2, "generator": "search",
                "gsrsearch": query, "gsrlimit": limit, "prop": "extracts|info", "inprop": "url",
                "explaintext": 1, "exlimit": "max", "exintro": 1})
            raw = self.fetch(f"https://{language}.wikipedia.org/w/api.php?{values}")
            try:
                found: list[dict[str, Any]] = json.loads(raw).get("query", {}).get("pages", [])
            except json.JSONDecodeError as error:
                raise SearchFailed("a pesquisa devolveu uma resposta inválida") from error
            for page in sorted(found, key=lambda p: p.get("index", 0)):
                if page.get("extract"):
                    pages.append(Page(page["title"], page["fullurl"], page["extract"]))
        return pages


def research(
    spec: CharacterSpec, query: str, provider: SearchProvider, limit: int = 3
) -> CharacterSpecSupplement:
    evidence: list[Evidence] = []
    found: dict[str, Attribute] = {}
    notes: list[str] = []
    for page in provider.search(query, limit):
        if PROTECTED.search(normalise(page.text)) and not notes:
            notes.append(
                "A pesquisa encontrou um personagem de uma obra existente. Use só como referência de "
                "estilo e jogabilidade, e crie um personagem original.")
        for sentence in re.split(r"(?<=[.!?])\s+", page.text)[:60]:
            for name, value in facts(sentence).items():
                if name in found:
                    continue
                ident = f"web_{len(evidence) + 1:03d}"
                evidence.append(Evidence(
                    id=ident, source="web", text=sentence[:1000], url=page.url, title=page.title,
                    retrieved_at=now()))
                found[name] = Attribute(
                    value=value, confidence=CONFIDENCE, source="web", evidence_id=ident)
    if not found:
        notes.append("Nada útil foi encontrado para esta pesquisa.")
    return CharacterSpecSupplement(
        stable_id=f"{spec.stable_id}:research", character_id=spec.stable_id, query=query,
        attributes=found, evidence=evidence, notes=notes, conflicts=conflicts(spec, found))


def conflicts(spec: CharacterSpec, found: dict[str, Attribute]) -> list[Conflict]:
    mine = spec.attributes()
    return [Conflict(attribute=k, current=mine[k], proposed=v, locked=k in spec.visual.locked)
            for k, v in found.items()
            if k in mine and normalise(str(mine[k].value)) != normalise(str(v.value))]
