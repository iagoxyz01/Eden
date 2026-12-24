"""Research on the web, kept apart from the card.

A search returns a supplement: facts, each with its page and passage. Nothing reaches the
character until a person accepts it, and only text is fetched, never pictures.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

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
from spriteforge.intelligence.prose import read

Fetch = Callable[[str], bytes]
CONFIDENCE = 0.4  # a page on something else that mentions a word is a hint, not a fact
ON_TOPIC = 0.6  # a sentence of the page about the character
STATED = 0.85  # a statement of Wikidata
PROTECTED = re.compile(
    r"\b(?:trademark|copyright|franchise|video ?game character|fictional character|personagem fictici|"
    r"personagem de|jogo eletronico|franquia|marca registrada|capcom|bandai|netherrealm|nintendo)")

OWNED = ("A pesquisa encontrou um personagem de uma obra existente. Use só como referência de "
         "estilo e jogabilidade, e crie um personagem original.")
PATIENCE = (2.0, 5.0)  # seconds between tries when a site asks to slow down


class SearchFailed(RuntimeError):
    pass


@dataclass
class Page:
    title: str
    url: str
    text: str
    item: str = ""  # its entry in Wikidata, such as Q193


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[Page]: ...


def fetch(url: str) -> bytes:
    """The answer of a site. One that says "too many requests" is asked again, a little later."""
    # a plain client name: the search says nothing about the person or the project
    request = urllib.request.Request(url, headers={"User-Agent": "python-client/1.0"})
    for wait in (*PATIENCE, None):
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return bytes(response.read(2 * 2**20))
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise SearchFailed(f"a pesquisa não respondeu: {error}") from error
            if wait is None:
                raise SearchFailed(
                    "o site pediu para esperar; tente de novo em alguns minutos") from error
            asked = str(error.headers.get("Retry-After", ""))
            time.sleep(min(float(asked), 15.0) if asked.isdigit() else wait)
        except (urllib.error.URLError, TimeoutError) as error:
            raise SearchFailed(f"a pesquisa não respondeu: {error}") from error
    raise AssertionError("unreachable")


def _answer(raw: bytes) -> dict[str, Any]:
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SearchFailed("a pesquisa devolveu uma resposta inválida") from error
    return answer if isinstance(answer, dict) else {}


class Wikipedia:
    """The public API of Wikipedia: free, without a key, and its text may be quoted (CC BY-SA)."""

    name = "wikipedia"

    def __init__(self, languages: tuple[str, ...] = ("pt", "en"), fetch: Fetch = fetch) -> None:
        self.languages = languages
        self.fetch = fetch

    def search(self, query: str, limit: int) -> list[Page]:
        """The introductions of the best pages, and the whole text of the one that is about the query."""
        pages: list[Page] = []
        for language in self.languages:
            found = self._pages(language, {
                "generator": "search", "gsrsearch": query, "gsrlimit": limit,
                "exlimit": "max", "exintro": 1})
            titled = next((p for p in found if about(p.title, query)), None)
            if titled:
                whole = self._pages(language, {"titles": titled.title, "exlimit": 1})
                found = [*whole, *[p for p in found if p is not titled]] if whole else found
            pages += found
        return pages

    def _pages(self, language: str, asked: dict[str, Any]) -> list[Page]:
        values = urllib.parse.urlencode({
            "action": "query", "format": "json", "formatversion": 2,
            "prop": "extracts|info|pageprops", "inprop": "url",
            "ppprop": "wikibase_item", "explaintext": 1, "redirects": 1, **asked})
        answer = _answer(self.fetch(f"https://{language}.wikipedia.org/w/api.php?{values}"))
        found: list[dict[str, Any]] = answer.get("query", {}).get("pages", [])
        return [Page(p["title"], p["fullurl"], p["extract"],
                     p.get("pageprops", {}).get("wikibase_item", ""))
                for p in sorted(found, key=lambda p: p.get("index", 0)) if p.get("extract")]

    def entry(self, item: str) -> tuple[str, list[tuple[str, str]]]:
        """The page of an entry in Wikidata and its statements, as attribute and value."""
        ask = "https://www.wikidata.org/w/api.php?action=wbgetentities&format=json&"
        languages = "|".join(self.languages)
        raw = self.fetch(ask + urllib.parse.urlencode({"ids": item, "props": "claims"}))
        claims = _answer(raw).get("entities", {}).get(item, {}).get("claims", {})
        said: list[tuple[str, str]] = []
        for code, attribute in STATEMENTS.items():
            for claim in claims.get(code, [])[:6]:
                value = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {})
                if isinstance(value, dict) and value.get("id"):
                    said.append((attribute, value["id"]))
        if not said:
            return "", []
        wanted = list(dict.fromkeys(i for _, i in said))[:50]
        labels = _answer(self.fetch(ask + urllib.parse.urlencode({
            "ids": "|".join(wanted), "props": "labels", "languages": languages}))).get("entities", {})
        out = []
        for attribute, ident in said:
            names = labels.get(ident, {}).get("labels", {})
            label = next((names[k]["value"] for k in self.languages if k in names), "")
            if label:
                out.append((attribute, label))
        return f"https://www.wikidata.org/wiki/{item}", out


# Statements of Wikidata that describe a character.
STATEMENTS = {"P1884": "hair", "P1340": "eyes", "P21": "gender_presentation", "P2563": "powers",
              "P520": "weapon", "P106": "archetype", "P641": "combat_style"}
_MANY = ("powers", "combat_style", "archetype", "weapon")
# Occupations that make a fighter; "writer" and "painter" say little to somebody who draws a sprite.
_FIGHTER = re.compile(r"\b(?:samurai|ronin|guerreir|soldad|espadachim|lutador|ninja|cavaleir|pirata|"
                      r"mercenari|militar|general|artista marcial|assassin|cacador|warrior|soldier|"
                      r"swordsman|fighter|knight|pirate|mercenary|martial artist|hunter|monk|monge)")
_LISTS = ("powers", "abilities", "moves")

def about(title: str, query: str) -> bool:
    """Whether a page is on what was asked: "Miyamoto Musashi" for "musashi"."""
    asked = set(re.findall(r"\w+", normalise(query)))
    named = set(re.findall(r"\w+", normalise(re.sub(r"\(.*?\)", "", title))))
    return bool(asked) and (named <= asked or asked <= named)


def research(
    spec: CharacterSpec, query: str, provider: SearchProvider, limit: int = 3
) -> CharacterSpecSupplement:
    evidence: list[Evidence] = []
    found: dict[str, Attribute] = {}
    notes: list[str] = []

    def keep(name: str, value: str, sure: float, passage: str, title: str, url: str) -> None:
        old = found.get(name)
        if old and name in _LISTS and isinstance(old.value, list):
            if len(old.value) < 6 and all(normalise(v) != normalise(value) for v in old.value):
                old.value = [*old.value, value]
            return
        if old:  # another page that says the same makes it surer
            same = normalise(str(old.value)) == normalise(value)
            if same and evidence[int((old.evidence_id or "_1").split("_")[1]) - 1].url != url:
                old.confidence = min(round(old.confidence + 0.15, 2), 0.95)
            return
        ident = f"web_{len(evidence) + 1:03d}"
        evidence.append(Evidence(id=ident, source="web", text=passage[:1000], url=url, title=title,
                                 retrieved_at=now()))
        found[name] = Attribute(value=[value] if name in _LISTS else value, confidence=sure,
                                source="web", evidence_id=ident)

    pages = provider.search(query, limit)
    # what is about the character counts before what only mentions it
    pages.sort(key=lambda p: not about(p.title, query))
    known: set[str] = set()
    for page in pages:
        named = about(page.title, query)
        if named and page.item and page.item not in known and isinstance(provider, Wikipedia):
            known.add(page.item)
            try:
                url, said = provider.entry(page.item)
            except SearchFailed as error:  # the text of the page is still there
                url, said = "", []
                notes.append(f"O Wikidata não respondeu, então faltam os dados de lá: {error}")
            grouped: dict[str, list[str]] = {}
            for name, value in said:
                grouped.setdefault(name, []).append(value)
            for name, values in grouped.items():
                if name == "archetype":
                    values = [v for v in values if _FIGHTER.search(normalise(v))] or values
                shown = ", ".join(values[:3]) if name in _MANY else values[0]
                for value in values if name in _LISTS else [shown]:
                    keep(name, value, STATED, ", ".join(values), f"{page.title} (Wikidata)", url)
        if not named:  # one page on the character is worth more than ten that mention a word of it
            if not any(about(p.title, query) for p in pages):
                for sentence in re.split(r"(?<=[.!?])\s+|\n+", page.text)[:40]:
                    for name, value in facts(sentence).items():
                        keep(name, value, CONFIDENCE, sentence, page.title, page.url)
            continue
        if PROTECTED.search(normalise(page.text[:900])) and OWNED not in notes:
            notes.append(OWNED)
        for told in read(page.title, page.text):
            keep(told.attribute, told.value, ON_TOPIC, told.passage, page.title, page.url)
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
