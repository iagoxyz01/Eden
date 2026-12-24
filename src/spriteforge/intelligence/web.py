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
from spriteforge.fighter.talents import element_of
from spriteforge.intelligence.normalise import facts

Fetch = Callable[[str], bytes]
CONFIDENCE = 0.4  # a page on something else that mentions a word is a hint, not a fact
ON_TOPIC = 0.6  # a sentence of the page about the character
STATED = 0.85  # a statement of Wikidata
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
    item: str = ""  # its entry in Wikidata, such as Q193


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
_LISTS = ("powers", "abilities", "moves")

_ABLE = re.compile(
    r"\b(?:capaz de|capacidade de|habilidades? de|poder(?:es)? de|consegue|domina|manipula\w*|"
    r"pode (?:lancar|controlar|voar|criar|usar|disparar|gerar)|"
    r"able to|ability to|power to|capable of|manipulat\w+|"
    r"can (?:fire|control|fly|create|use|shoot|throw|generate))\b")
_TEMPER = re.compile(
    r"\b(?:personalidade|temperamento|carater|e (?:descrit[oa]|conhecid[oa]) como|personality|"
    r"is (?:described|portrayed|depicted) as)\b")
_FIGHTS = re.compile(
    r"\b(?:karate|carate|judo|jiu.?jitsu|kung.?fu|wushu|muay ?thai|boxe|boxing|kickbox\w*|taekwondo|"
    r"capoeira|sumo|sambo|ninjutsu|wing chun|krav maga|aikido|kendo|kenjutsu|esgrima|fencing|savate|"
    r"luta livre|wrestling|artes marciais mistas|mixed martial arts|ansatsuken)\b")


def about(title: str, query: str) -> bool:
    """Whether a page is on what was asked: "Miyamoto Musashi" for "musashi"."""
    asked = set(re.findall(r"\w+", normalise(query)))
    named = set(re.findall(r"\w+", normalise(re.sub(r"\(.*?\)", "", title))))
    return bool(asked) and (named <= asked or asked <= named)


def _told(sentence: str, first: bool) -> dict[str, str]:
    """What a sentence says besides looks: origin, temper, school and powers."""
    clean = normalise(sentence)
    out: dict[str, str] = {}
    if first:
        out["origin"] = sentence[:300]
    if style := _FIGHTS.search(clean):
        out["combat_style"] = style.group()
    if _TEMPER.search(clean):
        out["personality"] = sentence[:300]
    if able := _ABLE.search(clean):
        out["abilities"] = re.split(r"[;:]", sentence[able.start():])[0].strip(" .,")[:120]
    if element := element_of(sentence):
        out["powers"] = element.label
    return out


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
            except SearchFailed:  # the text of the page is still there
                url, said = "", []
            grouped: dict[str, list[str]] = {}
            for name, value in said:
                grouped.setdefault(name, []).append(value)
            for name, values in grouped.items():
                shown = ", ".join(values[:3]) if name in _MANY else values[0]
                for value in values if name in _LISTS else [shown]:
                    keep(name, value, STATED, ", ".join(values), f"{page.title} (Wikidata)", url)
        if PROTECTED.search(normalise(page.text)) and not notes:
            notes.append(
                "A pesquisa encontrou um personagem de uma obra existente. Use só como referência de "
                "estilo e jogabilidade, e crie um personagem original.")
        text = re.sub(r"\n?=+ [^=\n]+ =+\n?", "\n", page.text)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        for i, sentence in enumerate(sentences[:400 if named else 40]):
            for name, value in {**facts(sentence), **(_told(sentence, i == 0) if named else {})}.items():
                keep(name, value, ON_TOPIC if named else CONFIDENCE, sentence, page.title, page.url)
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
