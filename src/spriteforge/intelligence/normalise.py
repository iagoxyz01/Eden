"""From the raw text of a card to attributes with a value, a confidence and an origin."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import numpy as np

from spriteforge.contracts.models import Attribute, Evidence, Source, Value
from spriteforge.domain.prompt import (
    ARCHETYPES,
    HAIR_WORDS,
    HEAD_WORDS,
    OFF_WORDS,
    WEAPON_WORDS,
    fix_typos,
    normalise,
)
from spriteforge.intelligence.ocr import Line
from spriteforge.pixel.color import to_hex
from spriteforge.storage.images import Rgba

# attribute -> the labels that cards use for it, without accents, in Portuguese and English
LABELS: dict[str, tuple[str, ...]] = {
    "name": ("nome", "name", "personagem", "character"),
    "species": ("raca", "especie", "race", "species"),
    "gender_presentation": ("genero", "sexo", "gender"),
    "age_range": ("idade", "age"),
    "body_type": ("corpo", "fisico", "porte", "body", "build", "tipo fisico", "altura",
                  "height"),
    "height_heads": ("altura em cabecas", "proporcao", "height ratio"),
    "hair": ("cabelo", "cabelos", "hair"),
    "face": ("rosto", "face", "cicatriz", "cicatrizes", "scars", "marcas"),
    "skin": ("pele", "skin"),
    "eyes": ("olhos", "olho", "eyes"),
    "outfit": ("roupa", "roupas", "traje", "vestimenta", "figurino", "outfit", "clothes", "costume",
               "aparencia", "appearance", "visual"),
    "headgear": ("cabeca", "chapeu", "headgear", "hat"),
    "accessories": ("acessorios", "acessorio", "accessories", "itens", "items"),
    "weapon": ("arma", "armas", "weapon", "weapons"),
    "archetype": ("arquetipo", "classe", "class", "archetype", "funcao", "role"),
    "combat_style": ("estilo de luta", "estilo de combate", "estilo", "fighting style",
                     "combat style"),
    "personality": ("personalidade", "personality"),
    "origin": ("origem", "historia", "origin", "story", "background", "lore", "descricao",
               "description"),
    "powers": ("poder", "poderes", "powers", "power", "elemento", "element"),
    "abilities": ("habilidade", "habilidades", "abilities", "skills", "ability"),
    "moves": ("golpe", "golpes", "movimentos", "moves", "ataques", "attacks", "especiais"),
}
_BY_LABEL = {label: name for name, labels in LABELS.items() for label in labels}
LISTS = {"accessories", "powers", "abilities", "moves"}
_LABELLED = re.compile(r"^\s*([^:=]{2,28}?)\s*[:=]\s*(.*)$")
# Attributes that describe the picture; a sentence made of them is what the generator reads.
PROMPT_ORDER = ("archetype", "species", "body_type", "outfit", "hair", "skin", "eyes", "headgear",
                "weapon", "accessories")


def _label(text: str) -> str | None:
    return _BY_LABEL.get(re.sub(r"[^a-z ]", "", normalise(text)).strip())


def _value(name: str, text: str) -> Value:
    text = re.sub(r"\s+", " ", text).strip(" .;,-•")
    if name in LISTS:
        return [t.strip(" .-•") for t in re.split(r"[;,•|/]| e | and ", text) if t.strip(" .-•")]
    if name == "height_heads":
        number = re.search(r"\d+(?:[.,]\d+)?", text)
        return float(number.group().replace(",", ".")) if number else text[:300]
    return text[:300]


def read_lines(
    lines: Iterable[Line], source: Source = "card", first: int = 1
) -> tuple[dict[str, Attribute], list[Evidence]]:
    """Labelled lines first (``Nome: Kael``, or a label with the value below), then loose text."""
    found: dict[str, Attribute] = {}
    evidence: list[Evidence] = []
    loose: list[Line] = []
    waiting: str | None = None

    def keep(name: str, line: Line, value: str, sure: float) -> None:
        nonlocal waiting
        waiting = None
        ident = f"src_{first + len(evidence):03d}"
        evidence.append(Evidence(id=ident, source=source, text=line.text[:1000]))
        new = _value(name, value)
        old = found.get(name)
        if old and isinstance(old.value, list) and isinstance(new, list):
            new = [*old.value, *[v for v in new if v not in old.value]]
        elif old and isinstance(old.value, str) and isinstance(new, str):
            new = f"{old.value}, {new}"[:300]
        found[name] = Attribute(value=new, confidence=round(line.confidence * sure, 2), source=source,
                                evidence_id=ident)

    for line in lines:
        match = _LABELLED.match(line.text)
        name = _label(match.group(1)) if match else None
        if match and name:
            if match.group(2).strip():
                keep(name, line, match.group(2), 0.95)
            else:
                waiting = name
            continue
        if _label(line.text):
            waiting = _label(line.text)
        elif waiting:
            keep(waiting, line, line.text, 0.85)
        else:
            loose.append(line)
    for line in loose:
        for name, value in facts(line.text).items():
            if name not in found:
                keep(name, line, value, 0.6)
    return found, evidence


def facts(text: str) -> dict[str, str]:
    """Attributes named in a free sentence, with the words that name them."""
    clean = fix_typos(text)
    out: dict[str, str] = {}
    rules: list[tuple[str, list[tuple[str, Any]]]] = [
        ("archetype", ARCHETYPES), ("weapon", [*WEAPON_WORDS]), ("headgear", [*HEAD_WORDS])]
    for name, table in rules:
        for pattern, _ in table:
            match = re.search(pattern, clean)
            if match and not re.search(r"\b(?:sem|without|no) (?:\w+ )?$", clean[: match.start()]):
                out[name] = _words_around(clean, match, 2 if name != "archetype" else 1)
                break
    for name, noun in (
            ("hair", r"cabelos?|\bhair"), ("eyes", r"\bolhos?|\beyes?"), ("skin", r"\bpele|\bskin"),
            ("face", r"cicatriz\w*|\bscars?\b"),
            ("outfit", r"quimono|kimono|\bgi\b|armadura|armou?r\b|tunica|casaco|\bcoat|jaqueta|jacket|"
                       r"\bmanto|\brobe|uniforme?|camisa|camiseta|shirt|vestido|\bdress|colete|\bvest\b|"
                       r"\broupas?|\bcapa\b|\bcape|\bcalcas?|\bshorts?\b"),
            ("species", r"\b(?:leao|leoa|lion(?:ess)?|gorila|gorilla|crocodil[oe]|jacare|lobo|wolf|"
                        r"dragao|dragon|demonio|demon|robo|robot|esqueleto|skeleton|golem|tigre|tiger|"
                        r"tubarao|shark|touro|minotauro|bull|zumbi|zombie|elf[oa]?|alien)\b"),
            ("body_type", r"baixinh[oa]|\bgord[oa]|\bgigante|\bgiant|\bmagr[oa]|musculos[oa]|"
                          r"\bfort(?:e|ao)\b|\bmuscular|\bfat\b|\bskinny|atletic[oa]|athletic")):
        match = re.search(noun, clean)
        if name == "species" and len(set(re.findall(noun, clean))) > 1:
            continue  # a mix of creatures is not one of them
        if match:
            out[name] = match.group() if name in ("species", "body_type") else (
                _words_around(clean, match, 3))
    if "hair" not in out and any(re.search(p, clean) for p, _ in HAIR_WORDS[:1]):
        out["hair"] = "careca"
    off = next((m for p, _ in OFF_WORDS if (m := re.search(p, clean))), None)
    if off:
        out["accessories"] = _words_around(clean, off, 1)
    return out


def _words_around(text: str, match: re.Match[str], after: int) -> str:
    """The noun, an adjective before it in English, and up to ``after`` words behind it."""
    start = text.rfind(" ", 0, match.start()) + 1
    tail = re.split(r"[,.;:]| (?:com|e|que|with|and|de um|in|no|na) ", text[match.start():])[0]
    words = tail.split()[: after + len(match.group().split())]
    english = re.search(r"(?:hair|eyes?|skin|scars?|shirt|coat|jacket|sword|kimono|armor)$",
                        match.group()) is not None
    if english:
        before = text[:match.start()].split()[-2:]
        stop = {"with", "and", "a", "an", "the", "has", "wears", "his", "her"}
        near = [w for w in before if w.strip(",.") not in stop and not w.endswith((",", "."))]
        return " ".join([*near, match.group()])
    said = " ".join([text[start:match.start()], *words]).strip()
    return re.sub(r"(?:\s+(?:de|do|da|dos|das|of|the))+$", "", said)


def read_data(data: dict[str, Any], source: Source = "card") -> tuple[
        dict[str, Attribute], list[Evidence]]:
    """A JSON card with free keys. Nested objects such as ``identity.hair`` are opened."""
    lines: list[Line] = []

    def walk(value: Any, key: str) -> None:
        if isinstance(value, dict):
            named = value.get("name")
            if isinstance(named, str) and _label(key.replace("_", " ")):
                walk(named, key)
                return
            simple = [str(v) for v in value.values() if isinstance(v, str | int | float)]
            if _label(key.replace("_", " ")) and len(simple) == len(value):
                walk(" ".join(simple), key)
                return
            for inner, child in value.items():
                walk(child, str(inner))
        elif isinstance(value, list):
            if all(isinstance(v, str) for v in value):
                walk("; ".join(value), key)
            else:
                for item in value:
                    walk(item, key)
        elif value not in (None, "", True, False):
            text = str(value).replace("_", " ").replace("\n", " ")
            lines.append(Line(f"{key.replace('_', ' ')}: {text}"[:900], 1.0))

    walk(data, "")
    return read_lines(lines, source)


def palette_of(image: Rgba, count: int = 6) -> list[str]:
    """Main colours of the figure. The colour of the border counts as background."""
    small = image[:: max(1, image.shape[0] // 160), :: max(1, image.shape[1] // 160)]
    rgb = small[..., :3].astype(np.int32)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    ground = np.median(border, 0)
    figure = (small[..., 3] > 128) & (np.abs(rgb - ground).max(-1) > 24)
    pixels = rgb[figure]
    if len(pixels) < 40:
        return []
    _, inverse, counts = np.unique(pixels // 32, axis=0, return_inverse=True, return_counts=True)
    out: list[np.ndarray[Any, Any]] = []
    for i in np.argsort(-counts):
        colour = pixels[inverse.reshape(-1) == i].mean(0)
        if all(np.abs(colour - c).max() > 40 for c in out):
            out.append(colour)
        if len(out) == count:
            break
    return [to_hex((int(c[0]), int(c[1]), int(c[2]))) for c in out]


def is_sentence(text: str) -> bool:
    """A description in free words, not a card with labels."""
    return bool(text.strip()) and not any(
        _label(line) or ((match := _LABELLED.match(line)) and _label(match.group(1)))
        for line in text.splitlines())


def prompt_from_sentence(text: str, attributes: dict[str, Attribute]) -> str:
    """The description itself, because the generator reads more in it than the attributes hold.

    What someone changed on the sheet takes the place of the words that said it before.
    """
    told = facts(text)
    said = " ".join(text.split())
    changes = []
    for key in PROMPT_ORDER:
        value = prompt_from({key: attributes[key]}) if key in attributes else ""
        was = told.get(key, "")
        if value != (prompt_from({key: Attribute(value=_value(key, was), confidence=1, source="text")})
                     if was else ""):
            changes.append((was, value))
    if changes:
        said = normalise(said)
        for was, value in changes:
            if was and was in said:
                said = said.replace(was, value, 1)
            elif value:
                said = f"{said}, {value}"
        said = re.sub(r"\s*\b(?:com|e|with|and)?\s*(?=,|$)", "", said)  # what a removal left hanging
    return re.sub(r"\s+", " ", said).strip(" ,")[:2000]


def prompt_from(attributes: dict[str, Attribute], name: str = "") -> str:
    """A sentence in the generator's own vocabulary, in a fixed order so that it is stable."""
    parts = []
    for key in PROMPT_ORDER:
        item = attributes.get(key)
        if item is None:
            continue
        if key == "weapon" and normalise(str(item.value)) in ("nenhuma", "nenhum", "none", "sem", "no"):
            parts.append("sem arma")
            continue
        value = " e ".join(item.value) if isinstance(item.value, list) else str(item.value)
        noun = {"hair": "cabelo", "skin": "pele", "eyes": "olhos"}.get(key)
        known = re.search(r"cabelo|hair|careca|bald|pele|skin|olho|eye", normalise(value))
        parts.append(value if not noun or known else f"{noun} {value}")
    return ", ".join(parts)[:2000] or name or "personagem"
