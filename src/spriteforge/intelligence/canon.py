"""The life of a character: sources, analysis, review, approval, and changes after that."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from spriteforge.contracts.models import (
    PERSONAL,
    VISUAL,
    Attribute,
    CharacterSpec,
    CharacterSpecSupplement,
    CombatSpec,
    Evidence,
    SourceFile,
    Value,
    VisualIdentitySpec,
    now,
)
from spriteforge.contracts.schemas import load
from spriteforge.domain.base import sha256_bytes, sha256_json
from spriteforge.intelligence.card import Card, read_card
from spriteforge.intelligence.look import look_of
from spriteforge.intelligence.normalise import (
    is_sentence,
    palette_of,
    prompt_from,
    prompt_from_sentence,
    read_data,
    read_lines,
)
from spriteforge.intelligence.ocr import RapidReader, TextReader
from spriteforge.intelligence.web import SearchProvider, Wikipedia, conflicts, research
from spriteforge.learning.lab import suggest
from spriteforge.storage.artifacts import NotFound, Workspace, write_json
from spriteforge.storage.images import Rgba, write_png
from spriteforge.storage.paths import check_id, safe_join

KNOWN = (*VISUAL, *PERSONAL)
TYPED = "texto"  # the name of the source that holds a typed description


class Locked(ValueError):
    """An approved attribute was about to change without being unlocked."""


class Canon:
    def __init__(
        self, workspace: Workspace, reader: TextReader | None = None,
        provider: SearchProvider | None = None,
    ) -> None:
        self.workspace = workspace
        self.reader = reader or RapidReader()
        self.provider = provider or Wikipedia()

    # --- files ------------------------------------------------------------------------
    def folder(self, character_id: str) -> Path:
        return self.workspace.character_dir(character_id)

    def exists(self, character_id: str) -> bool:
        return (self.folder(character_id) / "canon.json").is_file()

    def get(self, character_id: str) -> CharacterSpec:
        path = self.folder(character_id) / "canon.json"
        if not path.is_file():
            raise NotFound(f"character {character_id!r} does not exist")
        spec = load("character-spec", json.loads(path.read_text("utf-8")))
        assert isinstance(spec, CharacterSpec)
        return spec

    def all(self) -> list[CharacterSpec]:
        found = sorted((self.workspace.root / "characters").glob("*/canon.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        return [self.get(p.parent.name) for p in found]

    def _save(self, spec: CharacterSpec) -> CharacterSpec:
        """Every save is a revision, so any earlier state can be read or brought back."""
        folder = self.folder(spec.stable_id)
        spec.updated_at = spec.visual.updated_at = spec.combat.updated_at = now()
        names = spec.attributes()
        spec.name = str(names["name"].value)[:120] if "name" in names else spec.name
        text = self._description(spec)
        spec.prompt = prompt_from_sentence(text, names) if is_sentence(text) else (
            prompt_from(names, spec.name))
        document = CharacterSpec.model_validate(spec.model_dump()).model_dump(mode="json")
        write_json(folder / "revisions" / f"r{spec.revision:04d}.json", document)
        write_json(folder / "canon.json", document)
        return spec

    def _description(self, spec: CharacterSpec) -> str:
        """The text that the character was created with, if there was one."""
        for source in spec.sources:
            if source.kind == "text" and source.name == TYPED:
                digest = source.content_hash.removeprefix("sha256:")
                path = self.folder(spec.stable_id) / "sources" / digest
                return path.read_text("utf-8") if path.is_file() else ""
        return ""

    def revisions(self, character_id: str) -> list[int]:
        self.get(character_id)
        return sorted(int(p.stem[1:]) for p in (self.folder(character_id) / "revisions").glob("r*.json"))

    def revision(self, character_id: str, number: int) -> CharacterSpec:
        path = self.folder(character_id) / "revisions" / f"r{number:04d}.json"
        if not path.is_file():
            raise NotFound(f"revision {number} does not exist")
        return CharacterSpec.model_validate_json(path.read_text("utf-8"))

    def undo(self, character_id: str, number: int | None = None) -> CharacterSpec:
        """Bring back an earlier revision as a new one; nothing is lost."""
        current = self.get(character_id)
        old = self.revision(character_id, number or current.revision - 1)
        old.revision = self.revisions(character_id)[-1] + 1
        return self._save(old)

    # --- intake -----------------------------------------------------------------------
    def create(
        self, *, name: str = "", text: str = "", data: dict[str, Any] | None = None,
        character_id: str | None = None,
    ) -> CharacterSpec:
        ident = check_id(character_id) if character_id else f"chr_{uuid.uuid4().hex[:12]}"
        if self.exists(ident):
            raise FileExistsError(f"character {ident!r} already exists")
        if data and "visual" in data and "stable_id" in data:  # a complete manual spec
            spec = load("character-spec", {**data, "stable_id": ident})
            assert isinstance(spec, CharacterSpec)
            spec.status, spec.approved_at, spec.revision = "draft", None, 1
            return self._save(spec)
        spec = CharacterSpec(
            stable_id=ident, name=name, visual=VisualIdentitySpec(stable_id=f"{ident}:visual"),
            combat=CombatSpec(stable_id=f"{ident}:combat"))
        if text or data:
            raw = text.encode() if text else json.dumps(data).encode()
            kind = "text" if text else "json"
            self._store(spec, raw, TYPED if text else "dados", kind, 1)
            self._merge(spec, *(read_lines(read_card(raw).lines, "text") if text
                                else read_data(data or {}, "text")))
        if name:
            spec.identity["name"] = Attribute(value=name, confidence=1, source="user")
        return self._save(spec)

    def _store(self, spec: CharacterSpec, data: bytes, name: str, kind: str, pages: int) -> str:
        digest = sha256_bytes(data)
        path = self.folder(spec.stable_id) / "sources" / digest
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if all(s.content_hash != f"sha256:{digest}" for s in spec.sources):
            spec.sources = [*spec.sources, SourceFile.model_validate({
                "kind": kind, "name": name[:200], "content_hash": f"sha256:{digest}", "pages": pages})]
        return digest

    def add_source(self, character_id: str, data: bytes, name: str = "") -> CharacterSpec:
        """Keep a card or a reference picture. Nothing is read until ``analyze``."""
        spec = self.get(character_id)
        card = read_card(data, name, None)  # refuses what is not a card
        kind = "json" if card.kind == "json" else "text" if card.kind == "text" else "character_card"
        self._store(spec, data, name, kind, max(1, len(card.pages)))
        spec.revision += 1
        return self._save(spec)

    def analyze(self, character_id: str) -> CharacterSpec:
        """Read every source into the draft. Values that a person typed are kept."""
        spec = self.get(character_id)
        self._must_be_open(spec)
        spec.warnings = []
        portrait: Rgba | None = None
        body = spec.group_of("body_type").get("body_type")
        if body and body.source == "inferred" and any(
            e.id == body.evidence_id and e.text.startswith("Silhueta do Card reconhecida")
            for e in spec.evidence
        ):
            # Recompute only our provisional guess when the draft or classifier changes.
            del spec.group_of("body_type")["body_type"]
        for source in spec.sources:
            digest = source.content_hash.removeprefix("sha256:")
            data = (self.folder(character_id) / "sources" / digest).read_bytes()
            card = read_card(data, source.name, self.reader)
            found, evidence = read_data(card.data) if card.data else read_lines(card.lines)
            self._merge(spec, found, evidence)
            if card.pages:
                portrait = self._portrait(spec, card)
            spec.warnings += [w for w in card.warnings if w not in spec.warnings]
        explicit = {"species", "body_type", "archetype"} & spec.attributes().keys()
        if portrait is not None and not explicit and not self._description(spec):
            self._suggest_body(spec, portrait)
        missing = [k for k in ("name", "hair", "outfit") if k not in spec.attributes()]
        if missing:
            spec.warnings.append("Faltou no Card: " + ", ".join(missing) + ". Confira na revisão.")
        spec.revision += 1
        return self._save(spec)

    def _suggest_body(self, spec: CharacterSpec, portrait: Rgba) -> None:
        result = suggest(self.workspace.root, portrait)
        if result is None:
            return
        body, version = result
        proof = Evidence(id="shape", source="inferred",
                         text=f"Silhueta do Card reconhecida pela rede local v{version}")
        # Conservative review priority, not an estimate of accuracy on real cards.
        proposal = Attribute(value=body, confidence=0.4, source="inferred", evidence_id=proof.id)
        self._merge(spec, {"body_type": proposal}, [proof])
        spec.warnings.append(f"A rede local v{version} sugere corpo {body}. Confira antes de aprovar.")

    def _portrait(self, spec: CharacterSpec, card: Card) -> Rgba:
        looks = [look_of(page).items() for page in card.pages]
        # A card may have a written cover and the drawing on a later page.
        index = max(range(len(looks)), key=lambda i: len(looks[i]))
        portrait = card.pages[index]
        write_png(self.folder(spec.stable_id) / "references" / "card.png", portrait)
        if not spec.visual.palette:
            spec.visual.palette = palette_of(portrait)
        seen = {name: value for name, value in looks[index]
                if name not in spec.attributes()}  # what the card says in words is surer
        if not seen:
            return portrait
        proof = Evidence(id="look", source="inferred",
                         text=f"Cores vistas na imagem do Card, página {index + 1}")
        guesses = {name: Attribute(value=value, confidence=0.4, source="inferred", evidence_id=proof.id)
                   for name, value in seen.items()}
        self._merge(spec, guesses, [proof])
        spec.warnings.append("Tirei das cores da imagem: " + ", ".join(seen.values())
                             + ". É um palpite, confira na revisão.")
        return portrait

    def _merge(
        self, spec: CharacterSpec, found: dict[str, Attribute], evidence: Iterable[Evidence]
    ) -> None:
        """Evidence ids are renumbered, so that several sources can be read into one spec."""
        renamed = {}
        for item in evidence:
            same = next((e for e in spec.evidence if e.text == item.text and e.url == item.url
                         and e.source == item.source), None)
            if same is None:
                same = item.model_copy(update={"id": f"src_{len(spec.evidence) + 1:03d}"})
                spec.evidence = [*spec.evidence, same]
            renamed[item.id] = same.id
        for name, attribute in found.items():
            group = spec.group_of(name)
            old = group.get(name)
            if old and (old.source == "user" or old.confidence > attribute.confidence):
                continue
            group[name] = attribute.model_copy(update={
                "evidence_id": renamed.get(attribute.evidence_id or "")})

    # --- review -----------------------------------------------------------------------
    @staticmethod
    def _must_be_open(spec: CharacterSpec) -> None:
        if spec.status == "locked":
            raise Locked("o personagem já foi aprovado; desbloqueie antes de mudar a identidade")

    def edit(
        self, character_id: str, changes: dict[str, Value | None], unlock: bool = False
    ) -> CharacterSpec:
        """Set attributes by hand; ``None`` removes one. Locked ones need ``unlock``."""
        spec = self.get(character_id)
        unknown = [k for k in changes if k not in KNOWN]
        if unknown:
            raise ValueError(f"unknown attributes {unknown}; use {', '.join(KNOWN)}")
        held = [k for k in changes if k in spec.visual.locked]
        if held and not unlock:
            raise Locked("atributos aprovados não mudam sem confirmação: " + ", ".join(held))
        for name, value in changes.items():
            group = spec.group_of(name)
            if value is None:
                group.pop(name, None)
            else:
                group[name] = Attribute(value=value, confidence=1, source="user")
        spec.visual.locked = [k for k in spec.visual.locked if k in spec.attributes()]
        spec.revision += 1
        return self._save(spec)

    def approve(self, character_id: str, locked: list[str] | None = None) -> CharacterSpec:
        """Freeze the visual identity. By default every known visual attribute is locked."""
        spec = self.get(character_id)
        names = spec.attributes()
        known = any(k in names for k in (*VISUAL, "archetype"))
        if not known and not is_sentence(self._description(spec)):
            raise ValueError("descreva a aparência ou o arquétipo antes de aprovar")
        chosen = locked if locked is not None else [k for k in VISUAL if k in names]
        missing = [k for k in chosen if k not in names]
        if missing:
            raise ValueError(f"cannot lock attributes without a value: {missing}")
        spec.visual.locked = chosen
        spec.status, spec.approved_at = "locked", now()
        spec.revision += 1
        return self._save(spec)

    def unlock(self, character_id: str) -> CharacterSpec:
        spec = self.get(character_id)
        spec.status, spec.approved_at, spec.visual.locked = "draft", None, []
        spec.revision += 1
        return self._save(spec)

    # --- web --------------------------------------------------------------------------
    def research(self, character_id: str, query: str = "") -> CharacterSpecSupplement:
        spec = self.get(character_id)
        wanted = query.strip() or spec.name
        if not wanted:
            raise ValueError("diga o que pesquisar")
        found = research(spec, wanted, self.provider)
        write_json(self.folder(character_id) / "supplement.json", found.model_dump(mode="json"))
        return found

    def look_up(self, query: str) -> CharacterSpecSupplement:
        """Research on a name that is no character yet. ``adopt`` makes one of what a person chose."""
        wanted = query.strip()
        if not wanted:
            raise ValueError("diga o que pesquisar")
        ident = f"src_{uuid.uuid4().hex[:12]}"
        blank = CharacterSpec(
            stable_id=ident, name=wanted[:120], visual=VisualIdentitySpec(stable_id=f"{ident}:visual"),
            combat=CombatSpec(stable_id=f"{ident}:combat"))
        found = research(blank, wanted, self.provider)
        write_json(self.workspace.root / "research" / f"{ident}.json", found.model_dump(mode="json"))
        return found

    def adopt(self, research_id: str, names: list[str], name: str = "") -> CharacterSpec:
        """A new draft character with the chosen findings and their sources."""
        path = safe_join(self.workspace.root / "research", f"{check_id(research_id)}.json")
        if not path.is_file():
            raise NotFound(f"research {research_id!r} does not exist")
        found = CharacterSpecSupplement.model_validate_json(path.read_text("utf-8"))
        missing = [n for n in names if n not in found.attributes]
        if missing:
            raise ValueError(f"the research has no {missing}")
        spec = self.create(name=name.strip() or found.query[:120])
        kept = found.model_copy(update={"character_id": spec.stable_id,
                                        "stable_id": f"{spec.stable_id}:research"})
        write_json(self.folder(spec.stable_id) / "supplement.json", kept.model_dump(mode="json"))
        return self.accept(spec.stable_id, names)

    def supplement(self, character_id: str) -> CharacterSpecSupplement:
        path = self.folder(character_id) / "supplement.json"
        if not path.is_file():
            raise NotFound("this character has no research yet")
        found = CharacterSpecSupplement.model_validate_json(path.read_text("utf-8"))
        found.conflicts = conflicts(self.get(character_id), found.attributes)
        return found

    def accept(
        self, character_id: str, names: list[str], unlock: bool = False
    ) -> CharacterSpec:
        """Move chosen findings into the character. Everything else stays outside."""
        found = self.supplement(character_id)
        spec = self.get(character_id)
        missing = [n for n in names if n not in found.attributes]
        if missing:
            raise ValueError(f"the research has no {missing}")
        held = [n for n in names if n in spec.visual.locked]
        if held and not unlock:
            raise Locked("atributos aprovados não mudam sem confirmação: " + ", ".join(held))
        for name in names:
            spec.group_of(name).pop(name, None)
        wanted = {found.attributes[n].evidence_id for n in names}
        self._merge(spec, {n: found.attributes[n] for n in names},
                    [e for e in found.evidence if e.id in wanted])
        spec.revision += 1
        return self._save(spec)


def identity_hash(spec: CharacterSpec) -> str:
    """Only what changes the character: revision numbers and dates do not count."""
    return "sha256:" + sha256_json({
        "attributes": {k: v.model_dump(include={"value"}) for k, v in spec.attributes().items()},
        "locked": sorted(spec.visual.locked), "palette": spec.visual.palette})


def card_image(workspace: Workspace, character_id: str) -> Path:
    path = safe_join(workspace.character_dir(character_id), "references", "card.png")
    if not path.is_file():
        raise NotFound("this character has no card picture")
    return path
