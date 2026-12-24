"""The documents that cross a boundary: what goes into a bundle and what the API shows.

Every one has ``schema_version``, ``stable_id``, ``created_at`` and ``updated_at``. A new
optional field raises the minor version; anything that breaks a reader raises the major one.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from spriteforge.domain.base import SpecModel

VERSION = "1.0.0"
FPS = 60
Source = Literal["card", "text", "web", "user", "inferred"]
Value = str | float | bool | list[str]
# What the pictures depend on. Everything else about a character can change without a redraw.
VISUAL = (
    "species", "hair", "face", "skin", "eyes", "outfit", "headgear", "accessories", "weapon", "off_hand",
    "body_type", "height_heads", "palette", "gender_presentation", "age_range",
)
PERSONAL = ("name", "personality", "origin", "archetype", "combat_style", "abilities", "powers", "moves")


def now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


class Contract(SpecModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    stable_id: str = Field(min_length=1, max_length=120)
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


# --- the character ------------------------------------------------------------------------
class Evidence(SpecModel):
    """Where a fact was read: a line of the card or a passage of a page."""

    id: str
    source: Source
    text: str = Field(max_length=1000)
    url: str | None = None
    title: str | None = None
    retrieved_at: datetime | None = None


class Attribute(SpecModel):
    value: Value
    confidence: float = Field(ge=0, le=1)
    source: Source
    evidence_id: str | None = None


class SourceFile(SpecModel):
    kind: Literal["character_card", "image", "text", "json"]
    name: str = ""
    content_hash: str
    pages: int = 1


class VisualIdentitySpec(Contract):
    attributes: dict[str, Attribute] = Field(default_factory=dict)
    palette: list[str] = Field(default_factory=list, description="Main colours, most used first")
    locked: list[str] = Field(
        default_factory=list, description="Attributes that no generation may change")


class CombatSpec(Contract):
    attributes: dict[str, Attribute] = Field(default_factory=dict)
    animations: list[str] = Field(default_factory=list, description="Ids of the AnimationSpecs")


class CharacterSpec(Contract):
    """Who the character is. Drafts change freely; a locked one only changes when unlocked."""

    status: Literal["draft", "locked"] = "draft"
    revision: int = Field(default=1, ge=1)
    name: str = Field(default="", max_length=120)
    identity: dict[str, Attribute] = Field(default_factory=dict)
    visual: VisualIdentitySpec
    combat: CombatSpec
    sources: list[SourceFile] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    prompt: str = Field(default="", max_length=2000, description="What the generator is told")
    approved_at: datetime | None = None

    @model_validator(mode="after")
    def _evidence_exists(self) -> CharacterSpec:
        known = {e.id for e in self.evidence}
        for name, item in self.attributes().items():
            if item.evidence_id and item.evidence_id not in known:
                raise ValueError(f"{name} points to missing evidence {item.evidence_id}")
        return self

    def attributes(self) -> dict[str, Attribute]:
        return {**self.identity, **self.visual.attributes, **self.combat.attributes}

    def group_of(self, name: str) -> dict[str, Attribute]:
        if name in VISUAL:
            return self.visual.attributes
        if name in ("archetype", "combat_style", "abilities", "powers", "moves"):
            return self.combat.attributes
        return self.identity


class Conflict(SpecModel):
    attribute: str
    current: Attribute
    proposed: Attribute
    locked: bool


class CharacterSpecSupplement(Contract):
    """What a web search found. It changes nothing until someone accepts each attribute."""

    character_id: str
    query: str
    attributes: dict[str, Attribute] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# --- animations ---------------------------------------------------------------------------
Rect = tuple[int, int, int, int]  # x, y, w, h in pixels of the frame


class AnimationFrame(SpecModel):
    frame: int = Field(ge=0, description="First tick, at the fps of the animation")
    duration: int = Field(ge=1, description="Ticks for which the drawing is held")
    region: Rect
    pivot: tuple[float, float]
    root_offset: tuple[float, float] = (0, 0)
    duration_ms: int | None = Field(default=None, ge=1, description="Before rounding to ticks")
    phase: Literal["startup", "active", "recovery"] | None = None
    anchors: dict[str, tuple[float, float]] = Field(
        default_factory=dict, description="Named points such as hand_r, pixels of the frame")


class Event(SpecModel):
    frame: int = Field(ge=0)
    type: Literal["hitbox_enable", "hitbox_disable", "spawn_vfx", "sound", "cancel_open",
                  "cancel_close", "projectile"]
    target: str = ""
    position: tuple[float, float] | None = Field(
        default=None, description="Pixels from the pivot, y down")


class BoxTrack(SpecModel):
    """A box during a stretch of ticks. Pixels from the pivot, x forward, y down."""

    id: str
    start: int = Field(ge=0)
    end: int = Field(description="First tick without the box")
    group: int = Field(default=1, ge=1, description="A strike hits once per group")
    x: float
    y: float
    w: float = Field(gt=0)
    h: float = Field(gt=0)


class Window(SpecModel):
    start: int = Field(ge=0)
    end: int
    into: list[str] = Field(default_factory=list)


class Gameplay(SpecModel):
    startup_frames: int = Field(ge=0)
    active_frames: int = Field(ge=1)
    recovery_frames: int = Field(ge=0)
    hitstop_frames: int = Field(default=0, ge=0)
    damage: float = Field(default=0, ge=0)
    cancel_windows: list[Window] = Field(default_factory=list)


class Feel(SpecModel):
    """How a move should read, 0 to 1. A guide for people and for quality checks."""

    impact: float = Field(ge=0, le=1)
    weight: float = Field(ge=0, le=1)
    speed: float = Field(ge=0, le=1)
    exaggeration: float = Field(ge=0, le=1)
    readability: float = Field(ge=0, le=1)


class Transition(SpecModel):
    to: str
    condition: str


class AtlasRef(SpecModel):
    asset_id: str
    image: str


class AnimationSpec(Contract):
    animation_id: str
    role: str = Field(default="", description="Standard name, such as walk_forward or special_01")
    direction: str = "E"
    fps: int = Field(default=FPS, ge=1)
    duration_frames: int = Field(ge=1)
    loop: bool = False
    atlas: AtlasRef
    frames: list[AnimationFrame] = Field(min_length=1)
    root_motion: list[tuple[int, float, float]] = Field(
        default_factory=list, description="tick, x, y in pixels since the start")
    gameplay: Gameplay | None = None
    feel: Feel | None = None
    events: list[Event] = Field(default_factory=list)
    transitions: list[Transition] = Field(default_factory=list)

    @model_validator(mode="after")
    def _timing(self) -> AnimationSpec:
        tick = 0
        for f in self.frames:
            if f.frame != tick:
                raise ValueError("frames must follow each other without gaps")
            tick += f.duration
        if tick != self.duration_frames:
            raise ValueError("duration_frames must be the sum of the frames")
        if self.gameplay:
            g = self.gameplay
            if g.startup_frames + g.active_frames + g.recovery_frames != tick:
                raise ValueError("startup, active and recovery must add up to the duration")
        if any(e.frame > tick for e in self.events):
            raise ValueError("an event is after the end of the animation")
        return self


class VFXSpec(Contract):
    vfx_id: str
    fps: int = Field(default=FPS, ge=1)
    duration_frames: int = Field(ge=1)
    loop: bool = False
    behind: bool = False
    atlas: AtlasRef
    frames: list[AnimationFrame] = Field(min_length=1)


# --- packages -----------------------------------------------------------------------------
class AtlasManifest(Contract):
    image: str
    width: int
    height: int
    format: Literal["RGBA8"] = "RGBA8"
    pixel_art: bool = False
    premultiplied: Literal[False] = False
    content_hash: str
    regions: dict[str, Rect]


class LicenseEntry(SpecModel):
    subject: Literal["source_code", "model_code", "model_weights", "dataset", "generated_asset"]
    name: str
    license: str
    url: str | None = None
    note: str = ""


class LicenseManifest(Contract):
    entries: list[LicenseEntry]


class Recipe(SpecModel):
    """What is needed to repeat, audit or compare a generation."""

    pipeline_version: str
    mode: Literal["FAST", "CONSISTENT", "PRODUCTION"]
    model: str
    model_revision: str | None = None
    model_hash: str
    adapters: dict[str, str] = Field(default_factory=dict)
    workflow_hash: str
    seed: int
    sampler: str | None = None
    scheduler: str | None = None
    steps: int | None = None
    width: int
    height: int
    software: dict[str, Any] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)


class FileEntry(SpecModel):
    path: str
    sha256: str
    bytes: int
    depends_on: list[str] = Field(default_factory=list, description="Parts of the character")


class AssetManifest(Contract):
    """The contents list of a character bundle."""

    bundle_version: int = Field(
        default=1, ge=1, description="Number of this package among those of the character")
    character_id: str
    content_hash: str
    character_spec_hash: str
    generation_hash: str
    dependency_hashes: dict[str, str]
    recipe: Recipe
    files: list[FileEntry]
    animations: list[str]
    vfx: list[str] = Field(default_factory=list)
    source_assets: list[str] = Field(default_factory=list)


class State(SpecModel):
    animation: str
    transitions: list[Transition] = Field(default_factory=list)


class StateMachine(Contract):
    initial: str
    states: dict[str, State]

    @model_validator(mode="after")
    def _resolvable(self) -> StateMachine:
        if self.initial not in self.states:
            raise ValueError("the initial state does not exist")
        for name, state in self.states.items():
            for t in state.transitions:
                if t.to not in self.states:
                    raise ValueError(f"{name} leads to missing state {t.to}")
        return self


class BoxSheet(Contract):
    """hitboxes.json and hurtboxes.json: tracks by animation."""

    kind: Literal["hitbox", "hurtbox"]
    animations: dict[str, list[BoxTrack]]
