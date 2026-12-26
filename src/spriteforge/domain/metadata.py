"""Requests, results and manifests shared by the CLI, the API and the exporters."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from spriteforge.domain.animation_spec import AnimationSpec, Phase
from spriteforge.domain.base import SAFE_ID, SpecModel
from spriteforge.domain.character_spec import Anchor, Style
from spriteforge.domain.tileset_spec import TilesetSpec
from spriteforge.domain.view_spec import Direction, ViewKind

Task = Literal[
    "model_sheet", "character_sprite", "character_animation", "fighter", "object", "vfx", "ui",
    "tileset", "background",
]
Box = tuple[int, int, int, int]
Profile = Literal["fast", "balanced", "deterministic"]
Definition = Literal["normal", "hd"]
Role = Literal["hero", "enemy", "boss"]


class OutputOptions(SpecModel):
    spritesheet: bool = True
    atlas_json: bool = True
    individual_frames: bool = True
    gif_preview: bool = True
    godot: bool = True
    unity: bool = True


class GenerationRequest(SpecModel):
    task: Task
    character_id: str | None = Field(default=None, pattern=SAFE_ID)
    prompt: str = Field(default="", max_length=2000)
    animations: list[str] = Field(default_factory=lambda: ["idle"], min_length=1, max_length=160)
    custom_animation: AnimationSpec | None = None
    directions: list[Direction] | None = None
    frames: int | None = Field(default=None, ge=1, le=64)
    fluid: bool = Field(default=False, description="More drawings in the slow steps of each clip")
    width: int = Field(default=64, ge=8, le=1024)
    height: int = Field(default=64, ge=8, le=1024)
    style: Style = "pixel_art"
    view: ViewKind = "topdown"
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    backend: str = Field(default="auto", max_length=40)
    profile: Profile = "balanced"
    consistency_profile: Literal["strict", "relaxed"] = "strict"
    refine_strength: float = Field(default=0.55, ge=0.05, le=1.0)
    steps: int | None = Field(default=None, ge=1, le=150)
    colour: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$", description="Effects")
    physique: str | None = Field(
        default=None, max_length=20, description="Body of a painted fighter. Empty: from the text")
    parts: dict[Literal["head", "arm_near", "arm_far", "legs"], str] = Field(
        default_factory=dict, description="Parts taken from other painted fighters, by body name")
    head_style: str | None = Field(
        default=None, max_length=20,
        description="Haircut, mask or hat of a painted fighter; own: the one of the body")
    gear: list[str] | None = Field(
        default=None, description="Weapon, wings and tail of a painted fighter; none: from the text")
    stature: float | None = Field(
        default=None, ge=0.6, le=1.5, description="Height of a painted fighter, 1 is standard")
    definition: Definition = Field(
        default="normal", description="hd draws a painted fighter half as large again, with more detail")
    talents: str = Field(
        default="", max_length=4000,
        description="Powers, abilities, moves and fighting style of a painted fighter, as text")
    genre: str = Field(default="luta", max_length=40, description=(
        "Kind of game of a painted fighter, which decides its moves: luta, briga_de_rua, rpg_turnos"))
    role: Role = Field(
        default="hero", description="An enemy has fewer moves than a hero, so it is made sooner")
    pickups: list[str] | None = Field(default=None, max_length=4, description=(
        "Weapons that the fighter can take from the floor; none: those that the game usually has"))
    tileset: TilesetSpec | None = None
    output: OutputOptions = Field(default_factory=OutputOptions)

    @model_validator(mode="after")
    def _needs(self) -> GenerationRequest:
        if self.task in ("model_sheet", "character_sprite", "character_animation"):
            if not self.character_id:
                raise ValueError(f"task {self.task} requires character_id")
        elif self.task != "tileset" and not self.prompt.strip():
            raise ValueError(f"task {self.task} requires a prompt")
        return self


class MetricResult(SpecModel):
    name: str
    value: float
    threshold: float | None = None
    passed: bool | None = Field(default=None, description="null when no threshold is calibrated")
    detail: str = ""


class ValidationReport(SpecModel):
    schema_version: Literal["spriteforge.validation.v1"] = "spriteforge.validation.v1"
    passed: bool
    metrics: list[MetricResult] = Field(default_factory=list)
    failed_frames: list[str] = Field(default_factory=list)

    def value(self, name: str) -> float:
        return next(m.value for m in self.metrics if m.name == name)


class EffectCue(SpecModel):
    """An effect drawn over or under a frame. It is never part of the body's own pixels."""

    kind: str
    image: str = Field(description="File inside the asset")
    x: int
    y: int
    w: int
    h: int
    behind: bool = False


class FrameMetadata(SpecModel):
    name: str
    index: int = 0
    animation: str = "static"
    direction: str | None = None
    x: int = 0
    y: int = 0
    w: int
    h: int
    cut: Box | None = Field(default=None, description=(
        "The part of the frame that lies at x, y on a sheet too large for empty margins"))
    duration_ms: int = 100
    loop: bool = True
    pivot: tuple[float, float]
    bbox: tuple[int, int, int, int] | None = Field(description="x0, y0, x1, y1 (exclusive)")
    anchors: dict[str, Anchor] = Field(default_factory=dict)
    phase: Phase | None = Field(default=None, description="Stage of a strike")
    hurtbox: Box | None = Field(default=None, description="Body without held items, frame pixels")
    hitbox: Box | None = Field(default=None, description="What hits, only in active frames")
    effects: list[EffectCue] = Field(default_factory=list)
    seed: int = 0
    mirrored_from: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)


class AssetMetadata(SpecModel):
    schema_version: Literal["spriteforge.asset.v1"] = "spriteforge.asset.v1"
    asset_id: str
    content_sha256: str = ""
    parent_asset: str | None = Field(default=None, description="Asset this one was derived from")
    name: str
    task: Task
    character_id: str | None = None
    character_hash: str | None = None
    backend: str
    model: str
    model_revision: str | None = None
    model_license: str
    scheduler: str | None = None
    seed: int
    prompt: str = ""
    prompt_hash: str
    reference_hashes: list[str] = Field(default_factory=list)
    style: Style = "pixel_art"
    width: int
    height: int
    palette: list[str] = Field(default_factory=list)
    palette_locked: bool = False
    alpha_policy: Literal["binary", "continuous"] = "binary"
    experimental: bool = False
    frames: list[FrameMetadata] = Field(default_factory=list)
    tileset: dict[str, Any] | None = None
    scene: dict[str, Any] | None = Field(
        default=None, description="Painted scenery: hour, floor and how each layer moves")
    validation: ValidationReport | None = None
    environment: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    request: dict[str, Any] = Field(default_factory=dict)
    created_by: str = "spriteforge-ai"


class GenerationResult(SpecModel):
    asset_id: str
    directory: str
    files: list[str]
    metadata: AssetMetadata
