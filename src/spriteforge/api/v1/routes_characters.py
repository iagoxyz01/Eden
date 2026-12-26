"""The public asset API, mounted at /v1: card, review, approval, generation, package, export.

An engine editor, the studio and the command line use these same routes. Slow work answers at
once with a job.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Response, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import Field

from spriteforge import client
from spriteforge.adapters import ADAPTERS
from spriteforge.api.deps import Factory, Forge, Queue
from spriteforge.api.v1.schemas import Strict
from spriteforge.compiler.bundle import Mode
from spriteforge.compiler.gameplay import Tuning
from spriteforge.compiler.graph import GRAPH, changes
from spriteforge.compiler.versions import PackageVersion
from spriteforge.contracts.models import (
    AssetManifest,
    CharacterSpec,
    CharacterSpecSupplement,
    Value,
)
from spriteforge.contracts.schemas import CONTRACTS, json_schema
from spriteforge.domain.base import SAFE_ID, sha256_bytes, sha256_json
from spriteforge.domain.character_spec import Style
from spriteforge.domain.metadata import Definition, Role
from spriteforge.hardware import detect
from spriteforge.intelligence.canon import KNOWN, card_image
from spriteforge.jobs.queue import CharacterTask, Job, JobQueue
from spriteforge.jobs.worker import prepare_render
from spriteforge.observability import METRICS
from spriteforge.storage.artifacts import NotFound
from spriteforge.storage.images import ImageRejected
from spriteforge.storage.paths import safe_join

router = APIRouter()
CREATED = status.HTTP_201_CREATED
ACCEPTED = status.HTTP_202_ACCEPTED


class NewCharacter(Strict):
    name: str = Field(default="", max_length=120)
    text: str = Field(default="", max_length=20_000, description="A description in free text")
    spec: dict[str, Any] | None = Field(default=None, description="A CharacterSpec, or a JSON card")
    id: str | None = Field(default=None, pattern=SAFE_ID)


class Edit(Strict):
    attributes: dict[str, Value | None] = Field(min_length=1)
    unlock: bool = False


class Approval(Strict):
    locked: list[str] | None = Field(default=None, description="Empty: every visual attribute")


class Query(Strict):
    query: str = Field(default="", max_length=200)


class Accept(Strict):
    attributes: list[str] = Field(min_length=1, max_length=40)
    unlock: bool = False


class Adopt(Strict):
    attributes: list[str] = Field(min_length=1, max_length=40)
    name: str = Field(default="", max_length=120, description="Empty: what was searched for")


class JobOptions(Strict):
    priority: int = Field(default=0, ge=-10, le=10)
    timeout_s: float | None = Field(default=None, gt=0, le=24 * 3600)


class Repair(JobOptions):
    animation: str | None = Field(
        default=None, max_length=96, description="Id in the package. Empty: every animation")
    frames: list[int] = Field(default_factory=list, max_length=512, description=(
        "Positions in the frames of animation.json. Empty: those marked by the defect checker"))
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


class History(Strict):
    current: int | None = Field(description="Version in use; empty before the first compile")
    versions: list[PackageVersion]


class ExportedFile(Strict):
    path: str
    sha256: str
    bytes: int


class Delivery(Strict):
    """What an engine has to have on disk, to download only what is different."""

    character_id: str
    adapter: str
    version: int
    delivery_hash: str = Field(description="Changes when any file does")
    files: list[ExportedFile]


class Look(JobOptions):
    genre: str = Field(default="luta", max_length=40)
    style: Style = "pixel_art"
    backend: str = Field(default="auto", max_length=40)
    size: int | None = Field(default=None, ge=32, le=512)
    reuse: bool = Field(
        default=True, description="An equal request answers with the asset that it made before")

    def options(self) -> dict[str, Any]:
        return self.model_dump(include={"genre", "style", "backend", "size"})


class Animate(Look):
    animations: list[str] | None = Field(default=None, max_length=160)
    mode: Mode = "PRODUCTION"
    physique: str | None = Field(default=None, max_length=20, description="Only for CONSISTENT")
    stature: float | None = Field(default=None, ge=0.6, le=1.5, description="1 is standard")
    gear: list[str] | None = Field(default=None, description="none: from the text")
    head_style: str | None = Field(default=None, max_length=20, description="none: from the text")
    definition: Definition = Field(default="normal", description="Only for CONSISTENT")
    role: Role = Field(default="hero", description="Only for CONSISTENT, in games other than the fight")
    pickups: list[str] | None = Field(
        default=None, max_length=4, description="Only for CONSISTENT: weapons taken from the ground")
    parts: dict[Literal["head", "arm_near", "arm_far", "legs"], str] = Field(default_factory=dict)


# --- characters ---------------------------------------------------------------------------
@router.post("/characters", status_code=CREATED, tags=["characters"])
def create(body: NewCharacter, factory: Factory) -> CharacterSpec:
    return factory.canon.create(name=body.name, text=body.text, data=body.spec, character_id=body.id)


@router.get("/characters", tags=["characters"])
def every_character(factory: Factory) -> list[dict[str, Any]]:
    out = []
    for spec in factory.canon.all():
        folder = factory.workspace.character_dir(spec.stable_id)
        out.append({
            "character_id": spec.stable_id, "name": spec.name, "status": spec.status,
            "revision": spec.revision, "updated_at": spec.updated_at,
            "has_card": (folder / "references" / "card.png").is_file(),
            "compiled": (folder / "compiled.json").is_file()})
    known = {c["character_id"] for c in out}
    for made in factory.workspace.list_characters():
        if made.id not in known:
            folder = factory.workspace.character_dir(made.id)
            out.append({
                "character_id": made.id, "name": made.prompt[:60] or made.id, "status": "locked",
                "revision": made.version, "has_card": False,
                "compiled": (folder / "compiled.json").is_file()})
    return out


@router.get("/characters/{character_id}", tags=["characters"])
def read(character_id: str, factory: Factory) -> CharacterSpec:
    return factory.spec(character_id)


@router.get("/characters/{character_id}/level.html", tags=["characters"], response_class=HTMLResponse)
def level(
    character_id: str, factory: Factory, genre: str = "", scene: str = "", seed: int = 1,
    foes: str = "", boss: str = "",
) -> HTMLResponse:
    """A level to play with this character. Without ``genre``, the one of its own kind of game."""
    forge = factory.forge
    if forge.workspace.character_exists(character_id):
        spec = forge.workspace.load_character(character_id)
        return HTMLResponse(forge.level(genre, spec=spec, scene=scene, seed=seed, foes=foes, boss=boss))
    text = factory.spec(character_id).prompt  # not drawn yet
    return HTMLResponse(forge.level(genre, text, scene=scene, seed=seed, foes=foes, boss=boss))


@router.get("/characters/{character_id}/level.zip", tags=["characters"])
def level_for_an_engine(
    character_id: str, factory: Factory, genre: str = "", scene: str = "", seed: int = 1,
    foes: str = "", boss: str = "",
) -> Response:
    """The same level as files: ``level.json`` and one PNG for each image."""
    forge = factory.forge
    made = forge.workspace.character_exists(character_id)
    spec = forge.workspace.load_character(character_id) if made else None
    text = "" if spec else factory.spec(character_id).prompt
    data = forge.level_pack(genre, text, spec, scene, seed, foes, boss)
    return Response(data, media_type="application/zip", headers={
        "Content-Disposition": 'attachment; filename="fase.zip"'})


@router.patch("/characters/{character_id}", tags=["characters"])
def edit(character_id: str, body: Edit, factory: Factory) -> CharacterSpec:
    return factory.canon.edit(character_id, body.attributes, body.unlock)


@router.post("/characters/{character_id}/sources", status_code=CREATED, tags=["characters"])
def add_source(
    character_id: str, file: UploadFile, forge: Forge, factory: Factory
) -> CharacterSpec:
    """A card or reference: PNG, JPG, WEBP, PDF, JSON or text."""
    limit = forge.settings.max_upload_bytes
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise ImageRejected(f"file is larger than {limit} bytes")
    return factory.canon.add_source(character_id, data, file.filename or "")


@router.get("/characters/{character_id}/card", tags=["characters"])
def card(character_id: str, factory: Factory) -> FileResponse:
    return FileResponse(card_image(factory.workspace, character_id))


@router.post("/characters/{character_id}/analyze", status_code=ACCEPTED, tags=["characters"])
def analyze(character_id: str, factory: Factory, queue: Queue) -> Job:
    factory.canon.get(character_id)
    return queue.submit(CharacterTask(kind="analyze", character_id=character_id))


@router.post("/characters/{character_id}/approve-spec", tags=["characters"])
def approve_spec(character_id: str, body: Approval, factory: Factory) -> CharacterSpec:
    return factory.canon.approve(character_id, body.locked)


@router.post("/characters/{character_id}/unlock", tags=["characters"])
def unlock(character_id: str, factory: Factory) -> CharacterSpec:
    return factory.canon.unlock(character_id)


@router.get("/characters/{character_id}/revisions", tags=["characters"])
def revisions(character_id: str, factory: Factory) -> list[int]:
    """Empty for a character that was made straight from a prompt and has no card to review."""
    if not factory.canon.exists(character_id):
        factory.spec(character_id)
        return []
    return factory.canon.revisions(character_id)


@router.get("/characters/{character_id}/diff", tags=["characters"])
def diff(character_id: str, old: int, new: int, factory: Factory) -> dict[str, list[str]]:
    return changes(factory.canon.revision(character_id, old), factory.canon.revision(character_id, new))


@router.post("/characters/{character_id}/undo", tags=["characters"])
def undo(character_id: str, factory: Factory, revision: int | None = None) -> CharacterSpec:
    """Bring back an earlier revision, by default the one before."""
    return factory.canon.undo(character_id, revision)


# --- research -----------------------------------------------------------------------------
@router.post("/research", tags=["research"])
def look_up(body: Query, factory: Factory) -> CharacterSpecSupplement:
    """Search the web for a name before any character exists."""
    return factory.canon.look_up(body.query)


@router.post("/research/{research_id}/character", status_code=CREATED, tags=["research"])
def adopt(research_id: str, body: Adopt, factory: Factory) -> CharacterSpec:
    """Make a draft character of the findings that a person chose."""
    return factory.canon.adopt(research_id, body.attributes, body.name)


@router.post("/characters/{character_id}/research", status_code=ACCEPTED, tags=["research"])
def research(character_id: str, body: Query, factory: Factory, queue: Queue) -> Job:
    """Search the web. The findings stay apart until someone accepts them."""
    factory.canon.get(character_id)
    return queue.submit(CharacterTask(kind="research", character_id=character_id, query=body.query))


@router.get("/characters/{character_id}/research", tags=["research"])
def read_research(character_id: str, factory: Factory) -> CharacterSpecSupplement:
    return factory.canon.supplement(character_id)


@router.post("/characters/{character_id}/research/accept", tags=["research"])
def accept_research(character_id: str, body: Accept, factory: Factory) -> CharacterSpec:
    return factory.canon.accept(character_id, body.attributes, body.unlock)


# --- generation ---------------------------------------------------------------------------
@router.post("/characters/{character_id}/model-sheet", status_code=ACCEPTED, tags=["generation"])
def model_sheet(character_id: str, body: Look, factory: Factory, queue: Queue) -> Job:
    draft, plan = prepare_render(factory, character_id)
    request = draft.model_sheet_request(character_id, **body.options())
    return queue.submit(
        request, priority=body.priority, timeout_s=body.timeout_s, reuse=body.reuse, plan=plan)


@router.post("/characters/{character_id}/animations", status_code=ACCEPTED, tags=["generation"])
def animate(character_id: str, body: Animate, factory: Factory, queue: Queue) -> Job:
    draft, plan = prepare_render(factory, character_id)
    request = draft.animation_request(character_id, body.animations, body.mode, **body.model_dump(
        include={"physique", "stature", "parts", "gear", "head_style", "definition",
                 "role", "pickups"}), **body.options())
    return queue.submit(
        request, priority=body.priority, timeout_s=body.timeout_s, reuse=body.reuse, plan=plan)


@router.post("/characters/{character_id}/animations/{animation_id}/regenerate", tags=["generation"],
             status_code=ACCEPTED)
def regenerate_animation(
    character_id: str, animation_id: str, body: JobOptions, factory: Factory, queue: Queue
) -> Job:
    """Redo one animation from the approved character. The others stay as they are."""
    made = factory.workspace.load_character(character_id)
    if made.backend in ("anime", "kit"):
        raise ValueError("num lutador pintado, troque quadros em .../repair ou crie outro")
    draft, plan = prepare_render(factory, character_id)
    request = draft.animation_request(
        character_id, [animation_id], genre=made.genre or "luta", style=made.style,
        backend=made.backend, size=made.width)
    return queue.submit(
        request, priority=body.priority, timeout_s=body.timeout_s, reuse=False, plan=plan)


@router.post("/characters/{character_id}/repair", status_code=ACCEPTED, tags=["generation"])
def repair(character_id: str, body: Repair, factory: Factory, queue: Queue) -> Job:
    """Redo some drawings and compile the next version of the package. The rest stays."""
    factory.spec(character_id)
    if body.frames and not body.animation:
        raise ValueError("say which animation the frames belong to")
    return queue.submit(
        CharacterTask(kind="repair", character_id=character_id, animation=body.animation,
                      frames=body.frames, seed=body.seed),
        priority=body.priority, timeout_s=body.timeout_s)


@router.get("/characters/{character_id}/assets", tags=["generation"])
def assets(character_id: str, forge: Forge) -> list[dict[str, Any]]:
    return [forge.summary(a.asset_id, metadata=a) for a in forge.workspace.iter_assets()
            if a.character_id == character_id]


# --- combat data --------------------------------------------------------------------------
@router.get("/characters/{character_id}/combat", tags=["combat"])
def combat(character_id: str, factory: Factory) -> dict[str, Tuning]:
    return factory.tunings(character_id)


@router.put("/characters/{character_id}/combat/{animation}", tags=["combat"])
def tune(character_id: str, animation: str, body: Tuning, factory: Factory) -> dict[str, Tuning]:
    return factory.tune(character_id, animation, body)


@router.delete("/characters/{character_id}/combat/{animation}", tags=["combat"])
def reset(character_id: str, animation: str, factory: Factory) -> dict[str, Tuning]:
    return factory.tune(character_id, animation, None)


# --- package ------------------------------------------------------------------------------
@router.post("/characters/{character_id}/compile", status_code=ACCEPTED, tags=["package"])
def compile_character(character_id: str, factory: Factory, queue: Queue) -> Job:
    factory.spec(character_id)
    return queue.submit(CharacterTask(kind="compile", character_id=character_id))


@router.post("/assets/{asset_id}/compile", status_code=ACCEPTED, tags=["package"])
def compile_asset(asset_id: str, forge: Forge, queue: Queue) -> Job:
    """Compile the package of the character that this asset belongs to."""
    owner = forge.workspace.load_metadata(asset_id).character_id
    if not owner:
        raise ValueError("this asset does not belong to a character")
    return queue.submit(CharacterTask(kind="compile", character_id=owner))


@router.get("/characters/{character_id}/manifest", tags=["package"])
def manifest(character_id: str, factory: Factory) -> AssetManifest:
    return factory.bundle(character_id).manifest


@router.get("/assets/{asset_id}/manifest", tags=["package"])
def asset_manifest(asset_id: str, forge: Forge, factory: Factory) -> AssetManifest:
    owner = forge.workspace.load_metadata(asset_id).character_id
    if not owner:
        raise ValueError("this asset does not belong to a character")
    return factory.bundle(owner).manifest


@router.get("/characters/{character_id}/bundle/{path:path}", tags=["package"])
def bundle_file(character_id: str, path: str, factory: Factory) -> FileResponse:
    factory.bundle(character_id)
    target = safe_join(factory.workspace.root / "bundles" / character_id, path)
    if not target.is_file():
        raise NotFound("file does not exist")
    return FileResponse(target, headers={"X-Content-Type-Options": "nosniff"})


@router.get("/characters/{character_id}/validate", tags=["package"])
def validate(character_id: str, factory: Factory) -> dict[str, Any]:
    found = factory.validate(character_id)
    return {"passed": not found, "problems": found}


@router.get("/characters/{character_id}/pending", tags=["package"])
def pending(character_id: str, factory: Factory) -> dict[str, Any]:
    """What changed after the last package and which parts it invalidates."""
    return factory.pending(character_id)


@router.get("/characters/{character_id}/export/{adapter}", tags=["package"])
def export(
    character_id: str, adapter: str, factory: Factory, version: int | None = None
) -> Response:
    data = factory.export(character_id, adapter, version).zip()
    return Response(data, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{character_id}_{adapter}.zip"'})


@router.get("/characters/{character_id}/export/{adapter}/files", tags=["package"])
def exported_files(
    character_id: str, adapter: str, factory: Factory, version: int | None = None
) -> Delivery:
    """The list of exported files with their hashes, by default of the version in use."""
    manifest, made = factory.delivery(character_id, adapter, version)
    files = [ExportedFile(path=p, sha256=sha256_bytes(d), bytes=len(d))
             for p, d in sorted(made.files.items())]
    return Delivery(
        character_id=character_id, adapter=adapter, version=manifest.bundle_version, files=files,
        delivery_hash="sha256:" + sha256_json([[f.path, f.sha256] for f in files]))


@router.get("/characters/{character_id}/export/{adapter}/files/{path:path}", tags=["package"])
def exported_file(
    character_id: str, adapter: str, path: str, factory: Factory, version: int | None = None
) -> Response:
    files = factory.export(character_id, adapter, version).files
    if path not in files:
        raise NotFound("file does not exist")
    return Response(files[path], media_type="application/octet-stream",
                    headers={"X-Content-Type-Options": "nosniff"})


@router.get("/characters/{character_id}/versions", tags=["package"])
def versions(character_id: str, factory: Factory) -> History:
    current, known = factory.versions(character_id)
    return History(current=current, versions=known)


@router.post("/characters/{character_id}/versions/{version}/use", tags=["package"])
def use_version(character_id: str, version: int, factory: Factory) -> PackageVersion:
    """Put an earlier package back in use, for example after a change that went wrong."""
    return factory.use_version(character_id, version)


# --- jobs, contracts and health -----------------------------------------------------------
@router.delete("/jobs/{job_id}", tags=["jobs"])
def cancel(job_id: str, queue: Queue) -> Job:
    return queue.cancel(job_id)


@router.get("/events", tags=["jobs"], response_class=StreamingResponse)
def events(queue: Queue, job_id: str | None = None) -> StreamingResponse:
    """Server-sent events with CloudEvents inside, for one job or for all of them."""
    if job_id:
        queue.get(job_id)
    return StreamingResponse(_stream(queue, job_id), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


def _stream(queue: JobQueue, job_id: str | None) -> Iterator[str]:
    yield ": connected\n\n"
    for event in queue.events(job_id):
        if event is None:
            yield ": waiting\n\n"
        else:
            yield f"id: {event['id']}\nevent: job\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.get("/contracts", tags=["contracts"])
def contracts() -> dict[str, Any]:
    return {"contracts": list(CONTRACTS), "attributes": list(KNOWN),
            "dependencies": {k: list(v) for k, v in GRAPH.items()},
            "adapters": [{"name": a.name, "title": a.title, "verified": a.verified}
                         for a in ADAPTERS.values()]}


@router.get("/contracts/{name}", tags=["contracts"])
def contract(name: str) -> dict[str, Any]:
    return json_schema(name)


@router.get("/sdk/python", tags=["contracts"])
def sdk() -> FileResponse:
    """The Python SDK as one file without dependencies, to copy into another project."""
    return FileResponse(client.__file__, media_type="text/x-python", filename="spriteforge_client.py")


@router.get("/sdk/cpp", tags=["contracts"])
def sdk_cpp() -> FileResponse:
    """The C++17 SDK as one header without dependencies."""
    return FileResponse(Path(client.__file__).parent / "sdk" / "spriteforge.hpp",
                        media_type="text/plain; charset=utf-8", filename="spriteforge.hpp")


@router.get("/system", tags=["health"])
def system(forge: Forge) -> dict[str, Any]:
    """Processor, memory, video card and the profile that suits them."""
    return detect(forge.settings.home)


@router.get("/metrics", tags=["health"], response_class=PlainTextResponse)
def metrics() -> str:
    return METRICS.text()

