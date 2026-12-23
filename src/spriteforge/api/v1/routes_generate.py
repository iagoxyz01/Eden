"""Characters, assets, validation and selective regeneration."""

from __future__ import annotations

import base64
import binascii
import io
import zipfile
from typing import Any

from fastapi import APIRouter, Response, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse

from spriteforge.api.deps import Forge
from spriteforge.api.v1.schemas import (
    CharacterCreate,
    CharacterCreated,
    EquipmentEdit,
    RegenerateRequest,
    ValidateRequest,
)
from spriteforge.domain.character_spec import CharacterSpec
from spriteforge.domain.metadata import AssetMetadata, GenerationResult, ValidationReport
from spriteforge.storage.artifacts import NotFound
from spriteforge.storage.images import ImageRejected, read_image
from spriteforge.storage.paths import safe_join

router = APIRouter()


@router.post("/characters", status_code=status.HTTP_201_CREATED, tags=["characters"])
def create_character(body: CharacterCreate, forge: Forge) -> CharacterCreated:
    values = body.model_dump()
    ident = values.pop("id")
    spec, warnings = forge.create_character(values.pop("prompt"), character_id=ident, **values)
    return CharacterCreated(character=spec, warnings=warnings)


@router.get("/characters", tags=["characters"])
def list_characters(forge: Forge) -> list[CharacterSpec]:
    return forge.workspace.list_characters()


@router.get("/characters/{character_id}", tags=["characters"])
def read_character(character_id: str, forge: Forge) -> CharacterSpec:
    return forge.workspace.load_character(character_id)


@router.delete("/characters/{character_id}", tags=["characters"])
def delete_character(character_id: str, forge: Forge) -> dict[str, int]:
    """Move a character and all of its assets to the trash."""
    return {"assets": forge.workspace.delete_character(character_id)}


@router.put("/characters/{character_id}/equipment", tags=["characters"])
def edit_equipment(character_id: str, body: EquipmentEdit, forge: Forge) -> CharacterSpec:
    return forge.edit_equipment(character_id, **body.equipment.model_dump())


@router.post("/characters/{character_id}/references", tags=["characters"])
def upload_reference(character_id: str, file: UploadFile, forge: Forge) -> CharacterSpec:
    """Add an approved reference image. It is re-encoded and stored under its hash."""
    limit = forge.settings.max_upload_bytes
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise ImageRejected(f"file is larger than {limit} bytes")
    spec = forge.workspace.load_character(character_id)
    digest = forge.workspace.add_reference(
        spec.id, read_image(data, forge.settings.max_image_pixels))
    if digest not in spec.reference_hashes:
        spec.reference_hashes = [*spec.reference_hashes, digest]
        spec.version += 1
        forge.workspace.save_character(spec)
    return spec


@router.get("/assets", tags=["assets"])
def list_assets(forge: Forge, limit: int = 50) -> list[dict[str, Any]]:
    assets = forge.workspace.list_assets()[: max(1, min(limit, 500))]
    return [forge.summary(a.asset_id) for a in assets]


@router.post("/assets/import", status_code=status.HTTP_201_CREATED, tags=["assets"])
def import_asset(file: UploadFile, forge: Forge) -> dict[str, Any]:
    """Add a package that another SpriteForge made."""
    try:
        return forge.summary(forge.workspace.import_zip(file.file.read()))
    except zipfile.BadZipFile as error:
        raise ValueError("this file is not a .zip package") from error


@router.get("/assets/{asset_id}", tags=["assets"])
def read_asset(asset_id: str, forge: Forge) -> AssetMetadata:
    return forge.workspace.load_metadata(asset_id)


@router.delete("/assets/{asset_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["assets"])
def delete_asset(asset_id: str, forge: Forge) -> None:
    """Move an asset to the trash. ``POST /assets/{asset_id}/restore`` brings it back."""
    forge.workspace.delete_asset(asset_id)


@router.post("/assets/{asset_id}/restore", tags=["assets"])
def restore_asset(asset_id: str, forge: Forge) -> AssetMetadata:
    forge.workspace.restore_asset(asset_id)
    return forge.workspace.load_metadata(asset_id)


@router.delete("/trash", tags=["assets"])
def empty_trash(forge: Forge) -> dict[str, int]:
    """Remove everything in the trash for good."""
    return {"removed": forge.workspace.empty_trash()}


@router.get("/assets/{asset_id}/files/{path:path}", tags=["assets"])
def read_file(asset_id: str, path: str, forge: Forge) -> FileResponse:
    target = safe_join(forge.workspace.asset_dir(asset_id), path)
    if not target.is_file():
        raise NotFound("file does not exist")
    return FileResponse(target, headers={"X-Content-Type-Options": "nosniff"})


@router.get("/assets/{asset_id}/play", tags=["assets"])
def play(asset_id: str, forge: Forge) -> HTMLResponse:
    """The test arena: move the character with the keyboard."""
    return HTMLResponse(forge.playtest([asset_id]))


@router.get("/assets/{asset_id}/zip", tags=["assets"])
def download_zip(asset_id: str, forge: Forge) -> Response:
    meta = forge.workspace.load_metadata(asset_id)
    folder = forge.workspace.asset_dir(asset_id)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, f"{meta.name}/{path.relative_to(folder).as_posix()}")
    return Response(buffer.getvalue(), media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{asset_id}.zip"'})


@router.get("/assets/{asset_id}/adam", tags=["assets"])
def download_adam(asset_id: str, forge: Forge) -> Response:
    """Files for the Adam engine; extract the .zip into the game folder."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, data in forge.adam_files(asset_id).items():
            archive.writestr(path, data)
    return Response(buffer.getvalue(), media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{asset_id}_adam.zip"'})


@router.post("/assets/{asset_id}/approve", tags=["assets"])
def approve(asset_id: str, forge: Forge, relock_palette: bool = False) -> CharacterSpec:
    return forge.approve_references(asset_id, relock_palette)


@router.post("/validate", tags=["validation"])
def validate(body: ValidateRequest, forge: Forge) -> ValidationReport:
    return forge.validate_asset(body.asset_id)


@router.post("/regenerate", tags=["assets"])
def regenerate(body: RegenerateRequest, forge: Forge) -> GenerationResult:
    mask = None
    if body.mask_png_base64:
        if len(body.mask_png_base64) > forge.settings.max_upload_bytes * 4 // 3:
            raise ImageRejected("mask is too large")
        try:
            data = base64.b64decode(body.mask_png_base64, validate=True)
        except binascii.Error as error:
            raise ImageRejected("mask is not valid base64") from error
        image = read_image(data, forge.settings.max_image_pixels)
        mask = (image[..., :3].max(-1) >= 128) & (image[..., 3] >= 128)
    return forge.regenerate(
        body.asset_id, body.frames, region=body.region, bbox=body.bbox, mask=mask,
        layer=body.layer, seed=body.seed, backend=body.backend)
