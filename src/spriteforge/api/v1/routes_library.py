"""The collection: documents to search, pictures to look at and files allowed for training."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response, UploadFile, status
from fastapi.responses import FileResponse

from spriteforge.api.deps import Forge
from spriteforge.datasets import LICENSE_ALLOWLIST
from spriteforge.library import MAX_BYTES, Found, Item, Library, Notes, problems
from spriteforge.licenses import load_registry
from spriteforge.storage.images import ImageRejected

router = APIRouter(prefix="/library", tags=["library"])


def _told(item: Item) -> dict[str, Any]:
    return {**item.model_dump(), "problems": problems(item)}


@router.get("")
def collection(forge: Forge) -> dict[str, Any]:
    """Every item, what keeps each one out of training, and the models in use with their licences."""
    return {"items": [_told(i) for i in Library(forge.workspace).items()],
            "licenses": sorted(LICENSE_ALLOWLIST), "models": load_registry(),
            "trained": []}  # this project has not trained any weights


@router.post("", status_code=status.HTTP_201_CREATED)
def add(file: UploadFile, forge: Forge) -> dict[str, Any]:
    """PDF, image, JSON or text, by content and not by name."""
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ImageRejected(f"file is larger than {MAX_BYTES} bytes")
    return _told(Library(forge.workspace).add(data, file.filename or ""))


@router.get("/search")
def search(q: str, forge: Forge, limit: int = 20) -> list[Found]:
    return Library(forge.workspace).search(q[:300], max(1, min(limit, 100)))


@router.get("/training-set")
def training_set(forge: Forge) -> Response:
    """A zip with the files that may be used for training and their checked manifest."""
    return Response(Library(forge.workspace).export(), media_type="application/zip", headers={
        "Content-Disposition": 'attachment; filename="training_set.zip"'})


@router.put("/{item_id}")
def edit(item_id: str, notes: Notes, forge: Forge) -> dict[str, Any]:
    return _told(Library(forge.workspace).edit(item_id, notes))


@router.delete("/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove(item_id: str, forge: Forge) -> None:
    Library(forge.workspace).remove(item_id)


@router.get("/{item_id}/file")
def file_of(item_id: str, forge: Forge, small: bool = False) -> FileResponse:
    return FileResponse(Library(forge.workspace).path(item_id, small),
                        headers={"X-Content-Type-Options": "nosniff"})
