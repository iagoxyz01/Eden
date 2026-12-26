"""Control the optional local classifier without exposing its weights or examples."""

from __future__ import annotations

from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, Request, UploadFile
from pydantic import Field

from spriteforge.api.deps import Forge
from spriteforge.domain.base import SpecModel
from spriteforge.learning.lab import LearningLab
from spriteforge.learning.vision import OTHER, SIDE, WORDS, silhouette
from spriteforge.storage.images import read_image

router = APIRouter(prefix="/learning", tags=["learning"])


def _lab(request: Request) -> LearningLab:
    return cast(LearningLab, request.app.state.learning)


Lab = Annotated[LearningLab, Depends(_lab)]


class Train(SpecModel):
    rounds: int = Field(default=3, ge=1, le=5, strict=True)


class Options(SpecModel):
    enabled: bool = Field(strict=True)
    automatic: bool = Field(strict=True)


@router.get("")
def status(lab: Lab) -> dict[str, Any]:
    return lab.status()


@router.post("/train", status_code=202)
def train(lab: Lab, body: Train) -> dict[str, Any]:
    lab.start(body.rounds)
    return lab.status()


@router.post("/cancel")
def cancel(lab: Lab) -> dict[str, Any]:
    lab.cancel()
    return lab.status()


@router.post("/options")
def configure(lab: Lab, body: Options) -> dict[str, Any]:
    lab.configure(body.enabled, body.automatic)
    return lab.status()


@router.post("/rollback")
def rollback(lab: Lab) -> dict[str, Any]:
    lab.rollback()
    return lab.status()


@router.post("/inspect")
def inspect(lab: Lab, forge: Forge, file: UploadFile) -> dict[str, Any]:
    """Test one image in memory. It is never added to the training set or the gallery."""
    limit = forge.settings.max_upload_bytes
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise ValueError("imagem acima do limite de envio")
    vector = silhouette(read_image(data, forge.settings.max_image_pixels))
    model = lab.state.active
    result: str | None = None
    if model and vector:
        answer = model.predict([vector])[0]
        if answer.label != OTHER:
            result = WORDS[answer.label]
    return {"body": result, "pixels": list(vector) if vector else [], "side": SIDE,
            "version": model.version if model else None}
