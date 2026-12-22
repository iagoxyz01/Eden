from __future__ import annotations

from typing import Any, get_args

from fastapi import APIRouter

from spriteforge import __version__
from spriteforge.animation.poses import BUILTIN
from spriteforge.api.deps import Forge
from spriteforge.api.v1.schemas import Capabilities
from spriteforge.backends.registry import list_backends
from spriteforge.domain.character_spec import Headgear, OffHand, Style, Weapon
from spriteforge.domain.metadata import Task
from spriteforge.domain.tileset_spec import Material, TileLayout
from spriteforge.domain.view_spec import Direction, ViewKind
from spriteforge.licenses import load_registry
from spriteforge.pixel.grid import GRID_SIZES

router = APIRouter(tags=["models"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@router.get("/capabilities")
def capabilities(forge: Forge) -> Capabilities:
    return Capabilities(
        version=__version__, tasks=list(get_args(Task)), animations=list(BUILTIN),
        directions=[d.value for d in Direction], styles=list(get_args(Style)),
        views=list(get_args(ViewKind)), materials=list(get_args(Material)),
        tile_layouts=list(get_args(TileLayout)), pixel_grids=list(GRID_SIZES),
        equipment={"weapon": list(get_args(Weapon)), "off_hand": list(get_args(OffHand)),
                   "headgear": list(get_args(Headgear))},
        backends=list_backends(forge.settings),
        limits={"max_upload_bytes": forge.settings.max_upload_bytes, "max_size": 1024})


@router.get("/models")
def models(forge: Forge) -> dict[str, list[dict[str, Any]]]:
    return {"backends": list_backends(forge.settings), "licenses": load_registry()}
