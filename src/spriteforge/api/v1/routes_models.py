from __future__ import annotations

from typing import Annotated, Any, get_args

from fastapi import APIRouter, Query, Response
from fastapi.responses import HTMLResponse

from spriteforge import __version__
from spriteforge.animation.poses import BUILTIN, describe
from spriteforge.api.deps import Forge
from spriteforge.api.v1.schemas import Capabilities
from spriteforge.backends.registry import list_backends
from spriteforge.battle import GENRE as TURNS
from spriteforge.battle import plan_battle
from spriteforge.casting import cast
from spriteforge.domain.character_spec import Headgear, OffHand, Style, Weapon
from spriteforge.domain.genres import GENRES, Genre, get_genre
from spriteforge.domain.metadata import Task
from spriteforge.domain.tileset_spec import Material, TileLayout
from spriteforge.domain.view_spec import Direction, ViewKind
from spriteforge.fighter import heads, kit
from spriteforge.fighter.books import PAINTED
from spriteforge.fighter.gear import GEAR
from spriteforge.fighter.physique import PHYSIQUES
from spriteforge.level import LEVELS, catalogue, plan_level
from spriteforge.licenses import load_registry
from spriteforge.overworld import skin
from spriteforge.overworld.cast import FIGURES, HEADS, HEROES, games
from spriteforge.pixel.grid import GRID_SIZES
from spriteforge.storage.artifacts import NotFound
from spriteforge.storage.images import png_bytes
from spriteforge.world import PLANS, World, draw_world, plan_world

router = APIRouter(tags=["models"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@router.get("/capabilities")
def capabilities(forge: Forge) -> Capabilities:
    return Capabilities(
        version=__version__, tasks=list(get_args(Task)), animations=list(BUILTIN),
        animation_info=[describe(n) for n in BUILTIN], genres=[genre_info(g) for g in GENRES.values()],
        directions=[d.value for d in Direction], styles=list(get_args(Style)),
        views=list(get_args(ViewKind)), materials=list(get_args(Material)),
        tile_layouts=list(get_args(TileLayout)), pixel_grids=list(GRID_SIZES),
        equipment={"weapon": list(get_args(Weapon)), "off_hand": list(get_args(OffHand)),
                   "headgear": list(get_args(Headgear))},
        gear=[{"name": g.name, "label": g.label, "kind": "weapon" if g.weapon else g.kind}
              for g in GEAR.values() if g.ready],
        physiques=[{"name": p.name, "label": p.label, "height": p.height,
                    "creature": p.creature, "ready": kit.ready(p.name),
                    "heads": [{"name": s, "label": heads.STYLES[s][0]} for s in heads.styles(p.name)]}
                   for p in PHYSIQUES.values()],
        overworld=overworld_parts(),
        backends=list_backends(forge.settings),
        limits={"max_upload_bytes": forge.settings.max_upload_bytes, "max_size": 1024})


def overworld_parts() -> dict[str, list[dict[str, Any]]]:
    """The painted figures and heads of the games seen from above: ``physique`` and ``head_style``."""
    return {"figures": [{"name": f.name, "label": f.label, "creature": f.creature}
                        for f in (*HEROES, *FIGURES) if skin.ready(f.name)],
            "heads": [{"name": h.name, "label": h.label} for h in HEADS if skin.ready(h.name)]}


def genre_info(game: Genre) -> dict[str, Any]:
    return {
        "name": game.name, "title": game.title, "view": game.view, "size": game.size,
        "directions": [d.value for d in game.directions], "animations": list(game.animations),
        "example": game.example, "extras": len(game.extras), "foes": list(game.foes),
        "boss": game.boss, "painted": game.name in (*PAINTED, *games())}


@router.get("/genres")
def genres() -> list[dict[str, Any]]:
    return [genre_info(g) for g in GENRES.values()]


@router.get("/genres/{name}/requests")
def genre_requests(
    name: str, forge: Forge, character_id: str | None = None, seed: int = 0, backend: str = "auto"
) -> list[dict[str, Any]]:
    """The jobs that complete a genre pack. Send each one to POST /jobs."""
    get_genre(name)
    return [r.model_dump(mode="json", exclude_none=True)
            for r in forge.genre_requests(name, character_id, seed, backend)]


def _plan(name: str, seed: int) -> World:
    get_genre(name)
    plan = plan_world(name, seed)
    if plan is None:
        raise NotFound(f"no map for {name!r}; there are maps for: {', '.join(PLANS)}")
    return plan


@router.get("/genres/{name}/map")
def genre_map(name: str, seed: int = Query(default=1, ge=0)) -> dict[str, Any]:
    """The plan of a map seen from above: ground of each cell, objects, creatures and closed cells."""
    return _plan(name, seed).data()


@router.get("/genres/{name}/map.png", response_class=Response)
def genre_map_picture(name: str, seed: int = Query(default=1, ge=0)) -> Response:
    """The same map as one picture, without the creatures."""
    return Response(png_bytes(draw_world(_plan(name, seed))), media_type="image/png")


@router.get("/genres/{name}/cast")
def genre_cast(
    name: str, size: Annotated[int, Query(ge=1, le=24)] = 6, seed: int = 0, boss: bool = True,
) -> list[dict[str, Any]]:
    """Enemies, a boss and villagers that differ from each other. Send each ``request`` to POST /jobs."""
    return [m.to_json() for m in cast(name, size, seed, boss)]


@router.get("/levels")
def levels() -> dict[str, list[dict[str, Any]]]:
    """The kinds of game that have a level to play, and the places it can be in."""
    return catalogue()


@router.get("/genres/{name}/level")
def genre_level(
    name: str, scene: str = "", seed: int = Query(default=1, ge=0),
    foes: str = Query(default="", max_length=400),
    boss: str = Query(default="", max_length=200), hero: str = Query(default="", max_length=2000),
) -> dict[str, Any]:
    """The plan of a level seen from the side: ground, items, enemies and boss, as rows of signs.

    For ``rpg_turnos`` it is the plan of a battle, with the numbers of everyone; ``hero`` is the party.
    """
    get_genre(name)
    if name == TURNS:
        return plan_battle(hero, scene, seed, foes, boss).data()
    if name not in LEVELS:
        raise NotFound(f"no level for {name!r}; there are levels for: {', '.join((*LEVELS, TURNS))}")
    return plan_level(name, scene, seed, foes, boss).data()


@router.get("/genres/{name}/level.html", response_class=HTMLResponse)
def genre_level_page(
    name: str, forge: Forge, hero: str = Query(default="", max_length=2000), scene: str = "",
    seed: int = Query(default=1, ge=0), foes: str = Query(default="", max_length=400),
    boss: str = Query(default="", max_length=200),
) -> HTMLResponse:
    """The same level, ready to play. ``hero`` describes who plays it."""
    get_genre(name)
    return HTMLResponse(forge.level(name, hero, scene=scene, seed=seed, foes=foes, boss=boss))


@router.get("/genres/{name}/level.zip")
def genre_level_pack(
    name: str, forge: Forge, hero: str = Query(default="", max_length=2000), scene: str = "",
    seed: int = Query(default=1, ge=0), foes: str = Query(default="", max_length=400),
    boss: str = Query(default="", max_length=200),
) -> Response:
    """The same level for a game engine: ``level.json`` and one PNG for each image."""
    get_genre(name)
    data = forge.level_pack(name, hero, scene=scene, seed=seed, foes=foes, boss=boss)
    return Response(data, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="fase-{name}.zip"'})


@router.get("/models")
def models(forge: Forge) -> dict[str, list[dict[str, Any]]]:
    return {"backends": list_backends(forge.settings), "licenses": load_registry()}
