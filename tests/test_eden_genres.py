"""Smoke every advertised genre, using original procedural assets and no model downloads."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from spriteforge.config import Settings
from spriteforge.domain.genres import GENRES
from spriteforge.engine import SpriteForge


@pytest.mark.parametrize("genre_name", sorted(GENRES))
def test_genre_produces_visible_sprite_files(tmp_path: Path, genre_name: str) -> None:
    game = GENRES[genre_name]
    forge = SpriteForge(Settings(home=tmp_path))
    character_id = None
    if game.has_character:
        spec, _ = forge.create_character(game.example, character_id="sample", genre=genre_name,
                                         width=game.size, height=game.size, view=game.view,
                                         directions=list(game.directions), backend="procedural")
        assert spec.view.kind == game.view
        character_id = spec.id
    requests = forge.genre_requests(genre_name, character_id, 7, "procedural", "pixel_art")
    assert requests
    request = requests[0]
    if game.has_character:
        request = request.model_copy(update={
            "animations": [game.animations[0]], "frames": 2, "directions": [game.directions[0]]})
    result = forge.generate(request)
    meta = result.metadata
    assert meta.backend == "procedural" and meta.frames
    if game.has_character:
        assert meta.character_id == character_id
        assert {frame.direction for frame in meta.frames} == {game.directions[0].value}
    for frame in meta.frames:
        path = Path(result.directory) / "frames" / f"{frame.name}.png"
        with Image.open(path) as image:
            assert image.size == (meta.width, meta.height)
            assert image.convert("RGBA").getchannel("A").getbbox() is not None
