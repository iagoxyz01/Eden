from __future__ import annotations

from typing import get_args

import numpy as np
import pytest

from spriteforge.domain.tileset_spec import Material, TilesetSpec
from spriteforge.standalone import tileset_from_prompt
from spriteforge.tiles.autotile import BITS, BLOB_MASKS, MASK_TO_TILE, neighbour_mask, reduce_mask
from spriteforge.tiles.builder import build_tileset
from spriteforge.tiles.ground import ground
from spriteforge.tiles.seamless import corner_error, make_seamless, material_texture, seam_error
from spriteforge.tiles.wang import wang_mask, wang_neighbours_match


@pytest.mark.parametrize("material", get_args(Material))
@pytest.mark.parametrize("size", [16, 32, 50])
def test_materials_wrap(material: str, size: int) -> None:
    tile = material_texture(material, size, 3)
    assert seam_error(tile, 0) < 0.05
    assert seam_error(tile, 1) < 0.05


def test_validator_catches_a_visible_seam() -> None:
    gradient = np.tile(np.linspace(0, 255, 32).astype(np.uint8)[None, :, None], (32, 1, 3))
    assert seam_error(gradient, 1) > 0.5
    assert seam_error(gradient, 0) == 0
    assert corner_error(gradient) > 0.5
    fixed = make_seamless(gradient)
    assert seam_error(fixed, 1) < 0.05


def test_blob_has_47_tiles_and_a_full_lookup() -> None:
    assert len(BLOB_MASKS) == 47
    assert len(MASK_TO_TILE) == 256
    assert reduce_mask(BITS["NE"]) == 0
    assert BLOB_MASKS[MASK_TO_TILE[255]] == 255


def test_neighbour_mask() -> None:
    cells = np.array([[1, 1], [0, 1]], bool)
    assert neighbour_mask(cells, 0, 0) == BITS["E"] | BITS["SE"]


def _map_image(cells: np.ndarray, tiles: list, size: int) -> np.ndarray:
    h, w = cells.shape
    out = np.zeros((h * size, w * size), bool)
    for y in range(h):
        for x in range(w):
            if cells[y, x]:
                tile = tiles[MASK_TO_TILE[neighbour_mask(cells, y, x)]][1]
                out[y * size: (y + 1) * size, x * size: (x + 1) * size] = tile[..., 3] > 0
    return out


def test_blob_tiles_connect_on_a_random_map() -> None:
    size = 16
    tiles, _ = build_tileset(TilesetSpec(tile_size=size, base=None, seed=2))
    cells = np.zeros((14, 14), bool)
    cells[1:-1, 1:-1] = np.random.default_rng(3).random((12, 12)) > 0.4
    solid = _map_image(cells, tiles, size)
    for x in range(size, solid.shape[1], size):
        assert (solid[:, x - 1] ^ solid[:, x]).sum() <= 14 * 2
    inner = cells[:, :-1] & cells[:, 1:]
    for y, x in zip(*np.nonzero(inner), strict=True):
        a = solid[y * size: (y + 1) * size, (x + 1) * size - 1]
        b = solid[y * size: (y + 1) * size, (x + 1) * size]
        assert (a ^ b).sum() <= 2, "edges of joined tiles must line up"


def test_wang_edges_depend_only_on_shared_corners() -> None:
    size = 24
    wobble = np.full((size, size), 0.5)
    masks = [wang_mask(i, size, wobble) for i in range(16)]
    for left in range(16):
        for right in range(16):
            if wang_neighbours_match(left, right):
                assert (masks[left][:, -1] ^ masks[right][:, 0]).sum() <= 2


@pytest.mark.parametrize(("layout", "count"), [("seamless", 2), ("wang16", 16), ("blob47", 47)])
def test_tileset_metadata(layout: str, count: int) -> None:
    tiles, meta = build_tileset(TilesetSpec(layout=layout, tile_size=16))  # type: ignore[arg-type]
    assert len(tiles) == len(meta["tiles"]) == count


def test_variants_are_loose_tiles_of_the_same_ground() -> None:
    tiles, meta = build_tileset(TilesetSpec(material="grass", base="dirt", tile_size=32, variants=True))
    assert len(tiles) == len(meta["tiles"]) == 47 + sum(map(len, meta["variants"].values()))
    assert set(meta["variants"]) == {"grass", "dirt"}
    plain = tiles[MASK_TO_TILE[255]][1]
    for index in meta["variants"]["grass"]:
        extra = tiles[index][1]
        assert not np.array_equal(extra, plain)
        assert np.array_equal(extra[0], plain[0]) and np.array_equal(extra[:, 0], plain[:, 0])


@pytest.mark.parametrize("liquid", ["water", "swamp"])
def test_liquids_move_and_come_back(liquid: str) -> None:
    a, b, c = (ground(liquid, 32, 1, phase) for phase in (0.0, 0.4, 1.0))
    assert not np.array_equal(a, b)
    assert np.array_equal(a, c)


@pytest.mark.parametrize(("prompt", "top", "base"), [
    ("terra arada sobre grama", "soil", "grass"),
    ("estrada de asfalto sobre gramado", "asphalt", "lawn"),
    ("grama sobre terra", "grass", "dirt"), ("caminho sobre grama", "path", "grass"),
    ("piso de masmorra", "floor", "dirt"), ("gelo sobre neve", "ice", "snow"),
    ("piso de mármore", "marble", "dirt"), ("pedra com musgo sobre lama", "moss", "mud"),
    ("grama roxa sobre pântano", "gloom", "swamp"), ("piso de madeira", "wood", "dirt"),
    ("terra rachada sobre areia", "cracked", "sand"), ("grama florida", "flowers", "dirt"),
    ("piso de cristal", "crystal", "dirt"), ("lago de sangue", "blood", "dirt"),
    ("chapa de metal", "metal", "dirt"), ("água suja sobre terra", "swamp", "dirt")])
def test_ground_words(prompt: str, top: str, base: str) -> None:
    spec = tileset_from_prompt(prompt, 0, 32)
    assert (spec.material, spec.base) == (top, base)
