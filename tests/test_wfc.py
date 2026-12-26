"""WFC solver: tile rules, seams, region rules, and both solve paths."""
import random

import numpy as np
import pytest

import wfc.base_wfc as base_wfc
from wfc.hierarchical_wfc import BiomeTileRules, HierarchicalWFC, WaveFunctionCollapse

TILE_SETS = {
    "forest": BiomeTileRules.get_forest_tiles,
    "desert": BiomeTileRules.get_desert_tiles,
    "cyberpunk": BiomeTileRules.get_cyberpunk_tiles,
}


def rule_violations(grid, tiles):
    """Neighbour pairs whose touching edges differ, or that an 'avoid' rule bans"""
    edges = {t.id: t.edges for t in tiles}
    avoid = {t.id: set(t.constraints.get("avoid", [])) for t in tiles}
    h, w = grid.shape
    bad = 0
    for y in range(h):
        for x in range(w):
            a = grid[y, x]
            if x + 1 < w:
                b = grid[y, x + 1]
                bad += edges[a]["E"] != edges[b]["W"] or b in avoid[a]
            if y + 1 < h:
                b = grid[y + 1, x]
                bad += edges[a]["S"] != edges[b]["N"] or b in avoid[a]
    return bad


@pytest.fixture(params=[True, False], ids=["numba", "python"])
def solve_path(request, monkeypatch):
    monkeypatch.setattr(base_wfc.OverlapModel, "use_numba", request.param)
    return request.param


@pytest.mark.parametrize("biome", list(TILE_SETS))
def test_chunks_follow_tile_rules(solve_path, biome):
    tiles = TILE_SETS[biome]()
    for seed in range(5):
        random.seed(seed)
        assert rule_violations(WaveFunctionCollapse(tiles, (32, 32)).collapse(), tiles) == 0


def test_non_square_grid(solve_path):
    tiles = TILE_SETS["forest"]()
    random.seed(1)
    grid = WaveFunctionCollapse(tiles, (48, 20)).collapse()
    assert grid.shape == (20, 48)
    assert rule_violations(grid, tiles) == 0


def test_same_seed_same_grid(solve_path):
    tiles = TILE_SETS["forest"]()
    random.seed(5)
    first = WaveFunctionCollapse(tiles, (32, 32)).collapse()
    random.seed(5)
    assert np.array_equal(first, WaveFunctionCollapse(tiles, (32, 32)).collapse())


def test_world_seams_and_regions():
    hwfc = HierarchicalWFC()
    for seed in range(3):
        random.seed(seed)
        np.random.seed(seed)
        world = hwfc.generate_hierarchical_world((256, 256))
        tile_maps, biome_maps = world["tile_maps"], world["biome_maps"]
        dropped = set(world["dropped_seams"])
        for (x, y), grid in tile_maps.items():
            biome = biome_maps[(x, y)]["dominant_biome"]
            tiles = TILE_SETS[biome]()
            assert rule_violations(grid, tiles) == 0
            for side, pos in (("west", (x - 32, y)), ("north", (x, y - 32))):
                if pos in tile_maps and biome_maps[pos]["dominant_biome"] == biome \
                        and ((x, y), side) not in dropped:
                    pair = (np.stack([tile_maps[pos][:, -1], grid[:, 0]], axis=1) if side == "west"
                            else np.stack([tile_maps[pos][-1, :], grid[0, :]], axis=0))
                    assert rule_violations(pair, tiles) == 0
        region_map = world["region_map"]
        h, w = region_map.shape
        for y in range(h):
            for x in range(w):
                for nx, ny in ((x + 1, y), (x, y + 1)):
                    if nx < w and ny < h:
                        assert region_map[ny, nx] in hwfc.region_rules[region_map[y, x]]
