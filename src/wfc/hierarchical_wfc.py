"""
Hierarchical Wave Function Collapse Implementation
Day 6: Complete hierarchical generation with constraint propagation
"""

import numpy as np
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from collections import defaultdict
import logging

from wfc.base_wfc import OverlapModel

logger = logging.getLogger(__name__)


@dataclass
class Tile:
    """Represents a tile in the WFC system"""
    id: int
    name: str
    biome: str
    rotation: int = 0
    weight: float = 1.0
    edges: Dict[str, str] = field(default_factory=lambda: {
        'N': 'default', 'E': 'default', 'S': 'default', 'W': 'default'
    })
    constraints: Dict[str, Any] = field(default_factory=dict)


class BiomeTileRules:
    """Enhanced tile rules with hierarchical constraints"""
    
    @staticmethod
    def get_forest_tiles() -> List[Tile]:
        # Two outer corners side by side close a lake with no open water (a 2x2 pond).
        # Banning that makes the smallest lake 3x3, with water in the centre.
        OUTER_CORNER_RULE = {'avoid': [34, 35, 36, 37]}
        return [
            Tile(0, "grass", "forest", weight=3.0, 
                 edges={'N': 'grass', 'E': 'grass', 'S': 'grass', 'W': 'grass'}),
            Tile(1, "tree", "forest", weight=1.0,
                 edges={'N': 'grass', 'E': 'grass', 'S': 'grass', 'W': 'grass'}),
            Tile(2, "path", "forest", weight=0.5,
                 edges={'N': 'path', 'E': 'grass', 'S': 'path', 'W': 'grass'}),
            Tile(3, "water", "forest", weight=0.2,
                 edges={'N': 'water', 'E': 'water', 'S': 'water', 'W': 'water'}),
            # Shore tiles close a lake, so water no longer has to fill a whole chunk.
            # IDs 30-41 keep clear of the desert (10-12) and cyberpunk (20-22) IDs.
            # A split edge reads top to bottom on E and W and left to right on N and S:
            # 'gw' = grass then water, 'wg' = water then grass.
            # Corners weigh less than straight shores: a corner closes a lake at once, so
            # heavy corners make tiny all-corner ponds (69% of lakes at 0.1, 20% at 0.01).
            Tile(30, "shore_n", "forest", weight=0.05,   # lake's north shore, water to the south
                 edges={'N': 'grass', 'E': 'gw', 'S': 'water', 'W': 'gw'}),
            Tile(31, "shore_s", "forest", weight=0.05,   # lake's south shore, water to the north
                 edges={'N': 'water', 'E': 'wg', 'S': 'grass', 'W': 'wg'}),
            Tile(32, "shore_w", "forest", weight=0.05,   # lake's west shore, water to the east
                 edges={'N': 'gw', 'E': 'water', 'S': 'gw', 'W': 'grass'}),
            Tile(33, "shore_e", "forest", weight=0.05,   # lake's east shore, water to the west
                 edges={'N': 'wg', 'E': 'grass', 'S': 'wg', 'W': 'water'}),
            Tile(34, "shore_nw", "forest", weight=0.01, constraints=OUTER_CORNER_RULE,  # lake corners, water in one quadrant
                 edges={'N': 'grass', 'E': 'gw', 'S': 'gw', 'W': 'grass'}),
            Tile(35, "shore_ne", "forest", weight=0.01, constraints=OUTER_CORNER_RULE,
                 edges={'N': 'grass', 'E': 'grass', 'S': 'wg', 'W': 'gw'}),
            Tile(36, "shore_sw", "forest", weight=0.01, constraints=OUTER_CORNER_RULE,
                 edges={'N': 'gw', 'E': 'wg', 'S': 'grass', 'W': 'grass'}),
            Tile(37, "shore_se", "forest", weight=0.01, constraints=OUTER_CORNER_RULE,
                 edges={'N': 'wg', 'E': 'grass', 'S': 'grass', 'W': 'wg'}),
            # Inner corners, grass in one quadrant: the shore turns inward, so lakes
            # can take L, T and other non-rectangular shapes
            Tile(38, "shore_inner_nw", "forest", weight=0.01,
                 edges={'N': 'gw', 'E': 'water', 'S': 'water', 'W': 'gw'}),
            Tile(39, "shore_inner_ne", "forest", weight=0.01,
                 edges={'N': 'wg', 'E': 'gw', 'S': 'water', 'W': 'water'}),
            Tile(40, "shore_inner_sw", "forest", weight=0.01,
                 edges={'N': 'water', 'E': 'water', 'S': 'gw', 'W': 'wg'}),
            Tile(41, "shore_inner_se", "forest", weight=0.01,
                 edges={'N': 'water', 'E': 'wg', 'S': 'wg', 'W': 'water'}),
        ]
    
    @staticmethod
    def get_desert_tiles() -> List[Tile]:
        return [
            Tile(10, "sand", "desert", weight=3.0,
                 edges={'N': 'sand', 'E': 'sand', 'S': 'sand', 'W': 'sand'}),
            Tile(11, "dune", "desert", weight=1.0,
                 edges={'N': 'sand', 'E': 'sand', 'S': 'sand', 'W': 'sand'}),
            Tile(12, "cactus", "desert", weight=0.3,
                 edges={'N': 'sand', 'E': 'sand', 'S': 'sand', 'W': 'sand'}),
        ]
    
    @staticmethod
    def get_cyberpunk_tiles() -> List[Tile]:
        return [
            Tile(20, "street", "cyberpunk", weight=2.0,
                 edges={'N': 'road', 'E': 'road', 'S': 'road', 'W': 'road'}),
            Tile(21, "building", "cyberpunk", weight=1.5,
                 edges={'N': 'road', 'E': 'road', 'S': 'road', 'W': 'road'}),
            Tile(22, "neon", "cyberpunk", weight=0.5,
                 edges={'N': 'road', 'E': 'road', 'S': 'road', 'W': 'road'}),
        ]


class WaveFunctionCollapse:
    """Basic WFC implementation"""
    
    def __init__(self, tiles: List[Tile], grid_size: Tuple[int, int]):
        self.tiles = {tile.id: tile for tile in tiles}
        self.grid_size = grid_size
        self.width, self.height = grid_size
        self.reset()
        
    def reset(self):
        self.wave = [[set(self.tiles.keys()) for _ in range(self.width)] 
                     for _ in range(self.height)]
        self.collapsed = [[None for _ in range(self.width)]
                          for _ in range(self.height)]
        self.dropped_seams = []
        
    def collapse(self, max_attempts: int = 10,
                 west: Optional[Sequence[Any]] = None,
                 north: Optional[Sequence[Any]] = None) -> np.ndarray:
        """Solve the grid with OverlapModel: observe the lowest-entropy cell,
        then propagate the tile edge rules to its neighbours.

        west: tile ids of the east column of the solved chunk to the left.
        north: tile ids of the bottom row of the solved chunk above.
        The grid's west column and north row must match them; a None entry leaves
        that cell free. When a seam makes the grid unsolvable, that seam is dropped
        and named in self.dropped_seams."""
        tile_ids = list(self.tiles.keys())
        index = {tid: k for k, tid in enumerate(tile_ids)}
        edges = [self.tiles[tid].edges for tid in tile_ids]
        sides = ['N', 'E', 'S', 'W']  # same order as base_wfc.DIRS
        # allowed[a, d, b]: tile b may sit in direction d of tile a when the touching edges match
        allowed = np.array([[[a[sides[d]] == b[sides[(d + 2) % 4]] for b in edges]
                             for d in range(4)] for a in edges])
        # constraints['avoid']: tile ids that may not sit next to this tile, in any direction
        for k, tid in enumerate(tile_ids):
            for other in self.tiles[tid].constraints.get('avoid', []):
                if other in index:
                    allowed[k, :, index[other]] = False
                    allowed[index[other], :, k] = False
        weights = np.array([self.tiles[tid].weight for tid in tile_ids], dtype=float)

        def border_wave(west_col, north_row):
            init = np.ones((self.height, self.width, len(tile_ids)), dtype=bool)
            if west_col is not None:
                for y, tid in enumerate(west_col):
                    if tid is not None:
                        init[y, 0] &= allowed[index[tid], 1]  # tiles allowed east of the neighbour
            if north_row is not None:
                for x, tid in enumerate(north_row):
                    if tid is not None:
                        init[0, x] &= allowed[index[tid], 2]  # tiles allowed south of the neighbour
            return init

        # Try both seams, then one, then none
        for w, n in ((west, north), (west, None), (None, north), (None, None)):
            try:
                grid = solve_wfc(allowed, weights, self.grid_size, max_attempts, border_wave(w, n))
            except RuntimeError:
                continue
            self.dropped_seams = [side for side, given, used in (('west', west, w), ('north', north, n))
                                  if given is not None and used is None]
            return np.array(tile_ids)[grid]
        raise RuntimeError("WFC found no valid layout, even without seams")


def solve_wfc(allowed: np.ndarray, weights: np.ndarray, size: Tuple[int, int],
              max_attempts: int = 10, init_wave: Optional[np.ndarray] = None) -> np.ndarray:
    """Run OverlapModel on the rule table allowed[a, d, b] and restart on a contradiction.
    size is (width, height). init_wave optionally limits each cell's starting options.
    Returns a (height, width) grid of indices into the table."""
    for _ in range(max_attempts):
        # OverlapModel needs tile images only for render(), so placeholders do
        model = OverlapModel([np.zeros((1, 1, 3), np.uint8)] * len(weights),
                             [str(i) for i in range(len(weights))], out_size=size)
        model.allowed = allowed
        model.weights = weights
        model.weight_log = weights * np.log(weights)
        try:
            return model.run(init_wave=init_wave)
        except RuntimeError:  # contradiction: restart with a fresh wave
            continue
    raise RuntimeError(f"WFC found no valid layout in {max_attempts} attempts")


class HierarchicalWFC:
    """Hierarchical WFC with constraint propagation between levels"""
    
    def __init__(self, config_path: Optional[Path] = None):
        self.levels = {
            'region': {'scale': 4, 'size': (8, 8)},
            'biome': {'scale': 4, 'size': (32, 32)},
            'tile': {'scale': 1, 'size': (32, 32)}
        }
        
        self.hierarchy_constraints = {
            'region_to_biome': {
                101: 'forest',    # forest_region -> forest biome
                102: 'desert',    # desert_region -> desert biome
                103: 'cyberpunk'  # cyberpunk_region -> cyberpunk biome
            }
        }
        
        # Regions that may share a border, in any direction. Desert and cyberpunk
        # never touch, so a forest region always separates them.
        self.region_rules = {
            101: [101, 102, 103],  # forest borders every region
            102: [101, 102],       # desert
            103: [101, 103],       # cyberpunk
        }
        self.region_weights = {101: 0.4, 102: 0.3, 103: 0.3}
        # Optional per-biome tile sets that replace the defaults, e.g. forest without paths
        self.tile_overrides: Dict[str, List[Tile]] = {}

    def generate_hierarchical_world(self, world_size: Tuple[int, int], 
                                  use_neural_constraints: bool = False) -> Dict[str, Any]:
        """Generate complete hierarchical world. use_neural_constraints is accepted for old
        callers and ignored: no learned constraint model exists."""
        
        # Level 1: Generate regions
        region_size = (world_size[0] // 128, world_size[1] // 128)
        region_map = self._generate_regions(region_size)
        
        # Level 2: Generate biomes based on regions
        biome_maps: Dict[Tuple[int, int], Dict[str, Any]] = {}
        
        # Level 3: Generate tiles based on biomes
        tile_maps: Dict[Tuple[int, int], np.ndarray] = {}
        dropped_seams: List[Tuple[Tuple[int, int], str]] = []  # (chunk_pos, 'west' or 'north') seams the solver had to give up
        chunk_backtracks = 0  # chunks saved by re-solving them with their west neighbour

        def seam(pos, side, biome):
            """Border tiles a new chunk must match: the east column of the solved chunk
            at pos (side 'west') or its bottom row (side 'north'). None when that chunk
            is missing or has another biome, since different biomes share no edge labels."""
            if pos not in tile_maps or biome_maps[pos]['dominant_biome'] != biome:
                return None
            return tile_maps[pos][:, -1] if side == 'west' else tile_maps[pos][-1, :]

        for y in range(0, world_size[1], 32):
            for x in range(0, world_size[0], 32):
                chunk_pos = (x, y)
                
                # Get region for this chunk
                rx = min(x // 128, region_map.shape[1] - 1)
                ry = min(y // 128, region_map.shape[0] - 1)
                region_id = region_map[ry, rx]
                
                # Get biome from region
                biome = self.hierarchy_constraints['region_to_biome'].get(region_id, 'forest')
                
                # Generate tiles for this biome
                tiles = self._get_tiles_for_biome(biome)
                # Chunks are solved in raster order, so the chunks to the west and north
                # are done. Match their borders when they share this biome.
                west_pos = (x - 32, y)
                west = seam(west_pos, 'west', biome)
                north = seam((x, y - 32), 'north', biome)
                wfc = WaveFunctionCollapse(tiles, (32, 32))
                tile_map = wfc.collapse(west=west, north=north)

                if wfc.dropped_seams and west is not None:
                    # Backtrack one chunk: the west and north neighbours were solved without
                    # seeing each other, so their borders can leave this chunk no layout.
                    # Re-solve the west neighbour and this chunk as one 64x32 grid. No other
                    # chunk depends on the west neighbour yet, so changing it is safe.
                    pair_west = seam((x - 64, y), 'west', biome)
                    pair_north = []
                    for row in (seam((x - 32, y - 32), 'north', biome), north):
                        pair_north += list(row) if row is not None else [None] * 32
                    pair_wfc = WaveFunctionCollapse(tiles, (64, 32))
                    pair = pair_wfc.collapse(west=pair_west, north=pair_north)
                    if not pair_wfc.dropped_seams:
                        tile_maps[west_pos] = pair[:, :32]
                        tile_map = pair[:, 32:]
                        dropped_seams = [d for d in dropped_seams if d[0] != west_pos]
                        wfc.dropped_seams = []
                        chunk_backtracks += 1
                dropped_seams += [(chunk_pos, side) for side in wfc.dropped_seams]

                biome_maps[chunk_pos] = {
                    'map': np.full((32, 32), region_id - 100),  # Use region ID for visualization
                    'parent_region': region_id,
                    'position': chunk_pos,
                    'dominant_biome': biome
                }
                
                tile_maps[chunk_pos] = tile_map
                
        return {
            'region_map': region_map,
            'biome_maps': biome_maps,
            'tile_maps': tile_maps,
            'dropped_seams': dropped_seams,
            'chunk_backtracks': chunk_backtracks,
            'world_size': world_size,
            'hierarchy_levels': 3
        }
        
    def _generate_regions(self, size: Tuple[int, int]) -> np.ndarray:
        """Generate the top-level region map with WFC. size is (width, height);
        the map is indexed [y, x]."""
        ids = list(self.region_rules)
        allowed = np.array([[[b in self.region_rules[a] for b in ids] for _ in range(4)]
                            for a in ids])
        weights = np.array([self.region_weights[r] for r in ids], dtype=float)
        return np.array(ids)[solve_wfc(allowed, weights, size)]
        
    def _get_tiles_for_biome(self, biome: str) -> List[Tile]:
        """Get tiles for a specific biome"""
        if biome in self.tile_overrides:
            return self.tile_overrides[biome]
        if biome == 'forest':
            return BiomeTileRules.get_forest_tiles()
        elif biome == 'desert':
            return BiomeTileRules.get_desert_tiles()
        elif biome == 'cyberpunk':
            return BiomeTileRules.get_cyberpunk_tiles()
        else:
            return BiomeTileRules.get_forest_tiles()


# For compatibility
EnhancedWFC = WaveFunctionCollapse