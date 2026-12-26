"""Build a level from a LevelSpec with WFC, and measure how well it meets the spec.

Some constraints hold by construction (size, allowed biomes, no lakes, no paths).
The rest are probabilistic (dominant biome, lake density, paths present), so
generate_and_verify() retries with new seeds until the checker passes.
"""
import dataclasses
import io
import random
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
from scipy import ndimage

from planner.spec import REGION_TILES, LevelSpec
from wfc.hierarchical_wfc import BiomeTileRules, HierarchicalWFC, Tile

REGION_IDS = {"forest": 101, "desert": 102, "cyberpunk": 103}
WATER, PATH = 3, 2
SHORES = set(range(30, 42))
LAKE_TILES = [WATER, *sorted(SHORES)]
CHUNK = 32

# Multipliers on the water and shore tile weights, calibrated on 2026-12-25 on
# forest-only 256x256 worlds, 12 seeds each: 0.15 gave lake tiles on about 6.5% of
# forest tiles, 2.0 gave about 43% (minimum 39.5%). The checker verifies every level.
LAKE_SCALE = {"few": 0.15, "many": 2.0}
LAKE_BANDS = {"few": (0.0, 0.15), "many": (0.35, 1.0)}  # share of forest tiles that are lake
DOMINANT_WEIGHT = 0.75  # region weight of the dominant biome; the rest share 0.25
# The WFC solver draws from the global random generators. The service builds levels on
# several threads, so a seed reproduces its level only if one build runs at a time.
# ponytail: one build at a time per process; pass a random.Random down the solver to run builds in parallel
_BUILD_LOCK = threading.Lock()


def forest_tiles(spec: LevelSpec) -> List[Tile]:
    tiles = BiomeTileRules.get_forest_tiles()
    if spec.lakes == "none":
        tiles = [t for t in tiles if t.id not in LAKE_TILES]
    else:
        scale = LAKE_SCALE[spec.lakes]
        tiles = [dataclasses.replace(t, weight=t.weight * scale) if t.id in LAKE_TILES else t
                 for t in tiles]
    if not spec.paths:
        tiles = [t for t in tiles if t.id != PATH]
    return tiles


def configure(spec: LevelSpec) -> HierarchicalWFC:
    """A WFC world restricted to the spec's biomes and tile choices"""
    hwfc = HierarchicalWFC()
    allowed = {REGION_IDS[b] for b in spec.biomes}
    hwfc.region_rules = {r: [n for n in hwfc.region_rules[r] if n in allowed] for r in allowed}
    if spec.dominant_biome:
        others = len(allowed) - 1
        hwfc.region_weights = {r: DOMINANT_WEIGHT if r == REGION_IDS[spec.dominant_biome]
                               else (1 - DOMINANT_WEIGHT) / others for r in allowed}
    else:
        hwfc.region_weights = {r: 1.0 / len(allowed) for r in allowed}
    hwfc.tile_overrides = {"forest": forest_tiles(spec)}
    return hwfc


def build(spec: LevelSpec, seed: int) -> Dict[str, Any]:
    size = (spec.width_regions * REGION_TILES, spec.height_regions * REGION_TILES)
    with _BUILD_LOCK:
        random.seed(seed)
        np.random.seed(seed)
        world = configure(spec).generate_hierarchical_world(size)
    grid = np.zeros((size[1], size[0]), dtype=np.int64)
    for (x, y), tiles in world["tile_maps"].items():
        grid[y:y + CHUNK, x:x + CHUNK] = tiles
    chunk_biomes = {pos: data["dominant_biome"] for pos, data in world["biome_maps"].items()}
    return {"grid": grid, "region_map": world["region_map"], "chunk_biomes": chunk_biomes,
            "dropped_seams": world["dropped_seams"], "seed": seed}


def check(spec: LevelSpec, level: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One entry per constraint: what the spec asked for, what was measured, and
    whether it passed. A constraint that cannot apply is reported as passed."""
    grid, region_map, chunk_biomes = level["grid"], level["region_map"], level["chunk_biomes"]
    names = {v: k for k, v in REGION_IDS.items()}
    present = sorted({names[int(r)] for r in np.unique(region_map)})
    forest_chunks = [pos for pos, b in chunk_biomes.items() if b == "forest"]
    forest_mask = np.zeros(grid.shape, dtype=bool)
    for x, y in forest_chunks:
        forest_mask[y:y + CHUNK, x:x + CHUNK] = True

    checks: List[Dict[str, Any]] = [
        {"constraint": "size", "expected": [spec.height_regions * REGION_TILES, spec.width_regions * REGION_TILES],
         "measured": list(grid.shape)},
        {"constraint": "biomes", "expected": sorted(spec.biomes), "measured": present},
        {"constraint": "seams", "expected": 0, "measured": len(level["dropped_seams"])},
    ]
    checks[0]["passed"] = checks[0]["expected"] == checks[0]["measured"]
    checks[1]["passed"] = set(present) <= set(spec.biomes)
    checks[2]["passed"] = checks[2]["measured"] == 0

    if spec.dominant_biome:
        share = float(np.mean(region_map == REGION_IDS[spec.dominant_biome]))
        checks.append({"constraint": "dominant_biome", "expected": f"{spec.dominant_biome} >= 0.5",
                       "measured": round(share, 3), "passed": share >= 0.5})

    if forest_chunks:
        lake_mask = np.isin(grid, LAKE_TILES) & forest_mask
        _, lakes = ndimage.label(lake_mask)
        share = float(lake_mask.sum() / forest_mask.sum())
        if spec.lakes == "none":
            ok = lakes == 0
        else:
            low, high = LAKE_BANDS[spec.lakes]
            ok = low < share <= high if spec.lakes == "few" else share >= low
        checks.append({"constraint": "lakes", "expected": spec.lakes,
                       "measured": {"lakes": int(lakes), "forest_share": round(share, 3)}, "passed": ok})
        paths = int(np.sum((grid == PATH) & forest_mask))
        checks.append({"constraint": "paths", "expected": spec.paths, "measured": paths,
                       "passed": (paths > 0) == spec.paths})
    else:
        checks.append({"constraint": "lakes", "expected": spec.lakes, "measured": "no forest",
                       "passed": True})
    return checks


def generate_and_verify(spec: LevelSpec, seed: Optional[int] = None,
                        max_attempts: int = 5) -> Dict[str, Any]:
    """Build until every check passes, up to max_attempts seeds. Returns the first
    level that passes, or the one that passed the most checks, with satisfied=False."""
    seed = random.randrange(2**31) if seed is None else seed
    start = time.perf_counter()
    best = None
    for attempt in range(1, max_attempts + 1):
        level = build(spec, seed + attempt - 1)
        checks = check(spec, level)
        passed = sum(c["passed"] for c in checks)
        if best is None or passed > best[0]:
            best = (passed, level, checks, attempt)
        if passed == len(checks):
            break
    assert best is not None  # max_attempts >= 1
    _, level, checks, attempt = best
    return {**level, "checks": checks, "satisfied": all(c["passed"] for c in checks),
            "attempts": attempt, "generation_s": round(time.perf_counter() - start, 3)}


PALETTE = {
    0: (88, 170, 72), 1: (34, 102, 44), 2: (176, 140, 90), 3: (52, 110, 200),
    10: (222, 196, 132), 11: (204, 170, 104), 12: (96, 150, 70),
    20: (70, 70, 84), 21: (40, 40, 52), 22: (230, 60, 200),
}
SHORE_COLOUR = (120, 170, 190)


def render_png(grid: np.ndarray, scale: int = 2) -> bytes:
    """Colour each tile id and return PNG bytes"""
    lut = np.zeros((max(42, int(grid.max()) + 1), 3), dtype=np.uint8)
    for tid, colour in PALETTE.items():
        lut[tid] = colour
    for tid in SHORES:
        lut[tid] = SHORE_COLOUR
    image = Image.fromarray(lut[grid]).resize((grid.shape[1] * scale, grid.shape[0] * scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
