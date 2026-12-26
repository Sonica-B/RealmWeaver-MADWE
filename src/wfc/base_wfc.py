import functools
import heapq
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# Cardinal directions: North, East, South, West
Cardinal = Tuple[int, int]
DIRS: List[Cardinal] = [(0, -1), (1, 0), (0, 1), (-1, 0)]


@functools.lru_cache(maxsize=None)
def _neighbours(W: int, H: int):
    """For each row-major cell index, its (direction, neighbour index) pairs inside the grid"""
    return tuple(tuple((d, (y + dy) * W + x + dx) for d, (dx, dy) in enumerate(DIRS)
                       if 0 <= x + dx < W and 0 <= y + dy < H)
                 for y in range(H) for x in range(W))


@functools.lru_cache(maxsize=None)
def _neighbour_table(W: int, H: int) -> np.ndarray:
    """(W*H, 4) array of neighbour indices per direction, -1 outside the grid"""
    table = np.full((W * H, 4), -1, dtype=np.int64)
    for i, pairs in enumerate(_neighbours(W, H)):
        for d, n in pairs:
            table[i, d] = n
    return table


try:
    from numba import njit
except ImportError:  # the pure-Python solver in OverlapModel.run still works
    njit = None

if njit is not None:
    # Compiled copy of the solve loop in OverlapModel.run, for masks that fit in an
    # int64 (up to 62 tiles). Same rules: lowest-entropy observe, weighted pick,
    # propagate by neighbour support, a heap with lazy deletion.

    @njit(cache=True)
    def _popcount(x):
        c = 0
        while x:
            x &= x - 1
            c += 1
        return c

    @njit(cache=True)
    def _entropy(mask, weights, wlogw):
        sw = 0.0
        swl = 0.0
        for t in range(weights.shape[0]):
            if (mask >> t) & 1:
                sw += weights[t]
                swl += wlogw[t]
        return np.log(sw) - swl / sw  # Shannon entropy

    @njit(cache=True)
    def _propagate(wave, table, allowed_bits, stack, sp, mark, changed):
        """Returns how many cells changed (listed in `changed`, flagged in `mark`),
        or -1 on a contradiction"""
        T = allowed_bits.shape[1]
        count = 0
        while sp > 0:
            sp -= 1
            i = stack[sp]
            mask = wave[i]
            for d in range(4):
                n = table[i, d]
                if n < 0:
                    continue
                s = np.int64(0)
                for t in range(T):
                    if (mask >> t) & 1:
                        s |= allowed_bits[d, t]
                new = wave[n] & s
                if new == wave[n]:
                    continue
                if new == 0:
                    return -1
                wave[n] = new
                stack[sp] = n
                sp += 1
                if not mark[n]:
                    mark[n] = True
                    changed[count] = n
                    count += 1
        return count

    @njit(cache=True)
    def _solve_numba(wave, table, allowed_bits, weights, wlogw, noise, seed, max_iter):
        """Solves wave in place. Returns 0 when solved, 1 on a contradiction,
        2 when max_iter runs out."""
        np.random.seed(seed)
        N = wave.shape[0]
        T = weights.shape[0]
        full = (np.int64(1) << T) - 1
        stack = np.empty(N * (T + 1), np.int64)  # a cell is pushed only when it shrinks
        mark = np.zeros(N, np.bool_)
        changed = np.empty(N, np.int64)

        # Apply the starting limits first
        sp = 0
        for i in range(N):
            if wave[i] != full:
                stack[sp] = i
                sp += 1
        count = _propagate(wave, table, allowed_bits, stack, sp, mark, changed)
        if count < 0:
            return 1
        for k in range(count):
            mark[changed[k]] = False

        heap = [(0.0, np.int64(0))]
        heap.pop()
        for i in range(N):
            if _popcount(wave[i]) > 1:
                heapq.heappush(heap, (_entropy(wave[i], weights, wlogw) + noise[i], np.int64(i)))

        for _ in range(max_iter):
            cell = np.int64(-1)
            while len(heap) > 0:
                e, i = heapq.heappop(heap)
                if _popcount(wave[i]) > 1 and e == _entropy(wave[i], weights, wlogw) + noise[i]:
                    cell = i
                    break
            if cell < 0:
                return 0  # every cell is decided
            m = wave[cell]
            total = 0.0
            for t in range(T):
                if (m >> t) & 1:
                    total += weights[t]
            r = np.random.random() * total
            pick = 0
            for t in range(T):
                if (m >> t) & 1:
                    pick = t
                    r -= weights[t]
                    if r < 0:
                        break
            wave[cell] = np.int64(1) << pick
            stack[0] = cell
            count = _propagate(wave, table, allowed_bits, stack, 1, mark, changed)
            if count < 0:
                return 1
            for k in range(count):
                c = changed[k]
                mark[c] = False
                if _popcount(wave[c]) > 1:
                    heapq.heappush(heap, (_entropy(wave[c], weights, wlogw) + noise[c], c))
        return 2

class OverlapModel:
    """Simple tiled WFC that fills a H×W grid with tile indices."""
    use_numba = True  # set False to force the pure-Python solve, e.g. to compare the two
    def __init__(self,
                 tiles: List[np.ndarray],
                 tile_names: List[str],
                 *,
                 out_size: Tuple[int, int]):
        self.tiles = tiles
        self.names = tile_names
        self.T = len(tiles)
        self.W, self.H = out_size

        self.wave = np.ones((self.H, self.W, self.T), dtype=bool)
        self.allowed = np.ones((self.T, 4, self.T), dtype=bool)

        self.weights = np.ones(self.T, dtype=float)
        self.weight_log = self.weights * np.log(self.weights)

    def load_rules(self,
                   adjacency: Dict[str, List[str]],
                   weights: Optional[List[float]] = None):
        idx = {n:i for i,n in enumerate(self.names)}
        for src, dests in adjacency.items():
            s = idx[src]
            mask = np.zeros(self.T, dtype=bool)
            for d in dests:
                mask[idx[d]] = True
            for di in range(4):
                self.allowed[s, di] = mask
        if weights is not None:
            self.weights = np.array(weights, dtype=float)
            self.weight_log = self.weights * np.log(self.weights)

    def run(self, max_iter=100_000, init_wave: Optional[np.ndarray] = None) -> np.ndarray:
        """Observe the lowest-entropy cell, propagate, repeat until every cell holds one tile.

        Each cell's options are one int bitmask (bit t = tile t still possible), so
        propagation is plain int arithmetic. Entropies and neighbour supports are
        cached per bitmask, and a heap with lazy deletion finds the next cell.

        init_wave, a bool (H, W, T) array, limits each cell's starting options, for
        example the border cells that must match an already solved neighbour chunk.
        A contradiction raises RuntimeError; callers restart or re-solve a larger area.
        """
        T, W, H = self.T, self.W, self.H
        weights = self.weights.tolist()
        wlogw = (self.weights * np.log(self.weights)).tolist()
        # allowed_bits[d][t]: tiles allowed in direction d of tile t
        allowed_bits = [[sum(1 << int(b) for b in np.flatnonzero(self.allowed[t, d])) for t in range(T)]
                        for d in range(4)]
        support_cache: List[Dict[int, int]] = [{} for _ in range(4)]
        entropy_cache: Dict[int, float] = {}

        def tiles_of(mask):
            return [t for t in range(T) if mask >> t & 1]

        def support(mask, d):
            s = support_cache[d].get(mask)
            if s is None:
                s = 0
                for t in tiles_of(mask):
                    s |= allowed_bits[d][t]
                support_cache[d][mask] = s
            return s

        def entropy(mask):
            e = entropy_cache.get(mask)
            if e is None:
                ts = tiles_of(mask)
                sw = sum(weights[t] for t in ts)
                e = math.log(sw) - sum(wlogw[t] for t in ts) / sw  # Shannon entropy
                entropy_cache[mask] = e
            return e

        full = (1 << T) - 1
        wave = [full] * (W * H)  # row-major: index = y * W + x
        if init_wave is not None:
            flat = init_wave.reshape(W * H, T)
            if T <= 62:  # one int64 holds a cell's mask: convert all cells in one step
                wave = (flat.astype(np.int64) @ (1 << np.arange(T, dtype=np.int64))).tolist()
            else:
                wave = [sum(1 << int(t) for t in np.flatnonzero(options)) for options in flat]
            if 0 in wave:
                raise RuntimeError("Contradiction in init_wave")
        noise = [random.random() * 1e-6 for _ in range(W * H)]  # random tie-break
        if njit is not None and self.use_numba and T <= 62:
            wave_arr = np.array(wave, dtype=np.int64)
            status = _solve_numba(wave_arr, _neighbour_table(W, H),
                                  np.array(allowed_bits, dtype=np.int64),
                                  np.array(weights, dtype=np.float64), np.array(wlogw, dtype=np.float64),
                                  np.array(noise), random.getrandbits(32), max_iter)
            if status == 1:
                raise RuntimeError("Contradiction during propagate")
            if status == 2:
                raise RuntimeError(f"Not solved in {max_iter} observations")
            wave = wave_arr.tolist()
        else:
            heap: List[Tuple[float, int]] = []
            neighbours = _neighbours(W, H)
            heappush = heapq.heappush

            def propagate(stack):
                """Shrink neighbours to the tiles their neighbours still support.
                The hot loop of the solver, so cache lookups are inlined here."""
                while stack:
                    i = stack.pop()
                    mask = wave[i]
                    for d, n in neighbours[i]:
                        s = support_cache[d].get(mask)
                        if s is None:
                            s = support(mask, d)
                        new = wave[n] & s
                        if new == wave[n]:
                            continue
                        if not new:
                            raise RuntimeError("Contradiction during propagate")
                        wave[n] = new
                        stack.append(n)
                        if new.bit_count() > 1:
                            e = entropy_cache.get(new)
                            heappush(heap, ((entropy(new) if e is None else e) + noise[n], n))

            # Apply the starting limits first, then queue every undecided cell
            propagate([i for i in range(W * H) if wave[i] != full])
            heap[:] = [(entropy(wave[i]) + noise[i], i) for i in range(W * H) if wave[i].bit_count() > 1]
            heapq.heapify(heap)

            for _ in range(max_iter):
                # Observe: pop until an entry still matches an undecided cell
                cell = None
                while heap:
                    e, i = heapq.heappop(heap)
                    if wave[i].bit_count() > 1 and e == entropy(wave[i]) + noise[i]:
                        cell = i
                        break
                if cell is None:
                    break  # every cell is decided
                options = tiles_of(wave[cell])
                pick = random.choices(options, weights=[weights[t] for t in options])[0]
                wave[cell] = 1 << pick
                propagate([cell])
            else:
                raise RuntimeError(f"Not solved in {max_iter} observations")

        grid = np.array([m.bit_length() - 1 for m in wave]).reshape(H, W)
        self.wave = np.zeros((H, W, T), dtype=bool)
        self.wave[np.arange(H)[:, None], np.arange(W)[None, :], grid] = True
        return grid

    def render(self, grid: np.ndarray) -> Image.Image:
        th, tw, _ = self.tiles[0].shape
        canvas = Image.new("RGB", (self.W*tw, self.H*th))
        for y in range(self.H):
            for x in range(self.W):
                tile = Image.fromarray(self.tiles[int(grid[y,x])])
                canvas.paste(tile, (x*tw, y*th))
        return canvas


if __name__ == "__main__":
    import json, argparse, os
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Basic WFC prototype with JSON export")
    parser.add_argument("--config", default="configs/biomes/forest.json",
                        help="Input biome spec (tiles + adjacency + weights)")
    parser.add_argument("--demo", action="store_true",
                        help="Save a PNG preview to data/samples/")
    parser.add_argument("--export-json", default=None,
                        help="Path to write flat tile-list JSON for Unity")
    args = parser.parse_args()

    # 1. Load config & tiles
    cfg = json.load(open(args.config))
    biome = Path(args.config).stem
    TILES_ROOT = Path("data/raw/textures")

    tiles = []
    for t in cfg["tiles"]:
        img_path = TILES_ROOT / biome / t
        if not img_path.exists():
            raise FileNotFoundError(f"Missing tile: {img_path}")
        tiles.append(np.array(Image.open(img_path).convert("RGB")))

    # 2. Run WFC
    model = OverlapModel(tiles, cfg["tiles"], out_size=(32,32))
    model.load_rules(cfg["adjacency"], cfg.get("weights"))
    grid = model.run()

    # 3. Render & save image
    img = model.render(grid)
    out_img_dir = Path("data/samples")
    out_img_dir.mkdir(parents=True, exist_ok=True)
    img_path = out_img_dir / f"wfc_demo_{biome}.png"
    img.save(img_path)
    print(f"Saved demo image: {img_path}")

    # 4. Export flat JSON if requested
    if args.export_json:
        # Flatten grid → list of filenames
        flat = []
        for y in range(model.H):
            for x in range(model.W):
                idx = int(grid[y,x])
                flat.append(cfg["tiles"][idx])

        payload = {
            "tiles": flat,
            "width": model.W,
            "height": model.H
        }

        export_path = Path(args.export_json)
        os.makedirs(export_path.parent, exist_ok=True)
        with open(export_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Exported tile-list JSON: {export_path}")
