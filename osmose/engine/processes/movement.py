"""Movement process functions for the OSMOSE Python engine."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import cast

import numpy as np
from numpy.typing import NDArray

from osmose.engine.config import EngineConfig
from osmose.engine.grid import Grid
from osmose.engine.movement_maps import MovementMapSet
from osmose.engine.processes.precompute import (  # noqa: F401 -- re-exported for callers and tests
    _flatten_all_map_sets,
    _movement_salinity_weight,
    build_random_patches,
)
from osmose.engine.processes.salinity_gate import salinity_weighted_map
from osmose.engine.state import SchoolState
from osmose.logging import setup_logging

try:
    from numba import njit  # type: ignore[import-not-found]

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

_log = setup_logging("osmose.engine.processes.movement")

if not _HAS_NUMBA:
    _log.warning(
        "Numba is not installed. Movement will use pure Python fallback, "
        "which may be 10-100x slower. Install numba for optimal performance."
    )

# Rejection draws before a new placement falls back to a direct draw from the map.
MAX_PLACEMENT_TRIES = 10_000


def _placement_fallback_cell(
    current_map: NDArray[np.float64],
    sal_w: NDArray[np.float64],
    use_gate: bool,
    presence: bool,
    u: float,
) -> int:
    """The cell, as a flat index, of a school whose rejection draws all missed; -1 if none.

    Placement draws cells uniformly over the whole grid and accepts one with the map's rule, so a
    map of K placeable cells on a grid of N cells misses MAX_PLACEMENT_TRIES times with
    probability about exp(-MAX_PLACEMENT_TRIES * K / N): rare unless a map covers a small part of
    a large grid. This draws the cell directly from the distribution the rejection loop samples
    from, with the one uniform ``u`` in [0, 1): uniform over the placeable cells of a presence
    map (``presence``, a map read with max_proba 0), and in proportion to the value otherwise,
    the value being ``current_map * sal_w`` under the salinity gate (``use_gate``; ``sal_w`` is
    not read without it). A cell is placeable when its value is positive and not NaN. Returns -1
    when no cell is placeable. Written as plain loops so that the Numba kernel compiles the same
    function.
    """
    ny, nx = current_map.shape
    n = 0
    total = 0.0
    for j in range(ny):
        for i in range(nx):
            v = current_map[j, i] * sal_w[j, i] if use_gate else current_map[j, i]
            if v > 0 and not np.isnan(v):
                n += 1
                total += v
    if n == 0:
        return -1
    pick = min(int(u * n), n - 1)  # presence: the pick-th placeable cell, row-major
    target = u * total  # weighted: the first cell whose running total passes target
    seen = 0
    acc = 0.0
    last = -1
    for j in range(ny):
        for i in range(nx):
            v = current_map[j, i] * sal_w[j, i] if use_gate else current_map[j, i]
            if v > 0 and not np.isnan(v):
                last = j * nx + i
                if presence:
                    if seen == pick:
                        return last
                    seen += 1
                else:
                    acc += v
                    if acc > target:
                        return last
    return last  # rounding left the running total at or below target: the last placeable cell


# The compiled copy when Numba is present; typed for the checker, which cannot see through njit.
_fallback_cell = cast(
    "Callable[[NDArray[np.float64], NDArray[np.float64], bool, bool, float], int]",
    njit(cache=True)(_placement_fallback_cell) if _HAS_NUMBA else _placement_fallback_cell,
)

_NO_WEIGHT = np.zeros((1, 1), dtype=np.float64)  # sal_w placeholder when the gate is off


def _map_move_school(
    age_dt: int,
    cx: int,
    cy: int,
    grid_ny: int,
    grid_nx: int,
    ocean_mask: NDArray[np.bool_],
    map_set: MovementMapSet,
    walk_range: int,
    step: int,
    rng: np.random.Generator,
    salinity_weight_grid: NDArray[np.float64] | None = None,
) -> tuple[int, int, bool]:
    """Move a single school using map-based distribution.

    Returns (new_x, new_y, is_out).

    Parameters
    ----------
    age_dt : int
        School age in time-step units.
    cx, cy : int
        Current cell coordinates (-1 if unlocated).
    grid_ny, grid_nx : int
        Grid dimensions.
    ocean_mask : NDArray[np.bool_]
        Boolean mask of ocean cells (True = ocean).
    map_set : MovementMapSet
        Pre-loaded movement maps for this species.
    walk_range : int
        Maximum random-walk displacement (cells).
    step : int
        Global simulation step.
    rng : np.random.Generator
        Random number generator.
    salinity_weight_grid : NDArray[np.float64] | None
        Optional per-cell salinity occupancy weight (Task 1's
        ``salinity_weight``). When set, occupancy is proportional to
        ``current_map * salinity_weight_grid`` in both placement and
        random-walk. ``None`` reproduces the ungated behavior bit-identically.
    """
    # Step 1 — Out-of-domain check
    current_map = map_set.get_map(age_dt, step)
    if current_map is None:
        return -1, -1, True

    # Salinity-gated occupancy (inert when salinity_weight_grid is None).
    if salinity_weight_grid is not None:
        wmap = salinity_weighted_map(current_map, salinity_weight_grid)
        gated = wmap is not current_map  # guard returns the original object on all-zero
    else:
        wmap = current_map
        gated = False

    # Step 2 — Same-map detection
    index_map = map_set.get_index(age_dt, step)
    same_map = False
    if age_dt > 0 and step > 0:
        prev_index = map_set.get_index(age_dt - 1, step - 1)
        same_map = index_map == prev_index

    # Step 3a — New placement (rejection sampling)
    if not same_map or cx < 0:
        n_cells = grid_nx * grid_ny
        max_p = float(np.nanmax(wmap)) if gated else map_set.max_proba[index_map]
        for _ in range(MAX_PLACEMENT_TRIES):
            flat_idx = rng.integers(0, n_cells)
            j = int(flat_idx // grid_nx)
            i = int(flat_idx % grid_nx)
            proba = wmap[j, i]
            if proba > 0 and not np.isnan(proba):  # noqa: SIM102 - guard order is deliberate: resolve index, then bounds-check
                if max_p == 0.0 or proba >= rng.random() * max_p:
                    return i, j, False
        # Every draw missed (a small map on a large grid): draw from the map directly. wmap is
        # already the gated product, whose max_p is positive, so it is drawn by value.
        cell = int(_fallback_cell(wmap, _NO_WEIGHT, False, max_p == 0.0, float(rng.random())))
        if cell < 0:
            raise RuntimeError("Map placement failed: the map has no cell above 0")
        return cell % grid_nx, cell // grid_nx, False

    # Step 3b — Random walk (same map, school is located)
    accessible: list[tuple[int, int]] = []
    weights: list[float] = []
    for yi in range(max(0, cy - walk_range), min(grid_ny, cy + walk_range + 1)):
        for xi in range(max(0, cx - walk_range), min(grid_nx, cx + walk_range + 1)):
            v = wmap[yi, xi]
            if ocean_mask[yi, xi] and v > 0 and not np.isnan(v):
                accessible.append((xi, yi))
                weights.append(float(v))
    if len(accessible) == 0:
        return cx, cy, False  # stranded — stay in place
    if gated:
        w = np.asarray(weights, dtype=np.float64)
        idx = int(rng.choice(len(accessible), p=w / w.sum()))
    else:
        idx = rng.integers(0, len(accessible))
    return accessible[idx][0], accessible[idx][1], False


def random_walk(
    state: SchoolState,
    grid: Grid,
    walk_range: NDArray[np.int32],
    rng: np.random.Generator,
) -> SchoolState:
    """Move each school to a uniformly random accessible cell within its walk range.

    Mirrors Java's ``RandomDistribution`` (4.3.3 ``getAccessibleCells`` + ``randomDeal``):
    the candidates are the in-grid cells of the ``(2r+1) x (2r+1)`` square centred on the
    school, its own cell included, minus land, and one is drawn uniformly. Java's
    ``randomDeal`` rounds ``(n-1) * U``, which gives the first and last candidate half
    weight; the ODD says "randomly", and this draws uniformly.

    Schools with range 0, unlocated schools (``cell_x < 0``: no position to walk from)
    and schools with no accessible cell stay where they are.
    """
    if len(state) == 0:
        return state

    walkers = (walk_range > 0) & (state.cell_x >= 0) & (state.cell_y >= 0)
    if not walkers.any():
        return state

    new_x = state.cell_x.copy()
    new_y = state.cell_y.copy()
    for r in np.unique(walk_range[walkers]).tolist():
        idx = np.flatnonzero(walkers & (walk_range == r))
        # Sea mask padded with r cells of land: out-of-grid candidates read as land, so one
        # flat lookup covers both the bounds test and the land test.
        sea = np.pad(grid.ocean_mask, r, constant_values=False).ravel()
        width = grid.nx + 2 * r
        # Every offset in the (2r+1)^2 square, x outer and y inner (Java's order)
        d = np.arange(-r, r + 1, dtype=np.int64)
        off_x = np.repeat(d, d.size)
        off_y = np.tile(d, d.size)
        centre = (state.cell_y[idx].astype(np.int64) + r) * width + (state.cell_x[idx] + r)
        accessible = sea[centre[:, None] + (off_y * width + off_x)[None, :]]
        n_accessible = accessible.sum(axis=1)
        movable = n_accessible > 0
        if not movable.any():
            continue
        # Deal the k-th accessible candidate, k uniform in [0, n_accessible)
        k = rng.integers(0, n_accessible[movable])
        col = (np.cumsum(accessible[movable], axis=1) <= k[:, None]).sum(axis=1)
        rows = idx[movable]
        new_x[rows] = state.cell_x[rows] + off_x[col]
        new_y[rows] = state.cell_y[rows] + off_y[col]

    return state.replace(cell_x=new_x, cell_y=new_y)


# Java GradientDistribution.radiusExpansions (v4.4.1).
_GRADIENT_EXPANSIONS = (0, 1, 2, 3, 5, 10)


def gradient_candidates(
    cx: int, cy: int, current_map: NDArray[np.float64], ocean_mask: NDArray[np.bool_], radius: int
) -> list[tuple[int, int]]:
    """The cells a gradient-moving school may go to, as Java ``getAccessibleCells`` lists them.

    A cell is accessible when it is ocean and its map value is above 0 (and not NaN). An unlocated
    school (``cx < 0``: a new egg, or back from out of the domain) may go to any accessible cell.
    A located one searches square neighbourhoods of ``radius + e`` cells for ``e`` in
    ``(0, 1, 2, 3, 5, 10)``, and Java's loop leaves it on the first EMPTY neighbourhood although
    its comment says the opposite. So, as in the jar: if the ``radius`` neighbourhood holds an
    accessible cell, every accessible cell within ``radius + 10`` is a candidate; if it holds
    none, every accessible cell of the grid is. Order as Java lists them: a neighbourhood x outer,
    y inner, both ascending (getNeighbourCells); the whole grid y outer, x inner, both descending
    (AbstractGrid.oceanCells).
    """
    ny, nx = current_map.shape

    def ok(y: int, x: int) -> bool:
        v = current_map[y, x]
        return bool(ocean_mask[y, x]) and v > 0 and not np.isnan(v)

    def everywhere() -> list[tuple[int, int]]:
        # Java AbstractGrid builds its ocean-cell list with j from ny-1 down to 0 (outer) and
        # i from nx-1 down to 0 (inner).
        return [(y, x) for y in range(ny - 1, -1, -1) for x in range(nx - 1, -1, -1) if ok(y, x)]

    if cx < 0 or cy < 0:
        return everywhere()
    cells: list[tuple[int, int]] = []
    for e in _GRADIENT_EXPANSIONS:
        r = radius + e
        cells = [
            (y, x)
            for x in range(max(cx - r, 0), min(cx + r, nx - 1) + 1)
            for y in range(max(cy - r, 0), min(cy + r, ny - 1) + 1)
            if ok(y, x)
        ]
        if not cells:
            break
    return cells if cells else everywhere()


def gradient_weights(values: NDArray[np.float64], coef: float) -> NDArray[np.float64]:
    """Java's combined probability: ``coef / N + (1 - coef) * value / sum(values)``."""
    p = values / values.sum()
    return coef / len(values) + (1.0 - coef) * p


def gradient_draw(weights: NDArray[np.float64], u: float) -> int:
    """Java ``WeightedRandomDraft.next``: the first cumulative weight at or above ``u * total``."""
    cum = np.cumsum(weights)
    return int(np.searchsorted(cum, u * cum[-1], side="left"))


def movement(
    state: SchoolState,
    grid: Grid,
    config: EngineConfig,
    step: int,
    rng: np.random.Generator,
    map_sets: dict[int, MovementMapSet] | None = None,
    random_patches: dict[int, NDArray[np.int32]] | None = None,
    species_rngs: list[np.random.Generator] | None = None,
    flat_map_data: tuple[NDArray, NDArray, NDArray, NDArray] | None = None,
    walk_range_i32: NDArray[np.int32] | None = None,
) -> SchoolState:
    """Move all schools according to their species' movement method.

    Parameters
    ----------
    species_rngs : list of Generator, optional
        Per-species random number generators. When provided and
        ``config.movement_seed_fixed`` is True, each species uses its own
        independent RNG for patch placement and map-based movement.
        Falls back to the global ``rng`` when None or when
        ``movement_seed_fixed`` is False.
    flat_map_data : tuple, optional
        Pre-flattened map data from ``_flatten_all_map_sets()`` for Numba path.
        When None (or Numba unavailable), falls back to per-school Python loop.
    """
    if len(state) == 0:
        return state

    sp = state.species_id

    # Determine which schools use which method. Fancy-index the precomputed
    # per-species masks by the school species_id array — vectorized O(n_schools)
    # instead of a Python comprehension with a per-school dict lookup each step.
    uses_random = config.movement_is_random[sp]
    uses_maps = config.movement_is_maps[sp]

    def _rng_for(sp_id: int) -> np.random.Generator:
        """Return per-species RNG if available and fixed seeds enabled, else global."""
        if species_rngs is not None and config.movement_seed_fixed and sp_id < len(species_rngs):
            return species_rngs[sp_id]
        return rng

    # Unlocated "random"-method schools (new eggs) are dealt onto a uniformly random cell
    # of their species' domain (see build_random_patches). As in Java's
    # RandomDistribution.move(), a school placed this step does not also walk this step.
    placed = np.zeros(len(state), dtype=np.bool_)
    if random_patches and uses_random.any():
        unlocated = uses_random & (state.cell_x < 0)
        if unlocated.any():
            new_cx = state.cell_x.copy()
            new_cy = state.cell_y.copy()
            for sp_id in np.unique(sp[unlocated]).tolist():
                domain = random_patches.get(sp_id)
                if domain is None:
                    continue  # no domain (the grid has no ocean): the school stays unlocated
                idx = np.flatnonzero(unlocated & (sp == sp_id))
                pick = _rng_for(sp_id).integers(0, len(domain), size=len(idx))
                new_cx[idx] = domain[pick, 0]
                new_cy[idx] = domain[pick, 1]
                placed[idx] = True
            state = state.replace(cell_x=new_cx, cell_y=new_cy)

    # Random walk for located "random" species (batch vectorized)
    if uses_random.any():
        walk_range = config.random_walk_range[sp]
        walk_range_masked = np.where(uses_random & ~placed, walk_range, 0)
        state = random_walk(state, grid, walk_range_masked, rng)

    # Map-based movement for "maps" species
    if uses_maps.any() and map_sets is not None:
        if _HAS_NUMBA and flat_map_data is not None:
            flat_maps, flat_max_proba, flat_is_null, sp_offsets = flat_map_data
            map_school_indices = np.where(uses_maps)[0].astype(np.int32)
            current_idx, same_map_flags = _precompute_map_indices(
                state.species_id, state.age_dt, uses_maps, map_sets, step
            )
            rng_seed = int(rng.integers(0, 2**63))
            new_cx = state.cell_x.copy()
            new_cy = state.cell_y.copy()
            new_out = state.is_out.copy()
            sal_w = _movement_salinity_weight(config, grid, step)
            if sal_w is not None:
                sal_w_arr = sal_w
                gate_active = True
                gate_species_arr = config.salinity_gate_species
            else:
                sal_w_arr = np.zeros((1, 1), dtype=np.float64)
                gate_active = False
                gate_species_arr = np.zeros(config.n_species, dtype=np.bool_)
            _map_move_batch_numba(
                rng_seed,
                map_school_indices,
                current_idx,
                same_map_flags,
                new_cx,
                new_cy,
                state.species_id,
                flat_maps,
                flat_max_proba,
                flat_is_null,
                sp_offsets,
                grid.ocean_mask,
                walk_range_i32
                if walk_range_i32 is not None
                else config.random_walk_range.astype(np.int32),
                grid.ny,
                grid.nx,
                new_cx,
                new_cy,
                new_out,
                sal_w_arr,
                gate_active,
                gate_species_arr,
            )
            # Warn only about schools left unplaced, not intentional null-map
            # migrations (which are expected out-of-domain behaviour matching
            # Java's school.out()). Since the direct draw after the rejection
            # draws, a school is left unplaced only by a map with no cell above 0.
            newly_out = new_out & ~state.is_out
            if newly_out.any():
                # Separate null-map migrations from true placement failures
                n_null_map = 0
                for k in range(len(map_school_indices)):
                    idx = map_school_indices[k]
                    if not newly_out[idx]:
                        continue
                    mi = current_idx[k]
                    sp_id = state.species_id[idx]
                    off = sp_offsets[sp_id]
                    if mi < 0 or off < 0 or off + mi < len(flat_is_null) and flat_is_null[off + mi]:
                        n_null_map += 1
                n_failed = int(newly_out.sum()) - n_null_map
                if n_failed > 0:
                    warnings.warn(
                        f"Numba movement: {n_failed} schools could not be placed: their "
                        f"map has no cell above 0. Check movement maps.",
                        stacklevel=2,
                    )
            state = state.replace(cell_x=new_cx, cell_y=new_cy, is_out=new_out)
        else:
            # Python fallback (per-school scalar loop)
            new_cx = state.cell_x.copy()
            new_cy = state.cell_y.copy()
            new_out = state.is_out.copy()
            sal_w = _movement_salinity_weight(config, grid, step)
            sal_species = config.salinity_gate_species
            for i in np.where(uses_maps)[0]:
                sp_id = int(sp[i])
                if sp_id in map_sets:
                    x, y, out = _map_move_school(
                        int(state.age_dt[i]),
                        int(new_cx[i]),
                        int(new_cy[i]),
                        grid.ny,
                        grid.nx,
                        grid.ocean_mask,
                        map_sets[sp_id],
                        int(config.random_walk_range[sp_id]),
                        step,
                        _rng_for(sp_id),
                        salinity_weight_grid=(
                            sal_w
                            if (
                                sal_w is not None and sal_species is not None and sal_species[sp_id]
                            )
                            else None
                        ),
                    )
                    new_cx[i], new_cy[i], new_out[i] = x, y, out
            state = state.replace(cell_x=new_cx, cell_y=new_cy, is_out=new_out)

    # Gradient movement (OSMOSE 4.4.x GradientDistribution): a school with no map this step goes
    # out of the domain; otherwise it moves to a cell drawn with weight coef / N + (1 - coef) * p.
    uses_gradient = config.movement_is_gradient[sp]
    if uses_gradient.any() and map_sets is not None:
        assert config.movement_gradient_radius is not None
        assert config.movement_gradient_coef is not None
        new_cx = state.cell_x.copy()
        new_cy = state.cell_y.copy()
        new_out = state.is_out.copy()
        for i in np.flatnonzero(uses_gradient):
            sp_id = int(sp[i])
            current_map = map_sets[sp_id].get_map(int(state.age_dt[i]), step)
            if current_map is None:
                new_cx[i], new_cy[i], new_out[i] = -1, -1, True
                continue
            cells = gradient_candidates(
                int(new_cx[i]),
                int(new_cy[i]),
                current_map,
                grid.ocean_mask,
                int(config.movement_gradient_radius[sp_id]),
            )
            if not cells:
                raise RuntimeError(
                    f"gradient movement: the map of {config.species_names[sp_id]} at step {step} "
                    "has no ocean cell above 0 (Java fails on the same map)"
                )
            values = np.array([current_map[y, x] for y, x in cells], dtype=np.float64)
            w = gradient_weights(values, float(config.movement_gradient_coef[sp_id]))
            y, x = cells[gradient_draw(w, float(_rng_for(sp_id).random()))]
            new_cx[i], new_cy[i], new_out[i] = x, y, False
        state = state.replace(cell_x=new_cx, cell_y=new_cy, is_out=new_out)

    return state


if _HAS_NUMBA:

    @njit(cache=True)
    def _map_move_batch_numba(
        rng_seed,
        school_indices,
        current_map_idx,
        same_map,
        cell_x,
        cell_y,
        sp_ids,
        all_maps,
        all_max_proba,
        all_is_null,
        sp_map_offset,
        ocean_mask,
        walk_range,
        ny,
        nx,
        out_cx,
        out_cy,
        out_is_out,
        sal_w,
        gate_active,
        gate_species,
    ):
        """Numba-compiled batch map-based movement for all schools.

        Note: cell_x/cell_y and out_cx/out_cy may alias the same arrays.
        Safe because each school index is processed exactly once.
        """
        np.random.seed(rng_seed)
        n_cells = ny * nx
        total_maps = len(all_maps)
        for k in range(len(school_indices)):
            idx = school_indices[k]
            sp = sp_ids[idx]
            map_idx = current_map_idx[k]

            if map_idx < 0 or sp_map_offset[sp] < 0:
                out_cx[idx] = -1
                out_cy[idx] = -1
                out_is_out[idx] = True
                continue

            global_map_idx = sp_map_offset[sp] + map_idx

            if global_map_idx >= total_maps or all_is_null[global_map_idx]:
                out_cx[idx] = -1
                out_cy[idx] = -1
                out_is_out[idx] = True
                continue

            current_map = all_maps[global_map_idx]
            max_p = all_max_proba[global_map_idx]

            gated = gate_active and gate_species[sp]
            use_gate = gated
            wmax = 0.0
            if gated:
                # wmax = nan-skipping max of current_map*sal_w (mirrors the Python
                # path's nanmax normalizer). The isnan-only check (vs isfinite) is
                # safe ONLY because current_map is a presence/[0,1] map and
                # sal_w=clip(...,0,1), so the product is bounded and never +inf.
                # Revisit if a future field (e.g. real CMEMS 'so') can carry inf/
                # fill-value sentinels — then isnan-only would diverge from Python.
                for jj in range(ny):
                    for ii in range(nx):
                        v = current_map[jj, ii] * sal_w[jj, ii]
                        if not np.isnan(v) and v > wmax:
                            wmax = v
                if wmax <= 0.0:
                    use_gate = False  # all-zero guard: behave exactly ungated

            if not same_map[k] or cell_x[idx] < 0:
                placed = False
                for _ in range(MAX_PLACEMENT_TRIES):
                    flat_idx = np.random.randint(0, n_cells)
                    j = flat_idx // nx
                    i = flat_idx % nx
                    if use_gate:
                        proba = current_map[j, i] * sal_w[j, i]
                        if proba > 0 and not np.isnan(proba):  # noqa: SIM102 - guard order is deliberate: resolve index, then bounds-check
                            if proba >= np.random.random() * wmax:
                                out_cx[idx] = i
                                out_cy[idx] = j
                                out_is_out[idx] = False
                                placed = True
                                break
                    else:
                        proba = current_map[j, i]
                        if proba > 0 and not np.isnan(proba):  # noqa: SIM102 - guard order is deliberate: resolve index, then bounds-check
                            if max_p == 0.0 or proba >= np.random.random() * max_p:
                                out_cx[idx] = i
                                out_cy[idx] = j
                                out_is_out[idx] = False
                                placed = True
                                break
                if not placed:
                    # Every draw missed (a small map on a large grid): draw from the map directly.
                    # Only this path draws again, so a run whose placements all succeed keeps its
                    # random stream. A map with no placeable cell still sends the school out.
                    cell = _fallback_cell(
                        current_map,
                        sal_w,
                        use_gate,
                        (not use_gate) and max_p == 0.0,
                        np.random.random(),
                    )
                    if cell >= 0:
                        out_cx[idx] = cell % nx
                        out_cy[idx] = cell // nx
                        out_is_out[idx] = False
                    else:
                        out_cx[idx] = -1
                        out_cy[idx] = -1
                        out_is_out[idx] = True
                continue

            cx_k = cell_x[idx]
            cy_k = cell_y[idx]
            wr = walk_range[sp]
            y_lo = max(0, cy_k - wr)
            y_hi = min(ny, cy_k + wr + 1)
            x_lo = max(0, cx_k - wr)
            x_hi = min(nx, cx_k + wr + 1)

            n_accessible = 0
            W = 0.0
            for yi in range(y_lo, y_hi):
                for xi in range(x_lo, x_hi):
                    if (
                        ocean_mask[yi, xi]
                        and current_map[yi, xi] > 0
                        and not np.isnan(current_map[yi, xi])
                    ):
                        if use_gate:
                            wv = current_map[yi, xi] * sal_w[yi, xi]
                            if wv > 0 and not np.isnan(wv):
                                n_accessible += 1
                                W += wv
                        else:
                            n_accessible += 1

            if n_accessible == 0:
                out_cx[idx] = cx_k
                out_cy[idx] = cy_k
                out_is_out[idx] = False
                continue

            if use_gate:
                r = np.random.random() * W
                acc = 0.0
                sel_x = cx_k
                sel_y = cy_k
                found = False
                for yi in range(y_lo, y_hi):
                    for xi in range(x_lo, x_hi):
                        if (
                            ocean_mask[yi, xi]
                            and current_map[yi, xi] > 0
                            and not np.isnan(current_map[yi, xi])
                        ):
                            wv = current_map[yi, xi] * sal_w[yi, xi]
                            if wv > 0 and not np.isnan(wv):
                                acc += wv
                                sel_x = xi
                                sel_y = yi
                                if acc >= r:
                                    found = True
                                    break
                    if found:
                        break
                out_cx[idx] = sel_x
                out_cy[idx] = sel_y
                out_is_out[idx] = False
            else:
                target = np.random.randint(0, n_accessible)
                count = 0
                for yi in range(y_lo, y_hi):
                    for xi in range(x_lo, x_hi):
                        if (
                            ocean_mask[yi, xi]
                            and current_map[yi, xi] > 0
                            and not np.isnan(current_map[yi, xi])
                        ):
                            if count == target:
                                out_cx[idx] = xi
                                out_cy[idx] = yi
                                out_is_out[idx] = False
                            count += 1
                            if count > target:
                                break
                    if count > target:
                        break


def _precompute_map_indices(
    species_id: NDArray[np.int32],
    age_dt: NDArray[np.int32],
    uses_maps: NDArray[np.bool_],
    map_sets: dict[int, MovementMapSet],
    step: int,
) -> tuple[NDArray[np.int32], NDArray[np.bool_]]:
    """Pre-compute per-school map indices and same-map flags.

    Returns:
        current_idx: int32[n_map_schools] — current map index (-1 if out of range)
        same_map: bool[n_map_schools] — True if same map as previous step

    Vectorised per-species over `map_sets`. The reference loop
    implementation kept for cross-check tests is
    `_precompute_map_indices_loop`.

    Critical correctness: NumPy treats negative integer indices as
    wrap-around (e.g. `arr[-1, step]` returns the last row), so the
    `prev_age = age - 1` branch must pre-mask before indexing
    `ms.index_maps`. Schools with `age_dt == 0` would otherwise silently
    receive a wrong `prev_idx` instead of the -1 sentinel.
    """
    map_school_mask = np.where(uses_maps)[0]
    n = len(map_school_mask)
    current_idx = np.full(n, -1, dtype=np.int32)
    prev_idx = np.full(n, -1, dtype=np.int32)
    if n == 0:
        same_map = np.zeros(0, dtype=np.bool_)
        return current_idx, same_map

    sp_at_mask = species_id[map_school_mask]
    age_at_mask = age_dt[map_school_mask]
    prev_step = step - 1

    for sp, ms in map_sets.items():
        sel = sp_at_mask == sp
        if not sel.any():
            continue
        ages = age_at_mask[sel]
        prev_ages = ages - 1
        n_ages, n_steps = ms.index_maps.shape
        sel_idx = np.flatnonzero(sel)

        cur_in_bounds = (ages >= 0) & (ages < n_ages) & (0 <= step < n_steps)
        if cur_in_bounds.any():
            valid_ages = ages[cur_in_bounds]
            current_local = np.full(ages.shape, -1, dtype=np.int32)
            current_local[cur_in_bounds] = ms.index_maps[valid_ages, step]
            current_idx[sel_idx] = current_local

        prev_in_bounds = (prev_ages >= 0) & (prev_ages < n_ages) & (0 <= prev_step < n_steps)
        if prev_in_bounds.any():
            valid_prev_ages = prev_ages[prev_in_bounds]
            prev_local = np.full(ages.shape, -1, dtype=np.int32)
            prev_local[prev_in_bounds] = ms.index_maps[valid_prev_ages, prev_step]
            prev_idx[sel_idx] = prev_local

    same_map = (current_idx == prev_idx) & (age_dt[map_school_mask] > 0) & (step > 0)
    return current_idx, same_map


def _precompute_map_indices_loop(
    species_id: NDArray[np.int32],
    age_dt: NDArray[np.int32],
    uses_maps: NDArray[np.bool_],
    map_sets: dict[int, MovementMapSet],
    step: int,
) -> tuple[NDArray[np.int32], NDArray[np.bool_]]:
    """Reference loop implementation kept for cross-check tests.

    Behaviourally equivalent to `_precompute_map_indices`. NOT used in
    production — exists only so parity tests can call both
    implementations against the same inputs and assert element-wise
    equality.
    """
    map_school_mask = np.where(uses_maps)[0]
    n = len(map_school_mask)
    current_idx = np.full(n, -1, dtype=np.int32)
    prev_idx = np.full(n, -1, dtype=np.int32)

    for k, i in enumerate(map_school_mask):
        sp = int(species_id[i])
        age = int(age_dt[i])
        if sp not in map_sets:
            continue
        ms = map_sets[sp]
        if 0 <= age < ms.index_maps.shape[0] and 0 <= step < ms.index_maps.shape[1]:
            current_idx[k] = ms.index_maps[age, step]
        prev_age = age - 1
        prev_step = step - 1
        if 0 <= prev_age < ms.index_maps.shape[0] and 0 <= prev_step < ms.index_maps.shape[1]:
            prev_idx[k] = ms.index_maps[prev_age, prev_step]

    same_map = (current_idx == prev_idx) & (age_dt[map_school_mask] > 0) & (step > 0)
    return current_idx, same_map
