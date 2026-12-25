"""A school placed on a map is placed, however small the map is against the grid.

New placement draws cells uniformly over the whole grid and accepts one with the map's rule:
any positive cell of a presence map, a cell with probability value / max of a weighted map, and
value x salinity weight / its max under the salinity gate. Both Python paths stopped after
10,000 draws: the batch kernel sent the school out of the domain for the step and the per-school
path raised. A map of K positive cells on a grid of N cells fails that way with probability
about exp(-10,000 K / N): rare on most configurations, frequent when a stock lives on a few
cells. After the 10,000 draws the cell is now drawn directly from the same weights, so the
placement follows the map whatever its size, and a run in which no placement exhausted its
draws is unchanged (the extra draw is made only on that path).

Java 4.3.3 stops the whole run with an error at the same count (MapDistribution.java).
"""

from __future__ import annotations

import numpy as np
import pytest

from osmose.engine.grid import Grid
from osmose.engine.movement_maps import MovementMapSet
from osmose.engine.processes.movement import (
    _fallback_cell,
    _map_move_school,
    _placement_fallback_cell,
)

try:
    from osmose.engine.processes.movement import _map_move_batch_numba
except ImportError:  # pragma: no cover - numba absent
    _map_move_batch_numba = None

needs_numba = pytest.mark.skipif(_map_move_batch_numba is None, reason="Numba not available")


def _kernel(seed, prob_map, max_p, n, sal_w=None):
    """Place n unlocated schools of one species on prob_map with the batch kernel."""
    ny, nx = prob_map.shape
    cx = np.full(n, -1, np.int32)
    cy = np.full(n, -1, np.int32)
    out = np.zeros(n, np.bool_)
    gated = sal_w is not None
    _map_move_batch_numba(
        seed,
        np.arange(n, dtype=np.int32),
        np.zeros(n, np.int32),
        np.zeros(n, np.bool_),
        cx,
        cy,
        np.zeros(n, np.int32),
        prob_map.reshape(1, ny, nx).astype(np.float64),
        np.array([max_p]),
        np.array([False]),
        np.array([0], np.int32),
        np.ones((ny, nx), np.bool_),
        np.array([1], np.int32),
        ny,
        nx,
        cx,
        cy,
        out,
        sal_w if gated else np.zeros((1, 1)),
        gated,
        np.ones(1, np.bool_) if gated else np.zeros(1, np.bool_),
    )
    return cx, cy, out


def _map_set(tmp_path, values: np.ndarray) -> MovementMapSet:
    """A one-map set read from a CSV, as a configuration's map is read (north row first)."""
    path = tmp_path / "map.csv"
    rows = [";".join(f"{v:g}" for v in row) for row in values[::-1]]
    path.write_text("\n".join(rows) + "\n")
    ny, nx = values.shape
    cfg = {
        "movement.species.map0": "TestFish",
        "movement.initialage.map0": "0",
        "movement.lastage.map0": "3",
        "movement.file.map0": str(path),
        "movement.steps.map0": ";".join(str(i) for i in range(24)),
    }
    return MovementMapSet(
        config=cfg,
        species_name="TestFish",
        n_dt_per_year=24,
        n_years=1,
        lifespan_dt=72,
        ny=ny,
        nx=nx,
    )


def _python_place(tmp_path, values, n, seed, sal_w=None):
    ms = _map_set(tmp_path, values)
    ny, nx = values.shape
    grid = Grid.from_dimensions(ny=ny, nx=nx)
    rng = np.random.default_rng(seed)
    return [
        _map_move_school(
            10, -1, -1, ny, nx, grid.ocean_mask, ms, 1, 0, rng, salinity_weight_grid=sal_w
        )
        for _ in range(n)
    ]


# ------------------------------------------------------------------ the batch kernel


@needs_numba
def test_a_school_on_a_one_cell_map_of_a_large_grid_is_placed_on_that_cell():
    m = np.zeros((300, 300))
    m[123, 45] = 1.0  # presence map: max >= 1 is read with max_proba 0
    cx, cy, out = _kernel(7, m, 0.0, 40)
    assert not out.any(), f"{int(out.sum())} of 40 schools were sent out of the domain"
    assert set(zip(cx.tolist(), cy.tolist(), strict=True)) == {(45, 123)}


@needs_numba
def test_a_weighted_map_is_followed_by_its_weights_when_the_draws_run_out():
    m = np.zeros((300, 300))
    m[10, 10], m[200, 250] = 0.75, 0.25
    cx, cy, out = _kernel(11, m, 0.75, 6000)
    assert not out.any()
    share = float(np.mean((cx == 10) & (cy == 10)))
    assert share == pytest.approx(0.75, abs=0.03), share  # sigma 0.0056; uniform would give 0.5


@needs_numba
def test_a_presence_map_is_uniform_over_its_cells_whatever_their_values():
    m = np.zeros((300, 300))
    m[10, 10], m[200, 250] = 1.0, 5.0
    cx, cy, out = _kernel(13, m, 0.0, 6000)
    assert not out.any()
    share = float(np.mean((cx == 10) & (cy == 10)))
    assert share == pytest.approx(0.5, abs=0.03), share  # by value it would be 1/6


@needs_numba
def test_under_the_salinity_gate_the_draw_follows_map_times_weight():
    m = np.zeros((300, 300))
    m[10, 10], m[200, 250] = 1.0, 1.0
    sal_w = np.ones((300, 300))
    sal_w[10, 10], sal_w[200, 250] = 0.2, 0.8
    cx, cy, out = _kernel(17, m, 0.0, 6000, sal_w=sal_w)
    assert not out.any()
    share = float(np.mean((cx == 250) & (cy == 200)))
    assert share == pytest.approx(0.8, abs=0.03), share


@needs_numba
def test_a_map_with_no_positive_cell_still_sends_the_school_out():
    m = np.zeros((50, 50))
    m[3, 3] = -99.0
    cx, cy, out = _kernel(19, m, 0.0, 5)
    assert out.all() and (cx == -1).all() and (cy == -1).all()


@needs_numba
def test_a_placement_that_succeeds_draws_what_it_drew_before():
    """The guard of the bit-identity: master's kernel (8d0847d4) placed these 60 schools so."""
    ny, nx = 6, 7
    m = np.zeros((ny, nx))
    m[1, 2], m[3, 5], m[4, 1], m[5, 6] = 0.9, 0.3, 0.6, 0.1
    cx, cy, out = _kernel(1234, m, 0.9, 60)
    assert cx.tolist() == [5, 2, 6, 2, 6, 2, 1, 5, 2, 1, 5, 2, 1, 5, 2, 1, 2, 2, 2, 2, 1, 5, 2, 5, 2, 5, 1, 5, 2, 2, 5, 1, 6, 2, 2, 2, 1, 5, 2, 1, 2, 5, 2, 6, 1, 1, 1, 1, 1, 2, 2, 1, 2, 2, 2, 2, 1, 2, 2, 1]  # fmt: skip
    assert cy.tolist() == [3, 1, 5, 1, 5, 1, 4, 3, 1, 4, 3, 1, 4, 3, 1, 4, 1, 1, 1, 1, 4, 3, 1, 3, 1, 3, 4, 3, 1, 1, 3, 4, 5, 1, 1, 1, 4, 3, 1, 4, 1, 3, 1, 5, 4, 4, 4, 4, 4, 1, 1, 4, 1, 1, 1, 1, 4, 1, 1, 4]  # fmt: skip
    assert not out.any()


# ------------------------------------------------------------------ the per-school path


def test_the_per_school_path_places_a_school_on_a_one_cell_map_of_a_large_grid(tmp_path):
    values = np.zeros((300, 300))
    values[123, 45] = 1.0
    placed = _python_place(tmp_path, values, 40, seed=3)
    assert placed == [(45, 123, False)] * 40


def test_the_per_school_path_follows_a_weighted_map_when_the_draws_run_out(tmp_path):
    values = np.zeros((200, 200))
    values[10, 10], values[150, 180] = 0.75, 0.25
    placed = _python_place(tmp_path, values, 400, seed=5)
    assert all(not out for _, _, out in placed)
    share = float(np.mean([(x, y) == (10, 10) for x, y, _ in placed]))
    assert share == pytest.approx(0.75, abs=0.09), share  # sigma 0.022; uniform would give 0.5


def test_the_per_school_path_is_uniform_on_a_presence_map(tmp_path):
    values = np.zeros((200, 200))
    values[10, 10], values[150, 180] = 1.0, 5.0
    placed = _python_place(tmp_path, values, 400, seed=9)
    share = float(np.mean([(x, y) == (10, 10) for x, y, _ in placed]))
    assert share == pytest.approx(0.5, abs=0.09), share  # by value it would be 1/6


def test_the_per_school_path_follows_map_times_weight_under_the_gate(tmp_path):
    values = np.zeros((200, 200))
    values[10, 10], values[150, 180] = 1.0, 1.0
    sal_w = np.ones((200, 200))
    sal_w[10, 10], sal_w[150, 180] = 0.2, 0.8
    placed = _python_place(tmp_path, values, 400, seed=21, sal_w=sal_w)
    share = float(np.mean([(x, y) == (180, 150) for x, y, _ in placed]))
    assert share == pytest.approx(0.8, abs=0.09), share


def test_the_per_school_path_still_refuses_a_map_with_no_positive_cell(tmp_path):
    values = np.full((40, 40), -99.0)
    values[5, 5] = 0.0
    values[6, 6] = 0.5  # read as weighted; then the only positive cell is removed below
    ms = _map_set(tmp_path, values)
    ms.maps[0][6, 6] = 0.0
    grid = Grid.from_dimensions(ny=40, nx=40)
    with pytest.raises(RuntimeError, match="no cell"):
        _map_move_school(10, -1, -1, 40, 40, grid.ocean_mask, ms, 1, 0, np.random.default_rng(1))


# ------------------------------------------------------------------ the helper, cell by cell
# The same table as the C# engine's MovementTests.FallbackCell_* (Movement.FallbackCell), so the
# two engines' direct draws agree cell for cell. A 3 x 4 map, row-major: placeable cells 3 (1.0),
# 7 (5.0) and 11 (0.2); -99, NaN and 0 are not.
_MAP = np.array([0, 0, 0, 1.0, 0, -99.0, np.nan, 5.0, 0, 0, 0, 0.2]).reshape(3, 4)
_GATE = np.array([1, 1, 1, 0.5, 1, 1, 1, 0.0, 1, 1, 1, 1.0]).reshape(3, 4)
_NONE = np.zeros((1, 1))
_CASES = [
    # (sal_w, use_gate, presence, u, expected flat cell)
    (_NONE, False, True, 0.0, 3),  # presence: the floor(u * 3)-th placeable cell
    (_NONE, False, True, 0.34, 7),
    (_NONE, False, True, 0.67, 11),
    (_NONE, False, True, 0.9999, 11),
    (_NONE, False, False, 0.0, 3),  # weighted: first running total above u * 6.2
    (_NONE, False, False, 0.1, 3),
    (_NONE, False, False, 0.2, 7),
    (_NONE, False, False, 0.97, 11),
    (_GATE, True, False, 0.5, 3),  # gated: products 0.5, 0 (not placeable), 0.2
    (_GATE, True, False, 0.8, 11),
]


@pytest.mark.parametrize("helper", [_placement_fallback_cell, _fallback_cell])
@pytest.mark.parametrize(("sal_w", "use_gate", "presence", "u", "expected"), _CASES)
def test_the_direct_draw_picks_the_same_cell_as_the_csharp_engine(
    helper, sal_w, use_gate, presence, u, expected
):
    assert helper(_MAP, sal_w, use_gate, presence, u) == expected


@pytest.mark.parametrize("helper", [_placement_fallback_cell, _fallback_cell])
def test_the_direct_draw_is_minus_one_without_a_placeable_cell(helper):
    none = np.array([[0, -99.0, np.nan, 0]])
    assert helper(none, _NONE, False, True, 0.5) == -1
    assert helper(none, _NONE, False, False, 0.5) == -1
