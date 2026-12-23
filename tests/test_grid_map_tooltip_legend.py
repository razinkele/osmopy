"""Domain map: what the cursor shows on a cell, and what the legend says about an overlay's colours.

Both were wrong up to v1.63.0. The tooltip template asked for ``properties.row`` on cells that
carry no ``properties``, so every cell read "Cell (, ) — ". And a map coloured by value had one
flat legend swatch, in a legend at the bottom of a map taller than the window.

The two rules tested here:

* every field the page's tooltip template names exists on every cell the page draws;
* every drawn overlay cell has the colour of the legend row whose label includes its value.
"""

from __future__ import annotations

import html
import inspect
import json
import math
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from ui.pages import grid_map_layers as gml
from ui.pages.grid_common import position_tip
from ui.pages.grid_helpers import build_grid_layers, build_netcdf_grid_layers
from ui.pages.grid_movement import build_movement_cache
from ui.pages.grid_overlays import load_csv_overlay, load_netcdf_overlay

# A 4 x 3 regular grid: 54-57 N, 10-14 E, one-degree cells.
UL_LAT, UL_LON, LR_LAT, LR_LON, NX, NY = 57.0, 10.0, 54.0, 14.0, 4, 3
GRID = (UL_LAT, UL_LON, LR_LAT, LR_LON, NX, NY)
CENTRES = [(lon, lat) for lat in (56.5, 55.5, 54.5) for lon in (10.5, 11.5, 12.5, 13.5)]

# A movement map as OSMOSE stores it: -99 outside the sea, 0 where the fish is absent.
LAGOON_MAP = "-99;0.05;0.05;0\n0.05;0.8;0.05;0\n0;0;0.05;-99\n"

EEC = Path(__file__).parent.parent / "data" / "eec_full"

_PLACEHOLDER = re.compile(r"\{([\w-]+(?:\.[\w-]+)*)\}")


def _page_tooltip_template() -> str:
    """The tooltip template of the Domain page's map, read from the page as it is rendered."""
    from ui.pages.grid import grid_ui

    found = re.search(r'data-tooltip="([^"]*)"', str(grid_ui()))
    assert found, "the Domain map no longer renders a data-tooltip attribute"
    return json.loads(html.unescape(found.group(1)))["html"]


def _lookup(cell: dict, path: str):
    """shiny_deckgl's hover rule: read ``object.properties`` if there is one, else the object."""
    value = cell.get("properties") or cell
    for key in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _render(template: str, cell: dict) -> str:
    def field(match: re.Match) -> str:
        value = _lookup(cell, match.group(1))
        return "" if value is None else str(value)

    return _PLACEHOLDER.sub(field, template)


def _nc_grid():
    lat1 = np.array([54.5, 55.5, 56.5])
    lon1 = np.array([10.5, 11.5, 12.5, 13.5])
    lon, lat = np.meshgrid(lon1, lat1)
    mask = np.ones((NY, NX))
    mask[0, 0] = 0
    return lat, lon, mask


def _csv_map(tmp_path, text: str = LAGOON_MAP, name: str = "lagoon_summer.csv"):
    path = tmp_path / name
    path.write_text(text)
    return path


def _nc_overlay(tmp_path, frames: np.ndarray, shift: float = 0.0, name: str = "ltl.nc"):
    """A forcing file on the 4 x 3 grid, stored SOUTH-first (the regular grid counts north-first).

    ``shift`` moves every cell centre by that many degrees, off the grid's own cells.
    """
    path = tmp_path / name
    lat = [54.5 + shift, 55.5 + shift, 56.5 + shift]
    lon = [10.5 + shift, 11.5 + shift, 12.5 + shift, 13.5 + shift]
    xr.Dataset(
        {"phyto": (("time", "lat", "lon"), frames)}, coords={"lat": lat, "lon": lon}
    ).to_netcdf(path)
    return path


def _square(lon: float, lat: float, value: float = 1.0, side: float = 1.0) -> dict:
    """An overlay cell as the NetCDF loader makes one: a position to show, no row or column."""
    h = side / 2
    return {
        "polygon": [[lon - h, lat + h], [lon + h, lat + h], [lon + h, lat - h], [lon - h, lat - h]],
        "value": value,
        "fill": [0, 0, 0, 0],
        "tip": position_tip(lat, lon, value),
    }


def _valued(values) -> list[dict]:
    """Overlay cells holding ``values``, one after another along a line."""
    return [_square(float(i), 0.0, float(v)) for i, v in enumerate(values)]


def _data(layers: list[dict], prefix: str) -> list[dict]:
    return [cell for layer in layers if layer["id"].startswith(prefix) for cell in layer["data"]]


def _drawn_cells(tmp_path) -> dict[str, list[dict]]:
    """Every kind of cell the Domain map can put under the cursor, from the page's own builders."""
    mask = np.ones((NY, NX))
    mask[2, 3] = -1
    regular = build_grid_layers(*GRID, False, mask)
    lat, lon, nc_mask = _nc_grid()
    netcdf, _view = build_netcdf_grid_layers(lat, lon, nc_mask, False)

    csv_layer, _ = gml.overlay_layer(load_csv_overlay(_csv_map(tmp_path), *GRID), "Lagoon Summer")
    frames = np.arange(24, dtype=float).reshape(2, NY, NX) + 1.0
    on_grid = load_netcdf_overlay(_nc_overlay(tmp_path, frames), var_name="phyto", time_step=1)
    nc_layer, _ = gml.overlay_layer(gml.name_by_grid_cell(on_grid, regular), "Phyto")
    shifted = _nc_overlay(tmp_path, frames, shift=0.1, name="shifted.nc")
    off_grid = load_netcdf_overlay(shifted, var_name="phyto", time_step=1)
    off_layer, _ = gml.overlay_layer(gml.name_by_grid_cell(off_grid, regular), "Phyto")

    cfg = {
        "movement.species.map0": "pikeperch",
        "movement.file.map0": "lagoon_summer.csv",
        "movement.steps.map0": "0;1;2",
    }
    cache = build_movement_cache(cfg, tmp_path, GRID, species="pikeperch")
    moving, _ = gml.movement_layers(cache, frozenset(cache))

    kinds = {
        "regular ocean": _data(regular, "grid-ocean"),
        "regular land": _data(regular, "grid-land"),
        "netcdf ocean": _data(netcdf, "grid-ocean"),
        "netcdf land": _data(netcdf, "grid-land"),
        "csv overlay": csv_layer["data"],
        "netcdf overlay": nc_layer["data"],
        "netcdf overlay off the grid": off_layer["data"],
        "movement": _data(moving, "movement-"),
    }
    for kind, cells in kinds.items():
        assert cells, f"the fixture drew no {kind} cell"
    return kinds


# ---------------------------------------------------------------------------
# Tooltip
# ---------------------------------------------------------------------------


def test_every_tooltip_field_exists_on_every_kind_of_cell(tmp_path):
    template = _page_tooltip_template()
    fields = _PLACEHOLDER.findall(template)
    assert fields, f"the tooltip template names no cell field: {template!r}"
    for kind, cells in _drawn_cells(tmp_path).items():
        for cell in cells:
            for path in fields:
                value = _lookup(cell, path)
                assert value not in (None, ""), (
                    f"{kind} cell has nothing for {{{path}}}: {_render(template, cell)!r}"
                )


def test_the_tooltip_names_the_cell_and_what_it_holds(tmp_path):
    template = _page_tooltip_template()
    kinds = _drawn_cells(tmp_path)
    ocean = next(c for c in kinds["regular ocean"] if (c["row"], c["col"]) == (1, 2))
    land = kinds["regular land"][0]
    assert _render(template, ocean) == "Cell (1, 2) \u2014 ocean"
    assert _render(template, land) == "Cell (2, 3) \u2014 land"
    high = max(kinds["csv overlay"], key=lambda c: c["value"])
    assert _render(template, high) == f"Cell ({high['row']}, {high['col']}) \u2014 value 0.8"
    moving = max(kinds["movement"], key=lambda c: c["value"])
    assert _render(template, moving).endswith("\u2014 value 0.8")
    # The file's last row is the northernmost: grid row 0, whatever the file calls it.
    forcing = max(kinds["netcdf overlay"], key=lambda c: c["value"])
    assert _render(template, forcing) == "Cell (0, 3) \u2014 value 24"


def _centre(cell: dict) -> tuple[float, float]:
    lons = [p[0] for p in cell["polygon"][:4]]
    lats = [p[1] for p in cell["polygon"][:4]]
    return round(sum(lons) / 4, 6), round(sum(lats) / 4, 6)


@pytest.mark.parametrize("grid_kind", ["regular", "netcdf"])
@pytest.mark.parametrize("overlay_kind", ["csv", "netcdf"])
def test_an_overlay_cell_shows_the_row_and_column_of_the_grid_cell_under_it(
    tmp_path, grid_kind, overlay_kind
):
    nc = _nc_grid() if grid_kind == "netcdf" else None
    if nc is None:
        layers = build_grid_layers(*GRID, False, None)
    else:
        layers, _view = build_netcdf_grid_layers(*nc, False)
    if overlay_kind == "csv":
        overlay = load_csv_overlay(_csv_map(tmp_path), *GRID, nc_data=nc)
    else:
        # Stored south-first: on the regular grid, the file's row 0 is the grid's last row.
        frames = np.arange(12, dtype=float).reshape(1, NY, NX) + 1.0
        loaded = load_netcdf_overlay(_nc_overlay(tmp_path, frames), var_name="phyto", time_step=0)
        overlay = gml.name_by_grid_cell(loaded, layers)
    grid_cells = _data(layers, "grid-ocean") + _data(layers, "grid-land")
    where = {_centre(c): (c["row"], c["col"]) for c in grid_cells}
    assert overlay
    for cell in overlay:
        row, col = where[_centre(cell)]
        assert (cell["row"], cell["col"]) == (row, col)
        assert cell["tip"] == f"Cell ({row}, {col}) \u2014 value {cell['value']:.4g}"


def test_a_netcdf_cell_that_lies_on_no_grid_cell_gives_its_position_instead(tmp_path):
    # A file on another lattice (the Bay of Biscay demo's plankton file is one) has no grid
    # cell to be named by: a row and column there would be the file's, and read as the grid's.
    regular = build_grid_layers(*GRID, False, None)
    frames = np.arange(12, dtype=float).reshape(1, NY, NX) + 1.0
    loaded = load_netcdf_overlay(_nc_overlay(tmp_path, frames, shift=0.1), var_name="phyto")
    cells = gml.name_by_grid_cell(loaded, regular)
    assert len(cells) == NY * NX
    assert all("row" not in cell and "col" not in cell for cell in cells)
    first = min(cells, key=lambda c: c["value"])
    assert first["tip"] == "54.60\u00b0N, 10.60\u00b0E \u2014 value 1"


def test_a_file_whose_coordinates_are_a_little_off_is_still_named_by_grid_cells(tmp_path):
    # Coordinates rounded when the file was written: 2 % of a cell off here.
    regular = build_grid_layers(*GRID, False, None)
    frames = np.arange(12, dtype=float).reshape(1, NY, NX) + 1.0
    loaded = load_netcdf_overlay(_nc_overlay(tmp_path, frames, shift=0.02), var_name="phyto")
    cells = gml.name_by_grid_cell(loaded, regular)
    assert len(cells) == NY * NX
    assert all("row" in cell and cell["tip"].startswith("Cell (") for cell in cells)


def test_an_overlay_is_named_by_grid_cells_as_a_whole_or_not_at_all():
    # One cell off the grid's cells means the file is on another lattice: naming the cells that
    # happen to coincide would show two kinds of tooltip on one layer.
    regular = build_grid_layers(*GRID, False, None)
    cells = [_square(lon, lat) for lon, lat in CENTRES]
    cells[5] = _square(11.9, 55.5)
    named = gml.name_by_grid_cell(cells, regular)
    assert [cell["tip"] for cell in named] == [cell["tip"] for cell in cells]
    assert all("row" not in cell for cell in named)


def test_overlay_cells_beyond_the_grid_keep_their_position_and_the_rest_are_named():
    regular = build_grid_layers(*GRID, False, None)
    beyond = _square(14.5, 55.5)
    named = gml.name_by_grid_cell([*(_square(lon, lat) for lon, lat in CENTRES), beyond], regular)
    assert all(cell["tip"].startswith("Cell (") for cell in named[:-1])
    assert named[-1] == beyond


def test_a_coarser_cell_is_not_named_after_one_of_the_grid_cells_it_covers():
    regular = build_grid_layers(*GRID, False, None)
    coarse = _square(11.5, 55.5, value=5.0, side=3.0)
    assert gml.name_by_grid_cell([coarse], regular) == [coarse]


@pytest.mark.parametrize("side", ["grid", "overlay"])
def test_a_cell_without_coordinates_does_not_stop_the_map(side):
    # The map effect does not catch errors here: one raised would end the session.
    nowhere = [[math.nan, math.nan]] * 4
    regular = build_grid_layers(*GRID, False, None)
    cells = [_square(lon, lat) for lon, lat in CENTRES]
    if side == "grid":
        regular = [dict(layer) for layer in regular]
        for layer in regular:
            if layer["id"] == "grid-ocean":
                layer["data"] = [{**layer["data"][0], "polygon": nowhere}, *layer["data"][1:]]
    else:
        cells[0] = {**cells[0], "polygon": nowhere}
    named = gml.name_by_grid_cell(cells, regular)
    assert len(named) == len(cells)
    assert all(cell["tip"] for cell in named)
    if side == "overlay":
        assert named[0] == cells[0]
        assert all(cell["tip"].startswith("Cell (") for cell in named[1:])


def test_a_position_is_written_with_its_hemispheres():
    assert position_tip(-33.5, -70.25, 2.0) == "33.50\u00b0S, 70.25\u00b0W \u2014 value 2"
    assert position_tip(0.0, 0.0, 0.125) == "0.00\u00b0N, 0.00\u00b0E \u2014 value 0.125"


# ---------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------


def _bounds(label: str) -> tuple[float, float]:
    """The values a legend row says it stands for, read from its label."""
    if label.startswith("< "):
        return -math.inf, float(label[2:])
    if label.startswith("\u2265 "):
        return float(label[2:]), math.inf
    if " \u2013 " in label:
        lo, hi = label.split(" \u2013 ")
        return float(lo), float(hi)
    return float(label), float(label)


def _says(label: str, value: float) -> bool:
    """Whether the row's label includes the value (labels are rounded: allow for that)."""
    lo, hi = _bounds(label)
    return (value >= lo or math.isclose(value, lo, rel_tol=1e-3)) and (
        value <= hi or math.isclose(value, hi, rel_tol=1e-3)
    )


def _fills(layer: dict) -> set[tuple]:
    return {tuple(cell["fill"]) for cell in layer["data"]}


def _labels(entries: list[dict]) -> list[str]:
    return [row["label"] for row in entries[1:]]


def _assert_the_legend_explains_the_map(layer: dict, entries: list[dict]) -> None:
    """Every drawn cell has the colour of exactly one legend row, whose label includes its value."""
    rows = entries[1:]
    assert rows, "the overlay has no colour classes in the legend"
    colours = [tuple(row["color"]) for row in rows]
    assert len(set(colours)) == len(colours), f"two legend rows share a colour: {rows}"
    labels = _labels(entries)
    assert len(set(labels)) == len(labels), f"two legend rows share a label: {labels}"
    label_of = dict(zip(colours, labels, strict=True))
    for cell in layer["data"]:
        label = label_of.get(tuple(cell["fill"][:3]))
        assert label is not None, f"a cell holding {cell['value']} has a colour not in the legend"
        assert _says(label, cell["value"]), (
            f"a cell holding {cell['value']} has the colour of the row {label!r}"
        )


def test_a_map_with_few_values_gets_one_legend_row_per_value(tmp_path):
    cells = load_csv_overlay(_csv_map(tmp_path), *GRID)
    layer, entries = gml.overlay_layer(cells, "Lagoon Summer")
    assert _labels(entries) == ["0.05", "0.8"]
    # The one cell at 0.8 is not folded into the 0.05 cells (tied quantile edges would do that).
    assert len(_fills(layer)) == 2
    _assert_the_legend_explains_the_map(layer, entries)


def test_the_overlay_legend_has_one_switch_for_the_layer_and_none_for_its_classes(tmp_path):
    layer, entries = gml.overlay_layer(load_csv_overlay(_csv_map(tmp_path), *GRID), "Lagoon Summer")
    head, rows = entries[0], entries[1:]
    assert layer["id"] == "grid-overlay"
    assert layer["getFillColor"] == "@@=d.fill"
    assert layer["pickable"] is True
    assert head["layer_id"] == "grid-overlay"
    assert head["label"] == "Lagoon Summer"
    # A row with a layer_id gets a checkbox that hides the WHOLE layer: only the head may have one.
    assert all("layer_id" not in row for row in rows)
    assert all(row["shape"] == "rect" for row in rows)


def test_a_map_with_many_values_is_binned_and_the_legend_gives_each_bin_its_range(tmp_path):
    values = np.round(np.linspace(0.01, 0.99, 12), 4).reshape(NY, NX)
    text = "\n".join(";".join(str(v) for v in row) for row in values) + "\n"
    layer, entries = gml.overlay_layer(
        load_csv_overlay(_csv_map(tmp_path, text, "many.csv"), *GRID), "Many"
    )
    labels = _labels(entries)
    assert 2 <= len(labels) <= 7
    assert labels[0].startswith("< ") and labels[-1].startswith("\u2265 ")
    # The classes leave no gap: each one starts where the one before it ends.
    ends = [_bounds(label) for label in labels]
    assert all(before[1] == after[0] for before, after in pairwise(ends))
    assert len(_fills(layer)) == len(labels)
    _assert_the_legend_explains_the_map(layer, entries)


def test_a_constant_map_has_one_class_named_by_its_value(tmp_path):
    cells = load_csv_overlay(_csv_map(tmp_path, "1;1;0;0\n1;1;0;0\n0;0;0;0\n", "flat.csv"), *GRID)
    layer, entries = gml.overlay_layer(cells, "Presence")
    assert _labels(entries) == ["1"]
    _assert_the_legend_explains_the_map(layer, entries)


def test_a_value_held_by_most_cells_does_not_flatten_the_rest_into_its_colour():
    # 200 cells at a background level and nine others: plain quantile edges all tie at 0.05.
    layer, entries = gml.overlay_layer(_valued([0.05] * 200 + list(np.linspace(0.1, 0.9, 9))), "T")
    assert len(_fills(layer)) >= 5
    _assert_the_legend_explains_the_map(layer, entries)


@pytest.mark.parametrize(
    "values",
    [[1.00001, 1.00002], np.linspace(34.90, 34.97, 50), [1000.0, 1000.5, 1001.0]],
    ids=["two near values", "narrow salinity range", "large near values"],
)
def test_no_two_legend_rows_read_the_same(values):
    layer, entries = gml.overlay_layer(_valued(values), "S")
    labels = _labels(entries)
    assert len(labels) > 1
    assert len(set(labels)) == len(labels), labels
    _assert_the_legend_explains_the_map(layer, entries)


@pytest.mark.parametrize("values", [np.arange(7.0) * 10.0 + 5.0, np.linspace(0.5, 69.5, 40)])
def test_no_two_classes_of_a_legend_look_alike(values):
    # shiny_deckgl's viridis ends in two yellows 18 RGB units apart: with seven classes the top
    # two could not be told apart on the map or in the legend.
    _layer, entries = gml.overlay_layer(_valued(values), "V")
    colours = np.array([row["color"] for row in entries[1:]], dtype=float)
    assert len(colours) == 7
    apart = np.linalg.norm(colours[:, None, :] - colours[None, :, :], axis=-1)
    closest = apart[~np.eye(len(colours), dtype=bool)].min()
    assert closest >= 40, f"two legend classes are {closest:.0f} RGB units apart"


def test_a_cell_holding_infinity_is_drawn_and_one_holding_nothing_is_not():
    # The map effect does not catch errors here: one raised would end the session.
    layer, entries = gml.overlay_layer(_valued([1.0, 2.0, math.inf, math.nan]), "X")
    assert sorted(cell["value"] for cell in layer["data"]) == [1.0, 2.0, math.inf]
    _assert_the_legend_explains_the_map(layer, entries)
    many = [*np.linspace(0.0, 1.0, 30), math.inf, -math.inf, math.nan]
    layer, entries = gml.overlay_layer(_valued(many), "X")
    assert len(layer["data"]) == 32
    _assert_the_legend_explains_the_map(layer, entries)
    empty, rows = gml.overlay_layer(_valued([math.nan]), "X")
    assert empty["data"] == [] and rows[0]["label"] == "X"


# --- a NetCDF variable: one set of classes for all its time steps ---


def _seasonal(tmp_path, name: str = "seasonal.nc"):
    """A variable whose second time step is forty times the first, as a bloom is to winter."""
    calm = np.random.default_rng(1).uniform(0.8, 8.0, (NY, NX))
    return _nc_overlay(tmp_path, np.stack([calm, calm * 40.0]), name=name)


def test_a_netcdf_variable_shows_several_colours_on_an_ordinary_step_of_a_seasonal_field(tmp_path):
    # Equal-width classes over the variable's whole range put every winter cell in the first.
    from ui.pages.grid_overlays import nc_overlay_classes

    path = _seasonal(tmp_path)
    classes = nc_overlay_classes(path, "phyto")
    rows = None
    for step in (0, 1):
        cells = load_netcdf_overlay(path, var_name="phyto", time_step=step)
        layer, entries = gml.overlay_layer(cells, "Phyto", classes)
        assert len(_fills(layer)) >= 3, f"time step {step} is drawn in {len(_fills(layer))} colours"
        _assert_the_legend_explains_the_map(layer, entries)
        # One legend for the variable: a value keeps its colour from one step to the next.
        assert rows in (None, entries[1:])
        rows = entries[1:]


def test_a_netcdf_overlay_keeps_a_values_colour_from_one_time_step_to_the_next(tmp_path):
    from ui.pages.grid_overlays import nc_overlay_classes

    frames = np.stack([np.full((NY, NX), 2.0), np.linspace(1.0, 24.0, NY * NX).reshape(NY, NX)])
    frames[1, 0, 0] = 2.0
    path = _nc_overlay(tmp_path, frames)
    classes = nc_overlay_classes(path, "phyto")
    colour_of_2 = set()
    for step in (0, 1):
        cells = load_netcdf_overlay(path, var_name="phyto", time_step=step)
        layer, entries = gml.overlay_layer(cells, "Phyto", classes)
        _assert_the_legend_explains_the_map(layer, entries)
        colour_of_2 |= {tuple(c["fill"]) for c in layer["data"] if c["value"] == 2.0}
    assert len(colour_of_2) == 1


def test_no_legend_row_of_a_netcdf_variable_is_spent_on_values_the_map_never_draws(tmp_path):
    # Land cells hold numbers too (here large ones); the mask keeps them off the map, so they
    # must not take up the classes either.
    from ui.pages.grid_overlays import nc_overlay_classes

    rng = np.random.default_rng(2)
    frames = rng.uniform(1000.0, 9000.0, (12, NY, NX))
    ocean = np.zeros((NY, NX), dtype=bool)
    ocean[1, :] = True
    frames[:, ocean] = rng.uniform(0.0, 1.0, (12, NX))
    path = _nc_overlay(tmp_path, frames)
    classes = nc_overlay_classes(path, "phyto", ocean)
    drawn, rows = set(), []
    for step in range(12):
        cells = load_netcdf_overlay(path, var_name="phyto", time_step=step, ocean_mask=ocean)
        layer, entries = gml.overlay_layer(cells, "Phyto", classes)
        _assert_the_legend_explains_the_map(layer, entries)
        drawn |= {tuple(cell["fill"][:3]) for cell in layer["data"]}
        rows = entries[1:]
    assert len(rows) == 7
    assert drawn == {tuple(row["color"]) for row in rows}


def test_a_constant_netcdf_variable_has_one_class_named_by_its_value(tmp_path):
    from ui.pages.grid_overlays import nc_overlay_classes

    path = _nc_overlay(tmp_path, np.full((3, NY, NX), 200.0))
    cells = load_netcdf_overlay(path, var_name="phyto", time_step=2)
    layer, entries = gml.overlay_layer(cells, "Benthos", nc_overlay_classes(path, "phyto"))
    assert _labels(entries) == ["200"]
    assert len(layer["data"]) == NY * NX
    _assert_the_legend_explains_the_map(layer, entries)


def test_a_netcdf_frame_holding_infinity_does_not_stop_the_map(tmp_path):
    from ui.pages.grid_overlays import nc_overlay_classes

    frames = np.linspace(1.0, 24.0, 2 * NY * NX).reshape(2, NY, NX)
    frames[0, 0, 0] = math.inf
    frames[0, 0, 1] = math.nan
    path = _nc_overlay(tmp_path, frames)
    cells = load_netcdf_overlay(path, var_name="phyto", time_step=0)
    layer, entries = gml.overlay_layer(cells, "Phyto", nc_overlay_classes(path, "phyto"))
    assert len(layer["data"]) == NY * NX - 1
    _assert_the_legend_explains_the_map(layer, entries)


def test_a_netcdf_variables_classes_are_worked_out_once_not_on_every_time_step(tmp_path):
    from ui.pages.grid_overlays import nc_overlay_classes

    path = _seasonal(tmp_path)
    ocean = np.ones((NY, NX), dtype=bool)
    first = nc_overlay_classes(path, "phyto", ocean)
    assert first and nc_overlay_classes(path, "phyto", ocean.copy()) is first


def test_a_file_that_could_not_be_read_is_read_again_the_next_time(tmp_path):
    # A failed read must not be remembered: the variable would have no classes for the rest of
    # the session, and each time step would be drawn with classes of its own.
    from ui.pages.grid_overlays import nc_overlay_classes

    path = tmp_path / "late.nc"
    assert nc_overlay_classes(path, "phyto") == ()
    _seasonal(tmp_path, name="late.nc")
    assert len(nc_overlay_classes(path, "phyto")) == 7


def test_a_value_only_one_time_step_holds_has_its_class_on_every_step(tmp_path):
    # A long file of a few values. Classes taken from some of the steps miss a value that only
    # another step holds; that step is then drawn with classes of its own, where a value it
    # shares with the rest (here 2) has another colour.
    from ui.pages.grid_overlays import nc_overlay_classes

    frames = np.ones((25, NY, NX))
    frames[:, 0, :] = 2.0
    frames[23, 1, :] = 3.0
    path = _nc_overlay(tmp_path, frames)
    classes = nc_overlay_classes(path, "phyto")
    colour_of_2 = set()
    for step in (0, 23):
        cells = load_netcdf_overlay(path, var_name="phyto", time_step=step)
        layer, entries = gml.overlay_layer(cells, "Phyto", classes)
        assert _labels(entries) == ["1", "2", "3"], f"time step {step}"
        _assert_the_legend_explains_the_map(layer, entries)
        colour_of_2 |= {tuple(c["fill"]) for c in layer["data"] if c["value"] == 2.0}
    assert len(colour_of_2) == 1


def test_values_the_given_classes_do_not_hold_get_classes_of_their_own():
    from ui.pages.grid_classes import value_classes

    # One class per value, and a time step with a value that is not among them.
    layer, entries = gml.overlay_layer(_valued([1.0, 3.0]), "X", value_classes([1.0, 2.0]))
    assert _labels(entries) == ["1", "3"]
    _assert_the_legend_explains_the_map(layer, entries)
    # Binned classes are open at both ends, so they hold a value outside the ones they came from.
    binned = value_classes(np.linspace(0.0, 1.0, 50))
    layer, entries = gml.overlay_layer(_valued([-3.0, 0.5, 5.0]), "X", binned)
    assert _labels(entries) == [c.label for c in binned]
    assert len(_fills(layer)) == 3
    _assert_the_legend_explains_the_map(layer, entries)


@pytest.mark.parametrize("variable", ["Dinoflagellates", "Diatoms", "Microzoo", "Mesozoo"])
@pytest.mark.parametrize("step", [0, 23])
def test_the_eec_plankton_fields_show_several_colours_on_any_time_step(variable, step):
    # The shipped file where the defect showed: a spring bloom sets the variable's range, and
    # equal-width classes over it drew every other step in one colour (two at most).
    from ui.pages.grid_overlays import nc_overlay_classes

    with xr.open_dataset(EEC / "eec_grid-mask.nc") as ds:
        lat, lon, ocean = ds["lat"].values, ds["lon"].values, ds["mask"].values > 0
    ltl = EEC / "eec_ltlbiomassTons.nc"
    cells = load_netcdf_overlay(ltl, lat, lon, var_name=variable, time_step=step, ocean_mask=ocean)
    layer, entries = gml.overlay_layer(cells, variable, nc_overlay_classes(ltl, variable, ocean))
    assert len(layer["data"]) == int(ocean.sum())
    assert len(_fills(layer)) >= 3, f"drawn in {len(_fills(layer))} colour(s)"
    _assert_the_legend_explains_the_map(layer, entries)


def test_the_page_builds_its_overlay_and_legend_through_these_functions():
    # What the page does with them is checked in a browser (test_e2e_grid_tooltip_legend.py), in
    # CI's browser-tests job, which is advisory and runs only on PRs that touch the app. This
    # test runs with the unit suite on every PR, and only holds that the page still calls them.
    from ui.pages.grid import grid_server

    source = inspect.getsource(grid_server)
    for call in ("nc_overlay_classes(", "name_by_grid_cell(", "overlay_layer(", "map_widgets("):
        assert call in source, f"the Domain page no longer calls {call[:-1]}"


def test_the_legend_sits_at_the_top_of_the_map():
    # The map is as tall as the settings card beside it, which is taller than the window: a
    # legend at the bottom is below the fold (11 px of it showed in a 1366 x 768 window).
    view = {"latitude": 55.0, "longitude": 12.0, "zoom": 5}
    widgets = gml.map_widgets(view, [{"layer_id": "grid-ocean", "label": "Ocean Cells"}])
    legends = [w for w in widgets if w.get("@@widgetClass") == "_DeckLayerLegendWidget"]
    assert len(legends) == 1
    assert legends[0]["placement"] == "top-left"
    assert legends[0]["showCheckbox"] is True
    assert legends[0]["title"] == "Layers"
    assert not [
        w for w in gml.map_widgets(view, []) if w.get("@@widgetClass") == "_DeckLayerLegendWidget"
    ]
