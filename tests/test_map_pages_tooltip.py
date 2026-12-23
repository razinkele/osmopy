"""What the cursor shows on a cell of Spatial Results, Map Viewer and Map Builder; their viridis.

Up to v1.63.0 these three pages had the Domain page's defect: a tooltip template asking for
``properties.value`` (or ``properties.row``) on cells that carry no ``properties``. In a browser
Spatial Results read "(, ) Value: ", and Map Viewer and Map Builder read "Value: ".

The rule is the one the Domain page follows (``test_grid_map_tooltip_legend.py``): every map
page uses the one tooltip template, and every cell a page draws carries the text it shows.
"""

from __future__ import annotations

import html
import json
import re

import numpy as np
import pytest

from osmose.maps.builder import GridSpec
from tests.test_grid_map_tooltip_legend import (
    GRID,
    NX,
    NY,
    _centre,
    _csv_map,
    _nc_grid,
    _nc_overlay,
    _render,
)
from ui.pages import grid_classes, map_builder, map_viewer
from ui.pages.grid_common import CELL_TOOLTIP
from ui.pages.grid_helpers import build_grid_layers, build_netcdf_grid_layers
from ui.pages.spatial_colors import bin_colors
from ui.pages.spatial_map_layers import binned_cells

UL_LAT, UL_LON, LR_LAT, LR_LON, _NX, _NY = GRID
CFG = {
    "grid.nlon": str(NX),
    "grid.nlat": str(NY),
    "grid.upleft.lat": str(UL_LAT),
    "grid.upleft.lon": str(UL_LON),
    "grid.lowright.lat": str(LR_LAT),
    "grid.lowright.lon": str(LR_LON),
}


def _tooltip_templates(page_ui) -> list[str]:
    """The tooltip template of every map on a page, read from the page as it is rendered."""
    found = re.findall(r'data-tooltip="([^"]*)"', str(page_ui()))
    return [json.loads(html.unescape(text))["html"] for text in found]


def _page(name: str):
    from ui.pages import grid, spatial_results

    return {
        "Domain": grid.grid_ui,
        "Spatial Results": spatial_results.spatial_results_ui,
        "Map Viewer": map_viewer.map_viewer_ui,
        "Map Builder": map_builder.map_builder_ui,
    }[name]


def _grid_cell(layers: list[dict], row: int, col: int) -> dict:
    kinds = ("grid-ocean", "grid-land")
    cells = [c for layer in layers if layer["id"] in kinds for c in layer["data"]]
    return next(c for c in cells if (c["row"], c["col"]) == (row, col))


# ---------------------------------------------------------------------------
# One template, on every map page
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Domain", "Spatial Results", "Map Viewer", "Map Builder"])
def test_every_map_page_uses_the_one_tooltip_template(name):
    templates = _tooltip_templates(_page(name))
    assert templates, f"{name} no longer renders a map with a data-tooltip attribute"
    assert templates == [CELL_TOOLTIP] * len(templates)


# ---------------------------------------------------------------------------
# Spatial Results
# ---------------------------------------------------------------------------


def _spatial_cells() -> list[dict]:
    values = np.array([[0.0, 2.5, 4.0], [1.23456, 7.0, 0.5]])
    cell_bin = np.array([[-1, 0, 1], [1, -1, 0]])
    colors = [[10, 20, 30, 200], [40, 50, 60, 200]]
    return binned_cells(
        values, cell_bin, colors, np.array([55.0, 54.0]), np.array([10.0, 10.5, 11.0])
    )


def test_a_spatial_results_cell_says_its_row_its_column_and_its_value():
    cells = _spatial_cells()
    assert [_render(CELL_TOOLTIP, c) for c in cells] == [
        "Row 0, col 1 \u2014 value 2.5",
        "Row 0, col 2 \u2014 value 4",
        "Row 1, col 0 \u2014 value 1.235",
        "Row 1, col 2 \u2014 value 0.5",
    ]


def test_the_row_and_column_a_spatial_results_cell_shows_are_the_ones_a_click_picks():
    # A click on the map puts the cell's ``row`` and ``col`` in the page's "Row (lat)" and
    # "Col (lon)" boxes, which pick the cell whose time series is charted below the map.
    for cell in _spatial_cells():
        assert _render(CELL_TOOLTIP, cell).startswith(f"Row {cell['row']}, col {cell['col']} ")


# ---------------------------------------------------------------------------
# Map Viewer
# ---------------------------------------------------------------------------


def test_a_map_viewer_csv_cell_is_named_like_the_grid_cell_it_lies_on(tmp_path):
    grid_layers = build_grid_layers(*GRID, False, None)
    cells = map_viewer.overlay_cells(_csv_map(tmp_path), CFG, GRID, None, grid_layers)
    assert cells
    for cell in cells:
        under = _grid_cell(grid_layers, cell["row"], cell["col"])
        assert _centre(cell) == _centre(under)
        want = f"Cell ({cell['row']}, {cell['col']}) \u2014 value {cell['value']:.4g}"
        assert _render(CELL_TOOLTIP, cell) == want


def test_a_map_viewer_csv_cell_on_a_netcdf_grid_is_named_like_the_grid_cell_it_lies_on(tmp_path):
    lat, lon, mask = _nc_grid()
    grid_layers, _view = build_netcdf_grid_layers(lat, lon, mask, False)
    cells = map_viewer.overlay_cells(_csv_map(tmp_path), CFG, GRID, (lat, lon, mask), grid_layers)
    assert cells
    for cell in cells:
        under = _grid_cell(grid_layers, cell["row"], cell["col"])
        assert _centre(cell) == _centre(under)
        want = f"Cell ({cell['row']}, {cell['col']}) \u2014 value {cell['value']:.4g}"
        assert _render(CELL_TOOLTIP, cell) == want


def test_a_map_viewer_netcdf_cell_is_named_by_the_grid_cell_under_it(tmp_path):
    lat, lon, mask = _nc_grid()
    grid_layers, _view = build_netcdf_grid_layers(lat, lon, mask, False)
    frames = np.arange(24, dtype=float).reshape(2, NY, NX) + 1.0
    path = _nc_overlay(tmp_path, frames)
    cells = map_viewer.overlay_cells(
        path, CFG, GRID, (lat, lon, mask), grid_layers, nc_var="phyto", nc_time=1
    )
    assert len(cells) == NY * NX
    assert sorted(c["value"] for c in cells) == sorted(frames[1].ravel())  # the step asked for
    for cell in cells:
        under = _grid_cell(grid_layers, cell["row"], cell["col"])
        assert _centre(cell) == _centre(under)
        want = f"Cell ({cell['row']}, {cell['col']}) \u2014 value {cell['value']:.4g}"
        assert _render(CELL_TOOLTIP, cell) == want


def test_a_map_viewer_netcdf_cell_on_no_grid_cell_gives_its_position(tmp_path):
    lat, lon, mask = _nc_grid()
    grid_layers, _view = build_netcdf_grid_layers(lat, lon, mask, False)
    frames = np.arange(24, dtype=float).reshape(2, NY, NX) + 1.0
    path = _nc_overlay(tmp_path, frames, shift=0.3, name="shifted.nc")
    cells = map_viewer.overlay_cells(
        path, CFG, GRID, (lat, lon, mask), grid_layers, nc_var="phyto", nc_time=0
    )
    assert cells
    for cell in cells:
        text = _render(CELL_TOOLTIP, cell)
        assert "\u00b0N" in text and "\u2014 value " in text and "Cell" not in text


# ---------------------------------------------------------------------------
# Map Builder
# ---------------------------------------------------------------------------


def test_a_map_builder_cell_is_named_like_the_same_cell_on_the_domain_page():
    spec = GridSpec.from_config(CFG)
    painted = np.zeros((NY, NX))
    painted[0, 1], painted[1, 2], painted[2, 0], painted[2, 3] = 1.0, 0.25, 3.0, -99.0
    cells = map_builder.value_cells(painted, spec)
    domain = build_grid_layers(*GRID, False, None)
    assert [_render(CELL_TOOLTIP, c) for c in cells] == [
        "Cell (0, 1) \u2014 value 1",
        "Cell (1, 2) \u2014 value 0.25",
        "Cell (2, 0) \u2014 value 3",
    ]
    for cell, (row, col) in zip(cells, [(0, 1), (1, 2), (2, 0)], strict=True):
        assert _centre(cell) == _centre(_grid_cell(domain, row, col))


def test_a_map_builder_map_with_nothing_painted_draws_no_cell():
    blank = np.zeros((NY, NX))
    blank[0, 0] = -99.0
    assert map_builder.value_cells(blank, GridSpec.from_config(CFG)) == []


# ---------------------------------------------------------------------------
# The viridis ramp
# ---------------------------------------------------------------------------


def _closest(colours) -> float:
    c = np.array([x[:3] for x in colours], dtype=float)
    apart = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)
    return float(apart[~np.eye(len(c), dtype=bool)].min())


def test_no_two_bins_of_a_viridis_spatial_results_map_look_alike():
    # shiny_deckgl's viridis ends in two yellows 18 RGB units apart: with seven bins the top two
    # could not be told apart on the map or in the legend.
    _idx, colours, edges = bin_colors(np.linspace(0.0, 1.0, 50), palette="viridis")
    assert len(colours) == len(edges) - 1 == 7
    assert _closest(colours) >= 40, f"two bins are {_closest(colours):.0f} RGB units apart"


def test_the_domain_and_spatial_results_maps_draw_seven_classes_in_the_same_colours():
    _idx, colours, _edges = bin_colors(np.linspace(0.0, 1.0, 50), palette="viridis")
    classes = grid_classes.value_classes(np.linspace(0.0, 1.0, 50))
    assert [list(c.color) for c in classes] == [list(c) for c in colours]
