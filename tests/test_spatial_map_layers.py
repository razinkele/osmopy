"""The Spatial Results map's cell, layer and view builders (moved out of the map effect, M3)."""

from __future__ import annotations

import numpy as np
import pytest

from ui.pages.grid_helpers import _zoom_for_span
from ui.pages.spatial_map_layers import (
    binned_cells,
    data_layer,
    grid_axes,
    spatial_view_state,
)


def test_grid_axes_collapse_2d_coordinates_and_keep_1d():
    lat2 = np.array([[54.0, 54.0, 54.0], [55.0, 55.0, 55.0]])
    lon2 = np.array([[10.0, 11.0, 12.0], [10.0, 11.0, 12.0]])
    lat, lon = grid_axes(lat2, lon2)
    assert lat.tolist() == [54.0, 55.0]
    assert lon.tolist() == [10.0, 11.0, 12.0]
    lat1, lon1 = grid_axes(np.array([1.0, 2.0]), np.array([3.0]))
    assert lat1.tolist() == [1.0, 2.0] and lon1.tolist() == [3.0]


def test_binned_cells_draw_only_binned_cells_as_squares_on_the_grid_spacing():
    values = np.array([[0.0, 2.5], [1.23456, 7.0]])
    cell_bin = np.array([[-1, 0], [1, -1]])
    colors = [[10, 20, 30, 200], [40, 50, 60, 200]]
    lat = np.array([55.0, 54.0])  # descending, as many NetCDF grids are
    lon = np.array([10.0, 10.5])
    cells = binned_cells(values, cell_bin, colors, lat, lon)
    assert [(c["row"], c["col"]) for c in cells] == [(0, 1), (1, 0)]
    first = cells[0]
    assert first["polygon"] == [[10.25, 54.5], [10.75, 54.5], [10.75, 55.5], [10.25, 55.5]]
    assert first["fill"] == [10, 20, 30, 200]
    assert first["value"] == 2.5
    assert cells[1]["value"] == pytest.approx(1.23456)  # full precision for the filter
    assert cells[1]["tip"] == "Row 1, col 0 \u2014 value 1.235"  # four digits for the reader
    assert cells[1]["fill"] == [40, 50, 60, 200]


def test_a_one_cell_axis_uses_a_one_degree_cell():
    cells = binned_cells(
        np.array([[5.0]]), np.array([[0]]), [[1, 2, 3]], np.array([50.0]), np.array([20.0])
    )
    assert cells[0]["polygon"] == [[19.5, 49.5], [20.5, 49.5], [20.5, 50.5], [19.5, 50.5]]


def test_no_binned_cells_give_an_empty_list():
    assert (
        binned_cells(
            np.ones((2, 2)), np.full((2, 2), -1), [], np.array([0.0, 1.0]), np.array([0.0, 1.0])
        )
        == []
    )


def test_data_layer_carries_the_gpu_filter():
    cells = [{"polygon": [[0, 0], [0, 1], [1, 1]], "fill": [1, 2, 3], "value": 1.0}]
    layer = data_layer(cells, [0.5, 2.0])
    assert layer["id"] == "spatial-data"
    assert layer["data"] == cells
    assert layer["getFillColor"] == "@@=d.fill"
    assert layer["getFilterValue"] == "@@=d.value"
    assert layer["filterRange"] == [0.5, 2.0]
    assert layer["pickable"] is True


def test_view_state_centres_on_the_grid_and_zooms_to_the_wider_span():
    vs = spatial_view_state(np.array([54.0, 56.0, 58.0]), np.array([10.0, 20.0]))
    assert vs["latitude"] == pytest.approx(56.0)
    assert vs["longitude"] == pytest.approx(15.0)
    assert vs["zoom"] == _zoom_for_span(10.0)


def test_view_state_of_a_single_cell_uses_a_ten_degree_span():
    vs = spatial_view_state(np.array([50.0]), np.array([20.0]))
    assert vs["zoom"] == _zoom_for_span(10.0)
