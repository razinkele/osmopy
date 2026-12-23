"""The Grid map's layer and legend builders (moved out of update_grid_map for UI analysis M3)."""

from __future__ import annotations

import pytest

from ui.pages.grid_helpers import _zoom_for_span
from ui.pages.grid_map_layers import (
    DEFAULT_VIEW_STATE,
    base_legend_entries,
    grid_view_state,
    movement_layers,
    overlay_layer,
)


def test_view_state_without_bounds_is_the_default_and_a_copy():
    vs = grid_view_state(0, 0, 0, 0)
    assert vs == {"latitude": 46.0, "longitude": -4.5, "zoom": 5}
    vs["zoom"] = 99
    assert DEFAULT_VIEW_STATE["zoom"] == 5


def test_view_state_centres_on_the_bounds_and_zooms_to_the_wider_span():
    vs = grid_view_state(60.0, 10.0, 54.0, 30.0)  # 6 deg of latitude, 20 of longitude
    assert vs["latitude"] == pytest.approx(57.0)
    assert vs["longitude"] == pytest.approx(20.0)
    assert vs["zoom"] == _zoom_for_span(20.0)


def test_one_nonzero_bound_is_enough_to_fit_the_bounds():
    assert grid_view_state(0, 0, 0, 5.0)["longitude"] == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("is_dark", "ocean", "land"),
    [(True, [30, 120, 180], [80, 65, 45]), (False, [20, 100, 180], [190, 170, 140])],
)
def test_base_legend_follows_the_layers_present_and_the_theme(is_dark, ocean, land):
    layers = [{"id": "grid-land"}, {"id": "something-else"}, {"id": "grid-ocean"}]
    entries = base_legend_entries(layers + [{"id": "grid-extent"}], is_dark)
    assert [e["layer_id"] for e in entries] == ["grid-land", "grid-ocean", "grid-extent"]
    by_id = {e["layer_id"]: e for e in entries}
    assert by_id["grid-ocean"]["color"] == ocean
    assert by_id["grid-land"]["color"] == land
    assert by_id["grid-extent"] == {
        "layer_id": "grid-extent",
        "label": "Grid Extent",
        "color": [232, 168, 56],
        "shape": "line",
    }


def test_base_legend_is_empty_without_grid_layers():
    assert base_legend_entries([], True) == []


def test_movement_layers_are_sorted_and_labelled_with_the_age_range():
    cell = [{"polygon": [[0, 0], [0, 1], [1, 1]]}]
    cache = {
        "b": {"cells": cell, "color": [1, 2, 3, 200], "label": "Cod", "age_range": "1-2 yr"},
        "a": {"cells": cell, "color": [4, 5, 6, 200], "label": "Sprat", "age_range": ""},
        "c": {"cells": cell, "color": [7, 8, 9, 200], "label": "Unused", "age_range": ""},
    }
    layers, legend = movement_layers(cache, frozenset({"b", "a"}))
    assert [lyr["id"] for lyr in layers] == ["movement-a", "movement-b"]
    assert layers[1]["getFillColor"] == [1, 2, 3, 200]
    assert layers[0]["data"] == cell
    assert [e["label"] for e in legend] == ["Sprat", "Cod (1-2 yr)"]
    assert legend[1]["color"] == [1, 2, 3]  # alpha dropped for the legend swatch


def test_no_active_movement_maps_give_nothing():
    assert movement_layers({}, frozenset()) == ([], [])


def test_overlay_layer_colours_by_class_and_leaves_the_loaded_cells_alone():
    poly = [[0, 0], [0, 1], [1, 1]]
    cells = [
        {"polygon": poly, "value": 2.0, "fill": [9, 9, 9, 255]},
        {"polygon": poly, "value": 5.0, "fill": [9, 9, 9, 255]},
    ]
    layer, entries = overlay_layer(cells, "Temperature")
    assert layer["id"] == "grid-overlay"
    assert layer["getFillColor"] == "@@=d.fill"
    assert layer["getPolygon"] == "@@=d.polygon"
    assert layer["pickable"] is True
    low, high = (c["fill"] for c in layer["data"])
    assert low != high
    # The loaders' cells are shared (the movement cache keeps them): colour copies, not them.
    assert [c["fill"] for c in cells] == [[9, 9, 9, 255], [9, 9, 9, 255]]
    assert entries == [
        {
            "layer_id": "grid-overlay",
            "label": "Temperature",
            "shape": "gradient",
            "colors": [low[:3], high[:3]],
        },
        {"label": "2", "color": low[:3], "shape": "rect"},
        {"label": "5", "color": high[:3], "shape": "rect"},
    ]
