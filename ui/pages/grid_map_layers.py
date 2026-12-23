# ui/pages/grid_map_layers.py
"""The Grid page map's layers and legend, built from plain values.

Moved out of ``grid_server``'s ``update_grid_map`` effect for UI analysis M3: the effect keeps
every input read, notification, the animation skip and the map calls; these functions only turn
already-read values into deck.gl layers and legend entries.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial import KDTree
from shiny_deckgl import (  # type: ignore[import-untyped]
    compass_widget,
    fullscreen_widget,
    polygon_layer,
    scale_widget,
    zoom_widget,
)

from ui.pages.grid_classes import ValueClass, classed
from ui.pages.grid_common import value_tip
from ui.pages.grid_helpers import _zoom_for_span, make_legend, reset_view_widget_for

#: Where the legend sits. The map is as tall as the settings card beside it, which is taller
#: than the window, so the bottom of the map is below the fold: only the top is always in view.
LEGEND_PLACEMENT = "top-left"

#: How far an overlay cell's centre and size may differ from a grid cell's and still be that
#: cell, as a share of the cell's size. Wide enough for coordinates rounded when a file was
#: written, far too narrow for a file on a lattice of its own (half a cell off, or as good as).
_SAME_CELL = 0.05

#: Where the map opens when no grid bounds are set (Bay of Biscay).
DEFAULT_VIEW_STATE = {"latitude": 46.0, "longitude": -4.5, "zoom": 5}


def grid_view_state(ul_lat: float, ul_lon: float, lr_lat: float, lr_lon: float) -> dict:
    """A view centred on the grid's bounds and zoomed to fit them, or the default view."""
    if ul_lat == 0 and ul_lon == 0 and lr_lat == 0 and lr_lon == 0:
        return dict(DEFAULT_VIEW_STATE)
    span = max(abs(ul_lat - lr_lat), abs(lr_lon - ul_lon))
    return {
        "latitude": (ul_lat + lr_lat) / 2,
        "longitude": (ul_lon + lr_lon) / 2,
        "zoom": _zoom_for_span(span),
    }


def base_legend_entries(layers: list[dict], is_dark: bool) -> list[dict]:
    """Legend entries for the grid's own layers (extent, ocean, land) present in ``layers``."""
    entries = []
    for lyr in layers:
        lid = lyr.get("id", "")
        if lid == "grid-extent":
            entries.append(
                {
                    "layer_id": "grid-extent",
                    "label": "Grid Extent",
                    "color": [232, 168, 56],
                    "shape": "line",
                }
            )
        elif lid == "grid-ocean":
            entries.append(
                {
                    "layer_id": "grid-ocean",
                    "label": "Ocean Cells",
                    "color": [30, 120, 180] if is_dark else [20, 100, 180],
                    "shape": "rect",
                }
            )
        elif lid == "grid-land":
            entries.append(
                {
                    "layer_id": "grid-land",
                    "label": "Land Cells",
                    "color": [80, 65, 45] if is_dark else [190, 170, 140],
                    "shape": "rect",
                }
            )
    return entries


def _cell_layer(layer_id: str, cells: list, fill: Any) -> dict:
    return polygon_layer(
        layer_id,
        data=cells,
        getPolygon="@@=d.polygon",
        getFillColor=fill,
        getLineColor=[0, 0, 0, 0],
        filled=True,
        stroked=False,
        pickable=True,
    )


def movement_layers(cache: dict, active_ids: frozenset) -> tuple[list[dict], list[dict]]:
    """One layer and legend entry per active movement map, in sorted id order."""
    layers, legend = [], []
    for mid in sorted(active_ids):
        m = cache[mid]
        layer_id = f"movement-{mid}"
        layers.append(_cell_layer(layer_id, m["cells"], m["color"]))
        age_suffix = f" ({m['age_range']})" if m["age_range"] else ""
        legend.append(
            {
                "layer_id": layer_id,
                "label": f"{m['label']}{age_suffix}",
                "color": m["color"][:3],
                "shape": "rect",
            }
        )
    return layers, legend


def _boxes(cells: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each cell's centre and size, as (lon, lat) pairs, and whether it has both."""
    polygons = np.array([cell["polygon"] for cell in cells], dtype=float)
    low, high = polygons.min(axis=1), polygons.max(axis=1)
    centres, sizes = (low + high) / 2, high - low
    return centres, sizes, np.isfinite(centres).all(axis=1) & np.isfinite(sizes).all(axis=1)


def name_by_grid_cell(cells: list, grid_layers: list[dict]) -> list:
    """Overlay cells, each named in its tooltip by the grid cell it lies on.

    A NetCDF file numbers its cells in its own array order, which need not be the grid's: a
    file stored south-first has its rows mirrored on a grid numbered north-first, and a file
    can lie on another lattice altogether. So an overlay cell takes the row and column of the
    grid cell it shares its centre and size with (to ``_SAME_CELL`` of a cell).

    The overlay is named as a whole or not at all: if a cell within the grid's bounds shares
    no grid cell, the file is on another lattice, and every cell keeps the loader's text, which
    gives its position in degrees. Cells beyond the grid's bounds keep that text in any case.
    A cell without coordinates, on either side, names nothing and is named by nothing.
    """
    grid = [
        cell
        for layer in grid_layers
        if layer.get("id") in ("grid-ocean", "grid-land")
        for cell in layer["data"]
    ]
    if not cells or not grid:
        return cells
    centres, sizes, sound = _boxes(grid)
    own, own_sizes, placed = _boxes(cells)
    if not sound.any() or not placed.any():
        return cells
    which = np.flatnonzero(sound)
    centres, sizes = centres[sound], sizes[sound]
    own, own_sizes = own[placed], own_sizes[placed]
    _distance, found = KDTree(centres).query(own)
    nearest = np.asarray(found, dtype=int)
    reach = _SAME_CELL * sizes[nearest]
    near = np.abs(own - centres[nearest]) <= reach
    alike = np.abs(own_sizes - sizes[nearest]) <= reach
    same = np.asarray(np.all(near & alike, axis=1), dtype=bool)
    low, high = (centres - sizes / 2).min(axis=0), (centres + sizes / 2).max(axis=0)
    within = ((own >= low) & (own <= high)).all(axis=1)
    if not same[within].all():
        return cells
    named = list(cells)
    hits = zip(np.flatnonzero(placed).tolist(), which[nearest].tolist(), same.tolist(), strict=True)
    for at, under, is_same in hits:
        if is_same:
            row, col = grid[under]["row"], grid[under]["col"]
            cell = cells[at]
            named[at] = {**cell, "row": row, "col": col, "tip": value_tip(row, col, cell["value"])}
    return named


def overlay_layer(
    cells: list, label: str, classes: Sequence[ValueClass] | None = None
) -> tuple[dict, list[dict]]:
    """The data overlay's layer, coloured by value class, and its legend rows.

    ``classes`` are a NetCDF variable's own (``grid_overlays.nc_overlay_classes``), so that a
    value keeps its colour from one time step to the next; without them, and when they do not
    hold every value, the classes come from the cells drawn (``grid_classes.classed``). A cell
    holding NaN has no class and is not drawn.

    The first row stands for the layer: its checkbox hides the overlay. One row per colour
    class follows, with no ``layer_id``, so that it gets no checkbox of its own (a checkbox
    on a class row would hide the whole layer).
    """
    idx, classes = classed([cell["value"] for cell in cells], classes)
    drawn = [
        {**cell, "fill": classes[i].color}
        for cell, i in zip(cells, idx.tolist(), strict=True)
        if i >= 0
    ]
    layer = _cell_layer("grid-overlay", drawn, "@@=d.fill")
    ramp = [c.color[:3] for c in classes]
    head: dict[str, Any] = {"layer_id": "grid-overlay", "label": label}
    if len(ramp) > 1:
        head |= {"shape": "gradient", "colors": ramp}
    else:
        head |= {"shape": "rect", "color": ramp[0] if ramp else [0, 0, 0]}
    rows = [{"label": c.label, "color": c.color[:3], "shape": "rect"} for c in classes]
    return layer, [head, *rows]


def map_widgets(view_state: dict, legend: list[dict]) -> list[dict]:
    """The map's controls, and the legend when there is something to list."""
    widgets = [
        fullscreen_widget(placement="top-left"),
        zoom_widget(placement="top-right"),
        compass_widget(placement="top-right"),
        reset_view_widget_for(view_state),
        scale_widget(placement="bottom-right"),
    ]
    if legend:
        widgets.append(
            make_legend(
                entries=legend,
                placement=LEGEND_PLACEMENT,
                show_checkbox=True,
                collapsed=False,
                title="Layers",
            )
        )
    return widgets
