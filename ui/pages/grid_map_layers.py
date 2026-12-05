# ui/pages/grid_map_layers.py
"""The Grid page map's layers and legend, built from plain values.

Moved out of ``grid_server``'s ``update_grid_map`` effect for UI analysis M3: the effect keeps
every input read, notification, the animation skip and the map calls; these functions only turn
already-read values into deck.gl layers and legend entries.
"""

from __future__ import annotations

from typing import Any

from shiny_deckgl import polygon_layer  # type: ignore[import-untyped]

from ui.pages.grid_helpers import _zoom_for_span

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


def overlay_layer(cells: list, label: str, color: list[int]) -> tuple[dict, dict]:
    """The data overlay's layer (cells carry their own fill) and its legend entry."""
    layer = _cell_layer("grid-overlay", cells, "@@=d.fill")
    entry = {"layer_id": "grid-overlay", "label": label, "color": color, "shape": "rect"}
    return layer, entry
