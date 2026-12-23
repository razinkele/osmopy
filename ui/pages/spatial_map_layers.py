"""Pure builders for the Spatial Results map (moved out of ``_update_spatial_map``, UI analysis M3).

The effect keeps its input reads, the colour binning over the series and the map calls; these
functions turn a 2-D slice and its coordinates into the deck.gl cell list, layer and view state.
"""

from __future__ import annotations

import numpy as np
from shiny_deckgl import data_filter_extension, polygon_layer  # type: ignore[import-untyped]

from ui.pages.grid_common import row_col_tip
from ui.pages.grid_helpers import _zoom_for_span
from ui.pages.grid_map_layers import DEFAULT_VIEW_STATE

__all__ = [
    "DEFAULT_VIEW_STATE",
    "binned_cells",
    "data_layer",
    "grid_axes",
    "spatial_view_state",
]


def grid_axes(lat_raw: np.ndarray, lon_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1-D latitude and longitude axes; NcGrid outputs may carry 2-D ``lat[y, x]`` arrays."""
    lat = lat_raw[:, 0] if lat_raw.ndim == 2 else lat_raw
    lon = lon_raw[0, :] if lon_raw.ndim == 2 else lon_raw
    return lat, lon


def binned_cells(
    values: np.ndarray,
    cell_bin: np.ndarray,
    colors: list,
    lat: np.ndarray,
    lon: np.ndarray,
) -> list[dict]:
    """One square polygon per cell with a bin (``cell_bin >= 0``), on a regular grid.

    ``value`` keeps full precision because the map's GPU filter reads it; ``tip`` is the
    tooltip's text. ``row`` and ``col`` index the slice, and a click puts them in the page's cell
    picker.
    """
    ny, nx = values.shape
    dlat = abs(float(lat[1] - lat[0])) if ny > 1 else 1.0
    dlon = abs(float(lon[1] - lon[0])) if nx > 1 else 1.0
    cells = []
    for r in range(ny):
        la = float(lat[r])
        for c in range(nx):
            b = int(cell_bin[r, c])
            if b < 0:
                continue
            lo = float(lon[c])
            v = float(values[r, c])
            cells.append(
                {
                    "polygon": [
                        [lo - dlon / 2, la - dlat / 2],
                        [lo + dlon / 2, la - dlat / 2],
                        [lo + dlon / 2, la + dlat / 2],
                        [lo - dlon / 2, la + dlat / 2],
                    ],
                    "fill": colors[b],
                    "value": v,
                    "row": r,
                    "col": c,
                    "tip": row_col_tip(r, c, v),
                }
            )
    return cells


def data_layer(cells: list[dict], filter_range: list[float]) -> dict:
    """The filled cell layer, with the GPU value filter the percentile slider drives."""
    return polygon_layer(
        "spatial-data",
        data=cells,
        getPolygon="@@=d.polygon",
        getFillColor="@@=d.fill",
        getLineColor=[0, 0, 0, 0],
        filled=True,
        stroked=False,
        pickable=True,
        extensions=[data_filter_extension(filter_size=1)],
        getFilterValue="@@=d.value",
        filterRange=filter_range,
    )


def spatial_view_state(lat: np.ndarray, lon: np.ndarray) -> dict:
    """Centre on the grid and zoom to its wider span (10 degrees for a one-cell axis)."""
    lat_span = float(lat.max() - lat.min()) if len(lat) > 1 else 10.0
    lon_span = float(lon.max() - lon.min()) if len(lon) > 1 else 10.0
    return {
        "latitude": float(np.mean(lat)),
        "longitude": float(np.mean(lon)),
        "zoom": _zoom_for_span(max(lat_span, lon_span)),
    }
