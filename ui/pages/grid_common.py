"""Primitives shared by the Grid page helpers: the overlay cell type, cell half-extents, safe path resolution and separator-sniffing CSV reads."""

from __future__ import annotations

from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd

from osmose.logging import setup_logging

_log = setup_logging("osmose.grid.helpers")


#: The tooltip template of every map page (Domain, Spatial Results, Map Viewer, Map Builder).
#: shiny_deckgl fills ``{field}`` from the hovered cell (a missing field renders as nothing, with
#: no error), so every cell a map draws carries ``tip``.
CELL_TOOLTIP = "{tip}"


def cell_tip(row: int, col: int, what: str) -> str:
    """The tooltip text of one map cell: where it is and what it holds."""
    return f"Cell ({row}, {col}) \u2014 {what}"


def value_tip(row: int, col: int, value: float) -> str:
    """The tooltip text of a cell that shows a value (an overlay or movement-map cell)."""
    return cell_tip(row, col, f"value {value:.4g}")


def row_col_tip(row: int, col: int, value: float) -> str:
    """The tooltip text of a cell numbered by its file's own rows and columns.

    For a map whose rows are an output file's latitude index (Spatial Results): that index is
    not known to be the grid's row, so the text does not call the pair a grid cell.
    """
    return f"Row {row}, col {col} \u2014 value {value:.4g}"


def position_tip(lat: float, lon: float, value: float) -> str:
    """The tooltip text of a value cell that is not (known to be) a cell of the grid."""
    north = "N" if lat >= 0 else "S"
    east = "E" if lon >= 0 else "W"
    return f"{abs(lat):.2f}\u00b0{north}, {abs(lon):.2f}\u00b0{east} \u2014 value {value:.4g}"


class CellOverlay(TypedDict):
    """A single coloured grid cell for deck.gl polygon_layer."""

    polygon: list[list[float]]  # 4 corners, each [lon, lat]
    value: float
    # [R, G, B, A], each 0–255: the loader's own continuous ramp. The Domain map does not draw
    # it: grid_map_layers.overlay_layer recolours by value class, to match its legend.
    fill: list[int]
    # The GRID cell this one lies on, numbered as the grid's own cells are. A CSV map is the
    # grid by construction. A NetCDF file numbers its cells in its own order, so its cells have
    # none until grid_map_layers.name_by_grid_cell finds the grid cell under each.
    row: NotRequired[int]
    col: NotRequired[int]
    tip: str  # tooltip text, see CELL_TOOLTIP


def _compute_half_extents(lat_2d: np.ndarray, lon_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-cell half-extents via finite differences for polygon construction.

    Returns (hlat, hlon) arrays of shape (ny, nx). All values are positive.
    Uses a simple fallback for zero-step cells (no direction awareness).
    """
    ny, nx = lat_2d.shape
    lat_f = lat_2d.astype(float)
    lon_f = lon_2d.astype(float)

    lat_step = abs(float(lat_f[min(1, ny - 1), 0] - lat_f[0, 0])) if ny > 1 else 1.0
    lon_step = abs(float(lon_f[0, min(1, nx - 1)] - lon_f[0, 0])) if nx > 1 else 1.0

    dlat = np.empty_like(lat_f)
    if ny == 1:
        dlat[:] = lat_step or 1.0
    else:
        dlat[0, :] = lat_f[1, :] - lat_f[0, :]
        dlat[-1, :] = lat_f[-1, :] - lat_f[-2, :]
        if ny > 2:
            dlat[1:-1, :] = (lat_f[2:, :] - lat_f[:-2, :]) / 2

    dlon = np.empty_like(lon_f)
    if nx == 1:
        dlon[:] = lon_step or 1.0
    else:
        dlon[:, 0] = lon_f[:, 1] - lon_f[:, 0]
        dlon[:, -1] = lon_f[:, -1] - lon_f[:, -2]
        if nx > 2:
            dlon[:, 1:-1] = (lon_f[:, 2:] - lon_f[:, :-2]) / 2

    dlat = np.where(dlat == 0, lon_step if lon_step > 0 else 1.0, dlat)
    dlon = np.where(dlon == 0, lat_step if lat_step > 0 else 1.0, dlon)

    return np.abs(dlat) / 2, np.abs(dlon) / 2


def _safe_resolve(base: Path, rel: str) -> Path | None:
    """Resolve a relative path against base, rejecting traversal outside base."""
    candidate = (base / rel).resolve()
    if not candidate.is_relative_to(base.resolve()):
        return None
    return candidate


def _read_csv_auto_sep(path: Path) -> pd.DataFrame:
    """Read a CSV file, auto-detecting semicolon vs comma separator.

    OSMOSE spatial CSV files use semicolons; test fixtures and third-party
    files may use commas.  Try semicolon first (OSMOSE convention), fall back
    to comma if the result has only one column.
    """
    df = pd.read_csv(path, header=None, sep=";")
    if df.shape[1] == 1:
        # Single column — likely comma-separated (or truly 1-column data).
        # Re-read with comma; if still 1 column, it really is 1-column data.
        df_comma = pd.read_csv(path, header=None, sep=",")
        if df_comma.shape[1] > 1:
            return df_comma
    return df
