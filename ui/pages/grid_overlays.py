"""Grid page overlays: CSV and NetCDF overlay loading, NetCDF variable listing, map labels."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from osmose.logging import setup_logging
from ui.pages.grid_classes import ValueClass, step_classes, value_classes
from ui.pages.grid_common import (
    CellOverlay,
    _compute_half_extents,
    _read_csv_auto_sep,
    position_tip,
    value_tip,
)

_log = setup_logging("osmose.grid.helpers")


def load_csv_overlay(
    file_path: Path,
    ul_lat: float,
    ul_lon: float,
    lr_lat: float,
    lr_lon: float,
    nx: int,
    ny: int,
    nc_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[CellOverlay] | None:
    """Load a CSV spatial file and map values onto grid cells for deck.gl.

    OSMOSE CSV spatial files are typically 2D matrices (ny x nx) with one value
    per grid cell, or 1D column vectors with one value per cell in row-major order.
    Values are mapped onto the regular grid defined by the bounding box.
    """
    try:
        df = _read_csv_auto_sep(file_path)
        data = df.values

        # Determine grid dimensions to use
        if nc_data is not None:
            lat, lon = nc_data[0], nc_data[1]
            g_ny, g_nx = lat.shape
        elif nx > 0 and ny > 0:
            lat, lon = None, None
            g_ny, g_nx = ny, nx
        else:
            return None

        # Reshape 1D data to 2D if needed
        if data.ndim == 1 or (data.ndim == 2 and data.shape[1] == 1):
            flat = data.flatten()
            if len(flat) == g_ny * g_nx:
                data = flat.reshape(g_ny, g_nx)
            else:
                _log.warning(
                    "CSV %s has %d values but grid is %dx%d",
                    file_path,
                    len(flat),
                    g_ny,
                    g_nx,
                )
                return None
        elif data.shape != (g_ny, g_nx):
            # Try transposing
            if data.shape == (g_nx, g_ny):
                data = data.T
            else:
                _log.warning(
                    "CSV %s shape %s doesn't match grid %dx%d",
                    file_path,
                    data.shape,
                    g_ny,
                    g_nx,
                )
                return None

        # OSMOSE CSV maps are stored south-to-north (row 0 = southernmost).
        # Flip so row 0 = northernmost, matching the grid coordinate system.
        data = np.flipud(data)

        # Compute value range for color scaling
        # -99 (and values < -9) are OSMOSE sentinel values meaning "outside grid/land" — skip them.
        # 0.0 exactly means "absent" in distribution maps — skip for cleaner visualisation.
        # Use ~(numeric < -9.0) so that -9.0 itself is KEPT (not a sentinel).
        numeric = data.astype(float)
        valid_mask = (~np.isnan(numeric)) & ~(numeric < -9.0) & (numeric != 0.0)
        valid_vals = numeric[valid_mask]
        if len(valid_vals) == 0:
            return None
        vmin, vmax = float(valid_vals.min()), float(valid_vals.max())
        vrange = vmax - vmin if vmax != vmin else 1.0

        # Pre-compute regular-grid constants (used when nc_data is None)
        use_nc = nc_data is not None and lat is not None and lon is not None
        if not use_nc:
            dx = (lr_lon - ul_lon) / g_nx
            dy = (ul_lat - lr_lat) / g_ny
            hlon, hlat = dx / 2, dy / 2

        r_idxs, c_idxs = np.where(valid_mask)

        if use_nc:
            if lat is not None and lon is not None:
                if lat.ndim == 2:
                    clats = lat[r_idxs, c_idxs].astype(float)
                    clons = lon[r_idxs, c_idxs].astype(float)
                else:
                    clats = lat[r_idxs].astype(float)
                    clons = lon[c_idxs].astype(float)
                hlat_arr, hlon_arr = _compute_half_extents(
                    lat if lat.ndim == 2 else np.broadcast_to(lat[:, np.newaxis], (g_ny, g_nx)),
                    lon if lon.ndim == 2 else np.broadcast_to(lon[np.newaxis, :], (g_ny, g_nx)),
                )
                hlats = hlat_arr[r_idxs, c_idxs]
                hlons = hlon_arr[r_idxs, c_idxs]
            else:
                # Fallback to regular grid
                clons = ul_lon + (c_idxs + 0.5) * dx
                clats = ul_lat - (r_idxs + 0.5) * dy
                hlats = np.full(len(r_idxs), hlat)
                hlons = np.full(len(r_idxs), hlon)
        else:
            clons = ul_lon + (c_idxs + 0.5) * dx
            clats = ul_lat - (r_idxs + 0.5) * dy
            hlats = np.full(len(r_idxs), hlat)
            hlons = np.full(len(r_idxs), hlon)

        # Vectorized colormap
        if vmin == vmax:
            rgba = np.full((len(valid_vals), 4), [20, 220, 180, 180], dtype=np.uint8)
        else:
            t = (valid_vals - vmin) / vrange
            r_ch = np.clip(68 + 187 * t * t, 0, 255).astype(np.uint8)
            g_ch = np.clip(1 + 209 * t, 0, 255).astype(np.uint8)
            b_ch = np.clip(84 + 86 * t - 170 * t * t, 0, 255).astype(np.uint8)
            a_ch = np.clip(150 + 80 * t, 0, 255).astype(np.uint8)
            rgba = np.stack([r_ch, g_ch, b_ch, a_ch], axis=-1)

        cells = [
            {
                "polygon": [
                    [float(clons[i] - hlons[i]), float(clats[i] + hlats[i])],
                    [float(clons[i] + hlons[i]), float(clats[i] + hlats[i])],
                    [float(clons[i] + hlons[i]), float(clats[i] - hlats[i])],
                    [float(clons[i] - hlons[i]), float(clats[i] - hlats[i])],
                ],
                "value": float(valid_vals[i]),
                "fill": rgba[i].tolist(),
                "row": int(r_idxs[i]),
                "col": int(c_idxs[i]),
                "tip": value_tip(int(r_idxs[i]), int(c_idxs[i]), float(valid_vals[i])),
            }
            for i in range(len(valid_vals))
        ]
        return cells if cells else None  # type: ignore[return-value]
    except (OSError, pd.errors.ParserError, ValueError) as exc:
        _log.warning("Failed to load CSV overlay %s: %s", file_path, exc)
        return None


def load_netcdf_overlay(
    file_path: Path,
    fallback_lat: np.ndarray | None = None,
    fallback_lon: np.ndarray | None = None,
    var_lat: str = "lat",
    var_lon: str = "lon",
    var_name: str | None = None,
    time_step: int = 0,
    vmin: float | None = None,
    vmax: float | None = None,
    ocean_mask: np.ndarray | None = None,
) -> list[CellOverlay] | None:
    """Load a NetCDF overlay file and return colored cell data for deck.gl.

    Applies a blue→cyan→yellow colormap scaled against ``vmin``/``vmax``
    (which should be the global range across all time steps for consistent
    colour across animation).  If not provided, they are computed from the
    selected slice.

    Parameters
    ----------
    file_path:
        Path to the NetCDF file.
    fallback_lat/fallback_lon:
        Coordinate arrays to use when the file does not contain lat/lon vars
        (e.g. a 2-D NcGrid mask that shares coordinates with the base grid).
    var_lat/var_lon:
        Name of the latitude/longitude variables inside the file.
    var_name:
        Data variable to display.  If *None*, the first 2-D+ variable is used.
    time_step:
        Index along the leading time dimension (clamped to valid range).
    vmin/vmax:
        Fixed colour-scale bounds.  Pass the per-variable bounds from
        ``list_nc_overlay_variables`` for stable colours across time steps.
    ocean_mask:
        Optional boolean array (True = ocean, False = land) aligned with the
        NC data grid.  When supplied and shape-compatible, land cells are
        skipped regardless of value — required for forcing files that write
        0.0 on land (vs. NaN).  Shape mismatch triggers a warning and the
        mask is ignored (fallback to NaN-only filtering).
    """
    try:
        with xr.open_dataset(file_path) as ds:
            # --- Select the variable and its time step (clamped to the steps there are) ---
            frames = _overlay_frames(ds, var_name)
            if frames is None or len(frames) == 0:
                return None
            data_vals = frames[max(0, min(time_step, len(frames) - 1))]

            olat, olon = _named_coords(ds, var_lat, var_lon, fallback_lat, fallback_lon)

        if olat is None or olon is None:
            return None

        data_f = data_vals.astype(float)
        ony, onx = data_f.shape

        lat_2d, lon_2d = _centres_2d(olat, olon, (ony, onx))

        hlat, hlon = _compute_half_extents(lat_2d, lon_2d)

        # Build polygon corners: shape (ony, onx, 4, 2) in [lon, lat] order
        polys = np.stack(
            [
                np.stack([lon_2d - hlon, lat_2d + hlat], axis=-1),
                np.stack([lon_2d + hlon, lat_2d + hlat], axis=-1),
                np.stack([lon_2d + hlon, lat_2d - hlat], axis=-1),
                np.stack([lon_2d - hlon, lat_2d - hlat], axis=-1),
            ],
            axis=2,
        )
        polys_list = polys.tolist()

        # --- Colour scaling (computed only over valid cells to avoid NaN cast warnings) ---
        valid_mask = _drawn(data_f, ocean_mask)
        valid_vals = data_f[valid_mask]
        if len(valid_vals) == 0:
            return None
        vmin_eff = vmin if vmin is not None else float(valid_vals.min())
        vmax_eff = vmax if vmax is not None else float(valid_vals.max())
        vrange = vmax_eff - vmin_eff if vmax_eff != vmin_eff else 1.0

        # Blue→cyan→yellow colormap applied only to the valid subset
        t_valid = np.clip((valid_vals - vmin_eff) / vrange, 0.0, 1.0)
        lo = t_valid < 0.5
        s_lo = t_valid * 2
        s_hi = (t_valid - 0.5) * 2
        r_ch = np.where(lo, 0.0, s_hi * 255)
        g_ch = np.where(lo, 80.0 + s_lo * 130, 210.0 + s_hi * 20)
        b_ch = np.where(lo, 200.0 - s_lo * 20, 180.0 - s_hi * 180)
        a_ch = np.where(lo, 120.0 + s_lo * 40, 160.0 + s_hi * 40)
        rgba_valid = np.stack([r_ch, g_ch, b_ch, a_ch], axis=-1).astype(np.uint8)

        # No row or column here: the file's own indices need not be the grid's (a file stored
        # south-first has its rows mirrored on a grid numbered north-first). The tooltip gives
        # the position; grid_map_layers.name_by_grid_cell names the grid cell where there is one.
        cells = []
        for i, (r_idx, c_idx) in enumerate(zip(*np.where(valid_mask))):
            value = float(valid_vals[i])
            cells.append(
                {
                    "polygon": polys_list[r_idx][c_idx],
                    "value": value,
                    "fill": rgba_valid[i].tolist(),
                    "tip": position_tip(
                        float(lat_2d[r_idx, c_idx]), float(lon_2d[r_idx, c_idx]), value
                    ),
                }
            )
        return cells if cells else None
    except (OSError, KeyError, ValueError, StopIteration) as exc:
        _log.warning("Failed to load overlay %s: %s", file_path, exc)
        return None


# Coordinate and time-like dimension names (excluded from overlay variable list)
_NC_COORD_NAMES: frozenset[str] = frozenset(
    {
        "lat",
        "lon",
        "latitude",
        "longitude",
        "nav_lat",
        "nav_lon",
        "x",
        "y",
        "i",
        "j",
        "time",
        "t",
        "year",
        "month",
        "depth",
        "z",
        "level",
        "row",
        "col",
    }
)
_NC_TIME_DIM_NAMES: frozenset[str] = frozenset(
    {"time", "t", "year", "month", "step", "date", "ntime"}
)


def _named_coords(
    ds: xr.Dataset,
    var_lat: str,
    var_lon: str,
    fallback_lat: np.ndarray | None,
    fallback_lon: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The file's own latitude and longitude (several common names are tried), else the grid's."""
    lat_names = (var_lat, "lat", "latitude", "nav_lat", "LAT", "Latitude")
    lon_names = (var_lon, "lon", "longitude", "nav_lon", "LON", "Longitude")
    olat = next((ds[n].values for n in lat_names if n in ds), fallback_lat)
    olon = next((ds[n].values for n in lon_names if n in ds), fallback_lon)
    return olat, olon


def _centres_2d(
    olat: np.ndarray, olon: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre latitude and longitude as (y, x) arrays, from 1-D axes or 2-D arrays."""
    ony, onx = shape
    if olat.ndim == 1:
        lat_2d = np.broadcast_to(olat[:, np.newaxis], (ony, onx)).copy()
        lon_2d = np.broadcast_to(olon[np.newaxis, :], (ony, onx)).copy()
    else:
        lat_2d = olat[:ony, :onx].astype(float)
        lon_2d = olon[:ony, :onx].astype(float)
    return lat_2d, lon_2d


def _overlay_var(ds: xr.Dataset, var_name: str | None) -> str | None:
    """The variable an overlay shows: ``var_name``, else the first one that holds a map."""
    if var_name and var_name in ds.data_vars:
        return var_name
    return next((str(vn) for vn in ds.data_vars if len(ds[vn].dims) >= 2), None)


def _overlay_frames(ds: xr.Dataset, var_name: str | None) -> np.ndarray | None:
    """The variable an overlay shows, one map per time step: ``var_name``, else the first map."""
    sel_var = _overlay_var(ds, var_name)
    if not sel_var:
        return None
    da = ds[sel_var]
    values = da.values
    if len(da.dims) > 2 and str(da.dims[0]).lower() in _NC_TIME_DIM_NAMES:
        return values
    # No time dimension: the one map there is (the first, where a leading dimension is not time)
    return values[:1] if values.ndim > 2 else values[np.newaxis]


def _drawn(data: np.ndarray, ocean_mask: np.ndarray | None) -> np.ndarray:
    """Which cells the map draws, of one (y, x) map or of each map of a (step, y, x) stack.

    A cell holding NaN is not drawn, nor is a land cell of ``ocean_mask``. A mask of another
    shape than the maps is ignored, with a warning.
    """
    drawn = ~np.isnan(data)
    if ocean_mask is not None:
        if ocean_mask.shape == data.shape[-2:]:
            drawn &= ocean_mask.astype(bool)
        else:
            _log.warning(
                "Overlay mask shape %s does not match NC data shape %s; ignoring mask",
                ocean_mask.shape,
                data.shape[-2:],
            )
    return drawn


def nc_overlay_classes(
    file_path: Path, var_name: str | None = None, ocean_mask: np.ndarray | None = None
) -> tuple[ValueClass, ...]:
    """The colour classes of a NetCDF variable, from the values it draws on all its time steps.

    One set of classes for the variable, so that a value keeps its colour from one time step
    to the next. They share out the values of the cells the map draws (``ocean_mask`` as in
    ``load_netcdf_overlay``): classes spread evenly over the file's range would be set by land
    cells and by the season of the highest values, and would leave an ordinary step in one
    colour. Every step counts, so no step holds a value the classes lack.

    Worked out once per file, variable and mask: the map is redrawn on every animation step.
    The read is the one ``load_netcdf_overlay`` makes on each redraw (the whole variable).
    Empty when the file cannot be read; the overlay then takes its classes from the cells drawn,
    and the file is read again the next time.
    """
    mask_shape, mask_bytes = None, b""
    if ocean_mask is not None:
        mask = np.ascontiguousarray(ocean_mask, dtype=bool)
        mask_shape, mask_bytes = mask.shape, mask.tobytes()
    try:
        return _nc_overlay_classes(str(file_path), var_name, mask_shape, mask_bytes)
    except (OSError, KeyError, ValueError, IndexError) as exc:
        _log.warning("Failed to work out the colour classes of %s: %s", file_path, exc)
        return ()


@lru_cache(maxsize=32)
def _nc_overlay_classes(
    file_path_str: str,
    var_name: str | None,
    mask_shape: tuple[int, ...] | None,
    mask_bytes: bytes,
) -> tuple[ValueClass, ...]:
    # Raises where the file cannot be read: lru_cache keeps a result, not an error.
    return _classes_of(file_path_str, var_name, mask_shape, mask_bytes, steps=False)


@lru_cache(maxsize=8)
def _nc_overlay_step_classes(
    file_path_str: str,
    var_name: str | None,
    mask_shape: tuple[int, ...],
    mask_bytes: bytes,
) -> tuple[ValueClass, ...]:
    # A cache of its own: every view a reader takes is another entry, and working out a
    # map's classes reads every time step of its file. In the whole maps' cache the views
    # would push those out, and a reader who never asked for a view would pay for it.
    return _classes_of(file_path_str, var_name, mask_shape, mask_bytes, steps=True)


def _classes_of(
    file_path_str: str,
    var_name: str | None,
    mask_shape: tuple[int, ...] | None,
    mask_bytes: bytes,
    steps: bool,
) -> tuple[ValueClass, ...]:
    """Classes over every time step of the cells the mask keeps: equal steps, or an even share
    of the distinct values."""
    mask = None
    if mask_shape is not None:
        mask = np.frombuffer(mask_bytes, dtype=bool).reshape(mask_shape)
    with xr.open_dataset(Path(file_path_str)) as ds:
        frames = _overlay_frames(ds, var_name)
    if frames is None:
        return ()
    values = frames.astype(float)
    drawn = values[_drawn(values, mask)]
    return tuple(step_classes(drawn) if steps else value_classes(drawn))


def view_bounds(bounds: Any) -> tuple[float, float, float, float] | None:
    """A map view's corners as (west, south, east, north), or None for anything else.

    The bounds are an input the browser sets (``{"sw": [lon, lat], "ne": [lon, lat]}``, the map
    widget's view state), so they are checked: two corners of two finite numbers each, the
    southern one not north of the northern one. West may be greater than east: that is a view
    across the date line. Longitudes are brought into -180..180 (a map dragged round the world
    reports them beyond), and a view a whole turn wide is every longitude.
    """
    try:
        (west, south), (east, north) = bounds["sw"], bounds["ne"]
        west, south, east, north = (float(v) for v in (west, south, east, north))
    except (TypeError, KeyError, ValueError):
        return None
    if not all(np.isfinite(v) for v in (west, south, east, north)) or south > north:
        return None
    if east - west >= 360.0:
        return -180.0, south, 180.0, north
    return _wrap_lon(west), south, _wrap_lon(east), north


def _wrap_lon(lon: Any) -> Any:
    """Longitude in -180..180; 180 itself stays 180, so a view's eastern edge is not moved west."""
    wrapped = (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0
    wrapped = np.where((wrapped == -180.0) & (np.asarray(lon, dtype=float) > 0), 180.0, wrapped)
    return float(wrapped) if np.ndim(wrapped) == 0 else wrapped


def cells_in_view(lat_2d: np.ndarray, lon_2d: np.ndarray, bounds: Any) -> np.ndarray:
    """Which cells have their centre inside the map view (an edge counts); none for no bounds."""
    lat = np.asarray(lat_2d, dtype=float)
    corners = view_bounds(bounds)
    if corners is None:
        return np.zeros(lat.shape, dtype=bool)
    west, south, east, north = corners
    lon = _wrap_lon(np.asarray(lon_2d, dtype=float))
    if east - west >= 360.0:
        in_lon = np.isfinite(lon)
    else:
        # Measured eastward from the view's western edge: the date line written as 180 or as
        # -180 is then one place, and a view across it needs no case of its own.
        in_lon = (lon - west) % 360.0 <= (east - west) % 360.0
    return (lat >= south) & (lat <= north) & in_lon


def nc_overlay_view_classes(
    file_path: Path,
    var_name: str | None,
    bounds: Any,
    ocean_mask: np.ndarray | None = None,
    fallback_lat: np.ndarray | None = None,
    fallback_lon: np.ndarray | None = None,
    var_lat: str = "lat",
    var_lon: str = "lon",
) -> tuple[ValueClass, ...]:
    """The colour classes of a NetCDF variable for a map view: equal steps over its values.

    The whole map's classes (``nc_overlay_classes``) share out all its cells, so a water body of
    few cells gets one colour, whatever happens inside it. These are classes of equal width
    between the lowest and the highest value of the cells in view (``grid_classes.step_classes``):
    equal steps and not an even share, because a view of a small water body always holds its
    larger neighbour too, and an even share would give the neighbour most of the colours again.
    Every time step of the cells in view counts, so colours still hold from one step to the
    next, and the end classes are open, so the cells outside the view are drawn too.

    ``bounds`` is the map widget's view (see ``view_bounds``); the other arguments are those of
    ``load_netcdf_overlay``, which places the cells the same way. Empty when the view holds no
    drawn cell or one value only, when the bounds are not bounds, and when the file cannot be
    read: the caller then keeps the whole map's classes.
    """
    if view_bounds(bounds) is None:
        return ()
    try:
        with xr.open_dataset(file_path) as ds:
            sel_var = _overlay_var(ds, var_name)
            if not sel_var:
                return ()
            shape = tuple(int(n) for n in ds[sel_var].shape[-2:])
            olat, olon = _named_coords(ds, var_lat, var_lon, fallback_lat, fallback_lon)
        if olat is None or olon is None:
            return ()
        in_view = cells_in_view(*_centres_2d(olat, olon, (shape[0], shape[1])), bounds)
        if in_view.shape != shape:
            return ()
        if ocean_mask is not None and ocean_mask.shape == shape:
            in_view &= ocean_mask.astype(bool)
        if not in_view.any():
            return ()
        mask = np.ascontiguousarray(in_view, dtype=bool)
        classes = _nc_overlay_step_classes(str(file_path), var_name, mask.shape, mask.tobytes())
    except (OSError, KeyError, ValueError, IndexError) as exc:
        _log.warning("Failed to work out the colour classes of %s in view: %s", file_path, exc)
        return ()
    return classes


@lru_cache(maxsize=16)
def list_nc_overlay_variables(file_path_str: str) -> dict[str, dict] | None:
    """Return per-variable metadata for a NetCDF overlay file.

    Results are cached by file path string so repeated reactive evaluations
    do not incur disk I/O.  Invalidate by restarting the app after file changes.

    Returns
    -------
    dict mapping variable name to metadata::

        {
            "Dinoflagellates": {
                "n_time": 24,
                "has_time": True,
                "vmin": 0.0,
                "vmax": 4500.3,
            },
            ...
        }

    Returns *None* on error or when no suitable 2-D+ data variable is found.
    """
    try:
        with xr.open_dataset(Path(file_path_str)) as ds:
            result: dict[str, dict] = {}
            for vn in ds.data_vars:
                if str(vn).lower() in _NC_COORD_NAMES:
                    continue
                da = ds[vn]
                if len(da.dims) < 2:
                    continue
                has_time = len(da.dims) > 2 and str(da.dims[0]).lower() in _NC_TIME_DIM_NAMES
                n_time = int(da.shape[0]) if has_time else 1
                vals = da.values.astype(float)
                valid = vals[~np.isnan(vals)]
                if len(valid) == 0:
                    continue
                result[str(vn)] = {
                    "n_time": n_time,
                    "has_time": has_time,
                    "vmin": float(valid.min()),
                    "vmax": float(valid.max()),
                }
        return result or None
    except (OSError, KeyError, ValueError) as exc:
        _log.warning("Failed to inspect NC file %s: %s", file_path_str, exc)
        return None


_LABEL_RE = re.compile(r"^\d+[A-Za-z]+_(.+)$")


def derive_map_label(filename: str, map_index: int) -> str:
    """Derive a human-readable label from an OSMOSE movement map filename."""
    stem = Path(filename).stem
    m = _LABEL_RE.match(stem)
    if not m:
        return f"Map {map_index}"
    label_part = m.group(1).replace("_", " ").title()
    if label_part.strip().isdigit():
        return f"Map {map_index}"
    return label_part
