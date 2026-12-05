"""Grid page overlays: CSV and NetCDF overlay loading, NetCDF variable listing, map labels."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from osmose.logging import setup_logging
from ui.pages.grid_common import (
    CellOverlay,
    _compute_half_extents,
    _read_csv_auto_sep,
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
            # --- Select variable ---
            if var_name and var_name in ds.data_vars:
                sel_var = var_name
            else:
                sel_var = next(
                    (vn for vn in ds.data_vars if len(ds[vn].dims) >= 2),
                    None,
                )
            if not sel_var:
                return None

            da = ds[sel_var]

            # --- Slice time dimension if present ---
            has_time = len(da.dims) > 2 and str(da.dims[0]).lower() in _NC_TIME_DIM_NAMES
            if has_time:
                t_idx = max(0, min(time_step, da.shape[0] - 1))
                data_vals = da.values[t_idx]
            elif da.values.ndim > 2:
                data_vals = da.values[0]
            else:
                data_vals = da.values

            # --- Resolve lat/lon arrays (try several common names) ---
            _LAT_NAMES = (var_lat, "lat", "latitude", "nav_lat", "LAT", "Latitude")
            _LON_NAMES = (var_lon, "lon", "longitude", "nav_lon", "LON", "Longitude")
            olat = next((ds[n].values for n in _LAT_NAMES if n in ds), fallback_lat)
            olon = next((ds[n].values for n in _LON_NAMES if n in ds), fallback_lon)

        if olat is None or olon is None:
            return None

        data_f = data_vals.astype(float)
        ony, onx = data_f.shape

        # --- Expand 1-D lat/lon to 2-D ---
        if olat.ndim == 1:
            lat_2d = np.broadcast_to(olat[:, np.newaxis], (ony, onx)).copy()
            lon_2d = np.broadcast_to(olon[np.newaxis, :], (ony, onx)).copy()
        else:
            lat_2d = olat[:ony, :onx].astype(float)
            lon_2d = olon[:ony, :onx].astype(float)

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
        valid_mask = ~np.isnan(data_f)
        if ocean_mask is not None:
            if ocean_mask.shape == data_f.shape:
                valid_mask &= ocean_mask.astype(bool)
            else:
                _log.warning(
                    "Overlay mask shape %s does not match NC data shape %s; ignoring mask",
                    ocean_mask.shape,
                    data_f.shape,
                )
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

        cells = []
        for i, (r_idx, c_idx) in enumerate(zip(*np.where(valid_mask))):
            cells.append(
                {
                    "polygon": polys_list[r_idx][c_idx],
                    "value": float(valid_vals[i]),
                    "fill": rgba_valid[i].tolist(),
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
