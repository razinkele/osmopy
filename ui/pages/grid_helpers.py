"""Pure helper functions for the Grid configuration page.

These functions are free of Shiny reactive context (no ``input``, ``state``,
``ui.notification_show``, or ``reactive.*``) and can be imported/tested
independently of the Shiny runtime.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from osmose.logging import setup_logging
from osmose.maps.builder import GridSpec
from ui.pages.grid_common import (  # noqa: F401  (moved for UI analysis M3; importers use this module)
    CellOverlay,
    _compute_half_extents,
    _read_csv_auto_sep,
    _safe_resolve,
    cell_tip,
)
from ui.pages.grid_movement import (  # noqa: F401  (moved for UI analysis M3; importers use this module)
    MOVEMENT_PALETTE,
    _format_age_range,
    build_movement_cache,
    list_movement_species,
    parse_movement_steps,
)
from ui.pages.grid_overlays import (  # noqa: F401  (moved for UI analysis M3; importers use this module)
    _LABEL_RE,
    _NC_COORD_NAMES,
    _NC_TIME_DIM_NAMES,
    derive_map_label,
    list_nc_overlay_variables,
    load_csv_overlay,
    load_netcdf_overlay,
)

_log = setup_logging("osmose.grid.helpers")


def _find_config_file(rel_path: str, config_dir: Path | None = None) -> Path | None:
    """Search config_dir then examples dir for a relative path, with traversal protection.

    Returns the resolved Path if found, None otherwise.
    Logs traversal rejections as warnings. Does NOT log file-not-found —
    callers emit their own context-specific messages at the appropriate level.
    """
    search_dirs: list[Path] = []
    if config_dir and config_dir.is_dir():
        search_dirs.append(config_dir)
    search_dirs.append(Path(__file__).parent.parent.parent / "data" / "examples")

    for d in search_dirs:
        candidate = _safe_resolve(d, rel_path)
        if candidate is None:
            _log.warning("Path traversal rejected for root %s: %s", d, rel_path)
            continue
        if candidate.exists():
            return candidate
    return None


def load_mask(config: dict[str, str], config_dir: Path | None = None) -> np.ndarray | None:
    """Load a grid mask CSV from the config if available."""
    mask_path = config.get("grid.mask.file", "")
    if not mask_path:
        return None

    full_path = _find_config_file(mask_path, config_dir)
    if full_path is None:
        _log.warning("Mask file not found: %s", mask_path)
        return None

    try:
        return np.flipud(_read_csv_auto_sep(full_path).values)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        _log.warning("Mask file %s could not be parsed: %s", full_path, exc)
        return None
    except FileNotFoundError:
        _log.debug("Mask file not found: %s", full_path)
        return None
    except (OSError, ValueError) as exc:
        _log.warning("Failed to load mask %s: %s", full_path, exc)
        return None


def _overlay_label(rel_path: str) -> str:
    """Generate a human-readable label from an overlay file path."""
    stem = Path(rel_path).stem.lower()
    if "ltl" in stem or ("ltlbiomass" in stem.replace("_", "").replace("-", "")):
        return "LTL Biomass"
    if "backgroundspecies" in stem.replace("_", "").replace("-", ""):
        return "Background Species"
    if "mpa" in stem or ("marine" in stem and "protected" in stem):
        return stem.replace("_", " ").replace("-", " ").title()
    if "distrib" in stem or ("fishing" in stem and "distrib" in stem):
        return "Fishing Distribution"
    if "fishing" in stem:
        return "Fishing"
    return stem.replace("_", " ").replace("-", " ").title()


# Config keys whose file values are not displayable spatial grids. Lowercase: the config reader
# lowercases every key, so a camelCase prefix ("movement.initialAge.") would never match.
_OVERLAY_SKIP_PREFIXES = (
    "grid.",
    "osmose.configuration.",
    "simulation.restart",
    "predation.accessibility",
    "fisheries.catchability",
    "fisheries.discards",
    "movement.file.map",  # species distribution maps: labelled with their species below
    "movement.species.map",
    "movement.initialage.",
    "movement.lastage.",
    "movement.steps.",
    "movement.distribution.",
)


def overlay_file_choices(cfg: dict[str, str], cfg_dir: Path | None) -> dict[str, str]:
    """The Grid page's overlay files: resolved path -> label, in display order.

    Every ``.nc``/``.csv`` the config names (minus the non-grid keys above and seasonal files),
    then each species distribution map labelled with its species, then any ``mpa/*.csv`` the
    config does not name. A file named by several keys appears once, under its first label;
    a path that resolves outside ``cfg_dir`` is left out. The page adds the grid-extent and
    movement-animation entries around these.
    """
    if not cfg_dir or not cfg_dir.is_dir():
        return {}
    choices: dict[str, str] = {}

    def add(val: str, label: str) -> None:
        try:
            resolved = _safe_resolve(cfg_dir, val)
        except (OSError, RuntimeError, ValueError):  # e.g. a symlink loop (RuntimeError on 3.12)
            return  # skip this file, keep the rest
        if resolved is not None:
            choices.setdefault(str(resolved), label)

    for key, val in sorted(cfg.items()):
        if not val or not isinstance(val, str) or not val.endswith((".nc", ".csv")):
            continue
        if key.startswith(_OVERLAY_SKIP_PREFIXES) or "season" in key:
            continue
        add(val, _overlay_label(val))

    for key, val in sorted(cfg.items()):
        if not key.startswith("movement.file.map") or not val or not val.endswith(".csv"):
            continue
        species = cfg.get(f"movement.species.map{key.removeprefix('movement.file.map')}", "")
        add(val, f"{species}: {_overlay_label(val)}" if species else _overlay_label(val))

    mpa_dir = cfg_dir / "mpa"
    if mpa_dir.is_dir():
        for mpa_file in sorted(mpa_dir.glob("*.csv")):
            choices.setdefault(
                str(mpa_file.resolve()), f"MPA: {mpa_file.stem.replace('_', ' ').title()}"
            )
    return choices


def discover_spatial_files(
    cfg: dict[str, str],
    cfg_dir: Path | None,
) -> dict[str, dict[str, list[dict]] | list[dict]]:
    """Discover all spatial files (CSV/NC) from an OSMOSE config.

    Returns ``{"movement": {species: [entries]}, "fishing": [entries], "other": [entries]}``
    where each entry is ``{"path": Path, "label": str, ...}``.
    """
    movement: dict[str, list[dict]] = {}
    fishing: list[dict] = []
    other: list[dict] = []

    if not cfg_dir or not cfg_dir.is_dir():
        return {"movement": movement, "fishing": fishing, "other": other}

    seen_paths: set[str] = set()

    skip_prefixes = (
        "grid.",
        "osmose.configuration.",
        "simulation.restart",
        "predation.accessibility",
        "fisheries.catchability",
        "fisheries.discards",
        "fisheries.movement.file.map",
        "movement.file.map",
        "movement.species.map",
        "movement.initialage.",
        "movement.lastage.",
        "movement.steps.",
        "movement.distribution.",
    )

    # Pass 1: general spatial files (non-movement, non-fishing)
    for key, val in sorted(cfg.items()):
        if not val or not isinstance(val, str):
            continue
        if not val.endswith((".nc", ".csv")):
            continue
        if key.startswith(skip_prefixes) or "season" in key:
            continue
        try:
            resolved = _safe_resolve(cfg_dir, val)
        except Exception:
            continue
        if resolved is None or not resolved.exists():
            continue
        path_id = str(resolved)
        if path_id in seen_paths:
            continue
        seen_paths.add(path_id)
        other.append({"path": resolved, "label": _overlay_label(val)})

    # Pass 2: movement maps grouped by species
    for key, val in sorted(cfg.items()):
        if not key.startswith("movement.file.map") or not val:
            continue
        if val.lower() in ("null", "none") or not val.endswith(".csv"):
            continue
        try:
            resolved = _safe_resolve(cfg_dir, val)
        except Exception:
            continue
        if resolved is None or not resolved.exists():
            continue
        path_id = str(resolved)
        if path_id in seen_paths:
            continue
        seen_paths.add(path_id)
        idx = key[len("movement.file.map") :]
        species = cfg.get(f"movement.species.map{idx}", "unknown")
        min_age = cfg.get(f"movement.initialage.map{idx}")
        age_range = (
            _format_age_range(min_age, cfg.get(f"movement.lastage.map{idx}"))
            if min_age is not None
            else ""
        )
        steps_raw = cfg.get(f"movement.steps.map{idx}", "")
        n_steps = len([s for s in steps_raw.split(";") if s.strip()]) if steps_raw else 0
        label = derive_map_label(val, int(idx) if idx.isdigit() else 0)
        movement.setdefault(species, []).append(
            {
                "path": resolved,
                "label": label,
                "age": age_range,
                "steps": n_steps,
            }
        )

    # Pass 3: fishing distribution maps
    for key, val in sorted(cfg.items()):
        if not key.startswith("fisheries.movement.file.map") or not val:
            continue
        if not val.endswith(".csv"):
            continue
        try:
            resolved = _safe_resolve(cfg_dir, val)
        except Exception:
            continue
        if resolved is None or not resolved.exists():
            continue
        path_id = str(resolved)
        if path_id in seen_paths:
            continue
        seen_paths.add(path_id)
        fishing.append({"path": resolved, "label": f"Fishing: {_overlay_label(val)}"})

    # Pass 4: MPA directory scan
    mpa_dir = cfg_dir / "mpa"
    if mpa_dir.is_dir():
        for mpa_file in sorted(mpa_dir.glob("*.csv")):
            path_id = str(mpa_file.resolve())
            if path_id not in seen_paths:
                seen_paths.add(path_id)
                other.append(
                    {
                        "path": mpa_file.resolve(),
                        "label": f"MPA: {mpa_file.stem.replace('_', ' ').title()}",
                    }
                )

    return {"movement": movement, "fishing": fishing, "other": other}


def _zoom_for_span(span: float, default: float = 5.0) -> float:
    """Compute deck.gl zoom level to fit a geographic span in degrees."""
    if span <= 0:
        return default
    return max(1.0, min(15.0, math.log2(360 / span) - 0.5))


def build_grid_layers(
    ul_lat: float,
    ul_lon: float,
    lr_lat: float,
    lr_lon: float,
    nx: int,
    ny: int,
    is_dark: bool = False,
    mask: np.ndarray | None = None,
) -> list[dict]:
    """Build deck.gl layers for the grid preview.

    Uses PolygonLayer with exact lat/lon rectangles per cell —
    handles non-square grids correctly in geographic coordinates.
    """
    from shiny_deckgl import polygon_layer  # type: ignore[import-untyped]

    layers = []

    if ul_lat == 0 and ul_lon == 0 and lr_lat == 0 and lr_lon == 0:
        return layers

    # Grid boundary outline
    boundary = [
        {
            "polygon": [
                [ul_lon, ul_lat],
                [lr_lon, ul_lat],
                [lr_lon, lr_lat],
                [ul_lon, lr_lat],
            ],
        }
    ]
    layers.append(
        polygon_layer(
            "grid-extent",
            data=boundary,
            getPolygon="@@=d.polygon",
            getFillColor=[0, 0, 0, 0],
            getLineColor=[232, 168, 56, 220],
            getLineWidth=2,
            lineWidthMinPixels=2,
            filled=False,
            stroked=True,
            pickable=False,
        )
    )

    # Individual grid cells as lat/lon rectangles — vectorised via GridSpec.cell_polygons
    if nx > 0 and ny > 0:
        col_arr = np.arange(nx)
        row_arr = np.arange(ny)
        gs = GridSpec(
            nlon=nx,
            nlat=ny,
            upleft_lat=ul_lat,
            upleft_lon=ul_lon,
            lowright_lat=lr_lat,
            lowright_lon=lr_lon,
        )
        corners = gs.cell_polygons()  # (ny, nx, 4, 2) in [UL,UR,LR,LL] / [lon,lat]
        lo0g = corners[:, :, 0, 0]
        la0g = corners[:, :, 0, 1]
        lo1g = corners[:, :, 1, 0]
        la1g = corners[:, :, 2, 1]

        if mask is not None:
            mny = min(mask.shape[0], ny)
            mnx = min(mask.shape[1], nx)
            land_g = np.zeros((ny, nx), dtype=bool)
            land_g[:mny, :mnx] = mask[:mny, :mnx] < 0
        else:
            land_g = np.zeros((ny, nx), dtype=bool)

        lo0f = lo0g.ravel()
        lo1f = lo1g.ravel()
        la0f = la0g.ravel()
        la1f = la1g.ravel()
        rows_f = np.repeat(row_arr, nx)
        cols_f = np.tile(col_arr, ny)
        land_f = land_g.ravel()

        ocean_cells = [
            {
                "polygon": [
                    [float(lo0f[i]), float(la0f[i])],
                    [float(lo1f[i]), float(la0f[i])],
                    [float(lo1f[i]), float(la1f[i])],
                    [float(lo0f[i]), float(la1f[i])],
                ],
                "row": int(rows_f[i]),
                "col": int(cols_f[i]),
                "type": "ocean",
                "tip": cell_tip(int(rows_f[i]), int(cols_f[i]), "ocean"),
            }
            for i in range(len(land_f))
            if not land_f[i]
        ]
        land_cells = [
            {
                "polygon": [
                    [float(lo0f[i]), float(la0f[i])],
                    [float(lo1f[i]), float(la0f[i])],
                    [float(lo1f[i]), float(la1f[i])],
                    [float(lo0f[i]), float(la1f[i])],
                ],
                "row": int(rows_f[i]),
                "col": int(cols_f[i]),
                "type": "land",
                "tip": cell_tip(int(rows_f[i]), int(cols_f[i]), "land"),
            }
            for i in range(len(land_f))
            if land_f[i]
        ]

        # Ocean cells
        if ocean_cells:
            fill = [30, 120, 180, 90] if is_dark else [20, 100, 180, 70]
            stroke = [56, 201, 177, 140] if is_dark else [43, 168, 158, 120]
            layers.append(
                polygon_layer(
                    "grid-ocean",
                    data=ocean_cells,
                    getPolygon="@@=d.polygon",
                    getFillColor=fill,
                    getLineColor=stroke,
                    getLineWidth=1,
                    lineWidthMinPixels=1,
                    filled=True,
                    stroked=True,
                    pickable=True,
                )
            )

        # Land cells
        if land_cells:
            fill = [80, 65, 45, 100] if is_dark else [190, 170, 140, 90]
            stroke = [100, 80, 60, 100] if is_dark else [160, 140, 110, 80]
            layers.append(
                polygon_layer(
                    "grid-land",
                    data=land_cells,
                    getPolygon="@@=d.polygon",
                    getFillColor=fill,
                    getLineColor=stroke,
                    getLineWidth=1,
                    lineWidthMinPixels=1,
                    filled=True,
                    stroked=True,
                    pickable=True,
                )
            )

    return layers


def load_netcdf_grid(
    config: dict[str, str],
    config_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load lat, lon, mask arrays from a NetCDF grid file.

    Returns (lat, lon, mask) 2D arrays or None if unavailable.
    """
    nc_path = config.get("grid.netcdf.file", "")
    if not nc_path:
        return None

    full_path = _find_config_file(nc_path, config_dir)
    if full_path is None:
        _log.debug("NetCDF grid file not found: %s", nc_path)
        return None

    try:
        var_lat = config.get("grid.var.lat", "lat")
        var_lon = config.get("grid.var.lon", "lon")
        var_mask = config.get("grid.var.mask", "mask")
        with xr.open_dataset(full_path) as ds:
            lat = ds[var_lat].values
            lon = ds[var_lon].values
            mask = ds[var_mask].values
        return lat, lon, mask
    except (OSError, KeyError) as exc:
        _log.warning("Failed to load NetCDF grid %s: %s", full_path, exc)
        return None


def build_netcdf_grid_layers(
    lat: np.ndarray,
    lon: np.ndarray,
    mask: np.ndarray,
    is_dark: bool = False,
) -> tuple[list[dict], dict]:
    """Build deck.gl layers from 2D NetCDF grid arrays.

    Returns (layers, view_state) tuple.
    """
    from shiny_deckgl import polygon_layer  # type: ignore[import-untyped]

    if lat.ndim == 1 and lon.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    ny, nx = lat.shape
    layers = []

    # Precompute cell step sizes (handle single-row/col degenerate grids)
    lat_step = abs(float(lat[0, 0] - lat[min(1, ny - 1), 0]))
    lon_step = abs(float(lon[0, 0] - lon[0, min(1, nx - 1)]))
    if lat_step == 0:
        lat_step = lon_step if lon_step > 0 else 1.0
    if lon_step == 0:
        lon_step = lat_step if lat_step > 0 else 1.0

    # Compute cell boundaries from center points (half-step between neighbors)
    def _cell_polygon(row: int, col: int) -> list[list[float]]:
        """Build polygon corners for a cell from neighboring center points."""
        clat = float(lat[row, col])
        clon = float(lon[row, col])
        # Half-step to neighbors (or mirror at edges)
        dlat = float(lat[min(row + 1, ny - 1), col] - lat[max(row - 1, 0), col]) / 2
        dlon = float(lon[row, min(col + 1, nx - 1)] - lon[row, max(col - 1, 0)]) / 2
        if row == 0 or row == ny - 1:
            dlat *= 2
        if col == 0 or col == nx - 1:
            dlon *= 2
        # Fallback for degenerate single-row/col grids
        if dlat == 0:
            dlat = lon_step * (1 if lat[0, 0] >= lat[min(1, ny - 1), 0] else -1)
        if dlon == 0:
            dlon = lat_step
        hlat = abs(dlat) / 2
        hlon = abs(dlon) / 2
        return [
            [clon - hlon, clat + hlat],
            [clon + hlon, clat + hlat],
            [clon + hlon, clat - hlat],
            [clon - hlon, clat - hlat],
        ]

    # Grid boundary from outer edges (uses precomputed steps — safe for single-row/col)
    ul_lat = float(lat.max()) + lat_step / 2
    ul_lon = float(lon.min()) - lon_step / 2
    lr_lat = float(lat.min()) - lat_step / 2
    lr_lon = float(lon.max()) + lon_step / 2

    boundary = [
        {
            "polygon": [
                [ul_lon, ul_lat],
                [lr_lon, ul_lat],
                [lr_lon, lr_lat],
                [ul_lon, lr_lat],
            ]
        }
    ]
    layers.append(
        polygon_layer(
            "grid-extent",
            data=boundary,
            getPolygon="@@=d.polygon",
            getFillColor=[0, 0, 0, 0],
            getLineColor=[232, 168, 56, 220],
            getLineWidth=2,
            lineWidthMinPixels=2,
            filled=False,
            stroked=True,
            pickable=False,
        )
    )

    ocean_cells = []
    land_cells = []

    # Vectorized polygon computation — avoids O(ny*nx) Python loop for large grids.
    lat_f = lat.astype(float)
    lon_f = lon.astype(float)

    hlat, hlon = _compute_half_extents(lat, lon)

    # Build polygon corner arrays: shape (ny, nx, 4, 2) in [lon, lat] order
    polys = np.stack(
        [
            np.stack([lon_f - hlon, lat_f + hlat], axis=-1),  # top-left
            np.stack([lon_f + hlon, lat_f + hlat], axis=-1),  # top-right
            np.stack([lon_f + hlon, lat_f - hlat], axis=-1),  # bottom-right
            np.stack([lon_f - hlon, lat_f - hlat], axis=-1),  # bottom-left
        ],
        axis=2,
    )
    polys_list = polys.tolist()  # nested Python lists for JSON serialization

    ocean_mask = mask > 0
    for r, c in zip(*np.where(ocean_mask)):
        ocean_cells.append(
            {
                "polygon": polys_list[r][c],
                "row": int(r),
                "col": int(c),
                "type": "ocean",
                "tip": cell_tip(int(r), int(c), "ocean"),
            }
        )
    for r, c in zip(*np.where(~ocean_mask)):
        land_cells.append(
            {
                "polygon": polys_list[r][c],
                "row": int(r),
                "col": int(c),
                "type": "land",
                "tip": cell_tip(int(r), int(c), "land"),
            }
        )

    if ocean_cells:
        fill = [30, 120, 180, 90] if is_dark else [20, 100, 180, 70]
        stroke = [56, 201, 177, 140] if is_dark else [43, 168, 158, 120]
        layers.append(
            polygon_layer(
                "grid-ocean",
                data=ocean_cells,
                getPolygon="@@=d.polygon",
                getFillColor=fill,
                getLineColor=stroke,
                getLineWidth=1,
                lineWidthMinPixels=1,
                filled=True,
                stroked=True,
                pickable=True,
            )
        )

    if land_cells:
        fill = [80, 65, 45, 100] if is_dark else [190, 170, 140, 90]
        stroke = [100, 80, 60, 100] if is_dark else [160, 140, 110, 80]
        layers.append(
            polygon_layer(
                "grid-land",
                data=land_cells,
                getPolygon="@@=d.polygon",
                getFillColor=fill,
                getLineColor=stroke,
                getLineWidth=1,
                lineWidthMinPixels=1,
                filled=True,
                stroked=True,
                pickable=True,
            )
        )

    center_lat = (ul_lat + lr_lat) / 2
    center_lon = (ul_lon + lr_lon) / 2
    span = max(abs(ul_lat - lr_lat), abs(lr_lon - ul_lon))
    zoom = _zoom_for_span(span)
    view_state = {"latitude": center_lat, "longitude": center_lon, "zoom": zoom}

    return layers, view_state


def make_legend(entries: list[dict], **kwargs) -> dict:
    """Create a deck.gl legend widget (shiny_deckgl ``layer_legend_widget``).

    The pinned shiny_deckgl (>=1.16.1) exports ``layer_legend_widget`` publicly;
    the pre-1.9.2 ``deck_legend_control`` fallback is gone.
    """
    from shiny_deckgl import layer_legend_widget  # type: ignore[import-untyped]

    return layer_legend_widget(entries=entries, **kwargs)


def _z_nan_to_none(data):
    """Nested-list copy of a 2-D array with non-finite cells → ``None``.

    shinywidgets serialises figures with ``json(allow_nan=False)``, which rejects
    NaN/inf; plotly renders ``None`` as a gap, which is what we want for land cells.
    """
    import numpy as np

    return [[(float(v) if np.isfinite(v) else None) for v in row] for row in data]


def make_spatial_map(
    ds,
    var_name: str,
    time_idx: int = 0,
    title: str | None = None,
    template: str = "osmose",
    species=None,
):
    """Create a Plotly imshow heatmap from a spatial xarray Dataset.

    A species dimension (engine spatial output is ``(time, species, lat, lon)``)
    is collapsed by ``spatial_slice_2d``: summed across species when ``species``
    is None, or a single species selected by name/index.
    """
    import plotly.express as px

    from osmose.spatial_series import spatial_slice_2d

    data = spatial_slice_2d(ds, var_name, time_index=time_idx, species=species)
    # Land cells are NaN; plotly renders NaN as gaps, but shinywidgets serialises
    # the figure with json(allow_nan=False) which rejects NaN — hand it None instead.
    z = _z_nan_to_none(data)
    lat = ds["lat"].values
    lon = ds["lon"].values
    fig = px.imshow(
        z,
        x=lon,
        y=lat,
        origin="lower",
        color_continuous_scale="Viridis",
        labels={"x": "Longitude", "y": "Latitude", "color": var_name},
        title=title or f"{var_name} (t={time_idx})",
    )
    fig.update_layout(template=template)
    return fig


def make_diff_map(
    diff_array,
    lat,
    lon,
    *,
    var_name: str,
    title: str | None = None,
    template: str = "osmose",
):
    """Diverging RdBu map of a precomputed ``B − A`` diff array, centered at zero.

    Array-input sibling of :func:`make_spatial_map` (which is dataset-input). The
    caller supplies ``lat``/``lon`` (use ``osmose.spatial_series.grid_latlon`` so the
    axes match the diff array). Returns an empty-state figure when no cell is finite;
    an EPS floor keeps a valid colorbar when every finite cell is 0 (identical runs).
    """
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go

    data = np.asarray(diff_array, dtype=float)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return go.Figure().update_layout(
            title={"text": title or f"Δ {var_name} (no data)"}, template=template
        )
    half = max(float(np.abs(finite).max()), 1e-9)
    fig = px.imshow(
        _z_nan_to_none(data),
        x=np.asarray(lon),
        y=np.asarray(lat),
        origin="lower",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0.0,
        zmin=-half,
        zmax=half,
        labels={"x": "Longitude", "y": "Latitude", "color": f"Δ {var_name}"},
        title=title or f"Δ {var_name} (B−A)",
    )
    fig.update_layout(template=template)
    return fig


def camera_to_send(
    last: tuple | None, load: int, view_state: dict, frame: Any = None
) -> tuple[dict | None, tuple]:
    """The view to send to the map (None: leave the camera alone), and what to remember.

    Sent with every redraw, the grid's view takes the reader back out of whatever they had
    zoomed to, on each time step, overlay or change of colour classes. So it is sent once per
    grid and load: ``last`` is the second value of the previous call (None before the first),
    ``load`` counts the loads, and ``frame`` is where the grid lies (its corners). The frame
    is part of what is remembered because two grids can share a view: the view is the grid's
    centre and its longer side, so moving both short sides by as much leaves it unchanged.
    """
    key = (
        load,
        json.dumps(view_state, sort_keys=True, default=str),
        json.dumps(frame, default=str),
    )
    return (None if key == last else view_state), key


async def send_map_update(
    widget: Any,
    session: Any,
    *,
    layers: list[dict],
    widgets: list[dict],
    camera: dict | None = None,
    duration: int = 800,
    on_camera_sent: Callable[[], None] | None = None,
) -> None:
    """Send the map its layers and widgets, and the camera, when one is given, apart from them.

    ``MapWidget.update`` can carry a view, but a large update reaches the browser as a pointer
    to a payload it then fetches, and the widget serves the latest payload there. A redraw
    sent before that fetch replaces the payload, so a view inside the first update would never
    arrive, and the view is sent only once (``camera_to_send``). Its own message is small and
    is never replaced.

    ``on_camera_sent`` is called as soon as the camera's message is out, before the layers go:
    an update of the layers that then fails leaves the camera sent all the same, and a caller
    that remembered it only after the whole update would send it again with the next redraw.
    """
    if camera is not None:
        await widget.fly_to(
            session,
            camera["longitude"],
            camera["latitude"],
            camera.get("zoom"),
            camera.get("pitch"),
            camera.get("bearing"),
            duration=duration,
        )
        if on_camera_sent is not None:
            on_camera_sent()
    await widget.update(session, layers=layers, widgets=widgets)


def reset_view_widget_for(view_state: dict, placement: str = "top-right") -> dict:
    """deck.gl ResetViewWidget that resets to ``view_state``.

    Without an explicit ``initialViewState`` the widget falls back to the Deck's own, which
    shiny_deckgl's MapLibre-interleaved map leaves unset: clicking it threw "Invalid LngLat
    object: (NaN, NaN)" (seen 2026-11-22). Pass the view the map was framed with.
    """
    from shiny_deckgl import reset_view_widget  # type: ignore[import-untyped]

    return reset_view_widget(
        placement=placement, initialViewState={"pitch": 0, "bearing": 0, **view_state}
    )
