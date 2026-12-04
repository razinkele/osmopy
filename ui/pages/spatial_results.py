"""Spatial Results page — post-run spatial output visualization."""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from shiny import reactive, render, ui
from shiny.types import SilentException
from shiny_deckgl import (  # type: ignore[import-untyped]
    CARTO_DARK,
    CARTO_POSITRON,
    MapWidget,
    compass_widget,
    data_filter_extension,
    fullscreen_widget,
    polygon_layer,
    scale_widget,
    timeline_control,
    timeline_server,
    zoom_widget,
)
from shinywidgets import output_widget  # type: ignore[import-untyped]

from osmose.logging import setup_logging
from osmose.results import OsmoseResults
from osmose.spatial_series import cell_timeseries_from_dataset, spatial_slice_2d
from ui.components.collapsible import collapsible_card_header, expand_tab
from ui.components.live_figure import live_plotly
from ui.components.renderer_badge import renderer_badge
from ui.pages.grid_helpers import (
    _zoom_for_span,
    make_legend,
    make_spatial_map,
    reset_view_widget_for,
)
from ui.pages.spatial_colors import (
    PALETTE_LABELS,
    SCALE_LABELS,
    bin_colors,
    legend_entries,
    percentile_range,
    series_edges,
    series_values,
)
from ui.state import AppState, get_theme_mode

_log = setup_logging("osmose.spatial_results")

# Map NC filename patterns to human-readable labels
_NC_LABELS: dict[str, str] = {
    "ltl": "LTL",
    "biomass": "Biomass",
    "abundance": "Abundance",
    "yield": "Yield",
    "size": "Size",
    "meantl": "Trophic Level",
}


def _empty_live() -> go.Figure:
    return go.Figure(layout={"template": "osmose"})


def _nc_label(filename: str) -> str:
    """Derive a human-readable label from a NetCDF output filename."""
    stem = Path(filename).stem.lower()
    for key, label in _NC_LABELS.items():
        if key.lower() in stem:
            return label
    return Path(filename).stem.replace("_", " ").title()


def _spatial_data_var(ds) -> str | None:
    """First data variable carrying time+lat+lon dims (engine spatial output is a
    single such variable, e.g. ``spatial_biomass``). Prefers a biomass variable."""
    candidates = [
        v for v in ds.data_vars if {"time", "lat", "lon"}.issubset({str(d) for d in ds[v].dims})
    ]
    if not candidates:
        return None
    for v in candidates:
        if "biomass" in str(v).lower():
            return v
    return candidates[0]


def _spatial_nc_files_in(out_dir: Path, nc_files: list[str]) -> list[str]:
    """The NetCDF files in ``out_dir`` that hold a map (a time+lat+lon variable).

    A run also writes non-spatial NetCDF (e.g. ``yieldByFishery``), which this page
    cannot draw. Checked by content, not name: engines name their map files differently.
    An unreadable file is skipped, not raised.
    """
    import xarray as xr

    keep = []
    for name in nc_files:
        try:
            with xr.open_dataset(Path(out_dir) / name) as ds:
                if _spatial_data_var(ds) is not None:
                    keep.append(name)
        except (OSError, ValueError, KeyError):
            _log.warning("Skipping unreadable NetCDF output %s", name, exc_info=True)
    return keep


def _empty_cell_fig(message: str, tmpl: str) -> go.Figure:
    """A blank chart carrying a centered guidance/empty-state message."""
    fig = go.Figure()
    fig.update_layout(
        template=tmpl,
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[
            {
                "text": message,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 14},
            }
        ],
    )
    return fig


def _get_var_name(ds, input) -> str | None:
    """Get the selected spatial variable name from the dataset."""
    var_names = [v for v in ds.data_vars if "lat" in ds[v].dims and "lon" in ds[v].dims]
    if not var_names:
        return None
    try:
        selected = input.spatial_species()
    except (SilentException, AttributeError):
        selected = "__all__"
    if selected == "__all__" or selected not in var_names:
        return "biomass" if "biomass" in var_names else var_names[0]
    return selected


def spatial_results_ui():
    spatial_map = MapWidget(
        "spatial_map",
        view_state={
            "latitude": 46.0,
            "longitude": -4.5,
            "zoom": 5,
            "pitch": 0,
            "bearing": 0,
        },
        style=CARTO_POSITRON,
        tooltip={
            "html": "({properties.row}, {properties.col})<br>Value: {properties.label}",
            "style": {"fontSize": "12px"},
        },
        controls=[],
    )

    return ui.div(
        expand_tab("Spatial Results", "spatial_results"),
        ui.layout_columns(
            ui.card(
                collapsible_card_header("Spatial Results", "spatial_results"),
                ui.output_ui("spatial_nc_selector"),
                ui.output_ui("spatial_var_selector"),
                ui.output_ui("spatial_species_dim_selector"),
                ui.output_ui("spatial_time_controls"),
                ui.layout_columns(
                    ui.input_select(
                        "spatial_palette", "Palette", PALETTE_LABELS, selected="viridis"
                    ),
                    ui.input_select(
                        "spatial_scale", "Colour scale", SCALE_LABELS, selected="quantile"
                    ),
                    col_widths=(6, 6),
                ),
                ui.input_slider(
                    "spatial_filter_pct",
                    "Show cells by value (percentile)",
                    min=0,
                    max=100,
                    value=(0, 100),
                    step=1,
                    post="%",
                ),
                ui.output_ui("spatial_scale_info"),
            ),
            ui.navset_card_tab(
                ui.nav_panel(
                    "Map View",
                    ui.div(
                        spatial_map.ui(height="100%"),
                        renderer_badge(),
                        class_="osm-grid-map-container",
                    ),
                ),
                ui.nav_panel(
                    "Flat View",
                    output_widget("spatial_flat_chart"),
                ),
                ui.nav_panel(
                    "Cell Series",
                    ui.div(
                        ui.output_ui("spatial_cell_controls"),
                        output_widget("spatial_cell_chart"),
                        class_="osm-cell-series-panel",
                    ),
                ),
            ),
            col_widths=[5, 7],
        ),
        class_="osm-split-layout",
        id="split_spatial_results",
    )


def spatial_results_server(input, output, session, state: AppState):
    """Server logic for the Spatial Results page."""
    _spatial_ds: reactive.Value = reactive.Value(None)  # xarray Dataset | None
    _spatial_nc_files: reactive.Value[list[str]] = reactive.Value([])
    _prev_output_dir: reactive.Value = reactive.Value(None)

    # Lightweight handle for map updates
    _map = MapWidget(
        "spatial_map",
        view_state={"latitude": 46.0, "longitude": -4.5, "zoom": 5},
        style=CARTO_POSITRON,
    )

    # ── Pill disabled state ──────────────────────────────────────
    @reactive.effect
    async def _toggle_pill():
        out_dir = state.output_dir.get()
        try:
            has_results = out_dir is not None and out_dir.exists()
        except OSError:
            has_results = False
        action = "remove" if has_results else "add"
        await session.send_custom_message(
            "toggle-spatial-pill",
            {"action": action},
        )

    # ── Auto-load NC files when output_dir changes ───────────────
    def _close_spatial_ds():
        """Close the previous xarray Dataset to release file handles."""
        old_ds = _spatial_ds.get()
        if old_ds is not None:
            try:
                old_ds.close()
            except Exception:
                _log.warning(
                    "Failed to close previous spatial dataset during swap",
                    exc_info=True,
                )

    @reactive.effect
    def _auto_load_spatial():
        out_dir = state.output_dir.get()
        if out_dir is None or not out_dir.exists():
            _close_spatial_ds()
            _spatial_ds.set(None)
            _spatial_nc_files.set([])
            return
        if out_dir == _prev_output_dir.get():
            return

        # Stage A: discover outputs
        try:
            res = OsmoseResults(out_dir, strict=False)
            nc_files = _spatial_nc_files_in(
                out_dir, [f for f in res.list_outputs() if f.endswith(".nc")]
            )
        except (OSError, ValueError, KeyError) as exc:
            _log.error("Failed to discover spatial outputs: %s", exc, exc_info=True)
            _spatial_ds.set(None)
            _spatial_nc_files.set([])
            ui.notification_show(
                f"Failed to load spatial outputs: {exc}", type="error", duration=15
            )
            return

        _prev_output_dir.set(out_dir)
        _spatial_nc_files.set(nc_files)

        # Stage B: open initial NC file
        if nc_files:
            try:
                new_ds = res.read_netcdf(nc_files[0])
            except (OSError, ValueError, KeyError) as exc:
                _log.error("Failed to open initial spatial file: %s", exc, exc_info=True)
                _spatial_ds.set(None)
                ui.notification_show(
                    f"Failed to open {nc_files[0]}: {exc}", type="error", duration=15
                )
                return
            _close_spatial_ds()
            _spatial_ds.set(new_ds)

    # ── NC file selector ─────────────────────────────────────────
    @render.ui
    def spatial_nc_selector():
        nc_files = _spatial_nc_files.get()
        if not nc_files:
            out_dir = state.output_dir.get()
            if out_dir is None or not out_dir.exists():
                msg = "No spatial outputs available. Run a simulation first."
            else:
                msg = (
                    "This run wrote no map outputs. Set output.spatial.enabled and "
                    "output.spatial.biomass.enabled (or .abundance / .yield.biomass) "
                    "to true in the Advanced tab and run again. The C# engine does "
                    "not write map outputs yet."
                )
            return ui.p(
                msg,
                style="color: var(--osm-text-muted); font-size: 12px; margin-top: 8px;",
            )
        choices = {f: _nc_label(f) for f in nc_files}
        return ui.input_select(
            "spatial_result_type", "Output type", choices=choices, selected=nc_files[0]
        )

    # ── Load dataset when NC file selection changes ──────────────
    @reactive.effect
    @reactive.event(input.spatial_result_type)
    def _load_selected_nc():
        out_dir = state.output_dir.get()
        if out_dir is None:
            return
        try:
            filename = input.spatial_result_type()
        except SilentException:
            return
        try:
            res = OsmoseResults(out_dir, strict=False)
            new_ds = res.read_netcdf(filename)
        except (OSError, ValueError, KeyError) as exc:
            _log.error("Failed to load spatial file %s: %s", filename, exc, exc_info=True)
            ui.notification_show(f"Failed to load {filename}: {exc}", type="error", duration=15)
            return
        _close_spatial_ds()
        _spatial_ds.set(new_ds)

    # ── Variable (species) selector ──────────────────────────────
    @render.ui
    def spatial_var_selector():
        ds = _spatial_ds.get()
        if ds is None:
            return ui.div()
        var_names = [v for v in ds.data_vars if "lat" in ds[v].dims and "lon" in ds[v].dims]
        if len(var_names) <= 1:
            return ui.div()
        choices = {"__all__": "All species"}
        choices.update({v: v.replace("_", " ").title() for v in var_names})
        return ui.input_select(
            "spatial_species", "Variable / Species", choices=choices, selected="__all__"
        )

    # ── Species selector (for a variable with a species dimension) ──
    @render.ui
    def spatial_species_dim_selector():
        ds = _spatial_ds.get()
        if ds is None:
            return ui.div()
        var_name = _get_var_name(ds, input)
        if var_name is None or "species" not in {str(d) for d in ds[var_name].dims}:
            return ui.div()
        names = [str(s) for s in ds["species"].values]
        choices = {"__sum__": "All species (sum)"}
        choices.update({n: n for n in names})
        return ui.input_select(
            "spatial_map_species", "Species", choices=choices, selected="__sum__"
        )

    def _map_species():
        """Selected species for the map/flat slice, or None to sum across species."""
        try:
            sel = input.spatial_map_species()
        except (SilentException, AttributeError):
            sel = "__sum__"
        return None if sel in ("__sum__", None) else sel

    # ── Time step: shiny_deckgl timeline (Play/Pause + labelled scrubber) ──
    # timeline_server binds to a fixed label list, so each loaded dataset gets a fresh
    # module id, and the previous module scope is destroyed (_drop_timeline).
    _timeline: reactive.Value = reactive.Value(None)
    _timeline_seq = [0]

    def _time_labels(ds) -> list[str]:
        n = int(ds.sizes.get("time", 1))
        if "time" not in ds.coords:
            return [f"Step {i}" for i in range(n)]
        ndt = ds.attrs.get("n_dt_per_year")
        if ndt and np.issubdtype(ds["time"].dtype, np.number):
            # engine writes time = step / n_dt_per_year (fractional years)
            ndt = int(ndt)
            steps = np.rint(ds["time"].values.astype(float) * ndt).astype(int)
            return [f"Year {s // ndt + 1} · step {s % ndt + 1}/{ndt}" for s in steps]
        out = []
        for v in ds["time"].values:
            if np.issubdtype(np.asarray(v).dtype, np.number):
                out.append(f"{float(v):g}")
            else:
                out.append(str(v)[:10])
        return out

    def _time_index(ds) -> int:
        tl = _timeline.get()
        if tl is None:
            return 0
        try:
            idx = int(tl.index())
        except (SilentException, ValueError, TypeError):
            idx = 0
        return max(0, min(idx, int(ds.sizes.get("time", 1)) - 1))

    _timeline_id: list[str | None] = [None]

    def _drop_timeline():
        # removing the UI does not stop the module's effects (a playing timeline kept
        # polling): destroy the previous module scope explicitly
        if _timeline_id[0] is not None:
            session.destroy(_timeline_id[0])
            _timeline_id[0] = None
        _timeline.set(None)

    @render.ui
    def spatial_time_controls():
        ds = _spatial_ds.get()
        _drop_timeline()
        if ds is None or ds.sizes.get("time", 1) <= 1:
            return ui.div()
        labels = _time_labels(ds)
        _timeline_seq[0] += 1
        tl_id = f"spatial_tl_{_timeline_seq[0]}"
        _timeline_id[0] = tl_id
        _timeline.set(timeline_server(tl_id, labels, interval_ms=600))
        return ui.div(timeline_control(tl_id, labels), class_="osm-timeline")

    # ── Color scale info ─────────────────────────────────────────
    @render.ui
    def spatial_scale_info():
        ds = _spatial_ds.get()
        if ds is None:
            return ui.div()
        var_name = _get_var_name(ds, input)
        if var_name is None:
            return ui.div()
        vals = ds[var_name].values
        vmin = float(np.nanmin(vals))
        vmax = float(np.nanmax(vals))
        if np.isnan(vmin) or np.isnan(vmax):
            return ui.p(
                "No valid data for this variable.",
                style="font-size: 12px; color: var(--osm-text-muted);",
            )
        return ui.div(
            ui.p(
                f"Range: {vmin:.4g} \u2014 {vmax:.4g}",
                style="font-size: 12px; color: var(--osm-text-muted);",
            ),
        )

    # ── Flat View (Plotly heatmap) ───────────────────────────────
    @reactive.calc
    def _spatial_flat_chart_figure():
        tmpl = "osmose-light" if get_theme_mode(input) == "light" else "osmose"
        ds = _spatial_ds.get()
        if ds is None:
            return go.Figure().update_layout(title="No spatial data loaded", template=tmpl)
        var_name = _get_var_name(ds, input)
        if var_name is None:
            return go.Figure().update_layout(title="No spatial variables found", template=tmpl)
        try:
            return make_spatial_map(
                ds, var_name, time_idx=_time_index(ds), template=tmpl, species=_map_species()
            )
        except (KeyError, ValueError) as exc:
            return go.Figure().update_layout(
                title=f"Cannot render {var_name}: {exc}", template=tmpl
            )

    # Rendered once, then updated in place (UI analysis M6).
    live_plotly("spatial_flat_chart", _spatial_flat_chart_figure, _empty_live)

    # ── Cell Series (per-cell time series) ───────────────────────
    @render.ui
    def spatial_cell_controls():
        ds = _spatial_ds.get()
        if ds is None:
            return ui.div()
        var = _spatial_data_var(ds)
        if var is None:
            return ui.p(
                "No per-cell spatial data. Enable output.spatial.enabled and re-run.",
                style="color: var(--osm-text-muted); font-size: 12px;",
            )
        sizes = {str(d): int(ds[var].sizes[d]) for d in ds[var].dims}
        ny = sizes.get("lat", 1)
        nx = sizes.get("lon", 1)
        controls = [
            ui.p(
                "Pick a cell (or click one on the Map View):",
                style="font-size: 12px; color: var(--osm-text-muted); margin-bottom: 4px;",
            ),
            ui.layout_columns(
                ui.input_numeric("cell_row", "Row (lat)", value=0, min=0, max=ny - 1, step=1),
                ui.input_numeric("cell_col", "Col (lon)", value=0, min=0, max=nx - 1, step=1),
                col_widths=[6, 6],
            ),
        ]
        if "species" in sizes:
            species_names = [str(s) for s in ds["species"].values]
            choices = {"__sum__": "All species (sum)", "__mean__": "All species (mean)"}
            choices.update({name: name for name in species_names})
            controls.append(
                ui.input_select("cell_species", "Species", choices=choices, selected="__sum__")
            )
        return ui.div(*controls)

    @reactive.effect
    @reactive.event(input.spatial_map_click)
    def _sync_cell_from_click():
        click = input.spatial_map_click()
        obj = click.get("object") if isinstance(click, dict) else None
        if obj and "row" in obj and "col" in obj:
            ui.update_numeric("cell_row", value=int(obj["row"]))
            ui.update_numeric("cell_col", value=int(obj["col"]))

    @reactive.calc
    def _spatial_cell_chart_figure():
        tmpl = "osmose-light" if get_theme_mode(input) == "light" else "osmose"
        ds = _spatial_ds.get()
        if ds is None:
            return _empty_cell_fig("No spatial data loaded. Run a simulation first.", tmpl)
        var = _spatial_data_var(ds)
        if var is None:
            return _empty_cell_fig(
                "No per-cell spatial data — enable output.spatial.enabled and re-run.", tmpl
            )
        try:
            row = int(input.cell_row())
            col = int(input.cell_col())
        except (SilentException, TypeError, ValueError):
            return _empty_cell_fig("Pick a cell (row/col) to see its time series.", tmpl)

        species = None
        reduce_op = "sum"
        try:
            sel = input.cell_species()
        except (SilentException, AttributeError):
            sel = "__sum__"
        if sel == "__mean__":
            reduce_op = "mean"
        elif sel not in ("__sum__", None):
            species = sel

        try:
            # Reuse the page's already-open dataset — re-opening the same NetCDF
            # with a second handle raises an HDF5 file-locking error.
            times, values = cell_timeseries_from_dataset(
                ds,
                var,
                lat_index=row,
                lon_index=col,
                species=species,
                reduce=reduce_op,
            )
        except (KeyError, ValueError, IndexError, OSError) as exc:
            _log.warning("cell_timeseries failed for (%s, %s): %s", row, col, exc)
            return _empty_cell_fig(f"Cell ({row}, {col}) unavailable: {exc}", tmpl)

        if values.size == 0 or bool(np.isnan(values).all()):
            return _empty_cell_fig(
                f"Cell ({row}, {col}) is land or has no data for this output.", tmpl
            )

        label = species or ("mean" if reduce_op == "mean" else "sum")
        var_label = str(var).replace("_", " ").title()
        fig = go.Figure()
        fig.add_scatter(x=list(times), y=list(values), mode="lines+markers", name=str(label))
        fig.update_layout(
            title=f"{var_label} at cell ({row}, {col}) — {label}",
            template=tmpl,
            xaxis_title="Time (years)",
            yaxis_title=var_label,
            margin={"t": 50, "r": 20, "b": 40, "l": 60},
        )
        return fig

    # Rendered once, then updated in place (UI analysis M6).
    live_plotly("spatial_cell_chart", _spatial_cell_chart_figure, _empty_live)

    # Colour-bin edges over the WHOLE series (per variable / species / scale), so playback
    # shows change over time instead of re-stretching the palette every frame.
    @reactive.calc
    def _edges_cache() -> dict:
        _spatial_ds.get()
        _map_species()
        return {}

    def _series_edges(var_name: str, scale: str):
        cache = _edges_cache()
        key = (var_name, scale)
        if key not in cache:
            ds = _spatial_ds.get()
            species = _map_species()
            cache[key] = series_edges(
                (
                    lambda t: spatial_slice_2d(ds, var_name, time_index=t, species=species),
                    int(ds.sizes.get("time", 1)),
                ),
                scale,
            )
        return cache[key]

    def _filter_range(var_name: str) -> list[float]:
        lo_pct, hi_pct = input.spatial_filter_pct() or (0, 100)
        if lo_pct <= 0 and hi_pct >= 100:
            return [-1e300, 1e300]
        return percentile_range(_series_values(var_name), lo_pct, hi_pct)

    def _series_values(var_name: str):
        cache = _edges_cache()
        key = (var_name, "__values__")
        if key not in cache:
            ds = _spatial_ds.get()
            species = _map_species()
            cache[key] = series_values(
                (
                    lambda t: spatial_slice_2d(ds, var_name, time_index=t, species=species),
                    int(ds.sizes.get("time", 1)),
                )
            )
        return cache[key]

    # ── Map View (deck.gl polygon layer) ─────────────────────────
    _DEFAULT_VIEW = {"latitude": 46.0, "longitude": -4.5, "zoom": 5}

    def _base_widgets(view_state: dict) -> list[dict]:
        return [
            fullscreen_widget(placement="top-left"),
            zoom_widget(placement="top-right"),
            compass_widget(placement="top-right"),
            reset_view_widget_for(view_state),
            scale_widget(placement="bottom-left"),
        ]

    @reactive.effect
    async def _update_spatial_map():
        ds = _spatial_ds.get()
        is_dark = get_theme_mode(input) == "dark"
        style = CARTO_DARK if is_dark else CARTO_POSITRON
        if style != _map.style:
            _map.style = style
            await _map.set_style(session, style)

        if ds is None:
            await _map.update(
                session,
                layers=[],
                view_state=_DEFAULT_VIEW,
                transition_duration=800,
                widgets=_base_widgets(_DEFAULT_VIEW),
            )
            return

        var_name = _get_var_name(ds, input)
        if var_name is None:
            return

        time_idx = _time_index(ds)

        # Collapse any species dimension to a 2-D (lat, lon) slice; the engine
        # writes (time, species, lat, lon), so a plain time-isel leaves 3-D.
        try:
            data_slice = spatial_slice_2d(ds, var_name, time_index=time_idx, species=_map_species())
        except (KeyError, ValueError) as exc:
            _log.warning("Cannot build spatial slice for %s: %s", var_name, exc)
            return
        lat_raw = ds["lat"].values
        lon_raw = ds["lon"].values

        # Collapse 2D coordinate arrays to 1D (NcGrid outputs may have lat[y,x])
        lat = lat_raw[:, 0] if lat_raw.ndim == 2 else lat_raw
        lon = lon_raw[0, :] if lon_raw.ndim == 2 else lon_raw

        # Cell spacing — hoisted above loop (regular grid assumption)
        ny, nx = data_slice.shape
        dlat = abs(float(lat[1] - lat[0])) if ny > 1 else 1.0
        dlon = abs(float(lon[1] - lon[0])) if nx > 1 else 1.0

        # Colour by bins over the drawn (non-zero, finite) cells; legend shows each bin's range.
        arr = np.asarray(data_slice, dtype=float)
        drawn = np.isfinite(arr) & (arr != 0)
        palette = input.spatial_palette() or "viridis"
        scale = input.spatial_scale() or "quantile"
        edges = _series_edges(var_name, scale)
        bin_idx, colors, edges = bin_colors(arr[drawn], palette=palette, scale=scale, edges=edges)
        cell_bin = np.full(arr.shape, -1)
        cell_bin[drawn] = bin_idx

        cells = []
        for r in range(ny):
            la = float(lat[r])
            for c in range(nx):
                b = int(cell_bin[r, c])
                if b < 0:
                    continue
                lo = float(lon[c])
                cells.append(
                    {
                        "polygon": [
                            [lo - dlon / 2, la - dlat / 2],
                            [lo + dlon / 2, la - dlat / 2],
                            [lo + dlon / 2, la + dlat / 2],
                            [lo - dlon / 2, la + dlat / 2],
                        ],
                        "fill": colors[b],
                        "value": float(arr[r, c]),  # full precision: the filter reads it
                        "label": f"{float(arr[r, c]):.4g}",
                        "row": r,
                        "col": c,
                    }
                )

        layers = []
        if cells:
            layers.append(
                polygon_layer(
                    "spatial-data",
                    data=cells,
                    getPolygon="@@=d.polygon",
                    getFillColor="@@=d.fill",
                    getLineColor=[0, 0, 0, 0],
                    filled=True,
                    stroked=False,
                    pickable=True,
                    # GPU-side value filter (shiny_deckgl data_filter_extension): the
                    # percentile slider maps to a value range over the series' drawn cells
                    extensions=[data_filter_extension(filter_size=1)],
                    getFilterValue="@@=d.value",
                    filterRange=_filter_range(var_name),
                )
            )

        # Compute view state from lat/lon bounds
        center_lat = float(np.mean(lat))
        center_lon = float(np.mean(lon))
        lat_span = float(lat.max() - lat.min()) if len(lat) > 1 else 10.0
        lon_span = float(lon.max() - lon.min()) if len(lon) > 1 else 10.0
        span = max(lat_span, lon_span)
        zoom = _zoom_for_span(span)

        view_state = {"latitude": center_lat, "longitude": center_lon, "zoom": zoom}

        widgets = _base_widgets(view_state)
        if cells:
            widgets.append(
                make_legend(
                    legend_entries("spatial-data", colors, edges),
                    placement="bottom-right",
                    title=var_name,
                    # every row is a bin of ONE layer: a per-row checkbox would hide it all
                    show_checkbox=False,
                )
            )

        await _map.update(
            session,
            layers=layers,
            view_state=view_state,
            transition_duration=800,
            widgets=widgets,
        )
