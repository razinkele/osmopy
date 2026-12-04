"""Results visualization page."""

from __future__ import annotations

import atexit
import shutil
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shiny import reactive, render, ui
from shiny.types import SilentException
from shinywidgets import output_widget, render_plotly

try:  # pyvis-optimized >= 5: native Shiny output with node events (no iframe)
    from pyvis.shiny import (  # type: ignore[import-not-found]
        PyVisNetworkController,
        output_pyvis_network,
        render_pyvis_network,
    )

    _HAS_PYVIS_SHINY = True
except ImportError:  # pragma: no cover - pyvis is a declared dependency
    _HAS_PYVIS_SHINY = False

from osmose.logging import setup_logging
from ui.components.collapsible import collapsible_card_header, expand_tab
from ui.components.live_figure import replace_figure
from ui.pages.scenario_diff import scenario_diff_nav_panel, scenario_diff_server
from ui.state import AppState, get_theme_mode
from ui.styles import COLOR_DANGER, COLOR_SUCCESS, COLOR_WARNING, STYLE_EMPTY, STYLE_MONO_KEY

_log = setup_logging("osmose.results.ui")


_OSMOSE_TMP_PREFIXES: tuple[str, ...] = (
    "osmose_run_",
    "osmose_demo_",
    "osmose_export_",
    "osmose_cal_",
    "osmose_val_",
    "osmose_sens_",
)


def _safe_output_dir(raw: str) -> Path | None:
    """Validate a user-supplied output directory; return resolved Path or None.

    Closes C3 (path-traversal): previously the `..`-substring check accepted
    absolute paths like `/etc`, letting users read directories outside the
    working tree. We now resolve the path and accept it only when:

    1. It lives under `Path.cwd()` (the normal case for in-tree run outputs), OR
    2. It lives under `tempfile.gettempdir()` AND its first path component
       matches one of the osmose-owned tmpdir prefixes (`osmose_run_`,
       `osmose_demo_`, ...) used by the Run / Calibration / Demo / Export
       tabs when they call `tempfile.mkdtemp(prefix=...)`. This carve-out
       restores the natural Run → Results flow, which broke when the C3 fix
       overreached — a user-typed `/etc/passwd` is still rejected, but the
       engine-created `/tmp/osmose_run_abc123/output/` is accepted.

    Symlinks are resolved before the prefix / is-relative-to check, so a
    symlink that escapes the allowlist is rejected while a symlink pointing
    into the allowlist is accepted (common for calibration scenario forks).
    """
    if not raw:
        return None
    try:
        p = Path(raw).resolve(strict=False)
    except OSError:
        return None
    if not p.is_dir():
        return None

    cwd = Path.cwd().resolve()
    if p == cwd or p.is_relative_to(cwd):
        return p

    tmp_root = Path(tempfile.gettempdir()).resolve()
    if p.is_relative_to(tmp_root):
        rel = p.relative_to(tmp_root)
        if rel.parts and rel.parts[0].startswith(_OSMOSE_TMP_PREFIXES):
            return p

    return None


def _compare_run_choices(runs) -> dict[str, str]:
    """Build the compare_runs_select choices dict from RunHistory.list_runs() records.

    {timestamp: "<first 19 chars of timestamp> (<duration>s)"} — the exact label
    format the Compare Runs selector has always used.
    """
    return {r.timestamp: f"{r.timestamp[:19]} ({r.duration_sec:.0f}s)" for r in runs}


# ---------------------------------------------------------------------------
# Pure chart-generation functions (testable without Shiny)
# ---------------------------------------------------------------------------


def _tpl(input=None) -> str:
    """Return the Plotly template name for the current theme."""
    if input is None:
        return "osmose"
    from ui.state import get_theme_mode

    mode = get_theme_mode(input)
    return "osmose" if mode == "dark" else "osmose-light"


def make_timeseries_chart(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    species: str | None = None,
    template: str = "osmose",
) -> go.Figure:
    """Create a time series line chart from OSMOSE output.

    Accepts both shapes the engine emits:
    - Long/tidy form: columns ``[time, species, <value_col>]``.
    - Wide form (what ``OsmoseResults.biomass()`` returns for cross-species
      output types like biomass/abundance/yield): columns
      ``[Time, <sp_a>, <sp_b>, ..., species]`` where the ``species`` column is
      a constant ``"all"``. Wide form is detected and melted internally before
      plotting.
    """
    if df.empty:
        return go.Figure().update_layout(title=title, template=template)

    cols = list(df.columns)
    # Time-column casing varies (the engine emits "Time"; older fixtures use "time").
    if "Time" in cols:
        time_col = "Time"
    elif "time" in cols:
        time_col = "time"
    else:
        return go.Figure().update_layout(title=title, template=template)

    # Detect wide form: has a "species" column but the requested value column
    # is NOT present, while >=1 non-time, non-species columns exist (one per
    # species). Melt those species columns into rows.
    if "species" in cols and value_col not in cols:
        species_cols = [c for c in cols if c not in (time_col, "species")]
        if species_cols:
            df = df.drop(columns=["species"]).melt(
                id_vars=time_col,
                value_vars=species_cols,
                var_name="species",
                value_name=value_col,
            )

    # "all" is the UI's sentinel for "show every species" — treat as no filter.
    if species and species != "all" and "species" in df.columns:
        df = df[df["species"] == species]  # type: ignore[assignment]
    if df.empty:
        return go.Figure().update_layout(title=title, template=template)

    import plotly.express as px

    fig = px.line(df, x=time_col, y=value_col, color="species", title=title)
    fig.update_layout(template=template)
    return fig


# Columns that are metadata, never a `<predator>_<prey>` diet pair.
_DIET_META_COLS = {"Time", "time", "Step", "step", "species", "Simu", "simu", "replicate"}


def make_diet_heatmap(df: pd.DataFrame, template: str = "osmose") -> go.Figure:
    """Create a diet composition heatmap (predator rows x prey columns).

    Handles two input layouts:
    - legacy ``prey_<name>`` columns (optionally with a ``species`` predator column);
    - the engine's wide diet matrix, ``<predator>_<prey>`` columns (predator-major,
      values = biomass eaten; see osmose/engine/output.py) plus a ``Time`` column and a
      constant ``species`` column added by the reader. This layout is averaged over time
      and normalised per predator row to diet proportions.
    """
    if df.empty:
        return go.Figure().update_layout(title="Diet Composition", template=template)
    import plotly.express as px

    # Legacy layout: explicit `prey_<name>` columns.
    prey_cols = [c for c in df.columns if c.startswith("prey_")]
    if prey_cols:
        if "species" in df.columns:
            matrix = df.groupby("species")[prey_cols].mean()
        else:
            matrix = df[prey_cols].mean().to_frame().T  # type: ignore[union-attr]
        prey_names = [c.replace("prey_", "") for c in prey_cols]
        fig = px.imshow(
            matrix.values,  # type: ignore[union-attr]
            x=prey_names,
            y=list(matrix.index),  # type: ignore[arg-type,union-attr]
            title="Diet Composition",
            color_continuous_scale="YlOrRd",
            labels={"x": "Prey", "y": "Predator", "color": "Proportion"},
        )
        fig.update_layout(template=template)
        return fig

    # Engine wide layout: `<predator>_<prey>` columns. A species name may hold an underscore
    # (Baltic's cod_west), so the split comes from the matrix itself (diet_column_pairs).
    pair_cols = [c for c in df.columns if "_" in c and c not in _DIET_META_COLS]
    if not pair_cols:
        return go.Figure().update_layout(title="Diet Composition (no prey data)", template=template)
    from osmose.trophic_network import diet_column_pairs

    means = cast("pd.Series", df[pair_cols].mean(numeric_only=True))
    predators: list[str] = []
    prey_names = []
    cells: dict[tuple[str, str], float] = {}
    mean_of = {str(col): float(val) for col, val in means.items()}
    # The numeric columns only: a text column with an underscore in its name is no pair, and
    # counted in it would stop the columns being a grid (every name split at the first "_").
    for col, pred, prey in diet_column_pairs(list(mean_of)):
        if pred not in predators:
            predators.append(pred)
        if prey not in prey_names:
            prey_names.append(prey)
        cells[(pred, prey)] = mean_of[col]
    if not cells:  # pair-like column names, none of them numeric
        return go.Figure().update_layout(title="Diet Composition (no prey data)", template=template)
    z = np.array([[cells.get((p, q), 0.0) for q in prey_names] for p in predators], dtype=float)
    # Per-predator-row normalisation to diet proportions (rows with no diet stay 0).
    row_sums = z.sum(axis=1, keepdims=True)
    z = np.divide(z, row_sums, out=np.zeros_like(z), where=row_sums > 0)
    fig = px.imshow(
        z,
        x=prey_names,
        y=predators,
        title="Diet Composition",
        color_continuous_scale="YlOrRd",
        labels={"x": "Prey", "y": "Predator", "color": "Proportion"},
    )
    fig.update_layout(template=template)
    return fig


def _delta_for_selected(records, metric: str, window_years: int):
    """Per-species output delta between exactly two runs (baseline=records[0], variant=records[1]).

    Reconstructs each run as OsmoseResults(rec.output_dir) and returns run_delta's
    list[SpeciesDelta]. Raises ValueError unless exactly 2 records are given.
    """
    if len(records) != 2:
        raise ValueError("need exactly 2 runs for a pairwise output delta")
    from pathlib import Path

    from osmose.analysis import run_delta
    from osmose.results import OsmoseResults

    baseline = OsmoseResults(Path(records[0].output_dir), strict=False)
    variant = OsmoseResults(Path(records[1].output_dir), strict=False)
    return run_delta(baseline, variant, metric=metric, window_years=window_years)


# ---------------------------------------------------------------------------
# Result method mapping — explicit lookup replaces fragile getattr
# ---------------------------------------------------------------------------

_RESULT_METHODS: dict[str, str] = {
    "biomass": "biomass",
    "abundance": "abundance",
    "yield": "yield_biomass",
    "mortality": "mortality",
    "diet": "diet_matrix",
    "trophic": "mean_trophic_level",
    "biomass_by_age": "biomass_by_age",
    "biomass_by_size": "biomass_by_size",
    "biomass_by_tl": "biomass_by_tl",
    "abundance_by_age": "abundance_by_age",
    "abundance_by_size": "abundance_by_size",
    "yield_by_age": "yield_by_age",
    "yield_by_size": "yield_by_size",
    "yield_n": "yield_abundance",
    "mortality_rate": "mortality_rate",
    "size_spectrum": "size_spectrum",
}


# ---------------------------------------------------------------------------
# Shiny UI
# ---------------------------------------------------------------------------


def _network_indicator_choices() -> dict[str, str]:
    from osmose.network_indicators import INDICATOR_INFO

    return {k: label for k, (label, _) in INDICATOR_INFO.items()}


def network_summary_table(ind: dict[str, float], last_years: float) -> ui.Tag:
    """Table of food-web network indicators: label, value, meaning (Results page)."""
    from osmose.network_indicators import INDICATOR_INFO

    rows = [
        ui.tags.tr(
            ui.tags.td(label),
            ui.tags.td(
                f"{ind[k]:.4g}", style="text-align:right; font-variant-numeric:tabular-nums"
            ),
            ui.tags.td(meaning, class_="text-muted"),
        )
        for k, (label, meaning) in INDICATOR_INFO.items()
    ]
    return ui.div(
        ui.tags.table(
            ui.tags.thead(ui.tags.tr(ui.tags.th("Indicator"), ui.tags.th("Value"), ui.tags.th(""))),
            ui.tags.tbody(*rows),
            class_="table table-sm",
        ),
        ui.p(
            f"Mean predator-prey flows of the last {last_years:g} model years (or the whole run, "
            "if shorter), from the "
            "predatorPressure output (tonnes per time step). Indicators after Ito et al. (2023), "
            "Ecol. Indic. 147, 110011. Compare runs of the same configuration: absolute values "
            "depend on how the food web is grouped.",
            class_="small text-muted",
        ),
    )


def results_ui():
    return ui.div(
        ui.div(
            expand_tab("Output Controls", "results"),
            ui.layout_columns(
                # Sidebar: Controls
                ui.card(
                    collapsible_card_header("Output Controls", "results"),
                    ui.output_ui("output_dir_input"),
                    ui.input_action_button(
                        "btn_load_results", "Load Results", class_="btn-primary w-100"
                    ),
                    ui.hr(),
                    ui.input_select(
                        "result_species",
                        "Species filter",
                        choices={"all": "All species"},
                        selected="all",
                    ),
                    ui.input_select(
                        "result_type",
                        "Output type",
                        choices={
                            "biomass": "Biomass",
                            "abundance": "Abundance",
                            "yield": "Yield",
                            "mortality": "Mortality",
                            "diet": "Diet Matrix",
                            "trophic": "Trophic Level",
                            "biomass_by_age": "Biomass by Age",
                            "biomass_by_size": "Biomass by Size",
                            "biomass_by_tl": "Biomass by TL",
                            "abundance_by_age": "Abundance by Age",
                            "abundance_by_size": "Abundance by Size",
                            "yield_by_age": "Yield by Age",
                            "yield_by_size": "Yield by Size",
                            "yield_n": "Catch Numbers",
                            "carbon_faecal": "Carbon Flux (Faecal Pellets)",
                            "carbon_carcass": "Carbon Flux (Carcasses)",
                            "mortality_rate": "Mortality by Source",
                            "size_spectrum": "Size Spectrum",
                            "sheldon_spectrum": "Sheldon (Mass) Spectrum",
                            "abc_curve": "ABC (W-statistic)",
                        },
                        selected="biomass",
                    ),
                    ui.output_ui("ensemble_toggle"),
                    ui.hr(),
                    ui.download_button(
                        "download_results_csv", "Download CSV", class_="btn-outline-primary w-100"
                    ),
                ),
                # Main: Time Series visualization
                ui.card(
                    ui.card_header("Time Series"),
                    output_widget("results_chart"),
                    # Covers the empty chart until results are loaded (UI analysis L1).
                    ui.output_ui("results_empty_state"),
                    full_screen=True,
                    class_="osm-results-chart-card",
                ),
                col_widths=[3, 9],
            ),
            class_="osm-split-layout",
            id="split_results",
        ),
        ui.navset_card_tab(
            ui.nav_panel(
                "Diet Composition",
                output_widget("diet_chart"),
            ),
            ui.nav_panel(
                "Trophic Network",
                # NB: this is an INDEX into the discrete diet-matrix Time list (see Step-3b/3c),
                # NOT the raw Time value — so fractional/sub-annual Time steps are addressable.
                ui.input_slider("trophic_time", "Timestep", min=0, max=0, value=0, step=1),
                ui.input_radio_buttons(
                    "trophic_predator_level",
                    "Predator level",
                    {"species": "Species", "stage": "Size stage"},
                    selected="species",
                    inline=True,
                ),
                ui.input_slider("trophic_threshold", "Min diet %", min=0, max=50, value=5, step=1),
                ui.input_select("trophic_focus", "Focus species", {"": "\u2014"}),
                ui.output_ui("trophic_network_meta"),
                (
                    output_pyvis_network(
                        "trophic_network",
                        height="640px",
                        # the app themes via data-theme (not Bootstrap's data-bs-theme, which
                        # would swap superhero's palette); _trophic_theme follows it instead
                        theme="light",
                        show_layout_switcher=False,  # fixed layout: positions are meaningful
                        events=["selectNode", "deselectNode"],
                    )
                    if _HAS_PYVIS_SHINY
                    else ui.div("Install pyvis-optimized>=5 to view the trophic network.")
                ),
                ui.output_ui("trophic_selection"),
            ),
            ui.nav_panel(
                "Community Metrics",
                ui.output_ui("community_metrics_panel"),
            ),
            ui.nav_panel(
                "Food-Web Network",
                ui.layout_columns(
                    ui.input_numeric(
                        "network_last_years",
                        "Average over the last N years",
                        value=10,
                        min=1,
                        max=200,
                    ),
                    ui.input_select(
                        "network_indicator",
                        "Indicator over time",
                        choices=_network_indicator_choices(),
                        selected="A_DC",
                    ),
                    col_widths=[4, 8],
                ),
                ui.output_ui("network_summary"),
                output_widget("network_chart"),
            ),
            ui.nav_panel(
                "Compare Runs",
                ui.layout_columns(
                    ui.div(
                        ui.input_selectize(
                            "compare_runs_select",
                            "Select runs to compare",
                            choices={},
                            multiple=True,
                        ),
                        ui.input_select(
                            "compare_metric",
                            "Metric",
                            choices={
                                "biomass": "Biomass",
                                "yield": "Yield",
                                "abundance": "Abundance",
                            },
                        ),
                        ui.input_slider(
                            "compare_window_years", "Window (years)", min=1, max=30, value=10
                        ),
                    ),
                    col_widths=[12],
                ),
                output_widget("comparison_chart"),
                ui.output_ui("config_diff_table"),
                output_widget("run_delta_chart"),
                ui.output_ui("run_delta_table"),
            ),
            scenario_diff_nav_panel(),
            full_screen=True,
        ),
    )


# ---------------------------------------------------------------------------
# Shiny Server
# ---------------------------------------------------------------------------


def results_server(input, output, session, state: AppState):
    results_obj: reactive.Value = reactive.Value(None)
    results_data: reactive.Value[dict[str, pd.DataFrame]] = reactive.Value({})
    rep_dirs: reactive.Value[list[Path]] = reactive.Value([])
    _prev_output_dir: reactive.Value[str] = reactive.Value("")
    _last_compare_choices: reactive.Value[dict[str, str]] = reactive.Value({})

    @render.ui
    def output_dir_input():
        with reactive.isolate():
            out = state.output_dir.get()
        default_val = str(out) if out else ""
        return ui.div(
            ui.input_text("output_dir", "Output directory", value=default_val),
            ui.output_ui("output_dir_status"),
        )

    @render.ui
    def output_dir_status():
        path_str = input.output_dir()
        if not path_str:
            return ui.div()
        p = Path(path_str)
        if not p.is_dir():
            return ui.tags.small("Directory not found", style=COLOR_DANGER)
        csvs = list(p.glob("*.csv"))
        # Also search engine subdirectories (Mortality/, Bioen/)
        for subdir in ("Mortality", "Bioen"):
            sub = p / subdir
            if sub.is_dir():
                csvs.extend(sub.glob("*.csv"))
        csvs = csvs[:200]
        if not csvs:
            return ui.tags.small("No results found in this directory", style=COLOR_WARNING)
        return ui.tags.small(f"Found {len(csvs)} output files", style=COLOR_SUCCESS)

    def _do_load_results(out_dir: Path):
        state.busy.set("Loading results\u2026")
        try:
            from osmose.results import OsmoseResults

            # Pre-register this dir so _reset_results_loaded won't fire when
            # state.output_dir.set(out_dir) is called later in this function.
            _prev_output_dir.set(str(out_dir))

            old_res = results_obj.get()
            if old_res is not None and hasattr(old_res, "close_cache"):
                old_res.close_cache()

            res = OsmoseResults(out_dir, strict=False)
            results_obj.set(res)

            # Load only biomass eagerly (needed for species discovery)
            data: dict[str, pd.DataFrame] = {}
            data["biomass"] = res.biomass()
            results_data.set(data)

            # Detect ensemble replicate directories
            reps = sorted(out_dir.glob("rep_*"))
            rep_dirs.set([r for r in reps if r.is_dir()])

            # Update output dir in shared state
            if state is not None:
                state.output_dir.set(out_dir)

            # Discover species from biomass data, falling back to state
            species_choices: dict[str, str] = {"all": "All species"}
            bio_df = data.get("biomass", pd.DataFrame())
            if not bio_df.empty and "species" in bio_df.columns:
                for sp in sorted(bio_df["species"].unique()):
                    species_choices[sp] = sp
            elif state is not None:
                with reactive.isolate():
                    for sp in state.species_names.get():
                        species_choices[sp] = sp
            ui.update_select("result_species", choices=species_choices)

            # Trophic-network time slider = an INDEX into the discrete diet-matrix Time list
            # (0 .. n-1), so fractional/sub-annual Time values are addressable (the raw Time
            # is shown as a caption by the render fn). Leave at default if there's no diet output.
            try:
                from osmose.trophic_network import available_times

                _times = available_times(out_dir)
                if _times:
                    ui.update_slider("trophic_time", min=0, max=len(_times) - 1, value=0)
            except (FileNotFoundError, OSError, ValueError):
                pass  # no diet output -> leave the slider at its default

            ui.notification_show("Results loaded successfully.", type="message", duration=3)

            state.results_loaded.set(True)
        except (
            OSError,
            ValueError,
            pd.errors.ParserError,
        ) as exc:
            _log.error("Failed to load results: %s", exc, exc_info=True)
            ui.notification_show(f"Error loading results: {exc}", type="error", duration=15)
        finally:
            state.busy.set(None)

    def _get_result_data(output_type: str) -> pd.DataFrame:
        """Load result data lazily — only when requested.

        ``results_obj`` is the SOLE reactive dependency (read first, unconditionally):
        outputs recompute exactly once when a new result loads. ``results_data`` is a
        pure memo and is read/written under ``reactive.isolate()`` so a lazy cache-fill
        does NOT re-invalidate the very output that triggered it. Without this isolation,
        a render fn (e.g. diet_chart) depends on results_data, fills it on first run, and
        that write re-invalidates the fn → a second recalc whose overlapping
        recalculating/progress messages desync shiny's OutputProgressReporter (the
        user-visible "diet_chart … is in an unexpected state" client-error panel).
        """
        res = results_obj.get()  # the live dependency — recompute on new results
        if res is None:
            return pd.DataFrame()
        with reactive.isolate():
            data = results_data.get()
        if output_type in data:
            return data[output_type]
        # Use explicit method mapping; fall back to export_dataframe for unknowns.
        method_name = _RESULT_METHODS.get(output_type)
        if method_name:
            method = getattr(res, method_name, None)
            df = method() if method is not None else res.export_dataframe(output_type)
        else:
            df = res.export_dataframe(output_type)
        # Memo-cache it WITHOUT touching the reactive graph (isolate the write).
        with reactive.isolate():
            cached = dict(results_data.get())
            cached[output_type] = df
            results_data.set(cached)
        return df

    @reactive.effect
    @reactive.event(input.btn_load_results)
    def _load_results():
        out_dir = _safe_output_dir(input.output_dir())
        if out_dir is None:
            ui.notification_show(
                "Invalid output directory: must be inside the working directory.",
                type="error",
                duration=15,
            )
            return
        _do_load_results(out_dir)

    @reactive.effect
    def _auto_load_results():
        """Auto-load results when navigating to Results tab after a run."""
        nav = input.main_nav()
        if nav != "results":
            return
        with reactive.isolate():
            out = state.output_dir.get()
            loaded = state.results_loaded.get()
        if out and not loaded and Path(str(out)).is_dir():
            ui.update_text("output_dir", value=str(out))
            _do_load_results(Path(str(out)))

    @reactive.effect
    def _populate_compare_runs():
        """Populate the Compare Runs selector from run history whenever the user is on
        the Results tab — independent of any loaded output dir. Changed-only guard avoids
        re-tearing-down the widget (and clobbering the selection) on every re-navigation;
        selection is preserved across a real refresh (a newly recorded run)."""
        if input.main_nav() != "results":
            return
        from osmose.history import default_run_history

        try:
            runs = default_run_history().list_runs()
        except Exception:
            return
        choices = _compare_run_choices(runs)
        with reactive.isolate():
            if choices == _last_compare_choices.get():
                return
            current = input.compare_runs_select()
        _last_compare_choices.set(choices)
        keep = [ts for ts in (current or ()) if ts in choices]
        ui.update_selectize("compare_runs_select", choices=choices, selected=keep)

    @reactive.effect
    def _reset_results_loaded():
        """Reset loaded flag only when output directory changes to a new, unloaded path.

        _do_load_results pre-sets _prev_output_dir before calling state.output_dir.set(),
        so this effect is a no-op during the load cycle (new_dir == prev).
        """
        new_dir = str(state.output_dir.get() or "")
        with reactive.isolate():
            prev = _prev_output_dir.get()
        if new_dir == prev:
            return  # same dir — either no change or triggered by _do_load_results
        _prev_output_dir.set(new_dir)
        state.results_loaded.set(False)

    @render.ui
    def results_empty_state():
        if results_obj.get() is not None:
            return ui.div()
        return ui.div(
            ui.h5("No results loaded"),
            ui.p(
                "Run a simulation, or point Output Controls at an output directory and press "
                "Load Results.",
                style=STYLE_EMPTY,
            ),
            ui.input_action_button("results_go_run", "Go to Run", class_="btn-primary"),
            class_="osm-results-empty",
        )

    @reactive.effect
    @reactive.event(input.results_go_run)
    def _go_to_run():
        ui.update_navs("main_nav", selected="run")

    @render.ui
    def ensemble_toggle():
        dirs = rep_dirs.get()
        if dirs:
            return ui.input_switch(
                "ensemble_mode", f"Ensemble view ({len(dirs)} replicates)", value=True
            )
        return ui.div()

    @reactive.calc
    def _results_figure() -> go.Figure:
        rtype = input.result_type()
        species_filter = input.result_species()
        tmpl = _tpl(input)

        # Map result types to their value column names
        col_map = {
            "biomass": "biomass",
            "abundance": "abundance",
            "yield": "yield",
            "mortality": "mortality",
            "trophic": "meanTL",
            "biomass_by_age": "value",
            "biomass_by_size": "value",
            "biomass_by_tl": "value",
            "abundance_by_age": "value",
            "abundance_by_size": "value",
            "yield_by_age": "value",
            "yield_by_size": "value",
            "yield_n": "yieldN",
            "carbon_faecal": "carbonFaecal",
            "carbon_carcass": "carbonCarcass",
            "mortality_rate": "value",
            "size_spectrum": "abundance",
        }
        title_map = {
            "biomass": "Biomass",
            "abundance": "Abundance",
            "yield": "Yield (Catch)",
            "mortality": "Mortality",
            "trophic": "Mean Trophic Level",
            "biomass_by_age": "Biomass by Age",
            "biomass_by_size": "Biomass by Size",
            "biomass_by_tl": "Biomass by Trophic Level",
            "abundance_by_age": "Abundance by Age",
            "abundance_by_size": "Abundance by Size",
            "yield_by_age": "Yield by Age",
            "yield_by_size": "Yield by Size",
            "yield_n": "Catch Numbers",
            "carbon_faecal": "Carbon Flux, Faecal Pellets (t C)",
            "carbon_carcass": "Carbon Flux, Carcasses (t C)",
            "mortality_rate": "Mortality by Source",
            "size_spectrum": "Size Spectrum",
            "sheldon_spectrum": "Sheldon (Mass) Spectrum",
            "abc_curve": "ABC (W-statistic)",
        }

        sp = species_filter if species_filter != "all" else None

        # Ensemble mode: show CI bands for 1D types
        from osmose.ensemble import ENSEMBLE_OUTPUT_TYPES

        ensemble_on = False
        try:
            ensemble_on = bool(input.ensemble_mode()) and bool(rep_dirs.get())
        except (SilentException, AttributeError):
            pass

        if ensemble_on and rtype in ENSEMBLE_OUTPUT_TYPES:
            from osmose.ensemble import aggregate_replicates
            from osmose.plotting import make_ci_timeseries

            agg = aggregate_replicates(rep_dirs.get(), rtype, species=sp)
            if agg["time"]:
                title = title_map.get(rtype, rtype.title())
                fig = make_ci_timeseries(
                    agg["time"],
                    agg["mean"],
                    agg["lower"],
                    agg["upper"],
                    title=f"{title} (ensemble)",
                    y_label=col_map.get(rtype, rtype) or "",
                )
                fig.update_layout(template=tmpl)
                return fig

        # If diet is selected, show a placeholder message in time series
        if rtype == "diet":
            return go.Figure().update_layout(
                title="Diet data shown in heatmap below",
                template=tmpl,
            )

        # Structured output types use stacked area charts
        structured_types = {
            "biomass_by_age",
            "biomass_by_size",
            "biomass_by_tl",
            "abundance_by_age",
            "abundance_by_size",
            "yield_by_age",
            "yield_by_size",
        }
        if rtype in structured_types:
            from osmose.plotting import make_stacked_area

            df = _get_result_data(rtype)
            fig = make_stacked_area(df, title=title_map.get(rtype, rtype), species=sp)  # type: ignore[arg-type]
            fig.update_layout(template=tmpl)
            return fig

        if rtype == "mortality_rate":
            from osmose.plotting import make_mortality_breakdown

            df = _get_result_data(rtype)
            fig = make_mortality_breakdown(df, species=sp)
            fig.update_layout(template=tmpl)
            return fig

        if rtype == "size_spectrum":
            from osmose.plotting import make_size_spectrum_plot

            df = _get_result_data(rtype)
            fig = make_size_spectrum_plot(df)
            fig.update_layout(template=tmpl)
            return fig

        # NOTE: this branch intentionally BYPASSES _get_result_data — it computes directly from
        # state.output_dir / state.config. It MUST stay ABOVE the catch-all that calls
        # _get_result_data(rtype) below; if moved below, these rtypes would fall through to
        # res.export_dataframe(rtype) and raise a confusing error instead of rendering.
        if rtype in ("sheldon_spectrum", "abc_curve"):
            from osmose.community_metrics import compute_abc, compute_sheldon_spectrum
            from osmose.plotting import make_abc_plot, make_sheldon_spectrum_plot

            out_dir = state.output_dir.get()
            if not out_dir:
                return go.Figure().update_layout(
                    title="Run a simulation to see community diagnostics", template=tmpl
                )
            if rtype == "sheldon_spectrum":
                cfg = state.config.get()
                if not cfg:
                    return go.Figure().update_layout(
                        title="Sheldon (mass) spectrum — load a config for length-weight a,b",
                        template=tmpl,
                    )
                try:
                    fig = make_sheldon_spectrum_plot(compute_sheldon_spectrum(out_dir, cfg))
                except FileNotFoundError:
                    return go.Figure().update_layout(
                        title="Sheldon (mass) spectrum — no by-size output for this run",
                        template=tmpl,
                    )
            else:  # abc_curve
                try:
                    fig = make_abc_plot(compute_abc(out_dir))
                except FileNotFoundError:
                    return go.Figure().update_layout(
                        title="ABC — needs biomass and abundance outputs", template=tmpl
                    )
            fig.update_layout(template=tmpl)
            return fig

        df = _get_result_data(rtype)
        value_col = col_map.get(rtype, rtype)
        title = title_map.get(rtype, rtype.title())

        # NOTE: a former fallback here silently reassigned `value_col` to the
        # first numeric column when it wasn't a column of `df`. That broke the
        # wide-form code path in `make_timeseries_chart` (which needs to detect
        # `value_col not in df.columns` to trigger the melt). The chart helper
        # now handles the missing-value-col case via melt, so the fallback was
        # removed.

        return make_timeseries_chart(df, value_col, title, species=sp, template=tmpl)  # type: ignore[arg-type]

    # Rendered once; later figures go into the same widget (UI analysis M6), so a filter change
    # doesn't tear the chart down and rebuild it.
    @render_plotly
    def results_chart():
        # Isolated: nothing re-renders this. With no results yet the figure calc raises a
        # SilentException; render an empty widget then, or the chart would never appear.
        with reactive.isolate():
            try:
                return go.FigureWidget(_results_figure())
            except SilentException:
                return go.FigureWidget(layout={"template": _tpl(input)})

    @reactive.effect
    def _update_results_chart():
        fig = _results_figure()
        widget = results_chart.widget
        if widget is None:  # the effect can run before the first render; try again shortly
            reactive.invalidate_later(0.25)
            return
        replace_figure(widget, fig)

    @render_plotly
    def diet_chart():
        tmpl = _tpl(input)
        df = _get_result_data("diet")
        return make_diet_heatmap(df, template=tmpl)

    @reactive.calc
    def _trophic_cache():
        """(loaded-dir-keyed) cached (dir, times, {level: layout}) so slider ticks are cheap.

        Keys off the LOADED output dir (results_obj + state.output_dir), not the live
        output_dir text box, so it stays consistent with the rest of the Results page
        (e.g. diet_chart) and doesn't re-read the diet CSV on every keystroke.
        """
        if results_obj.get() is None:
            return None
        out_dir = _safe_output_dir(str(state.output_dir.get() or ""))
        if out_dir is None:
            return None
        from osmose.trophic_network import available_times, network_node_universe, species_layout

        try:
            times = available_times(out_dir)  # probes existence; raises if no diet matrix
        except (FileNotFoundError, OSError, ValueError):
            return None
        if not times:
            return None
        layouts = {
            lvl: species_layout(network_node_universe(out_dir, lvl)) for lvl in ("species", "stage")
        }
        return {"dir": out_dir, "times": times, "layouts": layouts}

    @reactive.calc
    def _trophic_net():
        """(diet DataFrame, time, level, layout) for the current controls, or (None, msg)."""
        cache = _trophic_cache()
        if cache is None:
            return None, "No diet-matrix output found."
        from osmose.trophic_network import diet_network_at

        level = input.trophic_predator_level()
        # The slider holds an INDEX into cache["times"]; map it to the actual Time (clamped),
        # so a fractional/sub-annual Time is addressable and we never pass an absent time value.
        times = cache["times"]
        idx = max(0, min(int(input.trophic_time()), len(times) - 1))
        t = times[idx]
        try:
            net = diet_network_at(
                cache["dir"],
                time=t,
                threshold=float(input.trophic_threshold()),
                predator_level=level,
            )
        except (FileNotFoundError, OSError, ValueError) as e:
            return None, f"Could not build trophic network: {e}"
        return {"df": net, "time": t, "layout": cache["layouts"][level]}, None

    @render.ui
    def trophic_network_meta():
        data, msg = _trophic_net()
        if data is None:
            return ui.div(msg, style=STYLE_EMPTY)
        return ui.tags.small(f"Time {data['time']:g}", style=STYLE_MONO_KEY)

    if _HAS_PYVIS_SHINY:
        # Any: pyvis defines PyVisNetworkController twice (real / shiny-missing stub), so the
        # checker sees a union whose stub half lacks the controller methods.
        trophic_ctrl: Any = PyVisNetworkController("trophic_network", session)

        @render_pyvis_network
        def trophic_network():
            from osmose.trophic_network import build_trophic_network

            data, _msg = _trophic_net()
            if data is None:
                return None
            # net is already filtered to the user's threshold by diet_network_at; pass 0.0 so
            # the builder's default (5.0) doesn't silently re-clamp sub-5% sliders.
            return build_trophic_network(data["df"], positions=data["layout"], threshold=0.0)

        @reactive.effect
        def _trophic_focus_choices():
            data, _msg = _trophic_net()
            nodes = sorted(set(data["df"]["predator"]) | set(data["df"]["prey"])) if data else []
            with reactive.isolate():
                keep = input.trophic_focus()
            ui.update_select(
                "trophic_focus",
                choices={"": "\u2014", **{n: n for n in nodes}},
                selected=keep if keep in nodes else "",
            )

        @reactive.effect
        def _trophic_theme():
            # pyvis rebuilds the container from its config on every re-render (new timestep,
            # threshold...), so re-apply on each _ready as well as on a theme change.
            input.trophic_network_ready()
            trophic_ctrl.set_theme("dark" if get_theme_mode(input) == "dark" else "light")

        @reactive.effect
        @reactive.event(input.trophic_network_ready)
        def _trophic_refocus():
            # the retained focus survives in the select but not in the rebuilt graph
            with reactive.isolate():
                node = input.trophic_focus()
            if node:
                trophic_ctrl.select_nodes([node])
                trophic_ctrl.focus(node, scale=1.4)

        @reactive.effect
        @reactive.event(input.trophic_focus)
        def _trophic_focus():
            node = input.trophic_focus()
            # vis.js fires no selectNode for a programmatic selection, so set the panel here
            _trophic_selected.set(node or None)
            if node:
                trophic_ctrl.select_nodes([node])
                trophic_ctrl.focus(node, scale=1.4)
            else:
                trophic_ctrl.unselect_all()
                trophic_ctrl.fit()

    _trophic_selected: reactive.Value[str | None] = reactive.Value(None)

    @reactive.effect
    @reactive.event(lambda: input.trophic_network_selectNode())
    def _on_trophic_select():
        ev = input.trophic_network_selectNode()
        _trophic_selected.set(str(ev["nodeId"]) if ev and ev.get("nodeId") is not None else None)

    @reactive.effect
    @reactive.event(lambda: input.trophic_network_deselectNode())
    def _on_trophic_deselect():
        _trophic_selected.set(None)

    @render.ui
    def trophic_selection():
        node = _trophic_selected.get()
        data, _msg = _trophic_net()
        if not node or data is None:
            return ui.tags.small(
                "Click a node to list what it eats and what eats it.", style=STYLE_EMPTY
            )
        df = data["df"]
        eats = df[df["predator"] == node].sort_values("proportion", ascending=False)
        eaten = df[df["prey"] == node].sort_values("proportion", ascending=False)

        def _rows(sub, col):
            if not len(sub):
                return ui.tags.li("\u2014")
            return ui.TagList(
                *[ui.tags.li(f"{n} \u2014 {v:.1f}%") for n, v in zip(sub[col], sub["proportion"])]
            )

        return ui.layout_columns(
            ui.div(ui.tags.strong(f"{node} eats (% of its diet)"), ui.tags.ul(_rows(eats, "prey"))),
            ui.div(
                ui.tags.strong("Eaten by (% of predator's diet)"),
                ui.tags.ul(_rows(eaten, "predator")),
            ),
            col_widths=(6, 6),
        )

    @render.ui
    def community_metrics_panel():
        from osmose.community_metrics import community_report, format_community_report

        out_dir = state.output_dir.get()
        if not out_dir:
            return ui.markdown("_Community metrics unavailable — run a simulation first._")
        diag = community_report(out_dir, state.config.get() or None)
        return ui.markdown(format_community_report(diag))

    @reactive.calc
    def _network_pressure() -> pd.DataFrame | None:
        """The run's predatorPressure frame, or None when the run did not write it."""
        res = results_obj.get()
        if res is None:
            return None
        try:
            df = res.predator_pressure()
        except (FileNotFoundError, ValueError, KeyError):
            return None
        return df if df is not None and not df.empty else None

    _NO_NETWORK = (
        "No food-web flows in this run: it needs the predatorPressure output "
        "(output.diet.pressure.enabled = true)."
    )

    @render.ui
    def network_summary():
        from osmose.network_indicators import network_indicators

        if results_obj.get() is None:
            return ui.div("Load or run a simulation first.", style=STYLE_EMPTY)
        df = _network_pressure()
        if df is None:
            return ui.div(_NO_NETWORK, style=STYLE_EMPTY)
        years = float(input.network_last_years() or 10)
        try:
            ind = network_indicators(df, last_years=years).as_dict()
        except ValueError as e:
            return ui.div(f"Indicators unavailable: {e}", style=STYLE_EMPTY)
        return network_summary_table(ind, years)

    @render_plotly
    def network_chart():
        from osmose.network_indicators import INDICATOR_INFO, network_indicators_timeseries

        tmpl = _tpl(input)
        df = _network_pressure()
        if df is None:
            return go.Figure().update_layout(template=tmpl, title="No food-web flows")
        key = input.network_indicator() or "A_DC"
        label = INDICATOR_INFO.get(key, (key, ""))[0]
        ts = network_indicators_timeseries(df)
        fig = go.Figure(go.Scatter(x=ts["Time"], y=ts[key], mode="lines", name=label))
        fig.update_layout(
            template=tmpl,
            title=label,
            xaxis_title="Year",
            showlegend=False,
            margin={"l": 70},
        )
        return fig

    @render_plotly
    def comparison_chart():
        tmpl = _tpl(input)
        selected = input.compare_runs_select()
        if not selected or len(selected) < 1:
            return go.Figure().update_layout(title="Select runs to compare", template=tmpl)

        from osmose.history import default_run_history
        from osmose.plotting import make_run_comparison

        history = default_run_history()
        try:
            records = [history.load_run(ts) for ts in selected]
        except Exception:
            return go.Figure().update_layout(title="No run history found", template=tmpl)
        metric = input.compare_metric()
        fig = make_run_comparison(records, metrics=[metric])
        fig.update_layout(template=tmpl)
        return fig

    @render.ui
    def config_diff_table():
        selected = input.compare_runs_select()
        if not selected or len(selected) < 2:
            return ui.div("Select 2+ runs to see config differences.", style=STYLE_EMPTY)

        from osmose.history import default_run_history

        history = default_run_history()
        try:
            diffs = history.compare_runs_multi(list(selected))
        except Exception:
            return ui.div("No run history found.")

        if not diffs:
            return ui.div("No config differences found.", style=STYLE_EMPTY)

        # Build table header: Parameter | Run 1 | Run 2 | ...
        headers = [ui.tags.th("Parameter")]
        for i in range(len(selected)):
            headers.append(ui.tags.th(f"Run {i + 1}"))

        rows = []
        for diff in diffs:
            cells = [ui.tags.td(diff["key"], style=STYLE_MONO_KEY)]
            for val in diff["values"]:
                cells.append(ui.tags.td(str(val) if val is not None else "—"))
            rows.append(ui.tags.tr(*cells))

        return ui.tags.table(
            ui.tags.thead(ui.tags.tr(*headers)),
            ui.tags.tbody(*rows),
            class_="table table-sm table-striped",
            style="font-size: 13px;",
        )

    @render_plotly
    def run_delta_chart():
        tmpl = _tpl(input)
        selected = input.compare_runs_select()
        if not selected or len(selected) != 2:
            return go.Figure().update_layout(
                title="Select exactly 2 runs (1st = baseline, 2nd = variant)", template=tmpl
            )
        from osmose.history import default_run_history
        from osmose.plotting import make_run_delta_chart

        metric = input.compare_metric()
        try:
            records = [default_run_history().load_run(ts) for ts in selected]
            deltas = _delta_for_selected(records, metric, int(input.compare_window_years()))
        except Exception as e:
            return go.Figure().update_layout(title=f"Could not compute delta: {e}", template=tmpl)
        fig = make_run_delta_chart(deltas, metric=metric)
        fig.update_layout(template=tmpl)
        return fig

    @render.ui
    def run_delta_table():
        selected = input.compare_runs_select()
        if not selected or len(selected) != 2:
            return ui.div(
                "Select exactly 2 runs to see the per-species output delta "
                "(1st = baseline, 2nd = variant). The config diff above supports more than 2.",
                style=STYLE_EMPTY,
            )
        from osmose.analysis import format_delta_report
        from osmose.history import default_run_history

        metric = input.compare_metric()
        try:
            records = [default_run_history().load_run(ts) for ts in selected]
            window_years = int(input.compare_window_years())
            deltas = _delta_for_selected(records, metric, window_years)
        except Exception as e:
            return ui.div(f"Could not load run outputs: {e}")
        return ui.markdown(format_delta_report(deltas, metric=metric, window_years=window_years))

    @render.download_button(
        filename=lambda: (  # type: ignore[arg-type]
            f"osmose_{input.result_type()}"
            + (f"_{input.result_species()}" if input.result_species() != "all" else "")
            + ".csv"
        )
    )
    def download_results_csv():
        import tempfile

        from osmose.results import OsmoseResults

        out_dir = _safe_output_dir(input.output_dir())
        if out_dir is None:
            ui.notification_show(
                "No valid output directory: must be inside the working directory. "
                "Load results first.",
                type="warning",
                duration=5,
            )
            return

        res = OsmoseResults(out_dir)
        sp = input.result_species()
        species = sp if sp != "all" else None
        df = res.export_dataframe(input.result_type(), species=species)

        if df.empty:
            ui.notification_show(
                "No data available for the selected output type and species filter.",
                type="warning",
                duration=5,
            )
            return

        tmp_dir = Path(tempfile.mkdtemp(prefix="osmose_export_"))
        csv_path = tmp_dir / "export.csv"
        df.to_csv(csv_path, index=False)
        atexit.register(shutil.rmtree, str(tmp_dir), True)
        return str(csv_path)

    scenario_diff_server(input, output, session, state)
