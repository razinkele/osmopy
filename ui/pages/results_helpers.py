"""Stateless helpers of the Results page: chart and table builders, run choices, path checks."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shiny import ui

from ui.state import get_theme_mode

_OSMOSE_TMP_PREFIXES: tuple[str, ...] = (
    "osmose_run_",
    "osmose_demo_",
    "osmose_export_",
    "osmose_cal_",
    "osmose_val_",
    "osmose_sens_",
)


def _empty_live() -> go.Figure:
    return go.Figure(layout={"template": "osmose"})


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


# The value column each result type is plotted from (a type not listed is its own column).
RESULT_VALUE_COLUMNS: dict[str, str] = {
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

RESULT_TITLES: dict[str, str] = {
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

# Distribution outputs, drawn as stacked areas.
STRUCTURED_RESULT_TYPES: frozenset[str] = frozenset(
    {
        "biomass_by_age",
        "biomass_by_size",
        "biomass_by_tl",
        "abundance_by_age",
        "abundance_by_size",
        "yield_by_age",
        "yield_by_size",
    }
)


def result_value_column(rtype: str) -> str:
    return RESULT_VALUE_COLUMNS.get(rtype, rtype)


def result_title(rtype: str) -> str:
    return RESULT_TITLES.get(rtype, rtype.title())


def results_figure_kind(rtype: str, ensemble: bool, ensemble_types) -> str:
    """Which figure the Results chart draws for ``rtype``.

    One of ``ensemble`` (replicate mean with CI bands), ``diet`` (a placeholder: the diet is the
    heatmap below), ``structured`` (stacked area), ``mortality_rate``, ``size_spectrum``,
    ``community`` (Sheldon spectrum or ABC, computed from the run directory rather than the
    loaded results) or ``timeseries``. ``ensemble`` is chosen only when ensemble mode is on and
    the type has replicate aggregation; with no replicate data the caller asks again with
    ``ensemble=False``.
    """
    if ensemble and rtype in ensemble_types:
        return "ensemble"
    if rtype == "diet":
        return "diet"
    if rtype in STRUCTURED_RESULT_TYPES:
        return "structured"
    if rtype in ("mortality_rate", "size_spectrum"):
        return rtype
    if rtype in ("sheldon_spectrum", "abc_curve"):
        return "community"
    return "timeseries"


def _tpl(input=None) -> str:
    """Return the Plotly template name for the current theme."""
    if input is None:
        return "osmose"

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
