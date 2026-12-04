"""Stateless helpers for the calibration page (moved out of calibration_handlers, UI analysis M3).

No reactive state and no module globals: row builders for the live dashboard, parameter
selection, per-species stats and the preflight modals.
"""

from __future__ import annotations

import math

import numpy as np
from shiny import ui
from shiny.types import SilentException

from osmose.calibration.checkpoint import (
    CalibrationCheckpoint,
)
from osmose.schema.base import ParamType
from osmose.schema.registry import ParameterRegistry

_PROXY_EPS = 1e-9
_STATE_ORDER = {"out_of_range": 0, "in_range": 1, "extinct": 2}
_BOUND_DISTANCE_THRESHOLD = 0.05  # 5% of bound range


def _format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m"


def _build_proxy_rows(ckpt: CalibrationCheckpoint) -> list[dict]:
    """Compute proxy-table rows. When proxy_source != 'banded_loss',
    returns a single sentinel row signalling the renderer to display a banner."""
    if ckpt.proxy_source != "banded_loss":
        return [
            {
                "state": ckpt.proxy_source,
                "species": "",
                "loss": 0.0,
                "band": (0.0, 0.0),
                "magnitude": 0.0,
                "direction": "",
            }
        ]

    assert ckpt.species_labels is not None
    assert ckpt.per_species_residuals is not None
    assert ckpt.per_species_sim_biomass is not None
    assert ckpt.banded_targets is not None

    rows: list[dict] = []
    for i, sp in enumerate(ckpt.species_labels):
        residual = ckpt.per_species_residuals[i]
        sim_biomass = ckpt.per_species_sim_biomass[i]
        lo, hi = ckpt.banded_targets[sp]
        target_mean = math.sqrt(lo * hi)  # Inv 9 ensures lo > 0
        if sim_biomass == 0.0:
            state, direction, magnitude = "extinct", "", 0.0
        elif residual <= _PROXY_EPS:
            state = "in_range"
            magnitude = sim_biomass / target_mean
            direction = ""
        else:
            state = "out_of_range"
            magnitude = sim_biomass / target_mean
            direction = "overshoot" if sim_biomass > hi else "undershoot"
        rows.append(
            {
                "species": sp,
                "state": state,
                "loss": residual,
                "band": (lo, hi),
                "magnitude": magnitude,
                "direction": direction,
            }
        )
    rows.sort(key=lambda r: _STATE_ORDER[r["state"]])
    return rows


def _build_param_rows(ckpt: CalibrationCheckpoint) -> list[dict]:
    """Current-best-parameters rows with bound-distance hints."""
    rows: list[dict] = []
    for key in sorted(ckpt.param_keys):
        idx = ckpt.param_keys.index(key)
        x_log10 = ckpt.best_x_log10[idx]
        lo, hi = ckpt.bounds_log10[key]
        rng = hi - lo
        if rng <= 0:
            badge = ""
        elif (hi - x_log10) / rng < _BOUND_DISTANCE_THRESHOLD:
            badge = "at upper bound"
        elif (x_log10 - lo) / rng < _BOUND_DISTANCE_THRESHOLD:
            badge = "at lower bound"
        else:
            badge = ""
        rows.append({"key": key, "value": ckpt.best_parameters[key], "bound_badge": badge})
    return rows


def _aria_for_state(state: str, magnitude: float, direction: str) -> str:
    if state == "in_range":
        return "in band"
    if state == "out_of_range":
        return f"out of band — {magnitude:.2f} times {direction}"
    if state == "extinct":
        return "extinct"
    return "proxy unavailable"


def get_calibratable_params(registry: ParameterRegistry, n_species: int) -> list[dict]:
    """Get all numeric species-indexed params suitable for calibration."""
    params = []
    for field in registry.all_fields():
        if not field.indexed:
            continue
        if field.param_type not in (ParamType.FLOAT, ParamType.INT):
            continue
        if field.min_val is None or field.max_val is None:
            continue
        for i in range(n_species):
            key = field.resolve_key(i)
            params.append(
                {
                    "key": key,
                    "label": f"{field.description} (sp{i})",
                    "category": field.category,
                    "lower": field.min_val,
                    "upper": field.max_val,
                }
            )
    return params


def collect_selected_params(
    input: object, state, config: dict[str, str] | None = None
) -> list[dict]:
    """Return calibratable param dicts where the checkbox is checked.

    Args:
        config: If provided, use this instead of reading state.config (for thread safety).
    """
    cfg = config if config is not None else state.config.get()
    try:
        n_species = int(float(cfg.get("simulation.nspecies", "3") or "3"))
    except (ValueError, TypeError):
        n_species = 3
    all_params = get_calibratable_params(state.registry, n_species)
    selected = []
    for p in all_params:
        input_id = f"cal_param_{p['key'].replace('.', '_')}"
        try:
            val = getattr(input, input_id)
        except AttributeError:
            continue
        try:
            if val():
                selected.append(p)
        except (SilentException, AttributeError):
            continue
    return selected


def build_free_params(selected: list[dict]) -> list:
    """Convert selected param dicts to FreeParameter objects."""
    from osmose.calibration.problem import FreeParameter

    return [
        FreeParameter(key=p["key"], lower_bound=p["lower"], upper_bound=p["upper"])
        for p in selected
    ]


def _extract_species_stats(results, species_names: list[str], n_eval_years: int = 10) -> dict:
    """Extract mean/cv/trend/yield-mean per species from simulation results."""
    bio = results.biomass()
    total_years = len(bio)
    eval_data = bio.iloc[-n_eval_years:] if total_years > n_eval_years else bio

    try:
        yld = results.yield_biomass()
    except Exception:
        yld = None

    stats: dict[str, float] = {}
    for sp in species_names:
        if sp not in eval_data.columns:
            continue
        vals = eval_data[sp].values.astype(float)
        mean_val = float(np.mean(vals))
        stats[f"{sp}_mean"] = mean_val

        if yld is not None and sp in yld.columns:
            yvals = yld[sp].values.astype(float)
            yeval = yvals[-n_eval_years:] if len(yvals) > n_eval_years else yvals
            if yeval.size > 0:
                stats[f"{sp}_yield_mean"] = float(np.mean(yeval))

        if mean_val > 0:
            stats[f"{sp}_cv"] = float(np.std(vals) / mean_val)
        else:
            stats[f"{sp}_cv"] = 10.0

        if len(vals) >= 3:
            x = np.arange(len(vals), dtype=float)
            slope = np.polyfit(x, vals, 1)[0]
            stats[f"{sp}_trend"] = float(abs(slope) / (mean_val + 1.0))
        else:
            stats[f"{sp}_trend"] = 0.0

    return stats


def build_preflight_modal(result_or_error):
    """Dispatch on payload: PreflightEvalError → red-banner modal;
    anything else → existing success-shape modal."""
    from osmose.calibration.preflight import PreflightEvalError

    if isinstance(result_or_error, PreflightEvalError):
        return _build_preflight_error_modal(result_or_error)
    return _build_preflight_success_modal(result_or_error)


def _build_preflight_error_modal(exc):
    """Render a red-banner modal for PreflightEvalError. Dismissal-only —
    no retry button in this iteration."""
    stage = getattr(exc, "stage", "unknown")
    body = ui.div(
        ui.div(
            ui.tags.strong(f"Preflight failed — {stage} stage"),
            ui.br(),
            ui.tags.span(str(exc)),
            class_="alert alert-danger",
            role="alert",
        ),
        ui.p(
            "Recovery: try narrowing parameter bounds, reducing the Morris "
            "sample budget, or re-running with n_workers=1 to see the "
            "underlying sample-evaluation exception.",
            class_="mt-3",
        ),
    )
    footer = ui.tags.button("Close", class_="btn btn-secondary", **{"data-bs-dismiss": "modal"})
    return ui.modal(
        body,
        title="Pre-flight Screening Failed",
        footer=footer,
        easy_close=True,
        size="l",
    )


def _build_preflight_success_modal(result):
    """Build a modal dialog showing pre-flight issues with fix checkboxes.

    Returns a ``ui.modal()`` if there are issues, or ``None`` if the result is clean.
    Auto-fixable issues get checkboxes; non-fixable issues are shown as text.
    """
    if not result.issues:
        return None

    body_items = []
    body_items.append(
        ui.p(
            f"Pre-flight screening completed in {result.elapsed_seconds:.1f}s. "
            f"{len(result.survivors)} of {len(result.screening)} parameters survived."
        )
    )

    fixable_idx = 0
    for issue in result.issues:
        severity_class = "text-danger" if issue.severity.value == "error" else "text-warning"
        if issue.auto_fixable:
            body_items.append(
                ui.div(
                    ui.input_checkbox(
                        f"preflight_fix_{fixable_idx}",
                        ui.span(
                            ui.tags.strong(issue.message, class_=severity_class),
                            ui.br(),
                            ui.tags.em(issue.suggestion),
                        ),
                        value=True,
                    ),
                    class_="mb-2",
                )
            )
            fixable_idx += 1
        else:
            body_items.append(
                ui.div(
                    ui.tags.strong(issue.message, class_=severity_class),
                    ui.br(),
                    ui.tags.em(issue.suggestion),
                    class_="mb-2",
                )
            )

    footer = ui.div(
        ui.input_action_button(
            "btn_preflight_apply", "Apply Selected & Start", class_="btn-success me-2"
        ),
        ui.tags.button("Cancel", class_="btn btn-secondary", **{"data-bs-dismiss": "modal"}),
    )

    return ui.modal(
        *body_items,
        title="Pre-flight Screening Results",
        footer=footer,
        easy_close=True,
        size="l",
    )


def apply_preflight_fixes(free_params, issues, checked):
    """Apply selected pre-flight fixes to the free parameter list.

    - NEGLIGIBLE: remove the parameter entirely.
    - BOUND_TIGHT: widen bounds by 10% of span on each side.
    - BLOWUP: tighten bounds by 10% of span on each side.

    Args:
        free_params: List of FreeParameter objects.
        issues: List of auto-fixable PreflightIssue objects.
        checked: List of booleans indicating which fixes are selected.

    Returns:
        Updated list of FreeParameter objects.
    """
    from osmose.calibration.preflight import IssueCategory
    from osmose.calibration.problem import FreeParameter

    # Build a map of param_key -> list of (issue, is_checked)
    removals: set[str] = set()
    bound_adjustments: dict[str, list[tuple]] = {}

    for issue, is_checked in zip(issues, checked):
        if not is_checked:
            continue
        if issue.category is IssueCategory.NEGLIGIBLE and issue.param_key:
            removals.add(issue.param_key)
        elif issue.category is IssueCategory.BOUND_TIGHT and issue.param_key:
            bound_adjustments.setdefault(issue.param_key, []).append(("widen",))
        elif issue.category is IssueCategory.BLOWUP and issue.param_key:
            bound_adjustments.setdefault(issue.param_key, []).append(("tighten",))

    result = []
    for fp in free_params:
        if fp.key in removals:
            continue
        if fp.key in bound_adjustments:
            lo, hi = fp.lower_bound, fp.upper_bound
            span = hi - lo
            for (action,) in bound_adjustments[fp.key]:
                if action == "widen":
                    lo -= 0.1 * span
                    hi += 0.1 * span
                elif action == "tighten":
                    lo += 0.1 * span
                    hi -= 0.1 * span
            if lo >= hi:
                # Safety: don't create invalid bounds, keep original
                result.append(fp)
            else:
                result.append(
                    FreeParameter(
                        key=fp.key, lower_bound=lo, upper_bound=hi, transform=fp.transform
                    )
                )
        else:
            result.append(fp)

    return result
