"""The Calibration page's live-run panels as pure view builders (UI analysis M3, eighth step).

The renderers in ``calibration_handlers`` keep the snapshot read and the clock; everything they
show is built here from plain values, so it can be tested without a session.

Text goes into ``ui.tags`` (and ``ui.notification_show``) unescaped: htmltools escapes it once.
These panels used to call ``html.escape`` first, which escaped twice, so an error message,
species label or parameter key with ``&``, ``<`` or a quote showed its entity (``&amp;``,
``&#x27;``) on the page. The scan warning showed ``&#x27;`` whenever the ``OSError`` named a
file, since Python quotes the filename.
"""

from __future__ import annotations

from shiny import ui

from osmose.calibration.checkpoint import CheckpointReadResult, liveness_state
from ui.pages.calibration_helpers import _aria_for_state, _format_elapsed


def scan_failure_message(e: OSError) -> str:
    """The warning shown once per error class when the results directory cannot be scanned."""
    return (
        f"Calibration directory scan failed ({type(e).__name__}: {e}) — "
        "dashboard will retry. Check the results directory's mount/perms."
    )


def run_header_view(active: CheckpointReadResult, age: float):
    """Header of the active run: optimizer, phase, generation, elapsed time and liveness.

    ``age`` is the seconds since the checkpoint was last written; it is read only for an
    ``ok`` checkpoint.
    """
    if active.kind == "no_run":
        return ui.tags.div("No active calibration run", class_="text-muted small")
    if active.kind == "corrupt":
        return ui.tags.div(
            f"Checkpoint unreadable ({active.error_summary or ''})",
            class_="alert alert-danger",
        )
    if active.kind == "partial":
        return ui.tags.div("Checkpoint updating…", class_="text-warning small")
    ckpt = active.checkpoint
    assert ckpt is not None  # CheckpointReadResult invariant: kind == "ok"

    gen_str = (
        f"gen {ckpt.generation} / {ckpt.generation_budget}"
        if ckpt.generation_budget
        else f"gen {ckpt.generation}"
    )
    state_text = liveness_state(age)
    state_dot = "●" if state_text in ("live", "stalled") else "○"
    patience = (
        f"⏱ patience {ckpt.gens_since_improvement}" if ckpt.gens_since_improvement > 0 else ""
    )
    return ui.tags.div(
        ui.tags.div(
            f"{ckpt.optimizer.upper()} · phase {ckpt.phase}  |  "
            f"{gen_str}  |  elapsed {_format_elapsed(ckpt.elapsed_seconds)}",
            class_="fw-bold",
        ),
        ui.tags.div(
            f"{patience}   {state_dot} {state_text} (last update {int(age)}s ago)",
            class_="small text-muted",
            **{"aria-live": "polite", "aria-atomic": "false"},
        ),
        class_="run-header mb-2",
    )


def _proxy_cells(row: dict) -> tuple[str, str]:
    """The badge and magnitude text of one proxy row."""
    state = row["state"]
    if state == "in_range":
        return "✓", f"≈{row['magnitude']:.2f}×"
    if state == "out_of_range":
        return "✗", f"{row['magnitude']:.2f}× {row['direction']}"
    if state == "extinct":
        return "☠", "extinct"
    return "—", ""


def proxy_table_view(rows: list[dict]):
    """The ICES proxy table from ``_build_proxy_rows``, or the banner its sentinel row asks for."""
    if rows and rows[0]["state"] == "objective_disabled":
        return ui.tags.div(
            "ICES proxy unavailable: this run does not use banded-loss objectives. "
            "Authoritative verdict will appear in Results tab on completion.",
            class_="alert alert-info small",
        )
    if rows and rows[0]["state"] == "not_implemented":
        return ui.tags.div(
            "ICES proxy: per-species residuals were not exposed by losses.py "
            "despite banded-loss being configured. This is a bug — please file an "
            "issue and include the checkpoint filename.",
            class_="alert alert-danger small",
        )

    n_in = sum(r["state"] == "in_range" for r in rows)
    n_out = sum(r["state"] in ("out_of_range", "extinct") for r in rows)
    n_na = len(rows) - n_in - n_out
    table_rows = []
    for r in rows:
        badge, mag_text = _proxy_cells(r)
        table_rows.append(
            ui.tags.tr(
                ui.tags.td(r["species"]),
                ui.tags.td(f"loss {r['loss']:.2f}"),
                ui.tags.td(f"band [{r['band'][0]:.2f}, {r['band'][1]:.2f}]"),
                ui.tags.td(
                    badge,
                    **{"aria-label": _aria_for_state(r["state"], r["magnitude"], r["direction"])},
                ),
                ui.tags.td(mag_text),
            )
        )
    return ui.tags.div(
        ui.tags.table(
            ui.tags.thead(
                ui.tags.tr(
                    ui.tags.th("species"),
                    ui.tags.th("loss"),
                    ui.tags.th("band"),
                    ui.tags.th(""),
                    ui.tags.th("magnitude"),
                )
            ),
            ui.tags.tbody(*table_rows),
            class_="table table-sm",
        ),
        ui.tags.div(
            f"{n_in}/{len(rows)} in-band (proxy) · {n_out} out · {n_na} n/a · "
            "authoritative ICES verdict appears in Results tab after completion.",
            class_="small text-muted",
        ),
    )


def best_params_view(rows: list[dict]):
    """The collapsible "Current best parameters" table from ``_build_param_rows``."""
    return ui.tags.details(
        ui.tags.summary("Current best parameters"),
        ui.tags.table(
            ui.tags.tbody(
                *[
                    ui.tags.tr(
                        ui.tags.td(r["key"]),
                        ui.tags.td(f"{r['value']:.4f}"),
                        ui.tags.td(
                            ui.tags.span(f"[{r['bound_badge']}]", class_="text-warning small")
                            if r["bound_badge"]
                            else ""
                        ),
                    )
                    for r in rows
                ]
            ),
            class_="table table-sm small",
        ),
    )


def other_runs_badge_view(n_others: int):
    """The "N other live runs" notice with its switch button; empty when there are none."""
    if n_others == 0:
        return ui.tags.div()
    label = "1 other live run" if n_others == 1 else f"{n_others} other live runs"
    return ui.tags.div(
        ui.tags.span(f"📡 {label}", class_="me-2"),
        ui.input_action_button(
            "btn_switch_other_run",
            "[switch]",
            class_="btn-sm btn-outline-secondary",
            # `aria-label` has a hyphen, so it is passed through **kwargs as an HTML attribute;
            # pyright cannot tell the dict holds no named parameter such as `disabled`.
            **{"aria-label": "Switch to next-most-recent live run"},  # type: ignore[arg-type]
        ),
        class_="alert alert-info py-1 small",
    )
