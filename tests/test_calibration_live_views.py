"""The Calibration page's live-run panels (``ui/pages/calibration_live_views.py``, UI analysis M3).

The renderers used to ``html.escape`` text before putting it in ``ui.tags``, which escape it
again, so ``a&b`` showed as ``a&amp;b`` on the page. These tests render the views and check
that user-visible text is escaped exactly once.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from htmltools import TagList

from osmose.calibration.checkpoint import CalibrationCheckpoint, CheckpointReadResult
from ui.pages.calibration_live_views import (
    best_params_view,
    other_runs_badge_view,
    proxy_table_view,
    run_header_view,
    scan_failure_message,
)

ROOT = Path(__file__).resolve().parent.parent
TRICKY = "cod&west <b>'x'"
ONCE = "cod&amp;west &lt;b&gt;"  # htmltools leaves quotes in text alone


def _ckpt(**over) -> CalibrationCheckpoint:
    base = {
        "optimizer": "de",
        "phase": "test",
        "generation": 3,
        "generation_budget": 10,
        "best_fun": 1.0,
        "per_species_residuals": None,
        "per_species_sim_biomass": None,
        "species_labels": None,
        "best_x_log10": (0.0,),
        "best_parameters": {"k": 1.0},
        "param_keys": ("k",),
        "bounds_log10": {"k": (-1.0, 1.0)},
        "gens_since_improvement": 0,
        "elapsed_seconds": 125.0,
        "timestamp_iso": "2026-05-12T10:00:00+00:00",
        "banded_targets": None,
        "proxy_source": "objective_disabled",
    }
    base.update(over)
    return CalibrationCheckpoint(**base)


def _ok(ckpt: CalibrationCheckpoint) -> CheckpointReadResult:
    return CheckpointReadResult(kind="ok", checkpoint=ckpt, error_summary=None)


def _row(species, state, magnitude=1.0, direction=""):
    return {
        "species": species,
        "state": state,
        "loss": 0.5,
        "band": (1.0, 2.0),
        "magnitude": magnitude,
        "direction": direction,
    }


def test_text_is_escaped_once_not_twice():
    corrupt = str(
        run_header_view(
            CheckpointReadResult(kind="corrupt", checkpoint=None, error_summary=TRICKY), 0.0
        )
    )
    table = str(proxy_table_view([_row(TRICKY, "in_range")]))
    params = str(best_params_view([{"key": TRICKY, "value": 1.0, "bound_badge": ""}]))
    for html in (corrupt, table, params):
        assert ONCE in html, html
        assert "&amp;amp;" not in html and "&amp;lt;" not in html and "&amp;#x27;" not in html


def test_scan_failure_message_is_plain_text():
    msg = scan_failure_message(PermissionError(13, "Permission denied", "/data/a&b"))
    assert "PermissionError: [Errno 13] Permission denied: '/data/a&b'" in msg
    assert "&amp;" not in msg and "&#x27;" not in msg
    # notification_show renders a str with TagList(...).render(), which escapes it once
    shown = TagList(msg).render()["html"]
    assert "Permission denied: '/data/a&amp;b'" in shown and "&amp;amp;" not in shown


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("no_run", "No active calibration run"), ("partial", "Checkpoint updating")],
)
def test_header_without_a_checkpoint(kind, expected):
    view = str(
        run_header_view(CheckpointReadResult(kind=kind, checkpoint=None, error_summary=None), 0.0)
    )
    assert expected in view


def test_header_of_a_live_run():
    view = str(run_header_view(_ok(_ckpt(gens_since_improvement=3)), 12.7))
    assert "DE · phase test" in view
    assert "gen 3 / 10" in view
    assert "elapsed 2m 5s" in view
    assert "patience 3" in view
    assert "● live (last update 12s ago)" in view
    assert 'aria-live="polite"' in view


def test_header_liveness_and_budget_variants():
    idle = str(run_header_view(_ok(_ckpt(generation_budget=None)), 400.0))
    assert "gen 3  |" in idle and "/ " not in idle.split("gen 3")[1][:3]
    assert "○ idle" in idle
    assert "patience" not in idle
    assert "● stalled" in str(run_header_view(_ok(_ckpt()), 120.0))


def test_proxy_table_counts_and_badges():
    rows = [
        _row("a", "out_of_range", 3.0, "overshoot"),
        _row("b", "in_range", 1.2),
        _row("c", "extinct", 0.0),
        _row("d", "no_target"),
    ]
    view = str(proxy_table_view(rows))
    assert "1/4 in-band (proxy) · 2 out · 1 n/a" in view
    assert "3.00× overshoot" in view
    assert "≈1.20×" in view
    assert view.count("✓") == 1 and view.count("✗") == 1 and view.count("—<") == 1
    assert "☠" in view and "extinct" in view
    assert 'aria-label="out of band — 3.00 times overshoot"' in view
    assert 'aria-label="proxy unavailable"' in view


@pytest.mark.parametrize(
    ("state", "expected", "css"),
    [
        ("objective_disabled", "ICES proxy unavailable", "alert-info"),
        ("not_implemented", "This is a bug", "alert-danger"),
    ],
)
def test_proxy_table_banners(state, expected, css):
    view = str(proxy_table_view([_row("", state)]))
    assert expected in view and css in view
    assert "<table" not in view


def test_best_params_marks_bounds():
    view = str(
        best_params_view(
            [
                {"key": "k_a", "value": 9.12345, "bound_badge": "at upper bound"},
                {"key": "k_b", "value": 3.0, "bound_badge": ""},
            ]
        )
    )
    assert "<summary>Current best parameters</summary>" in view
    assert "9.1235" in view and "[at upper bound]" in view
    assert view.count("text-warning") == 1


def test_other_runs_badge():
    assert str(other_runs_badge_view(0)) == "<div></div>"
    one = str(other_runs_badge_view(1))
    assert "1 other live run<" in one and "btn_switch_other_run" in one
    assert "3 other live runs" in str(other_runs_badge_view(3))


def test_the_renderers_delegate_to_the_views():
    """The handlers module builds none of these panels itself any more, and never pre-escapes."""
    src = (ROOT / "ui" / "pages" / "calibration_handlers.py").read_text()
    tree = ast.parse(src)
    called = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    for view in (
        "run_header_view",
        "proxy_table_view",
        "best_params_view",
        "other_runs_badge_view",
        "scan_failure_message",
    ):
        assert view in called, view
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert "html" not in imported
