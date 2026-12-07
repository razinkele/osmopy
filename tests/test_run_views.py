"""The Run page's status panels, built from plain values (ui/pages/run_views.py)."""

from types import SimpleNamespace

import numpy as np
from shiny import ui

from osmose.engine_capabilities import EngineCapability
from ui.pages.run_views import (
    CONSOLE_LINES,
    engine_capability_view,
    live_status_view,
    run_console_view,
    run_progress_view,
)


def html(tag) -> str:
    return str(ui.TagList(tag).get_html_string())


def _snap(truncated=False, date=""):
    return SimpleNamespace(
        step=4, n_steps=24, truncated=truncated, sp_id=np.zeros(300), n_total=900, date_label=date
    )


def _cap(can_run=True, block=None, pop=(), empty=(), notable=""):
    return EngineCapability("python", can_run, block, list(pop), list(empty), notable)


# --- live status line -------------------------------------------------------------------------


def test_status_line_without_a_snapshot_is_the_status_alone():
    assert html(live_status_view("running", None, "")) == "<p>running</p>"


def test_status_line_carries_date_step_school_cap_and_note_in_order():
    out = html(live_status_view("running", _snap(truncated=True, date="Jan 1990"), "heatmap"))
    assert out == "<p>running · Jan 1990 step 5/24 — showing 300 of 900 schools · heatmap</p>"


def test_status_line_names_the_school_cap_only_when_truncated():
    assert "showing" not in html(live_status_view("running", _snap(truncated=False), ""))


def test_status_line_escapes_once():
    assert "done &lt;b&gt;" in html(live_status_view("done <b>", None, ""))


# --- engine capability ------------------------------------------------------------------------


def test_capability_without_a_config_asks_for_one():
    assert "Load a configuration" in html(engine_capability_view(None))


def test_a_blocked_engine_shows_the_reason_as_a_warning():
    out = html(engine_capability_view(_cap(can_run=False, block="needs <bioen>")))
    assert 'class="alert alert-warning"' in out
    assert "needs &lt;bioen&gt;" in out
    assert "Will populate" not in out


def test_capability_lists_pages_and_dashes_for_empty_lists():
    out = html(engine_capability_view(_cap(pop=["Results", "Diet"], notable="note")))
    assert "Results, Diet" in out
    assert "(this engine): </strong>—" in out  # nothing left empty for this engine


# --- progress ---------------------------------------------------------------------------------


def test_progress_bar_width_and_label():
    out = html(run_progress_view(6, 24, 24))
    assert 'style="width: 25%"' in out and ">25%<" in out
    assert "Year 1/1" in out


def test_progress_with_no_steps_is_zero_not_a_crash():
    assert 'style="width: 0%"' in html(run_progress_view(0, 0, 0))


def test_progress_label_is_a_sibling_of_the_track_not_inside_it():
    """Bootstrap's .progress is overflow:hidden, so a label inside it is clipped."""
    tag = run_progress_view(6, 24, 24)
    track, label = tag.children
    assert "progress" in track.attrs["class"].split()
    assert label.name == "small"


# --- console ----------------------------------------------------------------------------------


def test_console_placeholder_before_any_output():
    assert "No output yet" in html(run_console_view([], None))


def test_console_shows_only_the_last_lines():
    lines = [f"line {i}" for i in range(250)]
    out = html(run_console_view(lines, None))
    assert "line 49\n" not in out and "line 50\n" in out
    assert out.count("line ") == CONSOLE_LINES == 200


def test_console_appends_the_step_line_while_running():
    out = html(run_console_view(["started"], (6, 24, 1.0)))
    assert "started\nrunning · step 6/24 (25%)" in out
    assert html(run_console_view([], (6, 24, 1.0))).count("running · step") == 1


def test_console_escapes_once():
    assert "&lt;b&gt;" in html(run_console_view(["<b>"], None))
