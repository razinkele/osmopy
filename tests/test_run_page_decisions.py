"""The Run page's decisions, as pure functions (UI analysis M3, sixth step).

``handle_run`` keeps its input reads, console/status writes and launches; whether a run may
start and what the console says after validation are ``run_block`` and ``validation_log``
(``ui/pages/run_helpers.py``). ``_render_live_map`` keeps its input reads, pacing and sends;
the filters, camera, controls and which message carries a frame are built in
``ui/pages/live_movement_render.py``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from ui.pages.live_movement_render import (
    live_filters,
    live_map_widgets,
    live_send_kind,
    live_view_state,
)
from ui.pages.run_helpers import RunBlock, run_block, validation_log

ROOT = Path(__file__).resolve().parents[1]
_RUN = ROOT / "ui" / "pages" / "run.py"

_SHORT_RUN = {"simulation.time.nyear": "5", "output.start.year": "10"}
_BACKGROUND = {
    "simulation.time.nyear": "5",
    "simulation.nbackground": "1",
    "species.type.sp9": "background",
    "species.name.sp9": "Yeti",
}
_LEGACY_JAR = "osmose-java/osmose_4.3.3-jar-with-dependencies.jar"
_CURRENT_JAR = "osmose-java/osmose-4.4.1-jar-with-dependencies.jar"


# --- run_block ----------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["python", "java", "csharp"])
def test_a_run_that_writes_nothing_is_blocked_on_every_engine(engine):
    block = run_block(_SHORT_RUN, engine, "", _LEGACY_JAR)
    assert isinstance(block, RunBlock)
    assert block.heading == "--- RUN BLOCKED (no output would be written) ---"
    assert block.status == "Run blocked: output.start.year is beyond the run"
    assert "output.start.year is 10" in block.reason


def test_the_start_year_check_reads_the_override_box():
    assert run_block(_SHORT_RUN, "python", "simulation.time.nyear = 20", _LEGACY_JAR) is None


def test_the_start_year_check_comes_before_the_engine_check():
    block = run_block(_BACKGROUND | {"output.start.year": "10"}, "java", "", _LEGACY_JAR)
    assert block is not None and "output.start.year" in block.reason


def test_java_is_judged_against_the_selected_jar():
    """A 4.3.3 jar cannot run background species at all; 4.4.1 runs the supported ones and
    names the species it cannot run."""
    block = run_block(_BACKGROUND, "java", "", _LEGACY_JAR)
    assert block is not None
    assert block.heading == "--- RUN BLOCKED (engine not supported) ---"
    assert block.status == "Java engine not supported for this configuration"
    assert "4.4.x" in block.reason
    block = run_block(_BACKGROUND, "java", "", _CURRENT_JAR)
    assert block is not None and "Yeti" in block.reason


def test_the_java_check_is_for_java_alone():
    assert run_block(_BACKGROUND, "python", "", _LEGACY_JAR) is None


def test_the_csharp_check_carries_the_engines_reason(monkeypatch):
    import ui.pages.run_helpers as helpers

    monkeypatch.setattr(helpers, "csharp_block_reason", lambda config, text: f"no: {text}")
    block = run_block({"simulation.time.nyear": "5"}, "csharp", "k = 1", "")
    assert block == RunBlock(
        "--- RUN BLOCKED (engine not supported) ---",
        "C# engine not supported for this configuration",
        "no: k = 1",
    )
    monkeypatch.setattr(helpers, "csharp_block_reason", lambda config, text: None)
    assert run_block({"simulation.time.nyear": "5"}, "csharp", "", "") is None


# --- validation_log -----------------------------------------------------------------------


def test_errors_block_the_run_and_list_the_warnings_after_them():
    lines, status = validation_log(["e1", "e2"], ["w1"])
    assert lines == [
        "--- VALIDATION ERRORS (run blocked) ---",
        "e1",
        "e2",
        "--- WARNINGS ---",
        "w1",
    ]
    assert status == "Validation failed: 2 error(s)"


def test_errors_without_warnings_have_no_warnings_heading():
    lines, status = validation_log(["e1"], [])
    assert lines == ["--- VALIDATION ERRORS (run blocked) ---", "e1"]
    assert status == "Validation failed: 1 error(s)"


def test_warnings_alone_let_the_run_continue():
    assert validation_log([], ["w1"]) == (["--- WARNINGS (continuing anyway) ---", "w1"], None)


def test_a_clean_config_starts_with_an_empty_console():
    assert validation_log([], []) == ([], None)


# --- live map -----------------------------------------------------------------------------


def test_live_filters_read_all_as_no_filter():
    assert live_filters("__all__", "__all__") == (None, None)
    assert live_filters(None, None) == (None, None)
    assert live_filters("Cod", "2") == ("Cod", 2)


def test_the_live_camera_centres_on_the_grid():
    snap = SimpleNamespace(lat_min=54.0, lat_max=58.0, lon_min=10.0, lon_max=20.0)
    assert live_view_state(snap) == {"latitude": 56.0, "longitude": 15.0, "zoom": 5}


def test_the_live_controls_reset_to_the_camera_and_end_with_the_legend():
    view = {"latitude": 56.0, "longitude": 15.0, "zoom": 5}
    legend = {"type": "legend-marker"}
    widgets = live_map_widgets(view, legend)
    assert widgets[-1] is legend
    assert len(widgets) == 6
    resets = [w for w in widgets if "initialViewState" in w]
    assert len(resets) == 1
    assert resets[0]["initialViewState"] == {"pitch": 0, "bearing": 0, **view}


def test_live_send_kind():
    assert live_send_kind(False, "dots", None) == "first"
    assert live_send_kind(False, "dots", "dots") == "first"  # a new run redraws with the camera
    assert live_send_kind(True, "dots", "heatmap") == "swap"
    assert live_send_kind(True, "dots", "dots") == "partial"


# --- the handlers use them ----------------------------------------------------------------


def _function(name: str) -> ast.AST:
    for node in ast.walk(ast.parse(_RUN.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in run.py")


def _called(fn: ast.AST) -> set[str]:
    return {ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}


def test_handle_run_decides_through_the_helpers():
    fn = _function("handle_run")
    calls = _called(fn)
    assert {"run_block", "validation_log"} <= calls
    # The checks the helper owns are not repeated inline.
    assert not {"start_year_block_reason", "csharp_block_reason", "java_engine_block_reason"} & (
        calls
    )
    assert "RUN BLOCKED" not in ast.unparse(fn)
    assert "VALIDATION ERRORS" not in ast.unparse(fn)


def test_the_live_map_effect_builds_through_the_helpers():
    fn = _function("_render_live_map")
    calls = _called(fn)
    assert {"live_filters", "live_view_state", "live_map_widgets", "live_send_kind"} <= calls
    src = ast.unparse(fn)
    assert "'__all__'" not in src
    assert "reset_view_widget_for" not in src
    assert 'kind == "first"' in _RUN.read_text(encoding="utf-8")
