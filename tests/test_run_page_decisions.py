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
from ui.pages.run_helpers import (
    RunBlock,
    forcing_block_reason,
    forcing_files,
    run_block,
    validation_log,
)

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


# --- run_block: the biomass forcing files -------------------------------------------------
#
# A scenario stores only the config. After loading one, the page knows no folder, and the
# validation then skips the file references. So whether a run has its plankton and background
# files is judged from the config and the files themselves, as the engine looks for them.

_EEC_DIR = ROOT / "data" / "eec_full"
_NOWHERE = "no_such_forcing_file.nc"


def _eec() -> dict[str, str]:
    from osmose.config.reader import OsmoseConfigReader

    return dict(OsmoseConfigReader().read(_EEC_DIR / "eec_all-parameters.csv"))


def test_the_public_example_has_its_forcing_files():
    cfg = _eec()
    # The engine reads ONE plankton file, the first that a resource names (sp14 of sp14-sp23).
    # The example's background species is commented out of its master file.
    assert forcing_files(cfg) == [("species.file.sp14", "eec_ltlbiomassTons.nc")]
    assert forcing_block_reason(cfg) is None
    assert run_block(cfg, "python", "", "") is None
    # With the background species declared, its file (shipped beside the master) is one more.
    seal = {
        "species.type.sp55": "background",
        "species.file.sp55": "eec_backgroundspecies_biomass.nc",
    }
    assert forcing_files(cfg | seal)[1:] == [("species.file.sp55", seal["species.file.sp55"])]
    assert run_block(cfg | seal, "python", "", "") is None


@pytest.mark.parametrize("known", ["folder", "config key", "neither"])
def test_a_plankton_file_that_is_nowhere_blocks_the_run_however_it_was_loaded(known):
    cfg = _eec() | {"species.file.sp14": _NOWHERE}
    if known == "neither":
        del cfg["_osmose.config.dir"]
    block = run_block(cfg, "python", "", "", source_dir=_EEC_DIR if known == "folder" else None)
    assert isinstance(block, RunBlock)
    assert block.heading == "--- RUN BLOCKED (forcing files not found) ---"
    assert block.status == "Run blocked: forcing files not found"
    assert f"species.file.sp14 = {_NOWHERE}" in block.reason
    assert "sp55" not in block.reason  # the background file is there


@pytest.mark.parametrize("engine", ["python", "java", "csharp"])
def test_no_engine_starts_without_the_forcing_files(engine):
    block = run_block(_eec() | {"species.file.sp14": _NOWHERE}, engine, "", _CURRENT_JAR)
    assert block is not None and block.status == "Run blocked: forcing files not found"


def test_the_start_year_check_comes_before_the_forcing_check():
    cfg = _eec() | {"species.file.sp14": _NOWHERE, "output.start.year": "999"}
    block = run_block(cfg, "python", "", "")
    assert block is not None and "output.start.year" in block.reason


def test_a_plankton_file_the_engine_never_opens_cannot_block():
    assert run_block(_eec() | {"species.file.sp15": _NOWHERE}, "python", "", "") is None


def test_only_an_empty_file_key_names_no_file():
    """The gate reads a file key as the engine does: any value that is not empty is the name,
    ``null`` included, and an empty one hands over to the next resource's key."""
    cfg = _eec() | {"species.file.sp14": "null"}
    assert forcing_files(cfg) == [("species.file.sp14", "null")]
    block = run_block(cfg, "python", "", "")
    assert block is not None and "species.file.sp14 = null" in block.reason
    cfg = _eec() | {"species.file.sp14": ""}
    assert forcing_files(cfg) == [("species.file.sp15", "eec_ltlbiomassTons.nc")]
    assert run_block(cfg, "python", "", "") is None


@pytest.mark.parametrize("count", ["0", None])
def test_a_config_that_declares_no_resources_has_no_plankton_file_to_find(count):
    """The engine opens a plankton file only when ``simulation.nresource`` is above 0."""
    cfg = {k: v for k, v in _eec().items() if k != "simulation.nresource"}
    cfg["species.file.sp14"] = _NOWHERE
    if count is not None:
        cfg["simulation.nresource"] = count
    assert forcing_files(cfg) == []
    assert run_block(cfg, "python", "", "") is None


def test_the_newer_plankton_key_is_judged_too():
    cfg = {k: v for k, v in _eec().items() if not k.startswith("species.file.sp")}
    assert forcing_files(cfg) == []
    block = run_block(cfg | {"species.biomass.file.sp16": _NOWHERE}, "python", "", "")
    assert block is not None and f"species.biomass.file.sp16 = {_NOWHERE}" in block.reason


def test_the_forcing_check_reads_the_override_box():
    block = run_block(_eec(), "python", f"species.file.sp14 = {_NOWHERE}", "")
    assert block is not None and _NOWHERE in block.reason


def test_a_background_file_is_judged_unless_a_total_replaces_it():
    cfg = _BACKGROUND | {"species.file.sp9": _NOWHERE}
    block = run_block(cfg, "python", "", "")
    assert block is not None and f"species.file.sp9 = {_NOWHERE}" in block.reason
    assert run_block(cfg | {"species.biomass.total.sp9": "100"}, "python", "", "") is None


def test_the_legacy_plankton_key_is_judged():
    cfg = {
        "simulation.time.nyear": "5",
        "simulation.nresource": "1",
        "ltl.name.rsc0": "Phyto",
        "ltl.netcdf.file": _NOWHERE,
    }
    block = run_block(cfg, "python", "", "")
    assert block is not None and f"ltl.netcdf.file = {_NOWHERE}" in block.reason
    assert run_block(cfg | {"ltl.netcdf.file": ""}, "python", "", "") is None


def test_a_legacy_config_with_a_total_for_every_resource_does_not_need_the_file():
    """The legacy form runs a resource on its ``ltl.biomass.total`` when the file is not loaded
    (``ResourceState._load_config_ltl``), so such a config starts today and must still start."""
    cfg = {
        "simulation.time.nyear": "5",
        "simulation.nresource": "2",
        "ltl.name.rsc0": "Phyto",
        "ltl.name.rsc1": "Zoo",
        "ltl.netcdf.file": _NOWHERE,
        "ltl.biomass.total.rsc0": "1000",
    }
    assert forcing_files(cfg) == [("ltl.netcdf.file", _NOWHERE)], "Zoo has no total"
    assert run_block(cfg, "python", "", "") is not None
    covered = cfg | {"ltl.biomass.total.rsc1": "500"}
    assert forcing_files(covered) == []
    assert run_block(covered, "python", "", "") is None
    # The engine reads the first ``simulation.nresource`` resources, whatever else is named.
    assert forcing_files(cfg | {"simulation.nresource": "1"}) == []


def test_the_folder_the_run_uses_is_the_one_searched(tmp_path):
    """The page's folder if it knows one, else the folder the config itself carries, else by
    name: the order the run itself uses (``handle_run``)."""
    (tmp_path / "plankton_here.nc").write_bytes(b"")
    cfg = {
        "simulation.time.nyear": "5",
        "simulation.nresource": "1",
        "species.type.sp3": "resource",
        "species.file.sp3": "plankton_here.nc",
    }
    assert run_block(cfg, "python", "", "", source_dir=tmp_path) is None
    assert run_block(cfg | {"_osmose.config.dir": str(tmp_path)}, "python", "", "") is None
    assert run_block(cfg, "python", "", "") is not None
    elsewhere = cfg | {"_osmose.config.dir": str(tmp_path / "gone")}
    assert run_block(elsewhere, "python", "", "") is not None
    assert run_block(elsewhere, "python", "", "", source_dir=tmp_path) is None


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


def test_handle_run_hands_the_gate_the_folder_it_runs_from():
    gate = [
        n
        for n in ast.walk(_function("handle_run"))
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "run_block"
    ]
    assert len(gate) == 1
    folder = [ast.unparse(k.value) for k in gate[0].keywords if k.arg == "source_dir"]
    assert folder == ["state.config_dir.get()"]


def test_every_calibration_start_stops_on_the_forcing_check_before_it_stages():
    """The Calibration page starts engines too (calibration, validation, sensitivity) and has
    no validation gate of its own. Each start is ``if forcing_refused(...): return`` ahead of
    its staging call, on the config and the folder that the staging then gets."""
    src = (ROOT / "ui" / "pages" / "calibration_handlers.py").read_text(encoding="utf-8")
    nodes = list(ast.walk(ast.parse(src)))
    stages = sorted(
        (n.lineno, [ast.unparse(a) for a in n.args[:2]])
        for n in nodes
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "stage_calibration_config"
    )
    guards = sorted(
        (n.lineno, [ast.unparse(a) for a in n.test.args])
        for n in nodes
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Call)
        and ast.unparse(n.test.func) == "forcing_refused"
        and not n.orelse
        and len(n.body) == 1
        and isinstance(n.body[0], ast.Return)
        and n.body[0].value is None
    )
    assert len(guards) == len(stages) == 3
    assert [args for _, args in guards] == [args for _, args in stages]
    assert all(g < s for (g, _), (s, _) in zip(guards, stages, strict=True))
    assert all(g > s for (g, _), (s, _) in zip(guards[1:], stages, strict=False))


def test_the_calibration_guard_refuses_and_says_why(monkeypatch):
    from ui.pages import calibration_handlers

    shown: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        calibration_handlers.ui, "notification_show", lambda *a, **k: shown.append((a, k))
    )
    assert calibration_handlers.forcing_refused(_eec(), _EEC_DIR) is False
    assert shown == []
    missing = _eec() | {"species.file.sp14": _NOWHERE}
    assert calibration_handlers.forcing_refused(missing, _EEC_DIR) is True
    assert len(shown) == 1
    (message,), options = shown[0]
    assert f"species.file.sp14 = {_NOWHERE}" in message
    assert options["type"] == "error"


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
