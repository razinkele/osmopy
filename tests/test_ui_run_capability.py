# tests/test_ui_run_capability.py
import ui.pages.run as run_page


def test_run_page_has_no_engine_tabs_navset():
    # The misleading read-only navset and its mirror observer must be gone.
    with open(run_page.__file__, encoding="utf-8") as _f:
        text = _f.read()
    assert "run_engine_tabs" not in text
    assert "_sync_engine_tab" not in text


def test_run_page_uses_panel_conditional_for_engine_settings():
    with open(run_page.__file__, encoding="utf-8") as _f:
        text = _f.read()
    # Per-engine inputs stay always-registered, visibility via client-side condition.
    assert "panel_conditional" in text
    assert "input.engine_mode" in text
    # All per-engine input ids still present (registered).
    for input_id in (
        "java_opts",
        "run_timeout",
        "param_overrides",
        "py_threads",
        "py_param_overrides",
    ):
        assert input_id in text


def test_py_threads_wired_and_verbosity_removed():
    with open(run_page.__file__, encoding="utf-8") as _f:
        text = _f.read()
    assert "py_verbosity" not in text  # widget removed
    assert "apply_single_run_threads" in text  # py_threads wired via thread_policy
    assert "py_threads" in text  # input still present (wired, not dead)


def test_run_page_source_has_indicator_and_capability_slots():
    with open(run_page.__file__, encoding="utf-8") as _f:
        text = _f.read()
    assert 'output_ui("engine_indicator")' in text
    assert 'output_ui("engine_capability")' in text


def test_run_page_imports_describe_engine_and_renders_capability():
    with open(run_page.__file__, encoding="utf-8") as _f:
        text = _f.read()
    imports = text[text.index("from osmose.engine_capabilities import") :].split(")", 1)[0]
    assert "describe_engine" in imports
    assert "def engine_capability" in text


def test_run_page_has_progress_machinery():
    with open(run_page.__file__, encoding="utf-8") as _f:
        text = _f.read()
    assert 'output_ui("run_progress")' in text
    assert "make_run_observer" in text
    assert "_progress_q" in text  # discriminating: NOT matched by existing "on_progress"
    assert "_progress.set(" in text  # the new reactive value, not the Java on_progress fn
    assert "run_progress_view(" in text  # the bar and its label: tests/test_run_views.py


def test_live_view_uses_expand_gate_not_switch():
    with open(run_page.__file__, encoding="utf-8") as _f:
        text = _f.read()
    assert "input.live_movement_view" not in text  # switch gate removed
    assert "live_view_expanded" in text  # expand gate present
    assert "_auto_enable_live_for_spatial" not in text  # superseded
    assert "choose_live_layer" in text  # heatmap fallback wired


def test_run_server_hardens_against_session_teardown():
    with open(run_page.__file__, encoding="utf-8") as _f:
        text = _f.read()
    assert "session.on_ended" in text
    assert "_session_alive" in text
