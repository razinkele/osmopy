"""Completion toasts: success links to a tab, failure is a longer-lived danger toast."""

import numpy as np

from ui.components.toasts import completion_toast


def _html(t) -> str:
    return str(t.tagify())


def test_success_toast_links_to_tab():
    t = completion_toast("Simulation complete", "Output: /x", tab="results", action="Open Results")
    html = _html(t)
    assert "Simulation complete" in html and "Output: /x" in html
    assert "nav-link[data-value=&apos;results&apos;]" in html and "Open Results" in html
    assert "text-bg-success" in html or "success" in html


def test_failure_toast_has_no_link_and_danger_type():
    html = _html(completion_toast("Simulation failed", "boom", ok=False))
    assert "boom" in html
    assert "osm-toast-action" not in html
    assert "danger" in html


def test_pareto_front_size_counts_non_dominated_rows():
    from ui.components.toasts import pareto_front_size

    assert pareto_front_size(np.arange(1.0, 51.0).reshape(-1, 1)) == 1  # 1-objective: one best
    front = np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0], [3.0, 3.0], [5.0, 5.0]])
    assert pareto_front_size(front) == 3
    assert pareto_front_size(np.empty((0, 2))) == 0


def test_toast_link_can_open_nested_tabs():
    html = _html(
        completion_toast(
            "Calibration finished",
            "ok",
            tab="calibration",
            subtabs=(("cal_groups", "Results"),),
        )
    )
    assert "#cal_groups .nav-link[data-value=&apos;Results&apos;]" in html


def test_calibration_failures_are_danger_toasts_named_after_the_worker():
    from ui.components.toasts import calibration_outcome_toast

    for payload, title in (
        ("pymoo exploded", "Calibration failed"),
        ("Validation: no runs", "Validation failed"),
        ("Sensitivity: boom", "Sensitivity analysis failed"),
        ("Pre-flight screening failed: no config", "Pre-flight check failed"),
        ("Surrogate calibration failed: GP", "Calibration failed"),
        (
            "Sensitivity aborted: 9/20 samples failed (>10% threshold)",
            "Sensitivity analysis failed",
        ),
    ):
        html = _html(calibration_outcome_toast("error", payload))
        assert title in html and "danger" in html
        assert "osm-toast-action" not in html


def test_validation_and_sensitivity_toasts_open_their_results():
    from ui.components.toasts import calibration_outcome_toast

    html = _html(calibration_outcome_toast("validation", {"rankings": [2, 0, 1], "scores": []}))
    assert "Validation finished" in html and "3 candidate(s)" in html
    assert "#cal_results_tabs .nav-link[data-value=&apos;Best Parameters&apos;]" in html
    html = _html(calibration_outcome_toast("sensitivity", {"S1": []}))
    assert "Sensitivity analysis finished" in html
    assert "#cal_results_tabs .nav-link[data-value=&apos;Sensitivity&apos;]" in html
    assert calibration_outcome_toast("status", "x") is None


def test_the_calibration_poll_toasts_each_outcome():
    """In the message poll, the error, sensitivity and validation branches each show the
    outcome toast, and nothing there uses a notification any more."""
    import ast
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parent.parent / "ui/pages/calibration_handlers.py"
    ).read_text()
    poll = next(
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "_poll_cal_messages"
    )
    toasted = set()
    for branch in ast.walk(poll):
        if not (isinstance(branch, ast.If) and isinstance(branch.test, ast.Compare)):
            continue
        kind = branch.test.comparators[0]
        if not isinstance(kind, ast.Constant):
            continue
        calls = [n for stmt in branch.body for n in ast.walk(stmt) if isinstance(n, ast.Call)]
        if any(ast.unparse(c.func) == "show_calibration_outcome" for c in calls):
            toasted.add(kind.value)
    assert toasted == {"error", "sensitivity", "validation"}
    calls = [ast.unparse(n.func) for n in ast.walk(poll) if isinstance(n, ast.Call)]
    assert "ui.notification_show" not in calls
