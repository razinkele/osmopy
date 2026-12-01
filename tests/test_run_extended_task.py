"""Runs go through an ExtendedTask bound to both Run task buttons (docs/ui_improvement_analysis_2026-12-01.md, H2)."""

from __future__ import annotations

import asyncio
import pathlib
import threading

import ui.pages.run as run_mod


def test_helper_returns_the_posted_outcome_from_a_daemon_thread():
    seen: dict = {}

    def target(done_q):
        seen["daemon"] = threading.current_thread().daemon
        seen["main"] = threading.current_thread() is threading.main_thread()
        done_q.put(("done", "RESULT", ""))

    assert asyncio.run(run_mod._await_in_daemon_thread(target)) == ("done", "RESULT", "")
    assert seen == {"daemon": True, "main": False}


def test_helper_turns_an_escaped_exception_into_a_failed_outcome():
    def target(done_q):
        raise RuntimeError("boom")

    kind, result, msg = asyncio.run(run_mod._await_in_daemon_thread(target))
    assert (kind, result) == ("failed", None)
    assert "RuntimeError: boom" in msg


def test_helper_reports_a_target_that_posts_nothing():
    kind, result, msg = asyncio.run(run_mod._await_in_daemon_thread(lambda done_q: None))
    assert (kind, result) == ("failed", None)
    assert "Empty" in msg


def test_both_run_buttons_are_task_buttons_bound_to_the_run_task():
    html = str(run_mod.run_ui())
    for button_id in ("btn_run", "btn_run_live"):
        assert f'id="{button_id}"' in html
    assert html.count("bslib-task-button") >= 2

    src = pathlib.Path(run_mod.__file__).read_text()
    assert '@ui.bind_task_button(button_id="btn_run")' in src
    assert '@ui.bind_task_button(button_id="btn_run_live")' in src
    assert "threading.Thread(\n                target=_python_engine_thread" not in src
