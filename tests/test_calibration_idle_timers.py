"""The Calibration page's timers stay quiet while it is idle (UI analysis H1, Calibration page).

The message poll's check returns a constant while nothing is queued, so it never invalidates;
the task-button reset effect re-arms its 1 s timer only while it still tracks a thread, and is
woken by a reactive tick when a new thread is tracked (the second-run case is in
tests/test_e2e_calibration_task_button.py).
"""

from __future__ import annotations

import ast
import pathlib

from ui.pages.calibration_runtime import CalibrationMessageQueue, message_poll_tick

_HANDLERS = pathlib.Path(__file__).resolve().parent.parent / "ui/pages/calibration_handlers.py"


def test_tick_is_constant_while_idle_and_moves_while_a_message_waits():
    q = CalibrationMessageQueue()
    assert q.pending() is False
    assert message_poll_tick(q, 100.0) == message_poll_tick(q, 200.0) == 0.0
    q.post_status("running")
    assert q.pending() is True
    assert message_poll_tick(q, 100.0) == 100.0
    assert message_poll_tick(q, 200.0) == 200.0
    q.drain()
    assert message_poll_tick(q, 300.0) == 0.0


def _function(name: str) -> ast.FunctionDef:
    tree = ast.parse(_HANDLERS.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in calibration_handlers.py")


def test_the_message_poll_uses_the_idle_gated_tick():
    poll = _function("_poll_cal_messages")
    decorators = [ast.unparse(d) for d in poll.decorator_list]
    assert any("message_poll_tick(msg_queue" in d for d in decorators), decorators
    assert not any("lambda: time.time()" in d for d in decorators), decorators


def test_the_reset_timer_is_armed_only_while_threads_remain_and_woken_by_the_tick():
    fn = _function("_reset_finished_task_buttons")
    body = fn.body
    # The tick is read first, so tracking a new thread re-runs the effect.
    assert ast.unparse(body[0]) == "_task_tick()"
    # invalidate_later appears only under `if _task_threads:`.
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("invalidate_later"):
            break
    else:
        raise AssertionError("invalidate_later missing")
    guarded = [
        n
        for n in body
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "_task_threads"
        and "invalidate_later" in ast.unparse(n)
    ]
    assert guarded, "invalidate_later must sit under `if _task_threads:`"
    unguarded = [
        n for n in body if not isinstance(n, ast.If) and "invalidate_later" in ast.unparse(n)
    ]
    assert not unguarded


def test_tracking_a_thread_sets_the_tick_without_reading_it():
    src = ast.unparse(_function("_track_task_button"))
    assert "_task_tick.set(" in src
    assert "_task_tick.get(" not in src and "_task_tick()" not in src
