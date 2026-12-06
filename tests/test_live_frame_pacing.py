"""Frame backpressure for the live movement map (ui/pages/live_frame_pacing.py)."""

from __future__ import annotations

import ast
import pathlib

from ui.pages.live_frame_pacing import ACK_INPUT, LIVE_FRAME_ACK_JS, LIVE_MAP_ID, FramePacer

_RUN = pathlib.Path(__file__).resolve().parent.parent / "ui/pages/run.py"


def test_first_frame_goes_out():
    assert FramePacer().due(acked=0, now=0.0)


def test_a_frame_waits_for_the_previous_one_to_be_painted():
    pacer = FramePacer()
    pacer.mark_sent(now=10.0)
    assert not pacer.due(acked=0, now=10.5)  # still unpainted: hold the next frame
    assert pacer.due(acked=1, now=10.5)  # painted: send the latest snapshot


def test_an_unacknowledged_frame_holds_the_map_for_the_timeout_only():
    pacer = FramePacer(timeout_s=5.0)
    pacer.mark_sent(now=10.0)
    assert not pacer.due(acked=0, now=14.9)
    assert pacer.due(acked=0, now=15.0)  # a lost acknowledgement cannot stop the map for good


def test_counts_carry_across_runs():
    pacer = FramePacer()
    for t in range(3):
        pacer.mark_sent(now=float(t))
    assert pacer.sent == 3
    assert not pacer.due(acked=2, now=3.0)
    assert pacer.due(acked=3, now=3.0)


def test_the_browser_counts_the_messages_the_server_counts():
    # The server marks a frame after MapWidget.update / partial_update, which send these two
    # message types; the script must count exactly those, for the live map only.
    assert "deck_update: 1, deck_partial_update: 1" in LIVE_FRAME_ACK_JS
    assert f"payload.id !== '{LIVE_MAP_ID}'" in LIVE_FRAME_ACK_JS
    assert f"Shiny.setInputValue('{ACK_INPUT}'" in LIVE_FRAME_ACK_JS
    assert "priority: 'event'" in LIVE_FRAME_ACK_JS


def _render_live_map() -> ast.AsyncFunctionDef:
    for node in ast.walk(ast.parse(_RUN.read_text())):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_render_live_map":
            return node
    raise AssertionError("_render_live_map not found")


def test_every_live_map_frame_is_paced_and_counted():
    """Each update/partial_update on the live map is followed by mark_sent, and the effect
    checks due() (reading the acknowledgement input) before any of them."""
    fn = _render_live_map()
    src = ast.unparse(fn)
    sends = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) in ("_live_map.update", "_live_map.partial_update")
    ]
    assert len(sends) == 3
    assert src.count("_live_pacer.mark_sent(") == len(sends)
    due_at = src.index("_live_pacer.due(")
    assert all(src.index(ast.unparse(s)) > due_at for s in sends)
    assert "input[ACK_INPUT]()" in src and "ACK_INPUT in input" in src


def test_the_run_page_loads_the_acknowledgement_script():
    assert "ui.tags.script(LIVE_FRAME_ACK_JS)" in _RUN.read_text()
    assert f'MapWidget("{LIVE_MAP_ID}"' in _RUN.read_text()
