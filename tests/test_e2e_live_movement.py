"""End-to-end test for the live movement view on the Run page.

Run explicitly: .venv/bin/python -m pytest tests/test_e2e_live_movement.py -v -m e2e
"""

from __future__ import annotations

import itertools
import pathlib
import re

import pytest
from playwright.sync_api import Page, expect
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")

_REPO = pathlib.Path(__file__).resolve().parent.parent
_LOAD_TIMEOUT = 20_000
_RUN_TIMEOUT = 60_000


def test_live_movement_renders_during_python_run(page: Page, app: ShinyAppProc):
    # Capture deck.gl draw errors: swapping the layer CLASS (HeatmapLayer <-> ScatterplotLayer)
    # under one layer id crashes deck.gl ("shaderInputs" undefined) -> blank map. The dots and
    # heatmap layers must use distinct ids; deck_errors guards against a regression.
    deck_errors: list[str] = []
    page.on(
        "console",
        lambda m: (
            deck_errors.append(m.text)
            if (m.type == "error" and ("shaderInputs" in m.text or "deck: drawing" in m.text))
            else None
        ),
    )
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_LOAD_TIMEOUT)
    dismiss_changelog_modal(page)

    # Load the Baltic example config via the Grid/Domain page loader (where #load_example
    # lives — grid.py:105; e2e precedent test_e2e_grid_maps.py:39-41).
    page.locator(".nav-pills .nav-link[data-value='start']").click()
    page.select_option("#load_example", "baltic")  # "baltic" is a valid value (osmose/demo.py:71)
    page.click("#btn_load_example")
    page.locator(".nav-pills .nav-link[data-value='grid']").click()  # back to Domain
    # Wait for the load to settle before navigating (mirrors test_e2e_grid_maps.py:41) —
    # otherwise the run can start before state.config holds the Baltic config + movement maps.
    page.wait_for_selector(".shiny-notification", timeout=_LOAD_TIMEOUT)

    # Navigate to the Run page.
    page.locator(".nav-pills .nav-link[data-value='run']").click()

    # The engine now defaults to Python (ui/state.py), so clicking #engineBtnPython is
    # harmless/defensive — it just keeps the engine on "python" (engine toggle buttons
    # #engineBtnJava — app.py:279, #engineBtnPython — app.py:285). It also keeps the Python
    # panel_conditional in run.py visible so #py_param_overrides is shown — that field lives
    # inside that panel, so the fill MUST come after the engine switch or Playwright sees a
    # hidden element.
    page.locator("#engineBtnPython").click()

    # Shorten the run: 1 year. (#py_param_overrides on the Run page — run.py:217.)
    py_overrides = page.locator("#py_param_overrides")
    expect(py_overrides).to_be_visible(timeout=_LOAD_TIMEOUT)
    py_overrides.fill("simulation.time.nyear=1")

    # Expand the Live Movement card (collapsed by default) to enable streaming.
    card = page.locator('.card:has(button[data-osm-card-toggle="run_live_movement"])')
    btn = page.locator('button[data-osm-card-toggle="run_live_movement"]')
    if "osm-body-collapsed" in (card.get_attribute("class") or ""):
        btn.click()
    expect(card).not_to_have_class("osm-body-collapsed")  # expanded
    page.wait_for_timeout(250)  # let Shiny.setInputValue('live_view_expanded', true) round-trip
    page.locator("#btn_run_live").click()

    # The live map container renders (note: #live_map is a static basemap, present as soon
    # as the Run page is active — it does NOT prove the run started).
    expect(page.locator("#live_map")).to_be_visible(timeout=_LOAD_TIMEOUT)
    # Guard against a validation-blocked run with a clear diagnostic. "Validation failed"
    # is set on #run_status (run.py:486), NOT #live_movement_status — assert the right one.
    expect(page.locator("#run_status")).not_to_contain_text(
        "Validation failed", timeout=_LOAD_TIMEOUT
    )
    # The status reads "running" as soon as the run starts (_live_status_val is set in
    # handle_run before the executor dispatch), then "done" on completion.
    expect(page.locator("#live_movement_status")).to_contain_text("running", timeout=_RUN_TIMEOUT)
    expect(page.locator("#live_movement_status")).to_contain_text("done", timeout=_RUN_TIMEOUT)

    # Toggle to dots mode (re-renders the retained final frame).
    page.locator("#live_movement_mode").get_by_text("Dots").click()
    page.screenshot(path=str(_REPO / "screenshots" / "live_movement_e2e.png"))

    # Regression: filtering to one species in dots mode drops the count below the dots cap,
    # so the ScatterplotLayer actually renders (all-species stays in the heatmap fallback).
    # Selecting a species must NOT crash deck.gl on the heatmap->dots layer-class swap.
    page.select_option("#live_movement_species", "cod_west")  # Baltic cod was split E/W
    page.wait_for_timeout(800)
    assert not deck_errors, f"deck.gl draw error on heatmap->dots swap: {deck_errors[:2]}"

    # Same-id refresh path: a stage filter on cod stays in dots (so the layer id does NOT flip),
    # exercising the standalone set_widgets legend refresh. Must not crash deck.gl either.
    page.select_option("#live_movement_stage", "2")  # Adult
    page.wait_for_timeout(800)
    assert not deck_errors, f"deck.gl draw error on same-id legend refresh: {deck_errors[:2]}"


def test_live_movement_cancel_path(page: Page, app: ShinyAppProc):
    """Cancelling mid-run leaves the retained frame and shows a 'cancelled' status
    (covers the terminal-snapshot-direct-set cancel branch, which has no unit test)."""
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_LOAD_TIMEOUT)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='start']").click()
    page.select_option("#load_example", "baltic")
    page.click("#btn_load_example")
    page.locator(".nav-pills .nav-link[data-value='grid']").click()  # back to Domain
    page.wait_for_selector(".shiny-notification", timeout=_LOAD_TIMEOUT)
    page.locator(".nav-pills .nav-link[data-value='run']").click()
    # Switch to the Python engine first — this activates the Python nav_panel that holds
    # #py_param_overrides (run.py:214-218), so the field is visible before we fill it.
    page.locator("#engineBtnPython").click()
    py_overrides = page.locator("#py_param_overrides")
    expect(py_overrides).to_be_visible(timeout=_LOAD_TIMEOUT)
    py_overrides.fill("simulation.time.nyear=10")  # ~10-14s warm; long cancel window
    # Expand the Live Movement card (collapsed by default) to enable streaming.
    card = page.locator('.card:has(button[data-osm-card-toggle="run_live_movement"])')
    btn = page.locator('button[data-osm-card-toggle="run_live_movement"]')
    if "osm-body-collapsed" in (card.get_attribute("class") or ""):
        btn.click()
    expect(card).not_to_have_class("osm-body-collapsed")  # expanded
    page.wait_for_timeout(250)  # let Shiny.setInputValue('live_view_expanded', true) round-trip
    page.locator("#btn_run").click()
    # Gate the cancel on a REAL emitted frame — "running · <date> step N/M" appears only after
    # the observer has pushed a snapshot (bare "running" is set pre-dispatch and would not prove
    # the run is mid-flight; #live_map is a static basemap that resolves instantly). The date
    # label sits between the two since live_movement_status gained it; a pattern without it
    # ("running step N") never matched, so the gate waited out the whole run and the cancel
    # came after it had finished ("done · Y10 ... step 240/240").
    expect(page.locator("#live_movement_status")).to_contain_text(
        re.compile(r"running\b.*\bstep \d+/\d+"), timeout=_RUN_TIMEOUT
    )
    page.locator("#btn_cancel").click()
    expect(page.locator("#live_movement_status")).to_contain_text("cancelled", timeout=_RUN_TIMEOUT)
    expect(page.locator("#live_map")).to_be_visible()


def test_run_progress_shows_during_python_run(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_LOAD_TIMEOUT)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='start']").click()
    page.select_option("#load_example", "baltic")
    page.click("#btn_load_example")
    page.locator(".nav-pills .nav-link[data-value='grid']").click()  # back to Domain
    page.wait_for_selector(".shiny-notification", timeout=_LOAD_TIMEOUT)
    page.locator(".nav-pills .nav-link[data-value='run']").click()
    page.locator("#engineBtnPython").click()
    py_overrides = page.locator("#py_param_overrides")
    expect(py_overrides).to_be_visible(timeout=_LOAD_TIMEOUT)
    # nyear=3 (~3-5s warm), NOT 1: #run_progress and the console "step" line are TRANSIENT
    # (_drain_run_done clears _progress on completion), so a ~1s run can finish before
    # Playwright samples them. 3 years (~72 steps, pushed from step 0) keeps the mid-run
    # state on screen across many Playwright poll windows, yet completes comfortably within
    # the completion budget below (a 10-yr run would risk the 60s budget — the repo's 1-yr
    # Baltic completion budget is already 120s, test_e2e_baltic.py:25).
    py_overrides.fill("simulation.time.nyear=3")
    # Do NOT touch the live toggle — progress must appear regardless of streaming.
    page.locator("#btn_run").click()
    # Assert the TRANSIENT mid-run signals FIRST (cleared on completion), then the terminal
    # status. Order matters: do not assert "Complete" before "step". Give "Complete" a
    # generous budget (cold numba JIT + 2-core CI), matching test_e2e_baltic.py:25.
    expect(page.locator("#run_progress")).to_contain_text("step", timeout=_RUN_TIMEOUT)
    expect(page.locator("#run_console")).to_contain_text("step", timeout=_RUN_TIMEOUT)
    expect(page.locator("#run_status")).to_contain_text("Complete", timeout=120_000)


# Records the arrival time of every live-map frame message (deck_update / deck_partial_update
# for #live_map) in window.__frameTimes; with drop_acks, swallows the browser's frame
# acknowledgements, as a background tab (requestAnimationFrame paused) would never send them.
_FRAME_SPY_JS = (
    "window.__frameTimes=[];document.addEventListener('DOMContentLoaded',()=>{"
    "$(document).on('shiny:message',e=>{const c=e.message&&e.message.custom;"
    "if(c&&((c.deck_partial_update&&c.deck_partial_update.id==='live_map')||"
    "(c.deck_update&&c.deck_update.id==='live_map')))window.__frameTimes.push(Date.now());});"
    "if(window.__dropAcks){$(document).on('shiny:connected',()=>{"
    "const orig=Shiny.setInputValue.bind(Shiny);Shiny.setInputValue=(k,v,o)=>"
    "k==='live_map_frame_ack'?undefined:orig(k,v,o);});}});"
)


def _run_two_years_with_live_map(page: Page, app: ShinyAppProc, *, drop_acks: bool) -> None:
    """Load Baltic, run 2 years on the Python engine with the live map open, wait for "done"."""
    page.add_init_script(f"window.__dropAcks={str(drop_acks).lower()};" + _FRAME_SPY_JS)
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_LOAD_TIMEOUT)
    dismiss_changelog_modal(page)
    page.select_option("#load_example", "baltic")
    page.click("#btn_load_example")
    expect(page.locator(".osm-config-stats")).to_contain_text("params", timeout=60_000)
    page.locator(".nav-pills .nav-link[data-value='run']").click()
    page.locator("#engineBtnPython").click()
    py = page.locator("#py_param_overrides")
    expect(py).to_be_visible(timeout=_LOAD_TIMEOUT)
    py.fill("simulation.time.nyear=2")
    card = page.locator('.card:has(button[data-osm-card-toggle="run_live_movement"])')
    btn = page.locator('button[data-osm-card-toggle="run_live_movement"]')
    if "osm-body-collapsed" in (card.get_attribute("class") or ""):
        btn.click()
    page.wait_for_timeout(250)
    page.locator("#btn_run").click()
    expect(page.locator("#live_movement_status")).to_contain_text("done", timeout=_RUN_TIMEOUT)
    expect(page.locator("#live_movement_status")).to_contain_text("step 48/48", timeout=30_000)


def _frame_times(page: Page) -> list[float]:
    """Arrival times of the live-map frames so far, in seconds."""
    return [t / 1000 for t in page.evaluate("window.__frameTimes")]


def test_live_map_sends_no_frames_once_a_run_is_done(page: Page, app: ShinyAppProc):
    """Frame backpressure (ui/pages/live_frame_pacing.py) must not re-send the map already on
    screen: each acknowledgement re-runs the render effect, and re-sending the same frame drew
    another acknowledgement, so frames ping-ponged while the pane was open (11 in 6 s idle
    before the fix, caught in review of #491)."""
    _run_two_years_with_live_map(page, app, drop_acks=False)
    # The status comes from the snapshot, not from what reached the map: a final frame held for
    # an acknowledgement can still land up to the pacer's 5 s timeout later. So wait until the
    # count has been still for longer than that, then require silence for 6 s more.
    during, still_since = len(_frame_times(page)), 0
    for _ in range(40):
        page.wait_for_timeout(1_000)
        now = len(_frame_times(page))
        still_since = still_since + 1 if now == during else 0
        during = now
        if still_since >= 7:
            break
    assert still_since >= 7, f"live-map frames still arriving 40 s after done ({during} so far)"
    page.wait_for_timeout(6_000)
    after = len(_frame_times(page))
    assert during > 0
    assert after == during, f"{after - during} frames sent in 6 s with the map already current"


def test_live_map_keeps_moving_without_acknowledgements(page: Page, app: ShinyAppProc):
    """A frame the browser never acknowledges (a background tab pauses requestAnimationFrame;
    a message can be lost) holds the map for the pacer's 5 s timeout, no longer: the render
    effect re-checks itself, so the final frame still arrives after the run is done, and the
    map then goes quiet. Without the re-check only the first frame ever arrived."""
    _run_two_years_with_live_map(page, app, drop_acks=True)
    page.wait_for_timeout(14_000)  # > 2 timeouts: the held final frame lands, then silence
    times = _frame_times(page)
    assert len(times) >= 2, f"only {len(times)} live-map frame(s): the held frame never went out"
    # The server holds each frame 5 s, but gaps are measured where frames ARRIVE, so one late
    # delivery shortens the next gap (seen: 6.2 s then 3.9 s on two cores). Unheld frames would
    # come at the observer's 0.5 s rate; 2 s separates the two with room for that jitter.
    gaps = [b - a for a, b in itertools.pairwise(times)]
    assert all(g >= 2 for g in gaps), f"frames not held for the timeout: gaps {gaps}"
    quiet = page.evaluate("Date.now()") / 1000 - times[-1]
    assert quiet >= 6, f"live-map frames still arriving {quiet:.1f} s before the end"
