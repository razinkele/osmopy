"""Both Run buttons follow the run task: busy while it runs, ready after, and Cancel with them.

Runs go through an ExtendedTask bound to both input_task_buttons
(docs/ui_improvement_analysis_2026-12-01.md, H2). This checks what that binding changed:
- the button you did NOT click goes busy too;
- a second run in the same session finishes, so the completion step fires again;
- a click the server blocks leaves the button ready, because no task started;
- Cancel puts both buttons back to ready and disables Cancel itself.

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_run_task_buttons.py -m e2e -p no:cacheprovider
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect
from shiny.playwright.controller import InputTaskButton
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")
_T = 60_000
_RUN_T = 180_000


def _load_baltic_and_open_run(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.select_option("#load_example", "baltic")
    page.click("#btn_load_example")
    expect(page.locator(".osm-config-stats")).to_contain_text("params", timeout=_T)
    page.locator(".nav-pills .nav-link[data-value='run']").click()
    page.locator("#engineBtnPython").click()
    overrides = page.locator("#py_param_overrides")
    expect(overrides).to_be_visible(timeout=_T)
    return overrides


def _expect_both(page: Page, state: str, timeout: int) -> None:
    for button_id in ("btn_run", "btn_run_live"):
        InputTaskButton(page, button_id).expect_state(state, timeout=timeout)


def test_both_buttons_track_two_runs_in_one_session(page: Page, app: ShinyAppProc):
    overrides = _load_baltic_and_open_run(page, app)
    overrides.fill("simulation.time.nyear=1")
    cancel = page.locator("#btn_cancel")
    expect(cancel).to_be_disabled()

    for n in (1, 2):
        page.locator("#btn_run").click()
        _expect_both(page, "busy", _T)
        expect(cancel).to_be_enabled()
        _expect_both(page, "ready", _RUN_T)
        expect(page.locator("#run_status")).to_contain_text("Complete", timeout=_T)
        expect(cancel).to_be_disabled()
        expect(page.locator(".toast", has_text="Simulation complete")).to_have_count(n, timeout=_T)


def test_a_blocked_click_leaves_the_button_ready(page: Page, app: ShinyAppProc):
    overrides = _load_baltic_and_open_run(page, app)
    overrides.fill("simulation.time.nyear=1\noutput.start.year=999")
    page.locator("#btn_run").click()
    expect(page.locator(".toast", has_text="Run blocked")).to_be_visible(timeout=_T)
    _expect_both(page, "ready", _T)
    expect(page.locator("#btn_cancel")).to_be_disabled()


def test_cancel_returns_both_buttons_to_ready(page: Page, app: ShinyAppProc):
    overrides = _load_baltic_and_open_run(page, app)
    overrides.fill("simulation.time.nyear=20")
    # The live button sits in the Live Movement card, collapsed by default.
    page.locator('button[data-osm-card-toggle="run_live_movement"]').click()
    page.locator("#btn_run_live").click()
    _expect_both(page, "busy", _T)
    page.locator("#btn_cancel").click()
    _expect_both(page, "ready", _RUN_T)
    expect(page.locator("#run_status")).to_contain_text("Cancel", timeout=_T)
    expect(page.locator("#btn_cancel")).to_be_disabled()
