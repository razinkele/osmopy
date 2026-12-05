"""Start Calibration returns to ready after each run, including a second run in one session.

The button is a task button reset by an effect that re-arms its 1 s timer only while a run
thread is still tracked (docs/ui_improvement_analysis_2026-12-01.md, H1 on the Calibration
page). Once the first thread is gone the timer stops, so tracking the second thread must wake
the effect again; without that the button would stay busy after the second run.

Each run is stopped at once: NSGA-II finishes its first generation, sees the cancel and
returns, writing no checkpoint and no history record.

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_calibration_task_button.py -m e2e -p no:cacheprovider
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


def test_start_calibration_is_ready_again_after_each_of_two_runs(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.select_option("#load_example", "minimal")
    page.click("#btn_load_example")
    expect(page.locator(".osm-config-stats")).to_contain_text("params", timeout=_T)

    page.locator(".nav-pills .nav-link[data-value='calibration']").click()
    first_param = page.locator("#free_param_selector input[type=checkbox]").first
    expect(first_param).to_be_visible(timeout=_T)
    first_param.check()
    page.locator("#cal_banded_loss_enabled").check()
    page.locator("#cal_preflight_enabled").uncheck()
    page.locator("#cal_pop_size").fill("10")
    page.locator("#cal_generations").fill("10")
    page.locator("#cal_n_parallel").fill("1")

    start = InputTaskButton(page, "btn_start_cal")
    for _ in range(2):
        page.locator("#btn_start_cal").click()
        start.expect_state("busy", timeout=_T)
        page.locator("#btn_stop_cal").click()
        start.expect_state("ready", timeout=_RUN_T)
        expect(page.locator("#cal_status")).to_contain_text("Cancelled", timeout=_T)
        # Idle for longer than the reset effect's 1 s timer, so the second run starts with
        # the timer stopped: the case a missing wake-up would break.
        page.wait_for_timeout(2_500)
