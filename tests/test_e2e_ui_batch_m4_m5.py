"""Busy-pill Cancel (UI analysis M4) and the multi-value "Edit in Advanced" route (M5).

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_ui_batch_m4_m5.py -m e2e -o addopts=""
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Page, expect
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")
_T = 30_000
_RUN = 180_000


def _load(page: Page, app: ShinyAppProc, example: str) -> None:
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='start']").click()
    page.select_option("#load_example", example)
    page.click("#btn_load_example")
    page.wait_for_selector(".shiny-notification", timeout=_T)


def test_busy_pill_cancels_a_run(page: Page, app: ShinyAppProc):
    _load(page, app, "baltic")
    page.locator(".nav-pills .nav-link[data-value='run']").click()
    page.locator("#engineBtnPython").click()
    overrides = page.locator("#py_param_overrides")
    expect(overrides).to_be_visible(timeout=_T)
    overrides.fill("simulation.time.nyear=200")  # long enough to still be running
    page.locator("#btn_run").click()
    cancel = page.locator(".osm-busy-pill #busy_cancel")
    expect(cancel).to_be_visible(timeout=_RUN)
    page.locator(".nav-pills .nav-link[data-value='results']").click()  # works from any page
    cancel.click()
    expect(page.locator(".osm-busy-pill")).to_have_count(0, timeout=_RUN)  # the run stopped
    # Back on Run: hidden outputs are not refreshed, so the status is read where it is shown.
    page.locator(".nav-pills .nav-link[data-value='run']").click()
    expect(page.locator("#run_status")).to_contain_text("Cancelled", timeout=_T)


def test_edit_in_advanced_opens_the_key(page: Page, app: ShinyAppProc):
    _load(page, app, "eec_full")
    key = "predation.predprey.sizeratio.max.sp5"  # a per-stage array in eec_full
    page.wait_for_timeout(2_000)
    # The button's own onclick, sent from a page other than Advanced.
    page.locator(".nav-pills .nav-link[data-value='grid']").click()
    page.evaluate("k => Shiny.setInputValue('osm_edit_multivalue', k, {priority: 'event'})", key)
    expect(page.locator(".nav-pills .nav-link[data-value='advanced']")).to_have_class(
        re.compile(r"\bactive\b"), timeout=_T
    )
    expect(page.locator("#advanced-adv_mv_key")).to_have_value(key, timeout=_T)
