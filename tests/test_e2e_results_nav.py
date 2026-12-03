"""Fisheries as a sub-tab of the Results entry still builds when it is shown (UI analysis H5).

Its outputs build lazily: off its tab the F/M chart is a placeholder titled "Navigate to
Fisheries tab to load". With the old gate (``main_nav == "fisheries"``) that placeholder would
stay forever once Fisheries moved under Results, so it must be gone after opening the sub-tab.

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_results_nav.py -m e2e -o addopts=""
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")
_T = 30_000
_PLACEHOLDER = "Navigate to Fisheries tab to load"


def test_fisheries_sub_tab_builds_when_shown(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='results']").click()
    page.locator("#results_nav .nav-link[data-value='fisheries']").click()
    chart = page.locator("#fisheries_fm_bars")
    chart.locator(".js-plotly-plot").wait_for(timeout=_T)
    expect(chart).not_to_contain_text(_PLACEHOLDER, timeout=_T)
