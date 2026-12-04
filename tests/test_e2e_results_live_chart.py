"""The Results time-series chart updates in place and its card goes full screen (UI analysis M6).

A filter change used to tear the Plotly widget down and build a new one. Now the same DOM plot
must survive the change and show the new figure. Checked by tagging the plot element before the
change and finding the tag afterwards.

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_results_live_chart.py -m e2e -o addopts=""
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
_PLOT = "#results_chart .js-plotly-plot"


def test_results_chart_updates_in_place(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='start']").click()
    page.select_option("#load_example", "baltic")  # the run fixture the other run tests use
    page.click("#btn_load_example")
    page.wait_for_selector(".shiny-notification", timeout=_T)

    page.locator(".nav-pills .nav-link[data-value='run']").click()
    page.locator("#engineBtnPython").click()
    overrides = page.locator("#py_param_overrides")
    expect(overrides).to_be_visible(timeout=_T)
    overrides.fill("simulation.time.nyear=1")
    page.locator("#btn_run").click()
    expect(page.locator("#run_status")).to_contain_text("Complete", timeout=_RUN)

    page.locator(".nav-pills .nav-link[data-value='results']").click()
    title = page.locator(f"{_PLOT} .gtitle")
    # The run's data reaches the already-rendered widget through the in-place update too.
    expect(page.locator(f"{_PLOT} .trace").first).to_be_attached(timeout=_RUN)
    expect(title).to_contain_text("Biomass", timeout=_T)
    page.locator(_PLOT).evaluate("el => { el.dataset.osmTag = 'first'; }")

    expect(page.locator(".osm-results-empty")).to_have_count(0)  # results loaded: no overlay
    page.select_option("#result_type", "abundance")
    expect(title).to_contain_text("Abundance", timeout=_T)
    assert page.locator(_PLOT).get_attribute("data-osm-tag") == "first", (
        "the chart widget was rebuilt instead of updated in place"
    )
    expect(page.locator(f"{_PLOT} .trace").first).to_be_attached(timeout=_T)

    # The card has bslib's full-screen toggle.
    card = page.locator(".card:has(#results_chart)")
    expect(card.locator(".bslib-full-screen-enter")).to_have_count(1)


def test_results_empty_state_sends_to_run(page: Page, app: ShinyAppProc):
    """L1: with nothing loaded, the Time Series card says so and offers a way to the Run page."""
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='results']").click()
    empty = page.locator(".osm-results-chart-card .osm-results-empty")
    expect(empty).to_be_visible(timeout=_T)
    expect(empty).to_contain_text("No results loaded")
    empty.get_by_role("button", name="Go to Run").click()
    expect(page.locator(".nav-pills .nav-link[data-value='run']")).to_have_class(
        re.compile(r"\bactive\b"), timeout=_T
    )
