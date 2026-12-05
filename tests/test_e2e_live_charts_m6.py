"""More Plotly charts update in place instead of being rebuilt (UI analysis M6, second batch).

Each chart's DOM plot is tagged, then the theme is switched: the figure's template changes, so
the chart must restyle while keeping the same element. A rebuilt widget would lose the tag.
Empty states are enough: the template reaches the chart whether or not a run is loaded.

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_live_charts_m6.py -m e2e -o addopts=""
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")
_T = 30_000

_PAPER = "id => document.querySelector('#' + id + ' .js-plotly-plot')?._fullLayout?.paper_bgcolor"
# Exact paper_bgcolor of the "osmose" (dark) and "osmose-light" templates (osmose/plotly_theme.py).
_THEME = "() => document.documentElement.getAttribute('data-theme')"
_MATCHES = (
    "id => { const p = ((" + _PAPER + ")(id) || '').replace(/\\s/g, '');"
    " return p === ((" + _THEME + ")() === 'dark' ? 'rgba(15,25,35,0)' : 'rgba(255,255,255,0)'); }"
)


def _wait(page: Page, expr: str, output_id: str, step: str) -> None:
    """``wait_for_function`` whose timeout says what the chart, page and session showed.

    It re-raises Playwright's ``TimeoutError`` (not an AssertionError): CI retries a browser test
    once with ``--only-rerun TimeoutError``, and that must keep matching.
    """
    try:
        page.wait_for_function(expr, timeout=_T)
    except PlaywrightTimeoutError as exc:
        seen = page.evaluate(
            "id => ({paper: (" + _PAPER + ")(id), theme: (" + _THEME + ")(),"
            " plots: document.querySelectorAll('#' + id + ' .js-plotly-plot').length,"
            " connected: !!(window.Shiny && Shiny.shinyapp && Shiny.shinyapp.isConnected()),"
            " input_theme: window.Shiny && Shiny.shinyapp"
            " ? Shiny.shinyapp.$inputValues.theme_mode : null})",
            output_id,
        )
        raise PlaywrightTimeoutError(f"{output_id}: {step} timed out; saw {seen}") from exc


def _check_in_place(page: Page, output_id: str) -> None:
    plot = f"#{output_id} .js-plotly-plot"
    page.wait_for_selector(plot, timeout=_T)
    # The page reports its saved theme only after it connects, so a chart can first show the
    # default template. Take the baseline only once the chart matches the page's theme.
    _wait(page, f"({_MATCHES})('{output_id}')", output_id, "baseline")
    theme = page.evaluate(_THEME)
    page.locator(plot).evaluate("el => { el.dataset.osmTag = 'first'; }")
    page.click("#themeToggle")
    # Wait for the page to flip AND the chart to follow it: comparing against the baseline colour
    # alone could also be satisfied (or never satisfied) by a late saved-theme report.
    flipped = f"({_THEME})() !== {theme!r} && ({_MATCHES})('{output_id}')"
    _wait(page, flipped, output_id, "theme change")
    assert page.locator(plot).get_attribute("data-osm-tag") == "first", (
        f"{output_id} was rebuilt instead of updated in place"
    )
    page.click("#themeToggle")  # back, so the next chart starts from the same theme
    # The click only starts the server update: wait until it lands, or the next chart's
    # baseline could be read in the wrong theme.
    back = f"({_THEME})() === {theme!r} && ({_MATCHES})('{output_id}')"
    _wait(page, back, output_id, "restore")


def test_results_analysis_charts_update_in_place(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='results']").click()

    page.locator(".nav-link[data-value='Food-Web Network']").click()
    _check_in_place(page, "network_chart")

    page.locator(".nav-link[data-value='Compare Runs']").click()
    _check_in_place(page, "comparison_chart")
    _check_in_place(page, "run_delta_chart")

    page.locator(".nav-link[data-value='Scenario Diff']").click()
    _check_in_place(page, "diff_biomass_chart")


def test_calibration_and_sensitivity_charts_update_in_place(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)

    page.locator(".nav-pills .nav-link[data-value='calibration']").click()
    page.locator(".nav-link[data-value='Run']").last.click()
    _check_in_place(page, "convergence_chart")
    page.locator(".nav-link[data-value='Results']").last.click()
    page.locator(".nav-link[data-value='Pareto Front']").click()
    _check_in_place(page, "pareto_chart")
    page.locator(".nav-link[data-value='Correlations']").click()
    _check_in_place(page, "correlation_chart")
    page.locator(".nav-link[data-value='Sensitivity']").click()
    _check_in_place(page, "sensitivity_chart")

    page.locator(".nav-pills .nav-link[data-value='sensitivity']").click()
    _check_in_place(page, "sens_tornado")


def test_kobe_panel_shows_its_prompt_until_reference_points_exist(page: Page, app: ShinyAppProc):
    # The Kobe charts now stay in the page and are toggled, not re-rendered: with no run loaded
    # the prompt shows and the charts are hidden.
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='results']").click()
    page.locator(".nav-link[data-value='fisheries']").click()
    page.wait_for_selector("#fisheries_kobe_cta p", timeout=_T)
    assert not page.locator("#fisheries_kobe").is_visible()
