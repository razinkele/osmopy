"""End-to-end tests for the Spatial Results page.

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_spatial_results.py -v -m e2e

The Spatial Results pill is disabled until a simulation run completes.
These tests verify the disabled state and basic page functionality.
"""

import re

import pytest
from playwright.sync_api import Page, expect
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")

_LOAD_TIMEOUT = 15_000
_NAV_TIMEOUT = 10_000


_SPATIAL_TAB = "#results_nav .nav-link[data-value='spatial_results']"


def _open_results(page: Page) -> None:
    """Spatial is a sub-tab of the Results entry (UI analysis H5)."""
    page.locator(".nav-pills .nav-link[data-value='results']").click()


def test_spatial_results_pill_disabled_initially(page: Page, app: ShinyAppProc):
    """The Spatial sub-tab should be disabled before any run."""
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_LOAD_TIMEOUT)
    _open_results(page)

    pill = page.locator(_SPATIAL_TAB)
    expect(pill).to_be_visible(timeout=_NAV_TIMEOUT)

    # Should have osm-disabled class (use Playwright retry, not sleep)
    expect(pill).to_have_class(re.compile(r"osm-disabled"), timeout=_NAV_TIMEOUT)


def test_results_entry_holds_overview_fisheries_and_spatial(page: Page, app: ShinyAppProc):
    """H5: one Results entry in the sidebar, with Overview, Fisheries and Spatial sub-tabs; the
    old top-level Fisheries and Spatial Results pills are gone."""
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_LOAD_TIMEOUT)
    dismiss_changelog_modal(page)  # the What's-new modal's backdrop would swallow the click
    for gone in ("fisheries", "spatial_results"):
        assert page.locator(f".nav-pills .nav-link[data-value='{gone}']").count() == 0
    _open_results(page)
    pill = page.locator(_SPATIAL_TAB)
    expect(pill).to_be_visible(timeout=_NAV_TIMEOUT)
    labels = [t.strip() for t in page.locator("#results_nav .nav-link").all_text_contents()]
    assert labels == ["Overview", "Fisheries", "Spatial"]


def test_grid_tab_renamed_to_grid(page: Page, app: ShinyAppProc):
    """Grid tab should be labeled 'Domain' (data-value='grid') — renamed from
    the earlier 'Grid' / 'Grid & Maps' labels while keeping the stable
    data-value anchor."""
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_LOAD_TIMEOUT)

    grid_pill = page.locator(".nav-pills .nav-link[data-value='grid']")
    expect(grid_pill).to_be_visible(timeout=_NAV_TIMEOUT)
    assert grid_pill.text_content().strip() == "Domain"

    # Prior labels should not exist
    old_pills = page.locator(".nav-pills .nav-link:has-text('Grid & Maps')")
    assert old_pills.count() == 0, "Old 'Grid & Maps' pill should not exist"
