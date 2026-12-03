"""Navigation column: tablet width, keyboard behaviour when collapsed, reconnect (UI analysis L2/L3/L6).

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_nav_sidebar.py -m e2e -o addopts=""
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
_NAV_COL = "body > .row > .col-sm-2"


def _open(page: Page, app: ShinyAppProc, width: int) -> None:
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)


def test_nav_column_keeps_a_readable_width_on_tablets(page: Page, app: ShinyAppProc):
    _open(page, app, 900)
    width = page.locator(_NAV_COL).evaluate("el => el.getBoundingClientRect().width")
    assert width >= 175, f"nav column squeezed to {width:.0f} px at 900 px viewport"


def test_collapsed_nav_leaves_the_tab_order(page: Page, app: ShinyAppProc):
    _open(page, app, 1400)
    page.evaluate("localStorage.removeItem('osmose-nav-collapsed')")
    page.locator(".osm-nav-collapse-btn").click()
    tab = page.locator("#nav-expand-tab")
    expect(tab).to_be_focused(timeout=_T)
    assert page.locator(_NAV_COL).evaluate("el => el.inert") is True
    tab.click()
    assert page.locator(_NAV_COL).evaluate("el => el.inert") is False
    expect(page.locator(".nav-pills .nav-link.active").first).to_be_focused(timeout=_T)


def test_phone_width_starts_collapsed_without_a_saved_choice(page: Page, app: ShinyAppProc):
    _open(page, app, 1400)
    page.evaluate("localStorage.removeItem('osmose-nav-collapsed')")
    page.set_viewport_size({"width": 600, "height": 900})
    page.reload()
    page.wait_for_selector(".nav-pills", timeout=_T)
    expect(page.locator(_NAV_COL)).to_have_class(re.compile("nav-col-collapsed"))


def test_session_allows_reconnect(page: Page, app: ShinyAppProc):
    _open(page, app, 1400)
    page.wait_for_function(
        "() => window.Shiny && Shiny.shinyapp && Shiny.shinyapp.$allowReconnect", timeout=_T
    )
