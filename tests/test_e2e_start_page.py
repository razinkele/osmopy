"""The Start page is the landing tab: a model loads from it, and its steps switch tabs.

The model picker moved here from the Domain page (docs/ui_improvement_analysis_2026-12-01.md,
H5). Its handlers stayed in the grid server, so this checks the move end to end.

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_start_page.py -v -m e2e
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


def test_start_is_the_landing_tab_and_loads_a_model(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    start = page.locator('.nav-pills .nav-link[data-value="start"]')
    expect(start).to_have_class(re.compile(r"\bactive\b"), timeout=_T)
    expect(page.locator("#load_example")).to_be_visible()

    page.select_option("#load_example", "eec_full")
    page.click("#btn_load_example")
    expect(page.locator(".osm-config-stats")).to_contain_text("params", timeout=_T)


def test_a_next_step_switches_to_its_tab(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.get_by_role("button", name="Review the species").click()
    expect(page.locator('.nav-pills .nav-link[data-value="setup"]')).to_have_class(
        re.compile(r"\bactive\b"), timeout=_T
    )
