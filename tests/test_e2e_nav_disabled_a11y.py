"""A disabled nav pill is unreachable for keyboard and assistive tech, not just faded.

Until 2026-12-01 the gated pills (Genetics/Economic/Diagnostics without the Python engine, and
Spatial Results before a run) were disabled only with `pointer-events: none`: Tab still reached
them and Enter opened them, and screen readers were not told
(docs/ui_improvement_analysis_2026-12-01.md, H3).

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_nav_disabled_a11y.py -v -m e2e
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

_T = 15_000


def _link(page: Page, label: str):
    return page.locator(".nav-pills .nav-link", has_text=label).first


def test_spatial_results_is_disabled_for_keyboard_before_a_run(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    pill = page.locator('.nav-link[data-value="spatial_results"]')
    expect(pill).to_have_attribute("aria-disabled", "true", timeout=_T)
    expect(pill).to_have_attribute("tabindex", "-1")
    expect(pill).to_have_class(re.compile(r"\bdisabled\b"))


def test_engine_gated_pills_follow_the_engine_both_ways(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    genetics = _link(page, "Genetics")

    page.evaluate("() => window.setEngineMode('java')")
    expect(genetics).to_have_attribute("aria-disabled", "true", timeout=_T)
    expect(genetics).to_have_attribute("tabindex", "-1")
    expect(genetics).to_have_attribute("title", "Requires the Python engine")

    page.evaluate("() => window.setEngineMode('python')")
    expect(genetics).not_to_have_attribute("aria-disabled", "true", timeout=_T)
    expect(genetics).not_to_have_attribute("tabindex", "-1")
