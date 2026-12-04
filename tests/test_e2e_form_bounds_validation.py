"""Schema bounds show inline as the user types (UI analysis M5).

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_form_bounds_validation.py -m e2e -o addopts=""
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
_INPUT = "#setup-simulation_time_ndtperyear"


def test_out_of_range_value_is_flagged_inline(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='setup']").click()
    box = page.locator(_INPUT)
    expect(box).to_be_visible(timeout=_T)
    group = page.locator(f".form-group:has({_INPUT}), .shiny-input-container:has({_INPUT})").first

    # A value inside the range: no message, and no spurious error from an unready input anywhere.
    expect(box).not_to_have_class(re.compile(r"\bis-invalid\b"), timeout=_T)
    expect(page.get_by_text("unexpected error occurred")).to_have_count(0)

    box.fill("500")  # range 1-365
    box.press("Tab")
    expect(box).to_have_class(re.compile(r"\bis-invalid\b"), timeout=_T)
    expect(group).to_contain_text("Must be between 1 and 365.")

    box.fill("48")
    box.press("Tab")
    expect(group).not_to_contain_text("Must be between", timeout=_T)
    expect(box).not_to_have_class(re.compile(r"\bis-invalid\b"))
