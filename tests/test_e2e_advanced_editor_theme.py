"""The Advanced page's array editor follows the app theme (it is a Shiny module since H4).

``theme_mode`` is an app-level input; read through the module's namespaced ``input`` it fails
silently and the editor stays light in the dark theme. Checked on the rendered editor's
``theme-light`` attribute, which ``_editor_theme`` re-points when the theme changes.

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_advanced_editor_theme.py -m e2e -o addopts=""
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
_EDITOR = "#advanced-adv_mv_value"


def _set_theme(page: Page, mode: str) -> None:
    page.evaluate(
        "m => { document.documentElement.setAttribute('data-theme', m);"
        " Shiny.setInputValue('theme_mode', m); }",
        mode,
    )


def test_array_editor_follows_the_app_theme(page: Page, app: ShinyAppProc):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_T)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='start']").click()
    page.select_option("#load_example", "eec_full")  # 56 multi-value keys: the editor renders
    page.click("#btn_load_example")
    page.wait_for_selector(".shiny-notification", timeout=_T)
    page.locator(".nav-pills .nav-link[data-value='advanced']").click()
    editor = page.locator(_EDITOR)
    editor.wait_for(timeout=_T)

    _set_theme(page, "dark")
    expect(editor).to_have_attribute("theme-light", "github-dark", timeout=_T)
    _set_theme(page, "light")
    expect(editor).to_have_attribute("theme-light", "github-light", timeout=_T)
