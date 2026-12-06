"""On the light theme, plain headings and .text-muted hints are readable (WCAG AA, 4.5:1).

Both used to inherit superhero's dark-theme colours (#ebebeb headings, rgba(235,235,235,.75)
muted text): about 1.2:1 on white. The FishBase panel's heading is a plain h6 and its source
note is .text-muted, so it checks both.

Run explicitly:
    .venv/bin/python -m pytest tests/test_e2e_light_theme_contrast.py -m e2e -p no:cacheprovider
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Page
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")

_COLOURS = """(sel) => {
  const el = [...document.querySelectorAll(sel.css)].find(e => e.textContent.includes(sel.text));
  if (!el) return null;
  let p = el, bg = 'rgba(0, 0, 0, 0)';
  while (p && (bg === 'rgba(0, 0, 0, 0)' || bg === 'transparent')) {
    bg = getComputedStyle(p).backgroundColor; p = p.parentElement;
  }
  return [getComputedStyle(el).color, bg];
}"""


def _luminance(colour: str) -> float:
    channels = [float(x) / 255 for x in re.findall(r"[\d.]+", colour)[:3]]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _ratio(fg: str, bg: str) -> float:
    a, b = _luminance(fg), _luminance(bg)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


@pytest.mark.parametrize(
    ("css", "text"),
    [("h6", "Bootstrap from FishBase"), (".text-muted", "FishBase")],
)
def test_light_theme_text_is_readable(page: Page, app: ShinyAppProc, css: str, text: str):
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=30_000)
    dismiss_changelog_modal(page)
    page.evaluate("document.documentElement.setAttribute('data-theme', 'light')")
    page.locator(".nav-pills .nav-link[data-value='setup']").click()
    page.wait_for_selector(f"text={text}", timeout=30_000)

    colours = page.evaluate(_COLOURS, {"css": css, "text": text})
    assert colours is not None, f"no {css} containing {text!r} on the Species page"
    fg, bg = colours
    assert _ratio(fg, bg) >= 4.5, f"{css} {text!r}: {fg} on {bg} is {_ratio(fg, bg):.2f}:1"


@pytest.mark.parametrize(
    ("css", "text"),
    [("tr[data-spt-cat] td", "Identity"), ("tr[data-spt-cat] td span span", "params)")],
)
def test_light_theme_species_band_is_readable(page: Page, app: ShinyAppProc, css: str, text: str):
    """The species table's category band stays dark in light mode; its two texts must read on it.

    Its background token was never defined until 2026-12-06 (the fallback hex painted it), and
    the count used a raw hex; both are band tokens now (UI analysis M1).
    """
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=30_000)
    dismiss_changelog_modal(page)
    page.evaluate("document.documentElement.setAttribute('data-theme', 'light')")
    page.locator(".nav-pills .nav-link[data-value='start']").click()
    page.wait_for_selector("#load_example", timeout=30_000)
    page.select_option("#load_example", "minimal")
    page.click("#btn_load_example")
    page.locator(".nav-pills .nav-link[data-value='setup']").click()
    page.wait_for_selector("tr[data-spt-cat]", timeout=60_000)

    colours = page.evaluate(_COLOURS, {"css": css, "text": text})
    assert colours is not None, f"no {css} containing {text!r} on the Species page"
    fg, bg = colours
    assert bg != "rgba(0, 0, 0, 0)", f"{css}: no painted background found"
    assert _ratio(fg, bg) >= 4.5, f"{css} {text!r}: {fg} on {bg} is {_ratio(fg, bg):.2f}:1"
