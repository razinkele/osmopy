"""End-to-end checks of the Domain map's tooltip and legend (Playwright).

Run explicitly with:
    python -m pytest tests/test_e2e_grid_tooltip_legend.py -v -m e2e

Up to v1.63.0 every cell's tooltip read "Cell (, ) — " and the legend sat below the fold with one
flat swatch for a map coloured by value. The unit tests (``test_grid_map_tooltip_legend.py``) hold
the two rules; these tests check the same things where the defects showed, in the browser.

Requires: data/eec_full/ (the EEC Full example).
"""

import pytest
from playwright.sync_api import Page
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")

_GRID_TIMEOUT = 25_000
_OVERLAY_TIMEOUT = 15_000
_LAPTOP = {"width": 1366, "height": 768}

_LAYER_DATA = """
(layerId) => {
    const inst = window.__deckgl_instances?.['grid_map'];
    const layer = inst?.lastLayers?.find(l => l.id === layerId);
    return layer ? layer.data : null;
}
"""


def _load_eec_full_and_goto_grid(page: Page, app: ShinyAppProc) -> None:
    page.set_viewport_size(_LAPTOP)
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=15_000)
    dismiss_changelog_modal(page)
    page.locator(".nav-pills .nav-link[data-value='start']").click()
    page.select_option("#load_example", "eec_full")
    page.click("#btn_load_example")
    page.locator(".nav-pills .nav-link[data-value='grid']").click()
    page.wait_for_selector(".shiny-notification", timeout=15_000)
    page.locator(".nav-pills .nav-link[data-value='grid']").click()
    page.wait_for_function(
        "(document.querySelector('#grid_overlay')?.options?.length ?? 0) >= 5",
        timeout=_GRID_TIMEOUT,
    )
    _wait_for_layer(page, "grid-ocean")


def _wait_for_layer(page: Page, layer_id: str) -> None:
    page.wait_for_function(
        "(id) => (window.__deckgl_instances?.['grid_map']?.lastLayers ?? [])"
        ".some(l => l.id === id)",
        arg=layer_id,
        timeout=_OVERLAY_TIMEOUT,
    )


def _select_fishing_overlay(page: Page) -> None:
    value = page.evaluate(
        """() => Array.from(document.querySelectorAll('#grid_overlay option'))
            .find(o => o.textContent.includes('ishing') && !o.textContent.includes('Movement'))
            ?.value ?? null"""
    )
    assert value, "no Fishing Distribution option in the overlay selector"
    page.select_option("#grid_overlay", value=value)
    _wait_for_layer(page, "grid-overlay")


def _hover_cell(page: Page, cell: dict) -> str:
    """Put the cursor on the middle of ``cell`` and return the tooltip's text."""
    page.wait_for_function(
        "() => !window.__deckgl_instances['grid_map'].map.isMoving()", timeout=_OVERLAY_TIMEOUT
    )
    page.wait_for_timeout(500)
    corners = cell["polygon"][:4]
    lon = sum(p[0] for p in corners) / 4
    lat = sum(p[1] for p in corners) / 4
    spot = page.evaluate(
        """([lon, lat]) => {
            const map = window.__deckgl_instances['grid_map'].map;
            const box = map.getContainer().getBoundingClientRect();
            const p = map.project([lon, lat]);
            return {x: box.x + p.x, y: box.y + p.y};
        }""",
        [lon, lat],
    )
    page.mouse.move(spot["x"] - 3, spot["y"] - 3)
    page.mouse.move(spot["x"], spot["y"])
    page.wait_for_function(
        "() => document.querySelector('#grid_map__tooltip')?.style.display === 'block'",
        timeout=_OVERLAY_TIMEOUT,
    )
    return page.inner_text("#grid_map__tooltip")


def test_hovering_a_grid_cell_names_it(page: Page, app: ShinyAppProc):
    _load_eec_full_and_goto_grid(page, app)
    cells = page.evaluate(_LAYER_DATA, "grid-ocean")
    cell = cells[len(cells) // 2]
    assert _hover_cell(page, cell) == f"Cell ({cell['row']}, {cell['col']}) \u2014 ocean"


def test_hovering_an_overlay_cell_gives_its_value(page: Page, app: ShinyAppProc):
    _load_eec_full_and_goto_grid(page, app)
    _select_fishing_overlay(page)
    cells = page.evaluate(_LAYER_DATA, "grid-overlay")
    cell = cells[len(cells) // 2]
    text = _hover_cell(page, cell)
    assert text == cell["tip"]
    assert text.startswith(f"Cell ({cell['row']}, {cell['col']}) \u2014 value ")


def test_hovering_a_netcdf_overlay_cell_names_the_grid_cell_under_it(page: Page, app: ShinyAppProc):
    _load_eec_full_and_goto_grid(page, app)
    value = page.evaluate(
        """() => Array.from(document.querySelectorAll('#grid_overlay option'))
            .find(o => o.value.endsWith('.nc'))?.value ?? null"""
    )
    assert value, "no NetCDF file in the overlay selector"
    page.select_option("#grid_overlay", value=value)
    _wait_for_layer(page, "grid-overlay")
    cells = page.evaluate(_LAYER_DATA, "grid-overlay")
    cell = cells[len(cells) // 2]
    under = page.evaluate(
        """(polygon) => {
            const mid = p => [(Math.min(...p.map(q => q[0])) + Math.max(...p.map(q => q[0]))) / 2,
                              (Math.min(...p.map(q => q[1])) + Math.max(...p.map(q => q[1]))) / 2];
            const [lon, lat] = mid(polygon);
            const layers = window.__deckgl_instances['grid_map'].lastLayers;
            const grid = layers.filter(l => l.id === 'grid-ocean' || l.id === 'grid-land')
                .flatMap(l => l.data);
            const hit = grid.find(c => {
                const [x, y] = mid(c.polygon);
                return Math.abs(x - lon) < 1e-4 && Math.abs(y - lat) < 1e-4;
            });
            return hit ? [hit.row, hit.col] : null;
        }""",
        cell["polygon"],
    )
    assert under is not None, "the EEC plankton file no longer lies on the EEC grid's cells"
    text = _hover_cell(page, cell)
    assert text == cell["tip"]
    assert text.startswith(f"Cell ({under[0]}, {under[1]}) \u2014 value ")


def _legend(page: Page) -> dict:
    """The legend's place in the window and its rows; ``classes`` are the overlay's colour rows."""
    page.wait_for_function(
        "() => document.querySelectorAll('.deck-layer-legend-widget .deck-legend-row').length > 4",
        timeout=_OVERLAY_TIMEOUT,
    )
    legend = page.evaluate(
        """() => {
            const el = document.querySelector('.deck-layer-legend-widget');
            const box = el.getBoundingClientRect();
            const rgb = s => (s.match(/\\d+/g) || []).slice(0, 3).map(Number).join(',');
            const shown = r => {
                const b = r.getBoundingClientRect();
                return b.top >= box.top - 1 && b.bottom <= box.bottom + 1;
            };
            return {
                top: box.top, bottom: box.bottom, left: box.left, right: box.right,
                height: window.innerHeight, width: window.innerWidth,
                hidden: Array.from(el.querySelectorAll('.deck-legend-row')).filter(r => !shown(r))
                    .map(r => r.querySelector('.deck-legend-label').textContent),
                rows: Array.from(el.querySelectorAll('.deck-legend-row')).map(r => ({
                    label: r.querySelector('.deck-legend-label').textContent,
                    switch: !!r.querySelector('input[type=checkbox]'),
                    colour: rgb(getComputedStyle(r.querySelector('.deck-legend-swatch'))
                        .backgroundColor),
                })),
            };
        }"""
    )
    # In view without scrolling, in a laptop-sized window: the legend, and each of its rows
    # (the legend scrolls inside itself past a set height, which would hide the top classes).
    assert legend["top"] >= 0 and legend["bottom"] <= legend["height"], legend
    assert legend["left"] >= 0 and legend["right"] <= legend["width"], legend
    assert not legend["hidden"], f"legend rows out of view: {legend['hidden']}"
    # Rows after the last one with a switch are the overlay's colour classes.
    rows = legend["rows"]
    last_switch = max(i for i, row in enumerate(rows) if row["switch"])
    legend["classes"] = rows[last_switch + 1 :]
    assert legend["classes"], f"the overlay has no colour classes in the legend: {rows}"
    return legend


def _drawn_colours(page: Page) -> set[str]:
    cells = page.evaluate(_LAYER_DATA, "grid-overlay")
    return {",".join(str(v) for v in cell["fill"][:3]) for cell in cells}


def test_the_legend_is_in_view_and_explains_the_overlay_colours(page: Page, app: ShinyAppProc):
    _load_eec_full_and_goto_grid(page, app)
    _select_fishing_overlay(page)
    classes = _legend(page)["classes"]
    assert _drawn_colours(page) <= {row["colour"] for row in classes}, classes


def test_a_netcdf_overlay_has_several_colours_and_one_legend_for_all_time_steps(
    page: Page, app: ShinyAppProc
):
    # The EEC plankton fields bloom in spring: classes spread evenly over the variable's whole
    # range drew every other time step in one colour.
    _load_eec_full_and_goto_grid(page, app)
    value = page.evaluate(
        """() => Array.from(document.querySelectorAll('#grid_overlay option'))
            .find(o => o.value.endsWith('.nc'))?.value ?? null"""
    )
    assert value, "no NetCDF file in the overlay selector"
    page.select_option("#grid_overlay", value=value)
    _wait_for_layer(page, "grid-overlay")
    first = _legend(page)["classes"]
    drawn = _drawn_colours(page)
    assert len(drawn) >= 3, f"the first time step is drawn in {len(drawn)} colour(s)"
    assert drawn <= {row["colour"] for row in first}

    # Another time step: other values on the map, the same legend.
    # The new step is on the map once any cell's value differs: one cell may hold the same
    # value on both steps.
    before = [cell["value"] for cell in page.evaluate(_LAYER_DATA, "grid-overlay")]
    page.evaluate("() => Shiny.setInputValue('nc_time_step', 8)")
    page.wait_for_function(
        """(before) => {
            const layers = window.__deckgl_instances['grid_map'].lastLayers;
            const cells = layers.find(l => l.id === 'grid-overlay')?.data;
            return !!cells && cells.some((cell, i) => cell.value !== before[i]);
        }""",
        arg=before,
        timeout=_OVERLAY_TIMEOUT,
    )
    assert _legend(page)["classes"] == first
    assert _drawn_colours(page) <= {row["colour"] for row in first}
