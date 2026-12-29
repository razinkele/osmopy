"""End-to-end check of the Domain map's colour classes for the map view (Playwright).

    python -m pytest tests/test_e2e_grid_view_classes.py -v -m e2e

The unit tests (``test_overlay_classes_from_view.py``) hold the class rule and the reading of the
view. Only a browser shows that the page reads the map's own view, redraws with that view's
classes, says under the buttons which classes the map got, and leaves the reader's zoom alone
while it does so.
"""

import pytest
from playwright.sync_api import Page
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal
from ui.pages.grid_classes import WHOLE_MAP_BUTTON, WHOLE_MAP_NOTE

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")

_GRID_TIMEOUT = 25_000
_OVERLAY_TIMEOUT = 15_000
_IN_VIEW = "(steps in view)"

_LABELS = """() => Array.from(
    document.querySelectorAll('.deck-layer-legend-widget .deck-legend-row .deck-legend-label')
).map(e => e.textContent)"""
_CAMERA = """() => {
    const map = window.__deckgl_instances['grid_map'].map;
    const c = map.getCenter();
    return [+c.lng.toFixed(3), +c.lat.toFixed(3), +map.getZoom().toFixed(2)];
}"""
_AT_REST = "() => !window.__deckgl_instances['grid_map'].map.isMoving()"
_CLIPPED_BUTTONS = """() => ['nc_classes_from_view', 'nc_classes_whole_map'].filter(id => {
    const b = document.getElementById(id);
    return b.scrollWidth > b.clientWidth;
})"""
# Where the grid lies: the centre of its outline, as the page drew it
_GRID_CENTRE = """() => {
    const outline = (window.__deckgl_instances['grid_map'].lastLayers ?? [])
        .find(l => l.id === 'grid-extent')?.data?.[0]?.polygon;
    if (!outline) return null;
    const lon = outline.map(p => p[0]), lat = outline.map(p => p[1]);
    return [(Math.min(...lon) + Math.max(...lon)) / 2, (Math.min(...lat) + Math.max(...lat)) / 2];
}"""
# The values the overlay layer holds, as text: what a redraw of another time step changes
_OVERLAY_VALUES = """() => JSON.stringify(
    (window.__deckgl_instances['grid_map'].lastLayers ?? [])
        .find(l => l.id === 'grid-overlay')?.data.map(d => d.value) ?? null
)"""


def _load_eec_full_with_the_plankton_overlay(page: Page, app: ShinyAppProc) -> None:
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
        "(document.querySelector('#grid_overlay')?.options?.length ?? 0) >= 3",
        timeout=_GRID_TIMEOUT,
    )
    page.select_option("#grid_overlay", label="LTL Biomass")
    page.wait_for_selector("#nc_classes_from_view", timeout=_OVERLAY_TIMEOUT)
    _classes(page)


def _classes(page: Page, in_view: bool = False) -> list[str]:
    """The overlay's class labels in the legend, once the legend is the one asked for."""
    page.wait_for_function(
        """(inView) => {
            const labels = Array.from(document.querySelectorAll(
                '.deck-layer-legend-widget .deck-legend-row .deck-legend-label'
            )).map(e => e.textContent);
            return labels.length > 4 && labels.some(t => t.endsWith('(steps in view)')) === inView;
        }""",
        arg=in_view,
        timeout=_OVERLAY_TIMEOUT,
    )
    labels = page.evaluate(_LABELS)
    return [t for t in labels if t.startswith(("<", "\u2265")) or " \u2013 " in t]


def _camera_at_rest(page: Page) -> list[float]:
    page.wait_for_function(_AT_REST, timeout=_OVERLAY_TIMEOUT)
    return page.evaluate(_CAMERA)


def test_classes_for_the_view_and_the_readers_zoom(page: Page, app: ShinyAppProc):
    _load_eec_full_with_the_plankton_overlay(page, app)
    whole_map = _classes(page)
    assert len(whole_map) >= 2
    note = page.locator("#overlay_class_controls")
    assert WHOLE_MAP_NOTE in note.inner_text()
    whole_map_button = page.locator("#nc_classes_whole_map")
    assert whole_map_button.inner_text() == WHOLE_MAP_BUTTON
    assert whole_map_button.is_disabled(), "the map has the whole map's classes already"
    # Both buttons show their whole label: the card is narrow, and a button cut short there
    # hides what it does
    assert page.evaluate(_CLIPPED_BUTTONS) == []

    # The reader zooms in. A redraw that is not a load (the next time step) must leave them
    # there: the page used to send the grid's view with every redraw.
    framed = _camera_at_rest(page)
    # After a load the map frames the grid: the view is sent once, in a message of its own,
    # and everything below would pass on a map that never got it
    grid_centre = page.evaluate(_GRID_CENTRE)
    assert grid_centre is not None
    assert framed[:2] == pytest.approx(grid_centre, abs=0.01)
    page.evaluate(
        "(z) => window.__deckgl_instances['grid_map'].map.jumpTo({zoom: z})", framed[2] + 2
    )
    zoomed = _camera_at_rest(page)
    assert zoomed[2] == pytest.approx(framed[2] + 2, abs=0.01)
    first_step = page.evaluate(_OVERLAY_VALUES)
    page.evaluate("() => Shiny.setInputValue('nc_time_step', 1, {priority: 'event'})")
    # The redraw must have reached the map: an unchanged camera proves nothing without it
    page.wait_for_function(
        f"(before) => ({_OVERLAY_VALUES})() !== before", arg=first_step, timeout=_OVERLAY_TIMEOUT
    )
    page.wait_for_timeout(1_500)  # longer than the 0.8 s flight the redraw used to start
    assert _camera_at_rest(page) == zoomed

    # Classes for the view: the legend and the note say so, and the zoom is still the reader's
    page.click("#nc_classes_from_view")
    in_view = _classes(page, in_view=True)
    assert len(in_view) >= 2 and in_view != whole_map
    assert any(t.endswith(_IN_VIEW) for t in page.evaluate(_LABELS))
    page.wait_for_function(
        "() => document.querySelector('#overlay_class_controls').innerText"
        ".includes('Equal steps between')",
        timeout=_OVERLAY_TIMEOUT,
    )
    assert whole_map_button.is_enabled()
    assert _camera_at_rest(page) == zoomed

    # And back: the whole map's classes are the ones the page started with. The note says so
    # once the map got them (the update goes out after the press), and the button is off again
    page.click("#nc_classes_whole_map")
    assert _classes(page) == whole_map
    page.wait_for_function(
        "(t) => document.querySelector('#overlay_class_controls').innerText.includes(t)",
        arg=WHOLE_MAP_NOTE,
        timeout=_OVERLAY_TIMEOUT,
    )
    assert whole_map_button.is_disabled()
    assert _camera_at_rest(page) == zoomed
