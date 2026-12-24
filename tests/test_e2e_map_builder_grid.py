"""The Map Builder draws the grid of the loaded model and moves to it (Playwright).

Run explicitly with:
    python -m pytest tests/test_e2e_map_builder_grid.py -v -m e2e

Up to v1.63.0 the page drew its grid only on a signal the app sends once, soon after the page has
loaded and so before a model exists. After a model was loaded the map stayed empty on its opening
view, a painted cell appeared with no grid under it, and nothing could be painted before "New
blank map" was pressed. These tests hold the rule from the reader's side: the map shows the grid
of the loaded model, a map can be painted on it at once, and what was painted stays until the
grid changes.

Requires: data/examples/ (Bay of Biscay: a regular 20 x 20 grid, 43-48 N, 6-1 W) and
data/eec_full/ (a NetCDF grid, which the Map Builder cannot edit).
"""

import pytest
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests.test_e2e_map_pages_tooltip import _load_example, _open

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")

_TIMEOUT = 30_000
_BOB_CELLS = 400  # 20 x 20
_BOB_CENTRE = (-3.5, 45.5)  # longitude, latitude

_STATE = """
(mapId) => {
    const inst = window.__deckgl_instances?.[mapId];
    if (!inst) return null;
    const count = (id) => (inst.lastLayers ?? []).find(l => l.id === id)?.data.length ?? 0;
    const centre = inst.map.getCenter();
    const bounds = inst.map.getBounds();
    return {ocean: count('grid-ocean'), land: count('grid-land'), extent: count('grid-extent'),
            painted: count('mb-value-cells'), lon: centre.lng, lat: centre.lat,
            west: bounds.getWest(), east: bounds.getEast(), south: bounds.getSouth(),
            north: bounds.getNorth(), moving: inst.map.isMoving()};
}
"""


def _state(page: Page, map_id: str = "mb_map") -> dict:
    return page.evaluate(_STATE, map_id)


def _wait(page: Page, what: str, holds: str, map_id: str = "mb_map") -> dict:
    """The map's state once ``holds`` (JavaScript over the state ``s``) is true and it is at rest."""
    try:
        page.wait_for_function(
            f"(m) => {{ const s = ({_STATE})(m); return !!s && !s.moving && ({holds}); }}",
            arg=map_id,
            timeout=_TIMEOUT,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(f"{what}: the map shows {_state(page, map_id)}") from None
    # A redraw sends the layers and the move to the grid together; read once both have ended.
    before: dict = {}
    for _ in range(40):
        page.wait_for_timeout(500)
        now = _state(page, map_id)
        if now == before and not now["moving"]:
            return now
        before = now
    raise AssertionError(f"{map_id} did not come to rest: {before}")


def _on_the_grid(shown: dict) -> bool:
    """Whether the view is centred on the Bay of Biscay grid."""
    return abs(shown["lon"] - _BOB_CENTRE[0]) < 0.05 and abs(shown["lat"] - _BOB_CENTRE[1]) < 0.05


def _open_map_builder(page: Page) -> None:
    page.locator(".nav-pills .nav-link[data-value='map_builder']").click()
    page.wait_for_selector("#mb_map canvas", timeout=_TIMEOUT)


def _paint_the_middle_cell(page: Page) -> None:
    """One brush click a few pixels off the middle of the map (the middle is a cell corner)."""
    page.locator("#tool_mode input[value='brush']").click()
    box = page.locator("#mb_map").bounding_box()
    assert box
    page.mouse.click(box["x"] + box["width"] / 2 + 5, box["y"] + box["height"] / 2 + 8)


def test_the_grid_is_drawn_and_in_view_when_the_page_is_first_opened(page: Page, app: ShinyAppProc):
    _open(page, app)
    _load_example(page, "bay_of_biscay")
    domain = _wait(page, "the Domain map drew no grid", "s.ocean > 0", "grid_map")
    _open_map_builder(page)
    shown = _wait(page, "the Map Builder drew no grid", "s.ocean > 0")
    # The same cells as on the Domain page, sea and land.
    assert (shown["ocean"], shown["land"]) == (domain["ocean"], domain["land"])
    assert shown["ocean"] + shown["land"] == _BOB_CELLS
    assert shown["extent"] == 1
    assert shown["painted"] == 0  # a blank map
    # The view is on the grid, with all of it inside.
    assert _on_the_grid(shown), shown
    assert shown["west"] <= -6.0 and shown["east"] >= -1.0, shown
    assert shown["south"] <= 43.0 and shown["north"] >= 48.0, shown


# Every state the Map Builder's map goes through from the moment it exists (it is created when its
# page is first shown): at its first sighting, then at each move and resize.
_RECORD = """
(() => {
    window.__mb_seen = [];
    const timer = setInterval(() => {
        const map = window.__deckgl_instances?.['mb_map']?.map;
        if (!map) return;
        clearInterval(timer);
        const see = (what) => window.__mb_seen.push({
            what: what, moving: map.isMoving(), zoom: map.getZoom(),
            lon: map.getCenter().lng, lat: map.getCenter().lat,
            height: map.getCanvas().clientHeight});
        see('first seen');
        for (const event of ['movestart', 'move', 'moveend', 'resize']) map.on(event, () => see(event));
    }, 2);
})();
"""


def test_the_first_opening_jumps_to_the_grid_and_does_not_glide(page: Page, app: ShinyAppProc):
    """The map is on the grid from the moment it exists; no move is under way at any time.

    The map is created when the page is first shown, and the page's layout makes it taller a
    moment later (815 px, then 1025 px in this window; 8 ms to 1.2 s later in six recorded
    openings). A glide to the grid still under way at that resize ended one degree south of the
    grid's centre here, on most openings but not all: so the test holds the cause, not only the
    outcome.
    """
    page.add_init_script(_RECORD)
    _open(page, app)
    _load_example(page, "bay_of_biscay")
    _open_map_builder(page)
    shown = _wait(page, "the Map Builder drew no grid", "s.ocean > 0")
    seen = page.evaluate("() => window.__mb_seen")
    assert seen, "the recorder never saw the map"
    assert [state for state in seen if state["moving"]] == [], seen
    assert _on_the_grid(shown), shown


def test_a_cell_can_be_painted_at_once_and_the_grid_stays_under_it(page: Page, app: ShinyAppProc):
    _open(page, app)
    _load_example(page, "bay_of_biscay")
    _open_map_builder(page)
    _wait(page, "the Map Builder drew no grid", "s.ocean > 0")
    _paint_the_middle_cell(page)  # no "New blank map" first
    shown = _wait(page, "the click painted nothing", "s.painted === 1")
    assert shown["ocean"] + shown["land"] == _BOB_CELLS
    assert shown["extent"] == 1


def test_a_save_keeps_the_painted_cells_the_grid_and_the_view(page: Page, app: ShinyAppProc):
    _open(page, app)
    _load_example(page, "bay_of_biscay")
    _open_map_builder(page)
    _wait(page, "the Map Builder drew no grid", "s.ocean > 0")
    _paint_the_middle_cell(page)
    _wait(page, "the click painted nothing", "s.painted === 1")
    # Look somewhere else than the page's own view of the grid: a redraw would bring it back.
    page.evaluate("() => window.__deckgl_instances['mb_map'].map.jumpTo({center: [-2.0, 44.0]})")
    page.click("#map_type input[value='zone']")
    page.fill("#mb_filename", "e2e_grid_zone")
    page.click("#mb_save")
    expect(page.locator(".shiny-notification").last).to_be_visible(timeout=_TIMEOUT)
    page.wait_for_timeout(2_000)  # time for a redraw, if the save caused one
    shown = _wait(page, "the painted cell is gone after the save", "s.painted === 1")
    assert shown["ocean"] + shown["land"] == _BOB_CELLS
    assert abs(shown["lon"] + 2.0) < 0.01 and abs(shown["lat"] - 44.0) < 0.01


def test_another_model_replaces_the_grid_and_what_was_painted(page: Page, app: ShinyAppProc):
    cleared = page.locator(".shiny-notification", has_text="was cleared")
    _open(page, app)
    _load_example(page, "bay_of_biscay")
    expect(cleared).to_have_count(0)  # nothing was painted: nothing to say
    _open_map_builder(page)
    _wait(page, "the Map Builder drew no grid", "s.ocean > 0")
    _paint_the_middle_cell(page)
    _wait(page, "the click painted nothing", "s.painted === 1")

    # A model whose grid the Map Builder cannot edit (a NetCDF grid): nothing of the old one stays,
    # and the reader is told that the painted map is gone.
    _load_example(page, "eec_full")
    expect(cleared).to_be_visible(timeout=_TIMEOUT)
    _open_map_builder(page)
    _wait(
        page,
        "the first model's grid or cells are still drawn",
        "s.ocean === 0 && s.land === 0 && s.extent === 0 && s.painted === 0",
    )
    expect(page.locator("#mb_hint")).to_contain_text("regular lon/lat grid", timeout=_TIMEOUT)

    # Back to the first model: its grid again, in view, with a blank map.
    _load_example(page, "bay_of_biscay")
    _open_map_builder(page)
    shown = _wait(page, "the grid did not come back", "s.ocean > 0")
    assert shown["ocean"] + shown["land"] == _BOB_CELLS
    assert shown["painted"] == 0
    assert _on_the_grid(shown), shown


# Polygons the draw control holds, finished ones only: while a polygon is being drawn the control
# holds it too, with no corners yet.
_POLYGONS = """
(m) => (window.__deckgl_instances?.[m]?.draw?.getAll().features ?? [])
    .filter(f => (f.geometry?.coordinates?.[0]?.length ?? 0) >= 4).length
"""
_DRAW_MODE = "(m) => window.__deckgl_instances?.[m]?.draw?.getMode() ?? null"


def _draw_a_triangle(page: Page, right: int = 0) -> None:
    """Three corners around the middle of the map (``right`` pixels to its right), clicked as a
    reader does.

    The second click on the last corner closes the polygon.
    """
    if page.evaluate(_DRAW_MODE, "mb_map") != "draw_polygon":
        page.locator("#mb_map .mapbox-gl-draw_polygon").click(timeout=5_000)
    box = page.locator("#mb_map").bounding_box()
    assert box
    x, y = box["x"] + box["width"] / 2 + right, box["y"] + box["height"] / 2
    for dx, dy in ((-60, -40), (60, -40)):
        page.mouse.click(x + dx, y + dy)
        page.wait_for_timeout(200)
    page.mouse.dblclick(x, y + 50)


def _polygons_on_the_map(page: Page, count: int, what: str) -> None:
    try:
        page.wait_for_function(f"(m) => ({_POLYGONS})(m) === {count}", arg="mb_map", timeout=10_000)
    except PlaywrightTimeoutError:
        raise AssertionError(
            f"{what}: {page.evaluate(_POLYGONS, 'mb_map')} polygon(s) on the map"
        ) from None


def test_a_drawn_polygon_goes_with_the_grid_it_was_drawn_on(page: Page, app: ShinyAppProc):
    """A polygon waiting to be applied is dropped with its grid: in the app and on the map.

    Left on the map, it would stay drawn with nothing said about it, and be applied to the next
    grid together with the next polygon drawn.
    """
    staged = page.locator("#mb_staged_indicator")
    _open(page, app)
    _load_example(page, "bay_of_biscay")
    _open_map_builder(page)
    _wait(page, "the Map Builder drew no grid", "s.ocean > 0")
    _draw_a_triangle(page)
    expect(staged).to_contain_text("1 polygon(s) staged", timeout=_TIMEOUT)
    _polygons_on_the_map(page, 1, "the triangle was not drawn")

    _load_example(page, "eec_full")
    _open_map_builder(page)
    _wait(page, "the first model's grid is still drawn", "s.ocean === 0 && s.extent === 0")
    expect(staged).not_to_contain_text("staged", timeout=_TIMEOUT)
    _polygons_on_the_map(page, 0, "the polygon of the grid that went is still there")

    # On the grid that comes back, a polygon drawn is one polygon.
    _load_example(page, "bay_of_biscay")
    _open_map_builder(page)
    _wait(page, "the grid did not come back", "s.ocean > 0")
    _draw_a_triangle(page)
    expect(staged).to_contain_text("1 polygon(s) staged", timeout=_TIMEOUT)
    _polygons_on_the_map(page, 1, "one triangle was drawn")


def test_a_polygon_can_be_drawn_at_once_after_the_grid_changed(page: Page, app: ShinyAppProc):
    """With the polygon tool chosen, the map takes a polygon on a new grid without more ado.

    The grid can change while the draw control waits for a first corner; clearing the control
    must not leave it waiting for corners of a polygon it no longer holds.
    """
    staged = page.locator("#mb_staged_indicator")
    _open(page, app)
    _load_example(page, "bay_of_biscay")
    _open_map_builder(page)
    _wait(page, "the Map Builder drew no grid", "s.ocean > 0")
    assert page.evaluate(_DRAW_MODE, "mb_map") == "draw_polygon"

    _load_example(page, "eec_full")
    _open_map_builder(page)
    _wait(page, "the first model's grid is still drawn", "s.ocean === 0 && s.extent === 0")
    _load_example(page, "bay_of_biscay")
    _open_map_builder(page)
    _wait(page, "the grid did not come back", "s.ocean > 0")
    assert page.evaluate(_DRAW_MODE, "mb_map") == "draw_polygon"

    _draw_a_triangle(page)
    expect(staged).to_contain_text("1 polygon(s) staged", timeout=_TIMEOUT)
    _polygons_on_the_map(page, 1, "the triangle was not drawn")


# What lies on top at the middle of a draw button: the button itself, or what covers it.
_ON_TOP = """
(selector) => {
    const button = document.querySelector('#mb_map ' + selector);
    if (!button) return 'not there';
    const r = button.getBoundingClientRect();
    const top = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
    return top === button || button.contains(top) ? 'the button' : top.tagName + '.' + top.className;
}
"""


def test_the_draw_buttons_are_not_under_another_control(page: Page, app: ShinyAppProc):
    """The polygon button starts the next polygon, so nothing of the map may lie on it.

    Once the grid is drawn the map has its own buttons too. The draw control is always put in the
    top left corner, where the fullscreen button was: it covered the polygon button exactly.
    """
    staged = page.locator("#mb_staged_indicator")
    _open(page, app)
    _load_example(page, "bay_of_biscay")
    _open_map_builder(page)
    _wait(page, "the Map Builder drew no grid", "s.ocean > 0")
    page.wait_for_selector("#mb_map .deck-widget-fullscreen", timeout=_TIMEOUT)
    for button in (".mapbox-gl-draw_polygon", ".mapbox-gl-draw_trash"):
        assert page.evaluate(_ON_TOP, button) == "the button", button

    # A reader's second polygon: the first one closes the tool, and the button takes it up again.
    _draw_a_triangle(page)
    expect(staged).to_contain_text("1 polygon(s) staged", timeout=_TIMEOUT)
    assert page.evaluate(_DRAW_MODE, "mb_map") == "simple_select"
    _draw_a_triangle(page, right=200)
    expect(staged).to_contain_text("2 polygon(s) staged", timeout=_TIMEOUT)
    _polygons_on_the_map(page, 2, "two triangles were drawn")
