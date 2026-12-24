"""What the cursor shows on a cell of Spatial Results, Map Viewer and Map Builder (Playwright).

Run explicitly with:
    python -m pytest tests/test_e2e_map_pages_tooltip.py -v -m e2e

Up to v1.63.0 a cell read "(, ) Value: " on Spatial Results and "Value: " on the other two. The
unit tests (``test_map_pages_tooltip.py``) hold the rule; these tests check it where the defect
showed, in the browser.

Requires: data/eec_full/ and data/examples/ (the EEC Full and Bay of Biscay examples). Spatial
Results is given a small results folder written here, so no simulation is run.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from playwright.sync_api import Page
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

from tests._e2e_support import dismiss_changelog_modal

pytestmark = pytest.mark.e2e

app = create_app_fixture("../app.py")

_TIMEOUT = 30_000
_LAPTOP = {"width": 1366, "height": 768}
_SPATIAL_TAB = "#results_nav .nav-link[data-value='spatial_results']"

_LAYER_DATA = """
([mapId, layerId]) => {
    const layer = window.__deckgl_instances?.[mapId]?.lastLayers?.find(l => l.id === layerId);
    return layer ? layer.data : null;
}
"""


def _open(page: Page, app: ShinyAppProc) -> None:
    page.set_viewport_size(_LAPTOP)
    page.goto(app.url)
    page.wait_for_selector(".nav-pills", timeout=_TIMEOUT)
    dismiss_changelog_modal(page)


def _load_example(page: Page, name: str) -> None:
    page.locator(".nav-pills .nav-link[data-value='start']").click()
    page.select_option("#load_example", name)
    page.click("#btn_load_example")
    page.locator(".nav-pills .nav-link[data-value='grid']").click()
    page.wait_for_selector(".shiny-notification", timeout=_TIMEOUT)


def _cells(page: Page, map_id: str, layer_id: str) -> list[dict]:
    page.wait_for_function(
        "([m, id]) => (window.__deckgl_instances?.[m]?.lastLayers ?? [])"
        ".some(l => l.id === id && l.data.length > 0)",
        arg=[map_id, layer_id],
        timeout=_TIMEOUT,
    )
    return page.evaluate(_LAYER_DATA, [map_id, layer_id])


_PLACE = """
([m, lon, lat]) => {
    const map = window.__deckgl_instances[m].map;
    const box = map.getContainer().getBoundingClientRect();
    const p = map.project([lon, lat]);
    const x = box.x + p.x, y = box.y + p.y;
    const top = document.elementFromPoint(x, y);
    return {x: x, y: y, moving: map.isMoving(), width: box.width, height: box.height,
            free: !!top && top.tagName === 'CANVAS' && map.getContainer().contains(top)};
}
"""


def _place(page: Page, map_id: str, cell: dict) -> dict:
    """Where the middle of ``cell`` is on the screen, and whether the map is on top there."""
    corners = cell["polygon"][:4]
    lon = sum(p[0] for p in corners) / 4
    lat = sum(p[1] for p in corners) / 4
    return page.evaluate(_PLACE, [map_id, lon, lat])


def _free_cell(page: Page, map_id: str, cells: list[dict], suits=lambda cell: True) -> tuple:
    """A cell the cursor can reach, and its place on the screen: ``(cell, place)``.

    The map is given time to settle first: one that is still moving to its view puts a cell
    somewhere else a moment later. Then the cell nearest the middle of the list is taken whose
    middle no control covers (the legend, the zoom buttons and the attribution line lie over the
    map's edges and take the cursor themselves: a cell under one of them shows no tooltip).
    """
    before: dict = {}
    for _ in range(40):
        page.wait_for_timeout(750)
        place = _place(page, map_id, cells[0])
        if place == before and not place["moving"] and place["width"] > 0:
            break
        before = place
    else:
        raise AssertionError(f"{map_id} did not settle")
    middle = len(cells) // 2
    for at in sorted(range(len(cells)), key=lambda i: abs(i - middle)):
        if suits(cells[at]):
            place = _place(page, map_id, cells[at])
            if place["free"]:
                return cells[at], place
    raise AssertionError(f"no cell of {map_id} is free of the map's controls")


def _hover(page: Page, map_id: str, spot: dict) -> str:
    """Put the cursor on ``spot`` and return the tooltip's text.

    The cursor arrives from three pixels away, which is inside the same cell: the text can only
    be this cell's.
    """
    page.mouse.move(spot["x"] - 3, spot["y"] - 3)
    page.mouse.move(spot["x"], spot["y"])
    page.wait_for_function(
        "(m) => document.querySelector('#' + m + '__tooltip')?.style.display === 'block'",
        arg=map_id,
        timeout=_TIMEOUT,
    )
    return page.inner_text(f"#{map_id}__tooltip")


# ---------------------------------------------------------------------------
# Spatial Results
# ---------------------------------------------------------------------------


@pytest.fixture
def results_folder():
    """A results folder holding one small per-cell output; no simulation is run.

    The Results page accepts a folder outside the working tree only under the system's temporary
    folder with the ``osmose_run_`` prefix, which is how a run names its own.
    """
    folder = Path(tempfile.mkdtemp(prefix="osmose_run_"))
    rng = np.random.default_rng(7)
    values = rng.uniform(1.0, 50.0, size=(3, 6, 8))
    values[:, 0, 0] = np.nan
    xr.Dataset(
        {"spatial_biomass": (("time", "lat", "lon"), values)},
        coords={
            "time": [0.0, 0.5, 1.0],
            "lat": np.linspace(49.25, 51.75, 6),
            "lon": np.linspace(-1.75, 1.75, 8),
        },
    ).to_netcdf(folder / "demo_spatial_biomass_Simu0.nc")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _open_spatial_results(page: Page, folder: Path) -> list[dict]:
    page.locator(".nav-pills .nav-link[data-value='results']").click()
    page.wait_for_selector("#output_dir", timeout=_TIMEOUT)
    page.fill("#output_dir", str(folder))
    page.click("#btn_load_results")
    page.wait_for_function(
        "(tab) => !document.querySelector(tab).classList.contains('osm-disabled')",
        arg=_SPATIAL_TAB,
        timeout=_TIMEOUT,
    )
    page.locator(_SPATIAL_TAB).click()
    return _cells(page, "spatial_map", "spatial-data")


def test_hovering_a_spatial_results_cell_gives_its_row_column_and_value(
    page: Page, app: ShinyAppProc, results_folder: Path
):
    _open(page, app)
    cells = _open_spatial_results(page, results_folder)
    cell, place = _free_cell(page, "spatial_map", cells)
    text = _hover(page, "spatial_map", place)
    assert text == cell["tip"]
    assert text.startswith(f"Row {cell['row']}, col {cell['col']} \u2014 value ")


def test_a_click_puts_the_row_and_column_the_tooltip_shows_in_the_cell_picker(
    page: Page, app: ShinyAppProc, results_folder: Path
):
    _open(page, app)
    _open_spatial_results(page, results_folder)
    # The picker is drawn when its tab is first opened; a click on the map fills it from then on.
    page.get_by_role("tab", name="Cell Series", exact=True).click()
    page.wait_for_selector("#cell_row", state="attached", timeout=_TIMEOUT)
    page.get_by_role("tab", name="Map View", exact=True).click()
    cells = _cells(page, "spatial_map", "spatial-data")
    # A cell whose row is not its column, and neither is 0: the picker starts at 0 and 0, and
    # the two numbers must not be told apart by luck.
    cell, place = _free_cell(
        page, "spatial_map", cells, lambda c: c["row"] not in (0, c["col"]) and c["col"] != 0
    )
    text = _hover(page, "spatial_map", place)
    assert text.startswith(f"Row {cell['row']}, col {cell['col']} \u2014 value ")
    page.mouse.click(place["x"], place["y"])
    page.wait_for_function(
        "([row, col]) => document.querySelector('#cell_row')?.value === String(row)"
        " && document.querySelector('#cell_col')?.value === String(col)",
        arg=[cell["row"], cell["col"]],
        timeout=_TIMEOUT,
    )


# ---------------------------------------------------------------------------
# Map Viewer
# ---------------------------------------------------------------------------


def _choose_map_viewer_file(page: Page, suffix: str) -> list[dict]:
    page.locator(".nav-pills .nav-link[data-value='map_viewer']").click()
    page.wait_for_function(
        "() => (document.querySelector('#map_viewer_file')?.options?.length ?? 0) > 1",
        timeout=_TIMEOUT,
    )
    value = page.evaluate(
        """(suffix) => Array.from(document.querySelectorAll('#map_viewer_file option'))
            .find(o => o.value.endsWith(suffix))?.value ?? null""",
        suffix,
    )
    assert value, f"no {suffix} file in the Map Viewer's list"
    page.select_option("#map_viewer_file", value=value)
    # The page draws the first file of its list on opening: wait for the chosen file's cells.
    drawn: list[dict] = []
    for _ in range(40):
        cells = _cells(page, "map_viewer_map", "viewer-overlay")
        busy = page.evaluate("() => document.documentElement.classList.contains('shiny-busy')")
        if not busy and cells == drawn:
            return cells
        drawn = cells
        page.wait_for_timeout(750)
    raise AssertionError("the Map Viewer's overlay did not settle")


@pytest.mark.parametrize("suffix", [".csv", ".nc"])
def test_hovering_a_map_viewer_cell_names_the_grid_cell_and_gives_its_value(
    page: Page, app: ShinyAppProc, suffix: str
):
    _open(page, app)
    _load_example(page, "eec_full")
    cells = _choose_map_viewer_file(page, suffix)
    cell, place = _free_cell(page, "map_viewer_map", cells)
    text = _hover(page, "map_viewer_map", place)
    assert text == cell["tip"]
    assert text.startswith(f"Cell ({cell['row']}, {cell['col']}) \u2014 value ")


# ---------------------------------------------------------------------------
# Map Builder
# ---------------------------------------------------------------------------


def test_hovering_a_painted_map_builder_cell_names_it_and_gives_its_value(
    page: Page, app: ShinyAppProc
):
    _open(page, app)
    _load_example(page, "bay_of_biscay")
    page.locator(".nav-pills .nav-link[data-value='map_builder']").click()
    page.wait_for_selector("#mb_map canvas", timeout=_TIMEOUT)
    page.click("#mb_new_blank")
    page.locator("#tool_mode input[value='brush']").click()
    page.wait_for_function(
        "() => !window.__deckgl_instances?.['mb_map']?.map?.isMoving()", timeout=_TIMEOUT
    )
    page.wait_for_timeout(1_000)
    # Paint one cell with the brush: a click near the middle of the map, which lies on this grid
    # (43-48 N, 6-1 W, quarter-degree cells). A few pixels off the middle, which is a cell corner.
    box = page.locator("#mb_map").bounding_box()
    assert box
    x, y = box["x"] + box["width"] / 2 + 5, box["y"] + box["height"] / 2 + 8
    lon, lat = page.evaluate(
        """([x, y]) => {
            const map = window.__deckgl_instances['mb_map'].map;
            const box = map.getContainer().getBoundingClientRect();
            const at = map.unproject([x - box.x, y - box.y]);
            return [at.lng, at.lat];
        }""",
        [x, y],
    )
    row, col = int((48.0 - lat) // 0.25), int((lon + 6.0) // 0.25)
    page.mouse.click(x, y)
    cells = _cells(page, "mb_map", "mb-value-cells")
    assert len(cells) == 1
    cell, place = _free_cell(page, "mb_map", cells)
    text = _hover(page, "mb_map", place)
    assert text == cell["tip"]
    # Rows count from the grid's northern edge, as on the Domain page.
    assert text == f"Cell ({row}, {col}) \u2014 value {cell['value']:.4g}"
