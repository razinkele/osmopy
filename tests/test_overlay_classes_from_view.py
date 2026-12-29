"""Colour classes for the map view (Domain map, data overlay).

Classes that share out every cell of a map give a small water body one colour: its cells are too
few to move a class edge. The Domain page can make classes for the view instead: equal steps
between the lowest and the highest value of the cells in view, over all their time steps. The
whole map, shared out evenly, stays the default.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

from ui.pages import grid_overlays
from ui.pages.grid_classes import classed, classify, step_classes, value_classes
from ui.pages.grid_map_layers import overlay_layer
from ui.pages.spatial_colors import N_BINS

NY, NX, STEPS = 40, 50, 3
# The pocket: 60 of 2,000 cells (3 %), its values in 0-30 where the rest of the map holds 100-400.
POCKET = (slice(30, 36), slice(5, 15))


def _field() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = np.linspace(59.75, 50.0, NY)  # north first
    lon = np.linspace(10.0, 22.25, NX)
    rng = np.random.default_rng(7)
    frames = rng.uniform(100.0, 400.0, (STEPS, NY, NX))
    frames[(slice(None), *POCKET)] = rng.uniform(0.0, 30.0, (STEPS, 6, 10))
    return lat, lon, frames


def _write(path, lat, lon, frames, with_coords=True) -> None:
    data = {"field": (["time", "y", "x"], frames)}
    if with_coords:
        data["latitude"] = (["y"], lat)
        data["longitude"] = (["x"], lon)
    xr.Dataset(data).to_netcdf(path)


def _bounds(lat: np.ndarray, lon: np.ndarray, rows: slice, cols: slice) -> dict:
    """A map view that holds exactly the cells of ``rows`` x ``cols`` (their centres)."""
    half_lat, half_lon = abs(lat[1] - lat[0]) / 2, abs(lon[1] - lon[0]) / 2
    return {
        "sw": [float(lon[cols][0] - half_lon / 2), float(lat[rows][-1] - half_lat / 2)],
        "ne": [float(lon[cols][-1] + half_lon / 2), float(lat[rows][0] + half_lat / 2)],
    }


@pytest.fixture
def pocket_file(tmp_path):
    lat, lon, frames = _field()
    path = tmp_path / "field.nc"
    _write(path, lat, lon, frames)
    return path, lat, lon, frames


def _classes_shown(values: np.ndarray, classes) -> int:
    return int(np.unique(classify(values, classes)).size)


# ---------------------------------------------------------------------------
# The fault, and the acceptance test
# ---------------------------------------------------------------------------


def test_classes_from_the_whole_map_give_a_small_pocket_one_colour(pocket_file):
    """What the page does by default, and why a second way of cutting the classes is needed."""
    path, _lat, _lon, frames = pocket_file
    classes = grid_overlays.nc_overlay_classes(path, "field")
    assert len(classes) == N_BINS
    assert _classes_shown(frames[(slice(None), *POCKET)], classes) == 1


def test_classes_from_the_cells_in_view_show_the_pockets_own_gradient(pocket_file):
    path, lat, lon, frames = pocket_file
    classes = grid_overlays.nc_overlay_view_classes(path, "field", _bounds(lat, lon, *POCKET))
    pocket = frames[(slice(None), *POCKET)]
    assert _classes_shown(pocket, classes) >= 4
    assert len(classes) == N_BINS
    # Equal steps from the lowest to the highest value in view; every time step counts
    inner = np.array([c.hi for c in classes[:-1]])
    lo, hi = pocket.min(), pocket.max()
    np.testing.assert_allclose(inner, lo + (hi - lo) * np.arange(1, N_BINS) / N_BINS)


def test_a_view_that_holds_the_sea_beside_the_pocket_still_shows_the_gradient(tmp_path):
    """A view of a small water body always holds its larger neighbour too.

    Here five cells in six of the view are "sea" within 80-88, the rest a basin near 20 and a
    stretch that runs from 21 up to 70. Shared out evenly the classes go where the cells are,
    and the stretch, the one place where the values change, gets one or two colours. Equal
    steps give it a band for every step it crosses.
    """
    lat, lon, frames = _field()
    rng = np.random.default_rng(11)
    view = (slice(26, 40), slice(0, 26))
    frames[(slice(None), *view)] = rng.uniform(80.0, 88.0, (STEPS, 14, 26))
    basin, stretch = (slice(30, 33), slice(5, 15)), (slice(33, 36), slice(5, 15))
    frames[(slice(None), *basin)] = rng.uniform(20.0, 21.0, (STEPS, 3, 10))
    ramp = np.linspace(21.0, 70.0, 30).reshape(3, 10)
    frames[(slice(None), *stretch)] = ramp[None] * rng.uniform(0.98, 1.02, (STEPS, 3, 10))
    path = tmp_path / "beside.nc"
    _write(path, lat, lon, frames)

    in_view = frames[(slice(None), *view)]
    along = frames[(slice(None), *stretch)]
    assert _classes_shown(along, value_classes(in_view)) <= 2  # the even share: why not that
    classes = grid_overlays.nc_overlay_view_classes(path, "field", _bounds(lat, lon, *view))
    assert _classes_shown(along, classes) >= 5
    assert _classes_shown(frames[(slice(None), *basin)], classes) == 1  # flat water stays flat


def test_classes_from_view_hold_every_value_of_the_map(pocket_file):
    """Open at both ends, so a cell outside the view is drawn too, in an end class's colour."""
    path, lat, lon, frames = pocket_file
    classes = grid_overlays.nc_overlay_view_classes(path, "field", _bounds(lat, lon, *POCKET))
    assert classes[0].lo == -math.inf and classes[-1].hi == math.inf
    idx, used = classed(frames[0], classes)
    assert used is classes  # not replaced by classes made from the cells drawn
    assert (idx >= 0).all()
    layer, entries = overlay_layer(
        [{"polygon": [], "value": float(v)} for v in frames[0].ravel()], "Field", classes
    )
    assert len(layer["data"]) == frames[0].size
    assert [e["label"] for e in entries[1:]] == [c.label for c in classes]


def test_the_whole_maps_classes_are_what_they_were(pocket_file):
    """Cutting classes from a view is asked for; nothing changes for a map nobody asked it of."""
    path, _lat, _lon, frames = pocket_file
    assert list(grid_overlays.nc_overlay_classes(path, "field")) == value_classes(frames)


# ---------------------------------------------------------------------------
# Which cells are in view
# ---------------------------------------------------------------------------


def test_cells_in_view_are_those_whose_centre_is_inside_the_bounds():
    lat = np.array([[2.0, 2.0, 2.0], [1.0, 1.0, 1.0]])
    lon = np.array([[10.0, 11.0, 12.0], [10.0, 11.0, 12.0]])
    # The eastern and the northern edge each run through cell centres: an edge counts
    inside = grid_overlays.cells_in_view(lat, lon, {"sw": [10.5, 0.5], "ne": [12.0, 1.0]})
    assert inside.tolist() == [[False, False, False], [False, True, True]]
    inside = grid_overlays.cells_in_view(lat, lon, {"sw": [10.0, 1.0], "ne": [10.5, 2.0]})
    assert inside.tolist() == [[True, False, False], [True, False, False]]


def test_a_view_across_the_date_line_takes_both_sides():
    lat = np.zeros((1, 4))
    lon = np.array([[170.0, 179.0, -179.0, -170.0]])
    inside = grid_overlays.cells_in_view(lat, lon, {"sw": [175.0, -1.0], "ne": [-175.0, 1.0]})
    assert inside.tolist() == [[False, True, True, False]]


@pytest.mark.parametrize(
    "bounds",
    [
        None,
        {},
        {"sw": [10.0, 50.0]},
        {"sw": [10.0], "ne": [12.0, 51.0]},
        {"sw": ["a", 50.0], "ne": [12.0, 51.0]},
        {"sw": [10.0, float("nan")], "ne": [12.0, 51.0]},
        {"sw": [10.0, 52.0], "ne": [12.0, 51.0]},  # south above north
        "sw,ne",
        [10.0, 50.0, 12.0, 51.0],
    ],
)
def test_bounds_that_are_not_bounds_are_refused(bounds, pocket_file):
    """The bounds come from the browser: anything else than two corners gives no classes."""
    path, _lat, _lon, _frames = pocket_file
    assert grid_overlays.view_bounds(bounds) is None
    assert grid_overlays.nc_overlay_view_classes(path, "field", bounds) == ()


# ---------------------------------------------------------------------------
# Views that cannot give classes, and those that still can
# ---------------------------------------------------------------------------


def test_a_view_with_no_drawn_cell_gives_no_classes(pocket_file):
    path, _lat, _lon, _frames = pocket_file
    off_the_map = {"sw": [-40.0, -10.0], "ne": [-30.0, -5.0]}
    assert grid_overlays.nc_overlay_view_classes(path, "field", off_the_map) == ()


def test_land_in_view_does_not_count(pocket_file):
    """Only the cells the map draws: a land cell's value sets no class edge."""
    path, lat, lon, frames = pocket_file
    ocean = np.ones((NY, NX), dtype=bool)
    ocean[POCKET[0], POCKET[1].start : POCKET[1].start + 5] = False  # half the pocket is land
    classes = grid_overlays.nc_overlay_view_classes(
        path, "field", _bounds(lat, lon, *POCKET), ocean_mask=ocean
    )
    wet = frames[:, POCKET[0], POCKET[1].start + 5 : POCKET[1].stop]
    assert list(classes) == step_classes(wet)


def test_one_value_in_view_gives_no_classes(tmp_path):
    lat, lon, frames = _field()
    frames[(slice(None), *POCKET)] = 1.5
    path = tmp_path / "flat.nc"
    _write(path, lat, lon, frames)
    assert grid_overlays.nc_overlay_view_classes(path, "field", _bounds(lat, lon, *POCKET)) == ()


def test_a_few_values_in_view_still_make_classes_that_hold_the_whole_map(tmp_path):
    """One class per value (the whole map's rule for a few values) would leave every other cell
    of the map without a class."""
    lat, lon, frames = _field()
    frames[(slice(None), *POCKET)] = np.array([0.5, 1.0, 2.0])[:, None, None]  # one per step
    path = tmp_path / "three.nc"
    _write(path, lat, lon, frames)
    classes = grid_overlays.nc_overlay_view_classes(path, "field", _bounds(lat, lon, *POCKET))
    assert len(classes) == N_BINS
    assert (classify(frames, classes) >= 0).all()
    assert classify([0.5, 1.0, 2.0], classes).tolist() == [0, 2, N_BINS - 1]


# ---------------------------------------------------------------------------
# Classes of equal width
# ---------------------------------------------------------------------------


def test_step_classes_are_of_equal_width_and_open_at_both_ends():
    classes = step_classes([0.0, 0.5, 6.5, 7.0])
    assert len(classes) == N_BINS
    assert classes[0].lo == -math.inf and classes[-1].hi == math.inf
    np.testing.assert_allclose([c.hi for c in classes[:-1]], np.arange(1, N_BINS))
    assert [c.label for c in classes] == [
        "< 1", "1 \u2013 2", "2 \u2013 3", "3 \u2013 4", "4 \u2013 5", "5 \u2013 6", "\u2265 6",
    ]  # fmt: skip
    assert len({tuple(c.color) for c in classes}) == N_BINS
    # A value on an edge belongs to the class above it, as the labels say
    assert classify([0.0, 0.999, 1.0, 6.5, 7.0, -3.0, 40.0], classes).tolist() == [
        0,
        0,
        1,
        6,
        6,
        0,
        6,
    ]


def test_step_classes_ignore_what_is_not_a_number():
    values = [0.0, 7.0, float("nan"), float("inf"), float("-inf")]
    assert step_classes(values) == step_classes([0.0, 7.0])


@pytest.mark.parametrize("values", [[], [float("nan")], [2.5], [2.5, 2.5, 2.5], [float("inf")]])
def test_step_classes_need_two_different_values(values):
    assert step_classes(values) == []


def test_step_classes_of_values_a_rounding_apart_are_refused_not_mislabelled():
    assert step_classes([1.0, np.nextafter(1.0, 2.0)]) == []


def test_a_file_without_coordinates_takes_the_grids(tmp_path):
    lat, lon, frames = _field()
    path = tmp_path / "bare.nc"
    _write(path, lat, lon, frames, with_coords=False)
    bounds = _bounds(lat, lon, *POCKET)
    assert grid_overlays.nc_overlay_view_classes(path, "field", bounds) == ()
    lat_2d, lon_2d = np.meshgrid(lat, lon, indexing="ij")
    classes = grid_overlays.nc_overlay_view_classes(
        path, "field", bounds, fallback_lat=lat_2d, fallback_lon=lon_2d
    )
    assert _classes_shown(frames[(slice(None), *POCKET)], classes) >= 4


def test_a_file_that_cannot_be_read_gives_no_classes(tmp_path):
    bounds = {"sw": [10.0, 50.0], "ne": [12.0, 51.0]}
    assert grid_overlays.nc_overlay_view_classes(tmp_path / "absent.nc", "field", bounds) == ()


# ---------------------------------------------------------------------------
# The camera: a redraw that changes colours must not move the map
# ---------------------------------------------------------------------------


def test_the_camera_is_sent_once_for_a_grid_and_not_again_for_a_redraw():
    from ui.pages.grid_helpers import camera_to_send

    view = {"latitude": 55.0, "longitude": 20.0, "zoom": 6}
    first, key = camera_to_send(None, load=3, view_state=view)
    assert first == view
    again, key_again = camera_to_send(key, load=3, view_state=dict(view))
    assert again is None and key_again == key


def test_the_camera_is_sent_again_for_another_grid_or_a_new_load():
    from ui.pages.grid_helpers import camera_to_send

    view = {"latitude": 55.0, "longitude": 20.0, "zoom": 6}
    _, key = camera_to_send(None, load=3, view_state=view)
    moved, _ = camera_to_send(key, load=3, view_state={**view, "zoom": 7})
    assert moved == {**view, "zoom": 7}
    reloaded, _ = camera_to_send(key, load=4, view_state=view)
    assert reloaded == view


def _parent_of(tag, wanted: str, parent=None):
    """The tag that holds the element with id ``wanted``, in a tree of htmltools tags."""
    if getattr(tag, "attrs", {}).get("id") == wanted:
        return parent
    for child in getattr(tag, "children", []):
        found = _parent_of(child, wanted, tag)
        if found is not None:
            return found
    return None


def test_the_class_controls_cost_no_room_on_a_map_that_does_not_show_them():
    """The card lays its children out in a column with a gap between them, so an output that
    renders nothing still costs a gap: every model's Domain page grew by 16 px (the visual
    gate saw it). The class controls therefore share one child of the card with the NetCDF
    controls, which they belong to."""
    from ui.pages.grid import grid_ui

    page = grid_ui()
    holder = _parent_of(page, "overlay_class_controls")
    assert holder is not None
    assert holder is _parent_of(page, "overlay_nc_controls")
    assert "card-body" not in str(holder.attrs.get("class", ""))
    ids = [c.attrs.get("id") for c in holder.children if hasattr(c, "attrs")]
    assert ids == ["overlay_nc_controls", "overlay_class_controls"]


# ---------------------------------------------------------------------------------------------
# Review round: the date line written two ways, the camera key, the camera's own message
# ---------------------------------------------------------------------------------------------


def test_a_cell_on_the_date_line_is_in_view_whichever_way_its_longitude_is_written():
    lat = np.zeros((1, 2))
    lon = np.array([[180.0, -180.0]])  # one meridian, written both ways
    reaching_it_from_the_west = {"sw": [170.0, -1.0], "ne": [180.0, 1.0]}
    starting_at_it = {"sw": [-180.0, -1.0], "ne": [-170.0, 1.0]}
    assert grid_overlays.cells_in_view(lat, lon, reaching_it_from_the_west).all()
    assert grid_overlays.cells_in_view(lat, lon, starting_at_it).all()
    assert grid_overlays.cells_in_view(lat, lon, {"sw": [170.0, -1.0], "ne": [-170.0, 1.0]}).all()
    short_of_it = {"sw": [170.0, -1.0], "ne": [179.0, 1.0]}
    assert not grid_overlays.cells_in_view(lat, lon, short_of_it).any()


def test_the_camera_is_sent_again_when_the_grids_corners_change_and_its_view_does_not():
    from ui.pages.grid_helpers import camera_to_send
    from ui.pages.grid_map_layers import grid_view_state

    before, after = (60.0, 10.0, 50.0, 30.0), (59.0, 10.0, 51.0, 30.0)
    view = grid_view_state(*before)
    assert grid_view_state(*after) == view, "the case: other corners, the same centre and zoom"
    _, key = camera_to_send(None, 1, view, frame=before)
    send, key_after = camera_to_send(key, 1, view, frame=after)
    assert send == view and key_after != key
    send, _ = camera_to_send(key_after, 1, view, frame=after)
    assert send is None


class _Session:
    """What the map widget asks of a session to send an update."""

    def __init__(self) -> None:
        self.messages: list[tuple[str, dict]] = []
        self.routes: dict = {}

    async def send_custom_message(self, name: str, message: dict) -> None:
        self.messages.append((name, message))

    def dynamic_route(self, name: str, handler) -> str:
        self.routes[name] = handler
        return f"session/s/dynamic_route/{name}?w="


def _fetched(session: _Session) -> dict:
    """What the browser gets when it fetches the payload a large update points at."""
    import json

    (handler,) = session.routes.values()
    return json.loads(handler(None).body)


async def test_the_camera_reaches_the_map_when_a_large_update_is_replaced_before_it_is_fetched():
    """A large update is a pointer the browser fetches, and the widget serves the LATEST payload
    there. A redraw sent before the first fetch replaces it: a camera inside it would be lost."""
    from shiny_deckgl import MapWidget

    from ui.pages.grid_helpers import send_map_update

    widget, session = MapWidget("grid_map"), _Session()
    widget.http_transport_threshold = 0  # every update takes the path of a large one
    view = {"longitude": 20.0, "latitude": 55.0, "zoom": 5.0}
    await send_map_update(widget, session, layers=[{"id": "a"}], widgets=[], camera=view)
    await send_map_update(widget, session, layers=[{"id": "b"}], widgets=[], camera=None)

    # the browser now fetches twice and gets the second payload both times
    assert [lyr["id"] for lyr in _fetched(session)["layers"]] == ["b"]
    assert "viewState" not in _fetched(session)
    cameras = [m for name, m in session.messages if name == "deck_fly_to"]
    assert len(cameras) == 1, "the camera has a message of its own, once"
    assert {k: cameras[0]["viewState"][k] for k in view} == view
    assert cameras[0]["duration"] == 800
    assert [name for name, _ in session.messages] == ["deck_fly_to", "deck_update", "deck_update"]


async def test_a_redraw_sends_layers_and_no_camera():
    from shiny_deckgl import MapWidget

    from ui.pages.grid_helpers import send_map_update

    widget, session = MapWidget("grid_map"), _Session()
    await send_map_update(widget, session, layers=[{"id": "a"}], widgets=[], camera=None)
    assert [name for name, _ in session.messages] == ["deck_update"]
    assert "viewState" not in session.messages[0][1]


# ---------------------------------------------------------------------------------------------
# Review round: an update that fails (the camera sent, the classes asked for)
# ---------------------------------------------------------------------------------------------

_VIEW = {"longitude": 20.0, "latitude": 55.0, "zoom": 5.0}


class _Widget:
    """A map widget whose layers' update fails, and whose camera message may fail too."""

    def __init__(self, camera_fails: bool = False) -> None:
        self.camera_fails = camera_fails
        self.calls: list[str] = []

    async def fly_to(self, session, *args, **kwargs) -> None:
        if self.camera_fails:
            raise ConnectionError("the camera's message did not go out")
        self.calls.append("camera")

    async def update(self, session, **kwargs) -> None:
        self.calls.append("layers")
        raise RuntimeError("the layers' update failed")


async def test_a_camera_that_went_out_is_remembered_when_the_layers_update_fails():
    """The camera has a message of its own, sent before the layers. When the layers' update then
    fails, the camera has reached the map all the same: remembered only after the whole update, it
    would be sent again with the next redraw and take the reader out of where they zoomed to."""
    from ui.pages.grid_helpers import send_map_update

    widget = _Widget()
    with pytest.raises(RuntimeError):
        await send_map_update(
            widget,
            _Session(),
            layers=[],
            widgets=[],
            camera=_VIEW,
            on_camera_sent=lambda: widget.calls.append("remembered"),
        )
    assert widget.calls == ["camera", "remembered", "layers"]


async def test_a_camera_that_did_not_go_out_is_not_remembered():
    from ui.pages.grid_helpers import send_map_update

    widget = _Widget(camera_fails=True)
    with pytest.raises(ConnectionError):
        await send_map_update(
            widget,
            _Session(),
            layers=[],
            widgets=[],
            camera=_VIEW,
            on_camera_sent=lambda: widget.calls.append("remembered"),
        )
    assert widget.calls == []


async def test_no_camera_is_remembered_when_none_is_sent():
    from ui.pages.grid_helpers import send_map_update

    widget = _Widget()
    with pytest.raises(RuntimeError):
        await send_map_update(
            widget,
            _Session(),
            layers=[],
            widgets=[],
            camera=None,
            on_camera_sent=lambda: widget.calls.append("remembered"),
        )
    assert widget.calls == ["layers"]


def _map_effect(source: str):
    import ast

    (effect,) = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "update_grid_map"
    ]
    return effect


def camera_memory_in_the_map_effect(source: str) -> tuple[int, int]:
    """(the statements of the map effect that remember the camera, those of them inside the hook
    the map update is sent with), read off the page's source."""
    import ast

    effect = _map_effect(source)
    (send,) = [c for c in ast.walk(effect) if _is_plain_call(c) and c.func.id == "send_map_update"]
    hook = {k.arg: k.value for k in send.keywords}.get("on_camera_sent")
    assert isinstance(hook, ast.Name), "the map update is sent with a hook for the camera"
    (hook_def,) = [
        n for n in ast.walk(effect) if isinstance(n, ast.FunctionDef) and n.name == hook.id
    ]

    def remembering(node) -> list:
        return [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Subscript)
                and isinstance(t.value, ast.Name)
                and t.value.id == "_camera_sent"
                for t in n.targets
            )
        ]

    return len(remembering(effect)), len(remembering(hook_def))


def test_the_map_effect_remembers_the_camera_once_its_message_is_sent():
    """The map effect remembers the camera in the hook ``send_map_update`` calls when the camera's
    message is out, and nowhere else: read off the source, since only an update that fails
    tells the two apart."""
    from pathlib import Path

    source = (Path(__file__).parent.parent / "ui" / "pages" / "grid.py").read_text()
    everywhere, in_the_hook = camera_memory_in_the_map_effect(source)
    assert in_the_hook >= 1
    assert everywhere == in_the_hook


def test_the_note_and_the_whole_map_button_say_which_classes_the_map_got():
    """The note under the class buttons and the whole-map button describe the classes the map
    GOT. An update that fails leaves the browser with the map it had (the page shows a warning):
    a note that followed the press would describe a map the reader does not see, and a whole-map
    button disabled by the press could not be pressed again."""
    from ui.pages.grid_classes import (
        WHOLE_MAP_NOTE,
        WHOLE_MAP_PENDING_NOTE,
        class_controls_state,
    )

    # The whole map's classes are on the map: said so, and the button has nothing left to do
    assert class_controls_state(None, None, whole_map_pending=False) == (WHOLE_MAP_NOTE, True)
    # Asked for, and not on the map yet (or the update failed): not claimed, and pressable again
    for in_use in (None, True, False):
        note, disabled = class_controls_state(None, in_use, whole_map_pending=True)
        assert (note, disabled) == (WHOLE_MAP_PENDING_NOTE, False)
    assert "Even share" not in WHOLE_MAP_PENDING_NOTE
    assert "not got them yet" in WHOLE_MAP_PENDING_NOTE
    assert "press the button again" in WHOLE_MAP_PENDING_NOTE

    # A view asked for: the whole-map button takes the reader back, whatever the map has yet
    corners = (20.0, 54.0, 22.0, 56.0)  # west, south, east, north
    where = "54.00 to 56.00 N, 20.00 to 22.00 E"
    for in_use in (None, True, False):
        for pending in (False, True):
            note, disabled = class_controls_state(corners, in_use, whole_map_pending=pending)
            assert not disabled and where in note
    assert class_controls_state(corners, None, False)[0].startswith("Working out the classes")
    assert class_controls_state(corners, True, False)[0].startswith("Equal steps between")
    assert "holds no cell" in class_controls_state(corners, False, False)[0]


def note_state_setter_calls(source: str, setter: str) -> tuple[list[str], list[str]]:
    """(where the map effect calls ``setter`` outside the statements that follow the map update,
    the calls made in those statements), read off the page's source."""
    import ast

    owner, method = setter.split(".")
    effect = _map_effect(source)
    sends = [
        (tried, n)
        for tried in ast.walk(effect)
        if isinstance(tried, ast.Try)
        for n, stmt in enumerate(tried.body)
        if "send_map_update" in {c.func.id for c in ast.walk(stmt) if _is_plain_call(c)}
    ]
    assert len(sends) == 1, "the map effect sends the map one update"
    tried, at = sends[0]
    after = tried.body[at + 1 :]
    after_nodes = {id(node) for stmt in after for node in ast.walk(stmt)}
    elsewhere = [
        f"line {call.lineno}"
        for call in ast.walk(effect)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and (call.func.value.id, call.func.attr) == (owner, method)
        and id(call) not in after_nodes
    ]
    return elsewhere, sorted(_calls(after))


def _function(source: str, name: str):
    import ast

    (found,) = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name
    ]
    return found


def test_a_press_of_the_whole_map_button_redraws_the_map_and_counts_only_once_the_map_got_it():
    """Pressed again after an update that failed, the whole-map button must redraw the map: the
    view asked for is already the whole map then, and setting it to None again changes nothing
    (a reactive value ignores a value that ``is`` the one it holds). So the presses are counted,
    the map effect reads the count beside the view (before it asks whether the time step drew a
    cell), and it says how many presses the map has answered only once the update went out.
    Read off the source: only a browser whose update fails would show it."""
    import ast
    from pathlib import Path

    def calls_of(node, owner: str, method: str) -> list[ast.Call]:
        return [
            c
            for c in ast.walk(node)
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Attribute)
            and isinstance(c.func.value, ast.Name)
            and (c.func.value.id, c.func.attr) == (owner, method)
        ]

    source = (Path(__file__).parent.parent / "ui" / "pages" / "grid.py").read_text()
    # A press must change the count: the count read at the press, plus a number other than 0
    (counted,) = calls_of(
        _function(source, "_take_classes_from_whole_map"), "_whole_map_asked", "set"
    )
    (new_count,) = counted.args
    assert isinstance(new_count, ast.BinOp) and isinstance(new_count.op, ast.Add)
    sides = [new_count.left, new_count.right]
    read = [s for s in sides if calls_of(s, "_whole_map_asked", "get") == [s]]
    step = [s for s in sides if isinstance(s, ast.Constant) and s.value not in (0, None)]
    assert len(read) == 1 and len(step) == 1 and isinstance(step[0].value, int)

    before, inside = view_reads_and_the_drawing_branch(source)
    assert "_whole_map_asked.get" in before
    assert not {"_whole_map_asked.get", "_whole_map_got.set"} & inside

    elsewhere, after_the_update = note_state_setter_calls(source, "_whole_map_got.set")
    assert elsewhere == []
    assert "_whole_map_got.set" in after_the_update

    renderer = _function(source, "overlay_class_controls")
    assert {"_whole_map_asked.get", "_whole_map_got.get"} <= _calls([renderer])
    plain = {c.func.id for c in ast.walk(renderer) if _is_plain_call(c)}
    assert "class_controls_state" in plain, "the note and the button come from one rule"
    # ... and the whole-map button is disabled by what that rule says, not by the view asked for
    (state_names,) = [
        {e.id for e in node.targets[0].elts if isinstance(e, ast.Name)}
        for node in ast.walk(renderer)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Tuple)
        and _is_plain_call(node.value)
        and node.value.func.id == "class_controls_state"
    ]
    (button,) = [
        c
        for c in ast.walk(renderer)
        if isinstance(c, ast.Call)
        and c.args
        and isinstance(c.args[0], ast.Constant)
        and c.args[0].value == "nc_classes_whole_map"
    ]
    disabled = {k.arg: k.value for k in button.keywords}["disabled"]
    assert isinstance(disabled, ast.Name) and disabled.id in state_names


def _calls(nodes) -> set[str]:
    """The ``name.method`` calls made anywhere under these syntax nodes."""
    import ast

    return {
        f"{call.func.value.id}.{call.func.attr}"
        for node in nodes
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
    }


def view_reads_and_the_drawing_branch(source: str) -> tuple[set[str], set[str]]:
    """(calls made before the map effect asks whether the time step drew a cell, calls made
    inside that branch), read off the page's source."""
    import ast

    tree = ast.parse(source)
    branches = [
        (body, node)
        for parent in ast.walk(tree)
        for body in (getattr(parent, "body", None), getattr(parent, "orelse", None))
        if isinstance(body, list)
        for node in body
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "cells"
    ]
    assert len(branches) == 1, "one place asks whether the NetCDF time step drew a cell"
    body, branch = branches[0]
    return _calls(body[: body.index(branch)]), _calls([branch])


def test_the_class_buttons_are_answered_on_a_time_step_that_draws_no_cell():
    """A time step may hold no value at all, and then draws no cell. The map effect must have
    read the view the reader chose, and said whether it gave classes, before it asks whether a
    cell was drawn: a read inside that branch is no dependency on such a time step, the press
    of a button redraws nothing, and the note under the buttons says "Working out" for ever.

    Read off the source: only a file with an empty time step, in a browser, would show it."""
    from pathlib import Path

    source = (Path(__file__).parent.parent / "ui" / "pages" / "grid.py").read_text()
    before, inside = view_reads_and_the_drawing_branch(source)
    assert "_classes_view.get" in before
    assert not {"_classes_view.get", "_view_in_use.set"} & inside


def note_state_calls_around_the_map_update(source: str) -> tuple[list[str], list[str]]:
    """In the map effect: (where ``_view_in_use.set`` is called outside the statements that
    follow the map update, the calls made in the statements that follow it)."""
    return note_state_setter_calls(source, "_view_in_use.set")


def _is_plain_call(node) -> bool:
    import ast

    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name)


def test_the_note_says_which_classes_the_map_got_only_once_the_map_got_them():
    """The note under the buttons says whether the map shows the view's classes. Said before the
    update is sent, it would say so of a map that never got them when the update fails (the page
    then shows a warning and the browser keeps the map it had)."""
    from pathlib import Path

    source = (Path(__file__).parent.parent / "ui" / "pages" / "grid.py").read_text()
    elsewhere, after_the_update = note_state_calls_around_the_map_update(source)
    assert elsewhere == []
    assert "_view_in_use.set" in after_the_update


def test_classes_for_views_do_not_push_the_whole_maps_classes_out_of_the_cache(pocket_file):
    """Every view a reader takes is another cache entry, and working out a map's classes reads
    every time step of its file. Views kept in the whole maps' cache would push those out, and
    the next redraw of a reader who never pressed the button would read the file again."""
    path, lat, lon, _frames = pocket_file
    grid_overlays._nc_overlay_classes.cache_clear()
    whole_map = grid_overlays.nc_overlay_classes(path, "field")
    read = grid_overlays._nc_overlay_classes.cache_info().misses
    size = grid_overlays._nc_overlay_classes.cache_info().maxsize
    views = []
    for n in range(size + 8):  # more views than the cache holds entries
        bounds = {"sw": [float(lon[0]), float(lat[-1])], "ne": [float(lon[4 + n]), float(lat[0])]}
        views.append(grid_overlays.nc_overlay_view_classes(path, "field", bounds))
    assert all(views) and views[0] != views[-1], "the views gave classes, and not all the same"
    assert grid_overlays.nc_overlay_classes(path, "field") == whole_map
    assert grid_overlays._nc_overlay_classes.cache_info().misses == read


# ---------------------------------------------------------------------------------------------
# Review round: what the whole map's classes share out
# ---------------------------------------------------------------------------------------------


def test_the_whole_map_wording_says_the_classes_share_out_values_not_cells():
    """The whole map's classes share out its DISTINCT values: a value many cells hold counts
    once, so the classes may hold very different numbers of cells. The button and the note
    said "Equal counts" and "about as many cells", which a background level held by most of
    the map makes false."""
    from pathlib import Path

    from ui.pages.grid_classes import WHOLE_MAP_BUTTON, WHOLE_MAP_NOTE

    values = np.array([0.0] * 900 + list(range(1, 15)), dtype=float)
    classes = value_classes(values)
    idx, _ = classed(values, classes)
    cells = np.bincount(idx, minlength=len(classes))
    distinct = [np.unique(values[idx == k]).size for k in range(len(classes))]
    assert max(distinct) - min(distinct) <= 1  # what the wording may say
    assert cells.max() > 100 * cells.min()  # what it must not say

    wording = f"{WHOLE_MAP_BUTTON} {WHOLE_MAP_NOTE}"
    assert "Equal counts" not in wording
    assert "as many cells" not in wording
    assert "different values" in WHOLE_MAP_NOTE
    assert "counts once" in WHOLE_MAP_NOTE

    # The page takes its button's label from here, and its note from class_controls_state, which
    # gives WHOLE_MAP_NOTE for the whole map (test_the_note_and_the_whole_map_button_say_...)
    source = (Path(__file__).parent.parent / "ui" / "pages" / "grid.py").read_text()
    assert "WHOLE_MAP_BUTTON" in source and "class_controls_state" in source
    assert "Equal counts" not in source


def test_the_whole_map_note_says_the_values_are_shared_out_over_all_time_steps():
    """The whole map's classes are cut over every time step (``_classes_of``), so that a colour
    means the same values on every step. The reader sees one step, whose values may fall in a
    few of the classes only (on the EEC plankton's first step, in January, the dinoflagellates
    use four of the seven colours and the diatoms two): the even share holds over all the steps,
    and the note must say so."""
    from ui.pages.grid_classes import WHOLE_MAP_NOTE

    steps = np.array([np.arange(0.0, 7.0), np.arange(7.0, 14.0)])  # two steps, (step, cell)
    classes = value_classes(steps)
    idx, _ = classed(steps.ravel(), classes)
    over_all = [np.unique(steps.ravel()[idx == k]).size for k in range(len(classes))]
    assert max(over_all) - min(over_all) <= 1
    first, _ = classed(steps[0], classes)
    on_one = [np.unique(steps[0][first == k]).size for k in range(len(classes))]
    assert min(on_one) == 0  # one step leaves some colours unused

    assert "all its time steps" in WHOLE_MAP_NOTE
