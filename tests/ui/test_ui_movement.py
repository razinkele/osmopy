"""Tests for pure helpers used by ui/pages/movement.py."""

from ui.pages._helpers import count_map_entries


def test_count_map_entries_one_map():
    cfg = {"movement.file.map0": "map0.csv"}
    assert count_map_entries(cfg) == 1


def test_count_map_entries_multiple():
    cfg = {
        "movement.file.map0": "map0.csv",
        "movement.file.map1": "map1.csv",
        "movement.file.map3": "map3.csv",
    }
    assert count_map_entries(cfg) == 3


def test_count_map_entries_excludes_null():
    cfg = {"movement.file.map0": "null", "movement.file.map1": "real.csv"}
    assert count_map_entries(cfg) == 1


def test_count_map_entries_excludes_empty():
    cfg = {"movement.file.map0": "", "movement.file.map1": "real.csv"}
    assert count_map_entries(cfg) == 1


def test_count_map_entries_empty_config():
    assert count_map_entries({}) == 0


def test_movement_page_inputs_are_namespaced():
    """H4: the Movement page is a Shiny module, so its static inputs carry the ``movement-``
    prefix and cannot collide with another page's ids."""
    from ui.pages.movement import movement_ui

    html = str(movement_ui())
    assert 'id="movement-n_maps"' in html
    assert 'id="movement-map_panels"' in html
    assert 'id="n_maps"' not in html
