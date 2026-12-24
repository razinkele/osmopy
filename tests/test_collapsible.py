"""Tests for collapsible panel helpers."""

import importlib

import pytest

from ui.components.collapsible import (
    body_collapse_header,
    collapsible_card_header,
    expand_tab,
)


def _to_html(obj):
    """Convert a Shiny UI object to its HTML string."""
    if hasattr(obj, "resolve"):
        return str(obj.resolve())
    return str(obj)


def test_collapsible_card_header_renders():
    """collapsible_card_header returns a card header with collapse button."""
    header = collapsible_card_header("Grid Type", "grid")
    html = _to_html(header)
    assert "Grid Type" in html
    assert "osm-collapse-btn" in html
    assert "togglePanel" in html
    assert "grid" in html


def test_expand_tab_renders():
    """expand_tab returns a div with vertical expand tab."""
    tab = expand_tab("Grid Type", "grid")
    html = _to_html(tab)
    assert "Grid Type" in html
    assert "osm-expand-tab" in html
    assert "expand_grid" in html
    assert "togglePanel" in html
    assert "grid" in html


def test_collapsible_card_header_different_pages():
    """Helper generates unique IDs per page."""
    h1 = _to_html(collapsible_card_header("Forcing", "forcing"))
    h2 = _to_html(collapsible_card_header("Fishing", "fishing"))
    assert "forcing" in h1
    assert "fishing" in h2
    assert "togglePanel" in h1
    assert "togglePanel" in h2


def test_expand_tab_different_pages():
    """expand_tab generates unique IDs per page."""
    t1 = _to_html(expand_tab("Forcing", "forcing"))
    t2 = _to_html(expand_tab("Fishing", "fishing"))
    assert "expand_forcing" in t1
    assert "expand_fishing" in t2


def test_body_collapse_header_renders():
    """body_collapse_header returns a card header with a body-collapse button."""
    header = body_collapse_header("Console Output", "run_console")
    html = _to_html(header)
    assert "Console Output" in html
    assert "osm-collapse-btn" in html
    assert "toggleCardBody" in html
    assert "data-osm-card-toggle" in html
    assert "run_console" in html


def test_body_collapse_header_unique_panel_ids():
    """Each card gets its own panel_id for independent localStorage state."""
    h1 = _to_html(body_collapse_header("Run Configuration", "run_config"))
    h2 = _to_html(body_collapse_header("Live Movement", "run_live_movement"))
    assert 'data-osm-card-toggle="run_config"' in h1
    assert 'data-osm-card-toggle="run_live_movement"' in h2


def test_run_page_uses_body_collapse():
    """The Run page collapses its three cards via body collapse, not the sideways split."""
    from ui.pages import run

    html = str(run.run_ui())
    # Three body-collapse toggles, one per card.
    assert html.count("data-osm-card-toggle") == 3
    for panel_id in ("run_config", "run_console", "run_live_movement"):
        assert panel_id in html, f"Missing body-collapse panel {panel_id}"
    # Sideways split-layout machinery is gone from this page.
    assert "split_run" not in html
    assert "expand_run" not in html


def test_grid_map_has_a_fullscreen_widget():
    """The Domain map offers fullscreen; grid_map_layers.map_widgets builds its controls."""
    from ui.pages.grid_map_layers import map_widgets

    widgets = map_widgets({"latitude": 0.0, "longitude": 0.0, "zoom": 1}, [])
    assert any(w.get("@@widgetClass") == "FullscreenWidget" for w in widgets)


@pytest.mark.parametrize(
    "page_mod,page_id",
    [
        ("ui.pages.setup", "setup"),
        ("ui.pages.grid", "grid"),
        ("ui.pages.forcing", "forcing"),
        ("ui.pages.fishing", "fishing"),
        ("ui.pages.movement", "movement"),
        ("ui.pages.results", "results"),
        ("ui.pages.calibration", "calibration"),
        ("ui.pages.scenarios", "scenarios"),
        ("ui.pages.advanced", "advanced"),
    ],
)
def test_page_has_split_layout(page_mod, page_id):
    """Each page has osm-split-layout wrapper, expand tab, and collapse button."""
    mod = importlib.import_module(page_mod)
    ui_fn = getattr(mod, f"{page_mod.split('.')[-1]}_ui")
    html = str(ui_fn())
    assert f"split_{page_id}" in html, f"Missing split_{page_id} wrapper"
    assert f"expand_{page_id}" in html, f"Missing expand_{page_id} tab"
    assert "osm-collapse-btn" in html, f"Missing collapse button on {page_id}"
