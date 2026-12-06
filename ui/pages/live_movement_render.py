"""deck.gl layer builders for the live movement view.

A new module rather than an addition to ui/pages/grid_helpers.py: that file is
Plotly/config-page-scoped (~1254 LOC) and builds Plotly figures, not deck.gl layers. The
only in-repo deck.gl layer code is inline at ui/pages/spatial_results.py:570-598 — this
module follows that convention (positional id, camelCase props, "@@=d.field" accessors,
row-dict data).
"""

from __future__ import annotations

import numpy as np
from shiny_deckgl import (  # type: ignore[import-untyped]
    PALETTE_THERMAL,
    color_range,
    compass_widget,
    fullscreen_widget,
    heatmap_layer,
    scale_widget,
    scatterplot_layer,
    zoom_widget,
)
from shiny_deckgl.widgets import layer_legend_widget  # type: ignore[import-untyped]

from osmose.live_movement import STAGE_LABELS, MovementSnapshot
from ui.pages.grid_helpers import reset_view_widget_for

# deck.gl reconciles layers by id and cannot swap a layer's CLASS under a stable id
# (HeatmapLayer -> ScatterplotLayer on the same id crashes: "shaderInputs" undefined -> blank
# map). The heatmap and dots representations therefore use distinct ids; the render effect does
# a full update (which removes the other id's layer) when the active id changes (run.py).
_HEATMAP_ID = "live_movement_heatmap"
_DOTS_ID = "live_movement_dots"

# Deterministic categorical RGBA palette (NOT shiny_deckgl.SPECIES_COLORS — that is a
# 3-entry seal palette unusable for fish).
_SPECIES_PALETTE: list[list[int]] = [
    [31, 119, 180, 200],
    [255, 127, 14, 200],
    [44, 160, 44, 200],
    [214, 39, 40, 200],
    [148, 103, 189, 200],
    [140, 86, 75, 200],
    [227, 119, 194, 200],
    [127, 127, 127, 200],
    [188, 189, 34, 200],
    [23, 190, 207, 200],
]


def species_color(sp_id: int) -> list[int]:
    """Deterministic RGBA for a species index (cycles the palette)."""
    return list(_SPECIES_PALETTE[int(sp_id) % len(_SPECIES_PALETTE)])


def _filter_mask(
    snap: MovementSnapshot, species_filter: str | None, stage_filter: int | None = None
) -> np.ndarray:
    if species_filter is None:
        sp_mask = np.ones(snap.sp_id.size, dtype=bool)
    else:
        try:
            target = snap.species.index(species_filter)  # name -> sp_id (species in sp_id order)
        except ValueError:
            sp_mask = np.zeros(snap.sp_id.size, dtype=bool)
        else:
            sp_mask = snap.sp_id == target
    if stage_filter is None:
        return sp_mask
    return sp_mask & (snap.stage == stage_filter)


def _points_to_rows(
    snap: MovementSnapshot, species_filter: str | None, stage_filter: int | None = None
) -> list[dict]:
    """Base rows: position + weight + fill. Heatmap ignores fill (one builder, both modes)."""
    m = _filter_mask(snap, species_filter, stage_filter)
    sp_id, lon, lat, bm = snap.sp_id[m], snap.lon[m], snap.lat[m], snap.biomass[m]
    return [
        {"position": [float(lo), float(la)], "weight": float(b), "fill": species_color(s)}
        for s, lo, la, b in zip(sp_id, lon, lat, bm)
    ]


def heatmap_layer_from_points(
    snap: MovementSnapshot, species_filter: str | None, stage_filter: int | None = None
) -> dict:
    """Native deck.gl HeatmapLayer weighted by biomass, from un-jittered cell centers."""
    return heatmap_layer(
        _HEATMAP_ID,
        data=_points_to_rows(snap, species_filter, stage_filter),
        getPosition="@@=d.position",
        getWeight="@@=d.weight",
        colorRange=color_range(palette=PALETTE_THERMAL),
    )


def dots_layer_from_points(
    snap: MovementSnapshot, species_filter: str | None, stage_filter: int | None = None
) -> dict:
    """ScatterplotLayer: one dot per school, colored by species, biomass-sized.

    Deterministic per-school in-cell jitter (seeded by row index, no RNG) bounded to ±¼ of
    the grid cell spacing carried in the snapshot (``lon_step``/``lat_step``) — so
    overlapping schools in one cell spread out even when every school is in the same cell
    (a per-occupied-coord estimate would collapse to 0 there). ``*_step == 0`` (a 1-cell
    grid) → no jitter; ``radiusMinPixels`` still separates dots visually.
    """
    m = _filter_mask(snap, species_filter, stage_filter)
    sp_id, lon, lat, bm = snap.sp_id[m], snap.lon[m], snap.lat[m], snap.biomass[m]
    jx = snap.lon_step * 0.25
    jy = snap.lat_step * 0.25
    bmax = float(bm.max()) if bm.size and bm.max() > 0 else 1.0
    rows = []
    for i, (s, lo, la, b) in enumerate(zip(sp_id, lon, lat, bm)):
        # Deterministic offset in (-1, 1) from the row index (no RNG, reproducible).
        # Modulo by primes > dot_cap (5000) so every school in a frame gets a distinct
        # offset (a mod-1000 period would repeat once dot_cap exceeds 1000).
        ox = ((i * 2654435761) % 10007 / 5003.5 - 1.0) * jx
        oy = ((i * 40503) % 9973 / 4986.5 - 1.0) * jy
        rows.append(
            {
                "position": [float(lo) + ox, float(la) + oy],
                "fill": species_color(s),
                "radius": 3.0 + 12.0 * float(np.sqrt(max(b, 0.0) / bmax)),
            }
        )
    return scatterplot_layer(
        _DOTS_ID,
        data=rows,
        getPosition="@@=d.position",
        getFillColor="@@=d.fill",
        getRadius="@@=d.radius",
        radiusUnits="pixels",
        radiusMinPixels=2,
        pickable=True,
    )


def choose_live_layer(
    snap: MovementSnapshot,
    species_filter: str | None,
    mode: str,
    *,
    dots_max: int = 1500,
    stage_filter: int | None = None,
) -> tuple[dict, str | None]:
    """Pick the live layer, returning (layer, note).

    Dots (per-point ScatterplotLayer) only when the FILTERED point count <= dots_max;
    above that, fall back to the aggregated heatmap, because thousands of per-point dots
    streamed every frame over a long run exhaust the browser's WebGL/memory (the diagnosed
    live-stream crash). Heatmap mode is always heatmap.
    """
    if mode == "dots":
        n = int(_filter_mask(snap, species_filter, stage_filter).sum())
        if n > dots_max:
            note = f"Too many schools for dots ({n}) — showing heatmap"
            return heatmap_layer_from_points(snap, species_filter, stage_filter), note
        return dots_layer_from_points(snap, species_filter, stage_filter), None
    return heatmap_layer_from_points(snap, species_filter, stage_filter), None


def live_legend_widget(
    snap: MovementSnapshot,
    species_filter: str | None,
    stage_filter: int | None,
    layer_id: str,
) -> dict:
    """Legend reflecting the displayed features, keyed off the rendered layer id.

    Dots (``layer_id == _DOTS_ID``): one circle swatch per displayed species (filtered to
    ``species_filter`` when set). Heatmap (the >1500 dots fallback included): a single
    biomass-density gradient. Title carries the active species + stage filter.
    """
    stage_label = "All stages" if stage_filter is None else STAGE_LABELS[stage_filter]
    title = f"{species_filter or 'All species'} · {stage_label}"
    if layer_id == _DOTS_ID:
        entries = [
            {"label": name, "color": list(species_color(i)), "shape": "circle"}
            for i, name in enumerate(snap.species)
            if species_filter is None or name == species_filter
        ]
    else:
        entries = [
            {
                "label": "biomass density",
                "shape": "gradient",
                "colors": [list(c) for c in PALETTE_THERMAL],
            }
        ]
    return layer_legend_widget(
        entries=entries, title=title, placement="bottom-right", show_checkbox=False
    )


def live_filters(species_sel: str | None, stage_sel: str | None) -> tuple[str | None, int | None]:
    """The live view's (species, stage) filters from its two dropdowns; "__all__" means none."""
    species = None if species_sel in ("__all__", None) else species_sel
    stage = None if stage_sel in ("__all__", None) else int(stage_sel)
    return species, stage


def live_view_state(snap: MovementSnapshot) -> dict:
    """The camera for a run's live map: the grid's centre at zoom 5."""
    return {
        "latitude": (snap.lat_min + snap.lat_max) / 2,
        "longitude": (snap.lon_min + snap.lon_max) / 2,
        "zoom": 5,
    }


def live_map_widgets(view_state: dict, legend: dict) -> list[dict]:
    """The live map's controls, with a reset button back to ``view_state`` and the legend."""
    return [
        fullscreen_widget(placement="top-left"),
        zoom_widget(placement="top-right"),
        compass_widget(placement="top-right"),
        reset_view_widget_for(view_state),
        scale_widget(placement="bottom-left"),
        legend,
    ]


def live_send_kind(framed: bool, layer_id: str, shown_layer_id: str | None) -> str:
    """Which message carries the next live frame.

    ``"first"``: nothing drawn yet, a full update with the camera. ``"swap"``: the
    representation changed (heatmap <-> dots, distinct layer ids); deck.gl cannot swap a
    layer's class under one id, so a full update without the camera replaces the layer and
    carries the new legend. ``"partial"``: same layer, new data, a partial update.
    """
    if not framed:
        return "first"
    if layer_id != shown_layer_id:
        return "swap"
    return "partial"
