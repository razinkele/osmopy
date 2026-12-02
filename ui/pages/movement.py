"""Movement / spatial distribution page.

The first page built as a Shiny module (UI analysis H4): its inputs live in the ``movement``
namespace (``movement-n_maps``, ``movement-movement_initialage_map0``, ...), so an input id here
cannot collide with one on another page, the way duplicate schema-form ids once silently bound a
single input (commit ca4a04c). Inside the module, ``input`` and ``ui.input_*`` resolve ids in the
namespace by themselves, so ``render_field``, ``sync_inputs`` and ``state.mark_rendered`` need no
change.
"""

from shiny import module, reactive, render, ui

from osmose.schema.movement import MOVEMENT_FIELDS
from ui.components.collapsible import collapsible_card_header, expand_tab
from ui.components.param_form import render_field
from ui.pages._helpers import count_map_entries, parse_nspecies
from ui.state import AppState, sync_inputs

MOVEMENT_GLOBAL_KEYS: list[str] = [f.key_pattern for f in MOVEMENT_FIELDS if not f.indexed]


MODULE_ID = "movement"


@module.ui
def _movement_module_ui():
    return ui.div(
        expand_tab("Movement Settings", "movement"),
        ui.layout_columns(
            ui.card(
                collapsible_card_header("Movement Settings", "movement"),
                ui.output_ui("movement_global_fields"),
                ui.hr(),
                ui.h5("Per-Species Distribution Method"),
                ui.output_ui("species_movement_panels"),
            ),
            ui.card(
                ui.card_header("Distribution Maps"),
                ui.input_numeric("n_maps", "Number of distribution maps", value=1, min=0, max=50),
                ui.output_ui("map_panels"),
            ),
            col_widths=[5, 7],
        ),
        class_="osm-split-layout",
        id="split_movement",
    )


def movement_ui():
    """The Movement page, in the ``movement`` namespace."""
    return _movement_module_ui(MODULE_ID)


def movement_server(input, output, session, state: AppState):
    """Start the Movement page's module (the app-level ``input``/``output``/``session`` are not
    used: the module gets its own namespaced ones)."""
    _movement_module_server(MODULE_ID, state)


@module.server
def _movement_module_server(input, output, session, state: AppState):
    global_fields = [f for f in MOVEMENT_FIELDS if not f.indexed]

    @render.ui
    def movement_global_fields():
        state.load_trigger.get()
        with reactive.isolate():
            cfg = state.config.get()
        gen_input = state.mark_rendered("movement.global")
        content = ui.div(*[render_field(f, config=cfg) for f in global_fields if not f.advanced])
        return ui.TagList(gen_input, content)  # see mark_rendered

    @render.ui
    def species_movement_panels():
        state.load_trigger.get()
        per_species = [f for f in MOVEMENT_FIELDS if f.indexed and "map" not in f.key_pattern]
        with reactive.isolate():
            cfg = state.config.get()
            n_species = parse_nspecies(cfg, default=3)
        panels = []
        for i in range(n_species):
            panels.extend([render_field(f, species_idx=i, config=cfg) for f in per_species])
        gen_input = state.mark_rendered("movement.species")
        content = ui.div(*panels)
        return ui.TagList(gen_input, content)  # see mark_rendered

    @render.ui
    def map_panels():
        state.load_trigger.get()
        n = input.n_maps()
        with reactive.isolate():
            cfg = state.config.get()
        map_fields = [f for f in MOVEMENT_FIELDS if f.indexed and "map" in f.key_pattern]
        panels = []
        for i in range(n):
            card = ui.card(
                ui.card_header(f"Map {i}"),
                *[render_field(f, species_idx=i, config=cfg) for f in map_fields],
            )
            panels.append(card)
        gen_input = state.mark_rendered("movement.maps")
        content = ui.div(*panels)
        return ui.TagList(gen_input, content)  # see mark_rendered

    @reactive.effect
    def sync_movement_inputs():
        sync_inputs(input, state, MOVEMENT_GLOBAL_KEYS, rendered="movement.global")

    @reactive.effect
    def sync_species_movement_inputs():
        per_species = [f for f in MOVEMENT_FIELDS if f.indexed and "map" not in f.key_pattern]
        with reactive.isolate():
            n_species = parse_nspecies(state.config.get(), default=3)
        all_keys = []
        for i in range(n_species):
            all_keys.extend(f.resolve_key(i) for f in per_species)
        sync_inputs(input, state, all_keys, rendered="movement.species")

    @reactive.effect
    def sync_map_inputs():
        n = input.n_maps()
        map_fields = [f for f in MOVEMENT_FIELDS if f.indexed and "map" in f.key_pattern]
        all_keys = []
        for i in range(n):
            all_keys.extend(f.resolve_key(i) for f in map_fields)
        sync_inputs(input, state, all_keys, rendered="movement.maps")

    @reactive.effect
    def sync_n_maps_from_config():
        state.load_trigger.get()
        with reactive.isolate():
            cfg = state.config.get()
        count = count_map_entries(cfg)
        if count > 0:
            ui.update_numeric("n_maps", value=count)
