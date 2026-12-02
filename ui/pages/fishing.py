"""Fishing configuration page.

A Shiny module (UI analysis H4, after Movement): its inputs live in the ``fishing`` namespace
(``fishing-n_fisheries``, ``fishing-fisheries_name_fsh0``, ...), so they cannot collide with
another page's ids. ``render_field``, ``sync_inputs``, ``state.mark_rendered`` and
``ui.update_numeric`` resolve the namespace by themselves inside the module.
"""

from shiny import module, reactive, render, ui

from osmose.schema.fishing import FISHING_FIELDS
from ui.components.collapsible import collapsible_card_header, expand_tab
from ui.components.param_form import render_field
from ui.pages._helpers import collect_resolved_keys
from ui.state import AppState, sync_inputs

FISHING_GLOBAL_KEYS: list[str] = [f.key_pattern for f in FISHING_FIELDS if not f.indexed]


#: Upper bound on fishery panels, shared by the input box and every server-side use of the count:
#: a loaded config cannot make the page render (or sync) more than this.
MAX_FISHERIES = 20


def count_fisheries(cfg: dict[str, str]) -> int:
    """Number of fisheries in a config, in ``[0, MAX_FISHERIES]``: ``simulation.nfisheries``,
    else the highest named fishery index + 1. Non-finite or negative values count as 0."""
    import math

    raw = cfg.get("simulation.nfisheries", "")
    if raw:
        try:
            v = float(raw)
        except ValueError:
            v = math.nan
        if math.isfinite(v):
            return min(max(int(v), 0), MAX_FISHERIES)
        return 0
    idx = [
        int(k.rsplit("fsh", 1)[1])
        for k in cfg
        if k.startswith("fisheries.name.fsh") and k.rsplit("fsh", 1)[1].isdigit()
    ]
    return min(max(idx) + 1, MAX_FISHERIES) if idx else 0


MODULE_ID = "fishing"


@module.ui
def _fishing_module_ui():
    return ui.div(
        expand_tab("Fisheries Module", "fishing"),
        ui.layout_columns(
            ui.card(
                collapsible_card_header("Fisheries Module", "fishing"),
                ui.output_ui("fishing_global_fields"),
                ui.hr(),
                ui.input_numeric(
                    "n_fisheries", "Number of fisheries", value=1, min=0, max=MAX_FISHERIES
                ),
                ui.output_ui("fishery_panels"),
            ),
            ui.card(
                ui.card_header("Marine Protected Areas"),
                ui.input_numeric("n_mpas", "Number of MPAs", value=0, min=0, max=10),
                ui.output_ui("mpa_panels"),
            ),
            col_widths=[8, 4],
        ),
        class_="osm-split-layout",
        id="split_fishing",
    )


def fishing_ui():
    """The Fishing page, in the ``fishing`` namespace."""
    return _fishing_module_ui(MODULE_ID)


def fishing_server(input, output, session, state: AppState):
    """Start the Fishing page's module (it gets its own namespaced input/output/session)."""
    _fishing_module_server(MODULE_ID, state)


@module.server
def _fishing_module_server(input, output, session, state: AppState):
    global_fields = [f for f in FISHING_FIELDS if not f.indexed]

    @render.ui
    def fishing_global_fields():
        state.load_trigger.get()
        with reactive.isolate():
            cfg = state.config.get()
        gen_input = state.mark_rendered("fishing.global")
        content = ui.div(*[render_field(f, config=cfg) for f in global_fields])
        return ui.TagList(gen_input, content)  # see mark_rendered

    @render.ui
    def fishery_panels():
        state.load_trigger.get()
        n = min(max(int(input.n_fisheries() or 0), 0), MAX_FISHERIES)
        with reactive.isolate():
            cfg = state.config.get()
        fishery_fields = [f for f in FISHING_FIELDS if f.indexed and "fsh" in f.key_pattern]
        panels = []
        for i in range(n):
            card = ui.card(
                ui.card_header(f"Fishery {i}"),
                *[render_field(f, species_idx=i, config=cfg) for f in fishery_fields],
            )
            panels.append(card)
        gen_input = state.mark_rendered("fishing.fisheries")
        content = ui.div(*panels)
        return ui.TagList(gen_input, content)  # see mark_rendered

    @render.ui
    def mpa_panels():
        state.load_trigger.get()
        n = input.n_mpas()
        with reactive.isolate():
            cfg = state.config.get()
        mpa_fields = [f for f in FISHING_FIELDS if f.indexed and "mpa" in f.key_pattern]
        panels = []
        for i in range(n):
            card = ui.card(
                ui.card_header(f"MPA {i}"),
                *[render_field(f, species_idx=i, config=cfg) for f in mpa_fields],
            )
            panels.append(card)
        gen_input = state.mark_rendered("fishing.mpas")
        content = ui.div(*panels)
        return ui.TagList(gen_input, content)  # see mark_rendered

    @reactive.effect
    def sync_fishing_inputs():
        sync_inputs(input, state, FISHING_GLOBAL_KEYS, rendered="fishing.global")

    @reactive.effect
    def sync_n_fisheries_from_config():
        """Show one panel per fishery of the loaded config (the box used to stay at 1, hiding
        every fishery but the first)."""
        state.load_trigger.get()
        with reactive.isolate():
            cfg = state.config.get()
        count = count_fisheries(cfg)
        if count > 0:
            ui.update_numeric("n_fisheries", value=count)

    @reactive.effect
    def sync_fishery_inputs():
        n = min(max(int(input.n_fisheries() or 0), 0), MAX_FISHERIES)
        fishery_fields = [f for f in FISHING_FIELDS if f.indexed and "fsh" in f.key_pattern]
        sync_inputs(
            input, state, collect_resolved_keys(fishery_fields, n), rendered="fishing.fisheries"
        )

    @reactive.effect
    def sync_mpa_inputs():
        n = input.n_mpas()
        mpa_fields = [f for f in FISHING_FIELDS if f.indexed and "mpa" in f.key_pattern]
        sync_inputs(input, state, collect_resolved_keys(mpa_fields, n), rendered="fishing.mpas")
