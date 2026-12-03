"""Species & Simulation setup page.

A Shiny module (UI analysis H4, after Movement, Fishing and Forcing): its inputs live in the
``setup`` namespace (``setup-n_species``, ``setup-spt_species_linf_0``, ``setup-fb_name``, ...).
``render_field``, ``sync_inputs``, ``state.mark_rendered`` and ``ui.update_*`` resolve it by
themselves; the species table's "Copy to all" button sets its input from JavaScript, so its id is
resolved explicitly. Pages outside the module that update the species count use
``N_SPECIES_INPUT``.
"""

from collections.abc import Callable
from typing import Any

from shiny import module, reactive, render, ui

from osmose.config.validator import summarize_config_validation
from osmose.logging import setup_logging
from osmose.schema.simulation import SIMULATION_FIELDS
from osmose.schema.species import SPECIES_FIELDS
from ui.components.collapsible import collapsible_card_header, expand_tab
from ui.components.fishbase_bootstrap import fishbase_bootstrap_server, fishbase_bootstrap_ui
from ui.components.param_form import (
    collect_species_table_updates,
    copy_species0_to_all,
    render_category,
    render_species_table,
    seed_new_species,
)
from ui.pages._helpers import parse_nspecies
from ui.state import REGISTRY, AppState, same_config_value, sync_inputs, untouched_unset

_log = setup_logging("osmose.setup")

# Keys for non-indexed simulation fields (synced automatically)
SETUP_GLOBAL_KEYS: list[str] = [f.key_pattern for f in SIMULATION_FIELDS if not f.advanced]


def collect_setup_species_updates(
    n: int,
    cfg: dict[str, str],
    read_input: Callable[[str], Any],
    show_advanced: bool = False,
) -> dict[str, str]:
    """What the Species tab's sync writes for a species count of ``n`` (before its busy and
    stale-render gates, which decide whether it is written at all).

    Raising the count is the one place defaults enter the config untyped: the added species get
    the schema defaults they need to run (``seed_new_species``). Only an increase from a count the
    config actually sets seeds: an empty config (a fresh session) parses as 0 species, and viewing
    the tab would otherwise seed the input's starting 3. Table cells are applied after the seed, so
    a value the user typed wins over it.
    """
    updates: dict[str, str] = {}
    key = "simulation.nspecies"
    if not untouched_unset(REGISTRY.match_field(key), key, cfg, str(n)):
        updates[key] = str(n)
    if key in cfg:
        updates.update(seed_new_species(SPECIES_FIELDS, parse_nspecies(cfg), n, cfg))
    updates.update(collect_species_table_updates(SPECIES_FIELDS, n, cfg, read_input, show_advanced))
    return updates


MODULE_ID = "setup"
# The species-count input's full id, for pages outside the module (Scenarios, Advanced).
N_SPECIES_INPUT = f"{MODULE_ID}-n_species"


@module.ui
def _setup_module_ui():
    return ui.div(
        # Full-width live validation summary, above the split layout. Kept OUTSIDE the
        # osm-split-layout flex row so it spans full width and does not break the
        # expand_tab→layout_columns adjacency the collapse CSS depends on.
        ui.output_ui("config_validation"),
        ui.div(
            expand_tab("Simulation Settings", "setup"),
            ui.layout_columns(
                # Left column: Simulation settings
                ui.card(
                    collapsible_card_header("Simulation Settings", "setup"),
                    ui.output_ui("simulation_fields"),
                ),
                # Right column: Species configuration (dynamic)
                ui.card(
                    ui.card_header("Species Configuration"),
                    ui.input_numeric(
                        "n_species", "Number of focal species", value=3, min=1, max=20
                    ),
                    ui.input_switch(
                        "show_advanced_species", "Show advanced parameters", value=False
                    ),
                    ui.output_ui("species_panels"),
                    fishbase_bootstrap_ui(),
                ),
                col_widths=[4, 8],
            ),
            class_="osm-split-layout",
            id="split_setup",
        ),
        class_="osm-setup-root d-flex flex-column h-100",
    )


def setup_ui():
    """The Species page, in the ``setup`` namespace."""
    return _setup_module_ui(MODULE_ID)


def setup_server(input, output, session, state: AppState):
    """Start the Species page's module (it gets its own namespaced input/output/session)."""
    _setup_module_server(MODULE_ID, state)


@module.server
def _setup_module_server(input, output, session, state: AppState):
    @reactive.calc
    def _config_validation():
        """(loaded, errors, warnings). Recomputes on every edit AND on load,
        since every loader sets state.config directly. Never raises — a half-entered
        config must never crash the Setup tab."""
        config = state.config.get()
        config_dir = state.config_dir.get()
        loaded = bool(config) and "simulation.nspecies" in config
        if not loaded:
            return (False, [], [])
        try:
            errors, warnings = summarize_config_validation(config, state.registry, config_dir)
        except Exception as exc:
            return (True, [], [f"validation unavailable: {exc}"])
        return (True, errors, warnings)

    @render.ui
    def config_validation():
        loaded, errors, warnings = _config_validation()

        def _issue_lines(items, css, cap=10):
            lines = [
                ui.div(f"• {m}", class_=css, style="overflow-wrap:anywhere") for m in items[:cap]
            ]
            if len(items) > cap:
                lines.append(ui.div(f"… and {len(items) - cap} more", class_="small text-muted"))
            return lines

        if not loaded:
            inner = ui.div("No configuration loaded", class_="small text-muted")
        elif not errors and not warnings:
            inner = ui.div("✓ Configuration valid", class_="small text-success")
        else:
            badge_css = "fw-bold text-danger" if errors else "fw-bold text-warning"
            inner = ui.div(
                ui.div(
                    f"{len(errors)} error(s) · {len(warnings)} warning(s)",
                    class_=badge_css,
                ),
                *_issue_lines(errors, "small text-danger"),
                *_issue_lines(warnings, "small text-warning"),
            )

        return ui.card(
            ui.div(inner, **{"aria-live": "polite", "aria-atomic": "true"}),
            class_="mb-2",
        )

    @render.ui
    def simulation_fields():
        state.load_trigger.get()
        with reactive.isolate():
            cfg = state.config.get()
        gen_input = state.mark_rendered("setup.simulation")
        content = render_category(
            [f for f in SIMULATION_FIELDS if not f.advanced],
            config=cfg,
        )
        return ui.TagList(gen_input, content)  # see mark_rendered

    # Bumped after "copy species 0 to all": the copy can change which cells render as inputs (an
    # age-based species 0 makes the destinations age-based), so the table must re-render.
    species_table_rev = reactive.Value(0)

    @render.ui
    def species_panels():
        state.load_trigger.get()
        species_table_rev.get()
        n = input.n_species()
        show_adv = input.show_advanced_species()
        with reactive.isolate():
            cfg = state.config.get()
        names = [cfg.get(f"species.name.sp{i}", f"Species {i}") for i in range(n)]
        gen_input = state.mark_rendered("setup.species")
        content = render_species_table(
            SPECIES_FIELDS,
            n_species=n,
            species_names=names,
            show_advanced=show_adv,
            config=cfg,
            copy_event=module.resolve_id("copy_sp0_to_all"),  # set from JS: needs the prefix
        )
        return ui.TagList(gen_input, content)  # see mark_rendered

    @reactive.effect
    def sync_simulation_inputs():
        """Auto-sync simulation fields to state.config."""
        sync_inputs(input, state, SETUP_GLOBAL_KEYS, rendered="setup.simulation")

    @reactive.effect
    def sync_species_inputs():
        """Auto-sync species table cells to state.config.

        Collects all per-species parameter updates into a single dict, then
        calls state.config.set() once instead of once per parameter.  With
        20 species × 30+ fields this avoids 600+ individual reactive updates.
        """
        n = input.n_species()
        show_adv = input.show_advanced_species()

        with reactive.isolate():
            cfg = dict(state.config.get())

        # Collect all updates before touching reactive state (the reads keep this effect
        # subscribed; the gates below decide whether anything is written).
        updates = collect_setup_species_updates(
            n, cfg, lambda input_id: getattr(input, input_id)(), show_adv
        )

        # Gate only the WRITE: the cell reads above keep this effect subscribed to them (a return
        # before reading would leave it with no dependencies, so it would never sync again).
        # The render generation the browser reports is read here too, before the gates (#283).
        current = state.rendered_current("setup.species", input=input)
        with reactive.isolate():
            if state.busy.get():
                return
        if not current:
            return  # the browser's cells are not from the current render (yet)

        # Apply all updates in a single config.set() call.
        actual_changes = {
            k: v
            for k, v in updates.items()
            if not same_config_value(cfg.get(k), v, REGISTRY.match_field(k))
        }
        if actual_changes:
            cfg.update(actual_changes)
            state.config.set(cfg)
            state.dirty.set(True)

        # Update global species names list (read from freshly updated cfg).
        names = [cfg.get(f"species.name.sp{i}", f"Species {i}") for i in range(n)]
        state.species_names.set(names)

    @reactive.effect
    @reactive.event(input.copy_sp0_to_all)
    def handle_copy_sp0():
        n = input.n_species()
        if n < 2 or not state.rendered_current("setup.species", input=input):
            return  # never copy from inputs rendered for an earlier config load
        state.busy.set("Copying species 0 parameters to all species…")
        try:
            with reactive.isolate():
                cfg = dict(state.config.get())
            show_adv = input.show_advanced_species()
            count = copy_species0_to_all(
                SPECIES_FIELDS, n, cfg, input, session, show_advanced=show_adv
            )
            state.config.set(cfg)
            state.dirty.set(True)
            species_table_rev.set(species_table_rev.get() + 1)
            ui.notification_show(
                f"Copied {count} parameters from species 0 to {n - 1} species.",
                type="message",
                duration=3,
            )
        finally:
            state.busy.set(None)

    fishbase_bootstrap_server(input, output, session, state)
