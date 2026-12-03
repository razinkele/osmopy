"""Scenario management page."""

import atexit
import shutil
import tempfile
import zipfile
from pathlib import Path

from shiny import reactive, render, ui

from osmose.demo import list_demos
from osmose.logging import setup_logging
from osmose.scenario_wizard import (
    Basics,
    ResolvedSource,
    apply_basics,
    default_description,
    parse_source,
    read_basics,
    resolve_source,
    source_choices,
    validate_name,
)
from osmose.scenarios import Scenario, ScenarioManager
from ui.components.collapsible import collapsible_card_header, expand_tab
from ui.components.config_diff import render_config_diff_table
from ui.pages.setup import N_SPECIES_INPUT
from ui.state import AppState
from ui.styles import STYLE_EMPTY

_log = setup_logging("osmose.scenarios_ui")


def _resolve_compare_state(name_a, name_b, compare):
    """Classify a scenario A/B selection into a tagged-union state for the
    compare modal. `compare` is ScenarioManager.compare (or a stub).

    Returns ("none"|"same"|"identical"|"error", None) or ("diffs", rows) where
    rows are the run-diff dict shape [{key, value_a, value_b}]. Pure."""
    if not name_a or not name_b:
        return ("none", None)
    if name_a == name_b:
        return ("same", None)
    try:
        diffs = compare(name_a, name_b)
    except Exception:
        return ("error", None)
    if not diffs:
        return ("identical", None)
    rows = [{"key": d.key, "value_a": d.value_a, "value_b": d.value_b} for d in diffs]
    return ("diffs", rows)


def scenarios_ui():
    return ui.div(
        expand_tab("Save Scenario", "scenarios"),
        ui.input_action_button("btn_new_scenario", "+ New Scenario", class_="btn-success mb-3"),
        ui.input_action_button("btn_compare_open", "Compare Scenarios", class_="btn-warning mb-3"),
        ui.layout_columns(
            # Left: Save & manage
            ui.card(
                collapsible_card_header("Save Scenario", "scenarios"),
                ui.input_text("scenario_name", "Scenario name"),
                ui.input_text("scenario_desc", "Description"),
                ui.input_text("scenario_tags", "Tags (comma-separated)"),
                ui.input_action_button(
                    "btn_save_scenario", "Save Current Config", class_="btn-success w-100"
                ),
            ),
            # Middle: Scenario list
            ui.card(
                ui.card_header("Saved Scenarios"),
                ui.output_ui("scenario_list"),
                ui.hr(),
                ui.layout_columns(
                    ui.input_action_button("btn_load_scenario", "Load", class_="btn-primary w-100"),
                    ui.input_action_button(
                        "btn_fork_scenario", "Quick Duplicate", class_="btn-info w-100"
                    ),
                    ui.input_action_button(
                        "btn_delete_scenario", "Delete", class_="btn-danger w-100"
                    ),
                    col_widths=[4, 4, 4],
                ),
            ),
            col_widths=[4, 8],
        ),
        ui.card(
            ui.card_header("Bulk Operations"),
            ui.download_button(
                "export_all_scenarios",
                "Export All (ZIP)",
                class_="btn-primary w-100",
            ),
            ui.input_file(
                "import_scenarios_zip",
                "Import Scenarios (ZIP)",
                accept=[".zip"],
            ),
        ),
        class_="osm-split-layout",
        id="split_scenarios",
    )


def scenarios_server(input, output, session, state: AppState):
    mgr = ScenarioManager(state.scenarios_dir)
    refresh_trigger = reactive.value(0)

    def _bump():
        """Increment the refresh trigger to force re-render of scenario list."""
        with reactive.isolate():
            current = refresh_trigger.get()
        refresh_trigger.set(current + 1)

    def _scenario_names() -> list[str]:
        """Return a sorted list of scenario names."""
        return [s["name"] for s in mgr.list_scenarios()]

    # --- New Scenario wizard ---
    wizard_step = reactive.Value(1)
    wizard_source: reactive.Value[ResolvedSource | None] = reactive.Value(None)
    wizard_source_key = reactive.Value("")
    wizard_error = reactive.Value("")

    @render.ui
    def wizard_error_msg():
        msg = wizard_error.get()
        return ui.div(msg, class_="text-danger mb-2") if msg else None

    @render.ui
    def wizard_body():
        step = wizard_step.get()
        if step == 1:
            choices = source_choices(list_demos(), _scenario_names())
            return ui.div(
                ui.input_select("wizard_source_sel", "Start from", choices=choices),
                ui.div(
                    "Saved scenarios don't include map files, so Grid/Map pages may be "
                    "empty — bundled demos include full maps.",
                    class_="text-muted small mb-2",
                ),
            )
        if step == 2:
            src = wizard_source.get()
            b = read_basics(src.config) if src is not None else read_basics({})
            return ui.div(
                ui.input_numeric("wizard_nyear", "Years", value=b.nyear, min=1),
                ui.input_numeric("wizard_ndt", "Steps/year", value=b.ndtperyear, min=1),
                ui.input_switch(
                    "wizard_rng",
                    "Reproducible runs (Python engine)",
                    value=b.reproducible_rng,
                ),
            )
        return ui.div(
            ui.input_text("wizard_name", "New scenario name"),
        )

    @reactive.effect
    @reactive.event(input.btn_new_scenario)
    def _wizard_open():
        wizard_step.set(1)
        wizard_source.set(None)
        wizard_source_key.set("")
        wizard_error.set("")
        ui.modal_show(
            ui.modal(
                ui.output_ui("wizard_error_msg"),
                ui.output_ui("wizard_body"),
                title="New Scenario",
                easy_close=False,
                footer=ui.div(
                    ui.tags.button(
                        "Cancel",
                        class_="btn btn-secondary",
                        **{"data-bs-dismiss": "modal"},
                    ),
                    ui.input_action_button("btn_wizard_back", "Back", class_="btn-secondary"),
                    ui.input_action_button("btn_wizard_next", "Next", class_="btn-primary"),
                    class_="d-flex gap-2",
                ),
            )
        )

    @reactive.effect
    @reactive.event(input.btn_wizard_back)
    def _wizard_back():
        wizard_error.set("")
        step = wizard_step.get()
        if step >= 2:
            if step == 3:
                ui.update_action_button("btn_wizard_next", label="Next")
            wizard_step.set(step - 1)

    @reactive.effect
    @reactive.event(input.btn_wizard_next)
    def _wizard_next():
        wizard_error.set("")
        step = wizard_step.get()
        if step == 1:
            value = input.wizard_source_sel()
            if not value:
                wizard_error.set("Pick a starting point.")
                return
            kind, name = parse_source(value)
            key = f"{kind}:{name}"
            if key != wizard_source_key.get() or wizard_source.get() is None:
                try:
                    dest = None
                    if kind == "demo":
                        dest = Path(tempfile.mkdtemp(prefix="osmose_wizard_"))
                        atexit.register(shutil.rmtree, str(dest), True)
                    resolved = resolve_source(
                        kind, name, scenarios_dir=state.scenarios_dir, dest_dir=dest
                    )
                except (OSError, ValueError, KeyError) as exc:
                    _log.error("wizard resolve failed: %s", exc, exc_info=True)
                    wizard_error.set("Could not load that source. Check server logs.")
                    return
                wizard_source.set(resolved)
                wizard_source_key.set(key)
            wizard_step.set(2)
        elif step == 2:
            wizard_step.set(3)
            ui.update_action_button("btn_wizard_next", label="Create")
        elif step == 3:
            _do_wizard_create()

    def _do_wizard_create():
        wizard_error.set("")
        resolved = wizard_source.get()
        if resolved is None:
            wizard_error.set("No source resolved — go back to step 1.")
            return
        try:
            nyear = int(float(input.wizard_nyear()))
            ndt = int(float(input.wizard_ndt()))
        except (ValueError, TypeError):
            wizard_error.set("Years and Steps/year must be integers.")
            return
        if nyear < 1 or ndt < 1:
            wizard_error.set("Years and Steps/year must be at least 1.")
            return
        basics = Basics(nyear=nyear, ndtperyear=ndt, reproducible_rng=bool(input.wizard_rng()))
        new_name = (input.wizard_name() or "").strip()
        errs = validate_name(new_name, set(_scenario_names()))
        if errs:
            wizard_error.set(errs[0] + " — try a different name.")
            return
        cfg = apply_basics(resolved.config, basics)
        scenario = Scenario(
            name=new_name,
            description=default_description(resolved.kind, resolved.name, basics),
            config=cfg,
            key_case_map=dict(resolved.case_map),
            parent_scenario=resolved.parent,
        )
        try:
            mgr.save(scenario)
        except (OSError, ValueError) as exc:
            _log.error("wizard save failed: %s", exc, exc_info=True)
            wizard_error.set("Could not save the scenario. Check server logs.")
            return
        # Load into the editor. load_config's RETURN is the deprecated-keys list (NOT names);
        # re-derive species names from cfg, exactly as handle_load does.
        state.busy.set(f"Creating '{new_name}'…")
        try:
            state.load_config(cfg)
            state.config_name.set(new_name)
            state.key_case_map.set(dict(resolved.case_map))
            # Demo sources carry a config_dir (maps resolve there); scenario sources
            # don't — clear it so refs don't resolve against an unrelated demo's tempdir.
            state.config_dir.set(resolved.config_dir)
            state.dirty.set(False)
            try:
                n_species = int(float(cfg.get("simulation.nspecies", "3") or "3"))
            except (ValueError, TypeError):
                n_species = 3
            names = [cfg.get(f"species.name.sp{i}", f"Species {i}") for i in range(n_species)]
            state.species_names.set(names)
            ui.update_numeric(N_SPECIES_INPUT, value=n_species)
            with reactive.isolate():
                state.load_trigger.set(state.load_trigger.get() + 1)
        finally:
            state.busy.set(None)
        _bump()
        ui.modal_remove()
        ui.notification_show(f"Created scenario '{new_name}'.", type="message", duration=4)

    # --- Scenario list (radio buttons) ---

    @render.ui
    def scenario_list():
        refresh_trigger.get()  # depend on trigger
        scenarios = mgr.list_scenarios()
        if not scenarios:
            return ui.div(
                "No scenarios saved yet.",
                style=STYLE_EMPTY,
            )
        choices = {s["name"]: f"{s['name']}  ({s.get('description', '')})" for s in scenarios}
        return ui.input_radio_buttons("selected_scenario", None, choices=choices)

    # --- Save ---

    pending_save: reactive.Value[Scenario | None] = reactive.Value(None)

    @reactive.effect
    @reactive.event(input.btn_save_scenario)
    def handle_save():
        name = input.scenario_name().strip()
        if not name:
            ui.notification_show("Enter a scenario name.", type="warning", duration=5)
            return
        tags_raw = input.scenario_tags().strip()
        tags = [t.strip() for t in tags_raw.split(",") if t.strip()] if tags_raw else []
        scenario = Scenario(
            name=name,
            description=input.scenario_desc().strip(),
            config=dict(state.config.get()),
            tags=tags,
            key_case_map=dict(state.key_case_map.get()),
        )
        # Check if scenario already exists
        existing = {s["name"] for s in mgr.list_scenarios()}
        if name in existing:
            pending_save.set(scenario)
            ui.modal_show(
                ui.modal(
                    ui.p(f"Scenario '{name}' already exists. Overwrite?"),
                    title="Confirm Overwrite",
                    easy_close=True,
                    footer=ui.div(
                        ui.input_action_button(
                            "btn_confirm_overwrite", "Overwrite", class_="btn-warning"
                        ),
                        ui.tags.button(
                            "Cancel",
                            class_="btn btn-secondary",
                            **{"data-bs-dismiss": "modal"},
                        ),
                    ),
                )
            )
            return
        _do_save(scenario)

    @reactive.effect
    @reactive.event(input.btn_confirm_overwrite)
    def handle_confirm_overwrite():
        scenario = pending_save.get()
        if scenario is None:
            return
        ui.modal_remove()
        _do_save(scenario)
        pending_save.set(None)

    def _do_save(scenario: Scenario):
        try:
            mgr.save(scenario)
        except (OSError, ValueError) as exc:
            _log.error("Failed to save scenario: %s", exc, exc_info=True)
            ui.notification_show(
                "Failed to save scenario. Check server logs for details.",
                type="error",
                duration=15,
            )
            return
        state.dirty.set(False)
        _bump()
        ui.notification_show(f"Scenario '{scenario.name}' saved.", type="message", duration=3)

    # --- Load ---

    @reactive.effect
    @reactive.event(input.btn_load_scenario)
    def handle_load():
        selected = input.selected_scenario()
        if not selected:
            return
        try:
            loaded = mgr.load(selected)
        except (OSError, ValueError, KeyError) as exc:
            _log.error("Failed to load scenario %r: %s", selected, exc, exc_info=True)
            ui.notification_show(
                f"Failed to load scenario '{selected}'. Check server logs for details.",
                type="error",
                duration=10,
            )
            return
        state.busy.set(f"Loading scenario '{selected}'…")
        try:
            state.load_config(loaded.config)
            state.config_name.set(selected)
            state.key_case_map.set(dict(loaded.key_case_map))
            # Scenarios persist only the config dict (no map files); clear config_dir so
            # relative file refs resolve against the standard data paths, not a stale dir.
            state.config_dir.set(None)
            state.dirty.set(False)

            try:
                n_species = int(float(loaded.config.get("simulation.nspecies", "3") or "3"))
            except (ValueError, TypeError):
                n_species = 3
            names = [
                loaded.config.get(f"species.name.sp{i}", f"Species {i}") for i in range(n_species)
            ]
            state.species_names.set(names)
            ui.update_numeric(N_SPECIES_INPUT, value=n_species)

            with reactive.isolate():
                state.load_trigger.set(state.load_trigger.get() + 1)

            ui.notification_show(
                f"Loaded scenario '{selected}' ({len(loaded.config)} parameters).",
                type="message",
                duration=3,
            )
        finally:
            state.busy.set(None)

    # --- Fork ---

    @reactive.effect
    @reactive.event(input.btn_fork_scenario)
    def handle_fork():
        selected = input.selected_scenario()
        if not selected:
            return
        new_name = f"{selected}_fork"
        try:
            mgr.fork(selected, new_name)
        except (OSError, ValueError, FileNotFoundError) as exc:
            _log.error("Failed to fork scenario: %s", exc, exc_info=True)
            ui.notification_show(
                "Failed to fork scenario. Check server logs for details.",
                type="error",
                duration=15,
            )
            return
        _bump()
        ui.notification_show(f"Forked as '{new_name}'.", type="message", duration=3)

    # --- Delete ---

    pending_delete: reactive.Value[str | None] = reactive.Value(None)

    @reactive.effect
    @reactive.event(input.btn_delete_scenario)
    def handle_delete():
        selected = input.selected_scenario()
        if not selected:
            return
        pending_delete.set(selected)
        ui.modal_show(
            ui.modal(
                ui.p(f"Are you sure you want to delete scenario '{selected}'?"),
                ui.p(
                    "This action cannot be undone.",
                    style="color: var(--osm-status-error); font-size: 0.9em;",
                ),
                title="Confirm Delete",
                easy_close=True,
                footer=ui.div(
                    ui.input_action_button("btn_confirm_delete", "Delete", class_="btn-danger"),
                    ui.tags.button(
                        "Cancel",
                        class_="btn btn-secondary",
                        **{"data-bs-dismiss": "modal"},
                    ),
                ),
            )
        )

    @reactive.effect
    @reactive.event(input.btn_confirm_delete)
    def handle_confirm_delete():
        name = pending_delete.get()
        if not name:
            return
        ui.modal_remove()
        try:
            mgr.delete(name)
        except (OSError, FileNotFoundError) as exc:
            _log.error("Failed to delete scenario: %s", exc, exc_info=True)
            ui.notification_show(
                "Failed to delete scenario. Check server logs for details.",
                type="error",
                duration=15,
            )
            return
        pending_delete.set(None)
        _bump()
        ui.notification_show("Scenario deleted.", type="message", duration=3)

    # --- Compare (modal) ---
    # Tagged-union state so untouched/same/identical/error/diffs never share a
    # stale list. ("none", None) is the untouched sentinel + reset-on-open value.
    compare_state: reactive.Value[tuple[str, list[dict[str, str | None]] | None]] = reactive.value(
        ("none", None)
    )

    @reactive.effect
    @reactive.event(input.btn_compare_open)
    def _compare_open():
        compare_state.set(("none", None))  # reset so no prior table flashes
        choices = _scenario_names()
        ui.modal_show(
            ui.modal(
                ui.input_select("compare_a", "Scenario A", choices=choices),
                ui.input_select("compare_b", "Scenario B", choices=choices),
                ui.input_action_button("btn_compare", "Compare", class_="btn-warning"),
                ui.hr(),
                ui.output_ui("compare_results"),
                title="Compare Scenarios",
                size="l",
                easy_close=True,
                footer=ui.tags.button(
                    "Close", class_="btn btn-secondary", **{"data-bs-dismiss": "modal"}
                ),
            )
        )

    @reactive.effect
    @reactive.event(input.btn_compare)
    def handle_compare():
        compare_state.set(_resolve_compare_state(input.compare_a(), input.compare_b(), mgr.compare))

    @render.ui
    def compare_results():
        tag, payload = compare_state.get()
        # payload is the adapted rows list ONLY for the "diffs" tag; this guard
        # also narrows the type for pyright (None elsewhere).
        if payload is not None:
            return render_config_diff_table(payload)
        messages = {
            "none": "Select two scenarios and click Compare.",
            "same": "Same scenario selected — no differences.",
            "identical": "Identical configuration — no differences.",
            "error": "One or both scenarios could not be loaded — they may have been deleted.",
        }
        return ui.div(messages[tag], style=STYLE_EMPTY)

    # --- Bulk Export ---

    @render.download_button(filename="osmose_scenarios.zip")
    def export_all_scenarios():
        import atexit
        import shutil
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp(prefix="osmose_export_"))
        zip_path = tmp_dir / "osmose_scenarios.zip"
        mgr.export_all(zip_path)
        # Schedule cleanup after Shiny finishes serving the download
        atexit.register(shutil.rmtree, str(tmp_dir), True)
        return str(zip_path)

    # --- Bulk Import ---

    @reactive.effect
    @reactive.event(input.import_scenarios_zip)
    def handle_import_scenarios():
        file_info = input.import_scenarios_zip()
        if not file_info:
            return
        zip_path = Path(file_info[0]["datapath"])
        try:
            mgr.import_all(zip_path)
        except (OSError, zipfile.BadZipFile, ValueError, KeyError) as exc:
            _log.error("Failed to import scenarios: %s", exc, exc_info=True)
            ui.notification_show(
                "Failed to import scenarios. Check server logs for details.",
                type="error",
                duration=15,
            )
            return
        _bump()
        ui.notification_show("Scenarios imported.", type="message", duration=3)

    # --- Keyboard shortcut: Ctrl+S / Cmd+S → save scenario ---

    @reactive.effect
    @reactive.event(input.shortcut_save)
    def handle_shortcut_save():
        name = input.scenario_name().strip()
        if not name:
            ui.notification_show(
                "Enter a scenario name on the Scenarios tab to save.",
                type="warning",
                duration=5,
            )
            return
        tags_raw = input.scenario_tags().strip()
        tags = [t.strip() for t in tags_raw.split(",") if t.strip()] if tags_raw else []
        scenario = Scenario(
            name=name,
            description=input.scenario_desc().strip(),
            config=dict(state.config.get()),
            tags=tags,
            key_case_map=dict(state.key_case_map.get()),
        )
        _do_save(scenario)
