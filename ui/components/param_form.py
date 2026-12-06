"""Auto-generate Shiny input widgets from OSMOSE schema fields."""

from __future__ import annotations

from html import escape as _esc
from typing import TYPE_CHECKING, Any

from shiny import ui

from osmose.config.multivalue import is_multi_value
from osmose.logging import setup_logging
from osmose.schema.base import OsmoseField, ParamType
from ui.components.bounds_validation import register_bounds

if TYPE_CHECKING:
    from collections.abc import Callable

    from shiny.session import Session

_log = setup_logging("osmose.param_form")


def input_id_for_key(key: str, prefix: str = "") -> str:
    """Convert a config key to its Shiny input ID.

    Shiny input IDs cannot contain dots, so the canonical encoding is
    `key.replace(".", "_")` plus an optional prefix. This helper exists
    so that `render_field` (which writes the input) and `sync_inputs`
    (which reads it back) can call exactly the same function rather
    than duplicating the encoding inline. M13 (2026-05-06).
    """
    return f"{prefix}{key}".replace(".", "_")


def input_id_for_field(field: OsmoseField, idx: int | None = None, prefix: str = "") -> str:
    """Convert an OsmoseField (+ optional species/fishery/map index) to its Shiny input ID.

    For an indexed field with `idx` provided, resolves the placeholder
    (e.g. `species.linf.sp{idx}` -> `species.linf.sp3` -> `species_linf_sp3`).
    For an indexed field without `idx`, drops the placeholder for use as a
    generic-form input id (e.g. `species_linf_sp`). For a non-indexed field
    the key is used as-is.
    """
    if field.indexed and idx is not None:
        return input_id_for_key(field.resolve_key(idx), prefix)
    if field.indexed:
        return input_id_for_key(field.key_pattern, prefix).replace("{idx}", "")
    return input_id_for_key(field.key_pattern, prefix)


def _tooltip_content(field: OsmoseField) -> str:
    """Build tooltip HTML content from field metadata."""
    parts = [f"<strong>{_esc(field.description)}</strong>"]
    if field.min_val is not None or field.max_val is not None:
        range_str = constraint_hint(field)
        if range_str:
            parts.append(f"<br>{_esc(range_str)}")
    if field.default is not None:
        parts.append(f"<br>Default: {_esc(str(field.default))}")
    parts.append(f"<br><code>{_esc(field.key_pattern)}</code>")
    return "".join(parts)


def _wrap_with_tooltip(label: str, field: OsmoseField) -> ui.Tag:
    """Wrap a label string with a (?) tooltip icon."""
    content = _tooltip_content(field)
    return ui.tags.span(
        label,
        " ",
        ui.tags.span(
            "(?)",
            class_="osm-tooltip-icon",
            tabindex="0",
            **{
                "data-bs-toggle": "popover",
                "data-bs-trigger": "hover focus click",
                "data-bs-html": "true",
                "data-bs-content": content,
                "data-bs-placement": "top",
                "aria-label": f"Help: {field.description}",
            },
        ),
    )


def constraint_hint(field: OsmoseField) -> str:
    """Generate a constraint hint string for a field.

    Returns text like 'Range: 1.0 — 200.0 cm' or empty string if no constraints.
    """
    parts: list[str] = []
    if field.min_val is not None and field.max_val is not None:
        parts.append(f"Range: {field.min_val} — {field.max_val}")
    elif field.min_val is not None:
        parts.append(f"Min: {field.min_val}")
    elif field.max_val is not None:
        parts.append(f"Max: {field.max_val}")
    if field.unit and parts:
        parts[0] = f"{parts[0]} {field.unit}"
    return " | ".join(parts)


def render_field(
    field: OsmoseField,
    species_idx: int | None = None,
    prefix: str = "",
    config: dict[str, str] | None = None,
) -> ui.Tag:
    """Generate a Shiny input widget from an OsmoseField.

    Args:
        field: The schema field definition.
        species_idx: Species index for indexed fields (required if field.indexed).
        prefix: Optional prefix for the input ID (for namespacing).
        config: Optional config dict to read initial values from (overrides field.default).

    Returns:
        A Shiny UI element (input widget).
    """
    # Build unique input ID and config key (M13: use the canonical helper)
    if field.indexed and species_idx is not None:
        config_key = field.resolve_key(species_idx)
    else:
        config_key = field.key_pattern
    input_id = input_id_for_field(field, idx=species_idx, prefix=prefix)

    # H12: detect multi-value entries (per-stage arrays: "2.3;1.8", or "15, 5" — the engine
    # splits on both, see osmose.config.multivalue). The single-value inputs below cannot
    # represent these — render a visibly read-only text input with a label
    # directing the user to edit via the Advanced tab. The reverse-side
    # guard at ui/state.py:sync_inputs already preserves the original
    # array if a single-value form somehow tries to overwrite it.
    if config is not None and config_key in config:
        cfg_val = config[config_key]
        if is_multi_value(cfg_val, field):
            base_label = field.description or field.key_pattern
            label = ui.tags.span(
                f"{base_label} (multi-value — edit in Advanced)",
                class_="osm-multivalue-readonly-label",
            )
            # M5: a way out of the dead end. The button tells the Advanced page (an app-level
            # input, so it works from any module) which key to open in its array editor.
            return ui.div(
                ui.input_text(
                    input_id,
                    label,
                    value=cfg_val,
                    placeholder="multi-value array (read-only here)",
                ),
                ui.tags.button(
                    "Edit in Advanced",
                    type="button",
                    class_="btn btn-sm btn-outline-secondary osm-edit-in-advanced mb-2",
                    **{"data-key": config_key},
                    onclick=(
                        "Shiny.setInputValue('osm_edit_multivalue', "
                        "this.getAttribute('data-key'), {priority: 'event'});"
                    ),
                ),
            )
        if _unrepresentable(field, cfg_val):
            # Never show something else in place of a value the widget cannot represent: the sync
            # would write it back and silently replace the user's value. The raw text stays in an
            # editable input, round-trips unchanged, and the validator reports it.
            base_label = field.description or field.key_pattern
            return ui.input_text(
                input_id,
                f"{base_label} ({_unrepresentable_note(field)} — fix here)",
                value=str(cfg_val),
            )

    # Resolve initial value: config takes priority over field.default
    default = field.default
    if config is not None and config_key in config:
        raw = config[config_key]
        if field.param_type == ParamType.FLOAT:
            try:
                default = float(raw)
            except (ValueError, TypeError):
                _log.warning(
                    "Config value for %s is not a valid float: %r, using default %s",
                    config_key,
                    raw,
                    field.default,
                )
                default = field.default
        elif field.param_type == ParamType.INT:
            try:
                default = int(raw)
            except (ValueError, TypeError):
                _log.warning(
                    "Config value for %s is not a valid int: %r, using default %s",
                    config_key,
                    raw,
                    field.default,
                )
                default = field.default
        elif field.param_type == ParamType.BOOL:
            default = str(raw).lower() in ("true", "1", "yes")
        else:
            default = raw

    label_text = field.description or field.key_pattern
    if field.unit:
        label_text = f"{label_text} ({field.unit})"
    label = _wrap_with_tooltip(label_text, field)

    register_bounds(field, input_id)
    match field.param_type:
        case ParamType.FLOAT:
            return ui.input_numeric(
                input_id,
                label,
                value=default if default is not None else 0.0,  # type: ignore[arg-type]
                min=field.min_val,
                max=field.max_val,
                step=_guess_step(field),
            )
        case ParamType.INT:
            return ui.input_numeric(
                input_id,
                label,
                value=default if default is not None else 0,  # type: ignore[arg-type]
                min=int(field.min_val) if field.min_val is not None else None,
                max=int(field.max_val) if field.max_val is not None else None,
                step=1,
            )
        case ParamType.BOOL:
            return ui.input_switch(
                input_id,
                label,
                value=bool(default) if default is not None else False,
            )
        case ParamType.STRING:
            return ui.input_text(
                input_id,
                label,
                value=str(default) if default is not None else "",
            )
        case ParamType.ENUM:
            # When choice_labels is set, show friendly labels in the dropdown
            # while keeping Shiny's underlying value equal to the engine-readable
            # choice string (e.g. selectivity '0' shown as 'knife-edge').
            if field.choice_labels:
                choices = {c: field.choice_labels.get(c, c) for c in (field.choices or [])}
            else:
                choices = {c: c for c in (field.choices or [])}
            return ui.input_select(
                input_id,
                label,
                choices=choices,
                selected=default,  # type: ignore[arg-type]
            )
        case ParamType.FILE_PATH:
            return ui.input_file(
                input_id,
                label,
                accept=[".csv", ".nc", ".properties"],
            )
        case ParamType.MATRIX:
            # Matrix editing is handled by a separate component
            return ui.input_file(
                input_id,
                f"{label} (CSV matrix)",
                accept=[".csv"],
            )
        case _:
            return ui.input_text(input_id, label, value=str(default or ""))


def render_category(
    fields: list[OsmoseField],
    species_idx: int | None = None,
    prefix: str = "",
    show_advanced: bool = False,
    config: dict[str, str] | None = None,
) -> ui.Tag:
    """Generate a form section for a group of fields.

    Args:
        fields: List of OsmoseField objects to render.
        species_idx: Species index for indexed fields.
        prefix: Input ID prefix.
        show_advanced: Whether to include advanced fields.
        config: Optional config dict to read initial values from.

    Returns:
        A Shiny UI div containing all the input widgets.
    """
    widgets = []
    for field in fields:
        if field.advanced and not show_advanced:
            continue
        widgets.append(render_field(field, species_idx, prefix, config=config))
    return ui.div(*widgets)


def render_species_params(
    fields: list[OsmoseField],
    species_idx: int,
    species_name: str,
    show_advanced: bool = False,
    config: dict[str, str] | None = None,
) -> ui.Tag:
    """Render parameters for a single species inside an accordion panel.

    Args:
        fields: All species-level OsmoseField objects.
        species_idx: The species index (0-based).
        species_name: Display name of the species.
        show_advanced: Whether to include advanced fields.
        config: Optional config dict to read initial values from.
    """
    # Group fields by category
    categories: dict[str, list[OsmoseField]] = {}
    for f in fields:
        cat = f.category
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(f)

    panels = []
    for cat_name, cat_fields in categories.items():
        filtered = [f for f in cat_fields if show_advanced or not f.advanced]
        if filtered:
            panel_content = render_category(
                filtered,
                species_idx,
                show_advanced=show_advanced,
                config=config,
            )
            panels.append(
                ui.accordion_panel(
                    cat_name.replace("_", " ").title(),
                    panel_content,
                )
            )

    return ui.card(
        ui.card_header(f"Species {species_idx}: {species_name}"),
        ui.accordion(*panels, id=f"species_{species_idx}_accordion", open=False),
    )


def same_config_value(old: str | None, new: str, field: OsmoseField | None = None) -> bool:
    """True when writing ``new`` over ``old`` would not change the value of ``field``: equal as
    text; for a numeric field, equal as numbers ("110.0" vs the numeric input's "110"); for a
    boolean field, the same boolean in another case ("true" vs a switch's "True"). Any other field
    (or none) compares as exact text, so a name edited from "001" to "1" is kept. Syncs skip such
    writes, so viewing a tab neither rewrites the loaded file's formatting nor marks the config
    as changed."""
    if old is None:
        return False
    if old == new:
        return True
    if field is None:
        return False
    a, b = old.strip(), new.strip()
    if field.param_type == ParamType.BOOL:
        return a.lower() in ("true", "false") and a.lower() == b.lower()
    # Compare in the field's own type, and only when the OLD value parses as it: an INT field
    # holding "50.0" is shown as raw text to be fixed, and the user's "50" must then be written
    # (float equality would call them equal and drop the fix; Java's parseInt rejects "50.0").
    parse = int if field.param_type == ParamType.INT else float
    if field.param_type in (ParamType.FLOAT, ParamType.INT):
        try:
            return parse(a) == parse(b)
        except ValueError:
            return False
    return False


def shows_field_default(field: OsmoseField | None, value: str) -> bool:
    """True when ``value`` is what a rendered input shows for an unset key: the field's schema
    default (a numeric field without one renders 0, a switch without one renders False)."""
    if field is None:
        return False
    default = field.default
    if default is None:
        if field.param_type in (ParamType.FLOAT, ParamType.INT):
            default = 0
        elif field.param_type == ParamType.BOOL:
            default = False
        elif field.param_type == ParamType.ENUM:
            default = (field.choices or [""])[0]  # a select with no selection shows its first
        else:
            default = ""
    return value == str(default) or same_config_value(str(default), value, field)


def untouched_unset(
    field: OsmoseField | None, key: str, config: dict[str, str], value: str
) -> bool:
    """True when ``value`` is an input the user has not touched, for a key ``config`` leaves
    unset: it still shows what the form renders for an unset key (the schema default, or a
    placeholder for a field without one). No sync writes it. Writing it made a run depend on which
    tabs had been opened: the Setup tab wrote species.lmax = 120 (unset: no length cap), and a
    placeholder movement.distribution.ncell = 0 is a one-cell patch in Java (unset: whole domain).

    An empty or "null" value counts as unset, as it does in Java (``isNull``): the input of a
    ``species.lmax.sp0;`` line shows the default, which must not be written over it.
    """
    current = config.get(key)
    unset = current is None or current.strip().lower() in ("", "null")
    return unset and shows_field_default(field, value)


def seed_new_species(
    fields: list[OsmoseField], old_n: int, new_n: int, config: dict[str, str]
) -> dict[str, str]:
    """Schema defaults for the species a count increase from ``old_n`` to ``new_n`` adds.

    The one place defaults enter a config without the user typing them, and an explicit one: it
    runs when the species count goes up, so a new species gets the keys it needs to run. Fields
    without a default are left alone.

    Only an index the config holds NO key for is seeded. Lowering the count keeps the dropped
    species' keys, so raising it again re-adds those species as they were; seeding them put
    species.lmax = 120 on Baltic cod_east (9 -> 8 -> 9) and a 50 cm maturity size on age-based
    sprat (9 -> 2 -> 9). It also leaves alone the resource or background group that sits at the
    next index in every bundled demo (the index collision itself is older; see
    ``tests/test_e2e_config_reload.py``).
    """
    seeded: dict[str, str] = {}
    for i in range(old_n, new_n):
        suffix = f".sp{i}"
        if any(k.endswith(suffix) for k in config):
            continue
        for field in fields:
            if not field.indexed or field.default is None:
                continue
            if _age_based_maturity(field, config, i):
                continue  # a species re-added with its maturity age kept: a size would override it
            key = field.resolve_key(i)
            if key not in config:
                seeded[key] = str(field.default)
    return seeded


def _unrepresentable(field: OsmoseField, raw: object) -> bool:
    """A config value that is set but that the field's widget cannot show exactly, so the cell
    must show the raw text: the widget would show something else, and the sync would write that
    back over the user's value.

    - A number that does not parse as its type ("25,5", "2.3,"). A multi-value array is handled
      read-only elsewhere.
    - A boolean other than true/false in any case (#277). A switch showed "1" or "yes" as ON while
      both engines read them as false, and wrote "True", turning the setting on.
    - An enum value that is not exactly one of the choices (#277). A select fell back to its FIRST
      choice: "Random" became "maps".

    An empty or "null" value counts as unset (see ``untouched_unset``), not as unrepresentable.
    """
    if raw is None:
        return False
    text = str(raw).strip()
    if not text or text.lower() == "null" or is_multi_value(text, field):
        return False
    if field.param_type in (ParamType.FLOAT, ParamType.INT):
        try:
            float(text) if field.param_type == ParamType.FLOAT else int(text)
        except ValueError:
            return True
        return False
    # Unstripped from here: the widgets render the raw value, so " true " shows a switch OFF and
    # " maps " matches no select option (CodeRabbit, PR #286). Numbers are fine stripped: the
    # numeric input parses them, and same_config_value compares stripped text.
    if field.param_type == ParamType.BOOL:
        return str(raw).lower() not in ("true", "false")
    if field.param_type == ParamType.ENUM:
        return bool(field.choices) and str(raw) not in field.choices
    return False


def _unrepresentable_note(field: OsmoseField) -> str:
    if field.param_type in (ParamType.FLOAT, ParamType.INT):
        return "not a number"
    if field.param_type == ParamType.BOOL:
        return "not true/false"
    return "not one of the choices"


def _age_based_maturity(field: OsmoseField, config: dict[str, str] | None, sp_idx: int) -> bool:
    """True for the maturity-size cell of a species that sets a maturity age but no size.

    Java treats the two keys as alternatives: a size, when set, wins and the age is ignored; with no
    size, the species matures by age. Rendering a size input for such a species would write the
    schema default back into the config and stop it maturing in both engines.
    """
    if field.key_pattern != "species.maturity.size.sp{idx}" or not config:
        return False
    return (
        f"species.maturity.size.sp{sp_idx}" not in config
        and f"species.maturity.age.sp{sp_idx}" in config
    )


def collect_species_table_updates(
    fields: list[OsmoseField],
    n_species: int,
    config: dict[str, str],
    read_input: Callable[[str], Any],
    show_advanced: bool = False,
) -> dict[str, str]:
    """Config updates from the species table's inputs (what ``sync_species_inputs`` applies).

    ``read_input(input_id)`` returns the input's value, raising ``AttributeError`` or Shiny's
    ``SilentException`` when it does not exist. The maturity-size cell of an age-based species is
    skipped by looking at ``config``, not at whether an input exists: Shiny keeps the last value of
    an input that was removed from the page, so a size input rendered for an earlier config would
    otherwise write a size back into a species that matures by age.
    """
    from shiny.types import SilentException

    visible = [f for f in fields if f.indexed and (show_advanced or not f.advanced)]
    updates: dict[str, str] = {}
    for i in range(n_species):
        for field in visible:
            if _age_based_maturity(field, config, i):
                continue
            # A per-stage array has no input (render_species_table shows it read-only); decided
            # from the config, because Shiny keeps the last value of an input removed from the page.
            if is_multi_value(config.get(field.resolve_key(i)), field):
                continue
            base_key = (
                field.key_pattern.replace(".sp{idx}", "").replace("{idx}", "").replace(".", "_")
            )
            try:
                val = read_input(f"spt_{base_key}_{i}")
            except (AttributeError, SilentException):
                continue
            key = field.resolve_key(i)
            if val is not None and not untouched_unset(field, key, config, str(val)):
                updates[key] = str(val)
    return updates


def render_species_table(
    fields: list[OsmoseField],
    n_species: int,
    species_names: list[str],
    start_idx: int = 0,
    show_advanced: bool = False,
    config: dict[str, str] | None = None,
    copy_event: str = "copy_sp0_to_all",
) -> ui.Tag:
    """Render a spreadsheet-style table: params as rows, species as columns.

    Args:
        fields: Schema fields to display (must be indexed).
        n_species: Number of species columns.
        species_names: Display names for each species.
        start_idx: Starting species index (for LTL resources offset by nspecies).
        show_advanced: Whether to include advanced fields.
        config: Optional config dict for initial values.
        copy_event: Shiny input id the "Copy to all" button sets. Each table needs its own: the
            species and resource tables once shared one id, so either button also fired the other
            table's copy, which read that (possibly hidden, stale) table's inputs.
    """
    if n_species == 0:
        return ui.div(
            "Load a configuration to view species parameters.",
            style="padding: 20px; text-align: center; color: var(--osm-text-muted);",
        )

    # Filter to indexed, non-advanced fields
    visible = [f for f in fields if f.indexed and (show_advanced or not f.advanced)]

    # Group by category
    categories: dict[str, list[OsmoseField]] = {}
    for f in visible:
        cat = f.category or "other"
        categories.setdefault(cat, []).append(f)

    # Build header row: Parameter | Species0 | Species1 | ...
    header_cells = [
        ui.tags.th(
            "Parameter",
            style=(
                "position: sticky; left: 0; z-index: 2;"
                " background: var(--osm-bg-card, #162232);"
                " min-width: 200px; padding: 8px 12px;"
            ),
        )
    ]
    for i, name in enumerate(species_names):
        th_content: list[ui.Tag | str] = [name]
        if i == 0 and n_species > 1:
            th_content.append(
                ui.tags.button(
                    "📋 Copy to all",
                    class_="btn btn-sm btn-outline-warning mt-1",
                    style="font-size: 9px; padding: 1px 5px; display: block; margin: 2px auto 0;",
                    onclick=(
                        f"Shiny.setInputValue('{copy_event}', Date.now(), {{priority: 'event'}})"
                    ),
                    title="Copy all species 0 values to other species",
                )
            )
        header_cells.append(
            ui.tags.th(*th_content, style="text-align: center; min-width: 90px; padding: 8px;")
        )
    header = ui.tags.thead(
        ui.tags.tr(*header_cells, style="border-bottom: 2px solid var(--osm-border, #2d3d50);")
    )

    # Build body rows grouped by category
    rows = []
    for cat_name, cat_fields in categories.items():
        display_cat = cat_name.replace("_", " ").title()
        n_fields = len(cat_fields)
        # Category group header row (collapsible via JS)
        cat_id = f"spt_cat_{cat_name}"
        rows.append(
            ui.tags.tr(
                ui.tags.td(
                    ui.tags.span(
                        f"\u25bc {display_cat} ",
                        ui.tags.span(
                            f"({n_fields} params)",
                            # the band is dark in BOTH themes, so the theme's muted text would fail
                            # on it in light mode; the band has its own muted token
                            style="color: var(--osm-band-muted); font-weight: 400; font-size: 10px;",
                        ),
                        style="cursor: pointer;",
                    ),
                    colspan=str(n_species + 1),
                    style=(
                        "padding: 6px 12px; font-weight: 700;"
                        " color: var(--osm-band-text);"
                        " background: var(--osm-band-bg);"
                    ),
                ),
                **{"data-spt-cat": cat_id, "onclick": f"toggleSptCategory('{cat_id}')"},
                style="cursor: pointer;",
            )
        )

        # Parameter rows
        for field in cat_fields:
            label = field.description or field.key_pattern
            unit_text = f" ({field.unit})" if field.unit else ""
            tooltip_html = _tooltip_content(field)
            param_cell = ui.tags.td(
                ui.tags.span(label),
                ui.tags.span(unit_text, style="color: var(--osm-text-muted);"),
                " ",
                ui.tags.span(
                    "(?)",
                    class_="osm-tooltip-icon",
                    tabindex="0",
                    **{
                        "data-bs-toggle": "popover",
                        "data-bs-trigger": "hover focus click",
                        "data-bs-html": "true",
                        "data-bs-content": tooltip_html,
                        "data-bs-placement": "right",
                        "aria-label": f"Help: {field.description}",
                    },
                ),
                style=(
                    "padding: 5px 12px; position: sticky;"
                    " left: 0; z-index: 1;"
                    " background: var(--osm-bg-card, #0f1923);"
                ),
            )

            value_cells = []
            for i in range(n_species):
                sp_idx = start_idx + i
                config_key = field.resolve_key(sp_idx)
                # Input ID: spt_{key_without_sp_idx}_{species_idx}
                base_key = (
                    field.key_pattern.replace(".sp{idx}", "").replace("{idx}", "").replace(".", "_")
                )
                input_id = f"spt_{base_key}_{sp_idx}"

                # Resolve value from config or default
                val = field.default
                if config and config_key in config:
                    raw = config[config_key]
                    if field.param_type in (ParamType.FLOAT, ParamType.INT):
                        try:
                            val = float(raw) if field.param_type == ParamType.FLOAT else int(raw)
                        except (ValueError, TypeError):
                            val = field.default
                    elif field.param_type == ParamType.BOOL:
                        val = str(raw).lower() in ("true", "1", "yes")
                    else:
                        val = raw

                cell_style = "text-align: center; padding: 4px;"
                if _age_based_maturity(field, config, sp_idx):
                    # No input: sync_species_inputs skips cells without one, so the schema's 50 cm
                    # default never reaches the config of a species that matures by age.
                    widget = ui.tags.span(
                        "age-based",
                        title="Matures by species.maturity.age (no maturity size set)",
                        style="color: var(--osm-text-muted); font-size: 11px;",
                    )
                elif config and is_multi_value(config.get(config_key), field):
                    # A per-stage array cannot sit in a numeric input: rendering one showed the
                    # schema default, which sync_species_inputs then wrote over the array, and the
                    # engine refused the run (EEC full sp5 size ratios). Shown read-only, with no
                    # input; edited in the Advanced tab.
                    widget = ui.tags.span(
                        config[config_key],
                        title="Per-stage values: edit in the Advanced tab",
                        class_="osm-multivalue-readonly-label",
                        style="color: var(--osm-text-muted); font-size: 11px; font-family: monospace;",
                    )
                elif config and _unrepresentable(field, config.get(config_key)):
                    # Raw text, not what the widget would show instead: the sync would write that
                    # back over a value it cannot represent ("2.3,", a "yes" switch, an enum value
                    # outside the choices). It round-trips unchanged until edited, and the
                    # validator reports it.
                    widget = ui.input_text(
                        input_id, "", value=str(config[config_key]), width="90px"
                    )
                elif field.param_type in (ParamType.FLOAT, ParamType.INT):
                    widget = ui.input_numeric(
                        input_id,
                        "",
                        value=float(val) if val is not None else 0,
                        min=field.min_val,
                        max=field.max_val,
                        step=_guess_step(field) if field.param_type == ParamType.FLOAT else 1,
                        width="90px",
                    )
                elif field.param_type == ParamType.BOOL:
                    widget = ui.input_switch(
                        input_id, "", value=bool(val) if val is not None else False
                    )
                elif field.param_type == ParamType.ENUM:
                    # See render_field's ENUM branch — choice_labels keeps
                    # the stored value (engine-readable) while showing a
                    # friendly label in the dropdown.
                    if field.choice_labels:
                        choices = {c: field.choice_labels.get(c, c) for c in (field.choices or [])}
                    else:
                        choices = {c: c for c in (field.choices or [])}
                    widget = ui.input_select(
                        input_id,
                        "",
                        choices=choices,
                        selected=str(val) if val is not None else None,
                        width="90px",
                    )
                elif field.param_type in (ParamType.FILE_PATH, ParamType.MATRIX):
                    widget = ui.tags.span(
                        "file", style="color: var(--osm-text-muted); font-size: 11px;"
                    )
                else:
                    widget = ui.input_text(input_id, "", value=str(val or ""), width="90px")

                value_cells.append(ui.tags.td(widget, style=cell_style))

            rows.append(
                ui.tags.tr(
                    param_cell,
                    *value_cells,
                    **{"data-spt-group": cat_id},
                    style="border-bottom: 1px solid var(--osm-border-dim);",
                )
            )

    body = ui.tags.tbody(*rows)
    table = ui.tags.table(
        header,
        body,
        class_="table table-sm",
        style="width: 100%; border-collapse: collapse; font-size: 12px;",
    )

    # Client-side JS for collapsing categories (no server round-trip)
    collapse_js = ui.tags.script("""
    function toggleSptCategory(catId) {
        var rows = document.querySelectorAll('[data-spt-group="' + catId + '"]');
        var header = document.querySelector('[data-spt-cat="' + catId + '"]');
        var visible = rows.length > 0 && rows[0].style.display !== 'none';
        rows.forEach(function(r) { r.style.display = visible ? 'none' : ''; });
        var span = header.querySelector('span');
        if (span) {
            var text = span.textContent;
            span.textContent = visible
                ? text.replace('\u25bc', '\u25b6')
                : text.replace('\u25b6', '\u25bc');
        }
    }
    """)

    return ui.div(
        ui.div(table, style="max-height: 600px; overflow: auto;"),
        collapse_js,
    )


def _guess_step(field: OsmoseField) -> float:
    """Guess an appropriate step value for a numeric input."""
    if field.max_val is not None and field.min_val is not None:
        range_val = field.max_val - field.min_val
        if range_val <= 1:
            return 0.01
        elif range_val <= 10:
            return 0.1
        elif range_val <= 100:
            return 1.0
        else:
            return 10.0
    return 0.1


def copy_species0_to_all(
    fields: list[OsmoseField],
    n_species: int,
    config: dict[str, str],
    input: Any,
    session: Session | None,
    start_idx: int = 0,
    show_advanced: bool = False,
) -> int:
    """Copy all species 0 input values to all other species.

    Returns the number of parameters copied.
    """
    visible = [f for f in fields if f.indexed and (show_advanced or not f.advanced)]
    copied = 0
    for field in visible:
        if field.param_type in (ParamType.FILE_PATH, ParamType.MATRIX):
            continue
        if _age_based_maturity(field, config, start_idx):
            # Species 0 matures by age: copying it means no size anywhere, or a destination that
            # keeps its size would still mature by size in Java. Decided from the config: the
            # source's size input, if any, is stale.
            for i in range(1, n_species):
                config.pop(field.resolve_key(start_idx + i), None)
            copied += 1
            continue
        # Per-stage arrays are never copied, in either direction: stage thresholds are not table
        # fields, so a single value on a staged species (or species 0's array on a species with
        # other stages) would break the engine's stage count. Decided from the config: the source
        # cell has no input, so any value read for it is stale.
        if is_multi_value(config.get(field.resolve_key(start_idx)), field):
            continue
        base_key = field.key_pattern.replace(".sp{idx}", "").replace("{idx}", "").replace(".", "_")
        src_id = f"spt_{base_key}_{start_idx}"
        try:
            src_val = getattr(input, src_id)()
        except Exception:
            continue
        if src_val is None:
            continue
        if untouched_unset(field, field.resolve_key(start_idx), config, str(src_val)):
            # Species 0 leaves this key unset: its input shows a default or a placeholder, which is
            # not species 0's value. Copying it put species.lmax = 120 on 13 EEC full species while
            # species 0 has no cap. The destinations keep what they have.
            continue

        for i in range(1, n_species):
            sp_idx = start_idx + i
            config_key = field.resolve_key(sp_idx)
            dst_id = f"spt_{base_key}_{sp_idx}"
            if is_multi_value(config.get(config_key), field):
                continue  # staged destination: left as it is (see above)

            config[config_key] = str(src_val)

            if field.param_type in (ParamType.FLOAT, ParamType.INT):
                ui.update_numeric(dst_id, value=float(src_val), session=session)
            elif field.param_type == ParamType.BOOL:
                ui.update_switch(dst_id, value=bool(src_val), session=session)
            elif field.param_type == ParamType.ENUM:
                ui.update_select(dst_id, selected=str(src_val), session=session)
            else:
                ui.update_text(dst_id, value=str(src_val), session=session)
        copied += 1
    return copied
