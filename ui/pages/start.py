"""Start page: the landing tab. Pick and load a model, then follow the next steps.

The model picker used to live inside the Domain page's "Grid Type" card, where a new user would
not look for their first action (docs/ui_improvement_analysis_2026-12-01.md, H5). Its input IDs
(`load_example`, `btn_example_info`, `btn_load_example`) are unchanged, so the handlers stay in
`ui/pages/grid.py`'s server: the app has no Shiny modules, all inputs share one namespace.
"""

from shiny import ui

from osmose.demo import demo_info, list_demos

# (nav value, step title, what to do there)
_STEPS: tuple[tuple[str, str, str], ...] = (
    ("grid", "Review the domain", "Grid, land mask and maps for the loaded model."),
    ("setup", "Review the species", "Growth, reproduction and mortality, species by species."),
    ("run", "Run a simulation", "Pick an engine and the number of years, then run."),
    ("results", "Explore the results", "Biomass, catches, diets and maps from the last run."),
)


def _go_to(nav_value: str) -> str:
    """Client-side tab switch: click the nav pill, exactly as a user would."""
    return (
        "var l = document.querySelector('.nav-pills .nav-link[data-value=\"" + nav_value + "\"]');"
        " if (l) l.click();"
    )


def model_choices() -> dict[str, str]:
    return {
        "": "— Select model —",
        **{
            d: (demo_info(d) or {}).get("title") or d.replace("_", " ").title()
            for d in list_demos()
        },
    }


def start_ui():
    picker = ui.card(
        ui.card_header("1 · Choose a model"),
        ui.input_select(
            "load_example",
            "Model selection",
            choices=model_choices(),
            selected="",
            width="100%",
        ),
        ui.div(
            ui.input_action_button(
                "btn_example_info", "ℹ Info", class_="osm-model-info-btn text-nowrap"
            ),
            ui.input_action_button("btn_load_example", "Load", class_="btn-primary"),
            class_="d-flex gap-2",
        ),
        ui.div(
            "Info describes the model, its data and where its parameters come from. "
            "Want to name and save it? Use Scenarios → + New Scenario.",
            class_="text-muted small mt-2",
        ),
    )
    steps = ui.card(
        ui.card_header("Then"),
        ui.tags.ol(
            *[
                ui.tags.li(
                    ui.tags.button(
                        title,
                        type="button",
                        class_="btn btn-link p-0 osm-start-step",
                        onclick=_go_to(value),
                    ),
                    ui.div(hint, class_="text-muted small"),
                    class_="mb-2",
                )
                for value, title, hint in _STEPS
            ],
            start="2",
            class_="ps-3 mb-0",
        ),
    )
    return ui.div(
        ui.layout_columns(picker, steps, col_widths=[7, 5]),
        class_="osm-start-page",
    )
