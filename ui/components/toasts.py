"""Actionable completion toasts (shiny >= 1.9 ``ui.toast``).

Reserved for the few events a user waits on, where the toast carries a next step or the
failure: a run finishing or failing, and a calibration, validation or sensitivity analysis
finishing or failing (UI analysis M4). Routine confirmations stay on ``ui.notification_show``.
"""

from __future__ import annotations

from shiny import ui


def _goto_tab_link(tab: str, label: str, subtabs: tuple[tuple[str, str], ...] = ()) -> ui.Tag:
    """A link that switches the sidebar to ``tab``, then each nested navset ``(id, value)``."""
    steps = [f"document.querySelector(\".nav-pills .nav-link[data-value='{tab}']\")?.click();"]
    for nav_id, value in subtabs:
        steps.append(
            f"document.querySelector(\"#{nav_id} .nav-link[data-value='{value}']\")?.click();"
        )
    # nested navsets render inside the tab just shown: give each click a tick
    js = "".join(f"setTimeout(function(){{{s}}}, {i * 150});" for i, s in enumerate(steps))
    return ui.tags.a(label, href="#", onclick=js + "return false;", class_="osm-toast-action")


def pareto_front_size(F) -> int:
    """Number of non-dominated rows of an objective matrix (all objectives minimised)."""
    import numpy as np

    F = np.atleast_2d(np.asarray(F, dtype=float))
    if F.size == 0:
        return 0
    n = len(F)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        others = F[np.arange(n) != i]
        dominated[i] = bool(np.any(np.all(others <= F[i], axis=1) & np.any(others < F[i], axis=1)))
    return int((~dominated).sum())


def completion_toast(
    title: str,
    body: str,
    *,
    tab: str | None = None,
    subtabs: tuple[tuple[str, str], ...] = (),
    action: str = "Open",
    ok: bool = True,
):
    """Build the toast; ``tab`` (+ nested ``subtabs``) adds a link that navigates there."""
    children: list = [ui.tags.div(body)]
    if tab:
        children.append(ui.tags.div(_goto_tab_link(tab, action, subtabs), class_="mt-2"))
    return ui.toast(
        *children,
        header=title,
        type="success" if ok else "danger",
        duration_s=12 if ok else 20,
        position="bottom-right",
    )


def show_completion_toast(*args, **kwargs) -> None:
    ui.show_toast(completion_toast(*args, **kwargs))


_CAL_RESULTS = (("cal_groups", "Results"),)


def calibration_outcome_toast(kind: str, payload):
    """The toast for a Calibration-page worker outcome a user waits on, else None.

    ``kind`` is the message kind the worker posted (``CalibrationMessageQueue``): ``error``
    (a calibration, pre-flight, validation or sensitivity worker failed; all but the
    calibration workers prefix their messages), ``validation`` (the multi-seed ranking) or
    ``sensitivity``. A failure shows the first 300 characters; the full message stays in the
    page's status line.
    """
    if kind == "error":
        text = str(payload)
        if text.startswith("Validation"):
            title = "Validation failed"
        elif text.startswith("Sensitivity"):
            title = "Sensitivity analysis failed"
        elif text.startswith("Pre-flight"):
            title = "Pre-flight check failed"
        else:
            title = "Calibration failed"
        return completion_toast(title, text[:300], ok=False)
    if kind == "validation":
        n = len(payload.get("rankings", [])) if isinstance(payload, dict) else 0
        return completion_toast(
            "Validation finished",
            f"{n} candidate(s) ranked across seeds.",
            tab="calibration",
            subtabs=(*_CAL_RESULTS, ("cal_results_tabs", "Best Parameters")),
            action="View ranking →",
        )
    if kind == "sensitivity":
        return completion_toast(
            "Sensitivity analysis finished",
            "Sobol indices are ready.",
            tab="calibration",
            subtabs=(*_CAL_RESULTS, ("cal_results_tabs", "Sensitivity")),
            action="View indices →",
        )
    return None


def show_calibration_outcome(kind: str, payload) -> None:
    """Show ``calibration_outcome_toast`` for ``kind``, when it has one."""
    toast = calibration_outcome_toast(kind, payload)
    if toast is not None:
        ui.show_toast(toast)
