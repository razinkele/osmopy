"""The Run page's status panels as pure view builders (UI analysis M3, tenth step).

The renderers in ``run`` keep their reactive reads, in the same order, and their early exits;
everything they show is built here from plain values, so it can be tested without a session.
Text goes into ``ui.tags`` unescaped: htmltools escapes it once.
"""

from __future__ import annotations

from shiny import ui

from osmose.engine_capabilities import EngineCapability
from osmose.live_movement import MovementSnapshot, format_progress_label
from ui.styles import STYLE_CONSOLE

CONSOLE_LINES = 200  # the console shows the last this-many log lines


def live_status_view(status: str, snap: MovementSnapshot | None, note: str):
    """One line under the live map: status, model date, step, school cap and layer note."""
    prog = f"step {snap.step + 1}/{snap.n_steps}" if snap is not None else ""
    extra = ""
    if snap is not None and snap.truncated:
        extra = f" — showing {snap.sp_id.size} of {snap.n_total} schools"
    suffix = f" · {note}" if note else ""
    date = f" · {snap.date_label}" if snap is not None and snap.date_label else ""
    return ui.p(f"{status}{date} {prog}{extra}{suffix}".strip())


def engine_capability_view(cap: EngineCapability | None):
    """What the active engine will and won't populate for the loaded config (None: no config)."""
    if cap is None:
        return ui.p("Load a configuration to see engine capabilities.", class_="text-muted")
    if not cap.can_run:
        return ui.div(
            ui.tags.strong("This engine can't run this configuration. "),
            cap.block_reason or "",
            class_="alert alert-warning",
        )
    populated = ", ".join(cap.pages_populated) or "—"
    empty = ", ".join(cap.pages_empty) or "—"
    return ui.div(
        ui.p(ui.tags.strong("Will populate: "), populated),
        ui.p(ui.tags.strong("Won't populate (this engine): "), empty, class_="text-muted"),
        ui.p(cap.notable_outputs, class_="small text-muted"),
    )


def _percent(done: int, n: int) -> int:
    return round(done / n * 100) if n else 0


def run_progress_view(done: int, n: int, ndt: int):
    """Progress bar with its step/year label underneath."""
    label = format_progress_label(done, n, ndt)
    pct = _percent(done, n)
    # The label must be a SIBLING of the .progress track, not a child: Bootstrap 5
    # .progress is display:flex; overflow:hidden, so a nested <small> gets clipped.
    return ui.div(
        ui.div(
            ui.div(
                f"{pct}%",
                class_="progress-bar",
                role="progressbar",
                style=f"width: {pct}%",
            ),
            class_="progress mb-1",
        ),
        ui.tags.small(label, class_="text-muted"),
    )


def run_console_view(lines: list[str], prog: tuple | None):
    """The console: the last log lines, then the step line while a run reports progress."""
    text = "\n".join(lines[-CONSOLE_LINES:]) if lines else ""
    if prog is not None:
        done, n, _elapsed = prog
        prog_line = f"running · step {done}/{n} ({_percent(done, n)}%)"
        text = f"{text}\n{prog_line}" if text else prog_line
    if not text:
        text = "No output yet. Click 'Start Run' to begin."
    return ui.tags.pre(text, style=STYLE_CONSOLE)
