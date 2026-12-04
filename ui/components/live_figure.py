"""Update a rendered Plotly widget in place instead of rebuilding it (UI analysis M6).

``@render_plotly`` tears down and recreates the FigureWidget on every re-render, which flickers and
loses zoom state. The pattern: render the widget once, then push each new figure into it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import plotly.graph_objects as go

from osmose.logging import setup_logging

_log = setup_logging("osmose.live_figure")

if TYPE_CHECKING:
    from collections.abc import Callable


def replace_figure(widget: go.FigureWidget, fig: go.Figure) -> None:
    """Make ``widget`` show ``fig``: same traces, and a layout with nothing left from the old one.

    Assigning ``layout`` wholesale (not ``update_layout``) drops stale keys such as a previous
    chart's log axis or axis title.
    """
    widget.data = ()
    widget.add_traces(list(fig.data))
    widget.layout = fig.layout


def error_figure(exc: BaseException) -> go.Figure:
    """An empty chart whose title says why the real one could not be drawn."""
    return go.Figure(layout={"template": "osmose", "title": f"Chart unavailable: {exc}"})


def live_plotly(
    output_id: str,
    figure: Callable[[], go.Figure],
    empty: Callable[[], go.Figure],
):
    """Register a Plotly output that is rendered once and then updated in place.

    ``figure`` is the reactive source (usually a ``@reactive.calc``). Before it can produce a
    figure (it raises a SilentException while nothing is loaded) the output shows ``empty()``;
    without that fallback an isolated render would never appear at all.

    While the output is hidden (another tab, or not yet shown) nothing is computed: Shiny
    suspends a hidden ``@render_plotly``, but an effect is never suspended, so without this gate
    every chart on every tab would be built at session start and on each change.
    """
    from shiny import reactive
    from shiny.session import get_current_session
    from shiny.types import SilentException
    from shinywidgets import render_plotly

    session = get_current_session()
    hidden_key = None
    if session is not None:
        hidden_key = f".clientdata_output_{session.ns(output_id)}_hidden"

    def _render():
        with reactive.isolate():
            try:
                return go.FigureWidget(figure())
            except SilentException:
                return go.FigureWidget(empty())
            except Exception as exc:
                _log.warning("Chart %s failed: %s", output_id, exc)
                return go.FigureWidget(error_figure(exc))

    _render.__name__ = output_id
    renderer = render_plotly(_render)

    @reactive.effect
    def _push() -> None:
        if session is not None and hidden_key is not None:
            inputs = session.root_scope().input
            # Both reads are reactive: this reruns when the browser reports or shows the output.
            if hidden_key not in inputs or inputs[hidden_key]():
                return
        try:
            fig = figure()
        except SilentException:
            raise
        except Exception as exc:  # an effect error would close the session; keep it in the chart
            _log.warning("Chart %s failed: %s", output_id, exc)
            fig = error_figure(exc)
        widget = renderer.widget
        if widget is None:  # the effect can run before the first render; try again shortly
            reactive.invalidate_later(0.25)
            return
        replace_figure(widget, fig)

    return renderer
