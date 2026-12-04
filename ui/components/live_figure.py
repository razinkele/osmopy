"""Update a rendered Plotly widget in place instead of rebuilding it (UI analysis M6).

``@render_plotly`` tears down and recreates the FigureWidget on every re-render, which flickers and
loses zoom state. The pattern: render the widget once, then push each new figure into it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import plotly.graph_objects as go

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


def live_plotly(
    output_id: str,
    figure: Callable[[], go.Figure],
    empty: Callable[[], go.Figure],
):
    """Register a Plotly output that is rendered once and then updated in place.

    ``figure`` is the reactive source (usually a ``@reactive.calc``). Before it can produce a
    figure (it raises a SilentException while nothing is loaded) the output shows ``empty()``;
    without that fallback an isolated render would never appear at all.
    """
    from shiny import reactive
    from shiny.types import SilentException
    from shinywidgets import render_plotly

    def _render():
        with reactive.isolate():
            try:
                return go.FigureWidget(figure())
            except SilentException:
                return go.FigureWidget(empty())

    _render.__name__ = output_id
    renderer = render_plotly(_render)

    @reactive.effect
    def _push() -> None:
        fig = figure()
        widget = renderer.widget
        if widget is None:  # the effect can run before the first render; try again shortly
            reactive.invalidate_later(0.25)
            return
        replace_figure(widget, fig)

    return renderer
