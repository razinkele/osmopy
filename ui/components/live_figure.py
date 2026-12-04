"""Update a rendered Plotly widget in place instead of rebuilding it (UI analysis M6).

``@render_plotly`` tears down and recreates the FigureWidget on every re-render, which flickers and
loses zoom state. The pattern: render the widget once, then push each new figure into it.
"""

from __future__ import annotations

import plotly.graph_objects as go


def replace_figure(widget: go.FigureWidget, fig: go.Figure) -> None:
    """Make ``widget`` show ``fig``: same traces, and a layout with nothing left from the old one.

    Assigning ``layout`` wholesale (not ``update_layout``) drops stale keys such as a previous
    chart's log axis or axis title.
    """
    widget.data = ()
    widget.add_traces(list(fig.data))
    widget.layout = fig.layout
