"""live_plotly keeps a failing chart inside the chart (UI analysis M6).

Its update runs in an effect, and an unhandled effect error closes the whole Shiny session, where
a failing ``@render_plotly`` only marked its own output. So a figure source that raises must be
turned into an error figure, and the effect must keep its dependency so a later value recovers.
"""

from __future__ import annotations

import asyncio

import plotly.graph_objects as go
from shiny import reactive
from shiny.reactive._core import flush

import ui.components.live_figure as lf


def test_failing_figure_source_does_not_escape_the_effect(monkeypatch):
    errors: list[str] = []

    def _record(exc):
        errors.append(str(exc))
        return go.Figure()

    monkeypatch.setattr(lf, "error_figure", _record)
    v = reactive.Value(0)
    calls: list[int] = []

    @reactive.calc
    def fig():
        calls.append(v())
        if v() == 1:
            raise OSError("netcdf slice unreadable")
        return go.Figure()

    lf.live_plotly("x", fig, go.Figure)
    asyncio.run(flush())  # first pass: fine
    v.set(1)
    asyncio.run(flush())  # must not raise
    assert errors == ["netcdf slice unreadable"]
    v.set(2)
    asyncio.run(flush())  # the dependency survived the failure
    assert calls[-1] == 2


def test_error_figure_names_the_cause():
    title = lf.error_figure(OSError("disk gone")).layout.title.text
    assert title == "Chart unavailable: disk gone"
