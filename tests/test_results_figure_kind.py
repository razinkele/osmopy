"""The Results chart's choice of figure is a pure helper (UI analysis M3, seventh step).

``_results_figure`` in ui/pages/results.py keeps its input reads, data loading and figure
builders; which figure a result type gets, and its title and value column, live in
ui/pages/results_helpers.py.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from osmose.ensemble import ENSEMBLE_OUTPUT_TYPES
from ui.pages.results_helpers import (
    RESULT_TITLES,
    STRUCTURED_RESULT_TYPES,
    result_title,
    result_value_column,
    results_figure_kind,
)

RESULTS = Path(__file__).resolve().parents[1] / "ui" / "pages" / "results.py"


@pytest.mark.parametrize(
    ("rtype", "kind"),
    [
        ("diet", "diet"),
        ("biomass_by_age", "structured"),
        ("yield_by_size", "structured"),
        ("biomass_by_tl", "structured"),
        ("mortality_rate", "mortality_rate"),
        ("size_spectrum", "size_spectrum"),
        ("sheldon_spectrum", "community"),
        ("abc_curve", "community"),
        ("biomass", "timeseries"),
        ("trophic", "timeseries"),
        ("carbon_faecal", "timeseries"),
        ("something_new", "timeseries"),
    ],
)
def test_each_type_gets_its_figure(rtype, kind):
    assert results_figure_kind(rtype, False, ENSEMBLE_OUTPUT_TYPES) == kind


def test_ensemble_only_when_on_and_aggregatable():
    aggregatable = "biomass"
    assert aggregatable in ENSEMBLE_OUTPUT_TYPES
    assert results_figure_kind(aggregatable, True, ENSEMBLE_OUTPUT_TYPES) == "ensemble"
    assert results_figure_kind(aggregatable, False, ENSEMBLE_OUTPUT_TYPES) != "ensemble"
    # a type without replicate aggregation ignores ensemble mode
    assert "abc_curve" not in ENSEMBLE_OUTPUT_TYPES
    assert results_figure_kind("abc_curve", True, ENSEMBLE_OUTPUT_TYPES) == "community"
    assert results_figure_kind("diet", True, frozenset()) == "diet"


def test_titles_and_columns():
    assert result_title("yield") == "Yield (Catch)"
    assert result_title("abc_curve") == "ABC (W-statistic)"
    assert result_title("unknown_thing") == "Unknown_Thing"
    assert result_value_column("trophic") == "meanTL"
    assert result_value_column("biomass_by_age") == "value"
    assert result_value_column("yield_n") == "yieldN"
    # a type with no entry is its own column (make_timeseries_chart melts wide data on a miss)
    assert result_value_column("unknown_thing") == "unknown_thing"
    assert STRUCTURED_RESULT_TYPES <= set(RESULT_TITLES)


def _results_figure_fn() -> ast.FunctionDef:
    tree = ast.parse(RESULTS.read_text())
    return next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_results_figure"
    )


def test_the_chart_decides_through_the_helpers():
    fn = _results_figure_fn()
    called = {
        n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert {"results_figure_kind", "result_title", "result_value_column"} <= called
    # the time-series figure takes its column and title from the helpers
    (chart,) = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "make_timeseries_chart"
    ]
    assert ast.unparse(chart.args[1]) == "result_value_column(rtype)"
    assert ast.unparse(chart.args[2]) == "result_title(rtype)"
    # no lookup tables or type sets rebuilt inside the closure
    assert not [n for n in ast.walk(fn) if isinstance(n, ast.Dict) and len(n.keys) > 3]
    assert not [n for n in ast.walk(fn) if isinstance(n, ast.Set)]
    # the branches test the kind, not the type sets
    compared = [
        n.comparators[0].value
        for n in ast.walk(fn)
        if isinstance(n, ast.Compare)
        and isinstance(n.left, ast.Name)
        and n.left.id == "kind"
        and isinstance(n.comparators[0], ast.Constant)
    ]
    assert set(compared) == {
        "ensemble",
        "diet",
        "structured",
        "mortality_rate",
        "size_spectrum",
        "community",
    }


def test_an_empty_ensemble_falls_back_to_the_types_own_figure():
    """With no replicate data the chart asks again without ensemble mode.

    mortality_rate is aggregatable AND has its own figure, so skipping the re-ask would draw it
    as a plain time series.
    """
    assert "mortality_rate" in ENSEMBLE_OUTPUT_TYPES
    assert results_figure_kind("mortality_rate", True, ENSEMBLE_OUTPUT_TYPES) == "ensemble"
    assert results_figure_kind("mortality_rate", False, ENSEMBLE_OUTPUT_TYPES) == "mortality_rate"

    fn = _results_figure_fn()
    ensemble_branch = next(
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Compare)
        and isinstance(n.test.left, ast.Name)
        and n.test.left.id == "kind"
        and getattr(n.test.comparators[0], "value", None) == "ensemble"
    )
    reasks = [
        n
        for n in ast.walk(ensemble_branch)
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", None) == "kind"
        and isinstance(n.value, ast.Call)
        and getattr(n.value.func, "id", None) == "results_figure_kind"
        and isinstance(n.value.args[1], ast.Constant)
        and n.value.args[1].value is False
    ]
    assert len(reasks) == 1
