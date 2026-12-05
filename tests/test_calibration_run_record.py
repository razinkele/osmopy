"""The history record the Calibration page saves after a run (one builder for both algorithms, M3)."""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from ui.pages.calibration_runtime import calibration_run_record, pareto_arrays, running_best

_HANDLERS = pathlib.Path(__file__).resolve().parent.parent / "ui/pages/calibration_handlers.py"


def test_running_best_is_the_minimum_summed_objective_so_far():
    F = np.array([[3.0, 1.0], [5.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    assert running_best(F) == [4.0, 4.0, 2.0, 2.0]
    # The expression the surrogate branch used before the move, evaluation by evaluation.
    assert running_best(F) == [float(np.min(F[: i + 1].sum(axis=1))) for i in range(len(F))]


def test_running_best_keeps_failed_samples_as_inf_until_one_succeeds():
    F = np.array([[np.inf], [np.inf], [2.0], [3.0]])
    assert running_best(F) == [np.inf, np.inf, 2.0, 2.0]


def test_running_best_of_nothing_is_empty():
    assert running_best(np.zeros((0, 2))) == []


def _params():
    return [
        SimpleNamespace(key="species.k.sp0", lower_bound=0.1, upper_bound=0.9),
        SimpleNamespace(key="mortality.m.sp1", lower_bound=-1.0, upper_bound=1.0),
    ]


def test_record_has_the_shape_history_and_the_history_tab_read():
    X = np.array([[0.2, 0.0], [0.5, 0.5]])
    F = np.array([[1.0, 2.0], [0.5, 1.0]])
    rec = calibration_run_record(
        algorithm="nsga2",
        free_params=_params(),
        pop_size=10,
        generations=20,
        n_parallel=4,
        objectives={"biomass_rmse": True, "diet_distance": False, "banded_loss": {"enabled": True}},
        X=X,
        F=F,
        n_evaluations=200,
        duration_seconds=12,
        objective_names=["Biomass RMSE", "Banded Loss"],
        convergence=[3.0, 1.5],
        timestamp="2026-12-05T21:00:00",
    )
    assert rec == {
        "version": 1,
        "timestamp": "2026-12-05T21:00:00",
        "algorithm": "nsga2",
        "settings": {"population_size": 10, "generations": 20, "n_parallel": 4},
        "parameters": [
            {"key": "species.k.sp0", "lower": 0.1, "upper": 0.9},
            {"key": "mortality.m.sp1", "lower": -1.0, "upper": 1.0},
        ],
        "objectives": {
            "biomass_rmse": True,
            "diet_distance": False,
            "banded_loss": {"enabled": True},
        },
        "results": {
            "best_objective": 1.5,
            "n_evaluations": 200,
            "duration_seconds": 12,
            "objective_names": ["Biomass RMSE", "Banded Loss"],
            "convergence": [[0, 3.0], [1, 1.5]],
            "pareto_X": [[0.2, 0.0], [0.5, 0.5]],
            "pareto_F": [[1.0, 2.0], [0.5, 1.0]],
        },
    }
    # Plain Python types throughout, so the record serialises as JSON.
    assert isinstance(rec["results"]["best_objective"], float)
    assert isinstance(rec["results"]["pareto_X"][0][0], float)


def test_record_gets_a_timestamp_when_none_is_given():
    rec = calibration_run_record(
        algorithm="surrogate",
        free_params=[],
        pop_size=10,
        generations=0,
        n_parallel=1,
        objectives={},
        X=np.zeros((1, 1)),
        F=np.ones((1, 1)),
        n_evaluations=1,
        duration_seconds=0,
        objective_names=[],
        convergence=[1.0],
    )
    assert rec["timestamp"][:2] == "20" and "T" in rec["timestamp"]


def _start_optimization() -> ast.FunctionDef:
    for node in ast.walk(ast.parse(_HANDLERS.read_text())):
        if isinstance(node, ast.FunctionDef) and node.name == "_start_optimization_with_params":
            return node
    raise AssertionError("_start_optimization_with_params not found")


def test_every_save_in_the_calibration_workers_goes_through_the_shared_builder():
    saves = [
        node
        for node in ast.walk(_start_optimization())
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "save_run"
    ]
    algorithms = []
    for call in saves:
        (arg,) = call.args
        assert isinstance(arg, ast.Call) and ast.unparse(arg.func) == "calibration_run_record"
        algorithms += [ast.unparse(k.value) for k in arg.keywords if k.arg == "algorithm"]
    assert sorted(algorithms) == ["'nsga2'", "'surrogate'"]


def test_the_nsga2_worker_posts_and_saves_the_2d_arrays():
    src = ast.unparse(_start_optimization())
    assert "X, F = pareto_arrays(res.X, res.F)" in src
    assert "post_results(X=X, F=F)" in src
    assert "X=res.X" not in src and "F=res.F" not in src


def test_pareto_arrays_turn_a_single_solution_into_one_row():
    X, F = pareto_arrays(np.array([0.3, 0.7]), np.array([1.5]))
    assert X.shape == (1, 2) and F.shape == (1, 1)
    X2, F2 = pareto_arrays(np.ones((4, 2)), np.ones((4, 3)))
    assert X2.shape == (4, 2) and F2.shape == (4, 3)


def test_a_single_objective_nsga2_result_makes_a_record():
    """pymoo returns 1-D X and F for one objective (banded loss alone): the save used to fail."""
    from pymoo.algorithms.moo.nsga2 import NSGA2  # type: ignore[import-untyped]
    from pymoo.core.problem import ElementwiseProblem  # type: ignore[import-untyped]
    from pymoo.optimize import minimize  # type: ignore[import-untyped]

    class _Bowl(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=2, n_obj=1, xl=0.0, xu=1.0)

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = [float((x**2).sum())]

    res = minimize(_Bowl(), NSGA2(pop_size=10), ("n_gen", 3), seed=1, verbose=False)
    assert np.ndim(res.X) == 1 and np.ndim(res.F) == 1  # the shape that broke the save

    X, F = pareto_arrays(res.X, res.F)
    rec = calibration_run_record(
        algorithm="nsga2",
        free_params=_params(),
        pop_size=10,
        generations=3,
        n_parallel=1,
        objectives={"banded_loss": {"enabled": True}},
        X=X,
        F=F,
        n_evaluations=30,
        duration_seconds=0,
        objective_names=["Banded Loss"],
        convergence=[],
    )
    assert rec["results"]["best_objective"] == pytest.approx(float(res.F[0]))
    assert len(rec["results"]["pareto_X"]) == 1 and len(rec["results"]["pareto_X"][0]) == 2
