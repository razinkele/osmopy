"""Calibration worker inputs moved out of the handlers (UI analysis M3, fifth step)."""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from ui.pages.calibration_runtime import (
    evaluate_sensitivity_samples,
    failed_samples,
    history_view,
    optional_jar,
    stage_calibration_config,
    top_candidates,
)

_HANDLERS = pathlib.Path(__file__).resolve().parent.parent / "ui/pages/calibration_handlers.py"


def test_optional_jar_is_the_path_when_it_exists(tmp_path):
    jar = tmp_path / "osmose.jar"
    assert optional_jar(jar) is None
    assert optional_jar(str(jar)) is None
    jar.write_bytes(b"")
    assert optional_jar(str(jar)) == jar


def test_stage_writes_the_config_and_copies_data_files_from_a_source_dir(tmp_path):
    copied = []
    work_dir, base = stage_calibration_config(
        {"simulation.nspecies": "1"},
        tmp_path,
        None,
        prefix="osmose_test_",
        copy_data_files=lambda cfg, src, dst: copied.append((src, dst)),
    )
    try:
        assert work_dir.name.startswith("osmose_test_")
        assert base == work_dir / "config" / "osm_all-parameters.csv"
        assert base.exists()
        assert copied == [(tmp_path, work_dir / "config")]
    finally:
        shutil.rmtree(work_dir)


def test_stage_skips_the_copy_without_a_source_dir(tmp_path):
    def _fail(*_):
        raise AssertionError("no source dir: nothing to copy")

    for source in (None, tmp_path / "missing"):
        work_dir, base = stage_calibration_config(
            {"simulation.nspecies": "1"},
            source,
            None,
            prefix="osmose_test_",
            copy_data_files=_fail,
        )
        assert base.exists()
        shutil.rmtree(work_dir)


def test_top_candidates_are_the_lowest_summed_objectives_best_first():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    F = np.array([[3.0, 3.0], [1.0, 0.5], [2.0, 2.0], [0.1, 0.1]])
    np.testing.assert_array_equal(top_candidates(X, F, 2), [[3.0], [1.0]])
    assert len(top_candidates(X, F, 10)) == 4


def test_history_view_of_an_nsga2_record():
    view = history_view(
        {
            "timestamp": "2026-12-06T12:00:00",
            "parameters": [{"key": "species.k.sp0"}, "mortality.m.sp1"],
            "results": {
                "pareto_X": [[0.1, 0.2]],
                "pareto_F": [[1.0]],
                "convergence": [[0, 3.0], [1, 2.0]],
            },
        }
    )
    assert view["keys"] == ["species.k.sp0", "mortality.m.sp1"]
    assert view["names"] == ["sp0", "sp1"]
    np.testing.assert_array_equal(view["X"], [[0.1, 0.2]])
    np.testing.assert_array_equal(view["F"], [[1.0]])
    assert view["convergence"] == [3.0, 2.0]
    assert view["banner"] == "Viewing historical run from 2026-12-06T12:00:00"


def test_history_view_without_a_front():
    view = history_view({"timestamp": "t", "parameters": [], "results": {}})
    assert view["X"] is None and view["F"] is None and view["convergence"] == []


class _Problem:
    """Scores a sample as its first value; a negative first value fails the run."""

    def __init__(self):
        self.cleaned: list[int] = []
        self.seen: list[dict] = []

    def _run_single(self, overrides, run_id):
        self.seen.append(overrides)
        x = float(next(iter(overrides.values())))
        if x < 0:
            raise subprocess.TimeoutExpired("osmose", 1)
        return [x, 2 * x]

    def cleanup_run(self, run_id):
        self.cleaned.append(run_id)


def test_sensitivity_samples_fail_to_inf_and_every_run_is_cleaned_up():
    prob = _Problem()
    samples = np.array([[1.0, 5.0], [-1.0, 5.0], [3.0, 5.0]])
    Y = evaluate_sensitivity_samples(prob, ["a", "b"], samples, n_obj=2)
    np.testing.assert_array_equal(Y, [[1.0, 2.0], [np.inf, np.inf], [3.0, 6.0]])
    assert prob.cleaned == [0, 1, 2]
    assert prob.seen[0] == {"a": "1.0", "b": "5.0"}


def test_sensitivity_samples_with_one_objective_are_one_column():
    Y = evaluate_sensitivity_samples(_Problem(), ["a"], np.array([[2.0], [4.0]]), n_obj=1)
    assert Y.shape == (2, 1)
    np.testing.assert_array_equal(Y.sum(axis=1), [2.0, 4.0])


def test_an_unexpected_error_is_not_swallowed():
    class _Broken(_Problem):
        def _run_single(self, overrides, run_id):
            raise ValueError("bug")

    prob = _Broken()
    with pytest.raises(ValueError):
        evaluate_sensitivity_samples(prob, ["a"], np.array([[1.0]]), n_obj=1)
    assert prob.cleaned == [0]


def test_failed_samples_threshold_is_more_than_a_tenth():
    Y = np.ones((20, 1))
    assert failed_samples(Y) == (0, False)
    Y[:2] = np.inf
    assert failed_samples(Y) == (2, False)  # exactly 10%: still reported
    Y[:3] = np.inf
    assert failed_samples(Y) == (3, True)
    assert failed_samples(np.zeros((0, 1))) == (0, False)
    # One objective as a flat vector counts per sample too, not as one row.
    assert failed_samples(np.array([np.inf, np.inf, np.inf, 1.0, 1.0])) == (3, True)


def test_the_handlers_use_the_shared_helpers():
    src = _HANDLERS.read_text()
    assert "mkdtemp" not in src and "_raw_jar" not in src
    assert src.count("stage_calibration_config(") == 3
    assert src.count("optional_jar(") == 3
    assert "history_view(load_run(" in src
    assert "evaluate_sensitivity_samples(" in src and "failed_samples(Y)" in src
