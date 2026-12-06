# ui/pages/calibration_runtime.py
"""Calibration run plumbing without Shiny state.

The message queue, worker and weight clamps, the progress callback and the run records
(moved out of ``calibration_handlers`` for UI analysis M3).
"""

from __future__ import annotations

import logging
import queue as _queue_mod
import subprocess
import tempfile
import time
from collections.abc import Callable
from datetime import UTC
from pathlib import Path
from typing import Any

import numpy as np
from shiny.types import SilentException

from osmose.logging import setup_logging

_log = setup_logging("osmose.calibration.ui")
logger = logging.getLogger("osmose.ui.calibration_dashboard")


class CalibrationMessageQueue:
    """Thread-safe message queue for calibration thread -> UI communication."""

    def __init__(self):
        self._q: _queue_mod.Queue = _queue_mod.Queue()

    def post_status(self, msg: str) -> None:
        self._q.put(("status", msg))

    def post_history_append(self, value: float) -> None:
        self._q.put(("history_append", value))

    def post_results(self, X, F) -> None:
        self._q.put(("results", (X, F)))

    def post_error(self, msg: str) -> None:
        self._q.put(("error", msg))

    def post_sensitivity(self, result) -> None:
        self._q.put(("sensitivity", result))

    def post_validation(self, result) -> None:
        self._q.put(("validation", result))

    def post_history_saved(self) -> None:
        self._q.put(("history_saved", None))

    def post_preflight(self, result) -> None:
        self._q.put(("preflight", result))

    def post_preflight_error(self, exc) -> None:
        self._q.put(("preflight_error", exc))

    def post_surrogate_optimum(self, optimum) -> None:
        self._q.put(("surrogate_optimum", optimum))

    def pending(self) -> bool:
        """True while a message waits to be drained (the poll's idle gate reads this)."""
        return not self._q.empty()

    def drain(self) -> list[tuple]:
        msgs = []
        while True:
            try:
                msgs.append(self._q.get_nowait())
            except _queue_mod.Empty:
                break
        return msgs


def message_poll_tick(msg_queue: CalibrationMessageQueue, now: float) -> float:
    """The calibration message poll's check value: ``now`` while a message waits, else 0.0.

    The poll re-runs its drain only when this value changes, so an idle page (nothing queued)
    returns the same constant every 0.5 s and never invalidates. It used to return the time
    unconditionally: two invalidations a second per connected browser, idle or not
    (docs/ui_improvement_analysis_2026-12-01.md, H1 on the Calibration page).
    """
    return now if msg_queue.pending() else 0.0


def _clamp_int(value: int, lo: int, hi: int, name: str) -> int:
    """Validate integer is within [lo, hi]; raises ValueError if not."""
    if value < lo or value > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


def _all_picklable(objective_fns: list) -> bool:
    import pickle

    try:
        pickle.dumps(objective_fns)
        return True
    except Exception:
        _log.info("Some objectives are not picklable — NSGA-II falls back to the thread backend")
        return False


def _resolve_optimum_weights(input, n_obj: int) -> list[float] | None:
    """Read the weights inputs if mode=='weighted', else return None.

    Returns None for the Pareto path. Returns a list of non-negative
    floats for the Weighted path. If any weight input is not yet
    rendered (SilentException, e.g. the @render.ui for weights hasn't
    flushed yet, or n_obj shrank mid-run), falls back to None rather
    than halting silently — matches the preflight_fix_N pattern at
    calibration_handlers.py:815-819.
    """

    mode = getattr(input, "cal_optimum_mode", lambda: "pareto")()
    if mode != "weighted":
        return None
    weights: list[float] = []
    for i in range(n_obj):
        try:
            raw = getattr(input, f"cal_weight_{i}")()
        except SilentException:
            return None
        try:
            weights.append(float(raw or 0.0))
        except (TypeError, ValueError):
            return None
    return weights


def _clamp_n_workers(requested: int | None, cpu: int | None) -> int:
    """Clamp a user-supplied worker count into [1, max(1, cpu)].

    None or non-positive input → 1 (sequential, the library default).
    ``cpu`` is ``os.cpu_count()`` which returns None on some platforms;
    fall back to 1 in that case.
    """
    ceiling = max(1, cpu) if cpu else 1
    if requested is None:
        return 1
    try:
        n = int(requested)
    except (TypeError, ValueError):
        return 1
    if n < 1:
        return 1
    return min(n, ceiling)


def _make_progress_callback(
    cal_history_append,
    cancel_check,
    *,
    checkpoint_path: Path | None = None,
    phase: str = "unknown",
    param_keys: list[str] | None = None,
    bounds: list[tuple[float, float]] | None = None,
    banded_residuals_accessor=None,
    banded_targets: dict[str, tuple[float, float]] | None = None,
):
    """Create a pymoo callback that feeds cal_history AND writes a checkpoint.

    The existing in-memory chart feed is preserved (cal_history_append); the
    new write is additive and wrapped in try/except so a disk failure cannot
    regress the convergence chart. See spec §6 runner table (NSGA-II row).
    """
    import logging
    from datetime import datetime

    from pymoo.core.callback import Callback  # type: ignore[import-untyped]

    logger = logging.getLogger("osmose.ui.calibration_dashboard")
    state = {
        "gen": 0,
        "best_fun_seen": float("inf"),
        "gens_since_improvement": 0,
        "start_time": time.time(),
    }

    class _ProgressCallback(Callback):
        def __init__(self):
            super().__init__()

        def notify(self, algorithm: Any):
            if cancel_check():
                algorithm.termination.force_termination = True
                return
            F = algorithm.opt.get("F")
            best = float(np.min(F.sum(axis=1)))
            cal_history_append(best)  # existing — MUST run first

            if checkpoint_path is None or param_keys is None or bounds is None:
                return

            state["gen"] += 1
            prior_best = state["best_fun_seen"]
            if best < prior_best:
                state["best_fun_seen"] = best
                state["gens_since_improvement"] = 0
            else:
                state["gens_since_improvement"] += 1

            # Path B: in-process single-threaded → no re-eval needed.
            if banded_residuals_accessor is None or banded_targets is None:
                residuals_tuple = None
            else:
                residuals_tuple = banded_residuals_accessor()

            if residuals_tuple is None:
                if banded_targets is None:
                    proxy_source = "objective_disabled"
                else:
                    proxy_source = "not_implemented"
                    logger.warning(
                        "NSGA-II checkpoint at gen %d: banded_residuals_accessor "
                        "returned None despite banded-loss being configured "
                        "(proxy_source=not_implemented; cause=accessor_returned_none).",
                        state["gen"],
                    )
                per_species_residuals = None
                per_species_sim_biomass = None
                species_labels = None
            else:
                species_labels, per_species_residuals, per_species_sim_biomass = residuals_tuple
                proxy_source = "banded_loss"

            best_x = algorithm.opt.get("X")[0]
            best_x_log10 = tuple(float(v) for v in best_x)

            try:
                from osmose.calibration.checkpoint import (
                    CalibrationCheckpoint,
                    write_checkpoint,
                )

                ckpt = CalibrationCheckpoint(
                    optimizer="nsga2",
                    phase=phase,
                    generation=state["gen"],
                    generation_budget=None,
                    best_fun=best,
                    per_species_residuals=per_species_residuals,
                    per_species_sim_biomass=per_species_sim_biomass,
                    species_labels=species_labels,
                    best_x_log10=best_x_log10,
                    best_parameters={k: float(10.0**v) for k, v in zip(param_keys, best_x_log10)},
                    param_keys=tuple(param_keys),
                    bounds_log10={
                        k: (float(lo), float(hi)) for k, (lo, hi) in zip(param_keys, bounds)
                    },
                    gens_since_improvement=state["gens_since_improvement"],
                    elapsed_seconds=time.time() - state["start_time"],
                    timestamp_iso=datetime.now(UTC).isoformat(),
                    banded_targets=banded_targets,
                    proxy_source=proxy_source,
                )
                write_checkpoint(checkpoint_path, ckpt)
            except (OSError, TypeError, ValueError) as e:
                logger.warning(
                    "NSGA-II checkpoint write failed at gen %d: %s",
                    state["gen"],
                    e,
                )

    return _ProgressCallback()


def _save_run_for_nsga2(payload, X, F, phase: str, param_keys: list[str]) -> None:
    """Thin NSGA-II-side wrapper around _save_run_safe in history.py.

    Mirrors _save_run_for_de in scripts/calibrate_baltic.py.
    """
    import logging
    from datetime import datetime

    from osmose.calibration.history import _save_run_safe

    logger = logging.getLogger("osmose.ui.calibration_dashboard")
    best_idx = int(np.argmin(F.sum(axis=1)))
    best_F = float(F.sum(axis=1)[best_idx])
    best_x = X[best_idx]
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "algorithm": "nsga2",
        "phase": phase,
        "parameters": list(param_keys),
        "results": {
            "best_objective": best_F,
            "best_parameters": {k: float(v) for k, v in zip(param_keys, best_x)},
            "duration_seconds": 0.0,
            "n_evaluations": int(getattr(X, "shape", [0])[0]),
            # Persist the full multi-objective front so the History tab can
            # reload it into the Pareto picker (cal_X / cal_F).
            "pareto_X": np.asarray(X, dtype=float).tolist(),
            "pareto_F": np.asarray(F, dtype=float).tolist(),
            "objective_names": [f"Obj {i + 1}" for i in range(np.asarray(F).shape[1])],
            "per_species_residuals_final": None,
            "per_species_sim_biomass_final": None,
            "species_labels": None,
        },
    }
    _save_run_safe(record, logger=logger, with_fallback=True)


def pareto_arrays(X, F) -> tuple[np.ndarray, np.ndarray]:
    """``(X, F)`` as 2-D arrays, one row per solution.

    pymoo returns 1-D ``res.X`` and ``res.F`` for a single-objective problem (one best
    solution), e.g. banded loss alone; every reader of ``cal_X``/``cal_F`` and the run record
    index them as ``[solution, column]``.
    """
    return np.atleast_2d(np.asarray(X, dtype=float)), np.atleast_2d(np.asarray(F, dtype=float))


def running_best(F: np.ndarray) -> list[float]:
    """Best summed objective seen after each evaluation (the surrogate's convergence curve)."""
    totals = np.asarray(F, dtype=float).sum(axis=1)
    return np.minimum.accumulate(totals).astype(float).tolist() if totals.size else []


def calibration_run_record(
    *,
    algorithm: str,
    free_params: list,
    pop_size: int,
    generations: int,
    n_parallel: int,
    objectives: dict[str, Any],
    X: np.ndarray,
    F: np.ndarray,
    n_evaluations: int,
    duration_seconds: int,
    objective_names: list[str],
    convergence: list[float],
    timestamp: str | None = None,
) -> dict[str, Any]:
    """The history record the Calibration page saves after a surrogate or NSGA-II run.

    ``objectives`` says which objectives were on (``biomass_rmse``, ``diet_distance``,
    ``banded_loss``); ``free_params`` are the calibrated parameters with their bounds.
    """
    F = np.asarray(F, dtype=float)
    return {
        "version": 1,
        "timestamp": timestamp or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "algorithm": algorithm,
        "settings": {
            "population_size": pop_size,
            "generations": generations,
            "n_parallel": n_parallel,
        },
        "parameters": [
            {"key": fp.key, "lower": fp.lower_bound, "upper": fp.upper_bound} for fp in free_params
        ],
        "objectives": objectives,
        "results": {
            "best_objective": float(np.min(F.sum(axis=1))),
            "n_evaluations": n_evaluations,
            "duration_seconds": duration_seconds,
            "objective_names": objective_names,
            "convergence": [[i, v] for i, v in enumerate(convergence)],
            "pareto_X": np.asarray(X, dtype=float).tolist(),
            "pareto_F": F.tolist(),
        },
    }


# ── Worker inputs (UI analysis M3, fifth step) ──────────────────────────────────────────────
# The calibration, validation and sensitivity handlers each staged the config, resolved the
# optional JAR and (two of them) evaluated samples by hand.

# What a failed model run raises inside a worker; one sample failing does not stop the batch.
SAMPLE_FAILURES: tuple[type[BaseException], ...] = (
    subprocess.TimeoutExpired,
    subprocess.CalledProcessError,
    FileNotFoundError,
    OSError,
)


def optional_jar(jar_path: str | Path) -> Path | None:
    """The Java JAR when it exists, else None: only the opt-in Java engine needs it, so the
    default Python engine runs without one."""
    path = Path(jar_path)
    return path if path.exists() else None


def stage_calibration_config(
    config: dict[str, str],
    source_dir: Path | None,
    case_map: dict[str, str] | None,
    *,
    prefix: str,
    copy_data_files: Callable[[dict[str, str], Path, Path], Any],
) -> tuple[Path, Path]:
    """Write ``config`` into a fresh work directory and copy its data files beside it.

    Returns ``(work_dir, base_config)``: the directory the problem runs in and the master
    file every evaluation starts from (``<work_dir>/config/osm_all-parameters.csv``).
    """
    from osmose.config.writer import OsmoseConfigWriter

    work_dir = Path(tempfile.mkdtemp(prefix=prefix))
    config_dir = work_dir / "config"
    OsmoseConfigWriter().write(config, config_dir, key_case_map=case_map)
    if source_dir and source_dir.is_dir():
        copy_data_files(config, source_dir, config_dir)
    return work_dir, config_dir / "osm_all-parameters.csv"


def top_candidates(X: np.ndarray, F: np.ndarray, top_n: int) -> np.ndarray:
    """The ``top_n`` solutions with the lowest summed objective, best first."""
    order = np.argsort(np.asarray(F, dtype=float).sum(axis=1))[:top_n]
    return np.asarray(X)[order]


def history_view(data: dict[str, Any]) -> dict[str, Any]:
    """What the Calibration page shows for a saved run (``osmose.calibration.history``).

    ``parameters`` is a list of full keys (live writers) or of ``{"key", ...}`` dicts (older
    records). Only NSGA-II runs carry a front: without ``pareto_X``/``pareto_F``, X and F are
    None.
    """
    res = data.get("results", {})
    keys = [p if isinstance(p, str) else p["key"] for p in data.get("parameters", [])]
    has_front = "pareto_X" in res and "pareto_F" in res
    return {
        "keys": keys,
        "names": [k.split(".")[-1] for k in keys],
        "X": np.array(res["pareto_X"]) if has_front else None,
        "F": np.array(res["pareto_F"]) if has_front else None,
        "convergence": [v for _, v in res.get("convergence", [])],
        "banner": f"Viewing historical run from {data['timestamp']}",
    }


def evaluate_sensitivity_samples(
    problem, keys: list[str], samples: np.ndarray, n_obj: int
) -> np.ndarray:
    """Run every sample through ``problem``; returns ``(n_samples, n_obj)`` objective values.

    A sample whose run fails (``SAMPLE_FAILURES``) scores ``inf`` in every objective; each
    run's files are removed after it, failed or not.
    """
    Y = np.zeros((samples.shape[0], n_obj))
    for idx, row in enumerate(samples):
        overrides = {keys[j]: str(row[j]) for j in range(len(keys))}
        try:
            result = problem._run_single(overrides, run_id=idx)
            Y[idx, :] = result[:n_obj]
        except SAMPLE_FAILURES as exc:
            _log.warning("Sensitivity sample %d failed: %s", idx, exc)
            Y[idx, :] = float("inf")
        finally:
            problem.cleanup_run(idx)
    return Y


def failed_samples(Y: np.ndarray, max_fraction: float = 0.1) -> tuple[int, bool]:
    """``(n_failed, too_many)``: rows with any ``inf``, and whether they exceed the fraction
    beyond which a sensitivity analysis is not worth reporting."""
    Y = np.asarray(Y, dtype=float)
    n_failed = int(np.isinf(Y.reshape(len(Y), -1)).any(axis=1).sum()) if len(Y) else 0
    return n_failed, n_failed > len(Y) * max_fraction
