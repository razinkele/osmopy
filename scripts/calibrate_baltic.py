#!/usr/bin/env python3
"""Baltic Sea OSMOSE calibration script.

Calibrates larval mortality rates (phase 1) and optionally adult mortality / fishing
rates (phase 2) to match target equilibrium biomass for 8 focal species.

Uses the PythonEngine directly (no Java required). ``--engine csharp`` runs the evaluations on
the C# engine instead (an optional build; DE only). It writes its checkpoint and results under
``phase<N>_csharp_*.json``, so it never replaces a Python result; where it reads an earlier
phase's results it reads its own first, then the Python engine's, and says which.

Usage:
    .venv/bin/python scripts/calibrate_baltic.py [--phase 1] [--maxiter 200] [--seeds 3]
    .venv/bin/python scripts/calibrate_baltic.py --phase 2 --maxiter 300
    .venv/bin/python scripts/calibrate_baltic.py --phase 13 --seeds 3   # Shepherd, all 8 species
    .venv/bin/python scripts/calibrate_baltic.py --validate  # 50yr validation of best params
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import multiprocessing as mp
import os
import signal
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from multiprocessing.connection import wait as _mp_wait
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

from osmose.calibration.checkpoint import RESULTS_DIR  # honors OSMOSE_RESULTS_DIR
from osmose.calibration.losses import STABILITY_TYPES, quantity_key
from osmose.engine.thread_policy import apply_worker_threads

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BALTIC_CONFIG = PROJECT_ROOT / "data" / "baltic" / "baltic_all-parameters.csv"
TARGETS_CSV = PROJECT_ROOT / "data" / "baltic" / "reference" / "biomass_targets.csv"

SPECIES_NAMES = [
    "cod_west",  # sp0 — western Baltic cod (cod.27.22-24)
    "herring",
    "sprat",
    "flounder",
    "perch",
    "pikeperch",
    "smelt",
    "stickleback",
    "cod_east",  # sp8 — eastern Baltic cod (cod.27.24-32), RV-gated + elevated M
]
N_SPECIES = len(SPECIES_NAMES)

_ZOO_REGROWTH_SENTINEL = "species.regrowth.rate.zoo"
_ZOO3_REGROWTH_SENTINEL = "species.regrowth.rate.zoo3"  # sp11-13 (zooplankton, NOT benthos)
_BENTHOS_REGROWTH_SENTINEL = "species.regrowth.rate.benthos"  # sp14

# Resource (LTL) block: sp9=Diatoms, sp10=Dinoflagellates, sp11=Microzoo, sp12=Mesozoo,
# sp13=Macrozoo, sp14=Benthos. Shifted up by one from sp8-sp13 when cod_east was appended
# as sp8 — keep these derived from the block, not spelled out, so the next insertion is a
# one-line change. Guarded by tests/test_baltic_species_index_layout.py.
LTL_RESOURCE_INDICES = tuple(range(9, 15))
_PHYTO_RESOURCE_INDICES = (9, 10)  # Diatoms + Dinoflagellates (regrowth pinned fast in A2)
_ZOO_RESOURCE_INDICES = (11, 12, 13, 14)  # depletable zooplankton + benthos (Chunk A2)
_ZOO3_RESOURCE_INDICES = (11, 12, 13)  # zooplankton only, NOT benthos (phase a2r split)
_BENTHOS_RESOURCE_INDEX = 14


def expand_param_overrides(param_keys, x, use_log_space: bool = True) -> dict[str, str]:
    """Build the DE override dict, expanding the grouped zoo-regrowth sentinel to the four
    depletable resource keys (equal value). Non-sentinel keys are byte-identical to the prior
    inline construction."""
    overrides: dict[str, str] = {}
    for i, key in enumerate(param_keys):
        val = 10.0 ** x[i] if use_log_space else x[i]
        if key == _ZOO_REGROWTH_SENTINEL:
            for r in _ZOO_RESOURCE_INDICES:
                overrides[f"species.regrowth.rate.sp{r}"] = str(val)
        elif key == _ZOO3_REGROWTH_SENTINEL:
            for r in _ZOO3_RESOURCE_INDICES:
                overrides[f"species.regrowth.rate.sp{r}"] = str(val)
        elif key == _BENTHOS_REGROWTH_SENTINEL:
            overrides[f"species.regrowth.rate.sp{_BENTHOS_RESOURCE_INDEX}"] = str(val)
        else:
            overrides[key] = str(val)
    return overrides


def _save_run_for_de(payload: dict) -> None:
    """Thin DE-side wrapper around _save_run_safe."""
    from osmose.calibration.history import _save_run_safe

    logger = logging.getLogger("osmose.calibration.history_wiring")
    _save_run_safe(payload, logger=logger, with_fallback=True)


# ---------------------------------------------------------------------------
# Target loading
# ---------------------------------------------------------------------------
@dataclass
class BiomassTarget:
    species: str
    target: float
    lower: float
    upper: float
    weight: float = 1.0


def load_targets(path: Path = TARGETS_CSV) -> list[BiomassTarget]:
    """Load calibration targets (delegates to the canonical loader, which reads
    reference_point_type and #! metadata). Returns the target list only."""
    from osmose.calibration.targets import load_targets as _load

    targets, _meta = _load(path)
    return targets


# ---------------------------------------------------------------------------
# Engine runner
# ---------------------------------------------------------------------------
class _SimTimeout(Exception):
    """Raised when a single simulation exceeds its wall-clock budget."""


def _run_with_timeout(fn, timeout_s):
    """Run ``fn()`` under a SIGALRM wall-clock limit and return its result.

    Raises :class:`_SimTimeout` if ``fn`` exceeds ``timeout_s`` seconds. The alarm
    fires between OSMOSE timesteps (the sim loops in Python), so a pathological
    candidate that grinds ever-slower is interrupted instead of stalling a whole
    ``differential_evolution`` generation. No-op (plain ``fn()``) when ``timeout_s``
    is falsy or when not on the main thread (SIGALRM is main-thread-only); DE
    ``workers`` each run the objective in their own process's main thread, so the
    guard is active there.
    """
    if not timeout_s or threading.current_thread() is not threading.main_thread():
        return fn()

    def _handler(signum, frame):
        raise _SimTimeout()

    old = signal.signal(signal.SIGALRM, _handler)
    try:
        signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


ENGINES = ("python", "csharp")


def _assert_may_fork(what: str) -> None:
    """A process that hosts the .NET runtime must not fork afterwards: the runtime's threads do
    not survive the fork and the child dies on its first managed call ("Fatal error", measured
    2026-11-19). Neither way of running DE would say so: the isolated-eval map scores a dead
    child the ordinary 1e6 penalty, and the fork pool loses the dead worker's task, so its map
    never returns. Children forked from a parent that never loaded the runtime are fine, which
    is how the DE workers run the C# engine. This turns a broken order of operations into an
    error here, at the fork.
    """
    from osmose.engine_cs import clr_hosted

    if clr_hosted():
        raise RuntimeError(
            f"{what}: this process has already run the C# engine (it hosts the .NET runtime) "
            "and must not fork; run the engine only in the workers until the last fork is done"
        )


def _init_worker(n_workers: int, engine: str = "python") -> None:
    """Applied in each worker process. The Python engine gets Numba's worker thread rule. The
    C# engine takes its thread count per run, from the objective, and must not import Numba
    for nothing."""
    if engine == "python":
        apply_worker_threads(n_workers)


def _eval_child(func, x, conn, n_workers: int = 1, engine: str = "python") -> None:
    """Child-process entry: evaluate func(x) and send the scalar back, or None on failure.

    The worker thread rule is applied HERE, in the forked child: on Numba's GNU OpenMP layer
    the parent must never touch Numba's threads before forking (see osmose.engine.thread_policy).
    """
    try:
        _init_worker(n_workers, engine)
        conn.send(float(func(x)))
    except BaseException:
        try:
            conn.send(None)
        except BaseException:
            pass
    finally:
        conn.close()


def _reeval_child(evaluator, x, conn) -> None:
    """Child-process entry for ``_ForkedReeval``: run the evaluator, send back its outputs."""
    try:
        evaluator.last_per_species_residuals = None
        value = float(evaluator(x))
        conn.send(("ok", value, evaluator.last_per_species_residuals))
    except BaseException as exc:  # report, never let the child die silently
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}", None))
        except BaseException:
            pass
    finally:
        conn.close()


class _ForkedReeval:
    """The DE checkpoint's best-candidate re-evaluation, run in a forked child.

    With forked DE workers (``--isolated-eval`` or a ``workers=W`` pool) the parent must never
    run the engine: on Numba's GNU OpenMP layer a process that has run a parallel kernel cannot
    fork children that run one -- each is terminated, and the isolated map scores it the
    penalty. ``_write_progress_checkpoint`` re-evaluates ``best_x`` in-process every
    ``--checkpoint-every`` generations, so done in the parent it silently froze the optimizer
    after the first checkpoint (reproduced 2026-11-14). This wrapper keeps the evaluator
    interface the checkpoint reads (``__call__``, ``last_per_species_residuals``, ``seed``,
    ``targets``) and does the work in a child forked from the still-clean parent.
    """

    def __init__(self, evaluator, timeout_s: float) -> None:
        self._evaluator = evaluator
        self._timeout_s = timeout_s
        self.seed = getattr(evaluator, "seed", None)
        self.targets = getattr(evaluator, "targets", None)
        self.last_per_species_residuals = None

    def __call__(self, x) -> float:
        _assert_may_fork("the forked re-evaluation")
        ctx = mp.get_context("fork")
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_reeval_child, args=(self._evaluator, x, child_conn))
        proc.start()
        child_conn.close()  # only the child holds the write end -> clean EOF on a crash
        try:
            if not parent_conn.poll(self._timeout_s):
                raise TimeoutError(f"checkpoint re-evaluation exceeded {self._timeout_s:.0f} s")
            kind, value, residuals = parent_conn.recv()
        except EOFError as exc:
            raise RuntimeError("checkpoint re-evaluation child exited without a result") from exc
        finally:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
            parent_conn.close()
        if kind != "ok":
            raise RuntimeError(f"checkpoint re-evaluation failed in the child: {value}")
        self.last_per_species_residuals = residuals
        return value


def isolated_eval_map(
    timeout_s: float, n_workers: int, penalty: float = 1e6, engine: str = "python"
) -> Callable[[Callable[..., float], Iterable], list[float]]:
    """A scipy-DE ``workers``-compatible parallel map that isolates every objective evaluation
    in its own forked subprocess with a hard kill-timeout.

    A pathological candidate that crashes its worker (native segfault / OS-kill), hangs, or
    raises becomes ``penalty`` instead of deadlocking the pool. Fork happens from the caller's
    (single-threaded) main thread — so the classic fork-in-a-thread inherited-lock hazard does
    not apply — and each child reuses the parent's JIT-warmed numba (no per-eval recompile).
    Results are returned in input order.
    """
    ctx = mp.get_context("fork")

    def _map(func, iterable):
        _assert_may_fork("the isolated-eval map")
        tasks = list(iterable)
        results = [penalty] * len(tasks)
        for start in range(0, len(tasks), n_workers):
            wave = list(range(start, min(start + n_workers, len(tasks))))
            conns: dict[int, object] = {}
            procs: dict[int, object] = {}
            for i in wave:
                parent_conn, child_conn = ctx.Pipe(duplex=False)
                p = ctx.Process(
                    target=_eval_child, args=(func, tasks[i], child_conn, n_workers, engine)
                )
                p.start()
                child_conn.close()  # only the child holds the write end -> clean EOF on crash
                conns[i] = parent_conn
                procs[i] = p
            deadline = time.monotonic() + timeout_s
            pending = {conns[i]: i for i in wave}
            while pending and time.monotonic() < deadline:
                ready = _mp_wait(list(pending), timeout=max(0.0, deadline - time.monotonic()))
                for conn in ready:
                    i = pending.pop(conn)
                    try:
                        val = conn.recv()
                        if val is not None:
                            results[i] = float(val)
                    except (EOFError, OSError):
                        pass  # crashed before sending -> keep penalty
            for i in wave:
                p = procs[i]
                if p.is_alive():
                    p.terminate()  # hung candidate -> SIGTERM
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()  # SIGTERM ignored (e.g. stuck in a native call) -> SIGKILL
                    p.join(timeout=5)
                conns[i].close()
        return results

    return _map


def run_simulation(
    config: dict[str, str],
    overrides: dict[str, str],
    n_years: int = 40,
    seed: int = 42,
    timeout_s: float | None = None,
    recruitment_ages: dict[str, str] | None = None,
    engine: str = "python",
    engine_threads: int | None = None,
) -> dict[str, float]:
    """Run the engine with overrides, return last-10-year mean biomass per species.

    Also returns stability metrics (CV, trend slope) for penalty computation.

    ``engine`` is "python" (the default) or "csharp". ``engine_threads`` is the C# engine's
    thread count for this run (None: the machine's physical cores); the Python engine's threads
    are set per process, by the worker thread rule, and it ignores this.
    """
    from osmose.results import OsmoseResults

    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")

    cfg = dict(config)
    cfg["simulation.time.nyear"] = str(n_years)
    # Perf plan item 4: the objective reads biomass and yield only, so every other output is
    # skipped (diet tracking alone was 5.4% of a one-thread Baltic run). The recruitment
    # diagnostic reads abundance by age, so it keeps the full outputs. Set before the overrides,
    # which can turn it off.
    if not recruitment_ages:
        cfg["output.minimal.enabled"] = "true"
    cfg.update(overrides)

    with tempfile.TemporaryDirectory(prefix="baltic_cal_") as tmpdir:
        output_dir = Path(tmpdir) / "output"
        if engine == "python":
            from osmose.engine import PythonEngine

            runner = PythonEngine()
        else:
            from osmose.engine.select import get_engine
            from osmose.engine.thread_policy import physical_budget

            runner = get_engine(engine, threads=engine_threads or physical_budget())
        try:
            result = _run_with_timeout(
                lambda: runner.run(cfg, output_dir=output_dir, seed=seed), timeout_s
            )
        except _SimTimeout:
            # A pathological candidate hung; treat as a failed eval (objective -> 1e6 penalty).
            return {}

        if result.returncode != 0:
            return {}

        results = OsmoseResults(output_dir, strict=False)
        bio = results.biomass()
        try:
            yld = results.yield_biomass()
        except Exception:
            yld = None
        abd = None
        if recruitment_ages:
            try:
                abd = results.abundance_by_age()
            except Exception:
                abd = None
        results.close()

    # Extract last 10 years of biomass
    n_eval_years = 10
    total_years = len(bio)
    if total_years <= n_eval_years:
        eval_data = bio
    else:
        eval_data = bio.iloc[-n_eval_years:]

    species_stats: dict[str, float] = {}
    for sp in SPECIES_NAMES:
        if sp in eval_data.columns:
            vals = eval_data[sp].values.astype(float)
            mean_val = float(np.mean(vals))
            species_stats[f"{sp}_mean"] = mean_val

            if yld is not None and sp in yld.columns:
                yvals = yld[sp].values.astype(float)
                yeval = yvals[-n_eval_years:] if len(yvals) > n_eval_years else yvals
                if yeval.size > 0:
                    species_stats[f"{sp}_yield_mean"] = float(np.mean(yeval))

            # CV for stability penalty
            if mean_val > 0:
                species_stats[f"{sp}_cv"] = float(np.std(vals) / mean_val)
            else:
                species_stats[f"{sp}_cv"] = 10.0

            # Linear trend (normalized slope) for stability penalty
            if len(vals) >= 3:
                x = np.arange(len(vals), dtype=float)
                slope = np.polyfit(x, vals, 1)[0]
                species_stats[f"{sp}_trend"] = float(abs(slope) / (mean_val + 1.0))
            else:
                species_stats[f"{sp}_trend"] = 0.0

    # Recruitment stat (diagnostic only; DE loop passes recruitment_ages=None -> skipped).
    # abundance_by_age() is LONG [time, species, bin, value] with string bins; mean the
    # ICES recruitment-age bin over the same trailing window as {sp}_mean.
    if recruitment_ages and abd is not None and not abd.empty and "bin" in abd.columns:
        for sp, age in recruitment_ages.items():
            sub = abd[(abd["species"] == sp) & (abd["bin"].astype(str) == str(age))]
            if not sub.empty:
                rvals = sub.sort_values("time")["value"].to_numpy(dtype=float)
                reval = rvals[-n_eval_years:] if len(rvals) > n_eval_years else rvals
                if reval.size > 0:
                    species_stats[f"{sp}_recruitment_mean"] = float(np.mean(reval))

    return species_stats


# ---------------------------------------------------------------------------
# Objective functions
# ---------------------------------------------------------------------------
class _ObjectiveWrapper:
    """Picklable wrapper for objective function to support multiprocessing.

    scipy.optimize.differential_evolution with workers>1 requires the objective
    function to be picklable, so we wrap it in a class with __call__.
    The closure pattern (returning a nested function) is not picklable by default.
    """

    def __init__(
        self,
        base_config: dict[str, str],
        targets: list[BiomassTarget],
        param_keys: list[str],
        n_years: int = 40,
        seed: int = 42,
        use_log_space: bool = True,
        w_stability: float = 5.0,
        w_worst: float = 0.5,
        sim_timeout_s: float | None = None,
        weight_floor: float = 0.0,
        engine: str = "python",
        engine_threads: int | None = None,
    ):
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
        self.engine = engine
        self.engine_threads = engine_threads
        self.base_config = base_config
        self.targets = targets
        self.param_keys = param_keys
        self.n_years = n_years
        self.seed = seed
        self.use_log_space = use_log_space
        self.w_stability = w_stability
        self.w_worst = w_worst
        self.sim_timeout_s = sim_timeout_s
        self.weight_floor = weight_floor
        self.last_per_species_residuals: list[tuple[str, float, float]] | None = None

        # Fail loud at construction on an unknown reference_point_type (mirrors losses.py).
        for _t in self.targets:
            quantity_key(getattr(_t, "reference_point_type", "biomass"))

    def __call__(self, x: np.ndarray) -> float:
        """Evaluate objective function at point x.

        Per-species (species, weighted_error, sim_biomass) triples are appended
        to a LOCAL list, then assigned to self.last_per_species_residuals as
        the LAST statement before return. A mid-call raise therefore leaves
        the attribute at None — load-bearing invariant per spec §6.5.1.
        """
        stats = self._simulate_and_compute_stats(x)
        if not stats:
            return 1e6

        residuals_local: list[tuple[str, float, float]] = []
        total_error = 0.0
        worst_error = 0.0
        for target in self.targets:
            sp = target.species
            # getattr default: the legacy fieldless BiomassTarget defined in this module
            # (still used by tests/conftest.py::synthetic_two_species_targets) predates
            # reference_point_type and was always implicitly "biomass".
            rpt = getattr(target, "reference_point_type", "biomass")
            key = f"{sp}{quantity_key(rpt)}"

            if key not in stats:
                total_error += 100.0
                worst_error = max(worst_error, 100.0)
                residuals_local.append((sp, 100.0, 0.0))
                continue

            sim_value = stats[key]
            recorded = sim_value
            if sim_value <= 0:
                sp_error = 100.0
                recorded = 0.0
            elif sim_value < target.lower:
                sp_error = float(np.log10(target.lower / sim_value) ** 2)
            elif sim_value > target.upper:
                sp_error = float(np.log10(sim_value / target.upper) ** 2)
            else:
                sp_error = 0.0

            eff_weight = max(target.weight, self.weight_floor)
            weighted_error = eff_weight * sp_error
            total_error += weighted_error
            worst_error = max(worst_error, weighted_error)
            residuals_local.append((sp, weighted_error, float(recorded)))

            if rpt in STABILITY_TYPES:
                cv = stats.get(f"{sp}_cv", 0.0)
                if cv > 0.2:
                    total_error += self.w_stability * eff_weight * (cv - 0.2) ** 2
                trend = stats.get(f"{sp}_trend", 0.0)
                if trend > 0.05:
                    total_error += self.w_stability * eff_weight * (trend - 0.05) ** 2

        total_error += self.w_worst * worst_error
        # LOAD-BEARING: assign-at-end — see spec §6.5.1.
        self.last_per_species_residuals = residuals_local
        return total_error

    def _simulate_and_compute_stats(self, x: np.ndarray) -> dict[str, float]:
        """Run the simulation at parameter vector x and return the stats dict.

        Extracted verbatim from the existing __call__ body so tests can
        monkeypatch this seam. Returns {} on a failed simulation — the caller
        short-circuits to 1e6.
        """
        overrides = expand_param_overrides(self.param_keys, x, self.use_log_space)

        stats = run_simulation(
            self.base_config,
            overrides,
            n_years=self.n_years,
            seed=self.seed,
            timeout_s=self.sim_timeout_s,
            engine=self.engine,
            engine_threads=self.engine_threads,
        )
        return stats or {}


def make_objective(
    base_config: dict[str, str],
    targets: list[BiomassTarget],
    param_keys: list[str],
    n_years: int = 40,
    seed: int = 42,
    use_log_space: bool = True,
    w_stability: float = 5.0,
    w_worst: float = 0.5,
    sim_timeout_s: float | None = None,
    weight_floor: float = 0.0,
    engine: str = "python",
    engine_threads: int | None = None,
) -> Callable[[np.ndarray], float]:
    """Create objective function for differential evolution.

    Objective components:
      1. Banded log-ratio loss: 0 inside [lower, upper], squared log-distance outside
      2. Species weights: high (1.0) for well-assessed, low (0.2) for uncertain
      3. Worst-species max term: prevents hiding one badly wrong species
      4. Stability penalties: CV > 0.2 and trend > 0.05, weighted by w_stability

    Returns a picklable _ObjectiveWrapper instance to support multiprocessing
    in scipy.optimize.differential_evolution.
    """
    return _ObjectiveWrapper(
        base_config=base_config,
        targets=targets,
        param_keys=param_keys,
        n_years=n_years,
        seed=seed,
        use_log_space=use_log_space,
        w_stability=w_stability,
        w_worst=w_worst,
        sim_timeout_s=sim_timeout_s,
        weight_floor=weight_floor,
        engine=engine,
        engine_threads=engine_threads,
    )


# ---------------------------------------------------------------------------
# Phase definitions
# ---------------------------------------------------------------------------
def get_phase1_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 1: combined larval + adult mortality (16 params, log10 space).

    Food web analysis showed that:
    - Larval mortality controls recruitment (how many new fish enter population)
    - Adult mortality controls persistence (how fast adults are removed)
    - Both are needed simultaneously due to strong predator-prey interactions
    - Ingestion rate changes have counterintuitive effects (size-refuge dynamics)

    R18 starting values are used as initial guess for the optimizer.
    """
    keys = []
    bounds = []
    x0 = []  # R18 starting point in log10 space

    # Larval mortality: R18 values range 0.4-15.5
    # Bounds: log10(0.1)=-1.0 to log10(100)=2.0
    r18_larval = [15.0, 8.0, 9.0, 12.0, 13.0, 15.0, 13.5, 3.5, 15.0]
    larval_bounds = [
        (-1.0, 2.0),  # sp0 cod_west
        (-1.0, 2.0),  # sp1 herring — may need very high larval mort
        (-1.0, 2.0),  # sp2 sprat
        (-1.0, 2.0),  # sp3 flounder
        (-1.0, 2.0),  # sp4 perch
        (-1.0, 2.0),  # sp5 pikeperch
        (-1.0, 2.0),  # sp6 smelt
        (-1.0, 2.0),  # sp7 stickleback
        (-1.0, 2.0),  # sp8 cod_east
    ]
    for i in range(N_SPECIES):
        keys.append(f"mortality.additional.larva.rate.sp{i}")
        bounds.append(larval_bounds[i])
        x0.append(np.log10(max(r18_larval[i], 0.1)))

    # Adult additional mortality: R18 values range 0.0-0.05
    # Bounds: log10(0.001)=-3.0 to log10(2.0)=0.3 by default.
    # Widened to log10(5.0)=0.7 for species with documented seal/cormorant
    # predation pressure (Lundström 2010, Östman 2013, Heikinheimo 2021).
    # B-H stock-recruitment (v0.11.0) now provides density-dependent
    # cod recruitment, so DE no longer needs a hard mortality floor —
    # the linear-eggs compensation pathway is closed at the egg stage.
    r18_adult = [0.05, 0.001, 0.05, 0.05, 0.02, 0.03, 0.02, 0.001, 1.0]
    adult_bounds = [
        (-3.0, 0.7),  # sp0 cod_west — seal predation
        (-3.0, 0.7),  # sp1 herring — heavy seal predation (16-19% per Gårdmark 2012)
        (-3.0, 0.7),  # sp2 sprat — seal predation + cormorant on juveniles
        (-3.0, 0.7),  # sp3 flounder — seal predation + some cormorant
        (-3.0, 0.7),  # sp4 perch — cormorant predation (4-10% per Heikinheimo 2021)
        (-3.0, 0.7),  # sp5 pikeperch — cormorant predation (4-23% per Heikinheimo 2016)
        (-3.0, 0.3),  # sp6 smelt — no documented top predator in model, keep default
        (-3.0, 0.3),  # sp7 stickleback — boom-bust, not predator-limited
        (
            -3.0,
            0.7,
        ),  # sp8 cod_east — elevated M (hypoxia/seals/parasites) is the collapse lever; wide
    ]
    for i in range(N_SPECIES):
        keys.append(f"mortality.additional.rate.sp{i}")
        bounds.append(adult_bounds[i])
        # Defensive: clamp x0 into its bound so DE doesn't start from an
        # infeasible point if a per-species floor or ceiling is later raised.
        log_x0 = np.log10(max(r18_adult[i], 0.001))
        log_x0 = max(adult_bounds[i][0], min(adult_bounds[i][1], log_x0))
        x0.append(log_x0)

    return keys, bounds, x0


def get_a2_params():
    """Phase-1 mortality params + one grouped zooplankton regrowth-rate param (Chunk A2)."""
    keys, bounds, x0 = get_phase1_params()
    keys.append(_ZOO_REGROWTH_SENTINEL)
    bounds.append((-1.0, float(np.log10(2.0))))  # rate 0.1 .. 2.0 in log10 space
    x0.append(float(np.log10(0.6)))
    return keys, bounds, x0


def enable_a2_base_config(base_config) -> dict:
    """Copy of base_config with A2 depletion enabled (phytoplankton regrowth fixed fast)."""
    cfg = dict(base_config)
    cfg["ltl.depletable.enabled"] = "true"
    cfg["ltl.depletable.floor"] = "0.05"
    for sp_idx in _PHYTO_RESOURCE_INDICES:
        cfg[f"species.regrowth.rate.sp{sp_idx}"] = "5.0"
    return cfg


_A2R_GATE_SPECIES = ("cod_west", "cod_east", "herring", "sprat", "flounder", "perch", "stickleback")


def get_a2r_targets() -> list[BiomassTarget]:
    """Gate species only: indicative overshoots (pikeperch, smelt) are never tuned against."""
    return [t for t in load_targets() if t.species in _A2R_GATE_SPECIES]


def get_a2r_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Bounded depletion refit (spec 2026-08-08 Phase 1 contingency): 6 params, nothing else.

    Regrowth: zoo grouped sp11-13 (prior = the carried-over pre-split fit), benthos sp14
    separate with literature bounds (P/B ~0.5-3/yr => 0.02-0.12/step; A/B 2026-08-08 showed
    strong benthos sensitivity). Accessibilities: the phase-1c four, seeded at config 0.8.
    """
    keys = [_ZOO3_REGROWTH_SENTINEL, _BENTHOS_REGROWTH_SENTINEL]
    bounds = [(float(np.log10(0.05)), float(np.log10(2.0))), (-2.0, -0.5)]
    x0 = [float(np.log10(0.911553421016705)), float(np.log10(0.03))]
    for sp_idx in (9, 11, 12, 13):
        keys.append(f"species.accessibility2fish.sp{sp_idx}")
        bounds.append((np.log10(0.1), np.log10(0.8)))  # 0.1 to 0.8 — same as get_phase1c_params
        x0.append(float(np.log10(0.8)))
    return keys, bounds, x0


def get_phase1b_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 1b: focused calibration of 4 problematic planktivores + cod ingestion.

    Only herring(sp1), sprat(sp2), flounder(sp3), stickleback(sp7) are far from
    ICES targets at R18 values. The other 4 species are kept at R18 defaults.

    Cod ingestion rate is included as a structural lever because Ryberg et al.
    (2020, doi:10.1093/conphys/coaa093) showed Contracaecum osculatum parasites
    reduce Baltic cod metabolic rate and foraging capacity. This parameter lets
    the optimizer balance cod's predation pressure against planktivore mortality.

    9 params total: 4 larval + 4 adult mortality + 1 cod ingestion rate.
    """
    # Species indices for the 4 problem species
    problem_species = [1, 2, 3, 7]  # herring, sprat, flounder, stickleback

    keys = []
    bounds = []
    x0 = []

    r18_larval = {1: 8.0, 2: 9.0, 3: 12.0, 7: 0.4}
    r18_adult = {1: 0.001, 2: 0.05, 3: 0.05, 7: 0.001}

    for sp_idx in problem_species:
        keys.append(f"mortality.additional.larva.rate.sp{sp_idx}")
        bounds.append((-0.5, 2.0))  # 0.3 to 100
        x0.append(np.log10(max(r18_larval[sp_idx], 0.1)))

    for sp_idx in problem_species:
        keys.append(f"mortality.additional.rate.sp{sp_idx}")
        bounds.append((-2.5, 0.5))  # 0.003 to 3.16
        x0.append(np.log10(max(r18_adult[sp_idx], 0.003)))

    # Cod ingestion rate: parasite-adjusted (Ryberg et al. 2020)
    # R18 default = 3.5, parasites could reduce to ~1.5-3.5
    keys.append("predation.ingestion.rate.max.sp0")
    bounds.append((np.log10(1.5), np.log10(4.0)))  # 1.5 to 4.0
    x0.append(np.log10(3.5))  # start at R18 default

    return keys, bounds, x0


def get_phase1c_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 1c: Phase 1b + LTL plankton accessibility controls.

    Adds 4 plankton accessibility parameters (diatoms, microzoo, mesozoo, macrozoo)
    on top of the 9 Phase 1b params. These control total plankton availability to
    all fish and are the primary lever for reducing planktivore carrying capacity.

    R18 default is 0.8 for all LTL; realistic range 0.1–0.8.
    13 params total: 4 larval + 4 adult mortality + 1 cod ingestion + 4 LTL access.
    """
    keys, bounds, x0 = get_phase1b_params()

    # LTL accessibility: sp9=Diatoms, sp11=Microzoo, sp12=Mesozoo, sp13=Macrozoo
    # Skip sp10=Dinoflagellates (low accessibility already) and sp14=Benthos (not planktivore prey)
    ltl_species = [
        (9, "Diatoms"),
        (11, "Microzooplankton"),
        (12, "Mesozooplankton"),
        (13, "Macrozooplankton"),
    ]
    for sp_idx, _name in ltl_species:
        keys.append(f"species.accessibility2fish.sp{sp_idx}")
        bounds.append((np.log10(0.1), np.log10(0.8)))  # 0.1 to 0.8
        x0.append(np.log10(0.8))  # start at R18 default

    return keys, bounds, x0


def get_phase1e_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 1e: Phase 1b + sprat fishing rate (10 params, LTL pre-fixed at 0.3).

    Sprat dominates the objective at 11x target even after LTL=0.4 fix.
    Adding sprat fishing as a direct biomass lever, and lowering LTL to 0.3
    (diagnostic showed sprat baseline drops from 4.2x to 3.2x at 0.3).

    10 params: 4 larval + 4 adult mortality + 1 cod ingestion + 1 sprat fishing.
    """
    keys, bounds, x0 = get_phase1b_params()

    # Sprat fishing rate: R18 = 0.25, allow wide range
    keys.append("fisheries.rate.base.fsh2")
    bounds.append((np.log10(0.05), np.log10(2.0)))  # 0.05 to 2.0
    x0.append(np.log10(0.25))  # start at R18 default

    return keys, bounds, x0


def get_phase1f_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 1f: Phase 1b params with literature-adjusted accessibility matrix + LTL=0.4.

    Literature review (Lankov et al. 2010, Möllmann et al. 1998) showed herring and
    sprat have MORE different diets than the R18 matrix assumed (both had 0.8 for all
    plankton). Herring targets larger zooplankton, sprat smaller items.

    The predation-accessibility.csv has been updated with differentiated values:
      Herring: Diatoms 0.8→0.5, Microzoo 0.8→0.5, Mesozoo 0.8 (kept), Macrozoo 0.5→0.7
      Sprat:   Diatoms 0.8 (kept), Microzoo 0.8 (kept), Mesozoo 0.8→0.5, Macrozoo 0.4→0.3

    Diagnostic showed this halved planktivore overshoot at baseline:
      Herring: 10x→5.0x, Sprat: 10x→4.0x (with LTL=0.4).

    9 params: 4 larval + 4 adult mortality + 1 cod ingestion (same as Phase 1b).
    """
    return get_phase1b_params()


def get_phase1g_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 1g: Literature-validated baselines + dynamic accessibility.

    Baseline corrections applied (literature-validated):
      - Species-specific ingestion rates (herring 6.0, sprat 7.0, stickleback 5.0)
      - Stickleback larval mortality 0.4→3.5 (was 20-39x too low)
      - Flounder Linf 50→42 cm (FishBase Baltic range)
      - Herring Linf 30→27 cm (Central Baltic specific)
      - Herring F 0.06→0.15, Sprat F 0.25→0.32 (closer to ICES)
      - Stickleback fecundity 800→400 eggs/g

    Dynamic accessibility enabled (prey density-dependent scaling).

    Free params: 4 larval + 4 adult mortality + cod ingestion (same as Phase 1b).
    The literature corrections change the starting point, not the free parameters.
    """
    # Same free params as 1b, but starting from corrected baselines
    problem_species = [1, 2, 3, 7]  # herring, sprat, flounder, stickleback

    keys = []
    bounds = []
    x0 = []

    # Updated R18 larval mortality baselines (stickleback corrected from 0.4 to 3.5)
    r18_larval = {1: 8.0, 2: 9.0, 3: 12.0, 7: 3.5}
    r18_adult = {1: 0.001, 2: 0.05, 3: 0.05, 7: 0.001}

    for sp_idx in problem_species:
        keys.append(f"mortality.additional.larva.rate.sp{sp_idx}")
        bounds.append((-0.5, 2.0))  # 0.3 to 100
        x0.append(np.log10(max(r18_larval[sp_idx], 0.1)))

    for sp_idx in problem_species:
        keys.append(f"mortality.additional.rate.sp{sp_idx}")
        bounds.append((-2.5, 0.5))  # 0.003 to 3.16
        x0.append(np.log10(max(r18_adult[sp_idx], 0.003)))

    # Cod ingestion rate: parasite-adjusted (Ryberg et al. 2020)
    keys.append("predation.ingestion.rate.max.sp0")
    bounds.append((np.log10(1.5), np.log10(4.0)))  # 1.5 to 4.0
    x0.append(np.log10(3.5))  # start at R18 default

    return keys, bounds, x0


def get_phase2_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 2: fishing rates refinement (8 params, log10 space).

    Run after Phase 1 to fine-tune with fishing pressure.
    """
    keys = []
    bounds = []
    x0 = []

    r18_fishing = [0.08, 0.06, 0.25, 0.04, 0.03, 0.03, 0.02, 0.01, 0.01]
    # Per-species upper bounds: widen for flounder (sp3) and pikeperch (sp5) because
    # the 2026-04-24 phase 2 calibration had fsh3 pinned at the log10=0.0 ceiling —
    # DE wanted more fishing pressure. These two species have no natural-predator
    # control in the 8-species model, so fishing is the only lever until background
    # predators are added. sp8 cod_east (fsh8): CLAMPED to the 2019 moratorium
    # (F <= 0.05, log10 -1.3) so the eastern collapse is driven by elevated M +
    # RV recruitment failure (fidelity review), NOT by fishing — the DE otherwise
    # exploits high F as the cheapest depression lever.
    fishing_upper = [0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, np.log10(0.05)]
    for i in range(N_SPECIES):
        keys.append(f"fisheries.rate.base.fsh{i}")
        bounds.append((-2.5, fishing_upper[i]))
        x0.append(np.log10(max(r18_fishing[i], 0.003)))

    return keys, bounds, x0


def get_recruitment_ssbhalf_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Beverton-Holt ssb_half DE parameters (3 species).

    Cod (sp0) is held fixed at 120 kt (Bpa per ICES cod.27.24-32) via the
    baltic_param-reproduction.csv default; only sp3/sp4/sp5 are tunable.

    Bounds in log10(tonnes):
    - sp3 flounder: 5–200 kt (lumped Baltic stock; ICES splits into 4 sub-stocks)
    - sp4 perch:    0.5–50 kt (Curonian Lagoon, no ICES assessment)
    - sp5 pikeperch: 0.5–50 kt (Curonian Lagoon, no ICES assessment)
    """
    keys = [
        "stock.recruitment.ssbhalf.sp3",
        "stock.recruitment.ssbhalf.sp4",
        "stock.recruitment.ssbhalf.sp5",
    ]
    bounds = [
        (3.7, 5.3),  # sp3 flounder: 5k–200k t
        (2.7, 4.7),  # sp4 perch:    500–50k t
        (2.7, 4.7),  # sp5 pikeperch: 500–50k t
    ]
    x0 = [
        np.log10(50000.0),  # sp3 flounder mid-range
        np.log10(10000.0),  # sp4 perch mid-range
        np.log10(10000.0),  # sp5 pikeperch mid-range
    ]
    return keys, bounds, x0


def get_phase12_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 12: joint phase 1 + phase 2 + B-H ssb_half (27 params).

    Concatenates all mortality + fishing + recruitment params for joint
    optimization. Captures predator-prey feedback that sequential phase1→phase2
    missed, plus density-dependent recruitment (v0.11.0).
    """
    keys1, bounds1, x01 = get_phase1_params()
    keys2, bounds2, x02 = get_phase2_params()
    keys3, bounds3, x03 = get_recruitment_ssbhalf_params()
    return keys1 + keys2 + keys3, bounds1 + bounds2 + bounds3, x01 + x02 + x03


def get_phase13_shepherd_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 13: all 9 species on Shepherd SR; joint mortality + fishing +
    per-species ssb_half (sp0-8, both cod stocks free) + shape beta (sp0-8).

    After the cod disaggregation, cod_west (sp0) and cod_east (sp8) each have a
    free ssb_half (different stock scales). Bounds in log10 space (the objective
    applies 10**x); beta in
    (1.0, 3.0) -> (log10(1.0), log10(3.0)), x0 = log10(1.0) = 0.0 (at lower bound).
    Bounds tightened (2026-07-24) to [1.0, 3.0]: beta >= 1 FORBIDS under-compensation
    (which had left pikeperch uncapped at beta 0.5) and beta <= 3 avoids the
    over-crush that collapsed flounder. See the 5/8 equilibrium re-fit.

    ssb_half log10 bounds are first-pass, scaled to each species' biomass target;
    verify against data/baltic/reference/biomass_targets.csv before a long run.
    """
    keys1, bounds1, x01 = get_phase1_params()
    keys2, bounds2, x02 = get_phase2_params()

    # ssb_half for all 9 species (both cod stocks free after disaggregation). log10(tonnes).
    ssbhalf_log_bounds = {
        0: (3.7, 5.0),  # cod_west: 5k-100k t (western Bpa ~15k)
        1: (4.7, 6.3),  # herring: 50k-2M t
        2: (4.7, 6.3),  # sprat:   50k-2M t
        3: (3.7, 5.3),  # flounder: 5k-200k t
        4: (2.7, 4.7),  # perch:    0.5k-50k t
        5: (2.7, 4.7),  # pikeperch:0.5k-50k t
        6: (3.0, 5.0),  # smelt:    1k-100k t
        7: (3.0, 5.7),  # stickleback: 1k-500k t (recent HELCOM bloom estimates 150-300k t)
        8: (4.0, 5.3),  # cod_east: 10k-200k t (post-collapse SSB ~70k)
    }
    ssbhalf_x0_tonnes = {0: 1.5e4, 1: 3e5, 2: 3e5, 3: 5e4, 4: 1e4, 5: 1e4, 6: 1e4, 7: 1e4, 8: 7e4}
    ssbhalf_keys, ssbhalf_bounds, ssbhalf_x0 = [], [], []
    for i in range(N_SPECIES):
        ssbhalf_keys.append(f"stock.recruitment.ssbhalf.sp{i}")
        ssbhalf_bounds.append(ssbhalf_log_bounds[i])
        ssbhalf_x0.append(np.log10(ssbhalf_x0_tonnes[i]))

    # shape beta for all 9 species.
    shape_keys, shape_bounds, shape_x0 = [], [], []
    for i in range(N_SPECIES):
        shape_keys.append(f"stock.recruitment.shape.sp{i}")
        shape_bounds.append(
            (np.log10(1.0), np.log10(3.0))
        )  # >=1 forbids under-compensation; <=3 avoids over-crush
        shape_x0.append(np.log10(1.0))

    keys = keys1 + keys2 + ssbhalf_keys + shape_keys
    bounds = bounds1 + bounds2 + ssbhalf_bounds + shape_bounds
    x0 = x01 + x02 + ssbhalf_x0 + shape_x0
    # Cormorant top-down levers (Lever B); cormorant = sp16 on the disaggregated
    # 9-species config. x0 = the Task-4 max-grounded gate values.
    keys += ["species.biomass.multiplier.sp16", "predation.ingestion.rate.max.sp16"]
    bounds += [(np.log10(1.0), np.log10(3.0)), (np.log10(40.0), np.log10(80.0))]
    x0 += [np.log10(3.0), np.log10(80.0)]
    # Lever A (percid F) is FIXED, not optimised — drop fsh4/fsh5 by NAME here.
    # Do NOT edit the shared get_phase2_params (it also feeds phases 2/12).
    _drop = {"fisheries.rate.base.fsh4", "fisheries.rate.base.fsh5"}
    _keep = [i for i, k in enumerate(keys) if k not in _drop]
    keys, bounds, x0 = [keys[i] for i in _keep], [bounds[i] for i in _keep], [x0[i] for i in _keep]
    assert len(keys) == len(bounds) == len(x0)
    assert not (_drop & set(keys)), "percid F must stay fixed, not a free param"
    return keys, bounds, x0


def _log10_inside(value: float, *, upper: bool) -> float:
    """``log10(value)``, nudged by ULPs so that ``10 ** x`` lands on the inside of ``value``.

    ``10 ** log10(5.0)`` is 5.000000000000001. That is past the engine's [0.1, 5.0] half-saturation
    check, so evaluating a DE candidate on that bound raised ``ValueError`` from the config parse.
    ``run_simulation`` catches only timeouts, so that aborted a default DE run; only
    ``--isolated-eval`` turned it into the 1e6 penalty. An upper bound is stepped down until
    ``10 ** x <= value``, and a lower bound up until ``10 ** x >= value``.
    """
    x = float(np.log10(value))
    step = -np.inf if upper else np.inf
    while (10.0**x > value) if upper else (10.0**x < value):
        x = float(np.nextafter(x, step))
    return x


# The 4 FR-calibrated predators of phase 14. Canonical copy: FR_PREDATOR_SP in
# evaluate_calibration_vs_ices.py (not imported here to avoid a circular import); keep in sync.
PHASE14_FR_PREDATORS = (0, 5, 15, 16)


def apply_phase14_base(base_config: dict[str, str]) -> None:
    """Turn the production config into phase 14's base, in place.

    The single definition of that base, shared by ``run_calibration``, the phase-14 tests and
    ``scripts/phase14_fr_identifiability.py``. Phase 14 calibrates the functional response ON TOP
    OF THE CERTIFIED PRODUCTION MODEL: the only change is FR type III on
    ``PHASE14_FR_PREDATORS``, whose half-saturation K is the free parameter.

    Until 2026-11-17 the base also froze all 40 reconstructed phase-13 parameters (mortality,
    fishing, Shepherd SR) over production. On the post-split config that base was not a viable
    ecosystem (cod_west 1.1-1.7 Mt, cod_east and flounder at 0; #243), so the maintainer chose to
    build phase 14 on production instead. Production already runs Shepherd recruitment on all
    nine focal species, so nothing else needs setting.
    """
    for sp_idx in PHASE14_FR_PREDATORS:
        base_config[f"predation.functional.response.shape.sp{sp_idx}"] = "type3"


def get_phase14_params() -> tuple[list[str], list[tuple[float, float]], list[float]]:
    """Phase 14: tune predator functional-response half-saturation K for 4 predators,
    type-III fixed, on the production base (``apply_phase14_base``). log10 space; K in [0.5, 5.0].

    The 4 calibrated predators are cod_west (sp0), pikeperch (sp5), GreySeal (sp15, a
    background predator), and Cormorant (sp16, a background predator). FR shape is
    fixed to type3 for these four via base_config (see the ``phase == "14"`` branch);
    only the half-saturation K is free here. Bounds are log10(0.5)..log10(5.0), the upper one
    stepped one ULP down (``_log10_inside``): the objective applies 10**x, and 10**log10(5.0)
    is 5.000000000000001, past the engine's accepted FR-halfsat range [0.1, 5.0]. So the engine
    receives a K in [0.5, 5.0] up to one ULP at either face, always inside [0.1, 5.0]. (scipy's DE
    can map the lower face to 0.49999999999999994.) x0 = log10(1.0) = 0.0.

    Note: ``predation.functional.response.shape.sp{i}`` is the FR Holling form (set
    fixed to type3 in base_config) — a DIFFERENT key from the Shepherd SR
    ``stock.recruitment.shape.sp{i}`` beta exponent (production's own values).
    """
    keys = [
        "predation.functional.response.halfsat.sp0",  # cod
        "predation.functional.response.halfsat.sp5",  # pikeperch
        "predation.functional.response.halfsat.sp15",  # GreySeal (background)
        "predation.functional.response.halfsat.sp16",  # Cormorant (background)
    ]
    bounds = [(_log10_inside(0.5, upper=False), _log10_inside(5.0, upper=True))] * 4
    x0 = [float(np.log10(1.0))] * 4
    return keys, bounds, x0


# ---------------------------------------------------------------------------
# Calibration runner
# ---------------------------------------------------------------------------
_OPTIMIZER_CHOICES = ("de", "cmaes", "surrogate-de")


def _make_checkpoint_callback(
    checkpoint_path: Path,
    every_n: int,
    param_keys: list[str],
    bounds: list[tuple[float, float]],
    *,
    patience: int = 0,
    wall_clock_max_seconds: float | None = None,
    rel_improvement_threshold: float = 1e-6,
    # NEW (all default-None / safe; existing callers unchanged):
    phase: str = "unknown",
    optimizer: str = "de",
    evaluator=None,
    banded_targets: dict[str, tuple[float, float]] | None = None,
    generation_budget: int | None = None,
):
    """scipy DE callback combining checkpointing, early-stopping, and the
    main-thread re-evaluation that captures per-species residuals for the
    dashboard. See spec §6.5.1.

    Three concerns, one callback:
      1. **Checkpointing** — snapshot the current best every ``every_n`` gens
         via ``_write_progress_checkpoint`` (atomic via tmp + rename inside
         ``write_checkpoint``). Lets a SIGTERM'd long run still surface its
         best params. Set ``every_n=0`` to disable.
      2. **Patience-based early stop** — terminate after ``patience``
         consecutive generations without best-fun improvement. Returns True
         from the callback, which scipy DE treats as "stop now". Solves the
         multi-modal landscape problem where scipy's ``tol`` (population-std
         based) refuses to converge while the best-fun has clearly plateaued.
         Set ``patience=0`` to disable.
      3. **Wall-clock cap** — terminate after ``wall_clock_max_seconds``
         regardless of convergence. A hard ceiling so a forgotten run can
         never grow unbounded. Set to ``None`` to disable.

    Origin (2026-05-03 incident): the prior 75h+ phase 12 run found
    f=1.7735 at step 65 (~42h elapsed) and then plateaued for 40 more
    generations / ~33h with no improvement. scipy's ``tol`` never triggered
    because population diversity stayed high. Result was lost on kill
    because the running script pre-dated checkpointing. Patience + wall-
    clock cap together make this category of incident structurally impossible.

    Improvement is measured against the best-fun-ever seen by this callback,
    requiring a relative improvement of at least ``rel_improvement_threshold``
    (default 1e-6) to count — guards against tiny floating-point oscillation
    being mistaken for progress.
    """
    import functools
    import logging

    # S1: _write_progress_checkpoint lives in osmose/calibration/checkpoint.py.
    from osmose.calibration.checkpoint import _write_progress_checkpoint

    logger = logging.getLogger("osmose.calibration.checkpoint_callback")
    state: dict = {
        "gen": 0,
        "best_fun_seen": None,  # not set until first datum arrives
        "gens_since_improvement": 0,
        "start_time": time.time(),
    }

    # scipy 1.10+ inspects the callback's parameter set; if it equals
    # exactly {'intermediate_result'}, scipy passes an OptimizeResult
    # (with .x and .fun). Otherwise scipy falls back to the legacy
    # (xk, convergence) signature, which has no .fun — making
    # checkpointing impossible. We use functools.wraps with a template
    # function so inspect.signature reports {'intermediate_result'}
    # while the actual callable still accepts *args/**kw for direct
    # legacy-form test calls.
    def _scipy_signature_template(intermediate_result):  # pragma: no cover
        pass

    @functools.wraps(_scipy_signature_template)
    def callback(intermediate_result, *_args, **_kw):
        state["gen"] += 1
        try:
            best_x = np.asarray(intermediate_result.x, dtype=float)
            best_fun = float(intermediate_result.fun)
        except AttributeError:
            # Legacy scipy signature (xk, convergence=val) — skip cleanly.
            return None

        # Track improvement. The first finite datum always counts. After
        # that, a new best must beat the prior by more than the relative
        # threshold to count, otherwise tiny oscillations would forever
        # reset the patience counter.
        prior_best = state["best_fun_seen"]
        if (
            prior_best is None
            or best_fun < prior_best - max(abs(prior_best), 1.0) * rel_improvement_threshold
        ):
            state["best_fun_seen"] = best_fun
            state["gens_since_improvement"] = 0
        else:
            state["gens_since_improvement"] += 1

        # Checkpoint snapshot via the shared helper (atomic write inside
        # write_checkpoint). The helper also captures per-species residuals
        # via main-thread evaluator re-eval when evaluator is provided.
        if every_n > 0 and state["gen"] % every_n == 0:
            _write_progress_checkpoint(
                checkpoint_path,
                state,
                best_x,
                best_fun,
                optimizer,
                phase,
                generation_budget,
                param_keys,
                bounds,
                evaluator,
                banded_targets,
                logger,
            )

        # Patience-based early stop.
        if patience > 0 and state["gens_since_improvement"] >= patience:
            print(
                f"[early-stop] {patience} generations without improvement "
                f"(best={state['best_fun_seen']:.6f}); terminating DE",
                flush=True,
            )
            return True

        # Wall-clock cap.
        if wall_clock_max_seconds is not None:
            elapsed = time.time() - state["start_time"]
            if elapsed > wall_clock_max_seconds:
                print(
                    f"[early-stop] wall-clock cap "
                    f"{wall_clock_max_seconds:.0f}s reached "
                    f"(elapsed={elapsed:.0f}s, best={state['best_fun_seen']:.6f}); "
                    f"terminating DE",
                    flush=True,
                )
                return True

        return None

    return callback


def _dispatch_optimizer(
    optimizer: str,
    objective,
    bounds: list[tuple[float, float]],
    x0: list[float],
    init_pop: np.ndarray,
    *,
    maxiter: int,
    popsize: int,
    tol: float,
    workers: int,
    seed: int,
    de_callback=None,
    engine: str = "python",
) -> dict:
    """Dispatch to the chosen optimizer; return a normalised result dict.

    Result schema: ``{x, fun, nfev, success, message}``. Optimizer-specific
    extras (``history``, ``X_train``, etc.) pass through unchanged.

    DE consumes the pre-built ``init_pop`` (LHS + R18 neighbourhood).
    CMA-ES and surrogate-DE generate their own initial samples internally
    and only need ``x0`` — the ``init_pop`` is unused for those paths.

    ``de_callback``: optional scipy DE callback (typically built by
    ``_make_checkpoint_callback``). Only consumed by the DE branch; CMA-ES
    and surrogate-DE have separate iteration models and ignore it.
    """
    if optimizer == "de":
        # scipy's workers=W would fork its own Pool. Fork ours instead, with the worker thread
        # rule (max(1, physical cores // W)) as the initializer, so each worker applies it in
        # its own process: unrestricted DE workers oversubscribe the cores
        # (docs/perf/2026-11-14-worker-thread-sweep.md). The parent must not touch Numba's
        # threads -- on the GNU OpenMP layer a child forked afterwards is terminated when it runs
        # a parallel kernel. The isolated-eval map applies the rule in its own children.
        pool_cm: contextlib.AbstractContextManager = contextlib.nullcontext()
        if isinstance(workers, int) and workers != 1:
            n_pool = (os.cpu_count() or 1) if workers == -1 else workers  # scipy: -1 = all CPUs
            _assert_may_fork("the DE worker pool")
            pool_cm = mp.get_context("fork").Pool(
                n_pool, initializer=_init_worker, initargs=(n_pool, engine)
            )
        with pool_cm as pool:
            result = differential_evolution(
                objective,
                bounds,
                maxiter=maxiter,
                init=init_pop,
                seed=seed,
                tol=tol,
                mutation=(0.5, 1.5),
                recombination=0.8,
                disp=True,
                polish=False,  # L-BFGS-B unreliable on noisy landscape
                workers=pool.map if pool is not None else workers,
                updating="deferred",  # required when workers > 1
                callback=de_callback,
            )
        return {
            "x": np.asarray(result.x, dtype=float),
            "fun": float(result.fun),
            "nfev": int(result.nfev),
            "success": bool(result.success),
            "message": str(result.message),
        }
    if optimizer == "cmaes":
        from osmose.calibration.cmaes_runner import run_cmaes

        return run_cmaes(
            objective,
            bounds,
            x0=x0,
            sigma0=0.3,
            popsize=popsize if popsize > 0 else None,
            maxiter=maxiter,
            tol=tol,
            seed=seed,
            workers=workers,
            verbose=True,
        )
    if optimizer == "surrogate-de":
        from osmose.calibration.surrogate_de import surrogate_assisted_de

        n_dim = len(bounds)
        result = surrogate_assisted_de(
            objective,
            bounds,
            x0=x0,
            n_initial=max(20, 5 * n_dim),
            n_iterations=6,
            n_topk=30,
            workers=workers,
            seed=seed,
            verbose=True,
        )
        # Add scipy-style fields for downstream compatibility. surrogate-DE
        # has no convergence concept (fixed-iteration loop), so success is
        # whether the final training set is non-empty.
        result["success"] = bool(len(result.get("y_train", [])) > 0)
        result["message"] = (
            f"surrogate-DE: {len(result.get('history', [])) - 1} refinement iterations "
            f"completed; nfev={result['nfev']}"
        )
        return result
    raise ValueError(f"unknown optimizer: {optimizer!r}; choices are {_OPTIMIZER_CHOICES}")


def apply_warm_start(
    warm_start_path: Path,
    param_keys: list[str],
    x0: list[float],
    skip_keys: set[str],
) -> tuple[list[float], list[str], list[str]]:
    """Override x0 entries from a prior calibration's log10_parameters.

    Returns (new_x0, applied_keys, skipped_keys). Keys in `skip_keys` are
    explicitly excluded (e.g. when bounds changed for that param). Keys absent
    from the JSON keep their computed x0 (e.g. ssb_half params not in a
    pre-B-H result).
    """
    with open(warm_start_path) as f:
        data = json.load(f)
    log_params = data.get("log10_parameters", {})
    new_x0 = list(x0)
    applied: list[str] = []
    skipped: list[str] = []
    for i, key in enumerate(param_keys):
        if key in skip_keys:
            skipped.append(key)
            continue
        if key in log_params:
            new_x0[i] = float(log_params[key])
            applied.append(key)
    return new_x0, applied, skipped


def _require_csharp(effective_config: dict[str, str], optimizer: str = "de") -> None:
    """Refuse a C# calibration that cannot work, before anything runs. ``effective_config`` is
    the config the evaluations run: the base after the phase's edits, with the starting point's
    overrides applied. Checking the stock file would miss a feature a phase switches on."""
    if optimizer != "de":
        raise SystemExit(
            f"--engine csharp runs with --optimizer de only: {optimizer!r} evaluates through "
            "joblib, which has not been tried with the C# engine"
        )
    from osmose.engine_cs import csharp_engine_available
    from osmose.engine_cs.capabilities import csharp_engine_block_reason

    available, why = csharp_engine_available()
    if not available:
        raise SystemExit(f"--engine csharp: the C# engine is not available here: {why}")
    reason = csharp_engine_block_reason(effective_config)
    if reason is not None:
        raise SystemExit(
            f"--engine csharp: the C# engine cannot run this calibration's config: {reason}"
        )


def _preflight_csharp(objective, x0, timeout_s: float) -> float:
    """Evaluate the starting point once on the C# engine, in a forked child, and stop if it
    fails. A failed evaluation scores the 1e6 penalty and a crashed worker does too, so an
    engine that cannot run here would otherwise hand the optimizer a flat landscape for hours.
    Forked, because this process must not host the runtime before the workers are forked."""
    try:
        value = _ForkedReeval(objective, timeout_s=timeout_s)(np.asarray(x0, dtype=float))
    except (RuntimeError, TimeoutError) as exc:
        raise SystemExit(
            f"--engine csharp: the first evaluation (the starting point) failed: {exc}"
        ) from exc
    if not np.isfinite(value) or value >= 1e6:
        raise SystemExit(
            "--engine csharp: the first evaluation (the starting point) returned the failure "
            f"penalty ({value:g}): the C# engine did not complete the simulation"
        )
    return float(value)


def _engine_tag(engine: str) -> str:
    """'' for the Python engine, '_csharp' for the C# engine: the suffix of a run's checkpoint
    and results files, so a C# run never replaces a Python one (other scripts and the phase
    chain read ``phase<N>_results.json``)."""
    return "" if engine == "python" else f"_{engine}"


CROSS_ENGINE_NOTE = ", calibrated on the PYTHON engine"


def _earlier_phase_results(phase_label: str, engine: str) -> tuple[Path | None, str]:
    """The results file a run on ``engine`` reads for an EARLIER phase, and a note for the log.

    An engine reads its own results first. The C# engine falls back to the Python engine's
    file, which is the calibration of record, and the note says so: a C# run on parameters the
    Python engine calibrated is a legitimate cross-check, but it must not pass for a C# chain.
    The Python engine reads only its own file, as it always has, and its note is empty.
    """
    canonical = RESULTS_DIR / f"phase{phase_label}_results.json"
    if engine == "python":
        return (canonical if canonical.exists() else None), ""
    own = RESULTS_DIR / f"phase{phase_label}{_engine_tag(engine)}_results.json"
    if own.exists():
        return own, ""
    if canonical.exists():
        return canonical, CROSS_ENGINE_NOTE
    return None, ""


def run_calibration(
    phase: str,
    seeding_mode: str | None = None,
    maxiter: int = 200,
    n_seeds: int = 1,
    n_years: int = 40,
    popsize: int = 15,
    popsize_mult: int = 10,
    tol: float = 0.005,
    warm_start_path: Path | None = None,
    skip_warm_start_keys: list[str] | None = None,
    optimizer: str = "de",
    checkpoint_every: int = 5,
    patience: int = 20,
    wall_clock_cap_h: float = 12.0,
    a2: bool = False,
    sim_timeout_s: float | None = None,
    isolated_eval: bool = False,
    weight_floor: float = 0.0,
    engine: str = "python",
) -> dict:
    """Run differential evolution calibration for the specified phase."""
    from osmose.config.reader import OsmoseConfigReader

    print(f"=== Baltic Sea Calibration — Phase {phase} ===", flush=True)
    print(f"Config: {BALTIC_CONFIG}")
    print(f"Simulation years: {n_years}, DE maxiter: {maxiter}, popsize: {popsize}", flush=True)

    # Guard: --a2 and --phase a2r are independent code paths and would silently hybridize.
    if phase == "a2r" and a2:
        raise SystemExit(
            "--a2 cannot be combined with --phase a2r (independent code paths would silently hybridize)"
        )

    # Load base config
    reader = OsmoseConfigReader()
    base_config = reader.read(BALTIC_CONFIG)
    _refuse_mixed_fleets(base_config)
    if a2:
        base_config = enable_a2_base_config(base_config)
        print("Chunk A2 depletion ENABLED for calibration (zoo regrowth co-optimized).", flush=True)

    # Load targets
    targets = load_targets()
    print(f"Targets loaded for {len(targets)} species")
    for t in targets:
        print(f"  {t.species}: {t.target:,.0f} t (range {t.lower:,.0f}–{t.upper:,.0f})")

    # Get phase params
    if a2:
        param_keys, bounds, x0 = get_a2_params()
    elif phase == "1":
        param_keys, bounds, x0 = get_phase1_params()
    elif phase == "1b":
        param_keys, bounds, x0 = get_phase1b_params()
    elif phase == "1c":
        param_keys, bounds, x0 = get_phase1c_params()
    elif phase == "a2r":
        param_keys, bounds, x0 = get_a2r_params()
    elif phase == "1d":
        param_keys, bounds, x0 = get_phase1b_params()  # same 9 params as 1b
    elif phase == "1e":
        param_keys, bounds, x0 = get_phase1e_params()  # 1b + sprat fishing
    elif phase == "1f":
        param_keys, bounds, x0 = get_phase1f_params()  # 1b params, literature matrix
    elif phase == "1g":
        param_keys, bounds, x0 = get_phase1g_params()  # literature-validated baselines
    elif phase == "2":
        param_keys, bounds, x0 = get_phase2_params()
    elif phase == "12":
        param_keys, bounds, x0 = get_phase12_params()
    elif phase == "13":
        param_keys, bounds, x0 = get_phase13_shepherd_params()
    elif phase == "14":
        param_keys, bounds, x0 = get_phase14_params()
    else:
        raise ValueError(f"Unknown phase: {phase}")

    # GitHub #143 A/B: select how seeded biomass becomes eggs. Injected here so the calibration
    # runs under the same mode it will later be certified and scored under; without this the
    # refit would silently optimise against the default (stock_recruitment).
    if seeding_mode is not None:
        base_config["population.seeding.mode"] = seeding_mode
        print(f"Seeding mode: {seeding_mode}")

    # Phase a2r: bounded depletion refit (spec 2026-08-08 Phase 1 contingency). Depletion base
    # config (phytoplankton regrowth pinned fast) + gate-species-only targets with a raised
    # weight floor, so the DE can't trade away perch/flounder/stickleback while chasing the
    # indicative-only pikeperch/smelt overshoots (which get_a2r_targets already excludes).
    if phase == "a2r":
        base_config = enable_a2_base_config(base_config)
        targets = get_a2r_targets()
        weight_floor = 0.5
        print(
            f"Phase a2r: depletion base ENABLED, {len(targets)} gate-species targets, "
            f"weight_floor={weight_floor}"
        )

    # Phase 1d: pre-fix LTL plankton accessibility at 0.4 (down from R18 0.8)
    if phase == "1d":
        for sp_idx in LTL_RESOURCE_INDICES:
            base_config[f"species.accessibility2fish.sp{sp_idx}"] = "0.4"
        print("Phase 1d: LTL accessibility pre-fixed at 0.4 (structural correction)")

    # Phase 1e: pre-fix LTL accessibility at 0.3 (aggressive plankton reduction)
    # Diagnostic: sprat baseline drops from 4.2x (at 0.4) to 3.2x (at 0.3)
    if phase == "1e":
        for sp_idx in LTL_RESOURCE_INDICES:
            base_config[f"species.accessibility2fish.sp{sp_idx}"] = "0.3"
        print("Phase 1e: LTL accessibility pre-fixed at 0.3 + sprat fishing free")

    # Phase 1f: literature-adjusted accessibility matrix (already in CSV) + LTL=0.4
    # Herring/sprat plankton access differentiated per Lankov et al. 2010 & Möllmann 1998
    if phase == "1f":
        for sp_idx in LTL_RESOURCE_INDICES:
            base_config[f"species.accessibility2fish.sp{sp_idx}"] = "0.4"
        print("Phase 1f: Literature-adjusted matrix + LTL=0.4")

    # Phase 1g: literature-validated baselines + dynamic accessibility + LTL=0.4
    # All baseline corrections already applied to config files
    if phase == "1g":
        for sp_idx in LTL_RESOURCE_INDICES:
            base_config[f"species.accessibility2fish.sp{sp_idx}"] = "0.4"
        base_config["predation.accessibility.dynamic.enabled"] = "true"
        base_config["predation.accessibility.dynamic.exponent"] = "1.0"
        base_config["predation.accessibility.dynamic.floor"] = "0.05"
        print("Phase 1g: Literature-validated baselines + dynamic accessibility + LTL=0.4")

    # Phase 2: inherit calibrated mortality params from phase 1 as fixed base_config
    # overrides. Without this, phase 2 would run with R18 defaults, which would reintroduce
    # the smelt/stickleback extinction risk phase 1 just eliminated.
    if phase == "2":
        p1_file, p1_note = _earlier_phase_results("1", engine)
        if p1_file is not None:
            with open(p1_file) as f:
                p1_data = json.load(f)
            for key, val in p1_data.get("parameters", {}).items():
                base_config[key.lower()] = str(val)
            print(
                f"Phase 2: inherited {len(p1_data.get('parameters', {}))} "
                f"calibrated params from {p1_file.name}{p1_note}"
            )
        else:
            print(
                "Phase 2 WARNING: no phase1_results.json found — running on R18 defaults "
                "(risks re-introducing smelt/stickleback extinction)."
            )

    # Phase 12: joint optimization. No inheritance needed; both phase 1 + 2 params are free.
    # This captures predator-prey feedback that sequential phase1→phase2 missed.
    if phase == "12":
        print(
            "Phase 12: joint optimization of 27 params (16 mortality + 8 fishing "
            "+ 3 B-H ssb_half). Captures trophic cascade feedback + density-dependent "
            "recruitment."
        )

    if phase == "13":
        for sp_idx in range(N_SPECIES):
            base_config[f"stock.recruitment.type.sp{sp_idx}"] = "shepherd"
        # cod disaggregated: cod_west (sp0) and cod_east (sp8) ssb_half are both
        # free params now (no fixed sp0 Bpa) — the two stocks have different scales.
        print(
            f"Phase 13: all {N_SPECIES} species on Shepherd SR; tuning mortality + fishing "
            f"+ ssb_half (sp0-{N_SPECIES - 1}) + shape beta (sp0-{N_SPECIES - 1})."
        )

    if phase == "14":
        apply_phase14_base(base_config)
        print("Phase 14: base = certified production config (no phase-13 freeze; #243)")
        print(
            "Phase 14: FR type-III on cod_west(sp0)/pikeperch(sp5)/GreySeal(sp15)/"
            "Cormorant(sp16); tuning 4 halfsat K."
        )

    # Apply warm-start (Tier B1): override x0 entries from a prior result JSON.
    # Keys absent from the JSON keep their computed default (e.g. new B-H
    # ssb_half params won't be in a pre-v0.11.0 result). Keys in skip set are
    # excluded — useful when bounds changed (e.g. cod sp0 after dropping the
    # cod-floor: old optimum sat at log10≈0.57 against a (-0.523, 0.7) bound,
    # which biases the new (-3.0, 0.7) search incorrectly post-B-H).
    if warm_start_path is not None:
        skip_set = set(skip_warm_start_keys or [])
        x0, applied, skipped = apply_warm_start(warm_start_path, param_keys, x0, skip_set)
        print(f"\nWarm-start: loaded {len(applied)} params from {warm_start_path}")
        if applied:
            print(f"  Applied: {', '.join(applied)}")
        if skipped:
            print(f"  Skipped (explicit): {', '.join(skipped)}")
        not_in_json = [k for k in param_keys if k not in applied and k not in skipped]
        if not_in_json:
            print(f"  Not in JSON (kept default x0): {', '.join(not_in_json)}")

    print(f"\nFree parameters ({len(param_keys)}):")
    for key, (lo, hi), x0_val in zip(param_keys, bounds, x0):
        config_key = key.lower()
        current = base_config.get(config_key, "?")
        print(f"  {key}: log10 bounds [{lo:.1f}, {hi:.1f}] (current: {current}, x0: {x0_val:.3f})")

    if engine == "csharp":
        effective = dict(base_config)
        effective["output.minimal.enabled"] = "true"  # as run_simulation runs an evaluation
        effective.update(expand_param_overrides(param_keys, np.asarray(x0, dtype=float), True))
        _require_csharp(effective, optimizer)
        print("Engine: C# (evaluations in the workers; results under *_csharp_*.json)", flush=True)

    # Build objective
    objective = make_objective(
        base_config,
        targets,
        param_keys,
        n_years=n_years,
        seed=42,
        use_log_space=True,
        sim_timeout_s=sim_timeout_s,
        weight_floor=weight_floor,
        engine=engine,
    )

    # Initialize DE population: mixed strategy
    # - First member: exact R18 values
    # - 30% near R18 (±15% perturbation for local exploitation)
    # - 70% Latin Hypercube for global exploration
    n_params = len(param_keys)
    eff_popsize = max(popsize, popsize_mult * n_params)
    rng = np.random.default_rng(42)
    x0_arr = np.array(x0)
    bounds_arr = np.array(bounds)
    widths = bounds_arr[:, 1] - bounds_arr[:, 0]

    n_r18 = max(1, int(0.3 * eff_popsize))  # 30% near R18
    n_lhs = eff_popsize - n_r18  # 70% LHS global

    init_pop = np.zeros((eff_popsize, n_params))

    # First member: exact R18
    init_pop[0] = x0_arr

    # R18 neighborhood (±15% of bound range)
    for i in range(1, n_r18):
        perturbation = rng.uniform(-0.15, 0.15, n_params) * widths
        candidate = x0_arr + perturbation
        init_pop[i] = np.clip(candidate, bounds_arr[:, 0], bounds_arr[:, 1])

    # Latin Hypercube Sampling for global coverage
    from scipy.stats.qmc import LatinHypercube

    lhs_sampler = LatinHypercube(d=n_params, seed=rng)
    lhs_samples = lhs_sampler.random(n=n_lhs)  # [0, 1]^d
    for i in range(n_lhs):
        init_pop[n_r18 + i] = bounds_arr[:, 0] + lhs_samples[i] * widths

    # Run the chosen optimizer.
    # Workers cap default 8 (memory: each 50-y OSMOSE sim holds ~400 MB; 28
    # concurrent workers on a 28-thread box exhausted 32 GB and thrashed
    # 2026-04-24). 8 × 400 MB = 3.2 GB — comfortable. Override with
    # OSMOSE_DE_WORKERS env var.
    workers = int(os.environ.get("OSMOSE_DE_WORKERS", "8"))
    if engine == "csharp":
        # The C# engine takes its thread count per run. In the workers: the worker rule, as the
        # Python engine's Numba threads get (physical cores // workers). Then one evaluation of
        # the starting point, before any worker exists, to fail now and not as penalties.
        from osmose.engine.thread_policy import physical_budget, worker_thread_count

        n_eval_procs = (os.cpu_count() or 1) if workers == -1 else max(1, workers)
        objective.engine_threads = worker_thread_count(n_eval_procs) or physical_budget()
        f0 = _preflight_csharp(objective, x0, timeout_s=sim_timeout_s or 600.0)
        print(
            f"C# preflight: the starting point evaluates to {f0:.6f} "
            f"({objective.engine_threads} thread(s) per evaluation)",
            flush=True,
        )
    if isolated_eval:
        # Isolate every eval in a killable subprocess so a pathological candidate that crashes
        # or hangs its worker becomes a penalty instead of deadlocking the DE pool.
        kill_to = sim_timeout_s or 600.0
        n_iso = workers
        workers = isolated_eval_map(kill_to, n_iso, penalty=1e6, engine=engine)
        print(f"Isolated-eval executor ON ({n_iso} procs, per-eval kill-timeout {kill_to:.0f}s).")
    print(
        f"\nStarting optimizer={optimizer!r} (eff_popsize={eff_popsize}, "
        f"maxiter={maxiter}, workers={'isolated' if isolated_eval else workers})..."
    )
    print(
        f"Init: {n_r18} near R18, {n_lhs} LHS global "
        f"(consumed by DE; CMA-ES and surrogate-DE generate their own)"
    )

    # Build the DE callback combining checkpointing + early-stop. Only the
    # DE path consumes it; CMA-ES and surrogate-DE have their own iteration
    # bounds. Without this, scipy DE's tol-based termination can fail to
    # converge on multi-modal landscapes — observed 2026-05-03 when a 75h+
    # phase 12 run plateaued at f=1.7735 for 40 generations / ~33h with no
    # improvement, never triggering tol because the population stayed diverse.
    de_callback = None
    # Hoisted out of the optimizer=="de" conditional so the post-run save_run
    # call (further down) can read them unconditionally.
    evaluator_instance = objective if hasattr(objective, "targets") else None
    banded_targets_dict = (
        {t.species: (t.lower, t.upper) for t in evaluator_instance.targets}
        if evaluator_instance is not None
        else None
    )
    if optimizer == "de" and (checkpoint_every > 0 or patience > 0 or wall_clock_cap_h > 0):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint_path = (
            RESULTS_DIR / f"phase{phase.replace('/', '_')}{_engine_tag(engine)}_checkpoint.json"
        )
        wall_clock_cap_s = wall_clock_cap_h * 3600.0 if wall_clock_cap_h > 0 else None
        # Derive banded_targets dict from the evaluator's targets for the
        # main-thread re-eval that captures per-species residuals. The
        # evaluator (an _ObjectiveWrapper) is the same instance the DE
        # workers call — re-evaluating best_x in-thread is deterministic
        # because the engine rebuilds its PCG64 state from evaluator.seed
        # on every run. See spec §6.5.1.
        # With forked DE workers the checkpoint's re-evaluation must not run the engine in this
        # process (GNU OpenMP fork hazard; see _ForkedReeval), so it runs in a forked child.
        forked_workers = isolated_eval or (isinstance(workers, int) and workers != 1)
        checkpoint_evaluator = (
            _ForkedReeval(evaluator_instance, timeout_s=sim_timeout_s or 600.0)
            if forked_workers and evaluator_instance is not None
            else evaluator_instance
        )
        de_callback = _make_checkpoint_callback(
            checkpoint_path,
            checkpoint_every,
            param_keys,
            bounds,
            patience=patience,
            wall_clock_max_seconds=wall_clock_cap_s,
            phase=phase,
            optimizer="de",
            evaluator=checkpoint_evaluator,
            banded_targets=banded_targets_dict,
            generation_budget=maxiter,
        )
        msg_parts = []
        if checkpoint_every > 0:
            msg_parts.append(f"checkpoint every {checkpoint_every} gens")
        if patience > 0:
            msg_parts.append(f"early-stop after {patience} stale gens")
        if wall_clock_cap_h > 0:
            msg_parts.append(f"wall-clock cap {wall_clock_cap_h:.1f}h")
        print(f"DE callback: {'; '.join(msg_parts)} → {checkpoint_path}")

    t0 = time.time()

    result = _dispatch_optimizer(
        optimizer,
        objective,
        bounds,
        x0,
        init_pop,
        maxiter=maxiter,
        popsize=popsize,
        tol=tol,
        workers=workers,
        seed=42,
        de_callback=de_callback,
        engine=engine,
    )
    # The last fork is done. What follows runs in this process, one run at a time: the C#
    # engine gets the machine's physical cores again.
    objective.engine_threads = None

    elapsed = time.time() - t0
    print(f"\n{optimizer} completed in {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    print(f"Success: {result['success']}")
    print(f"Message: {result['message']}")
    print(f"Function evaluations: {result['nfev']}")
    print(f"Best objective (single-seed): {result['fun']:.6f}")

    # Multi-seed re-ranking of best solution
    # Single-seed optimization can overfit; validate on multiple seeds
    rerank_seeds = [42, 123, 7, 999, 2024]
    print(f"\n=== Multi-seed re-ranking ({len(rerank_seeds)} seeds) ===")
    best_x = np.asarray(result["x"], dtype=float)
    best_overrides: dict[str, str] = {}
    for i, key in enumerate(param_keys):
        log_val = best_x[i]
        actual_val = 10.0**log_val
        best_overrides[key] = str(actual_val)

    rerank_objectives = []
    for rs in rerank_seeds:
        obj_fn = make_objective(
            base_config,
            targets,
            param_keys,
            n_years=n_years,
            seed=rs,
            use_log_space=True,
            sim_timeout_s=sim_timeout_s,
            weight_floor=weight_floor,
            engine=engine,
        )
        obj_val = obj_fn(best_x)
        rerank_objectives.append(obj_val)

    mean_obj = float(np.mean(rerank_objectives))
    std_obj = float(np.std(rerank_objectives))
    print(f"  Per-seed objectives: {[f'{v:.4f}' for v in rerank_objectives]}")
    print(f"  Mean: {mean_obj:.4f} ± {std_obj:.4f}")
    print(f"  (Single-seed was: {result['fun']:.4f})")

    # Decode results
    optimized: dict[str, float] = {}
    print("\n=== Optimized Parameters ===")
    for i, key in enumerate(param_keys):
        log_val = best_x[i]
        actual_val = 10.0**log_val
        optimized[key] = actual_val
        print(f"  {key}: {actual_val:.6f} (log10: {log_val:.4f})")

    # Multi-seed validation
    if n_seeds > 1:
        print(f"\n=== Multi-seed validation ({n_seeds} seeds) ===")
        overrides = {k: str(v) for k, v in optimized.items()}
        all_stats = []
        for seed in range(n_seeds):
            stats = run_simulation(
                base_config, overrides, n_years=n_years, seed=seed, engine=engine
            )
            all_stats.append(stats)
            print(
                f"  Seed {seed}: "
                + ", ".join(f"{sp}={stats.get(f'{sp}_mean', 0):.0f}" for sp in SPECIES_NAMES)
            )

        # Mean across seeds
        print("\n  Mean across seeds:")
        for sp in SPECIES_NAMES:
            means = [s.get(f"{sp}_mean", 0) for s in all_stats]
            cvs = [s.get(f"{sp}_cv", 0) for s in all_stats]
            target = next((t.target for t in targets if t.species == sp), 0)
            ratio = np.mean(means) / target if target > 0 else float("inf")
            print(
                f"    {sp:15s}: {np.mean(means):>12,.0f} t "
                f"(target: {target:>10,.0f}, ratio: {ratio:.2f}, "
                f"mean CV: {np.mean(cvs):.3f})"
            )

    # New: persist to History tab via save_run (additive — the existing
    # phase{N}_results.json write below is preserved).
    best_x_log10 = tuple(float(v) for v in best_x)
    final_residuals: list[tuple[str, float, float]] | None
    if evaluator_instance is not None and banded_targets_dict is not None:
        try:
            evaluator_instance.last_per_species_residuals = None
            evaluator_instance(best_x)
            final_residuals = evaluator_instance.last_per_species_residuals
        except Exception:
            final_residuals = None
    else:
        final_residuals = None

    _save_run_for_de(
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "algorithm": "de",
            "engine": engine,
            "phase": phase,
            "parameters": list(param_keys),
            "results": {
                "best_objective": float(result["fun"]),
                "best_parameters": {k: float(10.0**v) for k, v in zip(param_keys, best_x_log10)},
                "duration_seconds": time.time() - t0,
                "n_evaluations": int(result.get("nfev", 0)),
                "per_species_residuals_final": (
                    [r for _, r, _ in final_residuals] if final_residuals else None
                ),
                "per_species_sim_biomass_final": (
                    [b for _, _, b in final_residuals] if final_residuals else None
                ),
                "species_labels": ([s for s, _, _ in final_residuals] if final_residuals else None),
            },
        }
    )

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_file = RESULTS_DIR / f"phase{phase.replace('/', '_')}{_engine_tag(engine)}_results.json"
    save_data = {
        "phase": phase,
        "optimizer": optimizer,
        "engine": engine,
        "objective_single_seed": float(result["fun"]),
        "objective_multiseed_mean": mean_obj,
        "objective_multiseed_std": std_obj,
        "objective_per_seed": [float(v) for v in rerank_objectives],
        "n_evaluations": int(result["nfev"]),
        "elapsed_seconds": elapsed,
        "parameters": {k: float(v) for k, v in optimized.items()},
        "log10_parameters": {k: float(best_x[i]) for i, k in enumerate(param_keys)},
        "bounds_log10": {k: list(b) for k, b in zip(param_keys, bounds)},
    }
    with open(results_file, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {results_file}")

    return save_data


# ---------------------------------------------------------------------------
# Validation run
# ---------------------------------------------------------------------------
def validate_calibration(n_years: int = 50, n_seeds: int = 3, engine: str = "python") -> None:
    """Run a long validation simulation with calibrated parameters."""
    from osmose.config.reader import OsmoseConfigReader

    print(f"=== Baltic Sea Calibration — Validation ({n_years} years, {n_seeds} seeds) ===")

    reader = OsmoseConfigReader()
    base_config = reader.read(BALTIC_CONFIG)
    _refuse_mixed_fleets(base_config)
    targets = load_targets()

    # Load best parameters from all phases
    overrides: dict[str, str] = {}
    for phase_num in [1, 2]:
        results_file, note = _earlier_phase_results(str(phase_num), engine)
        if results_file is not None:
            with open(results_file) as f:
                data = json.load(f)
            for key, val in data["parameters"].items():
                overrides[key] = str(val)
            source = "" if engine == "python" else f" from {results_file.name}{note}"
            print(f"Loaded phase {phase_num} parameters ({len(data['parameters'])} params){source}")

    if not overrides:
        print("No calibration results found. Run calibration first.")
        return

    print(f"Total overrides: {len(overrides)}")
    for k, v in sorted(overrides.items()):
        print(f"  {k} = {v}")

    if engine == "csharp":
        _require_csharp(dict(base_config) | {"output.minimal.enabled": "true"} | overrides)

    # Run validation
    print(f"\nRunning {n_seeds} validation simulations ({n_years} years each)...")
    all_stats = []
    for seed in range(n_seeds):
        print(f"\n  Seed {seed}...")
        stats = run_simulation(base_config, overrides, n_years=n_years, seed=seed, engine=engine)
        all_stats.append(stats)

    # Summary
    target_dict = {t.species: t for t in targets}
    print("\n" + "=" * 90)
    print(
        f"{'Species':>15}  {'Mean Biomass':>14}  {'Target':>10}  "
        f"{'Ratio':>7}  {'CV':>6}  {'Trend':>7}  {'Status'}"
    )
    print("-" * 90)

    all_pass = True
    for sp in SPECIES_NAMES:
        means = [s.get(f"{sp}_mean", 0) for s in all_stats]
        cvs = [s.get(f"{sp}_cv", 0) for s in all_stats]
        trends = [s.get(f"{sp}_trend", 0) for s in all_stats]

        mean_biomass = np.mean(means)
        mean_cv = np.mean(cvs)
        mean_trend = np.mean(trends)

        t = target_dict.get(sp)
        if t:
            ratio = mean_biomass / t.target
            in_range = t.lower <= mean_biomass <= t.upper
            stable = mean_cv < 0.3
            at_eq = mean_trend < 0.1
            status = "✅ PASS" if (in_range and stable and at_eq) else "❌ FAIL"
            if not (in_range and stable and at_eq):
                all_pass = False
            reasons = []
            if not in_range:
                reasons.append("OoR")
            if not stable:
                reasons.append("unstable")
            if not at_eq:
                reasons.append("trending")
            if reasons:
                status += f" ({','.join(reasons)})"
        else:
            ratio = float("nan")
            status = "? no target"

        print(
            f"{sp:>15}  {mean_biomass:>14,.0f}  {t.target if t else 0:>10,.0f}  "
            f"{ratio:>7.2f}  {mean_cv:>6.3f}  {mean_trend:>7.4f}  {status}"
        )

    print("=" * 90)
    print(f"Overall: {'ALL PASS ✅' if all_pass else 'SOME FAILURES ❌'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _refuse_mixed_fleets(cfg) -> None:
    """The phases here optimise per-species fleet rates (fisheries.rate.base.fshN as one species'
    F); a mixed-fleet config has no such rate. Use scripts/calibrate_mixed_fleets.py."""
    from osmose.engine.fisheries import is_mixed_fleet

    if is_mixed_fleet(dict(cfg)):
        raise SystemExit(
            "calibrate_baltic.py: mixed fleets are not supported (a fleet's base rate is not one "
            "species' F). Use scripts/calibrate_mixed_fleets.py."
        )


def main():
    parser = argparse.ArgumentParser(description="Baltic Sea OSMOSE calibration")
    parser.add_argument(
        "--phase",
        type=str,
        default="1b",
        help="Calibration phase: 1=all 16p, 1b=focused 8p, 2=fishing 8p, 12=joint 27p (B-H), 13=Shepherd 39p (8 spp), 14=FR halfsat K 4p (frozen phase-13 base), a2r=bounded depletion refit 6p (regrowth + accessibility, gate species only)",
    )
    parser.add_argument("--maxiter", type=int, default=200, help="DE max iterations")
    parser.add_argument("--popsize", type=int, default=15, help="DE absolute population size floor")
    parser.add_argument(
        "--popsize-mult",
        type=int,
        default=10,
        help="DE population size multiplier of n_params (default 10)",
    )
    parser.add_argument("--seeds", type=int, default=3, help="Number of seeds for validation")
    parser.add_argument(
        "--engine",
        choices=("python", "csharp"),
        default="python",
        help="engine of the evaluations. csharp: the C# engine (an optional build), with "
        "--optimizer de; it writes phase<N>_csharp_*.json and never replaces a Python result. "
        "Where a run reads an earlier phase (phase 2, --validate) it reads its own engine's "
        "results first; the C# engine falls back to the Python engine's and says so. "
        "As with the Python engine, --isolated-eval is the mode that survives a worker that "
        "crashes or hangs (it becomes a penalty); the plain pool would wait for it",
    )
    parser.add_argument("--years", type=int, default=40, help="Simulation years per eval")
    parser.add_argument(
        "--tol",
        type=float,
        default=0.005,
        help="DE convergence tolerance (default 0.005; scipy default 0.01; "
        "pre-2026-04-29 hardcoded 0.001 — Tier A3 speedup)",
    )
    parser.add_argument(
        "--warm-start",
        type=str,
        default=None,
        help="Path to prior calibration JSON to warm-start x0 from (Tier B1)",
    )
    parser.add_argument(
        "--skip-warm-start-keys",
        type=str,
        default="",
        help="Comma-separated param keys to exclude from warm-start "
        "(e.g. when their bounds changed)",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="de",
        choices=list(_OPTIMIZER_CHOICES),
        help="Optimization algorithm. 'de' (default): scipy "
        "differential_evolution, broad-search workhorse. 'cmaes': "
        "CMA-ES via the cma package, 2-3× fewer evals on smooth "
        "continuous landscapes (Tier C2). 'surrogate-de': GP-assisted "
        "DE — trains a surrogate on real evals and runs DE on the "
        "predicted objective; 5-10× fewer real evals when the "
        "surrogate fits well (Tier C1).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=5,
        help="DE only: snapshot best-x to a JSON file every N "
        "generations. Lets you SIGTERM a long DE run and still "
        "recover the best known parameters. Set to 0 to disable.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="DE only: terminate after N consecutive generations "
        "without best-fun improvement. Solves the multi-modal "
        "landscape problem where scipy's tol never triggers "
        "(observed 2026-05-03). Set to 0 to disable.",
    )
    parser.add_argument(
        "--wall-clock-cap-h",
        type=float,
        default=12.0,
        help="DE only: hard wall-clock cap in hours regardless of "
        "convergence. Hard ceiling so a forgotten run can't "
        "grow unbounded. Set to 0 to disable.",
    )
    parser.add_argument(
        "--seeding-mode",
        choices=["stock_recruitment", "linear"],
        default=None,
        help="How seeded biomass becomes eggs (GitHub #143). 'linear' matches Java 4.4.1; "
        "omitted leaves the config's own setting (default stock_recruitment).",
    )
    parser.add_argument("--validate", action="store_true", help="Run validation only")
    parser.add_argument(
        "--a2",
        action="store_true",
        help="Calibrate with Chunk A2 depletion ON + a shared zoo regrowth-rate "
        "param (overrides --phase param set; uses phase-1 mortality + zoo).",
    )
    parser.add_argument(
        "--sim-timeout",
        type=float,
        default=0.0,
        help="Per-simulation wall-clock timeout in seconds (0=off). A candidate whose sim "
        "exceeds this returns a large penalty instead of stalling a deferred DE generation.",
    )
    parser.add_argument(
        "--isolated-eval",
        action="store_true",
        help="Run each DE evaluation in a killable subprocess so a candidate that crashes or "
        "hangs its worker becomes a penalty instead of deadlocking the pool. Uses --sim-timeout "
        "(default 600s) as the per-eval kill-timeout. Recommended for the A2 calibration.",
    )
    parser.add_argument(
        "--weight-floor",
        type=float,
        default=0.0,
        help="Raise every species' objective weight to at least this value (0=off). Forces the DE "
        "to attend to poorly-assessed, low-weight species (perch/pikeperch/flounder/smelt) instead "
        "of trading them away.",
    )
    args = parser.parse_args()

    if args.validate:
        validate_calibration(n_years=50, n_seeds=args.seeds, engine=args.engine)
    else:
        skip_keys = [k.strip() for k in args.skip_warm_start_keys.split(",") if k.strip()]
        run_calibration(
            phase=args.phase,
            seeding_mode=args.seeding_mode,
            maxiter=args.maxiter,
            n_seeds=args.seeds,
            n_years=args.years,
            popsize=args.popsize,
            popsize_mult=args.popsize_mult,
            tol=args.tol,
            warm_start_path=Path(args.warm_start) if args.warm_start else None,
            skip_warm_start_keys=skip_keys,
            optimizer=args.optimizer,
            checkpoint_every=args.checkpoint_every,
            patience=args.patience,
            wall_clock_cap_h=args.wall_clock_cap_h,
            a2=args.a2,
            sim_timeout_s=(args.sim_timeout or None),
            isolated_eval=args.isolated_eval,
            weight_floor=args.weight_floor,
            engine=args.engine,
        )


if __name__ == "__main__":
    main()
