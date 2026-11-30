# osmose/calibration/problem.py
"""OSMOSE calibration as a pymoo optimization problem."""

from __future__ import annotations

import enum
import hashlib
import json
import multiprocessing
import os
import pickle
import re
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from osmose.results import OsmoseResults
    from osmose.schema.registry import ParameterRegistry

import numpy as np
from pymoo.core.problem import Problem  # type: ignore[import-untyped]

from osmose.engine.thread_policy import apply_worker_threads
from osmose.logging import setup_logging
from osmose.schema import build_registry

_OSMOSE_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9._]*$")
_OSMOSE_VALUE_PATTERN = re.compile(r"^[\w.+\-eE/]+$")

_log = setup_logging("osmose.calibration")

# Serialises Java staging across the thread backend's workers. Module-level rather than on the
# problem, so the problem object stays free of an unpicklable lock.
_JAVA_STAGE_LOCK = threading.Lock()

_expected_errors = (
    subprocess.TimeoutExpired,
    subprocess.CalledProcessError,
    FileNotFoundError,
    OSError,
)

# Python-engine failures add in-process exceptions that the Java subprocess
# path never sees (a non-zero exit is the only failure mode there). Keeping
# _expected_errors tight for the Java path and widening here preserves the
# "bad candidate = inf" contract without swallowing genuine subprocess bugs.
_python_engine_errors = _expected_errors + (ValueError, KeyError, RuntimeError)


@dataclass(frozen=True)
class _EvalSpec:
    """Picklable subset an NSGA-II worker needs to evaluate one candidate."""

    free_params: list[FreeParameter]
    objective_fns: list[Callable]
    base_config_path: Path
    work_dir: Path
    jar_path: Path | None
    java_cmd: str
    enable_cache: bool
    cache_dir: Path | None
    subprocess_timeout: int
    cleanup_after_eval: bool
    use_java_engine: bool
    use_registry: bool
    n_workers: int = 1  # pool size; each worker applies the split thread rule for it
    engine: str = "python"  # "python", "java" or "csharp"
    # Common-random-number seeds. A worker that rebuilt its problem without them fell back to
    # seed = position, so the process backend scored different runs from serial/thread.
    crn_seeds: tuple[int, ...] | None = None


_WORKER_PROBLEM: OsmoseCalibrationProblem | None = None

# Threads per C# evaluation. Calibration scales across candidates (the pool's W workers), so
# each run gets one thread and the pool uses W threads in all: plan task 1.12 and the
# calibration row of spec 10.4, "W workers x 1 thread". (The worker count is set elsewhere and
# can still exceed the cores.) C# results are identical at any thread count (task 1.9), so this
# changes speed only, never a score. Explicit, so a change to CSharpEngine's own default cannot
# move calibration.
CSHARP_THREADS_PER_EVAL = 1


def _check_csharp_runs(base_config_path: Path) -> None:
    """Refuse a C# calibration up front when the C# engine cannot run its base config: every
    candidate would otherwise fail, and be scored as a failure, one by one."""
    from osmose.config import OsmoseConfigReader
    from osmose.engine_cs import csharp_engine_available
    from osmose.engine_cs.capabilities import csharp_engine_block_reason

    ok, why = csharp_engine_available()
    if not ok:
        raise ValueError(f"engine='csharp': the C# engine is unavailable ({why})")
    reason = csharp_engine_block_reason(OsmoseConfigReader().read(base_config_path))
    if reason is not None:
        raise ValueError(f"engine='csharp': the C# engine cannot run this config: {reason}")


def _csharp_build_id() -> str:
    """The built assembly's content hash: a rebuilt engine never reuses cached results."""
    import hashlib

    from osmose.engine_cs import ASSEMBLY_NAME, assembly_dir

    dll = assembly_dir() / f"{ASSEMBLY_NAME}.dll"
    try:
        return hashlib.sha256(dll.read_bytes()).hexdigest()[:16]
    except OSError:
        return "missing"


def _worker_init(spec: _EvalSpec) -> None:
    """ProcessPoolExecutor initializer: set this worker's threads, then rebuild the problem.

    Each of the pool's W workers runs max(1, physical cores // W) Numba threads
    (``osmose.engine.thread_policy``); W workers at Numba's unrestricted default
    oversubscribe the cores (measured 3.96x slower at the default 8 workers).
    """
    global _WORKER_PROBLEM
    # Numba's thread rule is for Numba: a C# worker runs CSHARP_THREADS_PER_EVAL threads of its
    # own, and applying the rule would import Numba (~64 MB per worker) for nothing.
    if spec.engine != "csharp":
        apply_worker_threads(spec.n_workers)
    reg = build_registry() if spec.use_registry else None
    _WORKER_PROBLEM = OsmoseCalibrationProblem(
        free_params=spec.free_params,
        objective_fns=spec.objective_fns,
        base_config_path=spec.base_config_path,
        work_dir=spec.work_dir,
        jar_path=spec.jar_path,
        java_cmd=spec.java_cmd,
        n_parallel=1,
        parallel_backend="thread",  # workers must never nest a pool
        enable_cache=spec.enable_cache,
        cache_dir=spec.cache_dir,
        registry=reg,
        subprocess_timeout=spec.subprocess_timeout,
        cleanup_after_eval=spec.cleanup_after_eval,
        engine=spec.engine,
        crn_seeds=spec.crn_seeds,
    )


def _worker_eval(run_id: int, params: np.ndarray) -> list[float]:
    """Evaluate one candidate in the worker.

    Expected model failures are caught inside `_evaluate_candidate` and returned
    as `[inf]*n_obj`. UNEXPECTED errors (e.g. a TypeError/AttributeError bug in an
    objective) propagate so the pool future re-raises and the bug surfaces, rather
    than being silently turned into `inf` (which would poison the Pareto front).
    """
    assert _WORKER_PROBLEM is not None
    return _WORKER_PROBLEM._evaluate_candidate(run_id, params)


def _resolve_worker_count(n_parallel: int) -> int:
    """Worker count from OSMOSE_NSGA2_WORKERS (fallback n_parallel), clamped to [1, 32]."""
    try:
        n = int(os.environ.get("OSMOSE_NSGA2_WORKERS", n_parallel))
    except ValueError:
        n = n_parallel
    return max(1, min(32, n))


class Transform(enum.Enum):
    """Parameter space transform for calibration."""

    LINEAR = "linear"
    LOG = "log"


@dataclass
class FreeParameter:
    """A parameter to optimize during calibration."""

    key: str  # OSMOSE parameter key
    lower_bound: float
    upper_bound: float
    transform: Transform = Transform.LINEAR

    def __post_init__(self) -> None:
        if not isinstance(self.transform, Transform):
            raise TypeError(
                f"transform must be a Transform enum, got {type(self.transform).__name__}"
            )
        if self.lower_bound >= self.upper_bound:
            raise ValueError(
                f"lower_bound ({self.lower_bound}) must be less than "
                f"upper_bound ({self.upper_bound})"
            )


class OsmoseCalibrationProblem(Problem):
    """Multi-objective optimization problem for OSMOSE.

    Each evaluation:
    1. Maps candidate parameter vector to OSMOSE config overrides
    2. Runs OSMOSE with those overrides
    3. Reads results and computes objective values
    """

    def __init__(
        self,
        free_params: list[FreeParameter],
        objective_fns: list[Callable],
        base_config_path: Path,
        work_dir: Path,
        *,
        jar_path: Path | None = None,
        java_cmd: str = "java",
        n_parallel: int = 1,
        enable_cache: bool = False,
        cache_dir: Path | None = None,
        registry: ParameterRegistry | None = None,
        subprocess_timeout: int = 3600,
        cleanup_after_eval: bool = False,
        use_java_engine: bool = False,
        parallel_backend: Literal["thread", "process"] = "thread",
        crn_seeds: Sequence[int] | None = None,
        engine: str | None = None,  # "python", "java" or "csharp"; validated below
    ):
        """Set up the calibration problem.

        ``crn_seeds`` (opt-in, perf plan item 5a): run EVERY candidate of every generation on this
        same seed set and score the mean of each objective over it, so candidates are compared
        under common random numbers. By default candidate i runs on ``seed=i``, its position in
        the population, which ties the seed noise to position rather than to the candidate; that
        default is kept so past runs stay reproducible. The seed set enters the cache key only in
        this mode. In-process engines only (Python, C#).

        ``engine`` names the engine: ``"python"`` (default), ``"java"`` or ``"csharp"``.
        ``use_java_engine=True`` is the older spelling of ``engine="java"``.
        """
        if use_java_engine and engine not in (None, "java"):
            raise ValueError(f"use_java_engine=True contradicts engine={engine!r}")
        resolved = "java" if use_java_engine else (engine or "python")
        if resolved not in ("python", "java", "csharp"):
            raise ValueError(f"unknown engine {resolved!r}: python, java or csharp")
        self.engine: str = resolved
        use_java_engine = resolved == "java"
        if use_java_engine and jar_path is None:
            raise ValueError("use_java_engine=True requires jar_path")
        if resolved == "csharp":
            _check_csharp_runs(base_config_path)
        if crn_seeds is not None:
            if use_java_engine:
                raise ValueError(
                    "crn_seeds is for the in-process engines (the Java run takes no seed here)"
                )
            if len(crn_seeds) == 0:
                raise ValueError("crn_seeds must name at least one seed (or be None)")
        self.crn_seeds: tuple[int, ...] | None = (
            tuple(int(s) for s in crn_seeds) if crn_seeds is not None else None
        )
        self.free_params = free_params
        self.objective_fns = objective_fns
        self.base_config_path = base_config_path
        self.jar_path = jar_path
        self.work_dir = work_dir
        self.java_cmd = java_cmd
        self.n_parallel = max(1, n_parallel)
        self._enable_cache = enable_cache
        self._cache_dir = cache_dir or (self.work_dir / ".cache")
        self._registry = registry
        self._cache_hits = 0
        self._cache_misses = 0
        self.subprocess_timeout = int(subprocess_timeout)
        self.cleanup_after_eval = bool(cleanup_after_eval)
        self.use_java_engine = bool(use_java_engine)
        self.parallel_backend = parallel_backend
        self._executor: ProcessPoolExecutor | None = None
        # (pid, staged master, staging -P overrides), filled on the first Java run.
        self._java_stage: tuple[int, Path, dict[str, str]] | None = None
        # Pre-compute base config hash for cache keys
        self._base_config_hash = ""
        if enable_cache and base_config_path.exists():
            self._base_config_hash = hashlib.sha256(base_config_path.read_bytes()).hexdigest()[:16]

        xl = np.array([fp.lower_bound for fp in free_params])
        xu = np.array([fp.upper_bound for fp in free_params])

        super().__init__(
            n_var=len(free_params),
            n_obj=len(objective_fns),
            n_constr=0,
            xl=xl,
            xu=xu,
        )

    def _evaluate(self, X, out, *args, **kwargs):
        """Evaluate a population of candidates.

        X has shape (pop_size, n_var). Each row is a candidate.
        If n_parallel > 1, candidates are evaluated concurrently using threads.
        """
        _log.info("Evaluating %d candidates (parallel=%d)", X.shape[0], self.n_parallel)
        F = np.full((X.shape[0], self.n_obj), np.inf)

        if self.parallel_backend == "process" and self.n_parallel > 1:
            self._evaluate_process(X, F)
        elif self.n_parallel > 1:
            with ThreadPoolExecutor(max_workers=self.n_parallel) as executor:
                futures = {
                    executor.submit(self._evaluate_candidate, i, params): i
                    for i, params in enumerate(X)
                }
                for future, i in futures.items():
                    try:
                        objectives = future.result()
                        for k, obj_val in enumerate(objectives):
                            F[i, k] = obj_val
                    except _expected_errors as exc:
                        _log.warning("Candidate %d failed (expected): %s", i, exc)
        else:
            for i, params in enumerate(X):
                try:
                    objectives = self._evaluate_candidate(i, params)
                    for k, obj_val in enumerate(objectives):
                        F[i, k] = obj_val
                except _expected_errors as exc:
                    _log.warning("Candidate %d failed (expected): %s", i, exc)

        # Abort if >50% of candidates failed (all objectives inf)
        n_inf = np.all(np.isinf(F), axis=1).sum()
        if n_inf > len(F) * 0.5:
            raise RuntimeError(
                f"Calibration aborted: {n_inf}/{len(F)} candidates failed "
                f"(>50% returned inf). Check JAR path and config validity."
            )

        out["F"] = F

    def _evaluate_candidate(self, i: int, params: np.ndarray) -> list[float]:
        """Evaluate a single candidate and return objective values.

        Centralized per-candidate failure policy: objective-function and engine
        errors (``_python_engine_errors``, which includes ValueError/KeyError/
        RuntimeError raised while computing objectives at ``_run_single`` line ~389)
        are caught here and scored as ``inf``, so one bad candidate never kills the
        run on ANY backend. Previously only the process backend's ``_worker_eval``
        absorbed these; the thread/serial loops caught only the narrow
        ``_expected_errors``, so a Python-engine objective error propagated and
        aborted the whole NSGA-II run. Unexpected errors (real bugs) still propagate.
        """
        overrides = {}
        for j, fp in enumerate(self.free_params):
            val = params[j]
            if fp.transform == Transform.LOG:
                val = 10**val
            overrides[fp.key] = str(val)

        try:
            return self._run_single(overrides, run_id=i)
        except _python_engine_errors as exc:
            _log.warning("Candidate %d failed (%s: %s)", i, type(exc).__name__, exc)
            return [float("inf")] * self.n_obj

    def _evaluate_process(self, X, F) -> None:
        """Evaluate the population via the persistent process pool, recovering from a dead worker.

        Preserves already-scored candidates across a BrokenProcessPool: only the still-unscored
        ones are retried on a rebuilt pool (re-running is safe — seed=run_id is deterministic).
        """
        pending = {i: params for i, params in enumerate(X)}
        for _attempt in range(3):  # 1 initial + 2 rebuild retries
            if not pending:
                break
            pool = self._ensure_pool()
            try:
                # submit in its own try: a pool that broke idle between gens raises
                # BrokenProcessPool from submit() itself.
                futures = {pool.submit(_worker_eval, i, p): i for i, p in pending.items()}
            except BrokenProcessPool as exc:
                _log.warning("Pool broke at submit: %s — rebuilding", exc)
                self.shutdown_pool()
                continue
            broke = None
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    for k, v in enumerate(fut.result()):
                        F[i, k] = v
                    del pending[i]  # scored OK → drop from pending
                except BrokenProcessPool as exc:
                    # PER-FUTURE catch (do NOT abort the drain): a worker death makes the
                    # NOT-yet-finished futures raise here, but futures that ALREADY finished
                    # still yield their results above. Record and keep draining so finished
                    # candidates are preserved; only the unscored ones remain in `pending`.
                    broke = exc
                except _expected_errors as exc:
                    # Narrow _expected_errors (NOT _python_engine_errors): a per-candidate
                    # failure is scored inf and dropped; it must not be confused with worker death.
                    _log.warning("Candidate %d failed (expected): %s", i, exc)
                    del pending[i]
            if broke is not None:
                _log.warning(
                    "Pool broke (worker died): %s — rebuilding, retrying %d candidates",
                    broke,
                    len(pending),
                )
                self.shutdown_pool()  # finished results stay in F; pending retried on a fresh pool
        # any still-pending after the retry cap stay inf; the >50% guard then applies

    def _eval_spec(self) -> _EvalSpec:
        return _EvalSpec(
            free_params=self.free_params,
            objective_fns=self.objective_fns,
            base_config_path=self.base_config_path,
            work_dir=self.work_dir,
            jar_path=self.jar_path,
            java_cmd=self.java_cmd,
            enable_cache=self._enable_cache,
            cache_dir=self._cache_dir,
            subprocess_timeout=self.subprocess_timeout,
            cleanup_after_eval=self.cleanup_after_eval,
            use_java_engine=self.use_java_engine,
            use_registry=self._registry is not None,
            n_workers=_resolve_worker_count(self.n_parallel),
            engine=self.engine,
            crn_seeds=self.crn_seeds,
        )

    def _ensure_pool(self) -> ProcessPoolExecutor:
        # Discard a pool that broke while idle between generations.
        if self._executor is not None and getattr(self._executor, "_broken", False):
            self.shutdown_pool()
        if self._executor is None:
            spec = self._eval_spec()
            try:
                pickle.dumps(spec)
            except Exception as exc:
                raise RuntimeError(
                    "Objective/spec is not picklable; use parallel_backend='thread'"
                ) from exc
            self._executor = ProcessPoolExecutor(
                max_workers=spec.n_workers,
                mp_context=multiprocessing.get_context("forkserver"),
                initializer=_worker_init,
                initargs=(spec,),
            )
        return self._executor

    def shutdown_pool(self, cancel_futures: bool = False) -> None:
        if self._executor is not None:
            self._executor.shutdown(cancel_futures=cancel_futures)
            self._executor = None

    def _run_single(self, overrides: dict[str, str], run_id: int) -> list[float]:
        """Run OSMOSE with overrides and return objective values.

        Dispatches to ``_run_python_engine`` by default, or to
        ``_run_java_subprocess`` when ``use_java_engine=True``.
        """
        # Validate override keys before constructing the command
        for key, value in overrides.items():
            if not _OSMOSE_KEY_PATTERN.match(key):
                raise ValueError(f"Invalid override key: {key!r}")
            val_str = str(value)
            if not _OSMOSE_VALUE_PATTERN.match(val_str):
                raise ValueError(
                    f"Invalid override value for {key!r}: {val_str!r} — "
                    "only alphanumeric, '.', '+', '-', 'e', 'E', '/' allowed"
                )

        # Schema validation
        try:
            self._validate_overrides(overrides)
        except ValueError as exc:
            _log.warning("Override schema validation failed for run %d: %s", run_id, exc)
            return [float("inf")] * self.n_obj

        # Cache check
        if self._enable_cache:
            key = self._cache_key(overrides)
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = self._cache_dir / f"{key}.json"
            if cache_file.exists():
                self._cache_hits += 1
                cached = json.loads(cache_file.read_text())
                return cached["objectives"]

        # Dispatch to the appropriate engine
        if self.crn_seeds is not None:
            # Common random numbers: the same seeds for every candidate, the mean scored.
            per_seed: list[list[float]] = []
            for seed in self.crn_seeds:
                seed_results = self._run_python_engine(overrides, run_id, seed=seed)
                if seed_results is None:
                    return [float("inf")] * self.n_obj
                with seed_results as r:
                    per_seed.append([float(fn(r)) for fn in self.objective_fns])
            obj_values = [float(np.mean([vals[k] for vals in per_seed])) for k in range(self.n_obj)]
        else:
            if self.use_java_engine:
                results = self._run_java_subprocess(overrides, run_id)
            else:
                results = self._run_python_engine(overrides, run_id)

            if results is None:
                return [float("inf")] * self.n_obj

            # Compute objectives (results is an OsmoseResults; supports context-manager
            # protocol and is consumable directly).
            with results as r:
                obj_values = [float(fn(r)) for fn in self.objective_fns]

        # Cache write (atomic rename)
        if self._enable_cache:
            key = self._cache_key(overrides)
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = self._cache_dir / f"{key}.json"
            fd, tmp_file = tempfile.mkstemp(dir=str(self._cache_dir), suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump({"objectives": obj_values}, f)
                os.replace(tmp_file, str(cache_file))
                self._cache_misses += 1
            except OSError:
                try:
                    os.unlink(tmp_file)
                except OSError:
                    pass

        # Cleanup Java subprocess artefacts AFTER objectives are computed.
        # Only runs for the Java path; the Python path doesn't create run_dir.
        if self.use_java_engine and self.cleanup_after_eval:
            self.cleanup_run(run_id)

        return obj_values

    def _run_python_engine(
        self, overrides: dict[str, str], run_id: int, seed: int | None = None
    ) -> OsmoseResults | None:
        """Run the in-process engine (Python or C#); return OsmoseResults or None on failure.

        ``seed`` defaults to ``run_id`` (the candidate's position); ``crn_seeds`` passes its own.
        """
        from osmose.config import OsmoseConfigReader
        from osmose.engine.select import get_engine

        try:
            base_cfg = OsmoseConfigReader().read(self.base_config_path)
            cfg = dict(base_cfg)
            cfg.update(overrides)
            kwargs = {"threads": CSHARP_THREADS_PER_EVAL} if self.engine == "csharp" else {}
            engine = get_engine(self.engine, **kwargs)
            return engine.run_in_memory(cfg, seed=run_id if seed is None else seed)
        except _python_engine_errors as exc:
            _log.warning(
                "%s-engine run %d failed (%s: %s)",
                self.engine,
                run_id,
                type(exc).__name__,
                exc,
            )
            return None

    def _staged_java_config(self) -> tuple[Path, dict[str, str]]:
        """The base config staged for this problem's jar: (master config, staging -P overrides).

        Neither jar loads the bundled native-4.4.x configs raw, so Java gets the base config
        through ``osmose.java_staging.stage_config_for_java``, like every other Java run. It is
        staged once per process, into ``work_dir/java_stage_<pid>``: the process backend rebuilds
        the problem in each worker, and two workers must not write one directory at once, so each
        worker holds its own copy of the config directory.
        """
        if self.jar_path is None:
            raise RuntimeError("_staged_java_config called but jar_path is None")
        pid = os.getpid()
        with _JAVA_STAGE_LOCK:
            if self._java_stage is None or self._java_stage[0] != pid:
                from osmose import java_staging
                from osmose.config import OsmoseConfigReader
                from osmose.config.aliases import target_version_for_jar

                master, stage_overrides = java_staging.stage_config_for_java(
                    dict(OsmoseConfigReader().read(self.base_config_path)),
                    self.work_dir / f"java_stage_{pid}",
                    self.base_config_path.parent,
                    target_version=target_version_for_jar(self.jar_path),
                )
                self._java_stage = (pid, master, stage_overrides)
            return self._java_stage[1], self._java_stage[2]

    def _run_java_subprocess(self, overrides: dict[str, str], run_id: int) -> OsmoseResults | None:
        """Run the Java subprocess; return OsmoseResults or None on failure.

        Retained as opt-in fallback for cross-engine validation
        (``use_java_engine=True`` constructor flag). Java gets the base config staged for its
        jar version (``_staged_java_config``); a staging failure is scored like a failed run.
        """
        if self.jar_path is None:
            raise RuntimeError("_run_java_subprocess called but jar_path is None")

        try:
            master, stage_overrides = self._staged_java_config()
        except _expected_errors as exc:
            _log.warning(
                "OSMOSE run %d: could not stage %s for Java (%s: %s)",
                run_id,
                self.base_config_path,
                type(exc).__name__,
                exc,
            )
            return None

        # Create isolated output directory
        run_dir = self.work_dir / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        output_dir = run_dir / "output"

        cmd = [self.java_cmd, "-jar", str(self.jar_path), str(master)]
        cmd.append(f"-Poutput.dir.path={output_dir}")

        # The internal model uses canonical 4.4.0 keys; write the override keys for the version
        # of the jar actually being used (4.4.1 default, or 4.3.3 if that jar is selected).
        from osmose.config.aliases import target_version_for_jar, to_target_keys

        java_overrides = to_target_keys(
            dict(overrides), target_version=target_version_for_jar(self.jar_path)
        )
        java_overrides.pop("osmose.version", None)  # to_target_keys stamps this; not an override
        # Staging overrides win, as in the Run tab (e.g. background staging's cutoff fix).
        for key, value in {**java_overrides, **stage_overrides}.items():
            cmd.append(f"-P{key}={value}")

        # check=False: the non-zero path is handled explicitly below (stderr is
        # captured to run_dir and the evaluation is scored as failed, not raised).
        result = subprocess.run(
            cmd, capture_output=True, timeout=self.subprocess_timeout, check=False
        )

        if result.returncode != 0:
            raw_stderr, raw_stdout = result.stderr, result.stdout
            stderr_bytes = raw_stderr if isinstance(raw_stderr, (bytes, bytearray)) else b""
            stdout_bytes = raw_stdout if isinstance(raw_stdout, (bytes, bytearray)) else b""
            try:
                (run_dir / "stderr.txt").write_bytes(bytes(stderr_bytes))
                (run_dir / "stdout.txt").write_bytes(bytes(stdout_bytes))
            except OSError:
                pass  # never mask the underlying failure with a disk issue
            # Java prints its exception to STDOUT; stderr usually holds only the SLF4J banner.
            stdout_tail = bytes(stdout_bytes).decode(errors="replace")[-500:]
            stderr_msg = bytes(stderr_bytes).decode(errors="replace")[:500]
            _log.warning(
                "OSMOSE run %d failed (exit %d); stdout.txt/stderr.txt in %s; "
                "stdout tail: %s; stderr head: %s",
                run_id,
                result.returncode,
                run_dir,
                stdout_tail,
                stderr_msg,
            )
            return None

        from osmose.results import OsmoseResults

        # Java writes ``<output.file.name>_<type>_Simu*.csv`` using the
        # ``output.file.name`` key from the base config, which is not
        # necessarily ``OsmoseResults``' default prefix of ``"osm"``. Detect
        # the actual prefix Java used so downstream readers succeed.
        biomass_files = sorted(output_dir.glob("*_biomass_Simu*.csv"))
        if biomass_files:
            prefix = biomass_files[0].stem.split("_biomass_")[0]
            return OsmoseResults(output_dir, prefix=prefix, strict=False)
        return OsmoseResults(output_dir, strict=False)

    def cleanup_run(self, run_id: int) -> None:
        """Remove a completed run directory to reclaim disk space."""
        run_dir = self.work_dir / f"run_{run_id}"
        if run_dir.is_dir():
            import shutil

            shutil.rmtree(run_dir, ignore_errors=True)

    def _cache_key(self, overrides: dict[str, str]) -> str:
        """Deterministic hash of overrides + engine identity + base config hash."""
        parts = sorted(overrides.items())
        if self.engine == "csharp":  # a new branch: the Python and Java keys are unchanged
            from osmose import __version__

            engine_id = f"csharp-{__version__}-{_csharp_build_id()}"
        elif self.jar_path is not None:
            try:
                engine_id = str(self.jar_path.stat().st_mtime)
            except OSError:
                engine_id = "missing"
        else:
            from osmose import __version__

            engine_id = f"python-{__version__}"
        raw = f"{parts}|{engine_id}|{self._base_config_hash}"
        if self.crn_seeds is not None:
            # Only in CRN mode, so the default key (and existing caches) are unchanged.
            raw += f"|crn={self.crn_seeds}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def cache_stats(self) -> dict:
        """Returns cache hit/miss counts and size."""
        size_mb = 0.0
        if self._cache_dir.is_dir():
            size_mb = sum(f.stat().st_size for f in self._cache_dir.iterdir()) / (1024 * 1024)
        return {"hits": self._cache_hits, "misses": self._cache_misses, "size_mb": size_mb}

    def clear_cache(self) -> None:
        """Remove all cached evaluations."""
        if self._cache_dir.is_dir():
            for f in self._cache_dir.iterdir():
                f.unlink(missing_ok=True)

    def _validate_overrides(self, overrides: dict[str, str]) -> None:
        """Validate overrides against the schema registry.

        Note: overrides values are strings (from OSMOSE config format).
        We must coerce numeric values to float/int before passing to the
        registry, since validate_value() compares with ``<`` / ``>``.
        """
        if self._registry is None:
            return
        from osmose.schema.base import ParamType

        coerced: dict[str, object] = {}
        for k, v in overrides.items():
            field = self._registry.match_field(k)
            if field and field.param_type == ParamType.FLOAT:
                coerced[k] = float(v)
            elif field and field.param_type == ParamType.INT:
                coerced[k] = int(v)
            else:
                coerced[k] = v
        errors = self._registry.validate(coerced)
        if errors:
            raise ValueError(
                f"Override validation failed ({len(errors)} errors):\n"
                + "\n".join(f"  - {e}" for e in errors)
            )
