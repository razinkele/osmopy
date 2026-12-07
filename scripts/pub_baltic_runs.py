#!/usr/bin/env python3
"""Run a Baltic model's 1974–2024 hindcast for several seeds and keep each run's outputs.

The publication figures (scripts/pub_baltic_skill.py and friends) read these output folders, so
the ensemble runs once and every figure is redrawn from the cache. A seed whose folder already
holds outputs is skipped; delete the folder to rerun it.

One engine job at a time (no pool): the engines thread internally, and concurrent Baltic jobs
cost hours on this host (memory: uq-parallel-threading).

The configs are private (data/private): without them the script says so and exits 0.

Run:
    PYTHONPATH=. python scripts/pub_baltic_runs.py --model baltic_spatial --seeds 1 2 3 4 5 \
        --out ~/osmopy_pub_runs/baltic_spatial
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

N_YEARS = 51  # 1974..2024 inclusive; model year 0 = 1974
START_YEAR = 1974


def run_ensemble(
    model: str,
    seeds: list[int],
    out: Path,
    engine: str,
    n_years: int,
    overrides: dict[str, str] | None = None,
    start_year: int = START_YEAR,
) -> None:
    """``overrides``: extra config keys (e.g. outputs to switch on). Give such a set its own
    ``out`` folder: the cache check only looks for an SSB file, not for the extra outputs.
    ``start_year``: the calendar year of model year 0, recorded in the manifest for the analysis
    scripts (the engine itself has no calendar); match it to any year-indexed input you swap in."""
    from osmose.config.reader import OsmoseConfigReader
    from osmose.demo import osmose_demo
    from osmose.engine.select import get_engine

    work = Path(tempfile.mkdtemp(prefix=f"pub_{model}_"))
    demo = osmose_demo(model, work)
    cfg = dict(OsmoseConfigReader().read(Path(demo["config_file"])))
    cfg["simulation.time.nyear"] = str(n_years)
    for key, value in (overrides or {}).items():
        # a mistyped key would add a dead entry and leave the intended one untouched: say which
        print(f"override {key} = {value} ({'replaces ' + cfg[key] if key in cfg else 'NEW key'})")
    cfg.update(overrides or {})
    runner = get_engine(engine)
    write_manifest(
        out,
        model=model,
        engine=engine,
        n_years=n_years,
        start_year=start_year,
        seeds=seeds,
        overrides=overrides or {},
    )
    for seed in seeds:
        dest = out / f"seed{seed:02d}"
        if dest.is_dir() and any(dest.glob("*_SSB_Simu*.csv")):
            print(f"seed {seed}: cached in {dest}")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        t = time.monotonic()
        runner.run(cfg, dest, seed=seed)
        print(f"seed {seed}: {n_years} yr in {time.monotonic() - t:.0f} s -> {dest}")


def _git_sha(path: Path) -> str:
    r = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return r.stdout.strip() or "unknown"


def write_manifest(out: Path, **fields) -> None:
    """Record what produced the runs: code and private-data commits, engine, seeds, years.

    Appended per invocation, so a cache filled over several sessions keeps every provenance.
    """
    repo = Path(__file__).resolve().parents[1]
    # Resolve through the model's own folder (data/<model> -> private/<model>): in a worktree
    # data/private is a plain folder of links, and asking it would return the worktree's SHA.
    model_dir = (repo / "data" / str(fields.get("model", ""))).resolve()
    entry = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "repo_sha": _git_sha(repo),
        "private_sha": _git_sha(model_dir),
        **fields,
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    entries.append(entry)
    path.write_text(json.dumps(entries, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--model", default="baltic_spatial")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--engine", choices=("python", "csharp"), default="python")
    ap.add_argument("--years", type=int, default=N_YEARS)
    ap.add_argument(
        "--start-year", type=int, default=START_YEAR, help="calendar year of model year 0"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="config override, repeatable (e.g. output.fisheries.yield.biomass.enabled=true)",
    )
    args = ap.parse_args(argv)
    from osmose.demo import DEMO_DATA_DIR

    data_name = DEMO_DATA_DIR.get(args.model) or args.model
    data = Path(__file__).resolve().parents[1] / "data" / data_name
    if not any(data.glob("*all-parameters*.csv")):
        print(f"model {args.model!r}: no config in {data} (private data missing?); nothing to do.")
        return 0
    bad = [s for s in args.set if "=" not in s]
    if bad:
        ap.error(f"--set needs KEY=VALUE, got {bad}")
    overrides = dict(s.split("=", 1) for s in args.set)
    run_ensemble(
        args.model,
        args.seeds,
        args.out.expanduser(),
        args.engine,
        args.years,
        overrides,
        args.start_year,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
