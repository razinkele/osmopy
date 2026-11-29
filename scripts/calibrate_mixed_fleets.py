#!/usr/bin/env python
"""Calibrate the Baltic mixed gear fleets (spec 2026-11-29, Task 6).

Steps (each logs to docs/diagnostics/mixed_<step>.json and updates
data/baltic_spatial/fishery-catchability.csv):

  --step init   real maps + seasonality, initial catchabilities = v1.25.0 rate x data split
  --step split  one correction so each multi-fleet species' realised catch split
                (yieldByFishery) matches its data share; the split is frozen afterwards
  --step solve  joint 1-D solves of each species' row scale to its catch target (ICES 2020-24
                for herring, cod_east, flounder, sprat; v1.25.0 catch for perch, pikeperch,
                smelt, stickleback), repeated until all are within tolerance at once
  --step sweep  western cod row scales -> SSB, for the SSB-band choice (high-F side)

    PYTHONPATH=. python scripts/calibrate_mixed_fleets.py --step init
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from osmose.calibration.fleet_rates import solve_rate, trailing_catch
from osmose.calibration.species_scale import make_species_evaluator
from scripts.build_baltic_mixed_fleets import (
    FLEETS,
    NOOP_ASSIGNMENT,
    SPECIES,
    V125_RATES,
    build_mapped,
)

DATA = REPO / "data" / "baltic_spatial"
Q_CSV = DATA / "fishery-catchability.csv"
DIAG = REPO / "docs" / "diagnostics"

#: 2007 coastal-net (gillnet + traps/pots, HELCOM 146/149) share of each stock's ICES catch
NET_SHARE = {"cod_west": 0.739, "cod_east": 0.182, "herring": 0.176, "flounder": 0.800}
#: the other fleet each multi-fleet species is split with
MAIN_FLEET = {"cod_west": "demersaltrawl", "cod_east": "demersaltrawl",
              "herring": "pelagictrawl", "flounder": "demersaltrawl"}  # fmt: skip
UNASSESSED = ("perch", "pikeperch", "smelt", "stickleback")
SOLVED = ("sprat", "herring", "flounder", "cod_east", *UNASSESSED)


def initial_q() -> pd.DataFrame:
    q = pd.DataFrame(0.0, index=SPECIES, columns=list(FLEETS))
    for sp in SPECIES:
        r = V125_RATES[sp]
        if sp in NET_SHARE:
            q.loc[sp, "coastalnets"] = r * NET_SHARE[sp]
            q.loc[sp, MAIN_FLEET[sp]] = r * (1 - NET_SHARE[sp])
        else:
            q.loc[sp, NOOP_ASSIGNMENT[sp]] = r
    return q


def targets() -> dict[str, float]:
    import csv

    out = {}
    with open(DATA / "reference" / "biomass_targets.csv") as fh:
        for r in csv.DictReader(ln for ln in fh if not ln.startswith("#")):
            if r["reference_point_type"] == "catch":
                out[r["species"]] = float(r["target_tonnes"])
    noop = json.loads((DIAG / "mixed_noop.json").read_text())
    out.update(noop["unassessed_catch_targets"])
    return out


def _base_cfg(years: int) -> dict[str, str]:
    from osmose.config.reader import OsmoseConfigReader
    from osmose.demo import osmose_demo

    res = osmose_demo("baltic_spatial", Path(tempfile.mkdtemp()))
    cfg = dict(OsmoseConfigReader().read(str(res["config_file"])))
    cfg["simulation.time.nyear"] = str(years)
    cfg["output.fisheries.yield.biomass.enabled"] = "true"
    return cfg


def _engine(name: str):
    from osmose.engine.select import get_engine

    if name == "csharp":
        from osmose.engine.thread_policy import physical_budget

        return get_engine("csharp", threads=physical_budget())
    return get_engine(name)


def net_share_realised(res, sp: str) -> float:
    df = res.yield_by_fishery()
    df = df[df["Species"] == sp]
    last = df[df["Time"] >= df["Time"].max() - 5]
    by_f = last.groupby("Fishery")["Landings"].sum()
    tot = by_f.sum()
    return float(by_f.get("coastalnets", 0.0) / tot) if tot > 0 else 0.0


def step_init() -> dict:
    q = initial_q()
    build_mapped(
        DATA, q, "Mixed fleets on HELCOM maps; initial catchabilities (split from 2007 data)."
    )
    return {"q": q.to_dict()}


def step_split(engine: str, seeds: list[int], years: int) -> dict:
    q = pd.read_csv(Q_CSV, index_col=0)
    cfg = _base_cfg(years)
    eng = _engine(engine)
    shares: dict[str, list[float]] = {sp: [] for sp in NET_SHARE}
    for s in seeds:
        res = eng.run_in_memory(cfg, seed=s)
        for sp in NET_SHARE:
            shares[sp].append(net_share_realised(res, sp))
    log = {}
    for sp, target in NET_SHARE.items():
        real = sum(shares[sp]) / len(shares[sp])
        main = MAIN_FLEET[sp]
        tot = q.loc[sp, "coastalnets"] + q.loc[sp, main]
        odds = (
            (q.loc[sp, "coastalnets"] / q.loc[sp, main])
            * (target / (1 - target))
            / max(real / max(1 - real, 1e-9), 1e-9)
        )
        q.loc[sp, "coastalnets"] = tot * odds / (1 + odds)  # keep the row total, fix the split
        q.loc[sp, main] = tot / (1 + odds)
        log[sp] = {"target_share": target, "realised_share": real,
                   "nets": float(q.loc[sp, "coastalnets"]), main: float(q.loc[sp, main])}  # fmt: skip
        print(f"{sp}: net share realised {real:.3f} -> target {target:.3f}", flush=True)
    q.to_csv(Q_CSV, float_format="%.10g")
    return log


def step_solve(engine: str, seeds: list[int], years: int, passes: int, tol: float) -> dict:
    tg = targets()
    eng = _engine(engine)
    log: dict = {"targets": {sp: tg[sp] for sp in SOLVED}, "passes": []}
    for p in range(passes):
        q = pd.read_csv(Q_CSV, index_col=0)
        record = {}
        for sp in SOLVED:
            q = pd.read_csv(Q_CSV, index_col=0)
            metric = lambda r, sp=sp: trailing_catch(r.yield_biomass(), sp)
            ev = make_species_evaluator(_base_cfg(years), q, sp, metric, eng, seeds)
            s = solve_rate(ev, 1.0, tg[sp], tol=tol)
            q.loc[sp] = q.loc[sp] * s.rate
            q.to_csv(Q_CSV, float_format="%.10g")
            record[sp] = {"scale": s.rate, "catch": s.catch, "target": tg[sp],
                          "reachable": s.reachable, "note": s.note}  # fmt: skip
            print(f"pass {p + 1} {sp}: x{s.rate:.4g} catch {s.catch:,.0f} / {tg[sp]:,.0f} "
                  f"({'ok' if s.reachable else s.note})", flush=True)  # fmt: skip
        # joint check on the final matrix: one set of runs, every species' catch at once
        cfg = _base_cfg(years)
        catches = {sp: 0.0 for sp in SOLVED}
        for sd in seeds:
            y = eng.run_in_memory(cfg, seed=sd).yield_biomass()
            for sp in SOLVED:
                catches[sp] += trailing_catch(y, sp) / len(seeds)
        ratios = {sp: catches[sp] / tg[sp] for sp in SOLVED}
        log["passes"].append({"solves": record, "joint_ratios": ratios})
        print("joint:", {k: round(v, 3) for k, v in ratios.items()}, flush=True)
        if all(abs(r - 1) <= tol for r in ratios.values()):
            break
    return log


def step_sweep(engine: str, seeds: list[int], years: int, scales: list[float]) -> dict:
    """cod_west row scale -> SSB, per seed, with the SSB trend over the last 10 years (%/yr)."""
    import numpy as np

    eng = _engine(engine)
    q = pd.read_csv(Q_CSV, index_col=0)
    rows = []
    for sc in scales:
        per_seed: list[dict] = []

        def metric(r, per_seed=per_seed):
            ssb = r.ssb()["cod_west"].to_numpy(dtype=float)
            y = ssb[-10:]
            trend = (
                float(np.polyfit(np.arange(len(y)), y, 1)[0] / y.mean() * 100) if y.mean() else 0.0
            )
            per_seed.append({"ssb": float(ssb[-5:].mean()), "trend_pct_per_yr": trend})
            return per_seed[-1]["ssb"]

        mean = make_species_evaluator(_base_cfg(years), q, "cod_west", metric, eng, seeds)(sc)
        rows.append({"scale": sc, "ssb": mean, "seeds": seeds, "per_seed": per_seed})
        print(f"cod_west x{sc:g}: SSB {mean:,.0f}  per seed "
              + ", ".join(f"{d['ssb']:,.0f} ({d['trend_pct_per_yr']:+.1f}%/yr)" for d in per_seed),
              flush=True)  # fmt: skip
    return {"rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=("init", "split", "solve", "sweep"), required=True)
    ap.add_argument("--engine", choices=("csharp", "python"), default="csharp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--years", type=int, default=50)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.25, 1.5])
    a = ap.parse_args()
    if a.step == "init":
        log = step_init()
    elif a.step == "split":
        log = step_split(a.engine, a.seeds, a.years)
    elif a.step == "solve":
        log = step_solve(a.engine, a.seeds, a.years, a.passes, a.tol)
    else:
        log = step_sweep(a.engine, a.seeds, a.years, a.scales)
    DIAG.mkdir(parents=True, exist_ok=True)
    (DIAG / f"mixed_{a.step}.json").write_text(json.dumps(log, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
