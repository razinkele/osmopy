#!/usr/bin/env python
"""Diagnostic: sweep one Baltic fleet's base rate and log every species' SSB, biomass and catch.

The fleet-rate recalibration logged catch only; deciding whether a stock can sit at its ICES
state needs the whole ecosystem's response. Trailing 5-yr means of a 50-yr run, per seed.

    PYTHONPATH=. python -u scripts/fleet_rate_sweep.py --key fisheries.rate.base.fsh0 \
        --rates 0.18 0.3 0.5 0.7 0.9 1.2 --engine csharp --seeds 42 123 \
        --out docs/diagnostics/sweep_fsh0.json [--set key=value ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np


def _tail_means(df, n=5) -> dict[str, float]:
    cols = [c for c in df.columns if c not in ("Time", "species")]
    return {c: float(np.mean(df[c].to_numpy(dtype=float)[-n:])) for c in cols}


def _trend(df, n=10) -> dict[str, float]:
    """Least-squares slope of each column over its last ``n`` rows, as % of the mean per row."""
    out = {}
    for c in (c for c in df.columns if c not in ("Time", "species")):
        y = df[c].to_numpy(dtype=float)[-n:]
        if len(y) < 2 or y.mean() == 0:
            continue
        out[c] = float(np.polyfit(np.arange(len(y)), y, 1)[0] / y.mean() * 100)
    return out


def main() -> int:
    from osmose.config.reader import OsmoseConfigReader
    from osmose.demo import osmose_demo
    from osmose.engine.select import get_engine

    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--rates", type=float, nargs="+", required=True)
    ap.add_argument("--engine", choices=("csharp", "python"), default="csharp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--years", type=int, default=50)
    ap.add_argument("--set", action="append", default=[], help="extra key=value overrides")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    res = osmose_demo("baltic", Path(tempfile.mkdtemp()))
    base = dict(OsmoseConfigReader().read(str(res["config_file"])))
    base["simulation.time.nyear"] = str(a.years)
    for kv in a.set:
        k, v = kv.split("=", 1)
        base[k] = v
    if a.engine == "csharp":
        from osmose.engine.thread_policy import physical_budget

        eng = get_engine("csharp", threads=physical_budget())
    else:
        eng = get_engine("python")

    rows = []
    for rate in a.rates:
        cfg = dict(base, **{a.key: repr(rate)})
        for s in a.seeds:
            r = eng.run_in_memory(cfg, seed=s)
            row = {
                "rate": rate,
                "seed": s,
                "biomass": _tail_means(r.biomass()),
                "ssb": _tail_means(r.ssb()),
                "catch": _tail_means(r.yield_biomass()),
                # SSB slope over the last 10 years, %/yr of its mean: an equilibrium check
                "ssb_trend_pct_per_yr": _trend(r.ssb()),
            }
            rows.append(row)
            b, q, c = row["biomass"], row["ssb"], row["catch"]
            print(
                f"{a.key}={rate:<6g} seed {s}: "
                + "  ".join(
                    f"{sp} ssb {q.get(sp, 0):,.0f} c {c.get(sp, 0):,.0f}"
                    for sp in ("cod_west", "cod_east", "flounder", "herring")
                ),
                flush=True,
            )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"key": a.key, "set": a.set, "rows": rows}, indent=1))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
