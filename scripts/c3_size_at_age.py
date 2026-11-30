#!/usr/bin/env python
"""Issue #424 diagnostic: classic vs bioen mean length at age, Baltic, Python engine.

Runs the production Baltic config and the C3 bioen arm (same seed, default seeding so both
populations exist), writes mean size by age, and reports for each species the classic maturity
age (vBGF time to reach the production maturity length) and the bioen length at that age --
the length an AGE-equivalent bioen maturity threshold would use.

    PYTHONPATH=. python scripts/c3_size_at_age.py [--years 8] [--seed 42]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OVERLAY = REPO / "data" / "baltic" / "scenarios" / "c3_bioen" / "c3_bioen_arm.json"


def read_dir(out: Path) -> dict[str, dict[int, float]]:
    """species -> age class (yr) -> mean length over the run's second half (cm), from the
    ``<prefix>_meanSizeByAge_<species>_Simu0.csv`` files in ``out``."""
    import numpy as np
    import pandas as pd

    res: dict[str, dict[int, float]] = {}
    for p in glob.glob(str(out / "*_meanSizeByAge_*_Simu*.csv")):
        sp = Path(p).stem.split("_meanSizeByAge_")[1].rsplit("_Simu", 1)[0]
        df = pd.read_csv(p)
        df = df.iloc[len(df) // 2 :]
        ages = {}
        for c in df.columns[1:]:
            v = df[c].replace(0, np.nan).to_numpy(float)
            if np.isfinite(v).any():
                ages[int(float(c))] = float(np.nanmean(v))
        res[sp] = ages
    return res


def run(cfg: dict, seed: int) -> dict[str, dict[int, float]]:
    from osmose.engine import PythonEngine

    out = Path(tempfile.mkdtemp())
    cfg = {**cfg, "output.meansize.byage.enabled": "true", "output.dir.path": str(out)}
    PythonEngine().run(cfg, out, seed=seed)
    print("run dir", out, flush=True)
    return read_dir(out)


def main() -> int:
    sys.path.insert(0, str(REPO))
    from osmose.config.reader import OsmoseConfigReader
    from osmose.demo import osmose_demo

    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reuse", nargs=2, metavar=("CLASSIC_DIR", "BIOEN_DIR"),
                    help="read two earlier run directories instead of running")  # fmt: skip
    a = ap.parse_args()
    cfg = dict(
        OsmoseConfigReader().read(
            str(osmose_demo("baltic", Path(tempfile.mkdtemp()))["config_file"])
        )
    )
    cfg["simulation.time.nyear"] = str(a.years)
    ov = {k: v for k, v in json.loads(OVERLAY.read_text()).items() if not k.startswith("_")}
    if a.reuse:
        classic, bioen = read_dir(Path(a.reuse[0])), read_dir(Path(a.reuse[1]))
    else:
        classic, bioen = run(cfg, a.seed), run({**cfg, **ov}, a.seed)
    rows = {}
    for i in range(int(cfg["simulation.nspecies"])):
        sp = cfg[f"species.name.sp{i}"]
        linf, k = float(cfg[f"species.linf.sp{i}"]), float(cfg[f"species.k.sp{i}"])
        t0 = float(cfg.get(f"species.t0.sp{i}", 0))
        msize = cfg.get(f"species.maturity.size.sp{i}")
        amat = (
            (t0 - math.log(1 - float(msize) / linf) / k)
            if msize
            else float(cfg[f"species.maturity.age.sp{i}"])
        )
        a_cls = math.floor(amat)
        rows[sp] = {"maturity_size": float(msize) if msize else None, "maturity_age_classic": round(amat, 2),
                    "bioen_m0": float(ov.get(f"species.maturity.m0.sp{i}", "nan")),
                    "classic_len_by_age": {k2: round(v, 1) for k2, v in sorted(classic.get(sp, {}).items())},
                    "bioen_len_by_age": {k2: round(v, 1) for k2, v in sorted(bioen.get(sp, {}).items())},
                    "age_class": a_cls}  # fmt: skip
        print(sp, json.dumps(rows[sp]))
    (REPO / "docs" / "diagnostics" / "c3_size_at_age.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
