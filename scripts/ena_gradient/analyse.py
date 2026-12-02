"""Step 3: score the gradient against the pre-registered expectations (EXPECTATIONS.md)."""

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DIR = os.environ.get("ENA_GRADIENT_DIR", "ena_gradient_out")
os.makedirs(DIR, exist_ok=True)
IND = ["TSTp", "AMI", "H", "OH", "A_DC", "R_DC", "APL", "C"]
EXPECTED = {  # +1 up, -1 down, None = not scored (no clear response / n.s. / negligible)
    "ALL": {"TSTp": -1, "AMI": +1, "H": -1, "OH": -1, "A_DC": +1, "R_DC": None, "APL": -1, "C": -1},
    "HTL": {
        "TSTp": -1,
        "AMI": +1,
        "H": -1,
        "OH": -1,
        "A_DC": +1,
        "R_DC": None,
        "APL": None,
        "C": -1,
    },
    "LTL": {
        "TSTp": -1,
        "AMI": +1,
        "H": None,
        "OH": -1,
        "A_DC": None,
        "R_DC": -1,
        "APL": None,
        "C": -1,
    },
}
SYM = {1: "up", -1: "down", None: "-"}

src = sys.argv[1] if len(sys.argv) > 1 else f"{DIR}/gradient.pkl"
# Safe: the pickle is written by gradient.py in this same scratch dir, never downloaded.
res = pickle.loads(Path(src).read_bytes())
rows = [
    dict(scenario=r["scenario"], lam=r["lam"], seed=r["seed"], kind=k, **r[k])
    for r in res
    for k in ("per_year", "flows_first")
]
df = pd.DataFrame(rows)
out = []
for kind in ("per_year", "flows_first"):
    for scen in ("ALL", "HTL", "LTL"):
        d = df[(df.kind == kind) & (df.scenario == scen)]
        if d.empty:
            continue
        means = d.groupby("lam")[IND].mean()
        for ind in IND:
            rho = spearmanr(means.index, means[ind]).statistic
            seed_rhos = [
                spearmanr(g["lam"], g[ind]).statistic for _, g in d.groupby("seed") if len(g) > 2
            ]
            sign = int(np.sign(rho)) if abs(rho) > 0 else 0
            exp = EXPECTED[scen][ind]
            frac = np.mean([np.sign(x) == exp for x in seed_rhos]) if exp else np.nan
            agree = None if exp is None else (sign == exp and frac >= 2 / 3)
            out.append(
                {
                    "kind": kind,
                    "scenario": scen,
                    "indicator": ind,
                    "expected": SYM[exp],
                    "rho": round(rho, 2),
                    "seeds_same_sign": round(frac, 2) if exp else None,
                    "v_lam0": means[ind].iloc[0],
                    "v_lam2": means[ind].iloc[-1],
                    "verdict": {True: "AGREE", False: "DISAGREE", None: "not scored"}[agree],
                }
            )
tab = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
tab.to_csv(f"{DIR}/scorecard.csv", index=False)
for kind in ("per_year", "flows_first"):
    s = tab[(tab.kind == kind) & (tab.verdict != "not scored")]
    print(f"{kind}: {(s.verdict == 'AGREE').sum()}/{len(s)} scored cells agree")

# Biomass of the targets and realised F along lambda (replicate means)
bio = pd.DataFrame([dict(scenario=r["scenario"], lam=r["lam"], **r["biomass"]) for r in res])
for scen, sp in (
    ("ALL", ["cod", "whiting", "lesserSpottedDogfish", "herring", "sardine"]),
    ("HTL", ["cod", "whiting", "lesserSpottedDogfish"]),
    ("LTL", ["herring", "sardine"]),
):
    m = bio[bio.scenario == scen].groupby("lam")[sp].mean() / 1e3
    print(f"\n{scen} target biomass (kt, years 51-80 mean):\n{m.round(1).T.to_string()}")
fr = pd.DataFrame(
    [
        dict(
            scenario=r["scenario"],
            lam=r["lam"],
            **{k: v for k, v in r["f_real"].items() if isinstance(v, float)},
        )
        for r in res
    ]
)
print(
    "\nrealised F (ALL), replicate means:\n",
    fr[fr.scenario == "ALL"].groupby("lam").mean(numeric_only=True).round(3).T.to_string(),
)
