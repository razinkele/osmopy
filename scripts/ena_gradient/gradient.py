"""Step 2: lambda x F_MSY fishing gradient on eec_full (Ito et al. 2023 design, scaled down).

Strategies: HTL (dogfish, whiting, cod), LTL (sardine, herring), ALL (every fished species).
Untargeted species stay at their calibrated F. lambda = 0, 0.2, ..., 2.0. Seeds are shared across
lambda (paired). Each run: 80 years; window = model years 51-80.
"""

import json
import multiprocessing
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)


DIR = os.environ.get("ENA_GRADIENT_DIR", "ena_gradient_out")
os.makedirs(DIR, exist_ok=True)
N_YEAR, WIN = 80, 30
LAMBDAS = [round(0.2 * k, 1) for k in range(11)]
SEEDS = list(range(8))
STRATEGIES = {
    "HTL": ["lesserSpottedDogfish", "whiting", "cod"],
    "LTL": ["sardine", "herring"],
}


def _base():
    from osmose.config.reader import OsmoseConfigReader
    from osmose.engine.output import keep_outputs_when_shortened

    cfg = OsmoseConfigReader().read(os.path.join(REPO, "data/eec_full/eec_all-parameters.csv"))
    cfg["simulation.time.nyear"] = str(N_YEAR)
    keep_outputs_when_shortened(cfg)
    return cfg


def run_one(task):
    scenario, lam, seed, targets = task  # targets: {species: (fsh_key, fmsy)}
    import numba

    numba.set_num_threads(1)
    warnings.simplefilter("ignore")
    from osmose.engine import PythonEngine
    from osmose.network_indicators import (
        balance_network,
        compute_indicators,
        flow_matrix,
        network_indicators_timeseries,
    )
    from osmose.validation.fmsy_sweep import realized_exploited_f

    cfg = _base()
    for key, fmsy in targets.values():
        cfg[key] = str(lam * fmsy)
    res = PythonEngine().run_in_memory(cfg, seed=seed)
    pp = res.predator_pressure()
    t = pp["Time"].to_numpy(dtype=float)
    win = pp.loc[t > N_YEAR - WIN]
    ts = network_indicators_timeseries(win)
    per_year = ts.drop(columns="Time").mean().to_dict()  # primary: per year, then mean
    names, flows = flow_matrix(win)
    flows_first = compute_indicators(balance_network(names, flows)).as_dict()
    yearly_flows = {
        float(tt): flow_matrix(win.loc[win["Time"].to_numpy(dtype=float) == tt])
        for tt in ts["Time"]
    }
    b = res.biomass()
    tc = "Time" if "Time" in b.columns else "time"
    bw = b[b[tc].to_numpy(dtype=float) > N_YEAR - WIN]
    biomass = {c: float(bw[c].mean()) for c in b.columns if c not in (tc, "species")}
    f_real = {}
    for sp in targets:
        try:
            f_real[sp] = float(realized_exploited_f(res, sp, WIN))
        except Exception as e:
            f_real[sp] = f"error: {e}"
    return {
        "scenario": scenario,
        "lam": lam,
        "seed": seed,
        "per_year": per_year,
        "flows_first": flows_first,
        "yearly": ts.to_dict("list"),
        "yearly_flows": yearly_flows,
        "biomass": biomass,
        "f_real": f_real,
    }


if __name__ == "__main__":
    from osmose.engine.config import EngineConfig
    from osmose.validation.fmsy_sweep import fishing_override

    warnings.simplefilter("ignore")
    fmsy = json.loads(Path(f"{DIR}/fmsy.json").read_text())
    base = _base()
    cfg = EngineConfig.from_dict(dict(base))
    idx = {n: i for i, n in enumerate(cfg.species_names)}
    fished = [n for n in cfg.species_names if cfg.fishing_rate[idx[n]] > 0]
    strategies = dict(STRATEGIES, ALL=fished)
    usable = {sp: v["fmsy"] for sp, v in fmsy.items() if v["fmsy"] and not v["multi_peak"]}
    tasks = []
    for scen, species in strategies.items():
        targets = {}
        for sp in species:
            if sp not in usable:
                print(f"{scen}: {sp} has no usable F_MSY {fmsy.get(sp)} -> left at calibrated F")
                continue
            key, _ = fishing_override(base, cfg, idx[sp])
            targets[sp] = (key, float(usable[sp]))
        print(scen, {s: round(f, 3) for s, (_, f) in targets.items()}, flush=True)
        tasks += [(scen, lam, s, targets) for lam in LAMBDAS for s in SEEDS]
    print(len(tasks), "runs", flush=True)
    with ProcessPoolExecutor(20, mp_context=multiprocessing.get_context("spawn")) as ex:
        results = []
        for i, r in enumerate(ex.map(run_one, tasks), 1):
            results.append(r)
            if i % 20 == 0:
                print(f"{i}/{len(tasks)}", flush=True)
                Path(f"{DIR}/gradient_partial.pkl").write_bytes(pickle.dumps(results))
    Path(f"{DIR}/gradient.pkl").write_bytes(pickle.dumps(results))
    print("done")
