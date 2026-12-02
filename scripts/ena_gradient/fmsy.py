"""Step 1: model F_MSY per fished eec_full species (others at calibrated F), as Ito et al."""

import json
import os
import sys
import warnings
from pathlib import Path

DIR = os.environ.get("ENA_GRADIENT_DIR", "ena_gradient_out")
os.makedirs(DIR, exist_ok=True)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import numpy as np

from osmose.config.reader import OsmoseConfigReader
from osmose.engine.config import EngineConfig
from osmose.validation.fmsy_sweep import derive_reference_points, run_yield_f_sweep

OUT = os.path.join(DIR, "fmsy.json")
if __name__ == "__main__":
    warnings.simplefilter("ignore")
    base = OsmoseConfigReader().read(os.path.join(REPO, "data/eec_full/eec_all-parameters.csv"))
    cfg = EngineConfig.from_dict(dict(base))
    fished = [(i, n) for i, n in enumerate(cfg.species_names) if cfg.fishing_rate[i] > 0]
    print("fished:", [(n, round(float(cfg.fishing_rate[i]), 3)) for i, n in fished], flush=True)
    grid = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3, 1.6])
    curves = run_yield_f_sweep(
        base, cfg, fished, grid=grid, n_years=80, replicates=3, window_years=30, max_workers=20
    )
    refs = derive_reference_points(curves)
    out = {}
    for sp, rp in refs.items():
        out[sp] = {
            "fmsy": rp.fmsy,
            "b0": rp.b0,
            "boundary": rp.fmsy_at_boundary,
            "multi_peak": rp.multi_peak,
            "caveats": rp.caveats,
            "curve": [(p.f_nominal, p.f_realized, p.yield_eq, p.ssb_eq) for p in curves[sp]],
        }
        print(
            f"{sp:22s} Fmsy={rp.fmsy} boundary={rp.fmsy_at_boundary} multi={rp.multi_peak} {rp.caveats}",
            flush=True,
        )
    Path(OUT).write_text(json.dumps(out, indent=1))
