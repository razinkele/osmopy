#!/usr/bin/env python
"""Diagnostic: how much of each species' habitat each baltic_spatial fleet reaches (any quarter).

Writes docs/diagnostics/spatial_reach.json, which the model's info page cites.

    PYTHONPATH=. python scripts/baltic_spatial_reach.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
D = REPO / "data" / "baltic_spatial"
FLEETS = ("pelagictrawl", "demersaltrawl", "coastalnets")
SPECIES = ("cod_west", "cod_east", "herring", "sprat", "flounder", "perch", "pikeperch", "smelt",
           "stickleback")  # fmt: skip


def main() -> int:
    sys.path.insert(0, str(REPO))
    import pandas as pd

    from osmose.config.reader import OsmoseConfigReader
    from osmose.engine import PythonEngine
    from osmose.engine.config import _load_spatial_csv

    raw = dict(OsmoseConfigReader().read(str(D / "baltic_all-parameters.csv")))
    ocean = np.asarray(PythonEngine()._resolve_grid(raw).ocean_mask, bool)
    q = pd.read_csv(D / "fishery-catchability.csv", index_col=0)
    reach = {}
    for f in FLEETS:
        reach[f] = np.zeros_like(ocean)
        for qq in (1, 2, 3, 4):
            reach[f] |= np.nan_to_num(_load_spatial_csv(D / "fishing" / f"{f}_q{qq}.csv")) > 0
    out = {}
    for sp in SPECIES:
        h = np.zeros_like(ocean)
        for p in glob.glob(str(D / "maps" / f"{sp}_*.csv")):
            h |= (np.nan_to_num(_load_spatial_csv(p)) > 0) & ocean
        out[sp] = {"habitat_cells": int(h.sum())}
        for f in FLEETS:
            if q.loc[sp, f] > 0:
                out[sp][f] = round(float((reach[f] & h).sum() / h.sum()), 3)
    path = REPO / "docs" / "diagnostics" / "spatial_reach.json"
    path.write_text(json.dumps(out, indent=1))
    for sp, v in out.items():
        print(sp, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
