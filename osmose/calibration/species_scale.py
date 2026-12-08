"""Scale one species' catchability row for mixed-fleet calibration (spec 2026-11-29 mixed fleets).

Under gear fleets with base rate 1, a species' fishing mortality lives in its catchability row
(one value per fleet). The row's SPLIT across fleets is fixed; calibration scales the whole row
by one factor per species, so each stock keeps a 1-D solve (``fleet_rates.solve_rate``).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd


def scaled_catchability(q: pd.DataFrame, species: str, scale: float) -> pd.DataFrame:
    """A copy of ``q`` with ``species``' row multiplied by ``scale`` (split kept)."""
    if species not in q.index:
        raise KeyError(f"{species!r} not in the catchability matrix ({list(q.index)})")
    out = q.copy()
    out.loc[species] = out.loc[species] * float(scale)
    return out


def make_species_evaluator(
    base_cfg: Mapping[str, str],
    q: pd.DataFrame,
    species: str,
    metric: Callable[[Any], float],
    engine: Any,
    seeds: Iterable[int],
    years: int | None = None,
) -> Callable[[float], float]:
    """scale -> seed-mean ``metric(result)`` with ``species``' catchability row scaled.

    Each run gets its own temporary catchability CSV (absolute path in
    ``fisheries.catchability.file``), removed afterwards; every other key is ``base_cfg``.
    """
    from osmose.engine.fisheries import catchability_files

    scheduled = [k for k in catchability_files(dict(base_cfg)) if k.rpartition(".")[2] != "file"]
    if scheduled:
        raise ValueError(
            f"the base config gives its catchability by period ({', '.join(scheduled)}: "
            "fisheries.catchability.file.cat*). This tool writes ONE scaled matrix to "
            "fisheries.catchability.file, which would replace every scheduled matrix. "
            "Calibrate on the single-matrix config, then build the schedule from the result."
        )
    seeds = list(seeds)

    def evaluate(scale: float) -> float:
        cfg = dict(base_cfg)
        if years is not None:
            cfg["simulation.time.nyear"] = str(years)
        values = []
        for s in seeds:
            fd, name = tempfile.mkstemp(suffix="_catchability.csv")
            os.close(fd)
            try:
                scaled_catchability(q, species, scale).to_csv(name, float_format="%.10g")
                cfg["fisheries.catchability.file"] = str(Path(name).resolve())
                values.append(float(metric(engine.run_in_memory(cfg, seed=s))))
            finally:
                Path(name).unlink(missing_ok=True)
        return sum(values) / len(values)

    return evaluate
