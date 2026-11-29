"""OsmoseResults.yield_by_fishery: the per-fishery landings frame of an in-memory run."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_in_memory_run_exposes_landings_by_fishery(tmp_path):
    from osmose.config.reader import OsmoseConfigReader
    from osmose.engine import PythonEngine

    d = tmp_path / "b"
    shutil.copytree(REPO / "data" / "baltic_spatial", d)
    raw = dict(OsmoseConfigReader().read(str(d / "baltic_all-parameters.csv")))
    raw |= {"simulation.time.nyear": "3", "output.fisheries.yield.biomass.enabled": "true"}
    res = PythonEngine().run_in_memory(raw, seed=1)
    ybf = res.yield_by_fishery()
    assert {"Time", "Species", "Fishery", "Landings", "Discards"} <= set(ybf.columns)
    assert set(ybf["Fishery"]) == {"pelagictrawl", "demersaltrawl", "coastalnets"}
    herring = ybf[ybf["Species"] == "herring"].groupby("Fishery")["Landings"].sum()
    assert herring["pelagictrawl"] > 0 and herring["coastalnets"] > 0  # a mixed catch


def test_missing_output_says_how_to_enable_it():
    from osmose.results import OsmoseResults

    res = OsmoseResults.__new__(OsmoseResults)
    res._in_memory, res._csv_cache = True, {}
    with pytest.raises(FileNotFoundError, match="output.fisheries.yield.biomass.enabled"):
        res.yield_by_fishery()
