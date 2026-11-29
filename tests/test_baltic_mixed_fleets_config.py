"""The 3-gear-fleet Baltic fishing config: structure, per-fishery path, catchability > 1."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_baltic_mixed_fleets import FLEETS, NOOP_ASSIGNMENT, build_noop

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def noop_dir(tmp_path):
    d = tmp_path / "baltic"
    shutil.copytree(REPO / "data" / "baltic", d)
    build_noop(d)
    return d


def _raw(d: Path) -> dict[str, str]:
    from osmose.config.reader import OsmoseConfigReader

    return dict(OsmoseConfigReader().read(str(d / "baltic_all-parameters.csv")))


def test_three_fleets_with_their_selectivities(noop_dir):
    raw = _raw(noop_dir)
    assert raw["simulation.nfisheries"] == "3"
    names = [raw[f"fisheries.name.fsh{f}"] for f in range(3)]
    assert names == list(FLEETS)
    a50 = [float(raw[f"fisheries.selectivity.a50.fsh{f}"]) for f in range(3)]
    assert a50 == [FLEETS[n]["a50"] for n in names]


def test_noop_puts_each_species_in_one_fleet_at_its_old_rate(noop_dir):
    q = pd.read_csv(noop_dir / "fishery-catchability.csv", index_col=0)
    assert ((q > 0).sum(axis=1) == 1).all()  # one fleet per species
    old = {"cod_west": 0.85, "flounder": 0.15, "sprat": 0.369, "cod_east": 0.0314855}
    for sp, rate in old.items():
        assert q.loc[sp, NOOP_ASSIGNMENT[sp]] == pytest.approx(rate)


def test_config_is_mixed_and_takes_the_per_fishery_path(noop_dir):
    from osmose.engine.config import EngineConfig
    from osmose.engine.fisheries import is_mixed_fleet

    raw = _raw(noop_dir)
    assert is_mixed_fleet(raw)  # catchabilities are rates, not 1
    ec = EngineConfig.from_dict(raw)
    assert getattr(ec, "fishery_model", None) is not None  # not species-reducible


def test_catchability_above_one_runs_and_c_sharp_accepts_it(noop_dir):
    from osmose.engine import PythonEngine
    from osmose.engine_cs.capabilities import csharp_engine_block_reason

    q = pd.read_csv(noop_dir / "fishery-catchability.csv", index_col=0)
    q.loc["cod_west", NOOP_ASSIGNMENT["cod_west"]] = 2.0
    q.to_csv(noop_dir / "fishery-catchability.csv")
    raw = _raw(noop_dir) | {"simulation.time.nyear": "3"}  # cod enter the fishery at age 2
    assert csharp_engine_block_reason(raw) is None
    res = PythonEngine().run_in_memory(raw, seed=1)
    assert float(res.yield_biomass()["cod_west"].sum()) > 0
