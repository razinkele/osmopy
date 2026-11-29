"""Scaling one species' catchability row (mixed fleets): only that row moves, files are tidy."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from osmose.calibration.species_scale import make_species_evaluator, scaled_catchability


def _q() -> pd.DataFrame:
    return pd.DataFrame(
        {"pelagictrawl": [0.0, 0.3], "demersaltrawl": [0.6, 0.0], "coastalnets": [0.2, 0.1]},
        index=["cod_west", "herring"],
    )


def test_only_that_species_row_scales_and_keeps_its_split():
    q = _q()
    out = scaled_catchability(q, "cod_west", 2.0)
    assert out.loc["cod_west"].tolist() == [0.0, 1.2, 0.4]
    pd.testing.assert_series_equal(out.loc["herring"], q.loc["herring"])
    assert q.loc["cod_west", "demersaltrawl"] == 0.6  # input not mutated


def test_unknown_species_raises():
    with pytest.raises(KeyError):
        scaled_catchability(_q(), "salmon", 2.0)


class _Res:
    def __init__(self, value):
        self.value = value


class _Engine:
    def __init__(self):
        self.seen: list[pd.DataFrame] = []
        self.paths: list[Path] = []

    def run_in_memory(self, cfg, seed=0):
        p = Path(cfg["fisheries.catchability.file"])
        assert p.is_absolute() and p.exists()  # a real file the engine can read
        self.paths.append(p)
        q = pd.read_csv(p, index_col=0)
        self.seen.append(q)
        return _Res(float(q.loc["cod_west"].sum()))


def test_evaluator_writes_a_temp_catchability_per_run_and_cleans_up():
    eng = _Engine()
    ev = make_species_evaluator(
        {"x": "1"}, _q(), "cod_west", metric=lambda r: r.value, engine=eng, seeds=[1, 2]
    )
    assert ev(0.5) == pytest.approx(0.4)  # (0.6 + 0.2) * 0.5, mean over 2 seeds
    assert len(eng.seen) == 2
    assert all(not p.exists() for p in eng.paths)  # temp files removed
    assert eng.seen[0].loc["herring"].tolist() == [0.3, 0.0, 0.1]
