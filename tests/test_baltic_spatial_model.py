"""The baltic_spatial model: the engine reads four quarterly maps per fleet and the seasonality."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

D = Path(__file__).resolve().parents[1] / "data" / "baltic_spatial"


@pytest.fixture(scope="module")
def fishery_model():
    from osmose.config.reader import OsmoseConfigReader
    from osmose.engine.config import EngineConfig

    raw = dict(OsmoseConfigReader().read(str(D / "baltic_all-parameters.csv")))
    return EngineConfig.from_dict(raw).fishery_model


def test_each_fleet_switches_map_every_quarter(fishery_model):
    fm = fishery_model
    assert fm.names == ["pelagictrawl", "demersaltrawl", "coastalnets"]
    for f in range(3):
        row = fm.map_index[f, :24]
        assert [int(row[6 * q]) for q in range(4)] == [4 * f + q for q in range(4)]
        assert all(len(set(row[6 * q : 6 * q + 6].tolist())) == 1 for q in range(4))


def test_seasonality_is_the_built_weights_and_not_flat(fishery_model):
    s = json.loads((D / "fishing" / "fleet_seasonality.json").read_text())
    for f, name in enumerate(fishery_model.names):
        w = np.asarray(s[name]) / np.sum(s[name])
        assert np.allclose(fishery_model.season[f], w)
    assert not np.allclose(fishery_model.season[0], 1 / 24)  # pelagic trawl is seasonal


#: The calibrated catchabilities (docs/diagnostics/spatial_final_catch.json); change only with a
#: re-calibration.
PINNED_Q = {
    ("cod_west", "coastalnets"): 0.4450877755,
    ("cod_east", "demersaltrawl"): 0.06784555792,
    ("herring", "pelagictrawl"): 0.1697878786,
    ("sprat", "pelagictrawl"): 0.4162573565,
    ("perch", "coastalnets"): 0.1849581772,
}


def test_calibrated_catchabilities_are_pinned():
    import pandas as pd

    q = pd.read_csv(D / "fishery-catchability.csv", index_col=0)
    for (sp, fleet), v in PINNED_Q.items():
        assert q.loc[sp, fleet] == pytest.approx(v, rel=1e-9), (sp, fleet)


def test_listed_with_details():
    from osmose.demo import demo_details, demo_info, list_demos

    assert "baltic_spatial" in list_demos()
    assert "spatial" in demo_info("baltic_spatial")["title"].lower()
    md = demo_details("baltic_spatial")
    for h in ("### Overview", "### The fleets", "### Calibration", "### Caveats"):
        assert h in md
    assert "November 2026" in md


def test_model_info_numbers_come_from_the_committed_diagnostics():
    """The info page's catch ratios and stock-area shares are the committed diagnostics, rounded:
    a re-calibration that forgets the page fails here."""
    import re

    diag = json.loads(
        (D.parents[1] / "docs" / "diagnostics" / "spatial_vs_november.json").read_text()
    )
    md = (D / "MODEL_INFO.md").read_text()
    targets = {"Herring": ("herring", 228570), "Sprat": ("sprat", 273249),
               "Flounder": ("flounder", 9520), "Eastern cod": ("cod_east", 1566.2)}  # fmt: skip
    for label, (sp, target) in targets.items():
        m = re.search(rf"\| {label} \|[^\n]*\| ([0-9.]+)× \|", md)
        assert m, label
        assert float(m.group(1)) == pytest.approx(diag["spatial"]["catch"][sp] / target, abs=0.006)
    her = diag["spatial"]["area"]["herring"]
    shares = [
        round(her[k] * 100) for k in ("her.27.20-24", "her.27.25-2932", "her.27.28", "her.27.3031")
    ]
    assert " / ".join(map(str, shares[:2])) in md
