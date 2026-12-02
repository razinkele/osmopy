"""ENA network indicators (osmose/network_indicators.py, after Ito et al. 2023)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from osmose.network_indicators import (
    INDICATORS,
    balance_network,
    compute_indicators,
    flow_matrix,
    network_indicators,
    network_indicators_timeseries,
)
from osmose.private_data import baltic_data_available


def _reference(imports, flows, exports):
    """Loop-by-loop enaR formulas, written independently of the vectorised module."""
    n = len(imports)
    size = n + 2
    t = [[0.0] * size for _ in range(size)]
    for i in range(n):
        t[0][i + 1] = imports[i]
        t[i + 1][size - 1] = exports[i]
        for j in range(n):
            t[i + 1][j + 1] = flows[i][j]
    tst = sum(map(sum, t))
    row = [sum(r) for r in t]
    col = [sum(t[i][j] for i in range(size)) for j in range(size)]
    ami = h = oh_int = 0.0
    for i in range(size):
        for j in range(size):
            v = t[i][j]
            if v <= 0:
                continue
            ami += v / tst * math.log2(v * tst / (row[i] * col[j]))
            h -= v / tst * math.log2(v / tst)
            if 0 < i < size - 1 and 0 < j < size - 1:
                oh_int -= v * math.log2(v * v / (row[i] * col[j]))
    links = sum(1 for i in range(n) for j in range(n) if flows[i][j] > 0)
    throughflow = sum(imports) + sum(map(sum, flows))
    return {
        "TSTp": tst,
        "AMI": ami,
        "H": h,
        "DC": tst * h,
        "OH": tst * h - tst * ami,
        "A_DC": ami / h,
        "R_DC": oh_int / (tst * h),
        "APL": throughflow / sum(imports),
        "C": links / n**2,
    }


def test_a_straight_chain_is_fully_organised():
    """source -> 1 -> 2 -> sink, flow f: every flow is the only path, so the network has no
    redundancy: AMI = H = log2(3), A/DC = 1, overhead 0, path length 2, connectance 1/4."""
    net = balance_network(["plankton", "fish"], [[0.0, 5.0], [0.0, 0.0]])
    assert net.imports.tolist() == [5.0, 0.0]
    assert net.exports.tolist() == [0.0, 5.0]
    ind = compute_indicators(net)
    assert ind.TSTp == pytest.approx(15.0)
    assert ind.AMI == pytest.approx(math.log2(3))
    assert ind.H == pytest.approx(math.log2(3))
    assert ind.A_DC == pytest.approx(1.0)
    assert ind.OH == pytest.approx(0.0, abs=1e-9)
    assert ind.R_DC == pytest.approx(0.0, abs=1e-12)
    assert ind.APL == pytest.approx(2.0)
    assert ind.C == pytest.approx(0.25)


def test_a_web_matches_the_reference_formulas():
    names = ["zoo", "benthos", "sprat", "herring", "cod", "seal"]
    flows = np.zeros((6, 6))
    flows[0, 2], flows[0, 3], flows[1, 4] = 40.0, 55.0, 12.0
    flows[2, 3], flows[2, 4], flows[3, 4] = 1.5, 9.0, 6.0
    flows[3, 5], flows[4, 5], flows[4, 4] = 2.0, 1.2, 0.8  # incl. cod cannibalism
    net = balance_network(names, flows)
    got = compute_indicators(net).as_dict()
    ref = _reference(net.imports.tolist(), flows.tolist(), net.exports.tolist())
    for k in INDICATORS:
        assert got[k] == pytest.approx(ref[k], rel=1e-12), k
    assert got["OH"] + got["A_DC"] * got["DC"] == pytest.approx(got["DC"])
    assert 0 < got["A_DC"] < 1 and 0 < got["R_DC"] < got["OH"] / got["DC"]


def test_balancing_puts_every_compartment_at_steady_state():
    flows = np.array([[0.0, 3.0, 1.0], [0.0, 0.0, 2.0], [0.5, 0.0, 0.0]])
    net = balance_network(["a", "b", "c"], flows)
    inflow = net.imports + flows.sum(axis=0)
    outflow = net.exports + flows.sum(axis=1)
    np.testing.assert_allclose(inflow, outflow)
    assert (net.imports >= 0).all() and (net.exports >= 0).all()


def test_parallel_paths_raise_redundancy():
    """Splitting one link into two equal parallel paths is the textbook redundancy increase."""
    chain = compute_indicators(balance_network(["p", "a", "z"], [[0, 4, 0], [0, 0, 4], [0, 0, 0]]))
    split = compute_indicators(
        balance_network(["p", "a", "b", "z"], [[0, 2, 2, 0], [0, 0, 0, 2], [0, 0, 0, 2], [0] * 4])
    )
    assert split.R_DC > chain.R_DC and split.A_DC < chain.A_DC and split.H > chain.H


def test_invalid_networks_are_refused():
    with pytest.raises(ValueError):
        balance_network(["a"], [[-1.0]])
    with pytest.raises(ValueError):
        balance_network(["a", "b"], [[0.0]])
    with pytest.raises(ValueError, match="no flow"):
        compute_indicators(balance_network(["a", "b"], np.zeros((2, 2))))


def _pressure(rows, predators):
    return pd.DataFrame(rows, columns=["Time", "Prey", *predators])


def test_flow_matrix_averages_times_sums_stages_and_keeps_cannibalism():
    """Java's stage columns are summed to species; a prey that is also a predator is ONE
    compartment (the prey's own column is its cannibalism, the merge trap from #136)."""
    df = _pressure(
        [
            [1.0, "sprat", 4.0, 2.0, 0.0],
            [1.0, "cod", 0.0, 0.0, 1.0],
            [2.0, "sprat", 6.0, 0.0, 0.0],
            [2.0, "cod", 0.0, 0.0, 3.0],
        ],
        ["cod in [0,10[", "cod in [10,100[", "cod"],
    )
    # the bare "cod" column and its two stage columns are all predator cod
    names, flows = flow_matrix(df)
    assert names == ["cod", "sprat"]
    assert flows[1, 0] == pytest.approx((4 + 2 + 6) / 2)  # sprat -> cod, mean over 2 times
    assert flows[0, 0] == pytest.approx((1 + 3) / 2)  # cod cannibalism
    assert flows[:, 1].sum() == 0  # nothing eats into sprat's row as a predator


def test_window_and_timeseries():
    df = _pressure(
        [[t, "zoo", 10.0 * t, 0.0] for t in (1.0, 2.0, 3.0)]
        + [[t, "herring", 0.0, 1.0] for t in (1.0, 2.0, 3.0)],
        ["herring", "cod"],
    )
    last = network_indicators(df, last_years=1.0)  # only t = 3
    only3 = network_indicators(df[df["Time"] == 3.0])
    assert last == only3
    ts = network_indicators_timeseries(df)
    assert list(ts["Time"]) == [1.0, 2.0, 3.0]
    assert list(ts.columns) == ["Time", *INDICATORS]
    assert ts["TSTp"].is_monotonic_increasing


@pytest.mark.slow
@pytest.mark.skipif(
    not baltic_data_available(), reason="needs the private Baltic data (docs/private-data.md)"
)
def test_a_real_run_gives_finite_indicators(tmp_path):
    """One Baltic-derived year (feeding happens, unlike data/minimal): every indicator is finite,
    background predators are compartments, and resources only donate (imports, no inflow)."""
    from osmose.engine import PythonEngine
    from osmose.network_indicators import results_network_indicators
    from tests._tutorial_config import build_config

    res = PythonEngine().run_in_memory(config=build_config(tmp_path, n_year=1), seed=0)
    pressure = res.predator_pressure()
    names, flows = flow_matrix(pressure)
    net = balance_network(names, flows)
    assert "GreySeal" in names and "Cormorant" in names
    assert "species" not in names  # the reader's label column is not a predator
    resources = [n for n in names if n not in pressure.columns]  # prey-only groups
    assert resources, "no resource prey compartments"
    for r in resources:
        i = names.index(r)
        assert flows[:, i].sum() == 0, f"{r} receives flow"
        assert net.imports[i] == pytest.approx(flows[i].sum()), f"{r} not balanced by import"
    assert sum(flows[names.index(r)].sum() for r in resources) > 0, "nothing ate a resource"
    ind = results_network_indicators(res).as_dict()
    assert all(math.isfinite(v) for v in ind.values()), ind
    assert 0 < ind["A_DC"] < 1 and 0 < ind["R_DC"] < 1 and ind["APL"] > 1


def test_every_indicator_has_a_label_and_meaning():
    from osmose.network_indicators import INDICATOR_INFO

    assert tuple(INDICATOR_INFO) == INDICATORS
    assert all(label and meaning for label, meaning in INDICATOR_INFO.values())


def test_results_page_summary_table_lists_every_indicator():
    from ui.pages.results import network_summary_table

    ind = dict.fromkeys(INDICATORS, 0.5)
    html = str(network_summary_table(ind, 10))
    assert html.count("<tr>") == len(INDICATORS) + 1  # header + one row each
    assert "Relative redundancy (R/DC)" in html and "last 10 model years" in html
