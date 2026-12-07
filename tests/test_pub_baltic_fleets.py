"""Figure 4 helpers (scripts/pub_baltic_fleets.py) on synthetic files: no private data needed."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

xr = pytest.importorskip("xarray")

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))
_SPEC = importlib.util.spec_from_file_location(
    "pub_baltic_fleets", _ROOT / "scripts" / "pub_baltic_fleets.py"
)
assert _SPEC and _SPEC.loader
fleets = importlib.util.module_from_spec(_SPEC)
sys.modules["pub_baltic_fleets"] = fleets
_SPEC.loader.exec_module(fleets)


def _run(tmp_path: Path, start_year: int, n_years: int) -> Path:
    """One run folder with quarterly per-fleet landings: species x fleet x quarter pattern."""
    root = tmp_path / "ens"
    run = root / "seed01"
    run.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps([{"start_year": start_year}]))
    steps = np.array([y * 24 + s for y in range(n_years) for s in (5, 11, 17, 23)])
    days = steps / 24 * 360.0
    land = np.zeros((len(steps), 2, 2))
    for t, s in enumerate(steps):
        q = (s % 24) // 6  # 0..3
        land[t, 0, 0] = 10.0 * (q + 1)  # herring by pelagic trawl: 10, 20, 30, 40 per quarter
        land[t, 1, 1] = 5.0  # cod_east by coastal nets: 5 every quarter
    ds = xr.Dataset(
        {"landings": (("time", "species", "fishery"), land)},
        coords={
            "time": days,
            "species": ["herring", "cod_east"],
            "fishery": ["pelagictrawl", "coastalnets"],
        },
    )
    ds.to_netcdf(run / "baltic_yieldByFishery_Simu0.nc")
    return run


def test_quarters_and_calendar_years_come_from_record_times(tmp_path):
    run = _run(tmp_path, start_year=1954, n_years=3)
    c = fleets.quarterly_catch([run], (1955, 1956), 1954)
    her = c[(c.species == "herring") & (c.fleet == "pelagictrawl")].set_index("quarter")["tonnes"]
    assert her.to_dict() == {1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0}  # per year, two-year mean
    cod = c[(c.species == "cod_east") & (c.fleet == "coastalnets")]["tonnes"]
    assert cod.tolist() == [5.0, 5.0, 5.0, 5.0]


def test_a_window_the_run_does_not_fully_cover_is_refused(tmp_path):
    run = _run(tmp_path, start_year=1954, n_years=2)
    with pytest.raises(SystemExit, match="expected every year"):
        fleets.quarterly_catch([run], (1990, 1991), 1954)
    with pytest.raises(SystemExit, match="expected every year"):
        fleets.quarterly_catch([run], (1955, 1956), 1954)  # 1956 is past the run


def test_seasonality_is_summed_per_quarter_and_normalised(tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    q = [4.0] * 6 + [2.0] * 6 + [1.0] * 6 + [1.0] * 6
    (cfg / "baltic_param-fishing.csv").write_text(
        "fisheries.name.fsh0;pelagictrawl\n"
        "fisheries.seasonality.fsh0;" + ";".join(str(v) for v in q) + "\n"
    )
    s = fleets.fleet_seasonality(cfg)["pelagictrawl"]
    assert s == pytest.approx([0.5, 0.25, 0.125, 0.125])


def test_missing_output_is_reported_not_silently_empty(tmp_path):
    empty = tmp_path / "ens" / "seed01"
    empty.mkdir(parents=True)
    with pytest.raises(SystemExit, match="yieldByFishery"):
        fleets.quarterly_catch([empty], (2015, 2024), 1954)


def test_realised_effort_multiplies_the_weights_by_each_quarters_fished_cells(tmp_path):
    # equal weights, but Q1's map fishes 3 cells and Q2-Q4's 1: the engine's per-map mean-1
    # rescaling makes realised effort follow the cell count
    cfg = tmp_path / "cfg"
    (cfg / "fishing").mkdir(parents=True)
    (cfg / "baltic_param-fishing.csv").write_text(
        "fisheries.name.fsh0;pelagictrawl\nfisheries.seasonality.fsh0;"
        + ";".join(["1"] * 24)
        + "\n"
    )
    for q, cells in ((1, "1;1;1"), (2, "1;0;0"), (3, "0;1;0"), (4, "0;0;1")):
        (cfg / "fishing" / f"pelagictrawl_q{q}.csv").write_text(cells + "\n0;0;0\n")
    s = fleets.fleet_seasonality(cfg)["pelagictrawl"]
    assert s == pytest.approx([0.5, 1 / 6, 1 / 6, 1 / 6])
