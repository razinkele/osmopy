"""The publication skill table (scripts/pub_baltic_skill.py) on a synthetic snapshot: no private
data needed."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "pub_baltic_skill", Path(__file__).resolve().parents[1] / "scripts" / "pub_baltic_skill.py"
)
assert _SPEC and _SPEC.loader
skill = importlib.util.module_from_spec(_SPEC)
sys.modules["pub_baltic_skill"] = skill  # dataclasses look their module up here
_SPEC.loader.exec_module(skill)


def _rows(years, ssb=None, catch=None):
    return [
        {
            "year": str(y),
            "ssb": "" if ssb is None else str(ssb(y)),
            "catches": "" if catch is None else str(catch(y)),
            "landings": "",
            "discards": "",
        }
        for y in years
    ]


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    index = {
        "model_species_to_ices_stocks": {
            "sprat": ["spr"],
            "herring": ["her.a", "her.b"],
            "cod_east": ["cod.e"],
            "perch": [],
        },
        "units_by_stock": {"spr": "tonnes", "her.a": "tonnes", "her.b": "tonnes", "cod.e": "index"},
    }
    (tmp_path / "index.json").write_text(json.dumps(index))
    stocks = {
        "spr": _rows(range(2000, 2016), ssb=lambda y: 100.0, catch=lambda y: 10.0),
        # her.b lacks 2001: herring years must be the ones BOTH stocks report
        "her.a": _rows(range(2000, 2016), ssb=lambda y: 50.0, catch=lambda y: 5.0),
        "her.b": _rows(
            [y for y in range(2000, 2016) if y != 2001], ssb=lambda y: 30.0, catch=lambda y: 3.0
        ),
        "cod.e": _rows(range(2000, 2016), ssb=lambda y: 1.2, catch=lambda y: 7.0),
    }
    for name, rows in stocks.items():
        (tmp_path / f"{name}.assessment.json").write_text(json.dumps(rows))
    return tmp_path


def _obs(snapshot, years=(2001, 2014)):
    return {(o.species, o.quantity): o for o in skill.observed_window(snapshot, years)}


def test_window_means_sum_the_species_stocks(snapshot):
    obs = _obs(snapshot)
    assert obs[("sprat", "biomass")].tonnes == pytest.approx(100.0)
    assert obs[("herring", "biomass")].tonnes == pytest.approx(80.0)
    assert obs[("herring", "catch")].tonnes == pytest.approx(8.0)


def test_a_year_counts_only_when_every_stock_reports_it(snapshot):
    assert obs_note(snapshot, "herring", "catch").endswith("13/14 yr")
    assert obs_note(snapshot, "sprat", "catch").endswith("14/14 yr")


def test_a_small_stock_missing_in_a_year_is_filled_not_dropped():
    # big: 100 then a low final year of 40; small: 3 per year but missing the final year.
    # Dropping the year would give 100; summing what is there, 3 short; filling gives 103/43.
    big = {2020: 100.0, 2021: 100.0, 2022: 40.0}
    small = {2020: 3.0, 2021: 3.0}
    o = skill._summed("fl", "catch", [big, small], range(2020, 2023), ["big", "small"])
    assert o.tonnes == pytest.approx((103 + 103 + 43) / 3)
    assert "3/3 yr (1 with a small stock filled)" in o.note


def obs_note(snapshot, sp, q):
    return _obs(snapshot)[(sp, q)].note


def test_an_index_ssb_gives_no_biomass_point_but_catch_still_counts(snapshot):
    obs = _obs(snapshot)
    assert math.isnan(obs[("cod_east", "biomass")].tonnes)
    assert "index" in obs[("cod_east", "biomass")].note
    assert obs[("cod_east", "catch")].tonnes == pytest.approx(7.0)


def test_unassessed_species_are_listed_without_values(snapshot):
    obs = _obs(snapshot)
    assert math.isnan(obs[("perch", "catch")].tonnes)
    assert obs[("perch", "catch")].note == "no ICES assessment"


def test_model_window_reads_calendar_years_from_model_time():
    # OSMOSE stamps annual rows at year end (y + 23/24): 2001 is model year 27 when 1974 is 0.
    frame = pd.DataFrame({"Time": [y + 23 / 24 for y in range(45)], "sprat": range(45)})
    t0, t1 = 2001 - 1974, 2014 - 1974 + 1
    assert skill._species_window_mean(frame, "sprat", t0, t1) == pytest.approx(
        sum(range(27, 41)) / 14
    )


def test_a_window_without_one_row_per_year_is_refused():
    short_run = pd.DataFrame({"Time": [y + 23 / 24 for y in range(30)], "sprat": range(30)})
    with pytest.raises(ValueError, match="expected 14"):
        skill._species_window_mean(short_run, "sprat", 27, 41)
    per_step = pd.DataFrame({"Time": [s / 24 for s in range(45 * 24)], "sprat": 1.0})
    with pytest.raises(ValueError, match="not annual"):
        skill._species_window_mean(per_step, "sprat", 27, 41)


def _per_run(values: dict[str, list[tuple[float, float]]]) -> pd.DataFrame:
    """{species: [(biomass, catch) per run]} -> the per-run frame model_runs returns."""
    return pd.DataFrame(
        [
            {"run": f"r{i}", "species": sp, "biomass": b, "catch": c}
            for sp, runs in values.items()
            for i, (b, c) in enumerate(runs)
        ]
    )


def test_model_side_is_the_median_over_runs_with_spread_and_count():
    model = skill.model_window(_per_run({"sprat": [(100.0, 1.0), (300.0, 9.0), (200.0, 5.0)]}))
    row = model.loc["sprat"]
    assert (row["biomass"], row["biomass_min"], row["biomass_max"]) == (200.0, 100.0, 300.0)
    assert row["catch"] == 5.0 and row["n_runs"] == 3


def test_ratio_is_model_over_observed(snapshot):
    model = skill.model_window(_per_run({"sprat": [(200.0, 5.0)]}))
    table = skill.skill_table(skill.observed_window(snapshot, (2001, 2014)), model)
    sprat = table[table["species"] == "sprat"].set_index("quantity")
    assert sprat.loc["biomass", "ratio"] == pytest.approx(2.0)
    assert sprat.loc["catch", "ratio"] == pytest.approx(0.5)
    assert sprat.loc["catch", "n_runs"] == 1


def test_the_figure_is_written(snapshot, tmp_path):
    pytest.importorskip("matplotlib")  # not a project dependency; the figure is a script output
    # herring biomass 40/80 = 0.5; its catch 400/8 = 50 is off the axis; cod_east has an index SSB
    # and a zero model catch: every kind of row the figure must label instead of leaving blank.
    model = skill.model_window(
        _per_run({"sprat": [(200.0, 5.0)], "herring": [(40.0, 400.0)], "cod_east": [(9.0, 0.0)]})
    )
    table = skill.skill_table(skill.observed_window(snapshot, (2001, 2014)), model)
    out = tmp_path / "fig" / "skill.png"
    skill.plot_skill(table, (2001, 2014), out)
    assert out.stat().st_size > 10_000


def _targets(tmp_path, rows):
    csv = tmp_path / "targets.csv"
    head = (
        "species,target_tonnes,lower_tonnes,upper_tonnes,weight,reference_point_type,source,notes"
    )
    csv.write_text("# comment\n" + head + "\n" + "\n".join(rows) + "\n")
    return csv


def test_tuned_points_come_from_the_targets_file(tmp_path):
    csv = _targets(
        tmp_path,
        ["sprat,1,1,1,1,catch,x,x", "herring,1,1,1,1,biomass,x,x", "cod_west,1,1,1,1,ssb,x,x"],
    )
    tuned = skill.tuned_points(csv)
    assert {("sprat", "catch"), ("herring", "biomass"), ("cod_west", "biomass")} <= tuned
    assert ("herring", "biomass_lit") in tuned  # a literature point IS its target value
    assert ("sprat", "biomass") not in tuned
    assert ("perch", "catch") in tuned  # tuned to the previous model's catch, not data
    assert skill.tuned_points(tmp_path / "missing.csv") == {
        (sp, "catch") for sp in skill.TUNED_CATCH_WITHOUT_DATA
    }


def test_a_point_is_fitted_only_in_a_window_overlapping_the_calibration_years(snapshot):
    model = skill.model_window(_per_run({"sprat": [(200.0, 5.0)]}))
    obs = skill.observed_window(snapshot, (2001, 2014))
    tuned = {("sprat", "catch")}
    early = skill.skill_table(obs, model, (2001, 2014), tuned).set_index(["species", "quantity"])
    late = skill.skill_table(obs, model, (2014, 2021), tuned).set_index(["species", "quantity"])
    assert not early.loc[("sprat", "catch"), "fitted"]
    assert late.loc[("sprat", "catch"), "fitted"]
    assert not late.loc[("sprat", "biomass"), "fitted"]  # not in `tuned`


def test_a_literature_point_is_hollow_in_any_window(tmp_path):
    csv = _targets(tmp_path, ["perch,20000,8000,50000,0.2,biomass,lit,x"])
    obs = skill.observed_literature(csv, {"perch"})
    model = skill.model_window(
        pd.DataFrame(
            [{"run": "r", "species": "perch", "biomass": 1.0, "catch": 1.0, "biomass_lit": 1.0}]
        )
    )
    table = skill.skill_table(obs, model, (2001, 2014), skill.tuned_points(csv))
    assert bool(table.iloc[0]["fitted"])


def test_literature_estimates_carry_their_range(tmp_path):
    csv = tmp_path / "targets.csv"
    csv.write_text(
        "# comment line\n"
        "species,target_tonnes,lower_tonnes,upper_tonnes,weight,reference_point_type,source,notes\n"
        "perch,20000,8000,50000,0.2,biomass,lit,x\n"
        "perch,11000,9000,13000,0.5,catch,ices,x\n"
        "herring,1500000,800000,3000000,1.0,biomass,ices,x\n"
    )
    (o,) = skill.observed_literature(csv, {"perch"})
    assert (o.quantity, o.tonnes, o.lower, o.upper) == ("biomass_lit", 20000.0, 8000.0, 50000.0)
    model = skill.model_window(
        pd.DataFrame(
            [{"run": "r", "species": "perch", "biomass": 1.0, "catch": 1.0, "biomass_lit": 40000.0}]
        )
    )
    row = skill.skill_table([o], model).iloc[0]
    assert (row["ratio"], row["ratio_lo"], row["ratio_hi"]) == pytest.approx((2.0, 0.8, 5.0))


def test_an_older_tonnes_assessment_fills_an_index_stock(snapshot):
    vint = snapshot / "tonnes_vintages"
    vint.mkdir()
    (vint / "vintages.json").write_text(json.dumps({"cod.e": {"assessment_year": 2023}}))
    (vint / "cod.e.2023.assessment.json").write_text(
        json.dumps(_rows(range(2000, 2016), ssb=lambda y: 90000.0))
    )
    o = _obs(snapshot)[("cod_east", "biomass")]
    assert o.tonnes == pytest.approx(90000.0)
    assert "superseded cod.e 2023 assessment" in o.note


def test_coastal_catch_is_the_helcom_2007_lower_bound():
    by_sp = {o.species: o for o in skill.observed_coastal_catch({"perch", "smelt", "stickleback"})}
    assert set(by_sp) == {"perch", "smelt"}  # no HELCOM value for stickleback
    assert by_sp["perch"].quantity == "catch" and by_sp["perch"].tonnes == 6100.0
    assert "lower bound" in by_sp["perch"].note


def _ensemble(root, start_year=None):
    root.mkdir(parents=True)
    if start_year is not None:
        (root / "manifest.json").write_text(
            json.dumps([{"seeds": [1]}, {"start_year": start_year}])
        )
    (root / "seed01").mkdir()
    return root / "seed01"


def test_the_start_year_comes_from_the_runs_manifest(tmp_path):
    run = _ensemble(tmp_path / "a", 1954)
    assert skill.resolve_start_year([run], None) == 1954
    assert skill.resolve_start_year([run], 1954) == 1954
    with pytest.raises(ValueError, match="contradicts"):
        skill.resolve_start_year([run], 1974)


def test_runs_from_ensembles_with_different_start_years_are_refused(tmp_path):
    a, b = _ensemble(tmp_path / "a", 1954), _ensemble(tmp_path / "b", 1974)
    with pytest.raises(ValueError, match="different start years"):
        skill.resolve_start_year([a, b], None)


def test_without_a_manifest_the_hindcast_design_year_or_the_flag_is_used(tmp_path):
    run = _ensemble(tmp_path / "a")
    assert skill.resolve_start_year([run], None) == 1974
    assert skill.resolve_start_year([run], 1960) == 1960
