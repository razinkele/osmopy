"""The fishing-history generator: one catchability matrix per period from per-species factors.

A species' fishing history on a fleet model is a catchability matrix per period
(fisheries.catchability.file.cat<i>, tests/test_fisheries_catchability_schedule.py).
``osmose.fishing_history`` writes those matrices and their keys from a base matrix and a table
of factors by model year and species; ``factors_from_rates`` makes that table from rates by
calendar year (assessed F). Covered: the periods and files, what is refused, the keys through
the engine's own resolver and config, and that a history which changes nothing is the plain run.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from osmose.config.reader import OsmoseConfigReader
from osmose.engine.config import EngineConfig
from osmose.engine.fisheries import catchability_schedule
from osmose.fishing_history import factors_from_rates, write_catchability_history
from tests._repo_env import repo_env

ROOT = Path(__file__).resolve().parent.parent
EEC = ROOT / "data" / "eec_full"
P = "fisheries.catchability"
# a label with a trailing blank (EEC has one), a species two fleets catch, one nobody catches
BASE = ",trawl,nets\ncod,0.3,0.1\nsprat ,0.44,0\nperch,0,0\n"


def _base(tmp_path: Path) -> Path:
    path = tmp_path / "q.csv"
    path.write_text(BASE)
    return path


def _factors(by_year: list[dict[str, float]]) -> pd.DataFrame:
    """Factors by model year (list position), 1 where a species is not named."""
    species = sorted({s for row in by_year for s in row})
    return pd.DataFrame(
        [[row.get(s, 1.0) for s in species] for row in by_year], columns=species
    ).rename_axis("year")


HISTORY = [{}, {}, {"cod": 0.5}, {"cod": 0.5}, {"cod": 0.5, "sprat": 2.0}]


def _write(tmp_path: Path, by_year=HISTORY, **kw):
    return write_catchability_history(
        _base(tmp_path), _factors(by_year), tmp_path / "history", n_year=len(by_year), **kw
    )


# --------------------------------------------------------------------------- periods and files


def test_years_with_the_same_factors_share_one_matrix(tmp_path):
    h = _write(tmp_path)
    assert [(p.first_year, p.last_year) for p in h.periods] == [(0, 1), (2, 3), (4, 4)]
    assert len(h.files) == 3 and all(f.is_file() for f in h.files)


def test_a_period_that_changes_nothing_is_the_base_file_byte_for_byte(tmp_path):
    # the engine then parses the very same text: nothing can differ from the unscheduled run
    h = _write(tmp_path)
    assert h.files[0].read_bytes() == (tmp_path / "q.csv").read_bytes()


def test_only_the_named_species_rows_change_and_the_rest_stay_verbatim(tmp_path):
    h = _write(tmp_path)
    assert h.files[1].read_text().splitlines() == [
        ",trawl,nets",
        "cod,0.15,0.05",
        "sprat ,0.44,0",
        "perch,0,0",
    ]
    assert h.files[2].read_text().splitlines() == [
        ",trawl,nets",
        "cod,0.15,0.05",
        "sprat ,0.88,0.0",
        "perch,0,0",
    ]


def test_a_scaled_row_keeps_its_split_between_fleets(tmp_path):
    h = _write(tmp_path, by_year=[{}, {"cod": 0.37}])
    row = pd.read_csv(h.files[1], index_col=0).loc["cod"]
    assert row["trawl"] / row["nets"] == pytest.approx(0.3 / 0.1, rel=1e-12)
    assert row.sum() == pytest.approx(0.37 * 0.4, rel=1e-12)


def test_a_factor_of_zero_closes_the_fishery_on_that_species(tmp_path):
    h = _write(tmp_path, by_year=[{}, {"sprat": 0.0}])
    assert pd.read_csv(h.files[1], index_col=0).iloc[1].tolist() == [0.0, 0.0]


def test_the_keys_unset_the_single_file_and_give_each_period_its_years(tmp_path):
    h = _write(tmp_path)
    assert h.keys == {
        f"{P}.file": "null",
        f"{P}.file.cat0": str(h.files[0]),
        f"{P}.initialyear.cat0": "0",
        f"{P}.lastyear.cat0": "1",
        f"{P}.file.cat1": str(h.files[1]),
        f"{P}.initialyear.cat1": "2",
        f"{P}.lastyear.cat1": "3",
        f"{P}.file.cat2": str(h.files[2]),
        f"{P}.initialyear.cat2": "4",
        f"{P}.lastyear.cat2": "4",
    }
    assert all(Path(h.keys[f"{P}.file.cat{i}"]).is_absolute() for i in range(3))


def test_the_engine_resolves_the_keys_to_the_same_periods(tmp_path):
    h = _write(tmp_path)
    resolved = catchability_schedule(h.keys, 4, 5 * 4)  # 4 steps a year
    assert resolved.files == [str(f) for f in h.files]
    assert resolved.index.tolist() == [0] * 8 + [1] * 8 + [2] * 4


def test_paths_relative_to_the_config_folder_for_a_config_that_travels(tmp_path):
    # the Java staging copies the config folder and refuses a matrix outside its copy
    h = write_catchability_history(
        _base(tmp_path), _factors(HISTORY), tmp_path / "history", n_year=5, relative_to=tmp_path
    )
    assert h.keys[f"{P}.file.cat1"] == f"history/{h.files[1].name}"


def test_a_folder_outside_the_config_folder_cannot_be_named_relatively(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        write_catchability_history(
            _base(tmp_path),
            _factors(HISTORY),
            tmp_path / "history",
            n_year=5,
            relative_to=tmp_path / "elsewhere",
        )


def test_the_snippet_the_overrides_and_the_manifest_tell_the_same_story(tmp_path):
    h = _write(tmp_path)
    out = tmp_path / "history"
    snippet = [
        ln.split(";", 1)
        for ln in (out / "catchability_schedule.csv").read_text().splitlines()
        if ln and not ln.startswith("#")
    ]
    assert {k: v for k, v in snippet} == h.keys
    assert json.loads((out / "catchability_overrides.json").read_text()) == h.keys
    manifest = json.loads((out / "catchability_manifest.json").read_text())
    assert manifest["base_sha256"] == hashlib.sha256(BASE.encode()).hexdigest()
    assert manifest["n_year"] == 5
    assert manifest["factor_range"] == {"cod": [0.5, 1.0], "sprat": [1.0, 2.0]}
    assert [p["years"] for p in manifest["periods"]] == [[0, 1], [2, 3], [4, 4]]
    # the row sums a reader checks at a glance: a tenfold factor must be visible here
    assert manifest["periods"][2]["row_sum"]["sprat"] == pytest.approx(0.88)
    assert manifest["base_row_sum"]["cod"] == pytest.approx(0.4)


# --------------------------------------------------------------------------- what is refused


def test_a_species_that_is_not_in_the_matrix_is_refused(tmp_path):
    with pytest.raises(ValueError, match="herring"):
        _write(tmp_path, by_year=[{}, {"herring": 0.5}])


def test_a_factor_on_a_species_no_fleet_catches_is_refused(tmp_path):
    # the row is all zeros: scaling it would change nothing, and the history would look applied
    with pytest.raises(ValueError, match="perch"):
        _write(tmp_path, by_year=[{}, {"perch": 2.0}])


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_a_factor_must_be_a_finite_number_not_below_zero(tmp_path, bad):
    with pytest.raises(ValueError, match="cod"):
        _write(tmp_path, by_year=[{}, {"cod": bad}])


def test_the_table_must_cover_every_year_of_the_run(tmp_path):
    with pytest.raises(ValueError, match=r"\[3, 4\]"):
        write_catchability_history(
            _base(tmp_path), _factors(HISTORY[:3]), tmp_path / "history", n_year=5
        )


def test_years_the_run_does_not_have_are_refused(tmp_path):
    with pytest.raises(ValueError, match=r"\[5, 6\]"):
        write_catchability_history(
            _base(tmp_path), _factors(HISTORY + [{}, {}]), tmp_path / "history", n_year=5
        )


def test_a_matrix_that_is_not_comma_separated_is_refused(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text(BASE.replace(",", ";"))
    with pytest.raises(ValueError, match="comma"):
        write_catchability_history(path, _factors(HISTORY), tmp_path / "history", n_year=5)


def test_an_earlier_history_in_the_folder_is_not_mixed_with_a_new_one(tmp_path):
    # matrices of two generations side by side would look like one history
    _write(tmp_path)
    with pytest.raises(ValueError, match="already holds a history"):
        _write(tmp_path, by_year=[{}, {"cod": 0.5}])
    assert len(list((tmp_path / "history").glob("catchability_y*.csv"))) == 3  # untouched
    h = _write(tmp_path, by_year=[{}, {"cod": 0.5}], overwrite=True)
    assert sorted((tmp_path / "history").glob("catchability_y*.csv")) == sorted(h.files)


def test_a_history_that_fails_its_own_check_leaves_the_earlier_one_in_place(tmp_path, monkeypatch):
    # the check runs before anything in the folder is replaced: a failure must not cost the
    # history that was there
    import osmose.fishing_history as fh

    first = _write(tmp_path)
    before = {f.name: f.read_bytes() for f in (tmp_path / "history").iterdir()}

    def broken(*args, **kwargs):
        raise RuntimeError("did not read back")

    monkeypatch.setattr(fh, "_read_back", broken)
    with pytest.raises(RuntimeError, match="did not read back"):
        _write(tmp_path, by_year=[{}, {"cod": 0.5}], overwrite=True)
    after = {f.name: f.read_bytes() for f in (tmp_path / "history").iterdir()}
    assert after == before and len(first.files) == 3


def test_the_sidecars_are_made_before_the_folder_is_touched(tmp_path, monkeypatch):
    # everything that can fail is done first: a manifest that cannot be written must not leave
    # new matrices beside the earlier history's keys
    import osmose.fishing_history as fh

    _write(tmp_path)
    before = {f.name: f.read_bytes() for f in (tmp_path / "history").iterdir()}

    def broken(*args, **kwargs):
        raise TypeError("not JSON serializable")

    monkeypatch.setattr(fh.json, "dumps", broken)
    with pytest.raises(TypeError):
        _write(tmp_path, by_year=[{}, {"cod": 0.5}], overwrite=True)
    assert {f.name: f.read_bytes() for f in (tmp_path / "history").iterdir()} == before


def test_a_path_given_as_provenance_is_written_as_text(tmp_path):
    write_catchability_history(
        _base(tmp_path),
        _factors(HISTORY),
        tmp_path / "history",
        n_year=5,
        provenance={"rates_file": Path("rates.csv")},
    )
    manifest = json.loads((tmp_path / "history" / "catchability_manifest.json").read_text())
    assert manifest["provenance"]["rates_file"] == "rates.csv"


def test_scaled_cells_are_the_engines_reading_of_the_base_times_the_factor(tmp_path):
    # the engine reads the base matrix with pandas; a cell with many digits must be scaled from
    # that reading, so the written matrix is exactly what the check compares it with
    path = tmp_path / "q.csv"
    path.write_text(",trawl\ncod,0.00001234567890123456\nsprat,0.3\n")
    h = write_catchability_history(
        path, _factors([{}, {"cod": 0.5}]), tmp_path / "history", n_year=2
    )
    read = float(pd.read_csv(path, index_col=0).loc["cod", "trawl"])
    assert h.files[1].read_text().splitlines()[1] == f"cod,{read * 0.5!r}"


def test_a_refused_table_leaves_the_folder_as_it_was(tmp_path):
    with pytest.raises(ValueError):
        _write(tmp_path, by_year=[{}, {"perch": 2.0}])
    assert not (tmp_path / "history").exists()


# --------------------------------------------------------------------------- from rates by year


def _rates() -> pd.DataFrame:
    return pd.DataFrame(
        {"cod": [0.8, 0.6, 0.4, 0.2, 0.2]}, index=pd.Index(range(1974, 1979), name="year")
    )


def test_factors_are_rates_over_their_mean_in_the_reference_years():
    f = factors_from_rates(
        _rates(), reference=(1977, 1978), start_year=1974, n_year=5, before="hold", after="hold"
    )
    assert f.index.tolist() == [0, 1, 2, 3, 4]
    assert f["cod"].tolist() == pytest.approx([4.0, 3.0, 2.0, 1.0, 1.0])


def test_years_outside_the_series_follow_the_rule_given_for_each_side():
    kw = {"reference": (1977, 1978), "start_year": 1972, "n_year": 9}
    held = factors_from_rates(_rates(), before="hold", after="hold", **kw)
    assert held["cod"].tolist() == pytest.approx([4, 4, 4, 3, 2, 1, 1, 1, 1])
    base = factors_from_rates(_rates(), before="one", after="one", **kw)
    assert base["cod"].tolist() == pytest.approx([1, 1, 4, 3, 2, 1, 1, 1, 1])
    mixed = factors_from_rates(
        _rates().assign(cod=[0.8, 0.6, 0.4, 0.2, 0.1]), before="one", after="hold", **kw
    )
    assert mixed["cod"].iloc[-1] == mixed["cod"].iloc[-3] == pytest.approx(0.1 / 0.15)


def test_after_the_series_the_base_matrix_or_the_last_factor_as_asked():
    # a series that ends away from its reference level, so the two rules differ
    rates = pd.DataFrame({"cod": [0.2, 0.2, 0.6]}, index=pd.Index([1974, 1975, 1976], name="year"))
    kw = {"reference": (1974, 1975), "start_year": 1974, "n_year": 5, "before": "one"}
    assert factors_from_rates(rates, after="hold", **kw)["cod"].tolist() == pytest.approx(
        [1, 1, 3, 3, 3]
    )
    assert factors_from_rates(rates, after="one", **kw)["cod"].tolist() == pytest.approx(
        [1, 1, 3, 1, 1]
    )


def test_the_rule_for_years_outside_the_series_has_no_default():
    with pytest.raises(TypeError):
        factors_from_rates(_rates(), reference=(1977, 1978), start_year=1972, n_year=9)  # type: ignore[call-arg]


def test_a_species_without_a_rate_in_the_reference_years_is_refused():
    with pytest.raises(ValueError, match="reference"):
        factors_from_rates(
            _rates(), reference=(1990, 1995), start_year=1974, n_year=5, before="hold", after="hold"
        )


def test_a_reference_window_a_series_only_partly_covers_is_said_not_hidden():
    # cod's series ends in 1976: its level is the mean of 1975-76, not of the four years asked
    rates = pd.DataFrame(
        {"cod": [0.4, 0.2, 0.6, np.nan, np.nan], "sprat": [0.3, 0.3, 0.3, 0.3, 0.6]},
        index=pd.Index(range(1974, 1979), name="year"),
    )
    kw = {"reference": (1975, 1978), "start_year": 1974, "n_year": 5, "before": "one"}
    with pytest.warns(UserWarning, match=r"cod.*\[1975, 1976\]"):
        f = factors_from_rates(rates, after="hold", **kw)
    assert f["cod"].tolist() == pytest.approx([1.0, 0.5, 1.5, 1.5, 1.5])
    used = f.attrs["from_rates"]["reference_years_used"]
    assert used == {"cod": [1975, 1976], "sprat": [1975, 1976, 1977, 1978]}


def test_a_fully_covered_reference_window_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = factors_from_rates(
            _rates(), reference=(1977, 1978), start_year=1974, n_year=5, before="hold", after="hold"
        )
    assert f.attrs["from_rates"] == {
        "reference": [1977, 1978],
        "reference_years_used": {"cod": [1977, 1978]},
        "series_years": {"cod": [1974, 1978]},
        "start_year": 1974,
        "before": "hold",
        "after": "hold",
    }


def test_how_the_factors_were_made_is_kept_with_the_history(tmp_path):
    f = factors_from_rates(
        _rates(), reference=(1977, 1978), start_year=1974, n_year=5, before="hold", after="hold"
    )
    write_catchability_history(
        _base(tmp_path), f, tmp_path / "history", n_year=5, provenance={"rates_file": "r.csv"}
    )
    manifest = json.loads((tmp_path / "history" / "catchability_manifest.json").read_text())
    assert manifest["provenance"]["rates_file"] == "r.csv"
    assert manifest["provenance"]["from_rates"]["reference"] == [1977, 1978]
    assert manifest["provenance"]["from_rates"]["before"] == "hold"


def test_a_calendar_year_given_twice_is_refused():
    rates = pd.DataFrame({"cod": [0.2, 0.8, 0.4]}, index=pd.Index([1974, 1974, 1975], name="year"))
    with pytest.raises(ValueError, match="1974"):
        factors_from_rates(
            rates, reference=(1974, 1975), start_year=1974, n_year=2, before="one", after="one"
        )


@pytest.mark.parametrize("bad", [float("inf"), -0.1])
def test_a_rate_must_be_a_finite_number_not_below_zero(bad):
    # NaN means "no value that year"; an infinite or negative rate is a broken input, and an
    # infinite one in the reference years would turn every other year into a closure
    rates = pd.DataFrame({"cod": [0.2, bad]}, index=pd.Index([2000, 2001], name="year"))
    with pytest.raises(ValueError, match="cod"):
        factors_from_rates(
            rates, reference=(2000, 2001), start_year=2000, n_year=2, before="one", after="one"
        )


def test_a_year_that_is_not_whole_is_refused():
    rates = pd.DataFrame({"cod": [0.2, 0.4]}, index=pd.Index([1990.5, 1991.5], name="year"))
    with pytest.raises(ValueError, match="whole"):
        factors_from_rates(
            rates, reference=(1990, 1991), start_year=1990, n_year=2, before="one", after="one"
        )


def test_a_gap_inside_a_series_is_refused():
    rates = _rates()
    rates.loc[1976, "cod"] = np.nan
    with pytest.raises(ValueError, match="1976"):
        factors_from_rates(
            rates, reference=(1977, 1978), start_year=1974, n_year=5, before="hold", after="hold"
        )


def test_each_species_keeps_its_own_first_and_last_year():
    rates = pd.DataFrame(
        {"cod": [0.4, 0.2, np.nan], "sprat": [np.nan, 0.3, 0.6]},
        index=pd.Index([1974, 1975, 1976], name="year"),
    )
    f = factors_from_rates(
        rates, reference=(1975, 1975), start_year=1974, n_year=3, before="one", after="hold"
    )
    assert f["cod"].tolist() == pytest.approx([2.0, 1.0, 1.0])  # 1976 holds 1975
    assert f["sprat"].tolist() == pytest.approx([1.0, 1.0, 2.0])  # 1974 is before its series


# --------------------------------------------------------------------------- through the engine


def _eec_copy(tmp_path: Path) -> Path:
    work = tmp_path / "eec"
    shutil.copytree(EEC, work)
    return work


def _eec_history(tmp_path: Path, by_year: list[dict[str, float]], **kw) -> tuple[dict, object]:
    work = _eec_copy(tmp_path)
    h = write_catchability_history(
        work / "fishery-catchability.csv",
        _factors(by_year),
        work / "history",
        n_year=len(by_year),
        **kw,
    )
    cfg = OsmoseConfigReader().read(work / "eec_all-parameters.csv")
    cfg["simulation.time.nyear"] = str(len(by_year))
    cfg.update(h.keys)
    return cfg, h


def test_the_engine_fishes_each_year_with_the_base_matrix_times_that_years_factors(tmp_path):
    by_year = [{}, {"mackerel": 0.5}, {"mackerel": 0.5, "cod": 2.0}, {"cod": 0.25}]
    cfg, _ = _eec_history(tmp_path, by_year)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ec = EngineConfig.from_dict(cfg)
        plain = EngineConfig.from_dict(OsmoseConfigReader().read(EEC / "eec_all-parameters.csv"))
    model = ec.fishery_model
    assert model is not None and model.catchability_varies
    base = pd.read_csv(EEC / "fishery-catchability.csv", index_col=0).to_numpy(dtype=float)
    names = [n.strip() for n in ec.species_names[: ec.n_species]]
    assert plain.fishery_model is None  # the base config is the per-species path: base as read
    for year, factors in enumerate(by_year):
        got = model.catchability_at(year * ec.n_dt_per_year)
        for i, name in enumerate(names):
            if name in factors:
                np.testing.assert_allclose(got[i], base[i] * factors[name], rtol=1e-12, atol=0)
            else:
                np.testing.assert_array_equal(got[i], base[i])  # untouched rows: exactly


def test_the_snippet_in_the_config_folder_is_read_like_the_overrides(tmp_path):
    _, h = _eec_history(tmp_path, [{}, {"mackerel": 0.5}], relative_to=tmp_path / "eec")
    work = tmp_path / "eec"
    fishing = work / "eec_param-fishing.csv"
    single = "fisheries.catchability.file;fishery-catchability.csv"
    text = fishing.read_text()
    assert text.count(single) == 1
    # replaced, not appended: Java keeps the FIRST definition of a duplicated key
    fishing.write_text(
        text.replace(single, (work / "history/catchability_schedule.csv").read_text())
    )
    from_files = OsmoseConfigReader().read(work / "eec_all-parameters.csv")
    assert {k: from_files[k] for k in h.keys} == h.keys
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_files["simulation.time.nyear"] = "2"
        model = EngineConfig.from_dict(from_files).fishery_model
    assert model is not None and model.catchability_varies


def test_a_history_that_changes_nothing_is_the_plain_run(tmp_path):
    from osmose.engine import PythonEngine

    cfg, h = _eec_history(tmp_path, [{}, {}])
    assert len(h.files) == 1
    plain = OsmoseConfigReader().read(EEC / "eec_all-parameters.csv")
    plain["simulation.time.nyear"] = "2"
    frames = []
    for config in (plain, cfg):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = PythonEngine().run_in_memory(dict(config), seed=1)
        frames.append((res.biomass(), res.yield_biomass()))
    assert frames[0][1].select_dtypes("number").to_numpy().sum() > 0
    for a, b in zip(frames[0], frames[1], strict=True):
        pd.testing.assert_frame_equal(a, b, check_exact=True)


# --------------------------------------------------------------------------- the command line


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_catchability_history.py"), *args],
        capture_output=True,
        text=True,
        env=repo_env(),
    )


def test_the_script_builds_a_history_from_rates_by_calendar_year(tmp_path):
    base = _base(tmp_path)
    rates = tmp_path / "rates.csv"
    rates.write_text("year,cod\n1974,0.8\n1975,0.6\n1976,0.4\n1977,0.2\n1978,0.2\n")
    out = tmp_path / "history"
    run = _cli(
        "--catchability", str(base), "--rates", str(rates), "--reference", "1977", "1978",
        "--start-year", "1972", "--years", "9", "--before", "one", "--after", "hold",
        "--out", str(out),
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    keys = json.loads((out / "catchability_overrides.json").read_text())
    # 1972-73 base, 1974 x4, 1975 x3, 1976 x2, 1977-80 x1 (the base file again)
    assert keys[f"{P}.lastyear.cat0"] == "1" and keys[f"{P}.initialyear.cat4"] == "5"
    assert "cod" in run.stdout and "4" in run.stdout  # the factor range is printed
    assert (out / Path(keys[f"{P}.file.cat4"]).name).read_bytes() == base.read_bytes()


def test_the_script_takes_a_table_of_factors_by_model_year(tmp_path):
    base = _base(tmp_path)
    factors = tmp_path / "factors.csv"
    factors.write_text("year,cod,sprat\n0,1,1\n1,0.5,1\n2,0.5,2\n")
    out = tmp_path / "history"
    run = _cli(
        "--catchability", str(base), "--factors", str(factors), "--years", "3", "--out", str(out)
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    assert len(list(out.glob("catchability_y*.csv"))) == 3


def test_the_script_reads_a_factor_table_by_calendar_year_when_given_the_start_year(tmp_path):
    base = _base(tmp_path)
    factors = tmp_path / "factors.csv"
    factors.write_text("year,cod\n1990,1\n1991,1\n1992,0.5\n")
    out = tmp_path / "history"
    run = _cli(
        "--catchability", str(base), "--factors", str(factors), "--start-year", "1990",
        "--years", "3", "--out", str(out),
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    keys = json.loads((out / "catchability_overrides.json").read_text())
    assert keys[f"{P}.lastyear.cat0"] == "1" and keys[f"{P}.initialyear.cat1"] == "2"
    assert "1992-1992" in run.stdout  # the periods are also printed in calendar years


def test_the_script_matches_species_the_way_the_engine_does(tmp_path):
    # the engine matches a matrix row to a species ignoring case and blanks: so must the summary
    base = _base(tmp_path)
    factors = tmp_path / "factors.csv"
    factors.write_text("year, Sprat\n0,1\n1,0.5\n")
    out = tmp_path / "history"
    run = _cli(
        "--catchability", str(base), "--factors", str(factors), "--years", "2", "--out", str(out)
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    assert "0.44 -> 0.22 to 0.44" in run.stdout


def test_the_script_records_the_rates_file_and_the_reference_years_used(tmp_path):
    base = _base(tmp_path)
    rates = tmp_path / "rates.csv"
    rates.write_text("year,cod\n1974,0.8\n1975,0.6\n1976,0.4\n")
    out = tmp_path / "history"
    run = _cli(
        "--catchability", str(base), "--rates", str(rates), "--reference", "1975", "1980",
        "--start-year", "1974", "--years", "4", "--before", "one", "--after", "hold",
        "--out", str(out),
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    assert "[1975, 1976]" in run.stdout  # the reference years cod really has
    provenance = json.loads((out / "catchability_manifest.json").read_text())["provenance"]
    assert provenance["rates_sha256"] == hashlib.sha256(rates.read_bytes()).hexdigest()
    assert provenance["from_rates"]["reference_years_used"] == {"cod": [1975, 1976]}


def test_the_script_refuses_a_factor_table_whose_calendar_years_are_not_whole(tmp_path):
    base = _base(tmp_path)
    factors = tmp_path / "factors.csv"
    factors.write_text("year,cod\n1990.5,1\n1991.5,0.5\n")
    out = tmp_path / "history"
    run = _cli(
        "--catchability", str(base), "--factors", str(factors), "--start-year", "1990",
        "--years", "2", "--out", str(out),
    )  # fmt: skip
    assert run.returncode != 0 and "whole" in run.stderr
    assert not list(out.glob("*.csv"))


def test_the_script_says_what_is_wrong_and_writes_nothing(tmp_path):
    base = _base(tmp_path)
    factors = tmp_path / "factors.csv"
    factors.write_text("year,cod\n0,1\n1,0.5\n")
    out = tmp_path / "history"
    run = _cli(
        "--catchability", str(base), "--factors", str(factors), "--years", "3", "--out", str(out)
    )  # fmt: skip
    assert run.returncode != 0
    assert "[2]" in run.stderr
    assert not list(out.glob("*.csv"))
