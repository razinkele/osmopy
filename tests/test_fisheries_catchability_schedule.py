"""Catchability matrices that change by year and season (Java ``AccessibilityManager``).

Java reads the species x fishery catchability through ``AccessibilityManager("fisheries.catchability",
"cat")``: one matrix from ``fisheries.catchability.file``, or, when that key is unset, several
(``fisheries.catchability.file.cat<i>``), each in force on ``.steps.cat<i>`` (default every step of
the year) of ``.years.cat<i>`` or ``.initialYear/.lastYear.cat<i>`` (default every year). The gears
get the matrix of the current step at the start of every step. This is how a species' fishing
history is given on a model whose fleets catch several species.

Covered: which matrix is in force at each step; the rates and the catch follow it from the exact
step; a schedule of one matrix is the single-file config; the engines that do not implement it
refuse or stage it.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from osmose.config.reader import OsmoseConfigReader
from osmose.engine.config import EngineConfig
from osmose.engine.fisheries import (
    NO_MAP,
    FisheryModel,
    catchability_schedule,
    is_mixed_fleet,
    per_fishery_rates,
)
from osmose.engine.processes.mortality import _lookup_spatial_factors

ROOT = Path(__file__).resolve().parent.parent
EEC = ROOT / "data" / "eec_full"
NDT, NSUB = 4, 10
P = "fisheries.catchability"


# --------------------------------------------------------------------------- which matrix, when


def _sched(cfg: dict[str, str], n_year: int = 4):
    return catchability_schedule(cfg, NDT, n_year * NDT)


def test_single_file_is_in_force_at_every_step():
    s = _sched({f"{P}.file": "q.csv"})
    assert s.files == ["q.csv"]
    assert s.index.tolist() == [0] * 16


def test_no_catchability_key_gives_no_schedule():
    assert _sched({"simulation.nfisheries": "2"}) is None


@pytest.mark.parametrize("unset", [None, "", "null", "NULL"])
def test_matrices_switch_by_year_when_the_single_file_is_unset(unset):
    # Java Configuration.isNull: a missing key, an empty value and "null" are all unset
    cfg = {
        f"{P}.file.cat0": "a.csv",
        f"{P}.lastyear.cat0": "1",
        f"{P}.file.cat1": "b.csv",
        f"{P}.initialyear.cat1": "2",
    }
    if unset is not None:
        cfg[f"{P}.file"] = unset
    s = _sched(cfg)
    assert s.files == ["a.csv", "b.csv"]
    assert s.index.tolist() == [0] * 8 + [1] * 8


def test_years_list_takes_precedence_over_the_year_range():
    cfg = {
        f"{P}.file.cat0": "a.csv",
        f"{P}.years.cat0": "0;2",
        f"{P}.initialyear.cat0": "3",  # ignored: years is set (YearParameters)
        f"{P}.file.cat1": "b.csv",
        f"{P}.years.cat1": "1;3;7",  # year 7 is past the run and dropped
    }
    assert _sched(cfg).index.tolist() == [0] * 4 + [1] * 4 + [0] * 4 + [1] * 4


def test_steps_switch_the_matrix_within_the_year():
    cfg = {
        f"{P}.file.cat0": "a.csv",
        f"{P}.steps.cat0": "0;1",
        f"{P}.file.cat1": "b.csv",
        f"{P}.steps.cat1": "2;3;9",  # step 9 is past the year and dropped
    }
    assert _sched(cfg, n_year=2).index.tolist() == [0, 0, 1, 1] * 2


def test_the_single_file_wins_over_a_schedule_and_says_so():
    # Java reads .file first and never looks at .cat*; a silently ignored schedule is a trap
    cfg = {f"{P}.file": "q.csv", f"{P}.file.cat0": "a.csv"}
    with pytest.warns(UserWarning, match=r"fisheries\.catchability\.file\.cat"):
        s = _sched(cfg)
    assert s.files == ["q.csv"]


def test_a_step_no_matrix_covers_is_an_error():
    cfg = {f"{P}.file.cat0": "a.csv", f"{P}.lastyear.cat0": "1"}
    with pytest.raises(ValueError, match=r"year 2 .*step 0"):
        _sched(cfg)


def test_two_matrices_on_one_step_are_refused():
    # Java lets the later-read key win, in the order of a HashMap: not a defined result
    cfg = {f"{P}.file.cat0": "a.csv", f"{P}.file.cat1": "b.csv", f"{P}.years.cat1": "2;3"}
    with pytest.raises(ValueError, match=r"cat0.*cat1|cat1.*cat0"):
        _sched(cfg)


def test_the_same_file_twice_is_one_matrix():
    cfg = {
        f"{P}.file.cat0": "a.csv",
        f"{P}.years.cat0": "0;1;2",
        f"{P}.file.cat5": "a.csv",
        f"{P}.years.cat5": "2;3",  # overlaps cat0 on year 2 with the same file: no conflict
    }
    s = _sched(cfg)
    assert s.files == ["a.csv"]
    assert s.index.tolist() == [0] * 16


def test_keys_set_in_code_are_read_whatever_their_case():
    # Java lowercases every key it reads. The config reader does too, but an override put
    # straight into the dict (a script's --set, a test) keeps the case it was typed in, and a
    # camelCase year key that matched nothing would leave both matrices on every year.
    cfg = {
        f"{P}.file": "null",
        f"{P}.file.cat0": "a.csv",
        f"{P}.lastYear.cat0": "1",
        f"{P}.File.Cat1": "b.csv",
        f"{P}.initialYear.cat1": "2",
    }
    s = _sched(cfg)
    assert s.files == ["a.csv", "b.csv"]
    assert s.index.tolist() == [0] * 8 + [1] * 8


def test_a_matrix_index_must_be_a_number():
    with pytest.raises(ValueError, match="catx"):
        _sched({f"{P}.file.catx": "a.csv"})


def test_a_negative_year_is_an_error():
    cfg = {f"{P}.file.cat0": "a.csv", f"{P}.years.cat0": "-1;0;1;2;3"}
    with pytest.raises(ValueError, match="-1"):
        _sched(cfg)


# --------------------------------------------------------------------------- rates follow it


def _model(**over) -> FisheryModel:
    base = {
        "names": ["a", "b"],
        "rate": np.array([1.2, 0.6]),
        "sel_type": np.array([-1, -1], dtype=np.int32),  # length knife-edge at 0: all fished
        "sel_a50": np.zeros(2),
        "sel_l50": np.zeros(2),
        "sel_slope": np.ones(2),
        "catchability": np.array([[1.0, 0.0]]),
        "discard": np.zeros((1, 2)),
        "season": None,
        "maps": [],
        "map_files": [],
        "map_index": np.full((2, 4 * NDT), NO_MAP, dtype=np.int32),
    }
    base.update(over)
    return FisheryModel(**base)


def _rate(model: FisheryModel, step: int) -> float:
    one = np.zeros(1, dtype=np.int32)
    total, _ = per_fishery_rates(
        model,
        one,
        np.full(1, 100, dtype=np.int32),
        np.full(1, 30.0),
        one,
        one,
        step,
        NDT,
        NSUB,
        _lookup_spatial_factors,
    )
    return float(total[0])


def _switching(second: list[list[float]], switch: int = 2 * NDT) -> FisheryModel:
    index = np.array([0] * switch + [1] * (4 * NDT - switch), dtype=np.int32)
    return _model(
        catchability_set=(np.array([[1.0, 0.0]]), np.array(second)), catchability_index=index
    )


def test_the_rate_uses_the_matrix_of_the_step_from_the_exact_step():
    model = _switching([[0.0, 0.0]])  # not caught from year 2
    assert _rate(model, 2 * NDT - 1) == pytest.approx(1.2 / (NDT * NSUB))
    assert _rate(model, 2 * NDT) == 0.0


def test_a_new_matrix_can_bring_in_another_fishery_and_scale_it():
    model = _switching([[0.5, 1.0]])
    assert _rate(model, 0) == pytest.approx(1.2 / (NDT * NSUB))
    assert _rate(model, 2 * NDT) == pytest.approx((0.5 * 1.2 + 0.6) / (NDT * NSUB))


def test_past_the_last_step_the_last_matrix_stays():
    assert _rate(_switching([[0.0, 0.0]]), 40 * NDT) == 0.0


def test_a_model_without_a_schedule_reads_its_one_matrix():
    model = _model()
    assert not model.catchability_varies
    assert _rate(model, 0) == _rate(model, 3 * NDT) == pytest.approx(1.2 / (NDT * NSUB))


def test_matrices_with_the_same_values_do_not_count_as_varying():
    assert not _switching([[1.0, 0.0]]).catchability_varies
    assert _switching([[0.9, 0.0]]).catchability_varies


# --------------------------------------------------------------------------- the engine config


def _eec() -> dict[str, str]:
    return OsmoseConfigReader().read(EEC / "eec_all-parameters.csv")


def _matrix(species_scale: dict[str, float] | None = None) -> pd.DataFrame:
    """EEC's catchability, with some species' rows scaled (row labels trimmed)."""
    df = pd.read_csv(EEC / "fishery-catchability.csv", index_col=0).astype(float)
    df.index = [str(i).strip() for i in df.index]
    for name, scale in (species_scale or {}).items():
        assert name in df.index, name
        df.loc[name] *= scale
    return df


_SINGLE = "fisheries.catchability.file;fishery-catchability.csv"


def _with_schedule(tmp_path: Path, lines: list[str]) -> dict[str, str]:
    """A copy of the EEC config whose single catchability line is replaced by ``lines``, read
    back from its files: the reader lowercases keys, so the camelCase keys in ``lines`` reach
    the engine as a real config's would. Matrix files named in ``lines`` are relative to the
    copy, where :func:`_write_matrix` puts them."""
    work = _work(tmp_path)
    fishing = work / "eec_param-fishing.csv"
    text = fishing.read_text()
    assert text.count(_SINGLE) == 1
    fishing.write_text(text.replace(_SINGLE, "\n".join(lines)))
    return OsmoseConfigReader().read(work / "eec_all-parameters.csv")


def _work(tmp_path: Path) -> Path:
    work = tmp_path / "eec"
    if not work.exists():
        shutil.copytree(EEC, work)
    return work


def _write_matrix(tmp_path: Path, name: str, matrix: pd.DataFrame) -> str:
    matrix.to_csv(_work(tmp_path) / name)
    return name


def _history(
    tmp_path: Path, species: str, scale: float, from_year: int, before: float = 1.0
) -> dict[str, str]:
    """EEC with ``species``' catchability times ``before`` until model year ``from_year`` and
    times ``scale`` from then on."""
    base = _write_matrix(tmp_path, "q_base.csv", _matrix({species: before}))
    changed = _write_matrix(tmp_path, "q_changed.csv", _matrix({species: scale}))
    return _with_schedule(
        tmp_path,
        [
            f"{P}.file;null",
            f"{P}.file.cat0;{base}",
            f"{P}.lastYear.cat0;{from_year - 1}",
            f"{P}.file.cat1;{changed}",
            f"{P}.initialYear.cat1;{from_year}",
        ],
    )


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    try:
        return bool(a == b)
    except ValueError:
        return False


_PER_CONFIG = {"raw_config"}  # holds the config's own keys and folder, which do differ


def _differing_fields(a: EngineConfig, b: EngineConfig) -> list[str]:
    return [
        f.name
        for f in dataclasses.fields(a)
        if f.name not in _PER_CONFIG and not _same(getattr(a, f.name), getattr(b, f.name))
    ]


def test_a_schedule_of_one_matrix_is_the_single_file_config(tmp_path):
    plain = _eec()
    scheduled = _with_schedule(
        tmp_path, [f"{P}.file;null", f"{P}.file.cat0;fishery-catchability.csv"]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = EngineConfig.from_dict(plain), EngineConfig.from_dict(scheduled)
    assert b.fishery_model is None  # still species-reducible: the per-species path
    assert a.fishing_rate.sum() > 0
    assert _differing_fields(a, b) == []


def test_a_history_takes_the_per_fishery_path_with_both_matrices(tmp_path):
    cfg = _history(tmp_path, "mackerel", 0.0, from_year=1)
    cfg["simulation.time.nyear"] = "3"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ec = EngineConfig.from_dict(cfg)
    m = ec.fishery_model
    assert isinstance(m, FisheryModel) and m.catchability_varies
    ndt = ec.n_dt_per_year
    sp = ec.species_names.index("mackerel")
    assert m.catchability_at(ndt - 1)[sp].sum() == 1.0
    assert m.catchability_at(ndt)[sp].sum() == 0.0
    assert m.catchability_at(3 * ndt - 1)[sp].sum() == 0.0
    np.testing.assert_array_equal(m.catchability, m.catchability_at(0))  # step 0, for readers
    other = [i for i in range(ec.n_species) if i != sp]
    np.testing.assert_array_equal(m.catchability_at(0)[other], m.catchability_at(ndt)[other])


def test_scheduled_matrices_must_list_the_same_fisheries_in_the_same_order(tmp_path):
    # this reader takes a matrix's fishery columns by position, Java by name: a second file with
    # its columns in another order would fish differently in the two engines, without a word
    swapped = _matrix()
    cols = list(swapped.columns)
    swapped = swapped[[cols[1], cols[0], *cols[2:]]]
    base = _write_matrix(tmp_path, "q_base.csv", _matrix())
    other = _write_matrix(tmp_path, "q_swapped.csv", swapped)
    cfg = _with_schedule(
        tmp_path,
        [
            f"{P}.file;null",
            f"{P}.file.cat0;{base}",
            f"{P}.lastYear.cat0;0",
            f"{P}.file.cat1;{other}",
            f"{P}.initialYear.cat1;1",
        ],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="same fisheries in the same order"):
            EngineConfig.from_dict(cfg)


def test_a_species_fished_only_later_is_a_fished_species_to_the_per_species_arrays(tmp_path):
    # those arrays are not what fishes on this path, but capability checks and warnings read
    # them: a species no fleet catches at first is still a fished species
    cfg = _history(tmp_path, "mackerel", 1.0, from_year=1, before=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ec = EngineConfig.from_dict(cfg)
        plain = EngineConfig.from_dict(_eec())
    sp = ec.species_names.index("mackerel")
    assert ec.fishery_model.catchability[sp].sum() == 0.0  # the matrix of step 0
    assert ec.fishing_rate[sp] == plain.fishing_rate[sp] > 0
    assert ec.fishing_selectivity_type[sp] == plain.fishing_selectivity_type[sp]


def test_a_matrix_that_starts_after_the_run_ends_changes_nothing(tmp_path):
    # A one-year run of a config whose second matrix starts in year 1 and moves mackerel to
    # another fleet. That matrix is never in force, so the run is the single-file run: the same
    # per-species path with the same rates. (Taking the per-species arrays from every NAMED
    # matrix gave mackerel the other fleet's rate here.)
    moved = _matrix()
    own = moved.columns[int(np.flatnonzero(moved.loc["mackerel"].to_numpy() > 0)[0])]
    other = moved.columns[0] if moved.columns[0] != own else moved.columns[1]
    moved.loc["mackerel", own], moved.loc["mackerel", other] = 0.0, 1.0
    base = _write_matrix(tmp_path, "q_base.csv", _matrix())
    later = _write_matrix(tmp_path, "q_later.csv", moved)
    cfg = _with_schedule(
        tmp_path,
        [
            f"{P}.file;null",
            f"{P}.file.cat0;{base}",
            f"{P}.lastYear.cat0;0",
            f"{P}.file.cat1;{later}",
            f"{P}.initialYear.cat1;1",
        ],
    )
    plain = _eec()
    cfg["simulation.time.nyear"] = plain["simulation.time.nyear"] = "1"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = EngineConfig.from_dict(plain), EngineConfig.from_dict(cfg)
    assert b.fishery_model is None
    sp = a.species_names.index("mackerel")
    assert b.fishing_rate[sp] == a.fishing_rate[sp] > 0
    assert _differing_fields(a, b) == []


def test_the_same_numbers_under_other_species_is_a_changed_matrix(tmp_path):
    # two matrices whose arrays are equal but whose rows name the species the other way round:
    # each species changes fleet, so a tool that reads a fleet's rate as one species' F must refuse
    work = _work(tmp_path)
    (work / "a.csv").write_text(",trawl,nets\ncod,1,0\nsprat,0,1\n")
    (work / "b.csv").write_text(",trawl,nets\nsprat,1,0\ncod,0,1\n")
    cfg = {
        "simulation.nfisheries": "2",
        "_osmose.config.dir": str(work),
        f"{P}.file.cat0": "a.csv",
        f"{P}.lastyear.cat0": "0",
        f"{P}.file.cat1": "b.csv",
        f"{P}.initialyear.cat1": "1",
    }
    assert is_mixed_fleet(cfg)
    same = dict(cfg)
    (work / "c.csv").write_text(",trawl,nets\nsprat,0,1\ncod,1,0\n")  # a.csv, rows reordered
    same[f"{P}.file.cat1"] = "c.csv"
    assert not is_mixed_fleet(same)


def test_a_config_without_fisheries_does_not_read_its_catchability_matrices():
    # with simulation.nfisheries = 0 nothing fishes by fleet, so matrices left in the config
    # (here a schedule that does not even cover the run) must not stop the load
    from osmose.engine.config import _load_fishing_seasonality

    cfg = {
        "simulation.nfisheries": "0",
        "simulation.time.ndtperyear": "4",
        "simulation.time.nyear": "3",
        f"{P}.file.cat0": "does_not_exist.csv",
        f"{P}.lastyear.cat0": "0",
    }
    assert _load_fishing_seasonality(cfg, 1, 4, ["cod"]) is None
    with pytest.raises(ValueError, match="no matrix is in force"):  # it does matter with fleets
        _load_fishing_seasonality({**cfg, "simulation.nfisheries": "1"}, 1, 4, ["cod"])


def test_a_rate_by_year_file_on_a_fleet_model_points_to_the_schedule(tmp_path):
    cfg = _history(tmp_path, "mackerel", 0.5, from_year=1)
    cfg["simulation.time.nyear"] = "2"
    (_work(tmp_path) / "f_by_year.csv").write_text("0.1\n0.2\n")
    cfg["mortality.fishing.rate.byyear.file.sp0"] = "f_by_year.csv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=r"fisheries\.catchability\.file\.cat"):
            EngineConfig.from_dict(cfg)


def test_a_schedule_counts_as_mixed_fleets_for_the_one_species_tools(tmp_path):
    # tools that read a fleet's base rate as one species' F must refuse a varying catchability
    assert is_mixed_fleet(_history(tmp_path, "mackerel", 0.5, from_year=1))
    assert not is_mixed_fleet(_eec())


def test_the_catchability_scaling_tool_refuses_a_schedule(tmp_path):
    # it writes its scaled matrix to fisheries.catchability.file, and that key, once set,
    # replaces every scheduled matrix: the history would be gone without a word
    from osmose.calibration.species_scale import make_species_evaluator

    cfg = _history(tmp_path, "mackerel", 0.5, from_year=1)
    with pytest.raises(ValueError, match=r"fisheries\.catchability\.file\.cat"):
        make_species_evaluator(cfg, _matrix(), "mackerel", lambda r: 0.0, None, [1])


# --------------------------------------------------------------------------- the simulation


def _run(cfg: dict[str, str], n_year: int = 2) -> pd.DataFrame:
    from osmose.engine import PythonEngine

    cfg = dict(cfg)
    cfg["simulation.time.nyear"] = str(n_year)
    cfg["output.recordfrequency.ndt"] = "1"  # the catch of every step
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = PythonEngine().run_in_memory(cfg, seed=1)
    return res.yield_biomass().select_dtypes("number").drop(columns="Time").reset_index(drop=True)


def test_catch_stops_at_the_first_step_of_the_year_the_matrix_changes(tmp_path):
    ndt = 24
    plain = _run(_eec())
    closed = _run(_history(tmp_path, "mackerel", 0.0, from_year=1))
    # the fishery is real in both years of the unchanged run: the zeros below are not vacuous
    assert plain["mackerel"].iloc[ndt - 1] > 0 and plain["mackerel"].iloc[ndt:].min() > 0
    assert closed["mackerel"].iloc[ndt - 1] > 0  # last step of year 0: still fished
    assert (closed["mackerel"].iloc[ndt:] == 0.0).all()  # year 1: not one step of catch
    assert closed["horseMackerel"].iloc[ndt:].min() > 0  # the other fleets go on


def test_catch_starts_at_the_first_step_of_the_year_a_fishery_opens(tmp_path):
    ndt = 24
    opened = _run(_history(tmp_path, "mackerel", 1.0, from_year=1, before=0.0))
    assert (opened["mackerel"].iloc[:ndt] == 0.0).all()
    assert opened["mackerel"].iloc[ndt:].min() > 0
    assert opened["horseMackerel"].iloc[:ndt].sum() > 0


def _closed_season(tmp_path: Path, species: str) -> dict[str, str]:
    """EEC with ``species`` not caught in the second half of every year (steps 12-23)."""
    base = _write_matrix(tmp_path, "q_base.csv", _matrix())
    closed = _write_matrix(tmp_path, "q_closed.csv", _matrix({species: 0.0}))
    half = ";".join(str(i) for i in range(12))
    rest = ";".join(str(i) for i in range(12, 24))
    return _with_schedule(
        tmp_path,
        [
            f"{P}.file;null",
            f"{P}.file.cat0;{base}",
            f"{P}.steps.cat0;{half}",
            f"{P}.file.cat1;{closed}",
            f"{P}.steps.cat1;{rest}",
        ],
    )


def _assert_closed_second_half(catch: pd.DataFrame, species: str, other: str) -> None:
    ndt = 24
    step = catch.index.to_numpy() % ndt
    year1 = catch.index.to_numpy() >= ndt
    assert (catch[species][step >= 12] == 0.0).all()
    assert catch[species][(step < 12) & year1].min() > 0  # reopened at step 0 of year 1
    # the other fleets fish through the closed season (a sum: some have a closed step of their
    # own, which both engines show)
    assert catch[other][(step >= 12) & year1].sum() > 0


def test_a_closed_season_stops_the_catch_on_its_steps_every_year(tmp_path):
    _assert_closed_second_half(_run(_closed_season(tmp_path, "mackerel")), "mackerel", "squids")


def test_switching_to_a_matrix_with_the_same_values_changes_nothing(tmp_path):
    # a sham: the per-fishery path with a switch between two files that hold the same numbers
    # must give the catch of the same model without a schedule, bit for bit
    mixed = _matrix()
    mixed.loc["mackerel", mixed.columns[0]] = 0.5  # a second fishery on mackerel: not reducible
    one = _write_matrix(tmp_path, "q_one.csv", mixed)
    two = _write_matrix(tmp_path, "q_two.csv", mixed)
    single = _with_schedule(tmp_path / "single", [f"{P}.file;{one}"])
    _write_matrix(tmp_path / "single", one, mixed)
    sham = _with_schedule(
        tmp_path,
        [
            f"{P}.file;null",
            f"{P}.file.cat0;{one}",
            f"{P}.lastYear.cat0;0",
            f"{P}.file.cat1;{two}",
            f"{P}.initialYear.cat1;1",
        ],
    )
    a, b = _run(single), _run(sham)
    assert a["mackerel"].iloc[24:].min() > 0
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_halving_a_catchability_from_a_year_lowers_the_catch_from_that_year(tmp_path):
    ndt = 24
    plain = _run(_eec())
    halved = _run(_history(tmp_path, "mackerel", 0.5, from_year=1))
    # year 0 is the same run: nothing differs before the switch
    pd.testing.assert_frame_equal(plain.iloc[:ndt], halved.iloc[:ndt], check_exact=True)
    first = halved["mackerel"].iloc[ndt] / plain["mackerel"].iloc[ndt]
    assert 0.45 < first < 0.56  # half the rate on the same fish: about half the catch


# --------------------------------------------------------------------------- the other engines


def test_the_csharp_engine_refuses_a_varying_catchability(tmp_path):
    from osmose.engine_cs.capabilities import csharp_engine_block_reason, required_features

    cfg = _history(tmp_path, "mackerel", 0.5, from_year=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ec = EngineConfig.from_dict(cfg)
        assert "catchability_schedule" in required_features(ec, cfg)
        reason = csharp_engine_block_reason(cfg)
    assert reason is not None and "catchability_schedule" in reason


def test_the_csharp_engine_runs_a_schedule_of_one_matrix(tmp_path):
    from osmose.engine_cs.capabilities import csharp_engine_block_reason, required_features

    cfg = _with_schedule(tmp_path, [f"{P}.file;null", f"{P}.file.cat0;fishery-catchability.csv"])
    plain = _eec()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ec = EngineConfig.from_dict(cfg)
        assert "catchability_schedule" not in required_features(ec, cfg)
        assert csharp_engine_block_reason(cfg) == csharp_engine_block_reason(plain)


def test_java_staging_reconciles_every_scheduled_matrix(tmp_path):
    """The staged matrices get Java's names and a row per species, like the single file: an
    unreconciled matrix keeps `cod_west`-style labels Java cannot resolve."""
    from osmose.java_config_reconcile import reconcile_config_for_java

    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "predation-accessibility.csv").write_text(
        ";cod_west;sprat\ncod_west;0;0\nsprat;0.5;0\n"
    )
    (stage / "q0.csv").write_text(",trawl_a,nets\ncod_west,1,0\nsprat,0,1\n")
    (stage / "q1.csv").write_text(",trawl_a,nets\nsprat,0,0.5\n")  # no cod row at all
    (stage / "osm_all-parameters.csv").write_text(
        "predation.accessibility.file ; predation-accessibility.csv\n"
        "fisheries.catchability.file.cat0 ; q0.csv\n"
        "fisheries.catchability.lastYear.cat0 ; 0\n"
        "fisheries.catchability.file.cat1 ; q1.csv\n"
        "fisheries.catchability.initialYear.cat1 ; 1\n"
    )
    summary = reconcile_config_for_java(stage)
    assert summary["catchability"] == 2
    assert (stage / "q0.csv").read_text().splitlines() == [
        ",trawla,nets",
        "codwest,1,0",
        "sprat,0,1",
    ]
    assert (stage / "q1.csv").read_text().splitlines() == [
        ",trawla,nets",
        "codwest,0,0",
        "sprat,0,0.5",
    ]


def _stage_naming(tmp_path: Path, key: str, value: str) -> Path:
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "predation-accessibility.csv").write_text(
        ";cod_west;sprat\ncod_west;0;0\nsprat;0.5;0\n"
    )
    (stage / "osm_all-parameters.csv").write_text(
        f"predation.accessibility.file ; predation-accessibility.csv\n{key} ; {value}\n"
    )
    return stage


@pytest.mark.parametrize("key", ["fisheries.catchability.file.cat0", "fisheries.catchability.file"])
@pytest.mark.parametrize("how", ["absolute", "parent"])
def test_java_staging_never_rewrites_a_matrix_outside_the_staged_copy(tmp_path, key, how):
    """The reconcile rewrites matrices in place. A matrix named by an absolute path, or by one
    that climbs out of the stage, is the user's own file: it must be refused, not rewritten."""
    from osmose.java_config_reconcile import reconcile_config_for_java

    source = tmp_path / "my_matrix.csv"
    original = ",trawl_a,nets\ncod_west,1,0\nsprat,0,1\n"
    source.write_text(original)
    value = str(source) if how == "absolute" else "../my_matrix.csv"
    stage = _stage_naming(tmp_path, key, value)
    with pytest.raises(ValueError, match="outside the staged"):
        reconcile_config_for_java(stage)
    assert source.read_text() == original


_JAR = os.environ.get("OSMOSE_JAR")


needs_jar = pytest.mark.skipif(
    not _JAR,
    reason="set OSMOSE_JAR to a 4.4.x jar to check the year-indexed catchability against the "
    "Java engine itself (five 2-year EEC runs, about a minute); run it when the schedule "
    "resolution or the Java staging changes",
)


def _java(cfg: dict[str, str], work: Path) -> pd.DataFrame:
    cfg = dict(cfg)
    cfg["simulation.time.nyear"] = "2"
    cfg["output.recordfrequency.ndt"] = "1"
    return _run_java(cfg, work)


@needs_jar
def test_java_stops_the_catch_in_the_same_year(tmp_path):
    """The same closure on the Java engine, staged as the app stages it: mackerel is caught in
    year 0 and not in year 1, and the other fleets go on. Java's catch is its own stochastic
    run, so only the zeros and their timing are compared with the Python engine."""
    ndt = 24
    plain = _java(_eec(), tmp_path / "open")
    closed = _java(_history(tmp_path, "mackerel", 0.0, from_year=1), tmp_path / "closed")
    # Java catches mackerel in year 1 when nothing closes the fishery: the zeros are the matrix
    assert plain["mackerel"].iloc[ndt:].sum() > 0
    assert closed["mackerel"].iloc[:ndt].sum() > 0
    assert (closed["mackerel"].iloc[ndt:] == 0.0).all()
    assert closed["horseMackerel"].iloc[ndt:].sum() > 0


@needs_jar
def test_java_closes_the_same_steps_of_the_year(tmp_path):
    """``.steps.cat<i>``: the same closed half-year on the Java engine, step for step."""
    java = _java(_closed_season(tmp_path, "mackerel"), tmp_path / "java")
    _assert_closed_second_half(java, "mackerel", "squids")


@needs_jar
def test_java_ignores_the_schedule_when_the_single_file_is_set(tmp_path):
    """The rule behind the warning: with ``fisheries.catchability.file`` set, Java never reads
    the ``.cat`` keys, so the year-1 closure they describe does not happen. Python does the same
    and warns (test_the_single_file_wins_over_a_schedule_and_says_so)."""
    ndt = 24
    cfg = _history(tmp_path, "mackerel", 0.0, from_year=1)
    cfg[f"{P}.file"] = "fishery-catchability.csv"
    java = _java(cfg, tmp_path / "java")
    assert java["mackerel"].iloc[ndt:].sum() > 0
    with pytest.warns(UserWarning, match=r"fisheries\.catchability\.file\.cat"):
        EngineConfig.from_dict(cfg)
    assert _run(cfg)["mackerel"].iloc[ndt:].min() > 0


def _run_java(cfg: dict[str, str], work: Path) -> pd.DataFrame:
    import subprocess

    from osmose.java_config_reconcile import reconcile_config_for_java
    from osmose.java_staging import write_temp_config
    from osmose.results import OsmoseResults

    stage, out = work / "stage", work / "out"
    master = write_temp_config(
        cfg, stage, source_dir=Path(cfg["_osmose.config.dir"]), target_version="4.4.1"
    )
    reconcile_config_for_java(stage)
    run = subprocess.run(
        ["java", "-jar", str(_JAR), str(master), f"-Poutput.dir.path={out}"],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    y = OsmoseResults(out, strict=False).yield_biomass()
    return y.select_dtypes("number").drop(columns="Time").reset_index(drop=True)
