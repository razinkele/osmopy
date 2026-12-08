"""Forcing read by year: a file of k x ndtperyear frames is read as k years (frame = step mod
frames), as Java's ForcingFile does (record = (step / (ndt / nsteps.year)) % records) and as the
salinity gate field already is. One-year files are read exactly as before.

Two layers of test:

* the loaders (oxygen, temperature): which files are accepted, refused or warned about, and which
  frame a step reads;
* whole runs through the engine (public EEC configuration, two years, seed fixed): a two-year file
  whose second year differs must leave year 1 identical to the run with the one-year file and
  change year 2. This is what shows that every call site passes the absolute step; a loader test
  alone cannot, because a call site that passed the step within the year would read year 1 forever.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from osmose.config.reader import OsmoseConfigReader
from osmose.demo import osmose_demo
from osmose.engine import PythonEngine
from osmose.engine.simulate import _load_oxygen_data, _load_temperature_data

NDT = 24


def _marked(path: Path, n_frames: int, var: str, shape: tuple[int, int] = (2, 2)) -> Path:
    """Frame k holds the value k + 1 everywhere, so the frame read can be told from the value."""
    data = np.broadcast_to(np.arange(1.0, n_frames + 1.0)[:, None, None], (n_frames, *shape)).copy()
    xr.Dataset({var: (["time", "y", "x"], data)}).to_netcdf(path)
    return path


def _oxygen_cfg(path: Path, **extra: str) -> dict[str, str]:
    return {
        "oxygen.filename": str(path),
        "oxygen.varname": "o2b",
        "simulation.time.ndtperyear": str(NDT),
        **extra,
    }


def _temperature_cfg(path: Path, **extra: str) -> dict[str, str]:
    return {
        "temperature.filename": str(path),
        "temperature.varname": "o2b",
        "simulation.time.ndtperyear": str(NDT),
        **extra,
    }


LOADERS = {
    "oxygen": (_load_oxygen_data, _oxygen_cfg),
    "temperature": (_load_temperature_data, _temperature_cfg),
}


@pytest.mark.parametrize("which", list(LOADERS))
def test_one_year_file_reads_as_before(tmp_path, which):
    load, cfg = LOADERS[which]
    data = load(cfg(_marked(tmp_path / "f.nc", NDT, "o2b")), None)
    assert [data.get_value(s, 0, 0) for s in range(3 * NDT)] == [
        float(s % NDT + 1) for s in range(3 * NDT)
    ]


@pytest.mark.parametrize("which", list(LOADERS))
def test_two_year_file_is_read_by_year(tmp_path, which):
    load, cfg = LOADERS[which]
    data = load(
        cfg(_marked(tmp_path / "f.nc", 2 * NDT, "o2b"), **{"simulation.time.nyear": "2"}), None
    )
    assert [data.get_value(s, 0, 0) for s in range(2 * NDT)] == [
        float(s + 1) for s in range(2 * NDT)
    ]


@pytest.mark.parametrize("which", list(LOADERS))
@pytest.mark.parametrize("n_frames", [12, 36])
def test_frame_count_not_a_whole_number_of_years_is_refused(tmp_path, which, n_frames):
    load, cfg = LOADERS[which]
    with pytest.raises(ValueError, match=rf"{n_frames} frame.*ndtperyear={NDT}.*multiple"):
        load(cfg(_marked(tmp_path / "f.nc", n_frames, "o2b")), None)


@pytest.mark.parametrize("which", list(LOADERS))
def test_file_shorter_than_the_run_warns_once(tmp_path, which):
    load, cfg = LOADERS[which]
    with pytest.warns(UserWarning, match=r"2 years.*5-year run.*first year") as record:
        data = load(
            cfg(_marked(tmp_path / "f.nc", 2 * NDT, "o2b"), **{"simulation.time.nyear": "5"}), None
        )
    assert len([w for w in record if "first year" in str(w.message)]) == 1
    assert data.get_value(2 * NDT, 0, 0) == 1.0  # year 3 starts the file again, as in Java


@pytest.mark.parametrize("which", list(LOADERS))
def test_one_year_file_or_a_file_covering_the_run_does_not_warn(tmp_path, which):
    load, cfg = LOADERS[which]
    for n_frames, nyear in ((NDT, "5"), (2 * NDT, "2"), (3 * NDT, "2")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            load(
                cfg(
                    _marked(tmp_path / f"f{n_frames}.nc", n_frames, "o2b"),
                    **{"simulation.time.nyear": nyear},
                ),
                None,
            )


# ------------------------------------------------------------------ whole runs through the engine

RESOURCE = "Mesozoo"  # an EEC resource the fish feed on


def _eec(d: Path) -> dict[str, str]:
    raw = dict(OsmoseConfigReader().read(Path(osmose_demo("eec_full", d)["config_file"])))
    return raw | {"output.minimal.enabled": "true", "simulation.time.nyear": "2"}


def _years(raw: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    b = PythonEngine().run_in_memory(raw, seed=4).biomass().select_dtypes("number")
    assert len(b) == 2, b
    return b.drop(columns="Time").iloc[0].to_numpy(), b.drop(columns="Time").iloc[1].to_numpy()


def _write(path: Path, var: str, data: np.ndarray) -> Path:
    xr.Dataset({var: (["time", "y", "x"], data)}).to_netcdf(path)
    return path


def _assert_year_one_same_year_two_differs(one: dict[str, str], two: dict[str, str]) -> None:
    y1_one, y2_one = _years(one)
    y1_two, y2_two = _years(two)
    np.testing.assert_array_equal(y1_two, y1_one)  # year 1: the same frames, the same run
    assert not np.array_equal(y2_two, y2_one), "year 2 read the first year's frames again"


def test_two_year_oxygen_file_reaches_the_benthos_coupling_by_year(tmp_path):
    first = np.random.default_rng(3).uniform(0.0, 200.0, (NDT, 11, 15))
    one = _write(tmp_path / "o2_one.nc", "o2b", first)
    two = _write(
        tmp_path / "o2_two.nc", "o2b", np.concatenate([first, first * 0.1])
    )  # year 2 hypoxic
    base = _eec(tmp_path / "a") | {
        "ltl.oxygen.benthos.enabled": "true",
        "ltl.oxygen.benthos.rsc": RESOURCE,
        "oxygen.varname": "o2b",
    }
    _assert_year_one_same_year_two_differs(
        base | {"oxygen.filename": str(one)}, base | {"oxygen.filename": str(two)}
    )


def test_two_year_salinity_file_reaches_the_movement_gate_by_year(tmp_path):
    first = np.random.default_rng(5).uniform(2.0, 7.0, (NDT, 22, 45))
    one = _write(tmp_path / "s_one.nc", "so", first)
    two = _write(
        tmp_path / "s_two.nc", "so", np.concatenate([first, np.full_like(first, 3.2)])
    )  # year 2 nearly closed
    base = (
        _eec(tmp_path / "b")
        | {"movement.salinity.gate.enabled": "true", "movement.salinity.field.varname": "so"}
        | {f"movement.salinity.gate.species.enabled.sp{sp}": "true" for sp in range(14)}
    )
    _assert_year_one_same_year_two_differs(
        base | {"movement.salinity.field.file": str(one)},
        base | {"movement.salinity.field.file": str(two)},
    )


# ------------------------------------------------------------------ the C# engine's bundle


def _bundle(raw: dict[str, str]):
    from osmose.engine_cs.build import build_bundle

    config, grid, *_ = PythonEngine()._prepare_run(raw, 0)
    return config, build_bundle(config, raw, grid, seed=4, threads=1)


def test_csharp_bundle_carries_a_two_year_oxygen_file_by_year(tmp_path):
    data = np.random.default_rng(3).uniform(0.0, 200.0, (2 * NDT, 11, 15))
    raw = _eec(tmp_path) | {
        "ltl.oxygen.benthos.enabled": "true",
        "ltl.oxygen.benthos.rsc": RESOURCE,
        "oxygen.filename": str(_write(tmp_path / "o2.nc", "o2b", data)),
        "oxygen.varname": "o2b",
    }
    config, b = _bundle(raw)
    n_steps = int(config.n_steps)
    assert b.get("resources.oxygen.factor").shape[0] == 2 * NDT
    assert b.get("resources.oxygen.frame_by_step").tolist() == [
        s % (2 * NDT) for s in range(n_steps)
    ]


def test_csharp_bundle_carries_a_two_year_salinity_file_by_year(tmp_path):
    data = np.random.default_rng(5).uniform(2.0, 7.0, (2 * NDT, 22, 45))
    raw = (
        _eec(tmp_path)
        | {
            "movement.salinity.gate.enabled": "true",
            "movement.salinity.field.varname": "so",
            "movement.salinity.field.file": str(_write(tmp_path / "s.nc", "so", data)),
        }
        | {f"movement.salinity.gate.species.enabled.sp{sp}": "true" for sp in range(14)}
    )
    config, b = _bundle(raw)
    n_steps = int(config.n_steps)
    assert b.get("movement.salinity.weight").shape[0] == 2 * NDT
    assert b.get("movement.salinity.frame_by_step").tolist() == [
        s % (2 * NDT) for s in range(n_steps)
    ]
