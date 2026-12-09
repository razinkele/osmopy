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
@pytest.mark.parametrize("n_frames", [0, 12, 36])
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


# ------------------------------------------------------------------ plankton (LTL)
#
# The declared species.biomass.nsteps.year decides, as in Java: a file of k x declared frames
# (k >= 2) is k years, read by year. A file of the declared count, or any file when nothing is
# declared, is one year at the file's resolution, as before.

EEC_LTL = "eec_ltlbiomassTons.nc"


def _ltl_file(
    d: Path, src: Path, n_frames: int, marked: bool = True, second: float | None = None
) -> Path:
    """The EEC plankton file with ``n_frames`` frames: frame k holds k + 1 everywhere (``marked``),
    or the original 24 frames followed by the same scaled by ``second``."""
    with xr.open_dataset(src) as ds:
        ds = ds.load()
    tdim = next(
        d for d in ds.dims if d not in ("latitude", "longitude", "lat", "lon", "x", "y", "nx", "ny")
    )
    out = {}
    for v in ds.data_vars:
        if tdim not in ds[v].dims:
            continue
        arr = ds[v].values
        if marked:
            data = np.broadcast_to(
                np.arange(1.0, n_frames + 1.0)[:, None, None], (n_frames, *arr.shape[1:])
            ).copy()
        else:
            assert second is not None and n_frames == 2 * arr.shape[0]
            data = np.concatenate([arr, arr * second])
        out[v] = ([tdim, *ds[v].dims[1:]], data)
    path = d / f"ltl_{n_frames}_{'marked' if marked else second}.nc"
    xr.Dataset(out).to_netcdf(path)
    return path


def _resources(d: Path, n_frames: int, *, declared: str | None = "24", nyear: int = 2, **ltl):
    from osmose.engine.resources import ResourceState

    raw = _eec(d) | {"simulation.time.nyear": str(nyear)}
    src = Path(raw["_osmose.config.dir"]) / EEC_LTL
    f = _ltl_file(d, src, n_frames, **ltl)
    raw |= {k: str(f) for k in raw if k.startswith("species.file.sp") and raw[k] == EEC_LTL}
    raw.pop("species.biomass.nsteps.year", None)
    if declared is not None:
        raw["species.biomass.nsteps.year"] = declared
    config, grid, *_ = PythonEngine()._prepare_run(raw, 0)
    return raw, ResourceState(config=config.raw_config, grid=grid)


def test_ltl_one_year_file_reads_as_before(tmp_path):
    _, rs = _resources(tmp_path, NDT)
    assert [rs.forcing_index(s) for s in range(3 * NDT)] == [s % NDT for s in range(3 * NDT)]


def test_ltl_monthly_one_year_file_reads_as_before(tmp_path):
    _, rs = _resources(tmp_path, 12, declared="12")
    assert [rs.forcing_index(s) for s in range(2 * NDT)] == [(s % NDT) // 2 for s in range(2 * NDT)]


def test_ltl_two_year_file_with_its_steps_per_year_declared_is_read_by_year(tmp_path):
    _, rs = _resources(tmp_path, 2 * NDT, declared="24")
    assert [rs.forcing_index(s) for s in range(2 * NDT)] == list(range(2 * NDT))


def test_ltl_long_file_with_nothing_declared_is_one_finer_year_as_before(tmp_path):
    _, rs = _resources(tmp_path, 2 * NDT, declared=None)
    assert [rs.forcing_index(s) for s in range(2 * NDT)] == [2 * (s % NDT) for s in range(2 * NDT)]


def test_ltl_frame_count_disagreeing_with_the_declared_value_reads_as_before_and_warns(tmp_path):
    with pytest.warns(UserWarning, match=r"species.biomass.nsteps.year = 24.*30 frames.*one year"):
        _, rs = _resources(tmp_path, 30, declared="24")
    assert [rs.forcing_index(s) for s in range(NDT)] == [
        min(int(s * 30 / NDT), 29) for s in range(NDT)
    ]


def test_ltl_whole_years_at_a_step_ndtperyear_cannot_follow_read_as_before_and_say_why(tmp_path):
    # 20 frames are two years of 10 steps, but 10 does not divide 24: one year, as before
    with pytest.warns(
        UserWarning, match=r"20 frames are 2 years of 10 steps.*does not divide.*=24"
    ):
        _, rs = _resources(tmp_path, 20, declared="10")
    assert [rs.forcing_index(s) for s in range(NDT)] == [int(s * 20 / NDT) for s in range(NDT)]


@pytest.mark.parametrize("declared", ["0", "-24"])
def test_ltl_nonpositive_declaration_is_not_used_and_warns(tmp_path, declared):
    with pytest.warns(UserWarning, match=rf"nsteps.year = {declared} is not a positive"):
        _, rs = _resources(tmp_path, 2 * NDT, declared=declared)
    assert [rs.forcing_index(s) for s in range(NDT)] == [2 * s for s in range(NDT)]  # as before


def _legacy_ltl(d: Path, n_frames: int, declared: str | None):
    """The legacy ``ltl.*`` resource path: one resource, frame k holding k + 1 everywhere."""
    from osmose.engine.grid import Grid
    from osmose.engine.resources import ResourceState

    nc = d / f"legacy_{n_frames}.nc"
    xr.Dataset(
        {
            "Plankton": (
                ["time", "y", "x"],
                np.broadcast_to(
                    np.arange(1.0, n_frames + 1.0)[:, None, None], (n_frames, 3, 3)
                ).copy(),
            )
        }
    ).to_netcdf(nc)
    cfg = {
        "simulation.nresource": "1",
        "simulation.time.ndtperyear": str(NDT),
        "simulation.time.nyear": "2",
        "ltl.name.rsc0": "Plankton",
        "ltl.accessibility2fish.rsc0": "0.5",
        "ltl.netcdf.file": str(nc),
    }
    if declared is not None:
        cfg["species.biomass.nsteps.year"] = declared
    return ResourceState(config=cfg, grid=Grid.from_dimensions(ny=3, nx=3))


def test_ltl_legacy_keys_read_a_declared_two_year_file_by_year(tmp_path):
    rs = _legacy_ltl(tmp_path, 2 * NDT, "24")
    assert [rs.forcing_index(s) for s in range(2 * NDT)] == list(range(2 * NDT))
    rs.update(step=30)  # year 2, step 6: frame 30 holds 31, times accessibility 0.5
    np.testing.assert_allclose(rs.biomass[0, 0], 31.0 * 0.5)
    rs.close()
    rs = _legacy_ltl(tmp_path, 2 * NDT, None)  # nothing declared: one finer year, as before
    assert [rs.forcing_index(s) for s in range(NDT)] == [2 * s for s in range(NDT)]
    rs.close()


def test_ltl_two_year_file_in_a_longer_run_warns_once(tmp_path):
    with pytest.warns(UserWarning, match=r"2 years.*5-year run.*first year") as record:
        _, rs = _resources(tmp_path, 2 * NDT, declared="24", nyear=5)
    assert len([w for w in record if "first year" in str(w.message)]) == 1
    assert rs.forcing_index(2 * NDT) == 0


def test_two_year_plankton_file_reaches_the_fish_by_year(tmp_path):
    raw = _eec(tmp_path)
    src = Path(raw["_osmose.config.dir"]) / EEC_LTL
    one = _ltl_file(tmp_path, src, NDT * 2, marked=False, second=1.0)  # year 2 = year 1
    two = _ltl_file(tmp_path, src, NDT * 2, marked=False, second=0.3)  # year 2 much poorer
    keys = [k for k in raw if k.startswith("species.file.sp") and raw[k] == EEC_LTL]
    assert raw.get("species.biomass.nsteps.year") == "24"
    _assert_year_one_same_year_two_differs(
        raw | {k: str(one) for k in keys}, raw | {k: str(two) for k in keys}
    )


def test_csharp_bundle_carries_a_two_year_plankton_file_by_year(tmp_path):
    raw, _ = _resources(tmp_path, 2 * NDT, declared="24")
    config, b = _bundle(raw)
    fbs = b.get("resources.frame_by_step")
    assert b.get("resources.forcing").shape[1] == 2 * NDT
    assert fbs[:, 0].tolist() == [s % (2 * NDT) for s in range(int(config.n_steps))]


# ------------------------------------------------------------------ background species
# A background species' biomass file of k x its declared steps per year (k >= 2) is k years,
# read by year, as Java reads a background biomass series (ForcingTimeSeries, value i % have).
# Its declared steps per year are its own species.biomass.nsteps.year.spN, else the global
# simulation.nsteps.year, else ndtperyear. Any other file is one year, read as before.

EEC_BKG = "eec_backgroundspecies_biomass.nc"
EEC_BKG_VAR = "backgroundSpecies"
EEC_BKG_SP = 55


def _eec_bkg(d: Path) -> dict[str, str]:
    """The EEC configuration with its background species switched on (the master leaves its
    include commented out): the keys of eec_param-background.csv added to _eec's."""
    raw = _eec(d)
    path = Path(raw["_osmose.config.dir"]) / "eec_param-background.csv"
    bkg = {k: v for k, v in OsmoseConfigReader().read(path).items() if not k.startswith("_")}
    assert bkg[f"species.file.sp{EEC_BKG_SP}"].strip() == EEC_BKG
    return raw | bkg


def _bkg_file(d: Path, n_frames: int, *, second: float | None = None) -> Path:
    """The EEC background file with ``n_frames`` frames: frame k holds k + 1 everywhere, or (with
    ``second``) the original 24 frames followed by the same scaled by ``second``."""
    raw = _eec(d)
    with xr.open_dataset(Path(raw["_osmose.config.dir"]) / EEC_BKG) as ds:
        arr = ds[EEC_BKG_VAR].values.astype(np.float64)
    if second is None:
        data = np.broadcast_to(
            np.arange(1.0, n_frames + 1.0)[:, None, None], (n_frames, *arr.shape[1:])
        ).copy()
    else:
        assert n_frames == 2 * arr.shape[0]
        data = np.concatenate([arr, arr * second])
    path = d / f"bkg_{n_frames}_{second}.nc"
    xr.Dataset({EEC_BKG_VAR: (["time", "latitude", "longitude"], data)}).to_netcdf(path)
    return path


def _background(d: Path, n_frames: int, *, declared: str | None = None, nyear: int = 2):
    from osmose.engine.background import BackgroundState

    raw = _eec_bkg(d) | {
        "simulation.time.nyear": str(nyear),
        f"species.file.sp{EEC_BKG_SP}": str(_bkg_file(d, n_frames)),
    }
    raw.pop(f"species.biomass.nsteps.year.sp{EEC_BKG_SP}", None)
    assert "simulation.nsteps.year" not in raw  # so nothing declared means ndtperyear
    if declared is not None:
        raw[f"species.biomass.nsteps.year.sp{EEC_BKG_SP}"] = declared
    config, grid, *_ = PythonEngine()._prepare_run(raw, 0)
    return raw, BackgroundState(config=config.raw_config, grid=grid, engine_config=config)


def _old_rule(step: int, declared: int, n_frames: int) -> int:
    """The mapping before forcing by year: step within the year, at the declared resolution."""
    return min(int((step % NDT) * declared / NDT), n_frames - 1)


@pytest.mark.parametrize(
    ("n_frames", "declared"), [(NDT, None), (NDT, "24"), (12, "12"), (1, None), (12, None)]
)
def test_background_one_year_file_reads_as_before(tmp_path, n_frames, declared):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _, bs = _background(tmp_path, n_frames, declared=declared)
    assert not [w for w in record if "Background forcing" in str(w.message)]
    d = int(declared) if declared else NDT
    assert [bs.forcing_index(0, s) for s in range(3 * NDT)] == [
        _old_rule(s, d, n_frames) for s in range(3 * NDT)
    ]


@pytest.mark.parametrize("declared", [None, "24"])
def test_background_two_year_file_is_read_by_year(tmp_path, declared):
    _, bs = _background(tmp_path, 2 * NDT, declared=declared)
    assert [bs.forcing_index(0, s) for s in range(2 * NDT)] == list(range(2 * NDT))
    # and the schools carry that frame: frame k holds k + 1 in every cell, split 0.3 / 0.7
    schools = bs.get_schools(30)
    bkg = schools.species_id == bs._n_focal
    np.testing.assert_allclose(np.unique(schools.biomass[bkg]), [31.0 * 0.3, 31.0 * 0.7])


def test_background_file_of_three_years_at_twelve_steps_a_year_is_read_by_year(tmp_path):
    _, bs = _background(tmp_path, 36, declared="12", nyear=3)
    assert [bs.forcing_index(0, s) for s in range(3 * NDT)] == [s // 2 for s in range(3 * NDT)]


def test_background_frames_not_a_whole_number_of_years_read_as_before_and_warn(tmp_path):
    with pytest.warns(UserWarning, match=r"30 frames.*24 steps a year.*not a whole number"):
        _, bs = _background(tmp_path, 30, declared="24")
    assert [bs.forcing_index(0, s) for s in range(2 * NDT)] == [
        _old_rule(s, 24, 30) for s in range(2 * NDT)
    ]


def test_background_whole_years_at_a_step_ndtperyear_cannot_follow_say_why(tmp_path):
    with pytest.warns(UserWarning, match=r"20 frames, 2 years of 10 steps.*does not divide.*=24"):
        _, bs = _background(tmp_path, 20, declared="10")
    assert [bs.forcing_index(0, s) for s in range(2 * NDT)] == [
        _old_rule(s, 10, 20) for s in range(2 * NDT)
    ]


def test_background_two_year_file_in_a_longer_run_warns_once(tmp_path):
    with pytest.warns(UserWarning, match=r"2 years.*5-year run.*first year") as record:
        _, bs = _background(tmp_path, 2 * NDT, nyear=5)
    assert len([w for w in record if "first year" in str(w.message)]) == 1
    assert bs.forcing_index(0, 2 * NDT) == 0 and bs.forcing_index(0, 2 * NDT + 5) == 5


def test_two_year_background_file_reaches_the_fish_by_year(tmp_path):
    raw = _eec_bkg(tmp_path)
    key = f"species.file.sp{EEC_BKG_SP}"
    one = _bkg_file(tmp_path, 2 * NDT, second=1.0)  # year 2 = year 1
    two = _bkg_file(tmp_path, 2 * NDT, second=0.05)  # year 2: the background predator nearly gone
    _assert_year_one_same_year_two_differs(raw | {key: str(one)}, raw | {key: str(two)})


def test_two_year_background_file_with_two_equal_years_is_the_one_year_file(tmp_path):
    """The identity gate in miniature: a file that repeats its one year is the one-year file."""
    raw = _eec_bkg(tmp_path)
    key = f"species.file.sp{EEC_BKG_SP}"
    with xr.open_dataset(Path(raw["_osmose.config.dir"]) / EEC_BKG) as ds:
        arr = ds[EEC_BKG_VAR].values.astype(np.float64)
    one = _write(tmp_path / "bkg_one.nc", EEC_BKG_VAR, arr)
    two = _bkg_file(tmp_path, 2 * NDT, second=1.0)
    y1_one, y2_one = _years(raw | {key: str(one)})
    y1_two, y2_two = _years(raw | {key: str(two)})
    np.testing.assert_array_equal(y1_two, y1_one)
    np.testing.assert_array_equal(y2_two, y2_one)


def test_csharp_bundle_carries_a_two_year_background_file_by_year(tmp_path):
    raw, bs = _background(tmp_path, 2 * NDT)
    config, b = _bundle(raw)
    n_steps = int(config.n_steps)
    assert b.get("background.base").shape[0] == 2 * NDT  # EEC has one background species
    assert b.get("background.frame_by_step")[:, 0].tolist() == [
        s % (2 * NDT) for s in range(n_steps)
    ]
    assert [bs.forcing_index(0, s) for s in range(n_steps)] == [
        s % (2 * NDT) for s in range(n_steps)
    ]
