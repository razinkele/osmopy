"""The baltic_lagoons_fine entry: a MAPS-ONLY model (data/baltic_lagoons_fine_maps, private data).

It is listed so that its grid and its maps can be looked at. It has not been validated by any run,
and it is served without its forcing files so that it cannot be run here: the app's validation lists those files as
not found, and the Run page refuses to start on any validation error.

The checks take the model folder as an argument, so each can be shown to fail on a broken copy.
"""

from __future__ import annotations

from pathlib import Path

NAME = "baltic_lagoons_fine"
D = Path(__file__).resolve().parents[1] / "data" / "baltic_lagoons_fine_maps"
MASTER = "baltic_all-parameters.csv"


def read(folder: Path) -> dict[str, str]:
    from osmose.config.reader import OsmoseConfigReader

    return dict(OsmoseConfigReader().read(folder / MASTER))


def validation_errors(folder: Path) -> list[str]:
    from osmose.config.validator import summarize_config_validation
    from osmose.schema import build_registry

    errors, _warnings = summarize_config_validation(read(folder), build_registry(), folder)
    return errors


def inputs_named_outside(folder: Path) -> list[str]:
    """Every value naming a .nc or .csv file by an absolute path, or by one that leaves ``folder``.
    A file that is absent is not counted here: the forcing files are absent on purpose."""
    root = folder.resolve()
    bad = []
    for k, v in read(folder).items():
        if k.startswith("_"):
            continue
        for part in str(v).split(";"):
            part = part.strip()
            if part.endswith((".nc", ".csv")):
                p = Path(part)
                if p.is_absolute() or not (folder / p).resolve().is_relative_to(root):
                    bad.append(f"{k} = {part}")
    return bad


def test_listed_as_maps_only_with_details():
    from osmose.demo import DEMO_DATA_DIR, DEMO_INFO, MAPS_ONLY_DEMOS, demo_details, list_demos

    assert NAME in list_demos()
    assert NAME in MAPS_ONLY_DEMOS
    assert "maps only" in DEMO_INFO[NAME]["title"]
    assert "cannot be run" in DEMO_INFO[NAME]["summary"]
    assert "not been validated" in DEMO_INFO[NAME]["summary"]
    assert DEMO_DATA_DIR[NAME] == D.name
    md = demo_details(NAME)
    for h in ("### Overview", "### Data and parameter provenance"):
        assert h in md
    assert "Maps only" in md and "not been validated" in md


def test_no_input_is_named_outside_the_folder():
    assert inputs_named_outside(D) == []
    assert not [f.name for f in D.rglob("*.csv") if "/home/" in f.read_text()]


def test_the_validation_fails_and_only_on_the_absent_forcing_files():
    errors = validation_errors(D)
    assert errors, "a maps-only model must fail the validation, or the Run page would start it"
    assert all(e.startswith("File not found for 'species.file.sp") for e in errors), errors


def test_the_run_page_refuses_it():
    from ui.pages.run_helpers import validation_log

    errors = validation_errors(D)
    lines, status = validation_log(errors, [])
    assert status == f"Validation failed: {len(errors)} error(s)"
    assert "run blocked" in lines[0]


def test_no_forcing_file_is_in_the_folder():
    """The forcing files are what a run needs. Nothing in a maps-only folder is that large."""
    assert max(f.stat().st_size for f in D.rglob("*") if f.is_file()) < 1_000_000


def test_the_grid_file_has_the_configured_size():
    import xarray as xr

    cfg = read(D)
    with xr.open_dataset(D / cfg["grid.netcdf.file"]) as g:
        shape = g[cfg["grid.var.mask"]].shape
    assert shape == (int(cfg["grid.nlat"]), int(cfg["grid.nlon"]))
