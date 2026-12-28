"""The baltic_lagoons_fine entry: a MAPS-ONLY model (data/baltic_lagoons_fine_maps, private data).

It is listed so that its grid and its maps can be looked at. It has not been validated by any run,
and it is served without its forcing files so that it cannot be run here: the run gate refuses a
config whose plankton or background files are not found, however the config was loaded (from the
list, or as a scenario saved from it), and so does every start on the Calibration page. While the
folder is known the app's validation lists those files as not found as well.

The checks take the model folder as an argument, so each can be shown to fail on a broken copy.
"""

from __future__ import annotations

from pathlib import Path

import pytest

NAME = "baltic_lagoons_fine"
D = Path(__file__).resolve().parents[1] / "data" / "baltic_lagoons_fine_maps"
MASTER = "baltic_all-parameters.csv"
LIMIT = 1_000_000
# The bottom salinity and oxygen fields: exempt from LIMIT, wherever the config puts them.
FIELD_KEYS = ("movement.salinity.field.file", "oxygen.filename")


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


def files_over_the_limit(folder: Path) -> list[str]:
    """Every file in ``folder`` of LIMIT bytes or more, as a path relative to it, except the
    files the config names under FIELD_KEYS. The exemption is by resolved path, not by name."""
    cfg = read(folder)
    fields = {(folder / cfg[k].strip()).resolve() for k in FIELD_KEYS if cfg.get(k, "").strip()}
    return sorted(
        f.relative_to(folder).as_posix()
        for f in folder.rglob("*")
        if f.is_file() and f.stat().st_size >= LIMIT and f.resolve() not in fields
    )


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


@pytest.mark.parametrize("known", ["folder", "config key", "neither"])
def test_the_run_gate_refuses_it_however_it_was_loaded(known):
    """The gate's own check, not the validation: a scenario saved from this model and loaded
    again has no folder, and the validation then skips the file references."""
    from ui.pages.run_helpers import run_block

    cfg = dict(read(D))
    if known == "neither":
        del cfg["_osmose.config.dir"]
    block = run_block(cfg, "python", "", "", source_dir=D if known == "folder" else None)
    assert block is not None
    assert block.status == "Run blocked: forcing files not found"
    assert "species.file.sp" in block.reason


def absent_forcing_files(folder: Path) -> list[tuple[str, str]]:
    """The forcing files the run gate judges for this model that are not in ``folder``."""
    from ui.pages.run_helpers import forcing_files

    return [
        (key, name) for key, name in forcing_files(read(folder)) if not (folder / name).exists()
    ]


def test_the_plankton_file_and_a_background_file_are_absent():
    """What keeps the model from running. (One small background file is kept in the folder.)"""
    cfg = read(D)
    kinds = [
        cfg[f"species.type.{key.rsplit('.', 1)[1]}"].strip().lower()
        for key, _ in absent_forcing_files(D)
    ]
    assert kinds.count("resource") == 1, f"the one plankton file must be judged and absent: {kinds}"
    assert "background" in kinds, kinds


def test_no_absent_forcing_file_is_found_under_another_models_name():
    """Without a folder the engine looks a file up by its name in every data folder. An absent
    file named like another model's would be found there, and the gate would not name it."""
    from ui.pages.run_helpers import forcing_block_reason

    cfg = dict(read(D))
    del cfg["_osmose.config.dir"]
    reason = forcing_block_reason(cfg)
    assert reason is not None
    for key, name in absent_forcing_files(D):
        assert f"{key} = {name}" in reason, f"{name} was found in another data folder"


def test_the_validation_refuses_it_too_while_the_folder_is_known():
    from ui.pages.run_helpers import validation_log

    errors = validation_errors(D)
    lines, status = validation_log(errors, [])
    assert status == f"Validation failed: {len(errors)} error(s)"
    assert "run blocked" in lines[0]


def test_no_forcing_file_is_in_the_folder():
    """The plankton and background forcing files are what a run needs, and they are large. No
    other file in a maps-only folder is 1 MB or more, except the bottom salinity and oxygen fields
    the config reads: those hold a value for every cell of the grid."""
    assert files_over_the_limit(D) == []


def _sized(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.truncate(size)


def _fields_master(folder: Path) -> None:
    (folder / MASTER).write_text("movement.salinity.field.file;sal.nc\noxygen.filename;oxy.nc\n")


def test_the_salinity_and_oxygen_fields_the_config_reads_are_exempt(tmp_path):
    _fields_master(tmp_path)
    _sized(tmp_path / "sal.nc", 4 * LIMIT)
    _sized(tmp_path / "oxy.nc", 4 * LIMIT)
    assert files_over_the_limit(tmp_path) == []


def test_any_other_file_of_the_limit_or_more_is_named(tmp_path):
    """Including a file with a field's name in another folder: the exemption is by path."""
    _fields_master(tmp_path)
    _sized(tmp_path / "sal.nc", LIMIT)
    _sized(tmp_path / "forcing" / "sal.nc", LIMIT)
    _sized(tmp_path / "forcing" / "plankton.nc", LIMIT)
    _sized(tmp_path / "maps" / "small.csv", LIMIT - 1)
    assert files_over_the_limit(tmp_path) == ["forcing/plankton.nc", "forcing/sal.nc"]


def test_the_grid_file_has_the_configured_size():
    import xarray as xr

    cfg = read(D)
    with xr.open_dataset(D / cfg["grid.netcdf.file"]) as g:
        shape = g[cfg["grid.var.mask"]].shape
    assert shape == (int(cfg["grid.nlat"]), int(cfg["grid.nlon"]))
