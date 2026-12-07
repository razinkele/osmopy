"""The Grid page's overlay file choices (``overlay_file_choices``, UI analysis M3 ninth step).

The selector used to compute these inside its renderer. Checked against the old code on the
eec_full, bay_of_biscay, benguela and baltic demos (identical order and labels) when moved.
"""

from __future__ import annotations

from pathlib import Path

from ui.pages.grid_helpers import overlay_file_choices


def _files(root: Path, *names: str) -> None:
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")


def _labels(cfg: dict[str, str], root: Path) -> list[str]:
    return list(overlay_file_choices(cfg, root).values())


def test_no_directory_means_no_choices(tmp_path):
    assert overlay_file_choices({"a.file": "ltl.nc"}, None) == {}
    assert overlay_file_choices({"a.file": "ltl.nc"}, tmp_path / "missing") == {}


def test_spatial_files_are_listed_once_with_the_first_label(tmp_path):
    _files(tmp_path, "eec_ltlbiomassTons.nc", "maps/zone.csv")
    cfg = {
        "species.file.sp14": "eec_ltlbiomassTons.nc",
        "species.file.sp15": "eec_ltlbiomassTons.nc",  # same file again
        "zone.map": "maps/zone.csv",
        "simulation.time.ndtperyear": "24",  # not a file
    }
    choices = overlay_file_choices(cfg, tmp_path)
    assert list(choices) == [
        str((tmp_path / "eec_ltlbiomassTons.nc").resolve()),
        str((tmp_path / "maps/zone.csv").resolve()),
    ]
    assert list(choices.values()) == ["LTL Biomass", "Zone"]


def test_non_grid_and_seasonal_keys_are_skipped(tmp_path):
    _files(tmp_path, "a.csv", "b.csv", "c.csv", "d.csv", "e.csv")
    cfg = {
        "predation.accessibility.file": "a.csv",
        "fisheries.catchability.file": "b.csv",
        "fisheries.seasonality.file.fsh0": "c.csv",  # 'season' anywhere in the key
        # the reader lowercases keys, so these are how movement.initialAge./lastAge. arrive
        "movement.initialage.map0": "d.csv",
        "movement.lastage.map0": "e.csv",
    }
    assert overlay_file_choices(cfg, tmp_path) == {}


def test_species_maps_are_labelled_with_their_species(tmp_path):
    _files(tmp_path, "maps/cod_adult.csv", "maps/sole.csv")
    cfg = {
        "movement.file.map0": "maps/cod_adult.csv",
        "movement.species.map0": "cod",
        "movement.file.map1": "maps/sole.csv",  # no species label
    }
    assert _labels(cfg, tmp_path) == ["cod: Cod Adult", "Sole"]


def test_paths_outside_the_config_dir_are_left_out(tmp_path):
    cfg_dir = tmp_path / "config"
    _files(cfg_dir, "inside.nc")
    _files(tmp_path, "outside.nc", "outside.csv")
    cfg = {
        "a.file": "inside.nc",
        "b.file": "../outside.nc",
        "movement.file.map0": "../outside.csv",
    }
    assert list(overlay_file_choices(cfg, cfg_dir)) == [str((cfg_dir / "inside.nc").resolve())]


def test_unreferenced_mpa_files_come_last(tmp_path):
    _files(tmp_path, "ltl.nc", "mpa/no_take_zone.csv", "mpa/named.csv")
    cfg = {"ltl.file": "ltl.nc", "mpa.file.mpa0": "mpa/named.csv"}
    labels = _labels(cfg, tmp_path)
    assert labels == ["LTL Biomass", "Named", "MPA: No Take Zone"]


def test_a_species_map_named_elsewhere_keeps_its_first_label(tmp_path):
    _files(tmp_path, "maps/cod.csv")
    cfg = {
        "a.extra.map": "maps/cod.csv",  # listed by the first pass, before the species maps
        "movement.file.map0": "maps/cod.csv",
        "movement.species.map0": "cod",
    }
    assert _labels(cfg, tmp_path) == ["Cod"]


def test_a_file_that_cannot_be_resolved_is_skipped(tmp_path, monkeypatch):
    """A path whose resolution fails (a symlink loop raises RuntimeError on Python 3.12) is
    left out; the other files are still offered."""
    import ui.pages.grid_helpers as gh

    _files(tmp_path, "ltl.nc")
    real = gh._safe_resolve

    def flaky(base, rel):
        if rel == "loop.csv":
            raise RuntimeError("Symlink loop from 'loop.csv'")
        return real(base, rel)

    monkeypatch.setattr(gh, "_safe_resolve", flaky)
    cfg = {"a.file": "loop.csv", "b.file": "ltl.nc"}
    assert _labels(cfg, tmp_path) == ["LTL Biomass"]
