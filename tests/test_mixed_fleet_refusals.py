"""Single-fleet tools refuse mixed-fleet configs instead of misreading them."""

from __future__ import annotations

from pathlib import Path

import pytest

from osmose.engine.fisheries import is_mixed_fleet


def _cfg(tmp_path: Path, q_csv: str) -> dict[str, str]:
    (tmp_path / "q.csv").write_text(q_csv)
    return {
        "_osmose.config.dir": str(tmp_path),
        "simulation.nfisheries": "2",
        "fisheries.name.fsh0": "trawl",
        "fisheries.name.fsh1": "nets",
        "fisheries.catchability.file": "q.csv",
    }


def test_single_species_fleets_are_not_mixed(tmp_path):
    assert not is_mixed_fleet(_cfg(tmp_path, ",trawl,nets\ncod,1,0\nherring,0,1\n"))


def test_a_species_in_two_fleets_is_mixed(tmp_path):
    assert is_mixed_fleet(_cfg(tmp_path, ",trawl,nets\ncod,0.6,0.4\nherring,0,1\n"))


def test_a_catchability_other_than_one_is_mixed(tmp_path):
    assert is_mixed_fleet(_cfg(tmp_path, ",trawl,nets\ncod,0.5,0\nherring,0,1\n"))


def test_no_fisheries_block_is_not_mixed():
    assert not is_mixed_fleet({"simulation.nfisheries": "0"})


def test_recalibrate_fleet_rates_refuses_mixed(tmp_path):
    from scripts.recalibrate_fleet_rates import assert_single_species_fleets

    with pytest.raises(ValueError, match="mixed fleets"):
        assert_single_species_fleets(_cfg(tmp_path, ",trawl,nets\ncod,0.6,0.4\nherring,0,1\n"))
    assert_single_species_fleets(_cfg(tmp_path, ",trawl,nets\ncod,1,0\nherring,0,1\n"))


def test_java_background_staging_refuses_mixed(tmp_path):
    from osmose.java_background_staging import refuse_mixed_fleets

    with pytest.raises(ValueError, match="mixed fleets"):
        refuse_mixed_fleets(_cfg(tmp_path, ",trawl,nets\ncod,0.6,0.4\nherring,0,1\n"))
