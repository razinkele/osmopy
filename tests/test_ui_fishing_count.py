"""The Fishing page shows as many fishery panels as the loaded config has fisheries."""

from ui.pages.fishing import count_fisheries


def test_count_from_nfisheries():
    assert count_fisheries({"simulation.nfisheries": "3"}) == 3


def test_count_falls_back_to_named_fisheries():
    cfg = {"fisheries.name.fsh0": "a", "fisheries.name.fsh1": "b", "fisheries.name.fsh4": "c"}
    assert count_fisheries(cfg) == 5  # highest index + 1, so no fishery is hidden


def test_no_fisheries():
    assert count_fisheries({}) == 0
    assert count_fisheries({"simulation.nfisheries": "bogus"}) == 0
