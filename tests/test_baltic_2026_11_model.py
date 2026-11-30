"""The frozen 'Baltic Sea — November 2026' model: listed, loadable, pinned, documented."""

from __future__ import annotations

from pathlib import Path

import pytest

from osmose.config.reader import OsmoseConfigReader
from osmose.demo import demo_details, demo_info, list_demos, osmose_demo

NAME = "baltic_2026_11"

#: The certified November 2026 values (docs/baltic_cod_west_flounder_2026-11-29.md). A frozen
#: snapshot must not drift: change these only by re-snapshotting and re-certifying.
PINNED = {
    "fisheries.rate.base.fsh0": 0.85,
    "fisheries.rate.base.fsh1": 0.120955,
    "fisheries.rate.base.fsh2": 0.369,
    "fisheries.rate.base.fsh3": 0.15,
    "fisheries.rate.base.fsh8": 0.0314855,
    "mortality.additional.rate.sp3": 0.3,
}


def test_listed_with_a_november_2026_title():
    assert NAME in list_demos()
    info = demo_info(NAME)
    assert info is not None and "November 2026" in info["title"]
    assert "Java" not in info["engine"]  # the oxygen-benthos coupling blocks Java runs


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    res = osmose_demo(NAME, tmp_path_factory.mktemp(NAME))
    assert Path(res["config_file"]).exists()
    return dict(OsmoseConfigReader().read(str(res["config_file"])))


def test_generates_the_frozen_calibrated_config(cfg):
    for key, value in PINNED.items():
        assert float(cfg[key]) == pytest.approx(value, rel=1e-9), key
    assert cfg["ltl.oxygen.benthos.enabled"].lower() == "true"


def test_loads_into_an_engine_config(cfg):
    from osmose.engine.config import EngineConfig

    ec = EngineConfig.from_dict(cfg)
    assert ec.n_species == 9


def test_details_are_the_bundled_model_info():
    md = demo_details(NAME)
    assert md is not None
    for heading in ("### Overview", "### November 2026 calibration", "### Against ICES",
                    "### Caveats", "### References"):  # fmt: skip
        assert heading in md, heading
    assert "5/5" in md


def test_unknown_model_has_no_details():
    assert demo_details("no_such_model") is None


def test_every_model_documents_its_provenance():
    # Each model the picker lists carries a MODEL_INFO.md with a provenance section, so the info
    # button always says where the data and parameters come from.
    for name in list_demos():
        md = demo_details(name)
        assert md is not None, name
        assert "### Data and parameter provenance" in md, name


def test_info_modal_renders_the_details():
    from ui.pages.grid import _model_info_modal

    html = str(_model_info_modal(NAME))
    assert "Caveats" in html and "<table" in html  # markdown rendered, tables included
    assert "November 2026" in html
    # links leave the app in a new tab, never in place (that would lose the session)
    assert 'target="_blank"' in html
    assert '<a href="http' not in html
    plain = str(_model_info_modal("eec_full"))
    assert "Data and parameter provenance" in plain  # every model now has its own details
