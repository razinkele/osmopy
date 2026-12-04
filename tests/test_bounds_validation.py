"""The range check built from a schema field (UI analysis M5)."""

from __future__ import annotations

from osmose.schema.base import OsmoseField, ParamType
from ui.components.bounds_validation import bounds_rule, register_bounds


def _f(t=ParamType.FLOAT, lo=None, hi=None, unit=""):
    return OsmoseField(key_pattern="a.b", param_type=t, min_val=lo, max_val=hi, unit=unit)


def test_both_bounds():
    rule = bounds_rule(_f(lo=1.0, hi=365.0, unit="cm"))
    assert rule is not None
    assert rule(1) is None and rule(365) is None and rule(10.5) is None
    assert rule(0.99) == "Must be between 1 and 365 cm."
    assert rule(366) == "Must be between 1 and 365 cm."


def test_one_sided_bounds():
    lo = bounds_rule(_f(t=ParamType.INT, lo=0))
    hi = bounds_rule(_f(hi=2.5))
    assert lo is not None and hi is not None
    assert lo(-1) == "Must be at least 0." and lo(10**9) is None
    assert hi(3) == "Must be at most 2.5." and hi(-100) is None


def test_empty_and_text_values_pass():
    rule = bounds_rule(_f(lo=1.0, hi=2.0))
    assert rule is not None
    assert rule(None) is None and rule("") is None and rule("2.3;1.8") is None


def test_no_rule_without_numeric_bounds():
    assert bounds_rule(_f()) is None
    assert bounds_rule(_f(t=ParamType.STRING, lo=1, hi=2)) is None


def test_register_outside_a_session_is_a_noop():
    register_bounds(_f(lo=1.0, hi=2.0), "x")  # must not raise


def test_multi_value_field_offers_edit_in_advanced():
    from ui.components.param_form import render_field

    f = OsmoseField(key_pattern="a.b.sp{idx}", param_type=ParamType.FLOAT, indexed=True)
    html = str(render_field(f, species_idx=2, config={"a.b.sp2": "2.3;1.8"}))
    assert "Edit in Advanced" in html
    assert 'data-key="a.b.sp2"' in html
    assert "osm_edit_multivalue" in html
