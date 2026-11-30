"""Gridding HELCOM effort into Baltic fleet maps, and the seasonality weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from osmose.engine.fisheries import normalize_fishing_map
from scripts.build_baltic_fleet_maps import grid_effort, season_weights


class _Grid:
    """3 x 4 toy grid: lat 56.0, 55.5, 55.0 (north to south), lon 10, 11, 12, 13; (0,0) land."""

    lat = np.array([56.0, 55.5, 55.0])
    lon = np.array([10.0, 11.0, 12.0, 13.0])
    ocean = np.ones((3, 4), dtype=bool)
    ocean[0, 0] = False


def test_grid_effort_centroid_assignment():
    pts = pd.DataFrame(
        {"lat": [55.52, 55.48, 55.0, 56.0], "lon": [11.1, 10.9, 13.2, 10.0], "value": [1, 2, 4, 8]}
    )
    m = grid_effort(pts, _Grid.lat, _Grid.lon, _Grid.ocean)
    assert m[1, 1] == 3  # two points nearest (55.5, 11)
    assert m[2, 3] == 4
    assert np.isnan(m[0, 0])  # land stays NaN, its point is dropped
    assert np.nansum(m) == 7


def test_grid_effort_drops_points_outside_the_grid():
    pts = pd.DataFrame({"lat": [60.0], "lon": [20.0], "value": [5.0]})
    assert np.nansum(grid_effort(pts, _Grid.lat, _Grid.lon, _Grid.ocean)) == 0


def test_season_weights_restore_quarter_effort():
    """normalize_fishing_map rescales each map to mean 1 over its fished cells, erasing its total.
    The weights must put it back: realised effort per quarter proportional to its raw total."""
    ocean = np.ones((2, 3), dtype=bool)
    q1 = np.array([[3.0, 3.0, 3.0], [3.0, 0.0, 0.0]])  # E=12 over 4 cells
    q2 = np.array([[2.0, 2.0, 0.0], [0.0, 0.0, 0.0]])  # E=4 over 2 cells
    maps = [q1, q2, q2, q2]
    w = season_weights(maps)
    assert w.shape == (24,) and w.sum() == pytest.approx(1.0)
    realised = [
        w[6 * q : 6 * q + 6].sum() * np.nansum(normalize_fishing_map(m, ocean))
        for q, m in enumerate(maps)
    ]
    assert realised[0] / realised[1] == pytest.approx(12 / 4)
    assert realised[1] == pytest.approx(realised[2])


def test_season_weights_flat_for_identical_quarters():
    m = np.array([[1.0, 2.0], [0.0, 1.0]])
    assert np.allclose(season_weights([m, m, m, m]), 1 / 24)


def test_ices_rectangle_centre():
    from scripts.build_baltic_fleet_maps import _rect_centre

    assert _rect_centre("41G4") == pytest.approx((56.25, 14.5))  # Bornholm area
    assert _rect_centre("47H0") == pytest.approx((59.25, 20.5))
    assert _rect_centre("37F9") == pytest.approx((54.25, 9.5))  # western Baltic / Kiel


FLEET_SPECIES = {
    "pelagictrawl": ("herring", "sprat", "stickleback"),
    "demersaltrawl": ("cod_west", "cod_east", "flounder"),
    "coastalnets": ("perch", "pikeperch", "smelt", "flounder", "cod_west", "cod_east", "herring"),
}


@pytest.fixture(scope="module")
def baltic():
    import glob
    from pathlib import Path

    from osmose.config.reader import OsmoseConfigReader
    from osmose.engine import PythonEngine
    from osmose.engine.config import _load_spatial_csv

    d = Path(__file__).resolve().parents[1] / "data" / "baltic_spatial"
    raw = dict(OsmoseConfigReader().read(str(d / "baltic_all-parameters.csv")))
    ocean = np.asarray(PythonEngine()._resolve_grid(raw).ocean_mask, bool)
    maps = {
        (f, q): _load_spatial_csv(d / "fishing" / f"{f}_q{q}.csv")
        for f in FLEET_SPECIES
        for q in (1, 2, 3, 4)
    }
    habitat = {}
    for sp in {s for v in FLEET_SPECIES.values() for s in v}:
        h = np.zeros_like(ocean)
        for p in glob.glob(str(d / "maps" / f"{sp}_*.csv")):
            h |= (np.nan_to_num(_load_spatial_csv(p)) > 0) & ocean
        habitat[sp] = h
    return ocean, maps, habitat


def test_maps_never_fish_land(baltic):
    ocean, maps, _ = baltic
    for key, m in maps.items():
        assert not (np.nan_to_num(m)[~ocean] > 0).any(), key


def test_every_species_reachable(baltic):
    """Every species has at least one fleet whose map overlaps its habitat in some quarter."""
    _, maps, habitat = baltic
    for sp, h in habitat.items():
        fleets = [f for f, members in FLEET_SPECIES.items() if sp in members]
        covered = np.zeros_like(h)
        for f in fleets:
            for q in (1, 2, 3, 4):
                covered |= np.nan_to_num(maps[(f, q)]) > 0
        assert (covered & h).any(), sp


def test_fetch_page_raises_on_an_arcgis_error():
    from scripts.build_baltic_fleet_maps import _checked_page

    with pytest.raises(RuntimeError, match="HELCOM"):
        _checked_page({"error": {"code": 400, "message": "Invalid query"}}, layer=161)
    assert _checked_page({"features": [{"attributes": {"a": 1}}]}, layer=161) == [{"a": 1}]


def test_snapshot_write_is_atomic_and_refuses_empty(tmp_path):
    from scripts.build_baltic_fleet_maps import _write_snapshot

    p = tmp_path / "s.csv"
    p.write_text("old\n")
    with pytest.raises(RuntimeError, match="empty"):
        _write_snapshot(pd.DataFrame(), p, layer=161)
    assert p.read_text() == "old\n"  # the good cache survives a failed pull
    _write_snapshot(pd.DataFrame({"a": [1]}), p, layer=161)
    assert pd.read_csv(p)["a"].tolist() == [1]
    assert not list(tmp_path.glob("*.tmp*"))


def test_spread_rectangles_over_their_sea_cells():
    """A rectangle's catch is shared equally by its sea cells; one with its centre on land keeps
    its catch (the centre-cell rule dropped 29% of the 2007 coastal tonnes)."""
    from scripts.build_baltic_fleet_maps import spread_rectangles

    lat = np.array([56.4, 56.1, 55.8])  # 0.3 deg rows, rectangle 41G4 spans 56.0-56.5
    lon = np.array([14.0, 14.4, 14.8, 15.2])
    ocean = np.ones((3, 4), dtype=bool)
    ocean[0, 1] = ocean[0, 2] = False  # its centre (56.25, 14.5) on land
    m = spread_rectangles(pd.DataFrame({"ICESNAME": ["41G4"], "Total": [12.0]}), lat, lon, ocean)
    assert np.nansum(m) == pytest.approx(12.0)  # nothing dropped
    assert np.isnan(m[0, 1]) and np.isnan(m[0, 2])  # land stays land
    assert (np.nan_to_num(m)[ocean] >= 0).all()


def test_coastal_season_follows_quarterly_totals():
    """Weights from external quarterly totals: realised effort per quarter proportional to them,
    whatever the cell counts of the (rescaled) quarterly maps."""
    from scripts.build_baltic_fleet_maps import season_weights_from_totals

    ocean = np.ones((2, 3), dtype=bool)
    m4 = [
        np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]]),
    ] * 2
    totals = [0.03, 2.61, 0.59, 0.77]
    w = season_weights_from_totals(totals, m4)
    realised = [
        w[6 * q : 6 * q + 6].sum() * np.nansum(normalize_fishing_map(m, ocean))
        for q, m in enumerate(m4)
    ]
    assert realised[1] / realised[0] == pytest.approx(2.61 / 0.03)
    assert realised[3] / realised[2] == pytest.approx(0.77 / 0.59)
    assert w.sum() == pytest.approx(1.0)


def test_effort_uses_class_midpoint_when_the_value_is_withheld():
    """Layer 161 gives an exact kwfhr only on some records; the rest carry kwfhr 0 and a class
    (kwfhr_cl..kwfhr_ch). Reading kwfhr alone made 48-95% of records zero effort."""
    from scripts.build_baltic_fleet_maps import effort_value

    df = pd.DataFrame(
        {"kwfhr": [4045.0, 0.0, 0.0], "kwfhr_cl": [0, 0, 5850], "kwfhr_ch": [5850, 5850, 11700]}
    )
    v = effort_value(df).tolist()
    assert v[0] == 4045.0 and v[1] > 0 and v[2] > 0  # withheld records are effort, not zero
    assert v[1] == pytest.approx(4045.0)  # class midpoint 2925 x its exact/midpoint ratio 1.383
    assert v[2] == pytest.approx(8775.0)  # class with no exact record: plain midpoint


def test_snapshot_write_keeps_gzip(tmp_path):
    from scripts.build_baltic_fleet_maps import _write_snapshot

    p = tmp_path / "s.csv.gz"
    _write_snapshot(pd.DataFrame({"a": [1, 2]}), p, layer=161)
    assert p.read_bytes()[:2] == b"\x1f\x8b"  # really gzip, not a renamed plain CSV
    assert pd.read_csv(p)["a"].tolist() == [1, 2]


def test_each_cell_belongs_to_exactly_one_rectangle():
    """Grid columns at x.0 deg sit on a rectangle edge; half-open bounds give each cell to one
    rectangle, so two adjacent rectangles share nothing and each keeps its own total."""
    from scripts.build_baltic_fleet_maps import spread_rectangles

    lat = np.array([56.25])
    lon = np.array([14.2, 14.6, 15.0, 15.4, 15.8])  # 15.0 is the 41G4/41G5 edge
    ocean = np.ones((1, 5), dtype=bool)
    df = pd.DataFrame({"ICESNAME": ["41G4", "41G5"], "Total": [30.0, 20.0]})
    m = spread_rectangles(df, lat, lon, ocean)
    assert m[0, :3].sum() + m[0, 3:].sum() == pytest.approx(50.0)
    assert m[0, 0] == pytest.approx(15.0) and m[0, 1] == pytest.approx(15.0)  # 41G4: 14.2, 14.6
    assert m[0, 2] == pytest.approx(20 / 3)  # 15.0 belongs to 41G5 only
    assert m[0, 3] == pytest.approx(20 / 3) and m[0, 4] == pytest.approx(20 / 3)


def test_spread_stays_inside_its_rectangle():
    from scripts.build_baltic_fleet_maps import spread_rectangles

    lat = np.array([56.25, 55.75])  # rows of 41G4 and 40G4
    lon = np.array([14.2, 14.6])
    ocean = np.ones((2, 2), dtype=bool)
    m = spread_rectangles(pd.DataFrame({"ICESNAME": ["41G4"], "Total": [8.0]}), lat, lon, ocean)
    assert m[0].tolist() == [4.0, 4.0] and m[1].tolist() == [0.0, 0.0]


def test_midpoint_is_corrected_by_the_class_exact_to_midpoint_ratio():
    """Exact records show the midpoint overstates (exact mean ~0.6-0.75 of the midpoint); a
    withheld record gets its class midpoint times that class's observed ratio."""
    from scripts.build_baltic_fleet_maps import effort_value

    df = pd.DataFrame({"kwfhr": [6000.0, 8000.0, 0.0, 0.0, float("nan")],
                       "kwfhr_cl": [0, 0, 0, 100, 0], "kwfhr_ch": [20000, 20000, 20000, 300, 20000]})  # fmt: skip
    v = effort_value(df)
    assert v[0] == 6000.0 and v[1] == 8000.0
    assert v[2] == pytest.approx(10000 * (7000 / 10000))  # class ratio 0.7 from its exact records
    assert v[3] == pytest.approx(200.0)  # no exact records in its class: plain midpoint
    assert v[4] == pytest.approx(7000.0)  # NaN kwfhr treated as withheld, not NaN effort


def test_sync_fishing_seasonality_rewrites_rows_by_fleet_name(tmp_path):
    from scripts.build_baltic_fleet_maps import sync_fishing_seasonality

    p = tmp_path / "f.csv"
    p.write_text("fisheries.name.fsh0;b\nfisheries.seasonality.fsh0;1;1\n"
                 "fisheries.name.fsh1;a\nfisheries.seasonality.fsh1;1;1\nother;7\n")  # fmt: skip
    sync_fishing_seasonality(p, {"a": [0.25, 0.75], "b": [0.5, 0.5]})
    assert p.read_text().splitlines() == [
        "fisheries.name.fsh0;b", "fisheries.seasonality.fsh0;0.5;0.5",
        "fisheries.name.fsh1;a", "fisheries.seasonality.fsh1;0.25;0.75", "other;7"]  # fmt: skip
