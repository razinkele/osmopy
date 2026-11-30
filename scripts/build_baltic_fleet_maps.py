#!/usr/bin/env python
"""Build the Baltic gear-fleet effort maps and seasonality from HELCOM data (mixed-fleets spec).

Sources (HELCOM MADS `Human_Activities` MapServer, cached under
data/baltic_spatial/reference/helcom_snapshots/):
  161  ICES WGSFD VMS+logbook effort, kW*fishing-hours per c-square, quarterly 2016-2021, by gear
  146  commercial gillnet catch, tonnes per ICES rectangle, 2007
  149  commercial traps and pots catch, tonnes per ICES rectangle, 2007

Writes data/baltic_spatial/fishing/<fleet>_q<1..4>.csv (12 maps, in the FILE orientation: the engine
flips rows on load) and data/baltic_spatial/fishing/fleet_seasonality.json (24 step weights per fleet
that undo the engine's per-map mean-1 normalisation, so realised effort per quarter follows the
data).

    PYTHONPATH=. python scripts/build_baltic_fleet_maps.py [--offline]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SNAP = REPO / "data" / "baltic_spatial" / "reference" / "helcom_snapshots"
OUT = REPO / "data" / "baltic_spatial" / "fishing"
BASE = "https://maps.helcom.fi/arcgis/rest/services/MADS/Human_Activities/MapServer"

#: fleet -> HELCOM layer-161 gear groups whose effort makes its map
FLEET_GEARS: dict[str, tuple[str, ...]] = {
    "pelagictrawl": ("Pelagic_trawls",),
    "demersaltrawl": ("Bottom_trawls", "Demersal_seines", "Longlines"),
    "coastalnets": ("Nets", "Traps"),
}
YEARS = range(2016, 2022)


def grid_effort(
    pts: pd.DataFrame, lat: np.ndarray, lon: np.ndarray, ocean: np.ndarray
) -> np.ndarray:
    """Sum ``pts.value`` into the grid cell whose centre is nearest each point (cell = centre ±
    half spacing). ``lat`` descends (row 0 north), as in the engine. Land cells are NaN; points
    on land or outside the grid are dropped."""
    dlat = abs(float(lat[0] - lat[1]))
    dlon = abs(float(lon[1] - lon[0]))
    rows = np.rint((lat[0] - pts["lat"].to_numpy(float)) / dlat).astype(int)
    cols = np.rint((pts["lon"].to_numpy(float) - lon[0]) / dlon).astype(int)
    ny, nx = ocean.shape
    ok = (rows >= 0) & (rows < ny) & (cols >= 0) & (cols < nx)
    out = np.zeros((ny, nx))
    np.add.at(out, (rows[ok], cols[ok]), pts["value"].to_numpy(float)[ok])
    out[~ocean] = np.nan
    return out


def season_weights(maps: list[np.ndarray]) -> np.ndarray:
    """24 step weights (6 per quarter) so that, after the engine rescales each quarter's map to
    mean 1 over its fished cells, the realised effort of quarter q is proportional to its raw
    total E_q: weight_q ∝ E_q / N_q (N_q = fished cells), normalised to sum 1."""
    per_q = []
    for m in maps:
        v = np.nan_to_num(np.asarray(m, float))
        n = int((v > 0).sum())
        per_q.append(v.sum() / n if n else 0.0)
    w = np.repeat(np.asarray(per_q), 6)
    return w / w.sum() if w.sum() > 0 else np.full(24, 1 / 24)


def effort_value(df: pd.DataFrame) -> pd.Series:
    """Effort per record: the exact ``kwfhr`` where layer 161 gives one; otherwise the midpoint of
    the record's class (``kwfhr_cl``..``kwfhr_ch``) times that class's observed exact/midpoint
    ratio. Records without an exact value carry kwfhr = 0 (or NaN) and only a class; reading kwfhr
    alone counted them as no effort (48-95% of records). The plain midpoint overstates: exact
    records average ~0.6-0.75 of their class midpoint, and the withheld share differs by gear
    (traps 100%, bottom trawls 48%), so an uncorrected midpoint biases gears against each other.
    A class with no exact records keeps its plain midpoint."""
    cl = df["kwfhr_cl"].astype(float)
    ch = df["kwfhr_ch"].astype(float)
    exact = df["kwfhr"].astype(float)
    mid = ((cl + ch) / 2.0).clip(lower=0)
    has = exact > 0
    cls = pd.DataFrame({"cl": cl, "ch": ch})
    ratio = (exact / mid)[has].groupby([cls["cl"][has], cls["ch"][has]]).mean()
    idx = pd.MultiIndex.from_frame(cls)
    corr = pd.Series(ratio.reindex(idx).fillna(1.0).to_numpy(), index=df.index)
    return exact.where(has, mid * corr)


def season_weights_from_totals(totals: list[float], maps: list[np.ndarray]) -> np.ndarray:
    """24 step weights so that realised effort per quarter is proportional to ``totals`` after the
    engine rescales each quarterly map to mean 1 over its fished cells: w_q ∝ totals_q / N_q."""
    per_q = []
    for t, m in zip(totals, maps, strict=True):
        n = int((np.nan_to_num(np.asarray(m, float)) > 0).sum())
        per_q.append(float(t) / n if n else 0.0)
    w = np.repeat(np.asarray(per_q), 6)
    return w / w.sum() if w.sum() > 0 else np.full(24, 1 / 24)


def spread_rectangles(
    df: pd.DataFrame, lat: np.ndarray, lon: np.ndarray, ocean: np.ndarray
) -> np.ndarray:
    """Share each ICES rectangle's ``Total`` equally among the grid's sea cells whose centre lies
    in that rectangle (0.5 deg lat x 1 deg lon, half-open so a cell on an edge belongs to exactly
    one rectangle: grid columns at whole degrees sit on the edge). Rectangles with no sea cell are dropped. Land
    cells are NaN. (Placing a rectangle at its centre cell lost 29% of the 2007 coastal tonnes,
    whose centres fall on land.)"""
    la_g, lo_g = np.meshgrid(lat, lon, indexing="ij")
    out = np.zeros(ocean.shape)
    for name, v in zip(df["ICESNAME"], df["Total"].fillna(0)):
        if not isinstance(name, str) or len(name) != 4 or not v:
            continue
        la, lo = _rect_centre(name)
        cells = (
            ocean
            & (la_g >= la - 0.25)
            & (la_g < la + 0.25)
            & (lo_g >= lo - 0.5)
            & (lo_g < lo + 0.5)
        )
        if cells.any():
            out[cells] += float(v) / int(cells.sum())
    out[~ocean] = np.nan
    return out


def sync_fishing_seasonality(path: Path, season: dict[str, list[float]]) -> None:
    """Rewrite the ``fisheries.seasonality.fsh{f}`` rows of an existing fishing block from
    ``season`` (fleet name -> 24 weights), matched by ``fisheries.name.fsh{f}``. New maps with
    the old weights would run a model whose seasonality is not the data's (2026-11-30)."""
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    names = {}
    for ln in lines:
        k, _, v = ln.partition(";")
        if k.startswith("fisheries.name.fsh"):
            names[k.removeprefix("fisheries.name.fsh")] = v.strip()
    out = []
    for ln in lines:
        k = ln.partition(";")[0]
        f = k.removeprefix("fisheries.seasonality.fsh")
        if k.startswith("fisheries.seasonality.fsh") and names.get(f) in season:
            ln = k + ";" + ";".join(f"{x:.8g}" for x in season[names[f]])
        out.append(ln)
    path.write_text("\n".join(out) + "\n")


def _checked_page(r: dict, layer: int) -> list[dict]:
    """The attributes of one ArcGIS query page; an error response raises (never an empty page)."""
    if "error" in r:
        raise RuntimeError(f"HELCOM layer {layer} query failed: {r['error']}")
    return [f["attributes"] for f in r.get("features", [])]


def _fetch(layer: int, where: str, fields: str) -> pd.DataFrame:
    import httpx

    url = f"{BASE}/{layer}/query"
    rows, offset = [], 0
    with httpx.Client(timeout=120) as c:
        while True:
            resp = c.get(url, params={"where": where, "outFields": fields, "returnGeometry": "false",
                                      "f": "json", "resultOffset": offset,
                                      "resultRecordCount": 2000})  # fmt: skip
            resp.raise_for_status()
            r = resp.json()
            page = _checked_page(r, layer)
            rows += page
            if not page or not r.get("exceededTransferLimit"):
                break
            offset += len(page)
    return pd.DataFrame(rows)


def _write_snapshot(df: pd.DataFrame, path: Path, layer: int) -> None:
    """Write a snapshot atomically; an empty pull never replaces a good cache."""
    if df.empty:
        raise RuntimeError(f"HELCOM layer {layer} returned an empty result; cache kept: {path}")
    tmp = path.with_suffix(".tmp" + path.suffix)  # a.csv.gz -> a.csv.tmp.gz: pandas still gzips
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _rect_centre(name: str) -> tuple[float, float]:
    """ICES statistical rectangle (e.g. '41G4') -> centre lat, lon."""
    lat = 36.0 + (int(name[:2]) - 1) * 0.5 + 0.25
    letter, digit = name[2], int(name[3])
    lon = ("ABCDEFGHJKLM".index(letter) - 5) * 10 + digit + 0.5  # F0 = 0°E, G0 = 10°E
    return lat, lon


def load_sources(offline: bool) -> dict[str, pd.DataFrame]:
    SNAP.mkdir(parents=True, exist_ok=True)
    paths = {
        "effort": SNAP / "fishing_effort_161.csv.gz",
        "gillnet": SNAP / "gillnet_146.csv",
        "traps": SNAP / "traps_pots_149.csv",
    }
    if not offline:
        e = _fetch(
            161,
            "year>=2016 AND year<=2021",
            "year,quarter,gear_group,lat,lon,kwfhr,kwfhr_cl,kwfhr_ch,anonymous",
        )
        _write_snapshot(e, paths["effort"], 161)
        _write_snapshot(_fetch(146, "1=1", "ICESNAME,Total"), paths["gillnet"], 146)
        _write_snapshot(_fetch(149, "1=1", "ICESNAME,Total"), paths["traps"], 149)
        (SNAP / "fishing_layers_README.md").write_text(
            f"HELCOM MADS Human_Activities layers 161 (effort 2016-2021), 146 (gillnet 2007) and "
            f"149 (traps and pots 2007), retrieved {datetime.now(UTC).date()} by "
            f"scripts/build_baltic_fleet_maps.py. Data can be used freely given the source is "
            f"cited (HELCOM; effort: ICES WGSFD VMS/logbook data call).\n"
        )
    return {k: pd.read_csv(p) for k, p in paths.items()}


def build(offline: bool = False) -> dict:
    sys.path.insert(0, str(REPO))
    from osmose.config.reader import OsmoseConfigReader
    from osmose.engine import PythonEngine

    raw = dict(
        OsmoseConfigReader().read(
            str(REPO / "data" / "baltic_spatial" / "baltic_all-parameters.csv")
        )
    )
    g = PythonEngine()._resolve_grid(raw)
    lat, lon, ocean = np.asarray(g.lat), np.asarray(g.lon), np.asarray(g.ocean_mask, bool)
    src = load_sources(offline)
    eff = src["effort"].copy()
    eff["value"] = effort_value(eff)
    eff = eff[eff["year"].isin(list(YEARS))]
    coastal_2007 = pd.concat([src["gillnet"], src["traps"]])
    annual07 = spread_rectangles(coastal_2007, lat, lon, ocean)
    maps: dict[str, list[np.ndarray]] = {}
    for fleet, gears in FLEET_GEARS.items():
        qmaps = []
        for q in (1, 2, 3, 4):
            sel = eff[eff["gear_group"].isin(gears) & (eff["quarter"] == q)]
            m = grid_effort(sel, lat, lon, ocean) / len(YEARS)
            if fleet == "coastalnets":
                # Map: VMS Nets+Traps where it has data, else the 2007 gillnet + traps catch
                # spread over each rectangle's sea cells. Seasonality: VMS quarterly totals (write()).
                # Each source is rescaled to its own mean over non-zero cells so the units combine.
                vms_pos = np.nan_to_num(m) > 0
                a = np.nan_to_num(annual07)
                if vms_pos.any():
                    m = np.where(vms_pos, m / np.nanmean(m[vms_pos]), 0.0)
                fill = (~vms_pos) & (a > 0)
                if fill.any():
                    m = np.where(fill, a / a[a > 0].mean(), np.nan_to_num(m))
                m[~ocean] = np.nan
            qmaps.append(m)
        maps[fleet] = qmaps
    coastal_totals = [
        float(
            eff[eff["gear_group"].isin(FLEET_GEARS["coastalnets"]) & (eff["quarter"] == q)][
                "value"
            ].sum()
        )
        for q in (1, 2, 3, 4)
    ]
    return {"maps": maps, "ocean": ocean, "raw_vms": eff, "coastal_totals": coastal_totals}


def write(maps: dict[str, list[np.ndarray]], coastal_totals: list[float] | None = None) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    season, skew = {}, {}
    for fleet, qmaps in maps.items():
        for q, m in enumerate(qmaps, 1):
            file_m = np.flipud(np.where(np.isnan(m), -99.0, m))  # engine flips rows on load
            np.savetxt(OUT / f"{fleet}_q{q}.csv", file_m, delimiter=";", fmt="%.6g")
            pos = np.nan_to_num(m)[np.nan_to_num(m) > 0]
            skew[f"{fleet}_q{q}"] = {
                "fished_cells": int(pos.size),
                "max_over_mean": float(pos.max() / pos.mean()) if pos.size else None,
            }
        if fleet == "coastalnets" and coastal_totals is not None:
            # VMS Nets+Traps quarterly totals (vessels >= 12 m) set the coastal seasonality; the
            # quarterly maps themselves are rescaled to their own means (VMS + 2007 fill).
            w = season_weights_from_totals(coastal_totals, qmaps)
        else:
            w = season_weights(qmaps)
        season[fleet] = [round(float(x), 8) for x in w]
    (OUT / "fleet_seasonality.json").write_text(json.dumps(season, indent=1))
    sync_fishing_seasonality(OUT.parent / "baltic_param-fishing.csv", season)
    return skew


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use the cached HELCOM snapshots")
    a = ap.parse_args()
    built = build(offline=a.offline)
    skew = write(built["maps"], built["coastal_totals"])
    out = REPO / "docs" / "diagnostics" / "fleet_map_skew.json"
    out.write_text(json.dumps(skew, indent=1))
    for k, v in skew.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
